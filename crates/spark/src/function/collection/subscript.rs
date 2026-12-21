// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{AsArray, Int32Array};
use arrow::datatypes::{DataType, Int64Type};
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, exec_err, internal_err, plan_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_macros::user_doc;

use super::element_at::{Argument, element_type, extract, key_value_fields};
use crate::EvalMode;
use crate::function::implicit_cast::{is_atomic, is_datetime, is_fractional};
use crate::function::nullability::{SparkNullability, spark_nullability};
use crate::function::type_coercion::{spark_sql_type, struct_field_types_match};

/// Spark's `GetArrayItem` and `GetMapValue` are null-intolerant. `GetMapValue` is always
/// nullable, and `GetArrayItem` depends on ANSI mode and on the value of a literal index, so
/// this is always nullable.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant_always_nullable();

/// `spark_subscript(base, index)`: Spark's `base[index]` for an array or a map.
///
/// This is `GetArrayItem` and `GetMapValue` in Spark, which have no function name. SQL planners
/// for Spark's syntax call this function.
///
/// <https://spark.apache.org/docs/latest/sql-ref-operators.html>
#[user_doc(
    doc_section(label = "Array Functions"),
    description = "Returns `base[index]` as Spark does: the element of an array at a 0-based index, or the value of a \
        map for a key. Spark has no function of this name. It is for planners that plan Spark's `[]` syntax, as \
        DataFusion's own `[]` is 1-based. \
        An array index that is negative or past the end is an error if \
        `datafusion.execution.enable_ansi_mode` is on, and returns NULL if it is off. A BIGINT index is truncated to \
        an INT, as in Spark. A key that is not in the map returns NULL in both modes. \
        Unlike in `element_at`, the key is cast to the key type of the map, so a string finds a numeric key. \
        For floating point keys, also inside arrays and structs, NaN is equal to NaN and -0.0 is equal to 0.0.",
    syntax_example = "spark_subscript(base, index)",
    sql_example = r#"```sql
> SELECT spark_subscript(array(1, 2, 3), 0);
1
> SELECT spark_subscript(map_from_arrays(array(1, 2), array('a', 'b')), '2');
b
```"#,
    argument(
        name = "base",
        description = "Array or map expression. NULL returns NULL."
    ),
    argument(
        name = "index",
        description = "For an array, an index of any integer type. For a map, the key to look up. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkSubscript {
    signature: Signature,
    ansi_mode: bool,
}

impl Default for SparkSubscript {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkSubscript {
    pub fn new() -> Self {
        Self::new_with_ansi_mode(false)
    }

    /// Creates a `spark_subscript` that coerces the key of a map as Spark does with
    /// `datafusion.execution.enable_ansi_mode` set to `ansi_mode`.
    fn new_with_ansi_mode(ansi_mode: bool) -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
            ansi_mode,
        }
    }
}

impl ScalarUDFImpl for SparkSubscript {
    fn name(&self) -> &str {
        "spark_subscript"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        element_type(arg_types)
    }

    spark_nullability!(NULLABILITY, return_type);

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let ansi_mode = config.execution.enable_ansi_mode;
        (ansi_mode != self.ansi_mode)
            .then(|| ScalarUDF::from(Self::new_with_ansi_mode(ansi_mode)))
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [base, index] = take_function_args(self.name(), arg_types)?;
        let base = match base {
            DataType::List(field) | DataType::FixedSizeList(field, _) => {
                DataType::List(Arc::clone(field))
            }
            DataType::LargeList(_) => base.clone(),
            DataType::Map(entries, _) => {
                let key_type = key_value_fields(entries)?.0.data_type();
                if !can_cast_key(index, key_type, self.ansi_mode, false) {
                    return unexpected_index_type(&spark_sql_type(key_type), index);
                }
                return Ok(vec![base.clone(), key_type.clone()]);
            }
            other => {
                return plan_err!(
                    "[INVALID_EXTRACT_BASE_FIELD_TYPE] Can't extract a value from the first \
                     parameter of `spark_subscript`. Need a complex type [STRUCT, ARRAY, MAP] \
                     but got \"{}\". SQLSTATE: 42000",
                    spark_sql_type(other)
                );
            }
        };
        if !index.is_integer() && !index.is_null() {
            return unexpected_index_type("INTEGRAL", index);
        }
        Ok(vec![base, DataType::Int64])
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        subscript(&args, EvalMode::from_config(&args.config_options))
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

fn unexpected_index_type<T>(expected: &str, actual: &DataType) -> Result<T> {
    plan_err!(
        "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The second parameter of `spark_subscript` \
         requires the \"{expected}\" type, however it has the type \"{}\". SQLSTATE: 42K09",
        spark_sql_type(actual)
    )
}

/// Whether Spark implicitly casts a lookup key of type `from` to the map's key type `to`, by
/// `TypeCoercion.implicitCast` or `AnsiTypeCoercion.implicitCast`. `nested` is set for the
/// elements of arrays and the fields of structs, for which the rules are stricter.
fn can_cast_key(from: &DataType, to: &DataType, ansi_mode: bool, nested: bool) -> bool {
    use DataType::*;
    match (from, to) {
        (Dictionary(_, from), to) => can_cast_key(from, to, ansi_mode, nested),
        (from, Dictionary(_, to)) => can_cast_key(from, to, ansi_mode, nested),
        (Null, _) => true,
        (
            List(from) | LargeList(from) | FixedSizeList(from, _),
            List(to) | LargeList(to) | FixedSizeList(to, _),
        ) => can_cast_key(from.data_type(), to.data_type(), ansi_mode, true),
        (Struct(from_fields), Struct(to_fields)) => {
            from_fields.len() == to_fields.len()
                && (ansi_mode || struct_field_types_match(from, to))
                && from_fields.iter().zip(to_fields).all(|(from, to)| {
                    // Spark ignores the names with ANSI mode on, but DataFusion casts structs
                    // by name and would fill a field it cannot find with NULL.
                    from.name() == to.name()
                        && can_cast_key(from.data_type(), to.data_type(), ansi_mode, true)
                })
        }
        (from, to) if from.is_numeric() && to.is_numeric() => {
            // A cast that can return NULL is not allowed for an element that is not nullable.
            !(nested && !ansi_mode && is_fractional(from) && to.is_integer())
        }
        (from, to) if is_datetime(from) && is_datetime(to) => true,
        (from, to) if to.is_string() => is_atomic(from),
        (from, to) if from.is_string() => is_atomic(to) && !nested,
        (from, to) if from.is_binary() && to.is_binary() => true,
        (from, to) => from == to,
    }
}

fn subscript(args: &ScalarFunctionArgs, eval_mode: EvalMode) -> Result<ColumnarValue> {
    let [base, index] = take_function_args("spark_subscript", &args.args)?;
    let (base, mut index) = (Argument::try_new(base)?, Argument::try_new(index)?);

    if !matches!(base.array.data_type(), DataType::Map(_, _)) {
        let Some(indexes) = index.array.as_primitive_opt::<Int64Type>() else {
            return internal_err!(
                "spark_subscript expects an Int64 index, got {}",
                index.array.data_type()
            );
        };
        // Spark reads the index with `Number.intValue`, which keeps the low 32 bits.
        let indexes: Int32Array = indexes.unary(|index| index as i32);
        index.array = Arc::new(indexes);
    }
    let resolve = |index, len| resolve_index(index, len, eval_mode);
    extract(&base, &index, args.number_rows, resolve)
}

/// Checks a 0-based `index`. It is `None` out of bounds, or an error with ANSI mode on.
fn resolve_index(index: i32, len: usize, eval_mode: EvalMode) -> Result<Option<usize>> {
    let position = usize::try_from(index).ok().filter(|index| *index < len);
    if position.is_none() && eval_mode == EvalMode::Ansi {
        return exec_err!(
            "[INVALID_ARRAY_INDEX] The index {index} is out of bounds. The array has {len} elements. Use the SQL function `get()` to tolerate accessing element at invalid index and return NULL instead. SQLSTATE: 22003"
        );
    }
    Ok(position)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::{Field, Fields};

    /// The hits and misses of `map(<key>, 'x')[<lookup>]` in Spark 4.2.0, where a type that is
    /// rejected is not castable.
    #[test]
    fn key_casts() {
        use DataType::*;
        let list = |t: &DataType| DataType::new_list(t.clone(), true);
        let strukt = |name: &str, t: &DataType| {
            Struct(Fields::from(vec![Field::new(name, t.clone(), true)]))
        };
        let both = |from: &DataType, to: &DataType| {
            (
                can_cast_key(from, to, false, false),
                can_cast_key(from, to, true, false),
            )
        };

        for (from, to) in [
            (Int64, Int32),
            (Float64, Int32),
            (Utf8, Int32),
            (Utf8, Boolean),
            (Utf8, Date32),
            (Utf8, Binary),
            (Boolean, Utf8),
            (Binary, Utf8),
            (Date32, Utf8),
            (Null, Int32),
            (list(&Int64), list(&Int32)),
            (list(&Int32), list(&Utf8)),
        ] {
            assert_eq!(both(&from, &to), (true, true), "{from} to {to}");
        }
        for (from, to) in [
            (Boolean, Int32),
            (Int32, Boolean),
            (Date32, Int32),
            (Int32, Date32),
            (Binary, Int32),
            (Int32, Binary),
            (Int32, Null),
            (Int32, list(&Int32)),
            (list(&Int32), Utf8),
            (list(&Utf8), list(&Int32)),
            (strukt("b", &Int32), strukt("a", &Int32)),
        ] {
            assert_eq!(both(&from, &to), (false, false), "{from} to {to}");
        }
        // Only ANSI mode allows these.
        for (from, to) in [
            (list(&Float64), list(&Int32)),
            (strukt("a", &Int64), strukt("a", &Int32)),
        ] {
            assert_eq!(both(&from, &to), (false, true), "{from} to {to}");
        }
    }
}
