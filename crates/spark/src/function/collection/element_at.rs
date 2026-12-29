// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, MapArray, OffsetSizeTrait, Scalar, UInt64Array,
    UInt64Builder, make_comparator, new_null_array,
};
use arrow::compute::kernels::cmp::eq;
use arrow::compute::{SortOptions, take};
use arrow::datatypes::{ArrowNativeType, DataType, Field, FieldRef, Fields, Int32Type};
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, ScalarValue, exec_err, internal_err, plan_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_macros::user_doc;

use crate::EvalMode;
use crate::function::error_utils::INVALID_INDEX_OF_ZERO_ERROR;
use crate::function::float_normalize::normalize_array;
use crate::function::nullability::{SparkNullability, spark_nullability};
use crate::function::type_coercion::{spark_sql_type, tightest_common_arg_type};

/// Spark's `ElementAt` is null-intolerant. Its `nullable` is `true` for a map, and for an array
/// depends on ANSI mode and on the value of a literal index. ANSI mode is not known when the
/// return field is computed, so this is always nullable.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant_always_nullable();

/// Spark-compatible `element_at` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#element_at>
#[user_doc(
    doc_section(label = "Array Functions"),
    description = "Returns the element of an array at a 1-based index, or the value of a map for a key. \
        The DataFusion built-in `element_at` only accepts a map, and returns a list of the matching value. \
        A negative index counts from the end of the array, and an index of 0 is an error. \
        An index past either end of the array is an error if \
        `datafusion.execution.enable_ansi_mode` is on, and returns NULL if it is off. \
        A key that is not in the map returns NULL in both modes. \
        For floating point keys, also inside arrays and structs, NaN is equal to NaN and -0.0 is equal to 0.0. \
        The map key and the key are cast to their tightest common type: numbers widen, and a date widens to a \
        timestamp. Other combinations are an error, for example a string and a number, or two different decimals. \
        Struct keys whose field types differ are an error with ANSI mode off, and widen with ANSI mode on.",
    syntax_example = "element_at(array, index)\nelement_at(map, key)",
    sql_example = r#"```sql
> SELECT element_at(array(1, 2, 3), 2);
2
> SELECT element_at(array(1, 2, 3), -1);
3
> SELECT element_at(map_from_arrays(array(1, 2), array('a', 'b')), 2);
b
```"#,
    argument(
        name = "array",
        description = "Array or map expression. NULL returns NULL."
    ),
    argument(
        name = "index",
        description = "For an array, an index of any integer type (cast to INT). For a map, the key to look up. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkElementAt {
    signature: Signature,
    ansi_mode: bool,
}

impl Default for SparkElementAt {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkElementAt {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
            ansi_mode: false,
        }
    }
}

impl ScalarUDFImpl for SparkElementAt {
    fn name(&self) -> &str {
        "element_at"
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
        (ansi_mode != self.ansi_mode).then(|| {
            ScalarUDF::from(Self {
                ansi_mode,
                ..Self::new()
            })
        })
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [container, key] = take_function_args(self.name(), arg_types)?;
        coerce_container_and_key(container, key, self.ansi_mode)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        element_at(&args, EvalMode::from_config(&args.config_options))
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

/// Spark-compatible `try_element_at` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#try_element_at>
#[user_doc(
    doc_section(label = "Array Functions"),
    description = "Returns the element of an array at a 1-based index, or the value of a map for a key, like `element_at`, \
        but an index past either end of the array returns NULL whatever the ANSI mode setting. \
        An index of 0 is still an error. DataFusion has no built-in `try_element_at`.",
    syntax_example = "try_element_at(array, index)\ntry_element_at(map, key)",
    sql_example = r#"```sql
> SELECT try_element_at(array(1, 2, 3), 2);
2
> SELECT try_element_at(array(1, 2, 3), 4);
NULL
```"#,
    argument(
        name = "array",
        description = "Array or map expression. NULL returns NULL."
    ),
    argument(
        name = "index",
        description = "For an array, an index of any integer type (cast to INT). For a map, the key to look up. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkTryElementAt {
    signature: Signature,
    ansi_mode: bool,
}

impl Default for SparkTryElementAt {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkTryElementAt {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
            ansi_mode: false,
        }
    }
}

impl ScalarUDFImpl for SparkTryElementAt {
    fn name(&self) -> &str {
        "try_element_at"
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
        (ansi_mode != self.ansi_mode).then(|| {
            ScalarUDF::from(Self {
                ansi_mode,
                ..Self::new()
            })
        })
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [container, key] = take_function_args(self.name(), arg_types)?;
        coerce_container_and_key(container, key, self.ansi_mode)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        element_at(&args, EvalMode::Try)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

/// The key and value fields of a map's entries field.
fn key_value_fields(entries: &Field) -> Result<(&FieldRef, &FieldRef)> {
    match entries.data_type() {
        DataType::Struct(fields) if fields.len() == 2 => Ok((&fields[0], &fields[1])),
        other => internal_err!("map entries must be a struct of two fields, got {other}"),
    }
}

fn element_type(arg_types: &[DataType]) -> Result<DataType> {
    let [container, _] = take_function_args("element_at", arg_types)?;
    match container {
        DataType::List(field) | DataType::LargeList(field) => {
            Ok(field.data_type().clone())
        }
        DataType::Map(entries, _) => Ok(key_value_fields(entries)?.1.data_type().clone()),
        other => internal_err!("element_at expects an array or a map, got {other}"),
    }
}

/// Spark's `ElementAt.inputTypes` and `checkInputDataTypes`. The errors name `element_at` for
/// `try_element_at` too, as Spark replaces it with `ElementAt` before checking the types.
fn coerce_container_and_key(
    container: &DataType,
    key: &DataType,
    ansi_mode: bool,
) -> Result<Vec<DataType>> {
    let container = match container {
        DataType::List(field) | DataType::FixedSizeList(field, _) => {
            DataType::List(Arc::clone(field))
        }
        DataType::LargeList(_) => container.clone(),
        DataType::Map(entries, sorted) => {
            return coerce_map_and_key(container, entries, *sorted, key, ansi_mode);
        }
        other => {
            return plan_err!(
                "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The first parameter of `element_at` \
                 requires the (\"ARRAY\" or \"MAP\") type, however it has the type \"{}\". \
                 SQLSTATE: 42K09",
                spark_sql_type(other)
            );
        }
    };
    // Spark takes an INT index and rejects BIGINT. DataFusion types bare integer literals as
    // BIGINT, so accept every integer type and cast to INT. A value outside the INT range then
    // fails the cast.
    if !key.is_integer() {
        return plan_err!(
            "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The second parameter of `element_at` \
             requires the \"INT\" type, however it has the type \"{}\". SQLSTATE: 42K09",
            spark_sql_type(key)
        );
    }
    Ok(vec![container, DataType::Int32])
}

/// Widens the map key and the lookup key to their tightest common type.
fn coerce_map_and_key(
    map: &DataType,
    entries: &Field,
    sorted: bool,
    key: &DataType,
    ansi_mode: bool,
) -> Result<Vec<DataType>> {
    let (key_field, value_field) = key_value_fields(entries)?;
    // `ElementAt` uses the non-ANSI `TypeCoercion.findTightestCommonType` in both modes.
    let common = tightest_common_arg_type(key_field.data_type(), key, ansi_mode);
    let Some(common) = common else {
        return plan_err!(
            "[DATATYPE_MISMATCH.MAP_FUNCTION_DIFF_TYPES] Input to `element_at` should \
             have been \"MAP\" followed by a value with same key type, but it's \
             [\"{}\", \"{}\"]. SQLSTATE: 42K09",
            spark_sql_type(map),
            spark_sql_type(key)
        );
    };
    let key_field = key_field.as_ref().clone().with_data_type(common.clone());
    let fields = Fields::from(vec![Arc::new(key_field), Arc::clone(value_field)]);
    let entries = entries.clone().with_data_type(DataType::Struct(fields));
    Ok(vec![DataType::Map(Arc::new(entries), sorted), common])
}

/// An argument that is either one value per row, or a single value for every row. A literal
/// array or map is not repeated for each row.
struct Argument {
    array: ArrayRef,
    is_scalar: bool,
}

impl Argument {
    fn try_new(value: &ColumnarValue) -> Result<Self> {
        Ok(match value {
            ColumnarValue::Array(array) => Self {
                array: Arc::clone(array),
                is_scalar: false,
            },
            ColumnarValue::Scalar(scalar) => Self {
                array: scalar.to_array_of_size(1)?,
                is_scalar: true,
            },
        })
    }

    /// The index in `array` of the value for `row`.
    fn index(&self, row: usize) -> usize {
        if self.is_scalar { 0 } else { row }
    }
}

fn element_at(args: &ScalarFunctionArgs, eval_mode: EvalMode) -> Result<ColumnarValue> {
    let [container, key] = take_function_args("element_at", &args.args)?;
    let (container, key) = (Argument::try_new(container)?, Argument::try_new(key)?);
    let all_scalar = container.is_scalar && key.is_scalar;
    let num_rows = if all_scalar { 1 } else { args.number_rows };

    let result = match container.array.data_type() {
        DataType::List(_) => array_element::<i32>(&container, &key, num_rows, eval_mode)?,
        DataType::LargeList(_) => {
            array_element::<i64>(&container, &key, num_rows, eval_mode)?
        }
        DataType::Map(_, _) => map_value(&container, &key, num_rows)?,
        other => {
            return internal_err!("element_at expects an array or a map, got {other}");
        }
    };

    if all_scalar {
        Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
            &result, 0,
        )?))
    } else {
        Ok(ColumnarValue::Array(result))
    }
}

fn array_element<O: OffsetSizeTrait>(
    container: &Argument,
    index: &Argument,
    num_rows: usize,
    eval_mode: EvalMode,
) -> Result<ArrayRef> {
    let Some(indexes) = index.array.as_primitive_opt::<Int32Type>() else {
        return internal_err!(
            "element_at expects an Int32 index, got {}",
            index.array.data_type()
        );
    };
    let list = container.array.as_list::<O>();
    let offsets = list.value_offsets();
    let mut indices = UInt64Builder::with_capacity(num_rows);
    for row in 0..num_rows {
        let (list_row, index_row) = (container.index(row), index.index(row));
        // A NULL array or index gives NULL before the index is checked.
        if list.is_null(list_row) || indexes.is_null(index_row) {
            indices.append_null();
            continue;
        }
        let start = offsets[list_row].as_usize();
        let len = offsets[list_row + 1].as_usize() - start;
        let position = resolve_index(indexes.value(index_row), len, eval_mode)?;
        indices.append_option(position.map(|position| (start + position) as u64));
    }
    let indices = indices.finish();
    Ok(take(list.values(), &indices, None)?)
}

/// The 0-based position of a 1-based, possibly negative, `index`, or `None` if it is past
/// either end of the array and `eval_mode` is not ANSI.
fn resolve_index(index: i32, len: usize, eval_mode: EvalMode) -> Result<Option<usize>> {
    if index == 0 {
        return exec_err!("{INVALID_INDEX_OF_ZERO_ERROR}");
    }
    // Spark computes `Math.abs(index)`, which overflows for the smallest INT and makes it fail
    // with a Java `ArrayIndexOutOfBoundsException`. Here that index is out of bounds like any
    // other.
    let distance = index.unsigned_abs() as usize;
    if distance > len {
        if eval_mode == EvalMode::Ansi {
            return exec_err!(
                "[INVALID_ARRAY_INDEX_IN_ELEMENT_AT] The index {index} is out of bounds. The array has {len} elements. Use `try_element_at` to tolerate accessing element at invalid index and return NULL instead. SQLSTATE: 22003"
            );
        }
        return Ok(None);
    }
    Ok(Some(if index > 0 {
        distance - 1
    } else {
        len - distance
    }))
}

fn map_value(container: &Argument, key: &Argument, num_rows: usize) -> Result<ArrayRef> {
    let map = container.array.as_map();
    let offsets = map.value_offsets();
    // Only the entries that this (possibly sliced) map refers to are compared.
    let base = offsets[0].as_usize();
    let len = offsets[offsets.len() - 1].as_usize() - base;
    // There is nothing to find without entries, or with a key of the NULL type, which `map()`
    // has and which the comparison kernels do not support.
    if len == 0 || key.array.data_type().is_null() {
        return Ok(new_null_array(map.value_type(), num_rows));
    }
    if map.key_type() != key.array.data_type() {
        return internal_err!(
            "element_at expects the key type {} to match the map key type {}",
            key.array.data_type(),
            map.key_type()
        );
    }
    // Canonicalize NaN and -0.0 at any depth, so that the comparisons follow Spark's float
    // equality.
    let map_keys = normalize_array(&map.keys().slice(base, len))?;
    let lookup = normalize_array(&key.array)?;

    let indices = if key.is_scalar && !map_keys.data_type().is_nested() {
        // The common case of a literal key is one vectorized comparison.
        let (matches, nulls) = eq(&map_keys, &Scalar::new(lookup))?.into_parts();
        let matches = match nulls {
            Some(nulls) => &matches & nulls.inner(),
            None => matches,
        };
        find_entries(map, container, key, num_rows, |entry, _| {
            matches.value(entry - base)
        })
    } else {
        // The comparator treats NULLs nested inside the keys as equal, as Spark does.
        let cmp = make_comparator(&map_keys, &lookup, SortOptions::default())?;
        find_entries(map, container, key, num_rows, |entry, key_row| {
            cmp(entry - base, key_row).is_eq()
        })
    };
    Ok(take(map.values(), &indices, None)?)
}

/// For each row, the index in the map's entries of the first one whose key matches.
/// `matches` takes the index of an entry and the index of the lookup key.
fn find_entries(
    map: &MapArray,
    container: &Argument,
    key: &Argument,
    num_rows: usize,
    matches: impl Fn(usize, usize) -> bool,
) -> UInt64Array {
    let offsets = map.value_offsets();
    (0..num_rows)
        .map(|row| {
            let (map_row, key_row) = (container.index(row), key.index(row));
            if map.is_null(map_row) || key.array.is_null(key_row) {
                return None;
            }
            (offsets[map_row].as_usize()..offsets[map_row + 1].as_usize())
                .find(|&entry| matches(entry, key_row))
                .map(|entry| entry as u64)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int32Array, ListArray, StringArray, StructArray};
    use arrow::buffer::{NullBuffer, OffsetBuffer};

    fn invoke(
        udf: impl ScalarUDFImpl + 'static,
        args: Vec<ColumnarValue>,
        number_rows: usize,
        ansi_mode: bool,
    ) -> Result<ColumnarValue> {
        let udf = ScalarUDF::from(udf);
        let arg_types: Vec<_> = args.iter().map(|a| a.data_type()).collect();
        let return_type = udf.return_type(&arg_types)?;
        let mut config = ConfigOptions::default();
        config.execution.enable_ansi_mode = ansi_mode;
        udf.invoke_with_args(ScalarFunctionArgs {
            arg_fields: arg_types
                .into_iter()
                .map(|t| Arc::new(Field::new("arg", t, true)))
                .collect(),
            args,
            number_rows,
            return_field: Arc::new(Field::new("r", return_type, true)),
            config_options: Arc::new(config),
        })
    }

    fn lists() -> ListArray {
        ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
            Some(vec![Some(9)]),
            Some(vec![Some(1), Some(2), Some(3)]),
            Some(vec![]),
            None,
            Some(vec![Some(4), None]),
        ])
    }

    fn int_array(value: ColumnarValue) -> Int32Array {
        let array = value.into_array(1).unwrap();
        array.as_primitive::<Int32Type>().clone()
    }

    #[test]
    fn sliced_list() {
        let list = ColumnarValue::Array(Arc::new(lists().slice(1, 4)));
        let index = ColumnarValue::Array(Arc::new(Int32Array::from(vec![-1, 1, 0, 1])));
        let result = invoke(SparkElementAt::new(), vec![list, index], 4, false).unwrap();
        assert_eq!(
            int_array(result),
            Int32Array::from(vec![Some(3), None, None, Some(4)])
        );
    }

    #[test]
    fn smallest_index_is_out_of_bounds() {
        let args = || {
            vec![
                ColumnarValue::Array(Arc::new(lists().slice(1, 1))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(i32::MIN))),
            ]
        };
        let err = invoke(SparkElementAt::new(), args(), 1, true).unwrap_err();
        assert!(
            err.to_string()
                .contains("[INVALID_ARRAY_INDEX_IN_ELEMENT_AT] The index -2147483648")
        );
        let result = invoke(SparkTryElementAt::new(), args(), 1, true).unwrap();
        assert_eq!(int_array(result), Int32Array::from(vec![None]));
    }

    /// `{x: 0}`, `{a: 1, b: 2, a: 3}`, NULL over the entry `{a: 4}`, `{b: NULL}`
    fn maps() -> MapArray {
        let keys = StringArray::from(vec!["x", "a", "b", "a", "a", "b"]);
        let values =
            Int32Array::from(vec![Some(0), Some(1), Some(2), Some(3), Some(4), None]);
        let fields = Fields::from(vec![
            Field::new("key", DataType::Utf8, false),
            Field::new("value", DataType::Int32, true),
        ]);
        let entries = StructArray::new(
            fields.clone(),
            vec![Arc::new(keys), Arc::new(values)],
            None,
        );
        MapArray::new(
            Arc::new(Field::new("entries", DataType::Struct(fields), false)),
            OffsetBuffer::new(vec![0, 1, 4, 5, 6].into()),
            entries,
            Some(NullBuffer::from(vec![true, true, false, true])),
            false,
        )
    }

    /// The first of duplicate keys wins, and the entries under a NULL map are ignored.
    #[test]
    fn sliced_map() {
        let map = || ColumnarValue::Array(Arc::new(maps().slice(1, 3)));
        let expected = Int32Array::from(vec![Some(1), None, None]);

        let literal = ColumnarValue::Scalar(ScalarValue::from("a"));
        let result =
            invoke(SparkElementAt::new(), vec![map(), literal], 3, true).unwrap();
        assert_eq!(int_array(result), expected);

        let column = ColumnarValue::Array(Arc::new(StringArray::from(vec!["a"; 3])));
        let result = invoke(SparkElementAt::new(), vec![map(), column], 3, true).unwrap();
        assert_eq!(int_array(result), expected);
    }

    #[test]
    fn literal_map_with_key_column() {
        let map = ScalarValue::try_from_array(&maps(), 1).unwrap();
        let keys = StringArray::from(vec![Some("b"), None, Some("z"), Some("a")]);
        let args = vec![
            ColumnarValue::Scalar(map),
            ColumnarValue::Array(Arc::new(keys)),
        ];
        let result = invoke(SparkElementAt::new(), args, 4, true).unwrap();
        assert_eq!(
            int_array(result),
            Int32Array::from(vec![Some(2), None, None, Some(1)])
        );
    }
}
