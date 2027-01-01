// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::datatypes::{DataType, Field};
use datafusion_common::arrow::datatypes::FieldRef;
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::ReturnFieldArgs;
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_functions::string::concat::ConcatFunc;
use datafusion_functions_nested::concat::ArrayConcat;
use datafusion_macros::user_doc;
use std::sync::Arc;

use crate::function::null_utils::{
    NullMaskResolution, apply_null_mask, compute_null_mask,
};
use crate::function::type_coercion::{DiffTypesList, merge_arg_types};

/// Spark-compatible `concat` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#concat>
#[user_doc(
    doc_section(label = "String Functions"),
    description = "Concatenates the arguments into a single string, binary if all arguments are binary, \
        or array if all arguments are arrays. The elements of arrays are coerced to a common type, as in `array`, \
        and NULL elements are kept. Mixing an array with any other type, including an untyped NULL, is an error. \
        Returns NULL if any argument is NULL, whereas DataFusion's `concat` skips NULL arguments. \
        Unlike DataFusion's `concat`, it also accepts zero arguments and then returns an empty string.",
    syntax_example = "concat([expr1[, ..., exprN]])",
    sql_example = r#"```sql
> SELECT concat('Spark', 'SQL');
SparkSQL
> SELECT concat('Spark', 'SQL', NULL);
NULL
> SELECT concat();
-- empty string
> SELECT concat(array(1, 2, 3), array(4, 5), array(6));
[1, 2, 3, 4, 5, 6]
```"#,
    argument(
        name = "expr",
        description = "String, binary or array expressions to concatenate. Any NULL makes the result NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkConcat {
    signature: Signature,
    /// Whether to coerce the elements of arrays as Spark's `AnsiTypeCoercion` does, rather
    /// than `TypeCoercion`.
    ansi_mode: bool,
}

impl Default for SparkConcat {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkConcat {
    pub fn new() -> Self {
        Self::new_with_ansi_mode(false)
    }

    fn new_with_ansi_mode(ansi_mode: bool) -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
            ansi_mode,
        }
    }
}

impl ScalarUDFImpl for SparkConcat {
    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn name(&self) -> &str {
        "concat"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        spark_concat(args)
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if arg_types.is_empty() {
            // Spark semantics: allow concat with zero arguments
            Ok(vec![])
        } else if arg_types.iter().any(DataType::is_list) {
            // Spark widens arrays only with each other, and casts every atomic argument,
            // even an untyped NULL, to a string, so mixing the two is an error.
            let arg_types: Vec<DataType> = arg_types
                .iter()
                .map(|t| match t {
                    // `array_concat` only returns these two layouts
                    DataType::ListView(f) | DataType::FixedSizeList(f, _) => {
                        DataType::List(Arc::clone(f))
                    }
                    DataType::LargeListView(f) => DataType::LargeList(Arc::clone(f)),
                    t if t.is_nested() => t.clone(),
                    _ => DataType::Utf8,
                })
                .collect();
            merge_arg_types(
                self.name(),
                &arg_types,
                0..arg_types.len(),
                self.ansi_mode,
                DiffTypesList::Alternatives,
            )
        } else {
            // Use concat coercion rules
            ConcatFunc::new().coerce_types(arg_types)
        }
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let ansi_mode = config.execution.enable_ansi_mode;
        (ansi_mode != self.ansi_mode)
            .then(|| ScalarUDF::from(Self::new_with_ansi_mode(ansi_mode)))
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        datafusion_common::internal_err!(
            "return_type should not be called for Spark concat"
        )
    }
    fn return_field_from_args(&self, args: ReturnFieldArgs<'_>) -> Result<FieldRef> {
        // Spark semantics: concat returns NULL if ANY input is NULL
        let nullable = args.arg_fields.iter().any(|f| f.is_nullable());

        let arg_types: Vec<DataType> = args
            .arg_fields
            .iter()
            .map(|f| f.data_type().clone())
            .collect();
        let dt = if arg_types.iter().any(DataType::is_list) {
            // `coerce_types` gives all arrays the same type
            self.coerce_types(&arg_types)?.swap_remove(0)
        } else {
            ConcatFunc::new().return_type(&arg_types)?
        };

        Ok(Arc::new(Field::new("concat", dt.clone(), nullable)))
    }
}

/// Concatenates strings or arrays, returning NULL if any input is NULL
/// This is a Spark-specific wrapper around DataFusion's concat and array_concat that returns
/// NULL if any argument is NULL (Spark behavior), whereas DataFusion's functions ignore NULLs.
fn spark_concat(args: ScalarFunctionArgs) -> Result<ColumnarValue> {
    let ScalarFunctionArgs {
        args: arg_values,
        arg_fields,
        number_rows,
        return_field,
        config_options,
    } = args;

    // Handle zero-argument case: return empty string
    if arg_values.is_empty() {
        let return_type = return_field.data_type();
        return Ok(ColumnarValue::Scalar(ScalarValue::new_default(
            return_type,
        )?));
    }

    // Step 1: Check for NULL mask in incoming args
    let null_mask = compute_null_mask(&arg_values);

    // If all scalars and any is NULL, return NULL immediately
    if matches!(null_mask, NullMaskResolution::ReturnNull) {
        let return_type = return_field.data_type();
        return Ok(ColumnarValue::Scalar(ScalarValue::try_new_null(
            return_type,
        )?));
    }

    // Step 2: Delegate to DataFusion's concat or array_concat
    let return_type = return_field.data_type().clone();
    let arg_values = if return_type.is_list() {
        // A caller that skips coercion, such as Comet, can pass arrays whose types differ,
        // for example in the nullability of nested fields
        arg_values
            .iter()
            .map(|arg| arg.cast_to(&return_type, None))
            .collect::<Result<_>>()?
    } else {
        arg_values
    };
    let func_args = ScalarFunctionArgs {
        args: arg_values,
        arg_fields,
        number_rows,
        return_field,
        config_options,
    };
    let result = if return_type.is_list() {
        ArrayConcat::new().invoke_with_args(func_args)?
    } else {
        ConcatFunc::new().invoke_with_args(func_args)?
    };

    // Step 3: Apply NULL mask to result
    apply_null_mask(result, null_mask, &return_type)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::utils::test::test_scalar_function;
    use arrow::array::{Array, ArrayRef, Int32Array, ListArray, StringArray};
    use arrow::buffer::OffsetBuffer;

    #[test]
    fn test_concat_basic() -> Result<()> {
        test_scalar_function!(
            SparkConcat::new(),
            vec![
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("Spark".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("SQL".to_string()))),
            ],
            Ok(Some("SparkSQL")),
            &str,
            DataType::Utf8,
            StringArray
        );
        Ok(())
    }

    #[test]
    fn test_concat_with_null() -> Result<()> {
        test_scalar_function!(
            SparkConcat::new(),
            vec![
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("Spark".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("SQL".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Utf8(None)),
            ],
            Ok(None),
            &str,
            DataType::Utf8,
            StringArray
        );
        Ok(())
    }

    #[test]
    fn test_spark_concat_return_field_non_nullable() -> Result<()> {
        let func = SparkConcat::new();

        let fields = vec![
            Arc::new(Field::new("a", DataType::Utf8, false)),
            Arc::new(Field::new("b", DataType::Utf8, false)),
        ];

        let args = ReturnFieldArgs {
            arg_fields: &fields,
            scalar_arguments: &[],
        };

        let field = func.return_field_from_args(args)?;

        assert!(
            !field.is_nullable(),
            "Expected concat result to be non-nullable when all inputs are non-nullable"
        );

        Ok(())
    }
    #[test]
    fn test_spark_concat_return_field_nullable() -> Result<()> {
        let func = SparkConcat::new();

        let fields = vec![
            Arc::new(Field::new("a", DataType::Utf8, false)),
            Arc::new(Field::new("b", DataType::Utf8, true)),
        ];

        let args = ReturnFieldArgs {
            arg_fields: &fields,
            scalar_arguments: &[],
        };

        let field = func.return_field_from_args(args)?;

        assert!(
            field.is_nullable(),
            "Expected concat result to be nullable when any input is nullable"
        );

        Ok(())
    }

    /// A one-row array of `values`, whose element field has the given nullability.
    fn one_row(values: ArrayRef, nullable: bool) -> ArrayRef {
        let field = Field::new("element", values.data_type().clone(), nullable);
        let offsets = OffsetBuffer::from_lengths([values.len()]);
        Arc::new(ListArray::new(Arc::new(field), offsets, values, None))
    }

    /// Calls `concat` without `coerce_types`, as a caller such as Comet may.
    fn concat_without_coercion(arrays: Vec<ArrayRef>) -> Result<ArrayRef> {
        let func = SparkConcat::new();
        let arg_fields: Vec<FieldRef> = arrays
            .iter()
            .map(|a| Arc::new(Field::new("a", a.data_type().clone(), false)))
            .collect();
        let return_field = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &arg_fields,
            scalar_arguments: &vec![None; arrays.len()],
        })?;
        let expected_type = return_field.data_type().clone();
        let result = func
            .invoke_with_args(ScalarFunctionArgs {
                args: arrays.into_iter().map(ColumnarValue::Array).collect(),
                arg_fields,
                number_rows: 1,
                return_field,
                config_options: Arc::new(ConfigOptions::default()),
            })?
            .into_array(1)?;
        assert_eq!(result.data_type(), &expected_type);
        Ok(result)
    }

    #[test]
    fn test_concat_arrays_that_differ_in_nullability() -> Result<()> {
        let one: ArrayRef = Arc::new(Int32Array::from(vec![1]));
        let null: ArrayRef = Arc::new(Int32Array::from(vec![None]));
        let both: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), None]));

        let (a, b) = (one_row(one, false), one_row(null, true));
        let result = concat_without_coercion(vec![Arc::clone(&a), Arc::clone(&b)])?;
        assert_eq!(&result, &one_row(Arc::clone(&both), true));

        // The difference can also be in the type of the elements
        let result = concat_without_coercion(vec![one_row(a, false), one_row(b, false)])?;
        let elements = ListArray::new(
            Arc::new(Field::new("element", DataType::Int32, true)),
            OffsetBuffer::from_lengths([1, 1]),
            both,
            None,
        );
        assert_eq!(&result, &one_row(Arc::new(elements), false));
        Ok(())
    }
}
