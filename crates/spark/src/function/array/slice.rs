// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::array::{Array, ArrayRef, Int64Builder};
use arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::cast::{as_int64_array, as_list_array};
use datafusion_common::utils::ListCoercion;
use datafusion_common::{
    Result, ScalarValue, exec_err, internal_err, utils::take_function_args,
};
use datafusion_expr::{
    ArrayFunctionArgument, ArrayFunctionSignature, ColumnarValue, Documentation,
    ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, TypeSignature,
    Volatility,
};
use datafusion_functions_nested::extract::array_slice_udf;
use datafusion_macros::user_doc;
use std::sync::Arc;

use crate::function::nullability::{SparkNullability, spark_nullability};

/// Spark's `Slice` is a null-intolerant `TernaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `slice` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#slice>
#[user_doc(
    doc_section(label = "Array Functions"),
    description = "Returns the part of array `x` that starts at `start` and is at most `length` elements long. \
        Unlike DataFusion's `array_slice`, the third argument is a length, not an end index. \
        Positions are 1-based, and a negative `start` counts from the end of the array (-1 is the last element). \
        A `start` past the end, or one that counts back past the first element, returns an empty array, \
        and a `length` that runs past the end is clamped. \
        A `start` of 0 or a negative `length` is an error. Returns NULL if any argument is NULL.",
    syntax_example = "slice(x, start, length)",
    sql_example = r#"```sql
> SELECT slice(array(1, 2, 3, 4), 2, 2);
[2, 3]
> SELECT slice(array(1, 2, 3, 4), -2, 2);
[3, 4]
> SELECT slice(array(1, 2, 3, 4), 100, 2);
[]
```"#,
    argument(name = "x", description = "Array to slice. NULL returns NULL."),
    argument(
        name = "start",
        description = "Integer start position, 1-based. A negative value counts from the end of the array. 0 is an error."
    ),
    argument(
        name = "length",
        description = "Integer maximum number of elements to return. A negative value is an error."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkSlice {
    signature: Signature,
}

impl Default for SparkSlice {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkSlice {
    pub fn new() -> Self {
        Self {
            signature: Signature {
                type_signature: TypeSignature::ArraySignature(
                    ArrayFunctionSignature::Array {
                        arguments: vec![
                            ArrayFunctionArgument::Array,
                            ArrayFunctionArgument::Index,
                            ArrayFunctionArgument::Index,
                        ],
                        array_coercion: Some(ListCoercion::FixedSizedListToList),
                    },
                ),
                volatility: Volatility::Immutable,
                parameter_names: None,
            },
        }
    }
}

impl ScalarUDFImpl for SparkSlice {
    fn name(&self) -> &str {
        "slice"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let data_type = match args.arg_fields[0].data_type() {
            DataType::Null => {
                DataType::List(Arc::new(Field::new_list_field(DataType::Null, true)))
            }
            dt => dt.clone(),
        };

        Ok(NULLABILITY.return_field("slice", data_type, args.arg_fields))
    }

    spark_nullability!(NULLABILITY);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(
        &self,
        mut func_args: ScalarFunctionArgs,
    ) -> Result<ColumnarValue> {
        if func_args.args[0].data_type() == DataType::Null {
            return Ok(ColumnarValue::Scalar(ScalarValue::new_null_list(
                DataType::Null,
                true,
                1,
            )));
        }

        let array_len = func_args
            .args
            .iter()
            .find_map(|arg| match arg {
                ColumnarValue::Array(array) => Some(array.len()),
                _ => None,
            })
            .unwrap_or(func_args.number_rows);

        let arrays = func_args
            .args
            .iter()
            .map(|arg| match arg {
                ColumnarValue::Array(array) => Ok(Arc::clone(array)),
                ColumnarValue::Scalar(scalar) => scalar.to_array_of_size(array_len),
            })
            .collect::<Result<Vec<_>>>()?;

        let (start, end) = calculate_start_end(&arrays)?;

        array_slice_udf().invoke_with_args(ScalarFunctionArgs {
            args: vec![
                func_args.args.swap_remove(0),
                ColumnarValue::Array(start),
                ColumnarValue::Array(end),
            ],
            arg_fields: func_args.arg_fields,
            number_rows: func_args.number_rows,
            return_field: func_args.return_field,
            config_options: func_args.config_options,
        })
    }
}

fn calculate_start_end(args: &[ArrayRef]) -> Result<(ArrayRef, ArrayRef)> {
    let [values, start, length] = take_function_args("slice", args)?;

    let values_len = values.len();

    let start = as_int64_array(&start)?;
    let length = as_int64_array(&length)?;

    let values = as_list_array(values)?;

    let mut adjusted_start = Int64Builder::with_capacity(values_len);
    let mut end = Int64Builder::with_capacity(values_len);

    for row in 0..values_len {
        if values.is_null(row) || start.is_null(row) || length.is_null(row) {
            adjusted_start.append_null();
            end.append_null();
            continue;
        }
        let start = start.value(row);
        let length = length.value(row);
        let value_length = values.value_length(row) as i64;

        // Spark casts both arguments to INT, so a BIGINT outside the INT range
        // is an error there (CAST_OVERFLOW with ANSI mode on). Without ANSI mode
        // the cast wraps, so an error is closer to Spark than a clamped slice.
        if i32::try_from(start).is_err() || i32::try_from(length).is_err() {
            return exec_err!(
                "Start index and length must fit in a 32-bit integer, but got start {} and length {}",
                start,
                length
            );
        }
        if start == 0 {
            return exec_err!("Start index must not be zero");
        }
        if length < 0 {
            return exec_err!("Length must be non-negative, but got {}", length);
        }

        let adjusted_start_value = if start < 0 {
            start + value_length + 1
        } else {
            start
        };

        // Spark returns an empty array when the adjusted start lands before
        // position 1 (e.g. slice([1], -2, 2)) or past the end of the array.
        // array_slice would otherwise treat 0 the same as 1 and return the
        // first element.
        if adjusted_start_value < 1 || adjusted_start_value > value_length {
            adjusted_start.append_value(1);
            end.append_value(0);
            continue;
        }

        // Clamp the length to the remaining elements, as Spark does. This keeps
        // the end index within the row, so it cannot exceed the i32 range that
        // array_slice accepts.
        let remaining = value_length - adjusted_start_value + 1;
        adjusted_start.append_value(adjusted_start_value);
        end.append_value(adjusted_start_value + length.min(remaining) - 1);
    }

    Ok((Arc::new(adjusted_start.finish()), Arc::new(end.finish())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int64Array, ListArray, NullArray};
    use arrow::datatypes::{Field, Int32Type};
    use datafusion_common::ScalarValue;
    use datafusion_common::cast::as_list_array;
    use datafusion_expr::ReturnFieldArgs;

    #[test]
    fn test_spark_slice_function_when_input_is_null() {
        let slice = SparkSlice::new();
        let arg_fields: Vec<Arc<Field>> = vec![
            Arc::new(Field::new("a", DataType::Null, true)),
            Arc::new(Field::new("s", DataType::Int64, true)),
            Arc::new(Field::new("l", DataType::Int64, true)),
        ];
        let out = slice
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &arg_fields,
                scalar_arguments: &[],
            })
            .unwrap();
        assert_eq!(
            out.data_type(),
            &DataType::List(Arc::new(Field::new_list_field(DataType::Null, true)))
        );
    }

    #[test]
    fn test_calculate_start_end_clamps_large_length() {
        let values = ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
            Some(vec![Some(1), Some(2), Some(3)]),
            Some(vec![Some(4)]),
        ]);
        let values: ArrayRef = Arc::new(values);
        let start: ArrayRef = Arc::new(Int64Array::from(vec![2, i64::from(i32::MAX)]));
        let length: ArrayRef = Arc::new(Int64Array::from(vec![i64::from(i32::MAX), 2]));

        let (start, end) = calculate_start_end(&[values, start, length]).unwrap();
        let start = as_int64_array(&start).unwrap();
        let end = as_int64_array(&end).unwrap();

        // Row 0: the length is clamped to the 2 remaining elements.
        assert_eq!((start.value(0), end.value(0)), (2, 3));
        // Row 1: a start past the end becomes an empty slice.
        assert_eq!((start.value(1), end.value(1)), (1, 0));
    }

    #[test]
    fn test_calculate_start_end_rejects_arguments_outside_i32() {
        let values: ArrayRef =
            Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
                Some(vec![Some(1), Some(2), Some(3)]),
            ]));
        let in_range: ArrayRef = Arc::new(Int64Array::from(vec![2]));

        for out_of_range in [i64::MAX, i64::from(i32::MAX) + 1, i64::from(i32::MIN) - 1] {
            let out_of_range: ArrayRef = Arc::new(Int64Array::from(vec![out_of_range]));
            let as_length = calculate_start_end(&[
                Arc::clone(&values),
                Arc::clone(&in_range),
                Arc::clone(&out_of_range),
            ]);
            let as_start = calculate_start_end(&[
                Arc::clone(&values),
                out_of_range,
                Arc::clone(&in_range),
            ]);
            for result in [as_length, as_start] {
                let err = result.unwrap_err().to_string();
                assert!(err.contains("must fit in a 32-bit integer"), "{err}");
            }
        }
    }

    #[test]
    fn test_spark_slice_function_when_input_array_is_null() {
        let input_args = vec![
            ColumnarValue::Array(Arc::new(NullArray::new(1))),
            ColumnarValue::Scalar(ScalarValue::Int64(Some(1))),
            ColumnarValue::Scalar(ScalarValue::Int64(Some(3))),
        ];

        let args = ScalarFunctionArgs {
            args: input_args,
            arg_fields: vec![Arc::new(Field::new("item", DataType::Null, true))],
            number_rows: 1,
            return_field: Arc::new(Field::new(
                "slice",
                DataType::List(Arc::new(Field::new_list_field(DataType::Null, true))),
                true,
            )),
            config_options: Arc::new(Default::default()),
        };
        let slice = SparkSlice::new();
        let result = slice.invoke_with_args(args).unwrap();
        let arr = result.to_array(1).unwrap();
        let list = as_list_array(&arr).unwrap();
        assert_eq!(
            arr.data_type(),
            &DataType::List(Arc::new(Field::new_list_field(DataType::Null, true)))
        );
        assert!(list.is_null(0));
    }
}
