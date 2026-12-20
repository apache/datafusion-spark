// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::function::type_coercion::spark_sql_type;
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, GenericListArray, Int32Array,
    OffsetSizeTrait, new_null_array,
};
use arrow::buffer::OffsetBuffer;
use arrow::compute::{filter as filter_values, prep_null_mask_filter, take_arrays};
use arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::utils::{list_values, list_values_row_number, take_function_args};
use datafusion_common::{Result, ScalarValue, exec_err, internal_err, plan_err};
use datafusion_expr::{
    ColumnarValue, Documentation, HigherOrderFunctionArgs, HigherOrderReturnFieldArgs,
    HigherOrderSignature, HigherOrderUDFImpl, LambdaParametersProgress, ValueOrLambda,
    Volatility,
};
use datafusion_macros::user_doc;
use std::fmt::Debug;
use std::sync::Arc;

/// Spark-compatible `filter` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#filter>
#[user_doc(
    doc_section(label = "Lambda Functions"),
    description = "Returns the elements of an array for which the function returns true, in \
        their order. Elements for which it returns false or NULL are left out. The function \
        takes the element and, optionally, its index, which starts at 0. It can use columns \
        of the row, and can contain other lambda functions. Returns NULL if the array is \
        NULL. Like Spark, gives an error if the first argument is not an ARRAY, which \
        includes an untyped NULL, or the function does not return a BOOLEAN.",
    syntax_example = "filter(expr, func)",
    sql_example = r#"```sql
> SELECT filter(array(1, 2, 3), x -> x % 2 == 1);
[1, 3]
> SELECT filter(array(0, 2, 3), (x, i) -> x > i);
[2, 3]
> SELECT filter(array(0, NULL, 2, 3, NULL), x -> x IS NOT NULL);
[0, 2, 3]
```"#,
    argument(name = "expr", description = "Array expression."),
    argument(
        name = "func",
        description = "Lambda function that returns a BOOLEAN: `x -> ...` or `(x, i) -> ...`."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkFilter {
    signature: HigherOrderSignature,
}

impl Default for SparkFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkFilter {
    pub fn new() -> Self {
        Self {
            signature: HigherOrderSignature::exact(
                vec![ValueOrLambda::Value(()), ValueOrLambda::Lambda(())],
                Volatility::Immutable,
            ),
        }
    }
}

impl HigherOrderUDFImpl for SparkFilter {
    fn name(&self) -> &str {
        "filter"
    }

    fn signature(&self) -> &HigherOrderSignature {
        &self.signature
    }

    fn coerce_value_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [array] = take_function_args(self.name(), arg_types)?;
        Ok(vec![match array {
            DataType::List(_) | DataType::LargeList(_) => array.clone(),
            DataType::ListView(field) | DataType::FixedSizeList(field, _) => {
                DataType::List(Arc::clone(field))
            }
            DataType::LargeListView(field) => DataType::LargeList(Arc::clone(field)),
            other => {
                return plan_err!(
                    "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The first parameter of \
                     `filter` requires the \"ARRAY\" type, however it has the type \"{}\". \
                     SQLSTATE: 42K09",
                    spark_sql_type(other)
                );
            }
        }])
    }

    fn lambda_parameters(
        &self,
        _step: usize,
        fields: &[ValueOrLambda<FieldRef, Option<FieldRef>>],
    ) -> Result<LambdaParametersProgress> {
        let (array, _) = array_and_lambda(self.name(), fields)?;
        let (DataType::List(element) | DataType::LargeList(element)) = array.data_type()
        else {
            return internal_err!("filter expects a coerced list, got {array}");
        };
        let index = Arc::new(Field::new("index", DataType::Int32, false));
        Ok(LambdaParametersProgress::Complete(vec![vec![
            Arc::clone(element),
            index,
        ]]))
    }

    fn return_field_from_args(
        &self,
        args: HigherOrderReturnFieldArgs,
    ) -> Result<FieldRef> {
        let (array, result) = array_and_lambda(self.name(), args.arg_fields)?;
        if !matches!(result.data_type(), DataType::Boolean | DataType::Null) {
            return plan_err!(
                "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The second parameter of `filter` \
                 requires the \"BOOLEAN\" type, however it has the type \"{}\". SQLSTATE: 42K09",
                spark_sql_type(result.data_type())
            );
        }
        Ok(Arc::new(Field::new(
            self.name(),
            array.data_type().clone(),
            array.is_nullable(),
        )))
    }

    fn invoke_with_args(&self, args: HigherOrderFunctionArgs) -> Result<ColumnarValue> {
        let (array, lambda) = array_and_lambda(self.name(), &args.args)?;
        let array = array.to_array(args.number_rows)?;
        if array.null_count() == array.len() {
            return Ok(ColumnarValue::Array(new_null_array(
                args.return_type(),
                array.len(),
            )));
        }
        let values = list_values(&array)?;
        if values.is_empty() {
            return Ok(ColumnarValue::Array(array));
        }

        let keep = lambda.evaluate(
            &[&|| Ok(Arc::clone(&values)), &|| element_indices(&array)],
            |captures| {
                let rows = list_values_row_number(&array)?;
                Ok(take_arrays(captures, &rows, None)?)
            },
        )?;
        let keep = match keep {
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))) => {
                return Ok(ColumnarValue::Array(array));
            }
            ColumnarValue::Scalar(ScalarValue::Boolean(_) | ScalarValue::Null) => {
                BooleanArray::from(vec![false; values.len()])
            }
            keep => {
                let keep = keep.into_array(values.len())?;
                match keep.data_type() {
                    DataType::Boolean if keep.null_count() > 0 => {
                        prep_null_mask_filter(keep.as_boolean())
                    }
                    DataType::Boolean => keep.as_boolean().clone(),
                    DataType::Null => BooleanArray::from(vec![false; values.len()]),
                    other => return exec_err!("filter expects a BOOLEAN, got {other}"),
                }
            }
        };
        Ok(ColumnarValue::Array(match array.data_type() {
            DataType::List(element) => {
                filter_list(array.as_list::<i32>(), element, &values, &keep)?
            }
            DataType::LargeList(element) => {
                filter_list(array.as_list::<i64>(), element, &values, &keep)?
            }
            other => return internal_err!("filter expects a coerced list, got {other}"),
        }))
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

/// The two arguments of `filter`, in any of the forms that [`HigherOrderUDFImpl`] gets them.
fn array_and_lambda<'a, V: Debug, L: Debug>(
    name: &str,
    args: &'a [ValueOrLambda<V, L>],
) -> Result<(&'a V, &'a L)> {
    match take_function_args(name, args)? {
        [ValueOrLambda::Value(array), ValueOrLambda::Lambda(lambda)] => {
            Ok((array, lambda))
        }
        _ => plan_err!("{name} expects an array and a lambda function"),
    }
}

/// The index of each element in its own list.
fn element_indices(array: &ArrayRef) -> Result<ArrayRef> {
    fn indices<O: OffsetSizeTrait>(list: &GenericListArray<O>) -> ArrayRef {
        let lengths = list.offsets().windows(2).map(|w| (w[1] - w[0]).as_usize());
        Arc::new(Int32Array::from_iter_values(
            lengths.flat_map(|length| 0..length as i32),
        ))
    }
    match array.data_type() {
        DataType::List(_) => Ok(indices(array.as_list::<i32>())),
        DataType::LargeList(_) => Ok(indices(array.as_list::<i64>())),
        other => internal_err!("filter expects a coerced list, got {other}"),
    }
}

/// Keeps the `values` of `list`, which start at its first offset, where `keep` is true.
fn filter_list<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    element: &FieldRef,
    values: &ArrayRef,
    keep: &BooleanArray,
) -> Result<ArrayRef> {
    let base = list.offsets()[0].as_usize();
    let lengths = list.offsets().windows(2).map(|w| {
        let (start, end) = (w[0].as_usize() - base, w[1].as_usize() - base);
        keep.values().slice(start, end - start).count_set_bits()
    });
    let offsets = OffsetBuffer::from_lengths(lengths);
    let values = filter_values(values.as_ref(), keep)?;
    Ok(Arc::new(GenericListArray::<O>::new(
        Arc::clone(element),
        offsets,
        values,
        list.nulls().cloned(),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{LargeListArray, ListArray};
    use arrow::datatypes::Int32Type;

    /// A sliced list, whose offsets do not start at 0.
    #[test]
    fn sliced_lists() -> Result<()> {
        fn check<O: OffsetSizeTrait>(
            list: GenericListArray<O>,
            expected: GenericListArray<O>,
        ) -> Result<()> {
            let list: ArrayRef = Arc::new(list.slice(1, 4));
            let indices = element_indices(&list)?;
            assert_eq!(
                indices.as_primitive::<Int32Type>().values(),
                &[0, 1, 2, 0, 1]
            );
            let (DataType::List(element) | DataType::LargeList(element)) =
                list.data_type()
            else {
                unreachable!()
            };
            let keep = BooleanArray::from(vec![true, false, true, false, true]);
            let values = list_values(&list)?;
            let result = filter_list(list.as_list::<O>(), element, &values, &keep)?;
            assert_eq!(result.as_list::<O>(), &expected);
            Ok(())
        }
        let rows = [
            Some(vec![Some(9), Some(8)]),
            Some(vec![Some(1), Some(2), None]),
            None,
            Some(vec![]),
            Some(vec![Some(4), Some(5)]),
            Some(vec![Some(7)]),
        ];
        let expected = [
            Some(vec![Some(1), None]),
            None,
            Some(vec![]),
            Some(vec![Some(5)]),
        ];
        check(
            ListArray::from_iter_primitive::<Int32Type, _, _>(rows.clone()),
            ListArray::from_iter_primitive::<Int32Type, _, _>(expected.clone()),
        )?;
        check(
            LargeListArray::from_iter_primitive::<Int32Type, _, _>(rows),
            LargeListArray::from_iter_primitive::<Int32Type, _, _>(expected),
        )
    }
}
