// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::function::array::array_extrema::{coerce_array, spark_float_cmp};
use crate::function::float_normalize::normalize_array;
use crate::function::nullability::{SparkNullability, spark_nullability};
use crate::function::type_coercion::spark_sql_type;
use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, BooleanBufferBuilder, GenericListArray,
    OffsetSizeTrait, PrimitiveArray, UInt64Array, make_comparator, new_null_array,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::compute::{SortOptions, take};
use arrow::datatypes::{
    DataType, Date32Type, Decimal128Type, Float32Type, Float64Type, Int8Type, Int16Type,
    Int32Type, Int64Type, TimeUnit, TimestampMicrosecondType,
};
use datafusion_common::{Result, ScalarValue, exec_err, plan_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_macros::user_doc;
use std::cmp::Ordering;
use std::sync::Arc;

/// Spark's `SortArray` is null-intolerant: a NULL array or a NULL order returns NULL.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `sort_array` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#sort_array>
#[user_doc(
    doc_section(label = "Array Functions"),
    description = "Sorts the array in Spark's ordering of its elements. NULL elements come \
        first in ascending order and last in descending order. The sort is stable, so equal \
        elements keep their order. For floating point values, also inside nested arrays and \
        structs, NaN is greater than every other value, including infinity, and -0.0 is equal \
        to 0.0. Strings and binary values compare bytewise. Arrays compare element by element \
        and then by length, and structs compare field by field; NULLs nested inside them sort \
        before other values. Map elements, and elements of the INTERVAL type that has months, \
        days and microseconds, are an error at any depth, as in Spark. DataFusion's built-in `array_sort` differs: it takes the order as strings, puts \
        NULL elements first in descending order too, and orders -0.0 before 0.0. Known \
        difference from Spark: Spark's generated code puts -0.0 before 0.0 when it sorts an \
        array of FLOAT or DOUBLE whose type has no NULL elements in ascending order, and here \
        they keep their order, as in Spark's interpreted evaluation.",
    syntax_example = "sort_array(array[, ascendingOrder])",
    sql_example = r#"```sql
> SELECT sort_array(array('b', 'd', NULL, 'c', 'a'));
[NULL, a, b, c, d]
> SELECT sort_array(array('b', 'd', NULL, 'c', 'a'), false);
[d, c, b, a, NULL]
```"#,
    argument(name = "array", description = "Array expression. NULL returns NULL."),
    argument(
        name = "ascendingOrder",
        description = "Constant BOOLEAN expression: whether to sort in ascending order. The \
            default is true. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkSortArray {
    signature: Signature,
}

impl Default for SparkSortArray {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkSortArray {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for SparkSortArray {
    fn name(&self) -> &str {
        "sort_array"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let (array, order) = match arg_types {
            [array] => (array, None),
            [array, order] => (array, Some(order)),
            _ => {
                return plan_err!(
                    "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION] The `sort_array` requires [1, 2] \
                     parameters but the actual number is {}. SQLSTATE: 42605",
                    arg_types.len()
                );
            }
        };
        let mut coerced = coerce_array(self.name(), std::slice::from_ref(array))?;
        match order {
            None => {}
            Some(DataType::Boolean | DataType::Null) => coerced.push(DataType::Boolean),
            Some(other) => {
                return plan_err!(
                    "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The second parameter of \
                     `sort_array` requires the \"BOOLEAN\" type, however it has the type \
                     \"{}\". SQLSTATE: 42K09",
                    spark_sql_type(other)
                );
            }
        }
        Ok(coerced)
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        Ok(arg_types[0].clone())
    }

    spark_nullability!(NULLABILITY, return_type);

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let array = &args.args[0];
        let ascending = match args.args.get(1) {
            None => Some(true),
            Some(ColumnarValue::Scalar(ScalarValue::Boolean(order))) => *order,
            Some(_) => {
                return exec_err!(
                    "[DATATYPE_MISMATCH.NON_FOLDABLE_INPUT] The input `ascendingOrder` of \
                     `sort_array` should be a foldable \"BOOLEAN\" expression. SQLSTATE: 42K09"
                );
            }
        };
        let Some(ascending) = ascending else {
            return Ok(ColumnarValue::Scalar(ScalarValue::try_new_null(
                args.return_field.data_type(),
            )?));
        };
        match array {
            ColumnarValue::Array(array) => {
                Ok(ColumnarValue::Array(sort_array(array, ascending)?))
            }
            ColumnarValue::Scalar(scalar) => {
                let sorted = sort_array(&scalar.to_array()?, ascending)?;
                Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                    &sorted, 0,
                )?))
            }
        }
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

fn sort_array(array: &ArrayRef, ascending: bool) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::Null => Ok(new_null_array(&DataType::Null, array.len())),
        DataType::List(_) => sort_list(array.as_list::<i32>(), ascending),
        DataType::LargeList(_) => sort_list(array.as_list::<i64>(), ascending),
        other => exec_err!("sort_array does not support type {other}"),
    }
}

fn sort_list<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    ascending: bool,
) -> Result<ArrayRef> {
    macro_rules! primitive {
        ($t:ty, $cmp:expr) => {
            Ok(sort_primitive::<$t, O>(list, ascending, $cmp))
        };
    }
    match list.value_type() {
        // Every element is NULL.
        DataType::Null => Ok(Arc::new(list.clone())),
        DataType::Int8 => primitive!(Int8Type, |a, b| a.cmp(&b)),
        DataType::Int16 => primitive!(Int16Type, |a, b| a.cmp(&b)),
        DataType::Int32 => primitive!(Int32Type, |a, b| a.cmp(&b)),
        DataType::Int64 => primitive!(Int64Type, |a, b| a.cmp(&b)),
        DataType::Float32 => primitive!(Float32Type, spark_float_cmp),
        DataType::Float64 => primitive!(Float64Type, spark_float_cmp),
        DataType::Decimal128(_, _) => primitive!(Decimal128Type, |a, b| a.cmp(&b)),
        DataType::Date32 => primitive!(Date32Type, |a, b| a.cmp(&b)),
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            primitive!(TimestampMicrosecondType, |a, b| a.cmp(&b))
        }
        _ => sort_generic(list, ascending),
    }
}

/// Sorts primitive elements by value. NULL lists become empty ranges.
fn sort_primitive<T, O>(
    list: &GenericListArray<O>,
    ascending: bool,
    cmp: impl Fn(T::Native, T::Native) -> Ordering,
) -> ArrayRef
where
    T: ArrowPrimitiveType,
    O: OffsetSizeTrait,
{
    let values = list.values().as_primitive::<T>();
    let raw = values.values();
    let nulls = values.nulls().filter(|nulls| nulls.null_count() > 0);

    let mut sorted: Vec<T::Native> = Vec::new();
    let mut validity = nulls.map(|_| BooleanBufferBuilder::new(values.len()));
    let mut lengths = Vec::with_capacity(list.len());
    for (row, w) in list.offsets().windows(2).enumerate() {
        if list.is_null(row) {
            lengths.push(0);
            continue;
        }
        let (start, end) = (w[0].as_usize(), w[1].as_usize());
        let len = end - start;
        lengths.push(len);

        let null_count = nulls.map_or(0, |n| n.slice(start, len).null_count());
        let valid_count = len - null_count;
        if let Some(validity) = &mut validity {
            // Spark orders NULL before every value, in both directions.
            if ascending {
                validity.append_n(null_count, false);
                validity.append_n(valid_count, true);
            } else {
                validity.append_n(valid_count, true);
                validity.append_n(null_count, false);
            }
        }
        if ascending {
            sorted.resize(sorted.len() + null_count, T::Native::default());
        }
        let first = sorted.len();
        match nulls {
            Some(nulls) if null_count > 0 => {
                sorted.extend((start..end).filter(|&i| nulls.is_valid(i)).map(|i| raw[i]))
            }
            _ => sorted.extend_from_slice(&raw[start..end]),
        }
        if ascending {
            sorted[first..].sort_by(|a, b| cmp(*a, *b));
        } else {
            sorted[first..].sort_by(|a, b| cmp(*b, *a));
            sorted.resize(sorted.len() + null_count, T::Native::default());
        }
    }

    let validity = validity.map(|mut v| NullBuffer::new(v.finish()));
    let sorted = PrimitiveArray::<T>::new(sorted.into(), validity)
        .with_data_type(values.data_type().clone());
    with_values(list, lengths, Arc::new(sorted))
}

/// Sorts elements of any orderable type. NULL lists become empty ranges.
fn sort_generic<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    ascending: bool,
) -> Result<ArrayRef> {
    let values = list.values();
    let offsets = list.offsets();
    let base = offsets[0].as_usize();
    let values = values.slice(base, offsets[list.len()].as_usize() - base);
    // Compare canonicalized floats, so that NaN is the greatest value and -0.0 equals 0.0 at
    // any depth, but return the original elements.
    let normalized = normalize_array(&values)?;
    // The default options put NULLs first, at any depth, as Spark's ascending order does.
    // Spark's descending order is its exact reverse.
    let cmp = make_comparator(
        normalized.as_ref(),
        normalized.as_ref(),
        SortOptions::default(),
    )?;

    let mut indices: Vec<u64> = Vec::with_capacity(values.len());
    let mut lengths = Vec::with_capacity(list.len());
    for (row, w) in offsets.windows(2).enumerate() {
        if list.is_null(row) {
            lengths.push(0);
            continue;
        }
        let first = indices.len();
        indices.extend((w[0].as_usize() - base) as u64..(w[1].as_usize() - base) as u64);
        let row = &mut indices[first..];
        if ascending {
            row.sort_by(|&a, &b| cmp(a as usize, b as usize));
        } else {
            row.sort_by(|&a, &b| cmp(b as usize, a as usize));
        }
        lengths.push(row.len());
    }
    let sorted = take(values.as_ref(), &UInt64Array::from(indices), None)?;
    Ok(with_values(list, lengths, sorted))
}

/// `list` with other values and list lengths.
fn with_values<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    lengths: Vec<usize>,
    values: ArrayRef,
) -> ArrayRef {
    let (DataType::List(field) | DataType::LargeList(field)) = list.data_type() else {
        unreachable!("a GenericListArray has a list type")
    };
    Arc::new(GenericListArray::<O>::new(
        Arc::clone(field),
        OffsetBuffer::from_lengths(lengths),
        values,
        list.nulls().cloned(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Float64Array, LargeListArray, ListArray, StructArray};
    use arrow::datatypes::{Field, Fields};

    const NAN_1: u64 = 0x7ff8_0000_0000_0001;
    const NAN_2: u64 = 0xfff8_0000_0000_0002;

    fn bits(array: &ArrayRef) -> Vec<Option<u64>> {
        array
            .as_primitive::<Float64Type>()
            .iter()
            .map(|v| v.map(f64::to_bits))
            .collect()
    }

    /// NaNs of either sign are equal and the greatest, zeros of either sign are equal, and
    /// equal elements keep their order in both directions.
    #[test]
    fn floats_sort_stably_in_spark_order() {
        let (nan_1, nan_2) = (f64::from_bits(NAN_1), f64::from_bits(NAN_2));
        let row = vec![
            Some(nan_2),
            Some(0.0),
            None,
            Some(f64::INFINITY),
            Some(-0.0),
            Some(nan_1),
            Some(-1.0),
            Some(0.0),
        ];
        let ascending = [
            None,
            Some(-1.0),
            Some(0.0),
            Some(-0.0),
            Some(0.0),
            Some(f64::INFINITY),
            Some(nan_2),
            Some(nan_1),
        ];
        let descending = [
            Some(nan_2),
            Some(nan_1),
            Some(f64::INFINITY),
            Some(0.0),
            Some(-0.0),
            Some(0.0),
            Some(-1.0),
            None,
        ];
        let flat: ArrayRef = Arc::new(
            ListArray::from_iter_primitive::<Float64Type, _, _>([Some(row.clone())]),
        );
        // The same values as a field of a struct take the generic path. A NULL field sorts as
        // a NULL element does.
        let fields = Fields::from(vec![Field::new("a", DataType::Float64, true)]);
        let structs = StructArray::new(
            fields.clone(),
            vec![Arc::new(Float64Array::from(row))],
            None,
        );
        let nested: ArrayRef = Arc::new(ListArray::new(
            Arc::new(Field::new_list_field(DataType::Struct(fields), true)),
            OffsetBuffer::from_lengths([8]),
            Arc::new(structs),
            None,
        ));
        for (order, expected) in [(true, ascending), (false, descending)] {
            let expected: Vec<_> = expected.iter().map(|v| v.map(f64::to_bits)).collect();
            let sorted = sort_array(&flat, order).unwrap();
            assert_eq!(bits(sorted.as_list::<i32>().values()), expected);
            let sorted = sort_array(&nested, order).unwrap();
            let structs = sorted.as_list::<i32>().values().as_struct();
            assert_eq!(bits(structs.column(0)), expected);
        }
    }

    #[test]
    fn sliced_lists_and_values_under_null_rows() {
        let rows = || {
            [
                Some(vec![Some(9), Some(8)]),
                Some(vec![Some(3), None, Some(1)]),
                None,
                Some(vec![]),
                Some(vec![Some(5), Some(4)]),
                Some(vec![Some(7), Some(6)]),
            ]
        };
        let expected = [
            Some(vec![None, Some(1), Some(3)]),
            None,
            Some(vec![]),
            Some(vec![Some(4), Some(5)]),
        ];
        let list = ListArray::from_iter_primitive::<Int32Type, _, _>(rows());
        let sorted = sort_array(&(Arc::new(list.slice(1, 4)) as ArrayRef), true).unwrap();
        let expected_list =
            ListArray::from_iter_primitive::<Int32Type, _, _>(expected.clone());
        assert_eq!(sorted.as_list::<i32>(), &expected_list);

        let list = LargeListArray::from_iter_primitive::<Int32Type, _, _>(rows());
        let sorted = sort_array(&(Arc::new(list.slice(1, 4)) as ArrayRef), true).unwrap();
        let expected_list =
            LargeListArray::from_iter_primitive::<Int32Type, _, _>(expected);
        assert_eq!(sorted.as_list::<i64>(), &expected_list);

        // A NULL row can have elements under it. Both paths leave them out.
        for element in [DataType::Int32, DataType::Utf8] {
            let values = arrow::array::Int32Array::from(vec![2, 1, 99, 98, 4, 3]);
            let values = arrow::compute::cast(&values, &element).unwrap();
            let list: ArrayRef = Arc::new(ListArray::new(
                Arc::new(Field::new_list_field(element, true)),
                OffsetBuffer::from_lengths([2, 2, 2]),
                values,
                Some(NullBuffer::from(vec![true, false, true])),
            ));
            let sorted = sort_array(&list, true).unwrap();
            let sorted = sorted.as_list::<i32>();
            assert!(sorted.is_null(1));
            assert_eq!(sorted.value_offsets(), &[0, 2, 2, 4]);
            assert_eq!(sorted.values().len(), 4);
        }
    }
}
