// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, ListArray, PrimitiveArray, new_empty_array};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Date32Type, Field, FieldRef, Int8Type, Int16Type,
    Int32Type, Int64Type, IntervalUnit,
};
use arrow::temporal_conversions::NANOSECONDS_IN_DAY;
use datafusion_common::cast::{as_interval_mdn_array, as_primitive_array};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, exec_datafusion_err, exec_err, plan_err};
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::{
    ColumnarValue, Documentation, Expr, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility,
};
use datafusion_macros::user_doc;
use num_traits::AsPrimitive;

use crate::function::functions_nested_utils::make_scalar_function;
use crate::function::nullability::SparkNullability;
use crate::function::type_coercion::find_wider_common_type;

const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `sequence` expression for integers and whole-day date steps.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#sequence>
#[user_doc(
    doc_section(label = "Array Functions"),
    description = "Builds an array from start toward stop, including stop if the step lands on it. \
        The default step is one in the direction of stop, or one day for dates. \
        Unlike DataFusion's `generate_series`, descending bounds work without an explicit step, \
        an explicit step in the wrong direction is an error, and integers retain their common type. \
        With `datafusion.execution.enable_ansi_mode` on, a string mixed with an integer widens to BIGINT \
        and a string mixed with a DATE widens to DATE. With it off, both combinations are errors. \
        A NULL argument returns NULL. Only integer and DATE bounds with whole-day intervals are supported.",
    syntax_example = "sequence(start, stop[, step])",
    sql_example = r#"```sql
> SELECT sequence(3, 1);
[3, 2, 1]
> SELECT sequence(1, 6, 2);
[1, 3, 5]
```"#,
    argument(name = "start", description = "First integer or date."),
    argument(name = "stop", description = "Inclusive upper or lower bound."),
    argument(
        name = "step",
        description = "Optional integer or whole-day interval. An integer step can be zero only when the bounds are equal."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkSequence {
    signature: Signature,
    ansi_mode: bool,
}

impl Default for SparkSequence {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkSequence {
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

impl ScalarUDFImpl for SparkSequence {
    fn name(&self) -> &str {
        "sequence"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let ansi_mode = config.execution.enable_ansi_mode;
        (ansi_mode != self.ansi_mode)
            .then(|| ScalarUDF::from(Self::new_with_ansi_mode(ansi_mode)))
    }

    fn coerce_types(&self, types: &[DataType]) -> Result<Vec<DataType>> {
        if !matches!(types.len(), 2 | 3) {
            return plan_err!("sequence expects two or three arguments");
        }
        // Spark widens the bounds together with an integral step. An interval
        // is a distance between dates and does not participate in widening.
        let interval = matches!(
            find_wider_common_type(&types[2..], self.ansi_mode),
            Some(DataType::Interval(_))
        );
        let operands = if interval { &types[..2] } else { types };
        match find_wider_common_type(operands, self.ansi_mode) {
            Some(t) if t.is_signed_integer() && !interval => Ok(vec![t; types.len()]),
            Some(DataType::Date32) if types.len() == 2 || interval => {
                let mut result = vec![DataType::Date32; 2];
                if interval {
                    result.push(DataType::Interval(IntervalUnit::MonthDayNano));
                }
                Ok(result)
            }
            _ => plan_err!(
                "[DATATYPE_MISMATCH.SEQUENCE_WRONG_INPUT_TYPES] sequence requires integer arguments or DATE bounds and an optional interval"
            ),
        }
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        let types = self.coerce_types(arg_types)?;
        Ok(DataType::List(Arc::new(Field::new(
            "element",
            types[0].clone(),
            false,
        ))))
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        NULLABILITY.return_field_from_type(self, &args)
    }

    fn simplify(
        &self,
        mut args: Vec<Expr>,
        info: &SimplifyContext,
    ) -> Result<ExprSimplifyResult> {
        // Spark evaluates start, stop, then step until the first NULL.
        // Folding a later NULL must not discard a preceding expression that can fail.
        if let Some(null) = args
            .iter()
            .position(|arg| matches!(arg, Expr::Literal(v, _) if v.is_null()))
        {
            if args[..null]
                .iter()
                .all(|arg| matches!(arg, Expr::Literal(..) | Expr::Column(_)))
            {
                return NULLABILITY.simplify(self, args, info);
            }
            // A NULL stop still requires evaluating start, but never step.
            // Both bounds already have the common type chosen with step.
            if null == 1 && args.len() == 3 {
                args.pop();
                return Ok(ExprSimplifyResult::Simplified(super::sequence().call(args)));
            }
        }
        Ok(ExprSimplifyResult::Original(args))
    }

    fn invoke_with_args(&self, mut args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if args.number_rows == 0 {
            return Ok(ColumnarValue::Array(new_empty_array(args.return_type())));
        }
        // A physical caller can bypass logical type coercion. Use the common
        // element type selected by return_type, including for untyped NULLs.
        let DataType::List(field) = args.return_field.data_type() else {
            return exec_err!("sequence requires a list result");
        };
        for (index, arg) in args.args.iter_mut().enumerate() {
            let target = if index == 2 && field.data_type() == &DataType::Date32 {
                &DataType::Interval(IntervalUnit::MonthDayNano)
            } else {
                field.data_type()
            };
            if arg.data_type() != *target {
                *arg = arg.cast_to(target, None)?;
            }
        }
        make_scalar_function(|arrays| {
            let [start, stop, rest @ ..] = arrays else {
                return exec_err!("sequence expects two or three arguments");
            };
            let step = match rest {
                [] => None,
                [step] => Some(step),
                _ => return exec_err!("sequence expects two or three arguments"),
            };
            match start.data_type() {
                DataType::Int8 => sequence::<Int8Type>(start, stop, step),
                DataType::Int16 => sequence::<Int16Type>(start, stop, step),
                DataType::Int32 => sequence::<Int32Type>(start, stop, step),
                DataType::Int64 => sequence::<Int64Type>(start, stop, step),
                DataType::Date32 => sequence::<Date32Type>(start, stop, step),
                other => exec_err!("Unsupported sequence type {other}"),
            }
        })(&args.args)
    }
}

/// Compute every offset before allocating the child array. Spark limits each
/// sequence, while Arrow's List offsets limit the sum of all rows in a batch.
fn sequence<T: ArrowPrimitiveType>(
    start: &ArrayRef,
    stop: &ArrayRef,
    step: Option<&ArrayRef>,
) -> Result<ArrayRef>
where
    T::Native: Into<i64>,
    i64: AsPrimitive<T::Native>,
{
    let start = as_primitive_array::<T>(start)?;
    let stop = as_primitive_array::<T>(stop)?;
    let nulls = NullBuffer::union_many([
        start.nulls(),
        stop.nulls(),
        step.and_then(|s| s.nulls()),
    ]);
    let (interval, integer) = match step {
        Some(s) if T::DATA_TYPE == DataType::Date32 => {
            (Some(as_interval_mdn_array(s)?), None)
        }
        Some(s) => (None, Some(as_primitive_array::<T>(s)?)),
        None => (None, None),
    };
    let mut offsets = Vec::with_capacity(start.len() + 1);
    let mut steps = Vec::with_capacity(start.len());
    let mut total = 0_i32;
    offsets.push(total);
    for i in 0..start.len() {
        if nulls.as_ref().is_some_and(|n| n.is_null(i)) {
            steps.push(0);
        } else {
            let first = start.value(i).into();
            let last = stop.value(i).into();
            let stride = if let Some(step) = integer {
                step.value(i).into()
            } else if let Some(step) = interval {
                let interval = step.value(i);
                if interval.months != 0 || interval.nanoseconds % NANOSECONDS_IN_DAY != 0
                {
                    return exec_err!("sequence only supports whole-day steps for dates");
                }
                let days =
                    i64::from(interval.days) + interval.nanoseconds / NANOSECONDS_IN_DAY;
                if days == 0 {
                    return exec_err!(
                        "sequence step must be an interval day to second of day granularity if start and end values are dates"
                    );
                }
                days
            } else if first <= last {
                1
            } else {
                -1
            };
            let len = sequence_length(first, last, stride)?;
            total = total.checked_add(len).ok_or_else(|| {
                exec_datafusion_err!(
                    "sequence output exceeds the 32-bit list offset limit"
                )
            })?;
            steps.push(stride);
        }
        offsets.push(total);
    }

    let mut values = Vec::new();
    values
        .try_reserve_exact(total as usize)
        .map_err(|e| exec_datafusion_err!("Cannot allocate sequence values: {e}"))?;
    for (i, step) in steps.into_iter().enumerate() {
        let first: i64 = start.value(i).into();
        let len = offsets[i + 1] - offsets[i];
        // The length check guarantees that all emitted values are between the
        // bounds. Never advance past the last value, which can be i64::MAX.
        values.extend((0..len).map(|j| (first + i64::from(j) * step).as_()));
    }
    Ok(Arc::new(ListArray::try_new(
        Arc::new(Field::new("element", T::DATA_TYPE, false)),
        OffsetBuffer::new(offsets.into()),
        Arc::new(PrimitiveArray::<T>::new(values.into(), None)),
        nulls,
    )?))
}

/// Spark's Sequence.sequenceLength checks direction and uses wide arithmetic
/// to report the exact count if signed subtraction or division overflows.
fn sequence_length(start: i64, stop: i64, step: i64) -> Result<i32> {
    const MAX_LEN: u128 = (i32::MAX - 15) as u128;
    if start == stop {
        return Ok(1);
    }
    if (start < stop && step <= 0) || (start > stop && step >= 0) {
        return exec_err!(
            "requirement failed: Illegal sequence boundaries: {start} to {stop} by {step}"
        );
    }
    let len = 1 + u128::from(start.abs_diff(stop) / step.unsigned_abs());
    if len > MAX_LEN {
        return exec_err!(
            "[COLLECTION_SIZE_LIMIT_EXCEEDED.PARAMETER] Can't create array with {len} elements which exceeding the array size limit {MAX_LEN}, the value of parameter(s) `count` in the function `sequence` is invalid. SQLSTATE: 54000"
        );
    }
    // Spark 4.2 also rejects an overflowing subtraction with a large step
    // even when the mathematical number of elements fits.
    if stop.checked_sub(start).is_none() {
        return exec_err!("Unreachable code reached.");
    }
    Ok(len as i32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int32Array, Int64Array};

    #[test]
    fn sequence_result_type() -> Result<()> {
        use DataType::*;
        let udf = SparkSequence::new();
        for (args, element) in [
            (vec![Int8, Int8], Int8),
            (vec![Int16, Int8], Int16),
            (vec![Int16, Int32, Int64], Int64),
            (vec![Null, Int32], Int32),
            (vec![Date32, Date32], Date32),
        ] {
            assert_eq!(
                udf.return_type(&args)?,
                List(Arc::new(Field::new("element", element, false)))
            );
        }
        let ansi = SparkSequence::new_with_ansi_mode(true);
        for string in [
            Utf8,
            Utf8View,
            LargeUtf8,
            Dictionary(Box::new(Int32), Box::new(Utf8)),
        ] {
            let args = [Int32, Int32, string];
            assert_eq!(ansi.coerce_types(&args)?, vec![Int64; 3]);
            assert!(udf.coerce_types(&args).is_err());
        }
        assert!(ansi.coerce_types(&[Utf8, Utf8]).is_err());
        assert!(udf.coerce_types(&[Float64, Float64]).is_err());
        assert!(udf.coerce_types(&[Date32, Date32, Int32]).is_err());
        Ok(())
    }

    #[test]
    fn mixed_width_physical_inputs() -> Result<()> {
        use datafusion_common::ScalarValue;
        use datafusion_expr::ColumnarValue::Scalar;
        let udf = SparkSequence::new();
        let result_type = udf.return_type(&[DataType::Int8, DataType::Int32])?;
        let invoke = |rows, stop| {
            udf.invoke_with_args(ScalarFunctionArgs {
                args: vec![Scalar(ScalarValue::Int8(Some(3))), Scalar(stop)],
                arg_fields: vec![],
                number_rows: rows,
                return_field: Arc::new(Field::new("sequence", result_type.clone(), true)),
                config_options: Arc::default(),
            })
        };
        let result = invoke(1, ScalarValue::Int32(Some(1)))?.into_array(1)?;
        let list = result.as_any().downcast_ref::<ListArray>().unwrap();
        assert_eq!(
            list.values().as_ref(),
            &Int32Array::from(vec![3, 2, 1]) as &dyn Array
        );
        assert!(invoke(1, ScalarValue::Null)?.into_array(1)?.is_null(0));
        assert!(
            invoke(0, ScalarValue::Int32(Some(i32::MAX)))?
                .into_array(0)?
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn invalid_date_steps() {
        use arrow::array::{Date32Array, IntervalMonthDayNanoArray};
        use arrow::datatypes::IntervalMonthDayNano;
        let date = Arc::new(Date32Array::from(vec![0])) as ArrayRef;
        for interval in [
            IntervalMonthDayNano::new(1, 0, 0),
            IntervalMonthDayNano::new(0, 1, -1),
        ] {
            let step =
                Arc::new(IntervalMonthDayNanoArray::from(vec![interval])) as ArrayRef;
            let err = sequence::<Date32Type>(&date, &date, Some(&step)).unwrap_err();
            assert!(err.to_string().contains("whole-day"));
        }
    }

    #[test]
    fn sequence_overflow() {
        let err = sequence_length(i64::MIN, i64::MAX, 1).unwrap_err();
        assert!(err.to_string().contains("18446744073709551616"));
        assert!(sequence_length(i64::MIN, i64::MAX, i64::MAX).is_err());
        assert_eq!(sequence_length(0, i64::MIN, i64::MIN).unwrap(), 2);
        // Each row fits Spark's limit. Together they cannot fit one List array.
        let start = Arc::new(Int32Array::from(vec![1, 1])) as ArrayRef;
        let stop = Arc::new(Int32Array::from(vec![1 << 30, 1 << 30])) as ArrayRef;
        let err = sequence::<Int32Type>(&start, &stop, None).unwrap_err();
        assert!(err.to_string().contains("list offset limit"));
    }

    #[test]
    fn sequence_includes_last_representable_value() -> Result<()> {
        let start =
            Arc::new(Int64Array::from(vec![i64::MAX - 1, i64::MIN + 1])) as ArrayRef;
        let stop = Arc::new(Int64Array::from(vec![i64::MAX, i64::MIN])) as ArrayRef;
        let result = sequence::<Int64Type>(&start, &stop, None)?;
        let list = result.as_any().downcast_ref::<ListArray>().unwrap();
        assert_eq!(list.value_offsets(), &[0, 2, 4]);
        assert_eq!(
            as_primitive_array::<Int64Type>(list.values())?
                .values()
                .as_ref(),
            &[i64::MAX - 1, i64::MAX, i64::MIN + 1, i64::MIN]
        );
        Ok(())
    }
}
