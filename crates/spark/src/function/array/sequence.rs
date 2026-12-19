// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, IntervalMonthDayNanoArray, ListArray, PrimitiveArray,
    new_empty_array,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Date32Type, Field, FieldRef, Int8Type, Int16Type,
    Int32Type, Int64Type, IntervalUnit, TimeUnit,
};
use arrow::temporal_conversions::{
    MICROSECONDS_IN_DAY, MILLISECONDS_IN_DAY, NANOSECONDS_IN_DAY, SECONDS_IN_DAY,
};
use chrono::NaiveDate;
use datafusion_common::cast::{
    as_duration_microsecond_array, as_duration_millisecond_array,
    as_duration_nanosecond_array, as_duration_second_array, as_interval_mdn_array,
    as_primitive_array, as_string_view_array,
};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, ScalarValue, exec_datafusion_err, exec_err, plan_err};
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::{
    ColumnarValue, Documentation, Expr, ExprSchemable, ReturnFieldArgs,
    ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_macros::user_doc;
use num_traits::AsPrimitive;

use crate::SparkError;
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
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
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

    fn element_type(&self, types: &[DataType]) -> Result<DataType> {
        if !matches!(types.len(), 2 | 3) {
            return plan_err!("sequence expects two or three arguments");
        }
        // Spark widens the bounds together with an integral step. An interval
        // is a distance between dates and does not participate in widening.
        let interval = types.get(2).and_then(date_step_type).is_some();
        let operands = if interval { &types[..2] } else { types };
        match find_wider_common_type(operands, self.ansi_mode) {
            Some(t) if t.is_signed_integer() && !interval => Ok(t),
            Some(DataType::Date32) if types.len() == 2 || interval => {
                Ok(DataType::Date32)
            }
            _ => plan_err!(
                "[DATATYPE_MISMATCH.SEQUENCE_WRONG_INPUT_TYPES] sequence requires integer arguments or DATE bounds and an optional interval"
            ),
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
        let element = self.element_type(types)?;
        // Preserve mixed strings for Spark's ANSI cast. An Arrow DATE cast
        // normalizes time zone offsets before extracting the day.
        Ok(types
            .iter()
            .enumerate()
            .map(|(i, t)| {
                if i == 2 && element == DataType::Date32 {
                    date_step_type(t).unwrap_or(t).clone()
                } else if string_input(t) {
                    DataType::Utf8View
                } else {
                    element.clone()
                }
            })
            .collect())
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::List(Arc::new(Field::new(
            "element",
            self.element_type(arg_types)?,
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
            if args[..null].iter().all(|arg| {
                matches!(arg, Expr::Literal(..) | Expr::Column(_))
                    && arg.get_type(info.schema()).is_ok_and(|t| !t.is_string())
            }) {
                return NULLABILITY.simplify(self, args, info);
            }
            // A NULL stop still requires evaluating start, but never step.
            // Keep the step's type because it may determine the element type.
            if null == 1 && args.len() == 3 && !matches!(args[2], Expr::Literal(..)) {
                args[2] = datafusion_expr::lit(ScalarValue::try_new_null(
                    &args[2].get_type(info.schema())?,
                )?);
                return Ok(ExprSimplifyResult::Simplified(
                    ScalarUDF::from(self.clone()).call(args),
                ));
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
        for index in 0..args.args.len() {
            let (prior, next) = args.args.split_at_mut(index);
            let arg = &mut next[0];
            let source = arg.data_type();
            let target = if index == 2 && field.data_type() == &DataType::Date32 {
                date_step_type(&source).unwrap_or(&source)
            } else {
                field.data_type()
            };
            if string_input(&source) {
                *arg = match target {
                    DataType::Date32 => cast_string::<Date32Type>(
                        arg,
                        prior,
                        args.number_rows,
                        date_days,
                    )?,
                    DataType::Int64 => {
                        cast_string::<Int64Type>(arg, prior, args.number_rows, |s| {
                            s.parse().ok()
                        })?
                    }
                    _ => {
                        return exec_err!(
                            "Unexpected sequence cast from string to {target}"
                        );
                    }
                };
            } else if source != *target {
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

// A duration in microseconds can span more days than fit in i64 nanoseconds.
// Keep its original unit instead of casting it to MonthDayNano.
fn date_step_type(t: &DataType) -> Option<&DataType> {
    match t {
        DataType::Dictionary(_, value) => date_step_type(value),
        DataType::Duration(_) => Some(t),
        DataType::Interval(_) => Some(&DataType::Interval(IntervalUnit::MonthDayNano)),
        _ => None,
    }
}

fn string_input(t: &DataType) -> bool {
    match t {
        DataType::Dictionary(_, value) => string_input(value),
        _ => t.is_string(),
    }
}

// String promotion occurs only in ANSI mode. Parse each scalar once and
// ignore invalid values only where a preceding argument was already NULL.
fn cast_string<T: ArrowPrimitiveType>(
    arg: &ColumnarValue,
    prior: &[ColumnarValue],
    rows: usize,
    parse: impl Fn(&str) -> Option<T::Native>,
) -> Result<ColumnarValue> {
    let skipped = |i| {
        prior.iter().any(|v| match v {
            ColumnarValue::Scalar(s) => s.is_null(),
            ColumnarValue::Array(a) => i < a.len() && a.is_null(i),
        })
    };
    let scalar = matches!(arg, ColumnarValue::Scalar(_));
    let cast = |(i, v): (usize, Option<&str>)| {
        let Some(raw) = v else { return Ok(None) };
        let s = raw.trim_matches(|c: char| c <= ' ' || c == '\x7f');
        if let Some(value) = parse(s) {
            return Ok(Some(value));
        }
        let unused = if scalar {
            (0..rows).all(skipped)
        } else {
            skipped(i)
        };
        if unused {
            return Ok(None);
        }
        let value = format!("'{raw}'");
        let from_type = "STRING".into();
        Err(if T::DATA_TYPE == DataType::Date32 {
            SparkError::InvalidInputInCastToDatetime {
                value,
                from_type,
                to_type: "DATE".into(),
            }
        } else {
            SparkError::CastInvalidValue {
                value,
                from_type,
                to_type: "BIGINT".into(),
            }
        }
        .into())
    };
    make_scalar_function(|arrays| {
        let values = as_string_view_array(&arrays[0])?
            .iter()
            .enumerate()
            .map(cast)
            .collect::<Result<PrimitiveArray<T>>>()?;
        Ok(Arc::new(values))
    })(&[arg.cast_to(&DataType::Utf8View, None)?])
}

// SparkDateTimeUtils.stringToDate accepts partial dates and ignores the
// suffix after a full date even when the suffix includes a time zone.
fn date_days(s: &str) -> Option<i32> {
    let (date, suffix) = s
        .split_once([' ', 'T'])
        .map_or((s, false), |(d, _)| (d, true));
    let sign = if date.starts_with('-') { -1 } else { 1 };
    let mut parts = date.strip_prefix(['+', '-']).unwrap_or(date).split('-');
    let year = parts.next()?;
    if !(4..=7).contains(&year.len()) || !year.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let year = sign * year.parse::<i32>().ok()?;
    let mut part = || match parts.next() {
        None if !suffix => Some(1),
        Some(s) if s.len() <= 2 && s.bytes().all(|b| b.is_ascii_digit()) => {
            s.parse().ok()
        }
        _ => None,
    };
    let d = NaiveDate::from_ymd_opt(year.rem_euclid(400), part()?, part()?)?;
    if parts.next().is_some() {
        return None;
    }
    i32::try_from(
        i64::from(year.div_euclid(400)) * 146_097 + i64::from(d.to_epoch_days()),
    )
    .ok()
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
    enum Step<'a, T: ArrowPrimitiveType> {
        Default,
        Integer(&'a PrimitiveArray<T>),
        Interval(&'a IntervalMonthDayNanoArray),
        Duration(&'a [i64], i64),
    }
    let step = match step {
        None => Step::Default,
        Some(s) if T::DATA_TYPE != DataType::Date32 => {
            Step::Integer(as_primitive_array::<T>(s)?)
        }
        Some(s) => match s.data_type() {
            DataType::Duration(TimeUnit::Second) => {
                Step::Duration(as_duration_second_array(s)?.values(), SECONDS_IN_DAY)
            }
            DataType::Duration(TimeUnit::Millisecond) => Step::Duration(
                as_duration_millisecond_array(s)?.values(),
                MILLISECONDS_IN_DAY,
            ),
            DataType::Duration(TimeUnit::Microsecond) => Step::Duration(
                as_duration_microsecond_array(s)?.values(),
                MICROSECONDS_IN_DAY,
            ),
            DataType::Duration(TimeUnit::Nanosecond) => Step::Duration(
                as_duration_nanosecond_array(s)?.values(),
                NANOSECONDS_IN_DAY,
            ),
            _ => Step::Interval(as_interval_mdn_array(s)?),
        },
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
            let stride = match step {
                Step::Default if first <= last => 1,
                Step::Default => -1,
                Step::Integer(values) => values.value(i).into(),
                Step::Duration(values, per_day) => whole_days(0, 0, values[i], per_day)?,
                Step::Interval(values) => {
                    let v = values.value(i);
                    whole_days(v.months, v.days, v.nanoseconds, NANOSECONDS_IN_DAY)?
                }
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

fn whole_days(months: i32, days: i32, ticks: i64, per_day: i64) -> Result<i64> {
    if months != 0 || ticks % per_day != 0 {
        return exec_err!("sequence only supports whole-day steps for dates");
    }
    let days = i64::from(days) + ticks / per_day;
    if days == 0 {
        return exec_err!(
            "sequence step must be an interval day to second of day granularity if start and end values are dates"
        );
    }
    Ok(days)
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

#[cfg(feature = "core")]
#[derive(Debug)]
pub(crate) struct SequenceDates;

#[cfg(feature = "core")]
impl datafusion_expr::expr_rewriter::FunctionRewrite for SequenceDates {
    fn name(&self) -> &str {
        "SequenceDates"
    }

    fn rewrite(
        &self,
        mut expr: Expr,
        schema: &datafusion_common::DFSchema,
        config: &ConfigOptions,
    ) -> Result<datafusion_common::tree_node::Transformed<Expr>> {
        use crate::function::datetime::special::SpecialDateTime;
        use crate::function::datetime::timezone::TimeZoneRules;
        use datafusion_common::tree_node::Transformed;
        let Expr::ScalarFunction(call) = &mut expr else {
            return Ok(Transformed::no(expr));
        };
        if !config.execution.enable_ansi_mode
            || !call.func.inner().is::<SparkSequence>()
            || call.args.len() < 2
        {
            return Ok(Transformed::no(expr));
        }
        // Only a string promoted to DATE by ANSI coercion can be special.
        let bounds = [
            call.args[0].get_type(schema)?,
            call.args[1].get_type(schema)?,
        ];
        if find_wider_common_type(&bounds, true) != Some(DataType::Date32) {
            return Ok(Transformed::no(expr));
        }
        let Some(index) = bounds.iter().position(string_input) else {
            return Ok(Transformed::no(expr));
        };
        let arg = &mut call.args[index];
        let Some(value) = SpecialDateTime::from_expr(arg, schema, config) else {
            return Ok(Transformed::no(expr));
        };
        let tz = config
            .execution
            .time_zone
            .as_ref()
            .map_or("UTC", |tz| tz.as_str());
        let day = value.date(TimeZoneRules::parse(tz)?)?;
        *arg = datafusion_expr::lit(ScalarValue::Date32(Some(day)));
        Ok(Transformed::yes(expr))
    }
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
            assert_eq!(ansi.coerce_types(&args)?, vec![Int64, Int64, Utf8View]);
            assert_eq!(ansi.element_type(&args)?, Int64);
            assert_eq!(ansi.element_type(&[args[2].clone(), Date32])?, Date32);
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
    fn duration_date_steps() -> Result<()> {
        use arrow::array::{Date32Array, DurationMillisecondArray, DurationSecondArray};
        let start = Arc::new(Date32Array::from(vec![0])) as ArrayRef;
        let stop = Arc::new(Date32Array::from(vec![2])) as ArrayRef;
        for step in [
            Arc::new(DurationSecondArray::from(vec![86_400])) as ArrayRef,
            Arc::new(DurationMillisecondArray::from(vec![86_400_000])),
        ] {
            let result = sequence::<Date32Type>(&start, &stop, Some(&step))?;
            let list = result.as_any().downcast_ref::<ListArray>().unwrap();
            assert_eq!(
                list.values().as_ref(),
                &Date32Array::from(vec![0, 1, 2]) as &dyn Array
            );
        }
        for (seconds, message) in [
            (0, "day granularity"),
            (86_399, "whole-day"),
            (-86_400, "Illegal sequence boundaries"),
        ] {
            let step = Arc::new(DurationSecondArray::from(vec![seconds])) as ArrayRef;
            let err = sequence::<Date32Type>(&start, &stop, Some(&step)).unwrap_err();
            assert!(err.to_string().contains(message));
        }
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
