// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, IntervalDayTimeArray, IntervalMonthDayNanoArray, ListArray,
    PrimitiveArray, new_empty_array,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Date32Type, Field, FieldRef, Int8Type, Int16Type,
    Int32Type, Int64Type, IntervalUnit, TimeUnit, TimestampMicrosecondType,
};
use arrow::temporal_conversions::{
    MICROSECONDS_IN_DAY, MILLISECONDS_IN_DAY, NANOSECONDS_IN_DAY, SECONDS_IN_DAY,
};
use datafusion_common::cast::{
    as_duration_microsecond_array, as_duration_millisecond_array,
    as_duration_nanosecond_array, as_duration_second_array, as_interval_dt_array,
    as_interval_mdn_array, as_primitive_array, as_string_view_array,
};
use datafusion_common::config::ConfigOptions;
#[cfg(feature = "core")]
use datafusion_common::{
    DFSchema, DataFusionError,
    tree_node::{Transformed, TreeNode},
};
use datafusion_common::{Result, ScalarValue, exec_datafusion_err, exec_err, plan_err};
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::{
    ColumnarValue, Documentation, Expr, ExprSchemable, ReturnFieldArgs,
    ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};
#[cfg(feature = "core")]
use datafusion_expr::{LogicalPlan, Operator};
use datafusion_macros::user_doc;
use num_traits::AsPrimitive;

use crate::SparkError;
use crate::function::datetime::timezone::TimeZoneRules;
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
    // SQL day-time literals and make_interval both lower to MonthDayNano.
    // Resolve the step's meaning before constant folding erases its origin.
    day_time_step: bool,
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
            day_time_step: false,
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
        (ansi_mode != self.ansi_mode).then(|| {
            ScalarUDF::from(Self {
                ansi_mode,
                ..self.clone()
            })
        })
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
                *arg = cast_argument(arg, prior, args.number_rows, target)?;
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
                DataType::Int8 => sequence::<Int8Type>(start, stop, step, None),
                DataType::Int16 => sequence::<Int16Type>(start, stop, step, None),
                DataType::Int32 => sequence::<Int32Type>(start, stop, step, None),
                DataType::Int64 => sequence::<Int64Type>(start, stop, step, None),
                DataType::Date32 => {
                    let zone = args
                        .config_options
                        .execution
                        .time_zone
                        .as_ref()
                        .map_or("UTC", |tz| tz.as_str());
                    sequence::<Date32Type>(
                        start,
                        stop,
                        step,
                        (!self.day_time_step).then_some(zone),
                    )
                }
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
        DataType::Duration(_) | DataType::Interval(IntervalUnit::DayTime) => Some(t),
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

fn cast_argument(
    arg: &ColumnarValue,
    prior: &[ColumnarValue],
    rows: usize,
    target: &DataType,
) -> Result<ColumnarValue> {
    match target {
        DataType::Date32 => cast_string::<Date32Type>(arg, prior, rows, date_days),
        DataType::Int64 => cast_string::<Int64Type>(arg, prior, rows, |s| s.parse().ok()),
        _ => exec_err!("Unexpected sequence cast from string to {target}"),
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
    crate::function::datetime::make_date::parse_days(date, suffix, 7)
}

/// Compute every offset before allocating the child array. Spark limits each
/// sequence, while Arrow's List offsets limit the sum of all rows in a batch.
fn sequence<T: ArrowPrimitiveType>(
    start: &ArrayRef,
    stop: &ArrayRef,
    step: Option<&ArrayRef>,
    calendar_zone: Option<&str>,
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
        DayTime(&'a IntervalDayTimeArray),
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
            DataType::Interval(IntervalUnit::DayTime) => {
                Step::DayTime(as_interval_dt_array(s)?)
            }
            _ => Step::Interval(as_interval_mdn_array(s)?),
        },
    };
    // Ordinary rows need only a constant stride. Mixed calendar intervals
    // require comparing actual instants before converting them back to DATE.
    let mut zone = None;
    let mut row_step = |i: usize, first: i64, last: i64| -> Result<Stride> {
        let days = match step {
            Step::Default if first <= last => 1,
            Step::Default => -1,
            Step::Integer(values) => values.value(i).into(),
            Step::Duration(values, per_day) => whole_days(0, values[i], per_day)?,
            Step::DayTime(values) => {
                let v = values.value(i);
                whole_days(v.days, i64::from(v.milliseconds), MILLISECONDS_IN_DAY)?
            }
            Step::Interval(values) => {
                let v = values.value(i);
                if v.months != 0 {
                    return exec_err!("sequence only supports whole-day steps for dates");
                }
                if let Some(tz) = calendar_zone {
                    if v.days == 0 {
                        return exec_err!(
                            "sequence step must be an interval of day granularity if start and end values are dates"
                        );
                    }
                    if v.nanoseconds != 0 {
                        if v.nanoseconds % NANOSECONDS_IN_DAY != 0 {
                            return exec_err!(
                                "sequence only supports whole-day steps for dates"
                            );
                        }
                        let rules = match zone {
                            Some(rules) => rules,
                            None => *zone.insert(TimeZoneRules::parse(tz)?),
                        };
                        return CalendarStep::new(
                            rules,
                            first,
                            last,
                            v.days,
                            v.nanoseconds / 1_000,
                        )
                        .map(Stride::Calendar);
                    }
                }
                whole_days(v.days, v.nanoseconds, NANOSECONDS_IN_DAY)?
            }
        };
        Ok(Stride::Fixed(days))
    };
    let mut offsets = Vec::with_capacity(start.len() + 1);
    let mut total = 0_i32;
    offsets.push(total);
    for i in 0..start.len() {
        if !nulls.as_ref().is_some_and(|n| n.is_null(i)) {
            let first = start.value(i).into();
            let last = stop.value(i).into();
            let len = match row_step(i, first, last)? {
                Stride::Fixed(step) => sequence_length(first, last, step)?,
                Stride::Calendar(step) => step.len()?,
            };
            total = total.checked_add(len).ok_or_else(|| {
                exec_datafusion_err!(
                    "sequence output exceeds the 32-bit list offset limit"
                )
            })?;
        }
        offsets.push(total);
    }

    let mut values = Vec::new();
    values
        .try_reserve_exact(total as usize)
        .map_err(|e| exec_datafusion_err!("Cannot allocate sequence values: {e}"))?;
    for i in 0..start.len() {
        let len = offsets[i + 1] - offsets[i];
        if len == 0 {
            continue;
        }
        let first = start.value(i).into();
        match row_step(i, first, stop.value(i).into())? {
            Stride::Fixed(step) => {
                // Never advance past the last value, which can be i64::MAX.
                values.extend((0..len).map(|j| (first + i64::from(j) * step).as_()));
            }
            Stride::Calendar(step) => {
                for j in 0..len {
                    let local = CalendarStep::local(step.zone, step.instant(j)?)?;
                    values.push(local.div_euclid(MICROSECONDS_IN_DAY).as_());
                }
            }
        }
    }
    Ok(Arc::new(ListArray::try_new(
        Arc::new(Field::new("element", T::DATA_TYPE, false)),
        OffsetBuffer::new(offsets.into()),
        Arc::new(PrimitiveArray::<T>::new(values.into(), None)),
        nulls,
    )?))
}

enum Stride {
    Fixed(i64),
    Calendar(CalendarStep),
}

// Spark's TemporalSequenceImpl scales both fields from the original start.
// Daylight saving can change both the resulting date and whether it is in range.
struct CalendarStep {
    zone: TimeZoneRules,
    start: i64,
    stop: i64,
    local_start: i64,
    days: i32,
    elapsed: i64,
}

impl CalendarStep {
    fn new(
        zone: TimeZoneRules,
        first: i64,
        last: i64,
        days: i32,
        elapsed: i64,
    ) -> Result<Self> {
        let midnight = |d: i64| {
            zone.start_of_day(
                d.checked_mul(MICROSECONDS_IN_DAY)
                    .ok_or_else(|| exec_datafusion_err!("long overflow"))?,
            )
        };
        let start = midnight(first)?;
        Ok(Self {
            zone,
            start,
            stop: midnight(last)?,
            local_start: Self::local(zone, start)?,
            days,
            elapsed,
        })
    }

    fn local(zone: TimeZoneRules, instant: i64) -> Result<i64> {
        if let Some(offset) = zone.fixed_offset_seconds() {
            return instant
                .checked_add(i64::from(offset) * 1_000_000)
                .ok_or_else(|| exec_datafusion_err!("long overflow"));
        }
        zone.adjust_to_local_time::<TimestampMicrosecondType>(instant)
    }

    fn instant(&self, i: i32) -> Result<i64> {
        // Spark converts to timestamp micros only after adding the elapsed
        // hours. Either the start or those hours can offset a large day count.
        let micros = |value: i128| {
            i64::try_from(value).map_err(|_| exec_datafusion_err!("long overflow"))
        };
        let i = i128::from(i);
        let delta = i * i128::from(self.days) * i128::from(MICROSECONDS_IN_DAY);
        let mut shifted = i128::from(self.start) + delta;
        if self.zone.fixed_offset_seconds().is_none() {
            // In an overlap, keep the original offset if it is still valid.
            let target = micros(i128::from(self.local_start) + delta)?;
            if Self::local(self.zone, micros(shifted)?)? != target {
                shifted = i128::from(
                    self.zone.local_to_utc::<TimestampMicrosecondType>(target)?,
                );
            }
        }
        micros(shifted + i * i128::from(self.elapsed))
    }

    fn len(&self) -> Result<i32> {
        // Spark computes the estimate with JVM Long arithmetic. The actual
        // instants (including the first excluded one) must fit in a timestamp.
        let stride = i64::from(self.days)
            .wrapping_mul(MICROSECONDS_IN_DAY)
            .wrapping_add(self.elapsed);
        if stride == 0 {
            return exec_err!(
                "Illegal sequence boundaries: calendar step cancels to zero"
            );
        }
        let mut n = sequence_length(self.start, self.stop, stride)?;
        let past = |t| {
            if stride > 0 {
                t > self.stop
            } else {
                t < self.stop
            }
        };
        while n > 0 && past(self.instant(n - 1)?) {
            n -= 1;
        }
        while !past(self.instant(n)?) {
            n += 1;
        }
        Ok(n)
    }
}

fn whole_days(days: i32, ticks: i64, per_day: i64) -> Result<i64> {
    if ticks % per_day != 0 {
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
impl datafusion::optimizer::AnalyzerRule for SequenceDates {
    fn name(&self) -> &str {
        "SequenceDates"
    }

    fn analyze(&self, plan: LogicalPlan, config: &ConfigOptions) -> Result<LogicalPlan> {
        let mut invalid = false;
        let plan = Self::resolve(plan, &[], config, &mut invalid)?.data;
        if invalid {
            Self::check_live_casts(plan, config)
        } else {
            Ok(plan)
        }
    }
}

#[cfg(feature = "core")]
impl SparkSequence {
    fn constant(expr: &Expr, config: &ConfigOptions) -> Option<ScalarValue> {
        use datafusion::optimizer::simplify_expressions::ExprSimplifier;
        if let Some(v) = expr.as_literal() {
            return Some(v.clone());
        }
        if expr.any_column_refs() || expr.is_volatile() {
            return None;
        }
        let context = SimplifyContext::builder()
            .with_config_options(Arc::new(config.clone()))
            .build();
        ExprSimplifier::new(context)
            .simplify(expr.clone())
            .ok()?
            .as_literal()
            .cloned()
    }

    // Only inspect the string arguments. Folding the whole sequence here
    // could allocate a large array or evaluate a branch Spark would skip.
    fn invalid_cast(
        &self,
        args: &[Expr],
        schema: &DFSchema,
        config: &ConfigOptions,
    ) -> Option<(usize, DataFusionError)> {
        let types = args
            .iter()
            .map(|v| v.get_type(schema))
            .collect::<Result<Vec<_>>>()
            .ok()?;
        if !types.iter().any(string_input) {
            return None;
        }
        let target = self.element_type(&types).ok()?;
        for (i, (arg, ty)) in args.iter().zip(types).enumerate() {
            if string_input(&ty)
                && let Some(value) = Self::constant(arg, config)
                && let Err(error) =
                    cast_argument(&ColumnarValue::Scalar(value), &[], 1, &target)
            {
                return Some((i, error));
            }
        }
        None
    }
}

#[cfg(feature = "core")]
impl SequenceDates {
    // An alias over a constant or local VALUES row can hide a NULL.
    // Spark inlines such inputs before folding the entire sequence.
    fn row_dependent(args: &[Expr], node: &LogicalPlan) -> bool {
        // Shared projections can reference the same input many times.
        // Each column needs to be resolved only once for this call.
        type Columns = std::collections::HashMap<(*const LogicalPlan, usize), bool>;

        fn column(plan: &LogicalPlan, i: usize, columns: &mut Columns) -> bool {
            let key = (std::ptr::from_ref(plan), i);
            if let Some(&result) = columns.get(&key) {
                return result;
            }
            let result = match plan {
                LogicalPlan::Projection(p) => depends(&p.expr[i], plan, columns),
                LogicalPlan::SubqueryAlias(a) => column(&a.input, i, columns),
                LogicalPlan::Filter(f) => column(&f.input, i, columns),
                LogicalPlan::Sort(s) => column(&s.input, i, columns),
                LogicalPlan::Limit(l) => column(&l.input, i, columns),
                // A projection above a UNION is folded in each branch.
                LogicalPlan::Union(u) => u.inputs.iter().any(|p| column(p, i, columns)),
                LogicalPlan::Distinct(datafusion_expr::Distinct::All(p)) => {
                    column(p, i, columns)
                }
                LogicalPlan::Aggregate(a) if i < a.group_expr.len() => {
                    depends(&a.group_expr[i], plan, columns)
                }
                LogicalPlan::Window(w) if i < w.input.schema().fields().len() => {
                    column(&w.input, i, columns)
                }
                // The result of a window, aggregate or join still depends on
                // the row, even when the field itself is nullable.
                _ => true,
            };
            columns.insert(key, result);
            result
        }
        // Spark inlines a scalar subquery over the implicit row of a SELECT.
        // A range, an aggregate, or even a single VALUES row is still a query.
        fn one_row(plan: &LogicalPlan) -> bool {
            use datafusion::optimizer::simplify_expressions::ExprSimplifier;
            use datafusion_expr::{
                Distinct,
                logical_plan::{FetchType, SkipType},
            };
            match plan {
                LogicalPlan::Projection(p) => one_row(&p.input),
                LogicalPlan::SubqueryAlias(a) => one_row(&a.input),
                LogicalPlan::Sort(s) => s.fetch != Some(0) && one_row(&s.input),
                LogicalPlan::Distinct(Distinct::All(p)) => one_row(p),
                LogicalPlan::Limit(l) => {
                    matches!(l.get_skip_type(), Ok(SkipType::Literal(0)))
                        && matches!(l.get_fetch_type(), Ok(FetchType::Literal(n)) if n != Some(0))
                        && one_row(&l.input)
                }
                LogicalPlan::Filter(f) => {
                    one_row(&f.input)
                        && !f.predicate.any_column_refs()
                        && !f.predicate.is_volatile()
                        && matches!(
                            ExprSimplifier::new(SimplifyContext::builder().build())
                                .simplify(f.predicate.clone()),
                            Ok(Expr::Literal(ScalarValue::Boolean(Some(true)), _))
                        )
                }
                LogicalPlan::EmptyRelation(e) => e.produce_one_row,
                _ => false,
            }
        }
        fn depends(arg: &Expr, node: &LogicalPlan, columns: &mut Columns) -> bool {
            use datafusion_functions::core::{coalesce::CoalesceFunc, nvl::NVLFunc};
            // Spark propagates literal NULLs before folding. For example,
            // id + NULL no longer depends on the row, even if id is non-null.
            let null = |e: &Expr| e.as_literal().is_some_and(ScalarValue::is_null);
            let folded = arg.clone().transform_up(|e| {
                let propagates = match &e {
                    Expr::BinaryExpr(b) => {
                        b.op.returns_null_on_null() && (null(&b.left) || null(&b.right))
                    }
                    Expr::Alias(a) => null(&a.expr),
                    Expr::Cast(c) => null(&c.expr),
                    Expr::TryCast(c) => null(&c.expr),
                    Expr::Negative(v) => null(v),
                    // Both functions simplify to a CASE, which can hide a
                    // literal NULL from the enclosing arithmetic expression.
                    Expr::ScalarFunction(f)
                        if f.func.inner().is::<CoalesceFunc>()
                            || f.func.inner().is::<NVLFunc>() =>
                    {
                        f.args.iter().all(null)
                    }
                    Expr::ScalarFunction(f) if f.args.iter().any(null) => {
                        let schema = datafusion_expr::utils::merge_schema(&node.inputs());
                        let info = SimplifyContext::builder()
                            .with_schema(Arc::new(schema))
                            .build();
                        if let Ok(ExprSimplifyResult::Simplified(v)) =
                            f.func.simplify(f.args.clone(), &info)
                            && null(&v)
                        {
                            return Ok(Transformed::yes(v));
                        }
                        false
                    }
                    _ => false,
                };
                if propagates {
                    let schema = datafusion_expr::utils::merge_schema(&node.inputs());
                    let v = ScalarValue::try_new_null(&e.get_type(&schema)?)?;
                    Ok(Transformed::yes(datafusion_expr::lit(v)))
                } else {
                    Ok(Transformed::no(e))
                }
            });
            let arg = folded.as_ref().map_or(arg, |e| &e.data);
            arg.exists(|e| {
                Ok(match e {
                    Expr::ScalarSubquery(s) => !one_row(&s.subquery),
                    Expr::Column(c) => node.inputs().iter().any(|input| {
                        input
                            .schema()
                            .index_of_column(c)
                            .is_ok_and(|i| column(input, i, columns))
                    }),
                    _ => e.is_volatile_node(),
                })
            })
            .unwrap_or(true)
        }
        // Local VALUES rows are evaluated before independent constant
        // folding. A VALUES input to a UNION is not itself a local call.
        if crate::function::cast_plan::is_local(node) {
            return false;
        }
        let mut columns = Columns::new();
        args.iter().any(|a| depends(a, node, &mut columns))
    }

    // Only a failed cast needs pruning. Keep dead subqueries out of later
    // passes, but prune projections only on a copy to find live casts.
    fn check_live_casts(
        plan: LogicalPlan,
        config: &ConfigOptions,
    ) -> Result<LogicalPlan> {
        use datafusion::optimizer::{
            Optimizer, OptimizerContext, optimize_projections::OptimizeProjections,
            propagate_empty_relation::PropagateEmptyRelation,
        };
        use datafusion_common::tree_node::TreeNodeRecursion::{Continue, Jump};
        let context = OptimizerContext::new_with_config_options(Arc::new(config.clone()));
        let plan = crate::function::cast_plan::prune(plan, &context)?;
        let optimizer = Optimizer::with_rules(vec![
            Arc::new(PropagateEmptyRelation::new()),
            Arc::new(OptimizeProjections::new()),
        ]);
        let live = optimizer.optimize(plan.clone(), &context, |_, _| {})?;
        live.apply_with_subqueries(|node| {
            let schema = datafusion_expr::utils::merge_schema(&node.inputs());
            node.apply_expressions(|expr| {
                expr.apply(|e| {
                    // Spark defers failing folds in conditional branches,
                    // but it still folds constants under AND and OR.
                    if crate::function::cast_plan::conditional(e) {
                        return Ok(Jump);
                    }
                    if let Expr::ScalarFunction(f) = e
                        && let Some(sequence) =
                            f.func.inner().downcast_ref::<SparkSequence>()
                        && let Some((i, error)) =
                            sequence.invalid_cast(&f.args, &schema, config)
                    {
                        // A row-dependent sequence folds its constant casts
                        // independently. A foldable call stops at the first NULL.
                        if f.args[..i].iter().all(|a| {
                            matches!(a.nullable(&schema), Ok(false))
                                || SparkSequence::constant(a, config)
                                    .is_some_and(|v| !v.is_null())
                        }) || Self::row_dependent(&f.args, node)
                        {
                            return Err(error);
                        }
                    }
                    Ok(Continue)
                })
            })
        })?;
        Ok(plan)
    }

    fn resolve(
        plan: LogicalPlan,
        outer: &[Arc<LogicalPlan>],
        config: &ConfigOptions,
        invalid: &mut bool,
    ) -> Result<Transformed<LogicalPlan>> {
        use datafusion::optimizer::utils::NamePreserver;
        plan.transform_up(|plan| {
            // ON expressions see both inputs, including the side that is
            // absent from the output of a semi or anti join.
            let inputs: &[Arc<LogicalPlan>] = match &plan {
                LogicalPlan::Projection(p) => &[Arc::clone(&p.input)],
                LogicalPlan::Filter(f) => &[Arc::clone(&f.input)],
                LogicalPlan::Aggregate(a) => &[Arc::clone(&a.input)],
                LogicalPlan::Sort(s) => &[Arc::clone(&s.input)],
                LogicalPlan::Window(w) => &[Arc::clone(&w.input)],
                LogicalPlan::Join(j) => &[Arc::clone(&j.left), Arc::clone(&j.right)],
                _ => &[],
            };
            // Outer references in a subquery are resolved against the
            // inputs of the node that owns the subquery expression.
            plan.map_subqueries(|sub| Self::resolve(sub, inputs, config, invalid))?
                .transform_parent(|plan| {
                    if !crate::function::cast_plan::node_contains(&plan, |e| {
                        matches!(e, Expr::ScalarFunction(f) if f.func.inner().is::<SparkSequence>())
                    })? {
                        return Ok(Transformed::no(plan));
                    }
                    let schema = datafusion_expr::utils::merge_schema(&plan.inputs());
                    let names = NamePreserver::new(&plan);
                    plan.map_expressions(|expr| {
                        let name = names.save(&expr);
                        let result = expr.transform_up(|expr| {
                            Self::rewrite(expr, &schema, inputs, outer, config, invalid)
                        })?;
                        Ok(result.update_data(|expr| name.restore(expr)))
                    })
                })
        })
    }
}

#[cfg(feature = "core")]
#[derive(Default)]
struct DayTimeStep<'a> {
    outer: &'a [Arc<LogicalPlan>],
    // A projection can reference the same input repeatedly, e.g. coalesce(s, s).
    // Cache by node identity for one immutable plan walk so nested projections
    // don't double the work at every level.
    columns: std::collections::HashMap<(*const LogicalPlan, usize, Vec<usize>), bool>,
    // Structs and map entries can hold both kinds. The next selected
    // field is at the end of the stack.
    fields: Vec<usize>,
}

#[cfg(feature = "core")]
impl DayTimeStep<'_> {
    // A SQL interval literal is day-time even when referenced through a column.
    // A calendar interval from make_interval or a physical input must retain
    // its distinct day and elapsed fields. Never inspect a folded value.
    fn check(&mut self, expr: &Expr, input: &[Arc<LogicalPlan>]) -> bool {
        match expr {
            Expr::Literal(ScalarValue::IntervalMonthDayNano(Some(v)), _) => v.months == 0,
            Expr::Literal(v, _) => v.is_null(),
            Expr::Alias(a) => self.check(&a.expr, input),
            Expr::Negative(e) => self.check(e, input),
            Expr::BinaryExpr(b) if matches!(b.op, Operator::Plus | Operator::Minus) => {
                self.check(&b.left, input) && self.check(&b.right, input)
            }
            Expr::BinaryExpr(b)
                if matches!(b.op, Operator::Multiply | Operator::Divide) =>
            {
                // Scaling by a number leaves the interval kind unchanged.
                self.check(&b.left, input)
            }
            Expr::Case(c) => {
                c.when_then_expr.iter().all(|(_, v)| self.check(v, input))
                    && c.else_expr.as_ref().is_none_or(|v| self.check(v, input))
            }
            // stack returns rows of positional fields. The same field
            // in each row can supply the step, including a map entry.
            Expr::ScalarFunction(f)
                if f.func
                    .inner()
                    .is::<crate::function::generator::stack::SparkStack>() =>
            {
                let Ok(DataType::List(item)) = Self::data_type(expr, input) else {
                    return false;
                };
                let DataType::Struct(fields) = item.data_type() else {
                    return false;
                };
                let Some(i) = self.fields.pop() else {
                    return false;
                };
                let result = i < fields.len()
                    && f.args
                        .iter()
                        .skip(1 + i)
                        .step_by(fields.len())
                        .all(|value| self.check(value, input));
                self.fields.push(i);
                result
            }
            Expr::ScalarFunction(f) => self.scalar(f, input),
            Expr::AggregateFunction(f) => self.arguments(&f.params.args, input),
            Expr::WindowFunction(f) => self.arguments(&f.params.args, input),
            Expr::ScalarSubquery(s) => self.column(&s.subquery, 0),
            Expr::Cast(c) => {
                let Ok(from) = Self::data_type(&c.expr, input) else {
                    return false;
                };
                match Self::cast_source(&from, c.field.data_type(), &self.fields) {
                    Some(
                        DataType::Null
                        | DataType::Duration(_)
                        | DataType::Interval(IntervalUnit::DayTime),
                    ) => true,
                    Some(DataType::Interval(IntervalUnit::MonthDayNano)) => {
                        self.check(&c.expr, input)
                    }
                    _ => matches!(c.expr.as_ref(), Expr::Literal(v, _) if v.is_null()),
                }
            }
            Expr::Column(c) | Expr::OuterReferenceColumn(_, c) => {
                let scope = if matches!(expr, Expr::Column(_)) {
                    input
                } else {
                    self.outer
                };
                scope.iter().any(|plan| {
                    plan.schema()
                        .index_of_column(c)
                        .is_ok_and(|i| self.column(plan, i))
                })
            }
            _ => false,
        }
    }

    // Coercion may cast an entire container just to widen a key or a
    // sibling field. Follow only the selected step through that cast.
    // Lists preserve the path, and maps store a struct of key and value.
    fn cast_source(from: &DataType, to: &DataType, path: &[usize]) -> Option<DataType> {
        use datafusion_common::utils::base_type;
        match (base_type(from), base_type(to)) {
            (DataType::Null, _) => Some(DataType::Null),
            (DataType::Map(src, _), DataType::Map(dst, _)) => {
                Self::cast_source(src.data_type(), dst.data_type(), path)
            }
            (DataType::Struct(src), DataType::Struct(dst)) => {
                let (&i, rest) = path.split_last()?;
                let (a, b) = (src.get(i)?, dst.get(i)?);
                // Arrow can reorder struct fields by name.
                if a.name() != b.name() {
                    return None;
                }
                Self::cast_source(a.data_type(), b.data_type(), rest)
            }
            (src, _) if path.is_empty() => Some(src),
            _ => None,
        }
    }

    fn data_type(expr: &Expr, input: &[Arc<LogicalPlan>]) -> Result<DataType> {
        match input {
            [p] => expr.get_type(p.schema()),
            [l, r] => expr.get_type(&datafusion_expr::utils::merge_schema(&[l, r])),
            _ => expr.get_type(&DFSchema::empty()),
        }
    }

    fn scalar(
        &mut self,
        f: &datafusion_expr::expr::ScalarFunction,
        input: &[Arc<LogicalPlan>],
    ) -> bool {
        use crate::function::map::map_from_arrays::MapFromArrays;
        use datafusion_functions::core::{
            getfield::GetFieldFunc, named_struct::NamedStructFunc, nullif::NullIfFunc,
            nvl2::NVL2Func, r#struct::StructFunc,
        };
        use datafusion_functions_nested::{
            arrays_zip::ArraysZip, map::MapFunc, map_extract::MapExtract,
            map_keys::MapKeysFunc, map_values::map_values_udf,
        };

        let func = f.func.inner();
        let mut field = |base: &Expr, index| {
            self.fields.push(index);
            let result = self.check(base, input);
            self.fields.pop();
            result
        };
        match f.args.as_slice() {
            [_, yes, no] if func.is::<NVL2Func>() => {
                self.check(yes, input) && self.check(no, input)
            }
            [value, _] if func.is::<NullIfFunc>() => self.check(value, input),
            // A map is a list of (key, value) entries. Keep the same field
            // index through map_from_entries until we reach the entry struct.
            [map] if func.is::<MapKeysFunc>() => field(map, 0),
            [map] if f.func == map_values_udf() => field(map, 1),
            [map, _] if func.is::<MapExtract>() => field(map, 1),
            [base, key] if func.is::<GetFieldFunc>() => {
                match Self::data_type(base, input) {
                    Ok(DataType::Map(..)) => field(base, 1),
                    Ok(DataType::Struct(fields)) => key
                        .as_literal()
                        .and_then(|v| v.try_as_str().flatten())
                        .and_then(|name| fields.find(name))
                        .is_some_and(|(i, _)| field(base, i)),
                    _ => false,
                }
            }
            // arrays_zip builds one struct field per array. Map constructors
            // likewise take separate arrays for keys and values.
            args if func.is::<NamedStructFunc>()
                || func.is::<StructFunc>()
                || func.is::<ArraysZip>()
                || func.is::<MapFunc>()
                || func.is::<MapFromArrays>() =>
            {
                let Some(i) = self.fields.pop() else {
                    return false;
                };
                // Only named_struct interleaves field names with the values.
                let arg = if func.is::<NamedStructFunc>() {
                    2 * i + 1
                } else {
                    i
                };
                let result = args.get(arg).is_some_and(|e| self.check(e, input));
                self.fields.push(i);
                result
            }
            args => self.arguments(args, input),
        }
    }

    // Follow interval values, not predicates, offsets or ordering keys. A
    // selector preserves day-time semantics only if all its interval inputs
    // do. Constructors such as make_interval take numbers, not intervals.
    fn arguments(&mut self, args: &[Expr], input: &[Arc<LogicalPlan>]) -> bool {
        // A selector may read the interval from an array, map or struct.
        fn contains_interval(t: &DataType) -> bool {
            match datafusion_common::utils::base_type(t) {
                DataType::Interval(IntervalUnit::MonthDayNano) => true,
                DataType::Map(f, _) => contains_interval(f.data_type()),
                DataType::Struct(fields) => {
                    fields.iter().any(|f| contains_interval(f.data_type()))
                }
                _ => false,
            }
        }
        let mut found = false;
        for arg in args {
            let Ok(t) = Self::data_type(arg, input) else {
                return false;
            };
            if contains_interval(&t) {
                if !self.check(arg, input) {
                    return false;
                }
                found = true;
            }
        }
        found
    }

    fn column(&mut self, plan: &LogicalPlan, i: usize) -> bool {
        use datafusion_expr::logical_plan::Distinct;
        let key = (std::ptr::from_ref(plan), i, self.fields.clone());
        if let Some(&result) = self.columns.get(&key) {
            return result;
        }
        let result = match plan {
            LogicalPlan::Distinct(Distinct::All(p)) => self.column(p, i),
            LogicalPlan::Unnest(u) => {
                // Lists and unchanged columns retain the selected field path.
                // An expanded struct contributes one output per field, in order.
                let source = u.dependency_indices[i];
                if u.struct_type_columns.contains(&source) {
                    let first = u.dependency_indices.partition_point(|&j| j < source);
                    self.fields.push(i - first);
                    let result = self.column(&u.input, source);
                    self.fields.pop();
                    result
                } else {
                    self.column(&u.input, source)
                }
            }
            LogicalPlan::Window(w) => {
                // Window appends its results after the unchanged input fields.
                let width = w.input.schema().fields().len();
                if i < width {
                    self.column(&w.input, i)
                } else {
                    w.window_expr
                        .get(i - width)
                        .is_some_and(|e| self.check(e, std::slice::from_ref(&w.input)))
                }
            }
            LogicalPlan::Aggregate(a) => {
                plan.columnized_output_exprs().is_ok_and(|exprs| {
                    exprs.get(i).is_some_and(|(expr, _)| {
                        self.check(expr, std::slice::from_ref(&a.input))
                    })
                })
            }
            LogicalPlan::SubqueryAlias(a) => self.column(&a.input, i),
            LogicalPlan::Union(u) => u.inputs.iter().all(|p| self.column(p, i)),
            LogicalPlan::Join(_)
            | LogicalPlan::Filter(_)
            | LogicalPlan::Limit(_)
            | LogicalPlan::Sort(_)
            | LogicalPlan::Repartition(_) => {
                let (qualifier, field) = plan.schema().qualified_field(i);
                plan.inputs().iter().any(|p| {
                    p.schema()
                        .index_of_column_by_name(qualifier, field.name())
                        .is_some_and(|j| self.column(p, j))
                })
            }
            LogicalPlan::Projection(p) => {
                self.check(&p.expr[i], std::slice::from_ref(&p.input))
            }
            LogicalPlan::Values(v) => v.values.iter().all(|r| self.check(&r[i], &[])),
            _ => false,
        };
        self.columns.insert(key, result);
        result
    }
}

#[cfg(feature = "core")]
impl SequenceDates {
    fn is_one(expr: &Expr) -> bool {
        // Every floating-point type represents integer one exactly.
        let literal = match expr {
            Expr::Cast(c) if c.field.data_type().is_floating() => c.expr.as_ref(),
            _ => expr,
        };
        literal.as_literal().is_some_and(|v| {
            v.data_type().is_numeric()
                && ScalarValue::new_one(&v.data_type()).is_ok_and(|one| one == *v)
        })
    }

    fn rewrite(
        mut expr: Expr,
        schema: &DFSchema,
        input: &[Arc<LogicalPlan>],
        outer: &[Arc<LogicalPlan>],
        config: &ConfigOptions,
        invalid: &mut bool,
    ) -> Result<Transformed<Expr>> {
        use crate::function::datetime::special::SpecialDateTime;
        let Expr::ScalarFunction(call) = &mut expr else {
            return Ok(Transformed::no(expr));
        };
        let Some(sequence) = call.func.inner().downcast_ref::<SparkSequence>() else {
            return Ok(Transformed::no(expr));
        };
        let mut changed = false;
        // Only a string promoted to DATE by ANSI coercion can be special.
        if config.execution.enable_ansi_mode
            && call.args.len() >= 2
            && let (Ok(start), Ok(stop)) =
                (call.args[0].get_type(schema), call.args[1].get_type(schema))
        {
            let bounds = [start, stop];
            if find_wider_common_type(&bounds, true) == Some(DataType::Date32)
                && let Some(index) = bounds.iter().position(string_input)
                && let Some(value) =
                    SpecialDateTime::from_expr(&call.args[index], schema, config)
            {
                let tz = config
                    .execution
                    .time_zone
                    .as_ref()
                    .map_or("UTC", |tz| tz.as_str());
                let day = value.date(TimeZoneRules::parse(tz)?)?;
                call.args[index] = datafusion_expr::lit(ScalarValue::Date32(Some(day)));
                changed = true;
            }
        }
        if config.execution.enable_ansi_mode && !*invalid {
            *invalid = sequence.invalid_cast(&call.args, schema, config).is_some();
        }
        if let Some(step) = call.args.get_mut(2)
            && matches!(
                step.get_type(schema),
                Ok(DataType::Interval(IntervalUnit::MonthDayNano))
            )
        {
            // Arrow cannot evaluate interval * 1 or interval / 1. Remove
            // identity scaling even inside a selector, without simplifying
            // away the interval constructors that tell us the step kind.
            let result = std::mem::take(step).transform_up(|expr| match expr {
                Expr::BinaryExpr(b)
                    if matches!(b.op, Operator::Multiply | Operator::Divide)
                        && Self::is_one(&b.right)
                        && matches!(
                            b.left.get_type(schema),
                            Ok(DataType::Interval(IntervalUnit::MonthDayNano))
                        ) =>
                {
                    Ok(Transformed::yes(*b.left))
                }
                _ => Ok(Transformed::no(expr)),
            })?;
            *step = result.data;
            changed |= result.transformed;
            let mut origin = DayTimeStep {
                outer,
                ..Default::default()
            };
            if !sequence.day_time_step && origin.check(step, input) {
                call.func = Arc::new(ScalarUDF::from(SparkSequence {
                    day_time_step: true,
                    ..sequence.clone()
                }));
                changed = true;
            }
        }
        Ok(Transformed::new_transformed(expr, changed))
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
        use arrow::datatypes::IntervalDayTime;
        let start = Arc::new(Date32Array::from(vec![0])) as ArrayRef;
        let stop = Arc::new(Date32Array::from(vec![2])) as ArrayRef;
        for step in [
            Arc::new(DurationSecondArray::from(vec![86_400])) as ArrayRef,
            Arc::new(DurationMillisecondArray::from(vec![86_400_000])),
            Arc::new(IntervalDayTimeArray::from(vec![IntervalDayTime::new(
                0, 86_400_000,
            )])),
        ] {
            let result = sequence::<Date32Type>(&start, &stop, Some(&step), Some("UTC"))?;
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
            let err = sequence::<Date32Type>(&start, &stop, Some(&step), Some("UTC"))
                .unwrap_err();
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
            let err = sequence::<Date32Type>(&date, &date, Some(&step), Some("UTC"))
                .unwrap_err();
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
        let err = sequence::<Int32Type>(&start, &stop, None, None).unwrap_err();
        assert!(err.to_string().contains("list offset limit"));
    }

    #[test]
    fn sequence_includes_last_representable_value() -> Result<()> {
        let start =
            Arc::new(Int64Array::from(vec![i64::MAX - 1, i64::MIN + 1])) as ArrayRef;
        let stop = Arc::new(Int64Array::from(vec![i64::MAX, i64::MIN])) as ArrayRef;
        let result = sequence::<Int64Type>(&start, &stop, None, None)?;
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
