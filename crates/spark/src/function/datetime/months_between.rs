// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use super::timezone::SparkTimeZone;
use crate::function::nullability::{SparkNullability, spark_nullability};
use arrow::array::{Array, ArrayRef, AsArray, Float64Builder};
use arrow::datatypes::{
    ArrowTimestampType, DataType, Date32Type, TimeUnit, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType,
};
use chrono::{Datelike, NaiveDate};
use datafusion_common::types::{
    NativeType, logical_boolean, logical_date, logical_string,
};
use datafusion_common::{Result, ScalarValue, exec_datafusion_err, internal_err};
use datafusion_expr::{
    Coercion, ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    TypeSignature, TypeSignatureClass, Volatility,
};
use datafusion_macros::user_doc;

/// Microseconds in a day, used to split a local date-time into a day count.
const MICROS_PER_DAY: i64 = 86_400_000_000;

/// Spark's `MonthsBetween` is a null-intolerant `TernaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `months_between` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#months_between>
#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = "Returns the number of months from `timestamp2` to `timestamp1` as a DOUBLE. \
        The result is positive when `timestamp1` is later. If both values fall on the same day of the month, \
        or both fall on the last day of their month, the time of day is ignored and the result is a whole \
        number of months. Otherwise the fractional part assumes 31 days per month. DataFusion has no built-in \
        `months_between`. Both values are split into date and time of day in the session time zone \
        (`datafusion.execution.time_zone`). Returns NULL if any argument is NULL.",
    syntax_example = "months_between(timestamp1, timestamp2[, roundOff])",
    sql_example = r#"```sql
> SELECT months_between('1997-02-28 10:30:00', '1996-10-30');
3.94959677
> SELECT months_between('1997-02-28 10:30:00', '1996-10-30', false);
3.9495967741935485
> SELECT months_between(timestamp'2015-09-16 12:00:00', date'2015-02-16');
7.0
> SELECT months_between(timestamp'2014-09-30 23:30:00', '2014-09-15 11:30:00');
0.5
> SELECT months_between(timestamp'2015-01-31 00:00:00', timestamp'2015-03-31 22:00:00');
-2.0
```"#,
    argument(
        name = "timestamp1",
        description = "The later timestamp. DATE, STRING and TIMESTAMP_NTZ values are cast to TIMESTAMP in the session time zone. NULL returns NULL."
    ),
    argument(
        name = "timestamp2",
        description = "The earlier timestamp. DATE, STRING and TIMESTAMP_NTZ values are cast to TIMESTAMP in the session time zone. NULL returns NULL."
    ),
    argument(
        name = "roundOff",
        description = "Whether to round the result to 8 decimal places. Defaults to true. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkMonthsBetween {
    signature: Signature,
}

impl Default for SparkMonthsBetween {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkMonthsBetween {
    pub fn new() -> Self {
        // Spark declares (TIMESTAMP, TIMESTAMP, BOOLEAN) with
        // `ImplicitCastInputTypes`, so DATE, STRING and TIMESTAMP_NTZ arguments
        // are implicitly cast to TIMESTAMP (microseconds, no zone; the session
        // time zone is applied in `invoke_with_args`).
        let timestamp = Coercion::new_implicit(
            TypeSignatureClass::Timestamp,
            vec![
                TypeSignatureClass::Native(logical_date()),
                TypeSignatureClass::Native(logical_string()),
            ],
            NativeType::Timestamp(TimeUnit::Microsecond, None),
        );
        let boolean = Coercion::new_implicit(
            TypeSignatureClass::Native(logical_boolean()),
            vec![TypeSignatureClass::Native(logical_string())],
            NativeType::Boolean,
        );
        Self {
            signature: Signature::one_of(
                vec![
                    TypeSignature::Coercible(vec![timestamp.clone(), timestamp.clone()]),
                    TypeSignature::Coercible(vec![timestamp.clone(), timestamp, boolean]),
                ],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for SparkMonthsBetween {
    fn name(&self) -> &str {
        "months_between"
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Float64)
    }

    spark_nullability!(NULLABILITY, return_type);

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let ScalarFunctionArgs {
            args,
            number_rows,
            config_options,
            ..
        } = args;
        if args.len() != 2 && args.len() != 3 {
            return internal_err!(
                "months_between expects 2 or 3 arguments, got {}",
                args.len()
            );
        }
        let session_tz = match &config_options.execution.time_zone {
            Some(time_zone) => SparkTimeZone::parse(time_zone.as_str())?,
            None => SparkTimeZone::parse("UTC")?,
        };

        let ts1 = args[0].clone().into_array(number_rows)?;
        let ts2 = args[1].clone().into_array(number_rows)?;
        let round_off = match args.get(2) {
            Some(arg) => arg.clone().into_array(number_rows)?,
            None => Arc::new(arrow::array::BooleanArray::from(vec![true; number_rows]))
                as ArrayRef,
        };

        let (ts1, ts1_has_zone) = timestamp_micros(&ts1)?;
        let (ts2, ts2_has_zone) = timestamp_micros(&ts2)?;
        let round_off = boolean_values(&round_off, number_rows)?;

        let mut builder = Float64Builder::with_capacity(number_rows);
        for i in 0..number_rows {
            match (ts1[i], ts2[i], round_off[i]) {
                (Some(t1), Some(t2), Some(round)) => {
                    let (date1, seconds1) =
                        split_timestamp(t1, ts1_has_zone, &session_tz)?;
                    let (date2, seconds2) =
                        split_timestamp(t2, ts2_has_zone, &session_tz)?;
                    builder.append_value(months_between_values(
                        date1, seconds1, date2, seconds2, round,
                    ));
                }
                _ => builder.append_null(),
            }
        }
        let result: ArrayRef = Arc::new(builder.finish());
        // With only scalar arguments return a scalar, as the other
        // functions in this crate do; the caller broadcasts it.
        if args.iter().all(|a| matches!(a, ColumnarValue::Scalar(_))) {
            return Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                &result, 0,
            )?));
        }
        Ok(ColumnarValue::Array(result))
    }
}

/// The timestamps in `array`, normalized to microseconds since the epoch,
/// plus whether they already carry a time zone.
///
/// A timestamp with a zone is an absolute instant. A timestamp without one is
/// a wall clock in the session time zone (Spark's `TIMESTAMP_NTZ`, which the
/// issue says is cast to `TIMESTAMP` in the session zone first). An untyped
/// NULL becomes all NULLs.
fn timestamp_micros(array: &ArrayRef) -> Result<(Vec<Option<i64>>, bool)> {
    match array.data_type() {
        DataType::Timestamp(TimeUnit::Second, tz) => Ok((
            read_scaled::<TimestampSecondType>(array, 1_000_000)?,
            tz.is_some(),
        )),
        DataType::Timestamp(TimeUnit::Millisecond, tz) => Ok((
            read_scaled::<TimestampMillisecondType>(array, 1_000)?,
            tz.is_some(),
        )),
        DataType::Timestamp(TimeUnit::Microsecond, tz) => Ok((
            read_scaled::<TimestampMicrosecondType>(array, 1)?,
            tz.is_some(),
        )),
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => {
            let primitive = array.as_primitive::<TimestampNanosecondType>();
            Ok((
                primitive.iter().map(|v| v.map(|v| v / 1_000)).collect(),
                tz.is_some(),
            ))
        }
        DataType::Null => Ok((vec![None; array.len()], false)),
        other => {
            internal_err!("months_between expects TIMESTAMP arguments, got {other}")
        }
    }
}

/// The values of a timestamp array, scaled to microseconds. The scale is
/// exact for second, millisecond and microsecond units; nanoseconds are
/// truncated toward zero, as Spark's microsecond timestamps have no finer
/// part to keep.
fn read_scaled<T: ArrowTimestampType>(
    array: &ArrayRef,
    scale: i64,
) -> Result<Vec<Option<i64>>> {
    let primitive = array.as_primitive::<T>();
    let mut values = Vec::with_capacity(primitive.len());
    for value in primitive.iter() {
        values.push(match value {
            Some(value) => Some(value.checked_mul(scale).ok_or_else(|| {
                exec_datafusion_err!("months_between: timestamp value {value} overflows")
            })?),
            None => None,
        });
    }
    Ok(values)
}

/// The booleans in `array`, or all NULLs for an untyped NULL.
fn boolean_values(array: &ArrayRef, number_rows: usize) -> Result<Vec<Option<bool>>> {
    match array.data_type() {
        DataType::Boolean => Ok(array.as_boolean().iter().collect()),
        DataType::Null => Ok(vec![None; number_rows]),
        other => {
            internal_err!("months_between expects a BOOLEAN roundOff, got {other}")
        }
    }
}

/// Splits an instant into its local calendar date and the whole seconds
/// elapsed since local midnight, in `tz`.
///
/// The seconds are elapsed time since the start of the local day
/// (`daysToMicros` in Spark), not wall-clock fields: on a daylight saving
/// transition day they differ by an hour. Sub-second parts are dropped, as
/// Spark takes `MICROSECONDS.toSeconds`.
fn split_timestamp(
    instant_micros: i64,
    has_zone: bool,
    tz: &SparkTimeZone,
) -> Result<(NaiveDate, i64)> {
    let rules = tz.rules();
    // A timestamp without a zone is a wall clock in the session zone, so the
    // instant is the wall clock converted to UTC; a timestamp with a zone is
    // already an absolute instant, and its local time is the wall clock.
    let (instant, local_micros) = if has_zone {
        (
            instant_micros,
            rules.adjust_to_local_time::<TimestampMicrosecondType>(instant_micros)?,
        )
    } else {
        (
            rules.local_to_utc::<TimestampMicrosecondType>(instant_micros)?,
            instant_micros,
        )
    };
    let days = local_micros.div_euclid(MICROS_PER_DAY);
    let days_i32 = i32::try_from(days).map_err(|_| {
        exec_datafusion_err!(
            "months_between: timestamp {instant_micros} is outside the supported date range"
        )
    })?;
    let date = Date32Type::to_naive_date_opt(days_i32).ok_or_else(|| {
        exec_datafusion_err!(
            "months_between: timestamp {instant_micros} is outside the supported date range"
        )
    })?;
    let midnight_local = days.checked_mul(MICROS_PER_DAY).ok_or_else(|| {
        exec_datafusion_err!(
            "months_between: timestamp {instant_micros} is outside the supported date range"
        )
    })?;
    let midnight_utc = rules.local_to_utc::<TimestampMicrosecondType>(midnight_local)?;
    let seconds = instant.checked_sub(midnight_utc).ok_or_else(|| {
        exec_datafusion_err!("months_between: timestamp {instant_micros} overflows")
    })? / 1_000_000;
    Ok((date, seconds))
}

/// The number of months from (`date2`, `seconds2`) to (`date1`, `seconds1`),
/// following Spark's `DateTimeUtils.monthsBetween`.
///
/// When both values fall on the same day of the month, or both fall on the
/// last day of their month, the time of day is ignored and the result is the
/// whole-month difference. Otherwise the fractional part assumes 31 days per
/// month: the day difference plus the seconds difference as a fraction of a
/// day, all divided by 31.
fn months_between_values(
    date1: NaiveDate,
    seconds1: i64,
    date2: NaiveDate,
    seconds2: i64,
    round_off: bool,
) -> f64 {
    let months = (date1.year() - date2.year()) * 12
        + (date1.month() as i32 - date2.month() as i32);
    let day1 = date1.day();
    let day2 = date2.day();
    if day1 == day2
        || (day1 == days_in_month(date1.year(), date1.month() as i32) as u32
            && day2 == days_in_month(date2.year(), date2.month() as i32) as u32)
    {
        return months as f64;
    }
    let fraction = (f64::from(day1 as i32 - day2 as i32)
        + (seconds1 - seconds2) as f64 / 86_400.0)
        / 31.0;
    let result = months as f64 + fraction;
    if round_off {
        round_to_8_places(result)
    } else {
        result
    }
}

/// `Math.round(value * 1e8) / 1e8` as Java computes it: `Math.round` rounds half
/// toward positive infinity, while Rust `f64::round` rounds half away from
/// zero, so a negative result landing exactly on a half would differ.
fn round_to_8_places(value: f64) -> f64 {
    ((value * 1e8) + 0.5).floor() / 1e8
}

/// Proleptic Gregorian leap year rule, as used by `java.time`.
fn is_leap_year(year: i32) -> bool {
    year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
}

fn days_in_month(year: i32, month: i32) -> i32 {
    match month {
        2 if is_leap_year(year) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        BooleanArray, TimestampMicrosecondArray, TimestampMillisecondArray,
        TimestampSecondArray,
    };
    use arrow::datatypes::Field;
    use datafusion_common::ScalarValue;
    use datafusion_common::config::ConfigOptions;
    use datafusion_expr::ReturnFieldArgs;

    /// Microseconds since the epoch for a wall clock, as if it were UTC.
    fn micros(
        year: i32,
        month: u32,
        day: u32,
        hour: u32,
        minute: u32,
        second: u32,
    ) -> i64 {
        NaiveDate::from_ymd_opt(year, month, day)
            .unwrap()
            .and_hms_opt(hour, minute, second)
            .unwrap()
            .and_utc()
            .timestamp_micros()
    }

    fn invoke(
        args: Vec<ColumnarValue>,
        number_rows: usize,
        time_zone: Option<&str>,
    ) -> Result<ColumnarValue> {
        let mut config = ConfigOptions::default();
        config.execution.time_zone = time_zone.map(str::parse).transpose()?;
        let arg_fields = args
            .iter()
            .enumerate()
            .map(|(i, arg)| Arc::new(Field::new(format!("a{i}"), arg.data_type(), true)))
            .collect();
        SparkMonthsBetween::new().invoke_with_args(ScalarFunctionArgs {
            args,
            arg_fields,
            number_rows,
            return_field: Arc::new(Field::new("months_between", DataType::Float64, true)),
            config_options: Arc::new(config),
        })
    }

    fn ts(value: Option<i64>) -> ColumnarValue {
        ColumnarValue::Scalar(ScalarValue::TimestampMicrosecond(value, None))
    }

    fn ts_tz(value: Option<i64>, tz: &str) -> ColumnarValue {
        ColumnarValue::Scalar(ScalarValue::TimestampMicrosecond(
            value,
            Some(Arc::from(tz)),
        ))
    }

    fn boolean(value: Option<bool>) -> ColumnarValue {
        ColumnarValue::Scalar(ScalarValue::Boolean(value))
    }

    fn scalar(result: ColumnarValue) -> Result<Option<f64>> {
        let ColumnarValue::Scalar(ScalarValue::Float64(value)) = result else {
            panic!("expected a Float64 scalar, got {result:?}");
        };
        Ok(value)
    }

    #[test]
    fn issue_examples() -> Result<()> {
        // months_between('1997-02-28 10:30:00', '1996-10-30')
        let ts1 = ts(Some(micros(1997, 2, 28, 10, 30, 0)));
        let ts2 = ts(Some(micros(1996, 10, 30, 0, 0, 0)));
        assert_eq!(
            scalar(invoke(vec![ts1.clone(), ts2.clone()], 1, None)?)?,
            Some(3.94959677)
        );
        assert_eq!(
            scalar(invoke(
                vec![ts1.clone(), ts2.clone(), boolean(Some(false))],
                1,
                None
            )?)?,
            Some(3.9495967741935485)
        );
        // Negative of the same pair.
        assert_eq!(
            scalar(invoke(vec![ts2.clone(), ts1.clone()], 1, None)?)?,
            Some(-3.94959677)
        );
        // Same day of month: time of day is ignored.
        assert_eq!(
            scalar(invoke(
                vec![
                    ts(Some(micros(2015, 9, 16, 12, 0, 0))),
                    ts(Some(micros(2015, 2, 16, 0, 0, 0))),
                ],
                1,
                None
            )?)?,
            Some(7.0)
        );
        assert_eq!(
            scalar(invoke(
                vec![
                    ts(Some(micros(2015, 1, 30, 11, 52, 0))),
                    ts(Some(micros(2015, 1, 30, 11, 50, 0))),
                ],
                1,
                None
            )?)?,
            Some(0.0)
        );
        // Both last day of month: whole months, time ignored.
        assert_eq!(
            scalar(invoke(
                vec![
                    ts(Some(micros(2014, 9, 30, 23, 30, 0))),
                    ts(Some(micros(2015, 7, 31, 0, 0, 0))),
                ],
                1,
                None
            )?)?,
            Some(-10.0)
        );
        assert_eq!(
            scalar(invoke(
                vec![
                    ts(Some(micros(2015, 1, 31, 0, 0, 0))),
                    ts(Some(micros(2015, 3, 31, 22, 0, 0))),
                ],
                1,
                None
            )?)?,
            Some(-2.0)
        );
        assert_eq!(
            scalar(invoke(
                vec![
                    ts(Some(micros(2015, 3, 31, 22, 0, 0))),
                    ts(Some(micros(2015, 2, 28, 0, 0, 0))),
                ],
                1,
                None
            )?)?,
            Some(1.0)
        );
        // Fractional: 15.5 days / 31.
        assert_eq!(
            scalar(invoke(
                vec![
                    ts(Some(micros(2014, 9, 30, 23, 30, 0))),
                    ts(Some(micros(2014, 9, 15, 11, 30, 0))),
                ],
                1,
                None
            )?)?,
            Some(0.5)
        );
        // Feb 28 1997 and Feb 29 2000 are both last days of month.
        assert_eq!(
            scalar(invoke(
                vec![
                    ts(Some(micros(1997, 2, 28, 10, 30, 0))),
                    ts(Some(micros(2000, 2, 29, 0, 0, 0))),
                ],
                1,
                None
            )?)?,
            Some(-36.0)
        );
        // The time-zone example, in UTC.
        assert_eq!(
            scalar(invoke(
                vec![
                    ts(Some(micros(2000, 2, 29, 0, 0, 0))),
                    ts(Some(micros(1997, 3, 1, 0, 0, 0))),
                ],
                1,
                None
            )?)?,
            Some(35.90322581)
        );
        Ok(())
    }

    #[test]
    fn feb_28_in_a_leap_year_is_not_the_last_day() -> Result<()> {
        // Feb 28 2016 is not the last day (2016 is a leap year), so against Mar 31
        // the fractional path applies: -1 + (28 - 31) / 31.
        assert_eq!(
            scalar(invoke(
                vec![
                    ts(Some(micros(2016, 2, 28, 0, 0, 0))),
                    ts(Some(micros(2016, 3, 31, 0, 0, 0))),
                ],
                1,
                None
            )?)?,
            Some(-1.09677419)
        );
        Ok(())
    }

    #[test]
    fn sub_second_parts_are_dropped() -> Result<()> {
        // Two timestamps differing only in microseconds, on different days:
        // both have 0 whole seconds, so the fraction is exactly 1 / 31.
        let ts1 = ColumnarValue::Scalar(ScalarValue::TimestampMicrosecond(
            Some(micros(2015, 1, 16, 0, 0, 0) + 1),
            None,
        ));
        let ts2 = ts(Some(micros(2015, 1, 15, 0, 0, 0)));
        assert_eq!(scalar(invoke(vec![ts1, ts2], 1, None)?)?, Some(0.03225806));
        // One whole second more: (1 + 1 / 86400) / 31.
        let ts1 = ts(Some(micros(2015, 1, 16, 0, 0, 1)));
        let ts2 = ts(Some(micros(2015, 1, 15, 0, 0, 0)));
        assert_eq!(scalar(invoke(vec![ts1, ts2], 1, None)?)?, Some(0.03225844));
        Ok(())
    }

    #[test]
    fn nulls_return_null() -> Result<()> {
        for args in [
            vec![ts(None), ts(Some(0))],
            vec![ts(Some(0)), ts(None)],
            vec![ts(None), ts(None)],
            vec![ts(Some(0)), ts(Some(0)), boolean(None)],
            vec![ts(None), ts(Some(0)), boolean(Some(true))],
        ] {
            assert_eq!(scalar(invoke(args, 1, None)?)?, None);
        }
        Ok(())
    }

    #[test]
    fn round_off_as_a_column() -> Result<()> {
        let ts1 = ColumnarValue::Array(Arc::new(TimestampMicrosecondArray::from(vec![
            Some(micros(1997, 2, 28, 10, 30, 0)),
            Some(micros(1997, 2, 28, 10, 30, 0)),
            Some(micros(1997, 2, 28, 10, 30, 0)),
        ])));
        let ts2 = ColumnarValue::Array(Arc::new(TimestampMicrosecondArray::from(vec![
            Some(micros(1996, 10, 30, 0, 0, 0)),
            Some(micros(1996, 10, 30, 0, 0, 0)),
            Some(micros(1996, 10, 30, 0, 0, 0)),
        ])));
        let round_off = ColumnarValue::Array(Arc::new(BooleanArray::from(vec![
            Some(true),
            Some(false),
            None,
        ])));
        let result = invoke(vec![ts1, ts2, round_off], 3, None)?.into_array(3)?;
        let result = result
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            vec![Some(3.94959677), Some(3.9495967741935485), None]
        );
        Ok(())
    }

    #[test]
    fn other_timestamp_units() -> Result<()> {
        // The same instants in seconds and milliseconds.
        let seconds1 = ColumnarValue::Array(Arc::new(TimestampSecondArray::from(vec![
            Some(857_125_800),
            None,
        ])));
        let seconds2 = ColumnarValue::Array(Arc::new(TimestampSecondArray::from(vec![
            Some(846_633_600),
            Some(846_633_600),
        ])));
        let result = invoke(vec![seconds1, seconds2], 2, None)?.into_array(2)?;
        let result = result
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            vec![Some(3.94959677), None]
        );

        let millis1 = ColumnarValue::Array(Arc::new(TimestampMillisecondArray::from(
            vec![Some(857_125_800_000)],
        )));
        let millis2 = ColumnarValue::Array(Arc::new(TimestampMillisecondArray::from(
            vec![Some(846_633_600_000)],
        )));
        let result = invoke(vec![millis1, millis2], 1, None)?.into_array(1)?;
        let result = result
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        assert_eq!(result.iter().collect::<Vec<_>>(), vec![Some(3.94959677)]);
        Ok(())
    }

    #[test]
    fn dst_transition_days_use_elapsed_seconds() -> Result<()> {
        // 2011-03-13 is a 23-hour day in America/Los_Angeles (clocks go
        // forward) and 2011-11-06 is a 25-hour day (clocks go back). The
        // seconds of day are elapsed time since local midnight, not wall-clock
        // fields: noon on Mar 13 is 11 hours after midnight, noon on Nov 6 is
        // 13 hours after midnight. Wall-clock fields would give 0.03225806
        // for both pairs.
        let tz = Some("America/Los_Angeles");
        // Wall-clock inputs (timestamps without a zone).
        assert_eq!(
            scalar(invoke(
                vec![
                    ts(Some(micros(2011, 3, 13, 12, 0, 0))),
                    ts(Some(micros(2011, 3, 12, 12, 0, 0))),
                ],
                1,
                tz
            )?)?,
            Some(0.03091398)
        );
        assert_eq!(
            scalar(invoke(
                vec![
                    ts(Some(micros(2011, 11, 6, 12, 0, 0))),
                    ts(Some(micros(2011, 11, 5, 12, 0, 0))),
                ],
                1,
                tz
            )?)?,
            Some(0.03360215)
        );
        // The same instants, given as timestamps with a zone.
        assert_eq!(
            scalar(invoke(
                vec![
                    ts_tz(Some(1_300_042_800_000_000), "UTC"),
                    ts_tz(Some(1_299_960_000_000_000), "UTC"),
                ],
                1,
                tz
            )?)?,
            Some(0.03091398)
        );
        assert_eq!(
            scalar(invoke(
                vec![
                    ts_tz(Some(1_320_609_600_000_000), "UTC"),
                    ts_tz(Some(1_320_519_600_000_000), "UTC"),
                ],
                1,
                tz
            )?)?,
            Some(0.03360215)
        );
        Ok(())
    }

    #[test]
    fn session_time_zone_decides_the_calendar_day() -> Result<()> {
        // The issue's time-zone example: the same two instants are whole
        // months apart in Los Angeles (both fall on Feb 28 there) and
        // fractional in UTC (Feb 29 vs Mar 1).
        let ts1 = ts(Some(micros(2000, 2, 28, 16, 0, 0)));
        let ts2 = ts(Some(micros(1997, 2, 28, 16, 0, 0)));
        assert_eq!(
            scalar(invoke(vec![ts1, ts2], 1, Some("America/Los_Angeles"))?)?,
            Some(36.0)
        );
        // The same instants, written as UTC wall clocks.
        let ts1 = ts(Some(micros(2000, 2, 29, 0, 0, 0)));
        let ts2 = ts(Some(micros(1997, 3, 1, 0, 0, 0)));
        assert_eq!(
            scalar(invoke(vec![ts1, ts2], 1, Some("UTC"))?)?,
            Some(35.90322581)
        );
        Ok(())
    }

    #[test]
    fn rounding_rounds_half_toward_positive_infinity() {
        // Java Math.round rounds half toward positive infinity; Rust
        // f64::round rounds half away from zero, which would give -3e-8 here.
        assert_eq!(round_to_8_places(-0.000000025), -0.00000002);
        assert_eq!(round_to_8_places(0.000000025), 0.00000003);
        assert_eq!(round_to_8_places(3.9495967741935485), 3.94959677);
        assert_eq!(round_to_8_places(-3.9495967741935485), -3.94959677);
    }

    #[test]
    fn extreme_years_use_proleptic_gregorian_calendar() -> Result<()> {
        // Year 1 and year 9999 cannot be written in the .slt file: DataFusion
        // timestamps are nanosecond-based, so values outside roughly
        // 1677-2262 overflow at CAST time. The microsecond kernel itself has
        // no such limit.
        assert_eq!(
            scalar(invoke(
                vec![
                    ts(Some(micros(1, 1, 15, 0, 0, 0))),
                    ts(Some(micros(1, 3, 15, 0, 0, 0))),
                ],
                1,
                None
            )?)?,
            Some(-2.0)
        );
        assert_eq!(
            scalar(invoke(
                vec![
                    ts(Some(micros(9999, 1, 31, 0, 0, 0))),
                    ts(Some(micros(9999, 12, 31, 0, 0, 0))),
                ],
                1,
                None
            )?)?,
            Some(-11.0)
        );
        Ok(())
    }

    #[test]
    fn return_field_is_float64_nullable_with_nullable_args() -> Result<()> {
        let func = SparkMonthsBetween::new();
        assert_eq!(func.return_type(&[])?, DataType::Float64);

        let nullable = vec![
            Arc::new(Field::new(
                "timestamp1",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                true,
            )),
            Arc::new(Field::new(
                "timestamp2",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            )),
        ];
        let out = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &nullable,
            scalar_arguments: &[None, None],
        })?;
        assert_eq!(out.data_type(), &DataType::Float64);
        assert!(out.is_nullable(), "nullable when an argument is");

        let not_nullable = vec![
            Arc::new(Field::new(
                "timestamp1",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            )),
            Arc::new(Field::new(
                "timestamp2",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                false,
            )),
        ];
        let out = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &not_nullable,
            scalar_arguments: &[None, None],
        })?;
        assert!(!out.is_nullable(), "not nullable when no argument is");
        Ok(())
    }
}
