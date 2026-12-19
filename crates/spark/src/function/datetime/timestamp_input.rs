// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Input conversions shared by timestampadd and timestampdiff. DataFusion's
//! implicit casts run before the UDF, so keep strings and dates until Spark's
//! error mode and session time zone can be applied.

use std::sync::Arc;

use arrow::array::TimestampMicrosecondArray;
use arrow::compute::{is_null, nullif};
use arrow::datatypes::{DataType, FieldRef, TimeUnit, TimestampSecondType};
use arrow::temporal_conversions::MICROSECONDS;
use chrono::{NaiveDate, Utc};
use datafusion_common::cast::as_string_view_array;
use datafusion_common::{Result, ScalarValue, plan_err};
use datafusion_expr::ColumnarValue;
use datafusion_functions::utils::make_scalar_function;

use super::timezone::TimeZoneRules;
use crate::function::conversion::cast::{SparkCastOptions, spark_cast};
use crate::function::nullability::SparkNullability;
use crate::{EvalMode, SparkError, SparkTimeZone};

pub(super) fn timestamp_type(
    name: &str,
    input: &DataType,
    null_zone: Option<&Arc<str>>,
) -> Result<DataType> {
    Ok(match input {
        DataType::Timestamp(_, zone) => {
            DataType::Timestamp(TimeUnit::Microsecond, zone.clone())
        }
        DataType::Null => DataType::Timestamp(TimeUnit::Microsecond, null_zone.cloned()),
        DataType::Date32 | DataType::Date64 => DataType::Date32,
        dt if dt.is_string() => DataType::Utf8View,
        other => {
            return plan_err!(
                "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] {name} expects a timestamp, got {other}"
            );
        }
    })
}

pub(super) fn nullability(fields: &[FieldRef]) -> SparkNullability {
    // A non-null string can become NULL during a legacy cast.
    if fields[1..].iter().any(|f| f.data_type().is_string()) {
        SparkNullability::null_intolerant_always_nullable()
    } else {
        SparkNullability::null_intolerant()
    }
}

pub(super) fn timestamp(
    value: ColumnarValue,
    tz: &str,
    mode: EvalMode,
    preceding: Option<&ColumnarValue>,
) -> Result<ColumnarValue> {
    use ColumnarValue::{Array, Scalar};

    if matches!(value.data_type(), DataType::Timestamp(..)) {
        return Ok(value);
    }
    // Spark only casts the second input on rows that reached it. Mask
    // dates and strings before conversion, leaving a broadcast scalar
    // intact if at least one row needs it.
    let all_skipped = match preceding {
        Some(Scalar(v)) => v.is_null(),
        Some(Array(a)) => a.null_count() == a.len(),
        None => false,
    };
    if all_skipped {
        return Ok(Scalar(ScalarValue::TimestampMicrosecond(
            None,
            Some(tz.into()),
        )));
    }
    let value = match (preceding, value) {
        (Some(Array(first)), Array(second)) if first.null_count() > 0 => {
            Array(nullif(&second, &is_null(first)?)?)
        }
        (_, value) => value,
    };
    match value.data_type() {
        DataType::Date32 | DataType::Date64 => {
            // Midnight may occur twice. Resolve it as a local reading, using
            // Spark's earlier offset instead of Arrow's later offset.
            let midnight =
                value.cast_to(&DataType::Timestamp(TimeUnit::Microsecond, None), None)?;
            spark_cast(
                midnight,
                &DataType::Timestamp(TimeUnit::Microsecond, Some(tz.into())),
                &SparkCastOptions::new(mode).with_timezone(SparkTimeZone::parse(tz)?),
            )
        }
        dt if dt.is_string() => {
            let zone = TimeZoneRules::parse(tz)?;
            let parse = |s: &str| match parse_timestamp(s, zone) {
                Some(us) => Ok(Some(us)),
                None if mode != EvalMode::Ansi => Ok(None),
                None => Err(SparkError::InvalidInputInCastToDatetime {
                    value: format!("'{s}'"),
                    from_type: "STRING".into(),
                    to_type: "TIMESTAMP".into(),
                }
                .into()),
            };
            make_scalar_function(
                |arrays| {
                    let values = as_string_view_array(&arrays[0])?
                        .iter()
                        .map(|s| s.map_or(Ok(None), parse))
                        .collect::<Result<TimestampMicrosecondArray>>()?;
                    Ok(Arc::new(values.with_timezone(tz)))
                },
                vec![],
            )(&[value.cast_to(&DataType::Utf8View, None)?])
        }
        _ => Ok(value),
    }
}

/// SparkDateTimeUtils.parseTimestampString accepts unpadded fields, partial
/// dates and an optional zone after seconds. Fractions truncate to microseconds.
fn parse_timestamp(s: &str, session: TimeZoneRules) -> Option<i64> {
    let s = s.trim_matches(|c: char| c <= ' ' || c == '\x7f');
    let (date, time) = if let Some(time) = s.strip_prefix('T') {
        (None, Some(time))
    } else if s
        .trim_start_matches(|c: char| c.is_ascii_digit())
        .starts_with(':')
    {
        (None, Some(s))
    } else if let Some((date, time)) = s.split_once([' ', 'T']) {
        (Some(date), Some(time))
    } else {
        (Some(s), None)
    };
    let (seconds, micros, zone) = match time {
        Some(t) => parse_time(t, session)?,
        None => (0, 0, session),
    };
    let days = match date {
        Some(d) => parse_days(d, time.is_some())?,
        // Spark interprets a time without a date as today in the input zone.
        None => zone
            .adjust_to_local_time::<TimestampSecondType>(Utc::now().timestamp())
            .ok()?
            .div_euclid(86_400),
    };
    let utc = zone
        .local_to_utc::<TimestampSecondType>(days * 86_400 + seconds)
        .ok()?;
    i64::try_from(i128::from(utc) * i128::from(MICROSECONDS) + i128::from(micros)).ok()
}

fn parse_days(s: &str, with_time: bool) -> Option<i64> {
    let sign = if s.starts_with('-') { -1 } else { 1 };
    let mut parts = s.strip_prefix(['+', '-']).unwrap_or(s).split('-');
    let year = parts.next()?;
    if !(4..=6).contains(&year.len()) || !year.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let year = sign * year.parse::<i32>().ok()?;
    let mut component = || match parts.next() {
        None if !with_time => Some(1),
        Some(s) if s.len() <= 2 && s.bytes().all(|b| b.is_ascii_digit()) => {
            s.parse().ok()
        }
        _ => None,
    };
    // A Gregorian cycle keeps even the largest microsecond years in range.
    let date = NaiveDate::from_ymd_opt(year.rem_euclid(400), component()?, component()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some(i64::from(year.div_euclid(400)) * 146_097 + i64::from(date.to_epoch_days()))
}

fn parse_time(mut s: &str, session: TimeZoneRules) -> Option<(i64, i64, TimeZoneRules)> {
    fn digits<'a>(s: &mut &'a str) -> &'a str {
        let before = *s;
        *s = before.trim_start_matches(|c: char| c.is_ascii_digit());
        &before[..before.len() - s.len()]
    }
    let mut seconds = 0;
    for (scale, limit) in [(3600, 24), (60, 60), (1, 60)] {
        let field = digits(&mut s);
        if field.len() > 2 {
            return None;
        }
        let n = field.parse::<i64>().ok()?;
        if n >= limit {
            return None;
        }
        seconds += n * scale;
        if s.is_empty() {
            return Some((seconds, 0, session));
        }
        if scale != 1 {
            s = s.strip_prefix(':')?;
        }
    }
    let mut micros = 0;
    if let Some(f) = s.strip_prefix('.') {
        s = f;
        let fraction = digits(&mut s);
        for b in fraction.bytes().chain(std::iter::repeat(b'0')).take(6) {
            micros = micros * 10 + i64::from(b - b'0');
        }
    }
    let zone = if s.is_empty() {
        session
    } else {
        TimeZoneRules::parse(s.trim_start()).ok()?
    };
    Some((seconds, micros, zone))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Field;

    #[test]
    fn string_casts_can_introduce_nulls() {
        let field = |t| Arc::new(Field::new("", t, false));
        let unit = field(DataType::Utf8);
        let date = field(DataType::Date32);
        let quantity = field(DataType::Int64);
        for (arg, ts, nullable) in [
            (Arc::clone(&quantity), Arc::clone(&date), false),
            (field(DataType::Utf8View), date, true),
            (quantity, field(DataType::Utf8View), true),
        ] {
            let args = [Arc::clone(&unit), arg, ts];
            assert_eq!(nullability(&args).nullable(&args), nullable);
        }
    }

    #[test]
    fn timestamp_string_components() {
        let utc = TimeZoneRules::FixedOffset(0);
        for (input, expected) in [
            ("1970", Some(0)),
            ("1970-1", Some(0)),
            ("1969-12-31T23:59:59.9999999Z", Some(-1)),
            ("1970-1-1 1:2:3.4+01:02", Some(3_400_000)),
            ("294247-01-10 04:00:54.775807Z", Some(i64::MAX)),
            ("294247-01-10 04:00:54.775808Z", None),
            ("2024-01-01 24:00:00", None),
            ("2024-01-01 12:00:00+24:00", None),
            ("2024-01-01 12:00:00.😀", None),
        ] {
            assert_eq!(parse_timestamp(input, utc), expected, "{input}");
        }
    }
}
