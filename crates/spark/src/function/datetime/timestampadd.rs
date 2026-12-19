// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{Int64Array, TimestampMicrosecondArray, new_empty_array};
use arrow::datatypes::{
    DataType, Decimal128Type, DecimalType, FieldRef, Int64Type, TimeUnit,
    TimestampSecondType,
};
use arrow::temporal_conversions::MICROSECONDS;
use chrono::{Months, NaiveDate};
use datafusion_common::cast::{
    as_decimal128_array, as_int64_array, as_string_view_array,
    as_timestamp_microsecond_array,
};
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{
    DataFusionError, Result, ScalarValue, exec_datafusion_err, exec_err, internal_err,
    plan_err,
};
use datafusion_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

use super::timestamp_input;
use super::timestamp_unit::TimestampUnit;
use super::timezone::TimeZoneRules;
use crate::function::conversion::cast::{SparkCastOptions, spark_cast};
use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::nullability::{SparkNullability, spark_nullability};
use crate::{EvalMode, SparkError};

const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `timestampadd` expression.
///
/// <https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.functions.timestamp_add.html>
#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = "Adds a quantity to a timestamp at microsecond precision. Use a quoted unit here where Spark SQL uses a keyword. \
        Hours and smaller units add elapsed time. Days and larger units use the local calendar in the session \
        time zone (`datafusion.execution.time_zone`) for timestamps with a zone. Timestamps without a zone use \
        wall-clock arithmetic without daylight saving changes. Month additions clamp to the end of the month. \
        A NULL quantity or timestamp gives NULL. Overflow raises an error even when ANSI mode is off.",
    syntax_example = "timestampadd(unit, quantity, timestamp)",
    sql_example = r#"```sql
> SELECT timestampadd('MONTH', 1, TIMESTAMP '2024-01-31 12:30:00');
2024-02-29T12:30:00
```"#,
    argument(
        name = "unit",
        description = "Case-insensitive string literal. Supported units are YEAR, QUARTER, MONTH, WEEK, DAY, DAYOFYEAR, HOUR, MINUTE, SECOND, MILLISECOND and MICROSECOND."
    ),
    argument(
        name = "quantity",
        description = "Number of units, cast to BIGINT. Negative values subtract."
    ),
    argument(
        name = "timestamp",
        description = "Timestamp to shift. Dates and strings are cast to timestamps in the session time zone."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkTimestampAdd {
    input_types: SparkInputTypes,
    timezone: Arc<str>,
}

impl Default for SparkTimestampAdd {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkTimestampAdd {
    pub fn new() -> Self {
        Self {
            input_types: SparkInputTypes::check_only(
                vec![
                    SparkInputType::String,
                    SparkInputType::OneOf(vec![
                        SparkInputType::Long,
                        SparkInputType::Numeric,
                        SparkInputType::String,
                    ]),
                    SparkInputType::Any,
                ],
                Volatility::Stable,
            ),
            timezone: "UTC".into(),
        }
    }
}

impl ScalarUDFImpl for SparkTimestampAdd {
    fn name(&self) -> &str {
        "timestampadd"
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let timezone = config
            .execution
            .time_zone
            .as_ref()
            .map_or("UTC", |tz| tz.as_str());
        (timezone != self.timezone.as_ref()).then(|| {
            ScalarUDF::from(Self {
                input_types: self.input_types.clone(),
                timezone: timezone.into(),
            })
        })
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let mut types = self.input_types.coerce(self.name(), arg_types)?;
        // Leave potentially lossy casts to the Spark kernels at execution.
        types[1] = match &types[1] {
            t if t.is_string() => DataType::Utf8View,
            DataType::Float32 | DataType::Float64 | DataType::Decimal128(_, _) => {
                types[1].clone()
            }
            DataType::Decimal32(p, s) | DataType::Decimal64(p, s) => {
                DataType::Decimal128(*p, *s)
            }
            _ => DataType::Int64,
        };
        types[2] = timestamp_input::timestamp_type(
            self.name(),
            &types[2],
            Some(&self.timezone),
        )?;
        Ok(types)
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let [unit, _, _] = take_function_args(self.name(), args.scalar_arguments)?;
        if unit.and_then(ScalarValue::try_as_str).flatten().is_none() {
            return plan_err!("timestampadd requires a string literal unit");
        }
        let [_, _, ts] = take_function_args(self.name(), args.arg_fields)?;
        let result = match ts.data_type() {
            DataType::Timestamp(_, zone) => {
                DataType::Timestamp(TimeUnit::Microsecond, zone.clone())
            }
            _ => DataType::Timestamp(
                TimeUnit::Microsecond,
                Some(Arc::clone(&self.timezone)),
            ),
        };
        Ok(timestamp_input::nullability(args.arg_fields).return_field(
            self.name(),
            result,
            args.arg_fields,
        ))
    }

    spark_nullability!(NULLABILITY);

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        use ColumnarValue::{Array, Scalar};
        if args.number_rows == 0 {
            return Ok(Array(new_empty_array(args.return_type())));
        }
        if args
            .args
            .iter()
            .any(|arg| matches!(arg, Scalar(v) if v.is_null()))
        {
            return Ok(Scalar(ScalarValue::try_new_null(args.return_type())?));
        }
        let [unit, quantity, timestamp] = take_function_args(self.name(), args.args)?;
        let Scalar(unit) = unit else {
            return exec_err!("timestampadd requires a string literal unit");
        };
        let Some(name) = unit.try_as_str().flatten() else {
            return exec_err!("timestampadd requires a string literal unit");
        };
        let unit = TimestampUnit::parse(self.name(), name);
        let tz = args
            .config_options
            .execution
            .time_zone
            .as_ref()
            .map_or("UTC", |tz| tz.as_str());
        let mode = EvalMode::from_config(&args.config_options);
        let quantity = cast_quantity(quantity, mode)?;
        let timestamp = timestamp_input::timestamp(timestamp, tz, mode, Some(&quantity))?;
        let DataType::Timestamp(TimeUnit::Microsecond, zone) = timestamp.data_type()
        else {
            return exec_err!("timestampadd requires a microsecond timestamp");
        };
        let rules = if zone.is_some()
            && matches!(
                unit,
                Some(TimestampUnit::Days(_) | TimestampUnit::Months(_))
            ) {
            TimeZoneRules::parse(tz)?
        } else {
            TimeZoneRules::FixedOffset(0)
        };
        // Spark checks the unit only for rows where both inputs are non-null.
        let add = |q: i64, ts: i64| {
            let unit = unit.ok_or_else(|| exec_datafusion_err!(
                "[INVALID_PARAMETER_VALUE.DATETIME_UNIT] Invalid unit '{name}' for TIMESTAMPADD. SQLSTATE: 22023"
            ))?;
            unit.add(q, ts, rules).ok_or_else(|| exec_datafusion_err!(
                "[DATETIME_OVERFLOW] Datetime operation overflow: add {q}L {name} to timestamp {ts} (microseconds). SQLSTATE: 22008"
            ))
        };
        let result: TimestampMicrosecondArray = match (&quantity, &timestamp) {
            (Scalar(v), _) | (_, Scalar(v)) if v.is_null() => {
                return Ok(Scalar(ScalarValue::TimestampMicrosecond(None, zone)));
            }
            (
                Scalar(ScalarValue::Int64(Some(q))),
                Scalar(ScalarValue::TimestampMicrosecond(Some(ts), _)),
            ) => {
                return Ok(Scalar(ScalarValue::TimestampMicrosecond(
                    Some(add(*q, *ts)?),
                    zone,
                )));
            }
            (Scalar(ScalarValue::Int64(Some(q))), Array(ts)) => {
                as_timestamp_microsecond_array(ts)?.try_unary(|ts| add(*q, ts))?
            }
            (Array(q), Scalar(ScalarValue::TimestampMicrosecond(Some(ts), _))) => {
                as_int64_array(q)?.try_unary(|q| add(q, *ts))?
            }
            (Array(q), Array(ts)) => {
                let q = as_int64_array(q)?;
                let ts = as_timestamp_microsecond_array(ts)?;
                if q.len() != ts.len() {
                    return exec_err!("timestampadd input lengths differ");
                }
                q.iter()
                    .zip(ts)
                    .map(|(q, ts)| q.zip(ts).map(|(q, ts)| add(q, ts)).transpose())
                    .collect::<Result<_>>()?
            }
            _ => return exec_err!("timestampadd requires a BIGINT quantity"),
        };
        Ok(Array(Arc::new(result.with_timezone_opt(zone))))
    }
}

fn cast_quantity(value: ColumnarValue, mode: EvalMode) -> Result<ColumnarValue> {
    match value.data_type() {
        DataType::Float32 | DataType::Float64 => {
            spark_cast(value, &DataType::Int64, &SparkCastOptions::new(mode))
        }
        DataType::Decimal128(precision, scale) => {
            // Spark truncates towards zero, then narrows with Java longValue
            // semantics in legacy mode. ANSI rejects out-of-range values.
            let factor = 10_i128.checked_pow(u32::from(scale.unsigned_abs()));
            make_scalar_function(
                |arrays| {
                    let decimals = as_decimal128_array(&arrays[0])?;
                    let values = decimals.try_unary::<_, Int64Type, _>(|raw| {
                        let whole = if scale >= 0 {
                            factor.map_or(0, |f| raw / f)
                        } else if mode == EvalMode::Legacy {
                            raw.wrapping_mul(
                                10_i128.wrapping_pow(u32::from(scale.unsigned_abs())),
                            )
                        } else {
                            raw.saturating_mul(factor.unwrap_or(i128::MAX))
                        };
                        if mode == EvalMode::Ansi && i64::try_from(whole).is_err() {
                            let number =
                                Decimal128Type::format_decimal(raw, precision, scale);
                            return Err(DataFusionError::from(
                                SparkError::CastOverflow {
                                    value: format!("{number}BD"),
                                    from_type: format!("DECIMAL({precision},{scale})"),
                                    to_type: "BIGINT".into(),
                                },
                            ));
                        }
                        Ok(whole as i64)
                    })?;
                    Ok(Arc::new(values))
                },
                vec![],
            )(&[value])
        }
        t if t.is_string() => {
            let parse = |s: &str| match parse_quantity(s, mode) {
                Some(n) => Ok(Some(n)),
                None if mode != EvalMode::Ansi => Ok(None),
                None => Err(SparkError::CastInvalidValue {
                    value: format!("'{s}'"),
                    from_type: "STRING".into(),
                    to_type: "BIGINT".into(),
                }
                .into()),
            };
            make_scalar_function(
                |arrays| {
                    let values = as_string_view_array(&arrays[0])?
                        .iter()
                        .map(|s| s.map_or(Ok(None), parse))
                        .collect::<Result<Int64Array>>()?;
                    Ok(Arc::new(values))
                },
                vec![],
            )(&[value.cast_to(&DataType::Utf8View, None)?])
        }
        _ => Ok(value),
    }
}

fn parse_quantity(s: &str, mode: EvalMode) -> Option<i64> {
    let s = s.trim_matches(|c: char| c <= ' ' || c == '\x7f');
    if mode == EvalMode::Legacy
        && let Some((whole, fraction)) = s.split_once('.')
    {
        if !fraction.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        return match whole {
            "" | "+" | "-" => Some(0),
            _ => whole.parse().ok(),
        };
    }
    s.parse().ok()
}

impl TimestampUnit {
    fn add(self, quantity: i64, micros: i64, zone: TimeZoneRules) -> Option<i64> {
        if quantity == 0 {
            return Some(micros);
        }
        const DAY: i64 = 86_400;
        // Work in seconds so a local timestamp near i64::MAX does not itself
        // have to fit in microseconds. Zone offsets are whole seconds.
        let seconds = micros.div_euclid(MICROSECONDS);
        let local = |instant| match zone.fixed_offset_seconds() {
            Some(offset) => Some(instant + i64::from(offset)),
            None => zone
                .adjust_to_local_time::<TimestampSecondType>(instant)
                .ok(),
        };
        let (scale, months) = match self {
            Self::Fixed(scale) => {
                return micros.checked_add(quantity.checked_mul(scale)?);
            }
            Self::Days(scale) => (scale, false),
            Self::Months(scale) => (scale, true),
        };
        let start = local(seconds)?;
        let count = i32::try_from(quantity).ok()?.checked_mul(scale)?;
        let days = if months {
            month_delta(start.div_euclid(DAY), count)?
        } else {
            i64::from(count)
        };
        // ZonedDateTime keeps the input offset during an overlap if it is
        // valid at the target. Otherwise use the zone's usual gap/overlap rule.
        let candidate = seconds + days * DAY;
        let target = start + days * DAY;
        let utc = if local(candidate)? == target {
            candidate
        } else {
            zone.local_to_utc::<TimestampSecondType>(target).ok()?
        };
        let result = i128::from(utc) * i128::from(MICROSECONDS)
            + i128::from(micros.rem_euclid(MICROSECONDS));
        i64::try_from(result).ok()
    }
}

/// The Gregorian calendar repeats every 400 years. Reduce both operands to one
/// cycle so Chrono can clamp the day even beyond its representable year range.
fn month_delta(day: i64, months: i32) -> Option<i64> {
    const DAYS: i64 = 146_097;
    const MONTHS: i32 = 4_800;
    let date = NaiveDate::from_epoch_days(day.rem_euclid(DAYS) as i32)?;
    let end = date.checked_add_months(Months::new(months.rem_euclid(MONTHS) as u32))?;
    Some(
        i64::from(months.div_euclid(MONTHS)) * DAYS
            + i64::from(end.to_epoch_days() - date.to_epoch_days()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Field;
    use datafusion_expr::ColumnarValue::Scalar;

    #[test]
    fn unit_must_be_a_string_before_coercion() {
        let error = SparkTimestampAdd::new()
            .coerce_types(&[DataType::Int64, DataType::Null, DataType::Date32])
            .unwrap_err();
        assert!(error.to_string().contains("UNEXPECTED_INPUT_TYPE"));
    }

    #[test]
    fn empty_and_null_inputs_skip_evaluation() -> Result<()> {
        let timestamp = Scalar(ScalarValue::TimestampMicrosecond(Some(i64::MAX), None));
        let invoke = |rows, unit: &str, quantity| {
            SparkTimestampAdd::new().invoke_with_args(ScalarFunctionArgs {
                args: vec![
                    Scalar(ScalarValue::new_utf8(unit)),
                    Scalar(ScalarValue::Int64(quantity)),
                    timestamp.clone(),
                ],
                arg_fields: vec![],
                number_rows: rows,
                return_field: Arc::new(Field::new("ts", timestamp.data_type(), true)),
                config_options: Arc::default(),
            })
        };
        let empty = invoke(0, "MICROSECOND", Some(1))?.into_array(0)?;
        assert!(empty.is_empty());
        assert_eq!(empty.data_type(), &timestamp.data_type());
        assert!(invoke(1, "MICROSECOND", Some(1)).is_err());
        assert!(matches!(
            invoke(1, "INVALID", None)?,
            Scalar(ScalarValue::TimestampMicrosecond(None, None))
        ));
        Ok(())
    }
}
