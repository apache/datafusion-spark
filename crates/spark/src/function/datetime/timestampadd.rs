// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{TimestampMicrosecondArray, new_empty_array};
use arrow::datatypes::{DataType, FieldRef, TimeUnit, TimestampSecondType};
use arrow::temporal_conversions::MICROSECONDS;
use chrono::{Months, NaiveDate};
use datafusion_common::cast::{as_int64_array, as_timestamp_microsecond_array};
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{
    Result, ScalarValue, exec_datafusion_err, exec_err, internal_err, plan_err,
};
use datafusion_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility,
};
use datafusion_macros::user_doc;

use super::timestamp_unit::TimestampUnit;
use super::timezone::TimeZoneRules;
use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::nullability::{SparkNullability, spark_nullability};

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
            input_types: SparkInputTypes::new(
                vec![
                    // The unit must be a string literal. Do not implicitly
                    // turn an atomic argument into a string before checking it.
                    SparkInputType::Any,
                    SparkInputType::Long,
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
        let input_types = self.input_types.with_config(config);
        if timezone == self.timezone.as_ref() && input_types.is_none() {
            return None;
        }
        Some(ScalarUDF::from(Self {
            input_types: input_types.unwrap_or_else(|| self.input_types.clone()),
            timezone: timezone.into(),
        }))
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let mut types = self.input_types.coerce(self.name(), arg_types)?;
        if !types[0].is_string() {
            return plan_err!("timestampadd requires a string literal unit");
        }
        // Spark's AnyTimestampType preserves NTZ and casts dates and strings to LTZ.
        let zone = match &types[2] {
            DataType::Timestamp(_, tz) => tz.clone(),
            DataType::Null
            | DataType::Date32
            | DataType::Date64
            | DataType::Utf8
            | DataType::Utf8View
            | DataType::LargeUtf8 => Some(Arc::clone(&self.timezone)),
            other => {
                return plan_err!(
                    "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] timestampadd expects a timestamp, got {other}"
                );
            }
        };
        types[2] = DataType::Timestamp(TimeUnit::Microsecond, zone);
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
        Ok(
            NULLABILITY.return_field(
                self.name(),
                ts.data_type().clone(),
                args.arg_fields,
            ),
        )
    }

    spark_nullability!(NULLABILITY);

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        use ColumnarValue::{Array, Scalar};
        if args.number_rows == 0 {
            return Ok(Array(new_empty_array(args.return_type())));
        }
        let [unit, quantity, timestamp] = take_function_args(self.name(), &args.args)?;
        if args
            .args
            .iter()
            .any(|arg| matches!(arg, Scalar(v) if v.is_null()))
        {
            return Ok(Scalar(ScalarValue::try_new_null(args.return_type())?));
        }
        let Scalar(unit) = unit else {
            return exec_err!("timestampadd requires a string literal unit");
        };
        let Some(name) = unit.try_as_str().flatten() else {
            return exec_err!("timestampadd requires a string literal unit");
        };
        let unit = TimestampUnit::parse(self.name(), name);
        let DataType::Timestamp(TimeUnit::Microsecond, zone) = timestamp.data_type()
        else {
            return exec_err!("timestampadd requires a microsecond timestamp");
        };
        let rules = if zone.is_some()
            && matches!(
                unit,
                Some(TimestampUnit::Days(_) | TimestampUnit::Months(_))
            ) {
            let tz = args
                .config_options
                .execution
                .time_zone
                .as_ref()
                .map_or("UTC", |tz| tz.as_str());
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
        let result: TimestampMicrosecondArray = match (quantity, timestamp) {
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
        assert!(error.to_string().contains("string literal unit"));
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
