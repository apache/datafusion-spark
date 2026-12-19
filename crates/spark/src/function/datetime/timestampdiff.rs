// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{Array, Int64Builder, TimestampMicrosecondArray, new_empty_array};
use arrow::datatypes::{DataType, FieldRef, TimeUnit, TimestampMicrosecondType};
use chrono::{Datelike, NaiveDate};
use datafusion_common::cast::as_timestamp_microsecond_array;
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, ScalarValue, exec_datafusion_err, exec_err, plan_err};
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
const MICROS_PER_DAY: i128 = 86_400_000_000;

/// Spark-compatible `timestampdiff` expression.
///
/// <https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.functions.timestamp_diff.html>
#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = "Returns the number of whole units from `start` to `end` as a BIGINT, truncating toward zero. \
        Spark measures local clock readings in the session time zone (`datafusion.execution.time_zone`, default UTC). \
        For example, 01:00 to 03:00 on a spring daylight saving transition counts as two hours even if only one elapsed. \
        Calendar months count only after a full month has passed. NULL timestamps return NULL. \
        DataFusion takes the unit as a string literal where Spark SQL uses a keyword.",
    syntax_example = "timestampdiff(unit, start, end)",
    sql_example = r#"```sql
> SELECT timestampdiff('DAY', DATE '2024-02-28', '2024-03-01');
2
> SELECT timestampdiff('MONTH', TIMESTAMP '2024-01-31 00:00:00', TIMESTAMP '2024-02-29 00:00:00');
0
```"#,
    argument(
        name = "unit",
        description = "Case-insensitive literal: YEAR, QUARTER, MONTH, WEEK, DAY, HOUR, MINUTE, SECOND, MILLISECOND or MICROSECOND."
    ),
    argument(
        name = "start",
        description = "Starting timestamp, date or timestamp string."
    ),
    argument(
        name = "end",
        description = "Ending timestamp, date or timestamp string."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkTimestampDiff {
    input_types: SparkInputTypes,
    timezone: Arc<str>,
}

impl Default for SparkTimestampDiff {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkTimestampDiff {
    pub fn new() -> Self {
        use SparkInputType::{Any, String};
        Self {
            input_types: SparkInputTypes::check_only(
                vec![String, Any, Any],
                Volatility::Stable,
            ),
            timezone: "UTC".into(),
        }
    }
}

impl ScalarUDFImpl for SparkTimestampDiff {
    fn name(&self) -> &str {
        "timestampdiff"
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
        for t in &mut types[1..] {
            // Preserve NTZ until execution so Spark's rules resolve local gaps.
            let zone = match &*t {
                DataType::Timestamp(_, zone) => zone.clone(),
                DataType::Date32 | DataType::Date64 | DataType::Null => None,
                dt if dt.is_string() => Some(Arc::clone(&self.timezone)),
                other => {
                    return plan_err!(
                        "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] timestampdiff expects a timestamp, got {other}"
                    );
                }
            };
            *t = DataType::Timestamp(TimeUnit::Microsecond, zone);
        }
        Ok(types)
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int64)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let [unit, _, _] = take_function_args(self.name(), args.scalar_arguments)?;
        if unit.and_then(ScalarValue::try_as_str).flatten().is_none() {
            return plan_err!("timestampdiff requires a string literal unit");
        }
        Ok(NULLABILITY.return_field(self.name(), DataType::Int64, args.arg_fields))
    }

    spark_nullability!(NULLABILITY);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if args.number_rows == 0 {
            return Ok(ColumnarValue::Array(new_empty_array(args.return_type())));
        }
        if args
            .args
            .iter()
            .any(|arg| matches!(arg, ColumnarValue::Scalar(v) if v.is_null()))
        {
            return Ok(ColumnarValue::Scalar(ScalarValue::Int64(None)));
        }
        let [unit, start, end] = take_function_args(self.name(), args.args)?;
        let ColumnarValue::Scalar(unit) = unit else {
            return exec_err!("timestampdiff requires a string literal unit");
        };
        let Some(Some(name)) = unit.try_as_str() else {
            return exec_err!("timestampdiff requires a string literal unit");
        };
        let start_scalar = matches!(start, ColumnarValue::Scalar(_));
        let end_scalar = matches!(end, ColumnarValue::Scalar(_));
        let start =
            start.into_array_of_size(if start_scalar { 1 } else { args.number_rows })?;
        let end =
            end.into_array_of_size(if end_scalar { 1 } else { args.number_rows })?;
        let start = as_timestamp_microsecond_array(&start)?;
        let end = as_timestamp_microsecond_array(&end)?;
        let tz = args
            .config_options
            .execution
            .time_zone
            .as_ref()
            .map_or("UTC", |tz| tz.as_str());
        let zone = TimeZoneRules::parse(tz)?;
        let mut from = local_micros(start, start_scalar, zone);
        let mut to = local_micros(end, end_scalar, zone);
        // Spark checks the unit only when both timestamps are non-null.
        let unit = TimestampUnit::parse(self.name(), name);
        let mut evaluate = |row| -> Result<Option<i64>> {
            let i = if start_scalar { 0 } else { row };
            let j = if end_scalar { 0 } else { row };
            if start.is_null(i) || end.is_null(j) {
                return Ok(None);
            }
            let unit = unit.ok_or_else(|| exec_datafusion_err!(
                "[INVALID_PARAMETER_VALUE.DATETIME_UNIT] Invalid unit '{name}' for TIMESTAMPDIFF. SQLSTATE: 22023"
            ))?;
            Ok(Some(unit.difference(from(i)?, to(j)?)?))
        };
        if start_scalar && end_scalar {
            return Ok(ColumnarValue::Scalar(ScalarValue::Int64(evaluate(0)?)));
        }
        let mut result = Int64Builder::with_capacity(args.number_rows);
        for row in 0..args.number_rows {
            result.append_option(evaluate(row)?);
        }
        Ok(ColumnarValue::Array(Arc::new(result.finish())))
    }
}

/// A timestamp without a zone first becomes a Spark TIMESTAMP in the session
/// zone. Converting it back to local time shifts nonexistent readings forward.
/// Cache a scalar's conversion only after the first row that needs it.
fn local_micros(
    input: &TimestampMicrosecondArray,
    scalar: bool,
    zone: TimeZoneRules,
) -> impl FnMut(usize) -> Result<i128> + '_ {
    let mut cached = None;
    move |i| {
        if let Some(local) = cached {
            return Ok(local);
        }
        let us = input.value(i);
        let local = if let Some(offset) = zone.fixed_offset_seconds() {
            // Fixed offsets have no gaps. Widen before shifting at i64 boundaries.
            if input.timezone().is_some() {
                i128::from(us) + i128::from(offset) * 1_000_000
            } else {
                i128::from(us)
            }
        } else {
            let instant = if input.timezone().is_some() {
                us
            } else {
                zone.local_to_utc::<TimestampMicrosecondType>(us)?
            };
            i128::from(zone.adjust_to_local_time::<TimestampMicrosecondType>(instant)?)
        };
        if scalar {
            cached = Some(local);
        }
        Ok(local)
    }
}

impl TimestampUnit {
    fn difference(self, start: i128, end: i128) -> Result<i64> {
        match self {
            Self::Days(scale) => {
                Ok(((end - start) / (i128::from(scale) * MICROS_PER_DAY)) as i64)
            }
            Self::Fixed(scale) => i64::try_from((end - start) / i128::from(scale))
                .map_err(|_| exec_datafusion_err!("long overflow")),
            Self::Months(scale) => {
                let first = start.div_euclid(MICROS_PER_DAY) as i64;
                let mut last = end.div_euclid(MICROS_PER_DAY) as i64;
                let from = start.rem_euclid(MICROS_PER_DAY);
                let to = end.rem_euclid(MICROS_PER_DAY);
                // LocalDateTime.until excludes an incomplete final day *before*
                // counting months. This can move the end into a different month.
                if last > first && to < from {
                    last -= 1;
                } else if last < first && to > from {
                    last += 1;
                }
                Ok((packed_date(last) - packed_date(first)) / 32 / i64::from(scale))
            }
        }
    }
}

/// Java's LocalDate.monthsUntil packs the day into five bits so signed division
/// drops an incomplete month. Split off 400-year Gregorian cycles first because
/// Spark's microsecond timestamps extend beyond Chrono's calendar range.
fn packed_date(days: i64) -> i64 {
    let cycles = days.div_euclid(146_097);
    let date = NaiveDate::from_epoch_days(days.rem_euclid(146_097) as i32)
        .expect("a date in the 400 years starting at 1970 fits in Chrono");
    let year = i64::from(date.year()) + 400 * cycles;
    (year * 12 + i64::from(date.month0())) * 32 + i64::from(date.day())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int64Array;
    use arrow::datatypes::Field;

    #[test]
    fn mixed_timestamps_use_session_zone_for_physical_calls() -> Result<()> {
        // The NTZ scalar means local midnight. The zoned array stores UTC instants,
        // even when its Arrow display zone differs from the session zone.
        let mut config = ConfigOptions::default();
        config.execution.time_zone = Some("Asia/Kolkata".parse()?);
        let args = vec![
            ColumnarValue::Scalar(ScalarValue::from("MINUTE")),
            ColumnarValue::Scalar(ScalarValue::TimestampMicrosecond(Some(0), None)),
            ColumnarValue::Array(Arc::new(
                TimestampMicrosecondArray::from(vec![Some(0), None, Some(-60_000_000)])
                    .with_timezone("Europe/Paris"),
            )),
        ];
        let result = SparkTimestampDiff::new().invoke_with_args(ScalarFunctionArgs {
            arg_fields: args
                .iter()
                .map(|arg| Arc::new(Field::new("", arg.data_type(), true)))
                .collect(),
            args,
            number_rows: 3,
            return_field: Arc::new(Field::new("timestampdiff", DataType::Int64, true)),
            config_options: Arc::new(config),
        })?;
        assert_eq!(
            result.into_array(3)?.as_ref(),
            &Int64Array::from(vec![Some(330), None, Some(329)]) as &dyn Array
        );
        Ok(())
    }
}
