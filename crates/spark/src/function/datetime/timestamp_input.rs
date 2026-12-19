// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Input conversions shared by timestampadd and timestampdiff. DataFusion's
//! implicit casts run before the UDF, so keep strings and dates until Spark's
//! error mode and session time zone can be applied.

use std::sync::Arc;

use arrow::array::TimestampMicrosecondArray;
use arrow::compute::{is_null, nullif};
use arrow::datatypes::{
    DataType, FieldRef, TimeUnit, TimestampMicrosecondType, TimestampSecondType,
};
use arrow::temporal_conversions::{MICROSECONDS, MICROSECONDS_IN_DAY};
use chrono::{NaiveDate, Utc};
use datafusion_common::cast::{
    as_date32_array, as_string_view_array, as_timestamp_nanosecond_array,
};
use datafusion_common::{Result, ScalarValue, exec_datafusion_err, plan_err};
use datafusion_expr::ColumnarValue;
use datafusion_functions::utils::make_scalar_function;

use super::timezone::TimeZoneRules;
use crate::function::nullability::SparkNullability;
use crate::{EvalMode, SparkError};

pub(super) fn timestamp_type(
    name: &str,
    input: &DataType,
    null_zone: Option<&Arc<str>>,
) -> Result<DataType> {
    Ok(match input {
        // Arrow's cast truncates negative nanoseconds toward zero. Spark floors
        // them to the preceding microsecond before doing any arithmetic.
        DataType::Timestamp(TimeUnit::Nanosecond, _) => input.clone(),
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

    match value.data_type() {
        DataType::Timestamp(TimeUnit::Nanosecond, zone) => {
            return make_scalar_function(
                |arrays| {
                    let ns = as_timestamp_nanosecond_array(&arrays[0])?;
                    let us =
                        ns.unary::<_, TimestampMicrosecondType>(|v| v.div_euclid(1_000));
                    Ok(Arc::new(us.with_timezone_opt(zone.clone())))
                },
                vec![],
            )(&[value]);
        }
        DataType::Timestamp(..) => return Ok(value),
        _ => {}
    }
    // Spark only casts the second input on rows that reached it. Mask
    // dates and strings before conversion, leaving a broadcast scalar
    // intact if at least one row needs it.
    let all_skipped = match preceding {
        Some(Scalar(v)) => v.is_null(),
        Some(Array(a)) => a.null_count() == a.len(),
        None => false,
    };
    // Physical callers may supply an untyped NULL without logical coercion.
    if all_skipped || matches!(value, Scalar(ScalarValue::Null)) {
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
            let zone = TimeZoneRules::parse(tz)?;
            make_scalar_function(
                |arrays| {
                    let dates = as_date32_array(&arrays[0])?;
                    let instants: TimestampMicrosecondArray = dates.try_unary(|day| {
                        let midnight = i64::from(day)
                            .checked_mul(MICROSECONDS_IN_DAY)
                            .ok_or_else(|| exec_datafusion_err!("long overflow"))?;
                        zone.start_of_day(midnight)
                    })?;
                    Ok(Arc::new(instants.with_timezone(tz)))
                },
                vec![],
            )(&[value.cast_to(&DataType::Date32, None)?])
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
fn parse_timestamp(input: &str, session: TimeZoneRules) -> Option<i64> {
    let s = input.trim_matches(|c: char| c <= ' ' || c == '\x7f');
    // Spark 4 recognizes the time-only T marker only at byte zero.
    let (date, time) = if input.starts_with('T') {
        let time = &s[1..];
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
        // Spark uses Java String.trim on the zone name, including ASCII
        // controls but excluding Unicode spaces such as U+00A0.
        TimeZoneRules::parse(s.trim_start_matches(|c: char| c <= ' ')).ok()?
    };
    Some((seconds, micros, zone))
}

#[cfg(feature = "core")]
#[derive(Debug)]
pub(crate) struct TimestampLiterals;

#[cfg(feature = "core")]
impl datafusion::optimizer::AnalyzerRule for TimestampLiterals {
    fn name(&self) -> &str {
        "TimestampLiterals"
    }

    fn analyze(
        &self,
        plan: datafusion_expr::LogicalPlan,
        config: &datafusion_common::config::ConfigOptions,
    ) -> Result<datafusion_expr::LogicalPlan> {
        use datafusion::optimizer::utils::NamePreserver;
        use datafusion_common::tree_node::TreeNode;
        use datafusion_expr::LogicalPlan;

        // Spark's ConvertToLocalRelation evaluates projections and filters over
        // VALUES before NullPropagation. Leave their casts in execution order.
        fn is_local(mut plan: &LogicalPlan) -> bool {
            loop {
                plan = match plan {
                    LogicalPlan::Projection(p) => &p.input,
                    LogicalPlan::Filter(f) => &f.input,
                    LogicalPlan::Limit(l) => &l.input,
                    LogicalPlan::SubqueryAlias(a) => &a.input,
                    _ => return matches!(plan, LogicalPlan::Values(_)),
                };
            }
        }

        plan.transform_up_with_subqueries(|plan| {
            let schema = match &plan {
                LogicalPlan::TableScan(scan) => {
                    datafusion_common::DFSchema::try_from_qualified_schema(
                        scan.table_name.clone(),
                        &scan.source.schema(),
                    )?
                }
                _ => datafusion_expr::utils::merge_schema(&plan.inputs()),
            };
            let names = NamePreserver::new(&plan);
            let local = is_local(&plan);
            let input = match &plan {
                LogicalPlan::Projection(p) => Some(Arc::clone(&p.input)),
                LogicalPlan::Filter(f) => Some(Arc::clone(&f.input)),
                _ => None,
            };
            plan.map_expressions(|expr| {
                let name = names.save(&expr);
                let result = expr.transform_up(|expr| {
                    Self::rewrite(expr, &schema, config, local, input.as_deref())
                })?;
                Ok(result.update_data(|expr| name.restore(expr)))
            })
        })
        .map(|result| result.data)
    }
}

#[cfg(feature = "core")]
impl TimestampLiterals {
    // Outside LocalRelation, Spark can inline a constant column and discard
    // unreachable CASE branches before propagating NULL to the whole call.
    fn null_column(
        plan: &datafusion_expr::LogicalPlan,
        index: usize,
        config: &datafusion_common::config::ConfigOptions,
    ) -> bool {
        use datafusion_expr::LogicalPlan;
        match plan {
            LogicalPlan::Projection(p) => {
                Self::folds_to_null(&p.expr[index], Some(&p.input), config)
            }
            LogicalPlan::SubqueryAlias(a) => Self::null_column(&a.input, index, config),
            LogicalPlan::Limit(l) => Self::null_column(&l.input, index, config),
            LogicalPlan::Sort(s) => Self::null_column(&s.input, index, config),
            LogicalPlan::Filter(f) => Self::null_column(&f.input, index, config),
            LogicalPlan::Union(u) => {
                u.inputs.iter().all(|p| Self::null_column(p, index, config))
            }
            _ => false,
        }
    }

    fn folds_to_null(
        arg: &datafusion_expr::Expr,
        input: Option<&datafusion_expr::LogicalPlan>,
        config: &datafusion_common::config::ConfigOptions,
    ) -> bool {
        use datafusion::optimizer::simplify_expressions::ExprSimplifier;
        use datafusion_common::tree_node::TreeNode;
        use datafusion_expr::{Expr, Operator, simplify::SimplifyContext};

        match arg {
            Expr::Literal(value, _) => return value.is_null(),
            Expr::Alias(alias) => return Self::folds_to_null(&alias.expr, input, config),
            Expr::Column(column) => {
                return input.is_some_and(|plan| {
                    plan.schema()
                        .index_of_column(column)
                        .is_ok_and(|i| Self::null_column(plan, i, config))
                });
            }
            _ => {}
        }
        // Check once for constants and branches the simplifier can discard.
        // Spark treats || as concat, which does not propagate a literal NULL
        // through a nonconstant argument. DataFusion's binary || does.
        let mut has_column = false;
        let mut has_concat = false;
        let mut has_null_or_case = false;
        let volatile = arg
            .exists(|e| {
                match e {
                    Expr::Column(_) => has_column = true,
                    Expr::BinaryExpr(b) if b.op == Operator::StringConcat => {
                        has_concat = true
                    }
                    Expr::Literal(v, _) if v.is_null() => has_null_or_case = true,
                    Expr::Case(_) => has_null_or_case = true,
                    _ => {}
                }
                Ok(e.is_volatile_node())
            })
            .unwrap_or(true);
        if volatile || (has_column && (has_concat || !has_null_or_case)) {
            return false;
        }
        let mut context =
            SimplifyContext::builder().with_config_options(Arc::new(config.clone()));
        if let Some(plan) = input {
            context = context.with_schema(Arc::clone(plan.schema()));
        }
        let simplifier = ExprSimplifier::new(context.build());
        let Ok(folded) = simplifier.simplify(arg.clone()) else {
            return false;
        };
        let is_null = |e: &Expr| e.as_literal().is_some_and(ScalarValue::is_null);
        match &folded {
            Expr::Case(c) => {
                c.when_then_expr.iter().all(|(_, v)| is_null(v))
                    && c.else_expr.as_deref().is_none_or(is_null)
            }
            _ => is_null(&folded),
        }
    }

    fn rewrite(
        mut expr: datafusion_expr::Expr,
        schema: &datafusion_common::DFSchema,
        config: &datafusion_common::config::ConfigOptions,
        local: bool,
        input: Option<&datafusion_expr::LogicalPlan>,
    ) -> Result<datafusion_common::tree_node::Transformed<datafusion_expr::Expr>> {
        use super::special::SpecialDateTime;
        use datafusion_common::tree_node::Transformed;
        use datafusion_expr::{Expr, ExprSchemable};

        let Expr::ScalarFunction(call) = &mut expr else {
            return Ok(Transformed::no(expr));
        };
        let func = call.func.inner();
        let start = if func.is::<super::timestampadd::SparkTimestampAdd>() {
            2
        } else if func.is::<super::timestampdiff::SparkTimestampDiff>() {
            1
        } else {
            return Ok(Transformed::no(expr));
        };
        if !local
            && call
                .args
                .iter()
                .skip(1)
                .any(|arg| Self::folds_to_null(arg, input, config))
        {
            let null = ScalarValue::try_new_null(&expr.get_type(schema)?)?;
            return Ok(Transformed::yes(datafusion_expr::lit(null)));
        }
        let tz = config
            .execution
            .time_zone
            .as_ref()
            .map_or("UTC", |tz| tz.as_str());
        let mut changed = false;
        for arg in call.args.iter_mut().skip(start) {
            let Some(value) = SpecialDateTime::from_expr(arg, schema, config) else {
                continue;
            };
            let micros = match value {
                SpecialDateTime::Epoch => 0,
                SpecialDateTime::Now => Utc::now().timestamp_micros(),
                SpecialDateTime::Day(_) => {
                    let zone = TimeZoneRules::parse(tz)?;
                    zone.start_of_day(i64::from(value.date(zone)?) * MICROSECONDS_IN_DAY)?
                }
            };
            *arg = datafusion_expr::lit(ScalarValue::TimestampMicrosecond(
                Some(micros),
                Some(tz.into()),
            ));
            changed = true;
        }
        Ok(Transformed::new_transformed(expr, changed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Field;

    #[test]
    fn untyped_null_becomes_a_timestamp_for_physical_calls() -> Result<()> {
        let null = ColumnarValue::Scalar(ScalarValue::Null);
        assert!(matches!(
            timestamp(null, "UTC", EvalMode::Ansi, None)?,
            ColumnarValue::Scalar(ScalarValue::TimestampMicrosecond(None, _))
        ));
        Ok(())
    }

    #[test]
    fn nanoseconds_keep_the_input_zone_when_floored() -> Result<()> {
        let zone = Some(Arc::from("Asia/Kolkata"));
        let ts = ColumnarValue::Scalar(ScalarValue::TimestampNanosecond(
            Some(-1),
            zone.clone(),
        ));
        let result = timestamp(ts, "UTC", EvalMode::Ansi, None)?;
        assert!(matches!(
            result,
            ColumnarValue::Scalar(ScalarValue::TimestampMicrosecond(Some(-1), tz)) if tz == zone
        ));
        Ok(())
    }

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
            ("1970-1-1 00:00:00\u{1}UTC", Some(0)),
            ("1970-1-1 00:00:00\tUTC", Some(0)),
            ("1970-1-1 00:00:00\u{a0}UTC", None),
            ("1970-1-1 00:00:00\u{2002}UTC", None),
            (" T01:00:00", None),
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
