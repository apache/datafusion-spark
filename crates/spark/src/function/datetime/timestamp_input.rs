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
#[cfg(feature = "core")]
use datafusion_common::{
    config::ConfigOptions,
    tree_node::{Transformed, TreeNode},
};
use datafusion_expr::ColumnarValue;
#[cfg(feature = "core")]
use datafusion_expr::{Expr, LogicalPlan};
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

    fn analyze(&self, plan: LogicalPlan, config: &ConfigOptions) -> Result<LogicalPlan> {
        plan.transform_up_with_subqueries(|node| Self::analyze_node(node, config, None))
            .map(|result| result.data)
    }
}

#[cfg(feature = "core")]
impl TimestampLiterals {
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

    fn analyze_node(
        plan: LogicalPlan,
        config: &ConfigOptions,
        union_filter: Option<&Expr>,
    ) -> Result<Transformed<LogicalPlan>> {
        use datafusion::optimizer::utils::NamePreserver;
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
        let local = Self::is_local(&plan);
        let input = match &plan {
            LogicalPlan::Projection(p) => Some(Arc::clone(&p.input)),
            LogicalPlan::Filter(f) => Some(Arc::clone(&f.input)),
            _ => None,
        };
        let mut timestamp = false;
        plan.map_expressions(|expr| {
            let name = names.save(&expr);
            let result = expr.transform_up(|expr| {
                let Expr::ScalarFunction(call) = &expr else {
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
                timestamp = true;
                let local = local
                    && !union_filter.is_some_and(|p| Self::requires_non_null(p, &expr));
                Self::rewrite(expr, start, &schema, config, local, input.as_deref())
            })?;
            Ok(result.update_data(|expr| name.restore(expr)))
        })?
        .transform_data(|plan| {
            if timestamp && input.is_some() {
                Self::rewrite_union(plan, config)
            } else {
                Ok(Transformed::no(plan))
            }
        })
    }

    // Before pushing a filter through UNION, Spark can infer IS NOT NULL
    // on a comparison's inputs. Even a VALUES branch is then empty if one
    // required input is constant NULL. IS NULL and null-safe equality differ.
    fn requires_non_null(predicate: &Expr, value: &Expr) -> bool {
        match predicate {
            Expr::IsNotNull(e) => e.as_ref() == value,
            Expr::Not(e) if matches!(e.as_ref(), Expr::BinaryExpr(b) if b.op.returns_null_on_null()) => {
                Self::requires_non_null(e, value)
            }
            Expr::BinaryExpr(b) if b.op == datafusion_expr::Operator::And => {
                Self::requires_non_null(&b.left, value)
                    || Self::requires_non_null(&b.right, value)
            }
            Expr::BinaryExpr(b) if b.op.returns_null_on_null() => {
                b.left.as_ref() == value || b.right.as_ref() == value
            }
            _ => false,
        }
    }

    // Spark checks deterministic projections and filters separately for
    // each UNION ALL input. An operand can be NULL in just one branch.
    fn rewrite_union(
        plan: LogicalPlan,
        config: &ConfigOptions,
    ) -> Result<Transformed<LogicalPlan>> {
        let mut path: Vec<&LogicalPlan> = Vec::new();
        let mut limits = Vec::new();
        let mut node = &plan;
        let union = loop {
            let input = match node {
                LogicalPlan::Projection(p) => &p.input,
                LogicalPlan::SubqueryAlias(a) => &a.input,
                LogicalPlan::Filter(f) => &f.input,
                // A projection preserves row counts. Keep the limit global
                // and never move a filter across it.
                LogicalPlan::Limit(l)
                    if !path.iter().any(|p| matches!(p, &LogicalPlan::Filter(_))) =>
                {
                    limits.push(node);
                    node = &l.input;
                    continue;
                }
                LogicalPlan::Union(u) => break u,
                _ => return Ok(Transformed::no(plan)),
            };
            path.push(node);
            node = input;
        };
        for layer in &path {
            for expr in layer.expressions() {
                if expr.exists(|e| {
                    Ok(match e {
                        // An independent constant scalar subquery has no
                        // input to rescan or outer references to rebind.
                        Expr::ScalarSubquery(q) => !matches!(q.subquery.as_ref(),
                            LogicalPlan::Projection(p) if matches!(p.input.as_ref(), LogicalPlan::EmptyRelation(_))
                                && p.expr.iter().all(|e| e.as_literal().is_some())),
                        Expr::Exists(_) | Expr::InSubquery(_) | Expr::SetComparison(_) => true,
                        _ => e.is_volatile_node(),
                    })
                })? {
                    return Ok(Transformed::no(plan));
                }
            }
        }
        // Reanalyze only the outer node. A nested union may itself split.
        // Keep the original plan if no branch simplifies.
        let filter = match &plan {
            LogicalPlan::Filter(f) => Some(&f.predicate),
            _ => None,
        };
        let mut changed = false;
        let mut result = union.clone();
        for input in &mut result.inputs {
            // UNION matches fields by position. Raw VALUES can still have
            // different names even after type coercion.
            let columns = input.schema().columns();
            let mut branch = if columns == union.schema.columns() {
                input.as_ref().clone()
            } else {
                let expr = columns
                    .into_iter()
                    .zip(union.schema.columns())
                    .map(|(from, to)| {
                        Expr::Column(from).alias_qualified(to.relation, to.name)
                    })
                    .collect();
                LogicalPlan::Projection(
                    datafusion_expr::logical_plan::Projection::try_new(
                        expr,
                        Arc::clone(input),
                    )?,
                )
            };
            for layer in path.iter().rev() {
                branch = layer.with_new_exprs(layer.expressions(), vec![branch])?;
            }
            let rewritten = Self::analyze_node(branch, config, filter)?;
            changed |= rewritten.transformed;
            *input = Arc::new(rewritten.data);
        }
        if !changed {
            return Ok(Transformed::no(plan));
        }
        result.schema = Arc::clone(plan.schema());
        // UNION drops field qualifiers when its schema is recomputed. A
        // filter must still expose the input alias to the parent projection.
        let mut result = LogicalPlan::Union(result);
        if let LogicalPlan::Filter(f) = &plan
            && let LogicalPlan::SubqueryAlias(a) = f.input.as_ref()
        {
            result = LogicalPlan::SubqueryAlias(
                datafusion_expr::logical_plan::SubqueryAlias::try_new(
                    Arc::new(result),
                    a.alias.clone(),
                )?,
            );
        }
        for limit in limits.into_iter().rev() {
            result = limit.with_new_exprs(limit.expressions(), vec![result])?;
        }
        Ok(Transformed::yes(result))
    }

    fn rewrite(
        mut expr: Expr,
        start: usize,
        schema: &datafusion_common::DFSchema,
        config: &ConfigOptions,
        local: bool,
        input: Option<&LogicalPlan>,
    ) -> Result<Transformed<Expr>> {
        use super::special::SpecialDateTime;
        use datafusion_expr::ExprSchemable;

        let Expr::ScalarFunction(call) = &mut expr else {
            return Ok(Transformed::no(expr));
        };
        if !local
            && NullPropagation::default().propagates_null(&call.args, input, config)?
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

// Resolve a projected column once per call, even if successive projections
// refer to it multiple times (for example, coalesce(ts, ts)).
#[cfg(feature = "core")]
#[derive(Default)]
struct NullPropagation {
    columns: std::collections::HashMap<(*const LogicalPlan, usize), bool>,
}

#[cfg(feature = "core")]
impl NullPropagation {
    // Outside LocalRelation, Spark can inline a constant column and discard
    // unreachable CASE branches before propagating NULL to the whole call.
    fn null_column(
        &mut self,
        plan: &LogicalPlan,
        index: usize,
        config: &ConfigOptions,
    ) -> bool {
        let key = (std::ptr::from_ref(plan), index);
        if let Some(&result) = self.columns.get(&key) {
            return result;
        }
        let result = match plan {
            LogicalPlan::Projection(p) => {
                self.folds_to_null(&p.expr[index], Some(&p.input), config)
            }
            LogicalPlan::SubqueryAlias(a) => self.null_column(&a.input, index, config),
            LogicalPlan::Limit(l) => self.null_column(&l.input, index, config),
            LogicalPlan::Sort(s) => self.null_column(&s.input, index, config),
            LogicalPlan::Filter(f) => self.null_column(&f.input, index, config),
            LogicalPlan::Union(u) => u.inputs.iter().all(|p| {
                !TimestampLiterals::is_local(p) && self.null_column(p, index, config)
            }),
            _ => false,
        };
        self.columns.insert(key, result);
        result
    }

    fn folds_to_null(
        &mut self,
        arg: &Expr,
        input: Option<&LogicalPlan>,
        config: &ConfigOptions,
    ) -> bool {
        use datafusion::optimizer::simplify_expressions::ExprSimplifier;
        use datafusion_expr::{Operator, simplify::SimplifyContext};

        match arg {
            Expr::Literal(value, _) => return value.is_null(),
            Expr::Alias(alias) => return self.folds_to_null(&alias.expr, input, config),
            Expr::Column(column) => {
                return input.is_some_and(|plan| {
                    plan.schema()
                        .index_of_column(column)
                        .is_ok_and(|i| self.null_column(plan, i, config))
                });
            }
            _ => {}
        }
        // Simplify a copy with the branch's known NULL columns. Spark's
        // concat does not turn column || NULL into a constant. Using it here
        // still lets the simplifier discard an unreachable CASE arm.
        let columns = arg.column_refs();
        let mut nulls = std::collections::HashMap::new();
        if let Some(plan) = input {
            for &c in &columns {
                if let Ok(i) = plan.schema().index_of_column(c)
                    && self.null_column(plan, i, config)
                {
                    nulls.insert(c, plan.schema().field(i).data_type());
                }
            }
        }
        if !columns.is_empty()
            && nulls.is_empty()
            && !arg
                .exists(|e| {
                    Ok(matches!(e, Expr::Case(_))
                        || e.as_literal().is_some_and(ScalarValue::is_null))
                })
                .unwrap_or(false)
        {
            return false;
        }
        let Ok(arg) = arg.clone().transform_up(|e| {
            Ok(match e {
                Expr::Column(ref c) if nulls.contains_key(c) => Transformed::yes(
                    datafusion_expr::lit(ScalarValue::try_new_null(nulls[c])?),
                ),
                Expr::BinaryExpr(b) if b.op == Operator::StringConcat => {
                    Transformed::yes(
                        crate::function::string::concat().call(vec![*b.left, *b.right]),
                    )
                }
                other => Transformed::no(other),
            })
        }) else {
            return false;
        };
        let arg = arg.data;
        let mut context =
            SimplifyContext::builder().with_config_options(Arc::new(config.clone()));
        if let Some(plan) = input {
            context = context.with_schema(Arc::clone(plan.schema()));
        }
        let simplifier = ExprSimplifier::new(context.build());
        let Ok(folded) = simplifier.simplify(arg) else {
            return false;
        };
        if folded.is_volatile() {
            return false;
        }
        let is_null = |e: &Expr| e.as_literal().is_some_and(ScalarValue::is_null);
        match &folded {
            Expr::Case(c) => {
                c.when_then_expr.iter().all(|(_, v)| is_null(v))
                    && c.else_expr.as_deref().is_none_or(is_null)
            }
            _ => is_null(&folded),
        }
    }

    fn propagates_null(
        &mut self,
        args: &[Expr],
        input: Option<&LogicalPlan>,
        config: &ConfigOptions,
    ) -> Result<bool> {
        use crate::function::string::concat::SparkConcat;
        use datafusion_functions::core::nullif::NullIfFunc;

        let [_, first, second] = args else {
            return Ok(false);
        };
        if self.folds_to_null(first, input, config) {
            return Ok(true);
        }
        if !self.folds_to_null(second, input, config) {
            return Ok(false);
        }
        // NullPropagation runs before ConstantFolding. A constant first cast
        // can fail before a conditional or concat has been reduced to NULL.
        if first.any_column_refs() || first.is_volatile() {
            return Ok(true);
        }
        let needs_folding = second.exists(|e| {
            Ok(match e {
                Expr::Case(_) => true,
                Expr::BinaryExpr(b) => b.op == datafusion_expr::Operator::StringConcat,
                Expr::ScalarFunction(f) => {
                    let func = f.func.inner();
                    func.is::<NullIfFunc>() || func.is::<SparkConcat>()
                }
                _ => false,
            })
        })?;
        Ok(!needs_folding)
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
