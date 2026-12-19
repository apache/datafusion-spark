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
#[cfg(feature = "core")]
use datafusion_functions::math::random::RandomFunc;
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
        use datafusion::optimizer::{
            Optimizer, OptimizerContext, OptimizerRule,
            decorrelate_predicate_subquery::DecorrelatePredicateSubquery,
            eliminate_limit::EliminateLimit, optimize_projections::OptimizeProjections,
        };
        if !Self::contains(&plan, |expr| Self::timestamp_start(expr).is_some())? {
            return Ok(plan);
        }
        // Projection pruning can inline a column containing 'epoch'. Resolve
        // special strings while the original expressions are still visible.
        let mut union = false;
        let mut volatile = false;
        let plan = plan
            .transform_up_with_subqueries(|node| {
                union |= matches!(node, LogicalPlan::Union(_));
                Self::resolve_node(node, config, &mut volatile)
            })?
            .data;
        let context =
            || OptimizerContext::new_with_config_options(Arc::new(config.clone()));
        // A dead volatile sibling must not block the UNION rewrite. Prune
        // before checking volatility, keeping live random draws in place.
        let plan = if union && volatile {
            OptimizeProjections::new().rewrite(plan, &context())?.data
        } else {
            plan
        };
        let analyze = |plan: LogicalPlan| {
            plan.transform_up_with_subqueries(|node| {
                if !Self::node_contains(&node, |e| Self::timestamp_start(e).is_some())? {
                    return Ok(Transformed::no(node));
                }
                let schema = Self::input_schema(&node)?;
                Self::propagate(node, config, None, &schema)
            })
            .map(|result| result.data)
        };
        if !config.execution.enable_ansi_mode || plan.inputs().is_empty() {
            return analyze(plan);
        }
        // Spark prunes unused columns and LIMIT 0 before it folds casts.
        // Retry only if the failed cast could belong to an unused expression.
        let result = analyze(plan.clone());
        if let Err(datafusion_common::DataFusionError::External(e)) = &result
            && matches!(
                e.downcast_ref::<SparkError>(),
                Some(
                    SparkError::InvalidInputInCastToDatetime { .. }
                        | SparkError::CastInvalidValue { .. }
                        | SparkError::CastOverflow { .. }
                )
            )
        {
            // Spark removes a redundant limit before replacing LIMIT 0
            // with an empty relation. If the input already has no rows,
            // its live expressions still participate in constant folding.
            use datafusion_expr::logical_plan::FetchType;
            let context = context().with_max_passes(1);
            let plan = plan
                .transform_up_with_subqueries(|node| {
                    // Even OFFSET 0 creates a separate child in Spark.
                    if let LogicalPlan::Limit(l) = &node
                        && matches!(l.get_fetch_type()?, FetchType::Literal(Some(0)))
                        && l.skip.is_none()
                        && Self::max_rows(&l.input) == Some(0)
                    {
                        return Ok(Transformed::yes(l.input.as_ref().clone()));
                    }
                    EliminateLimit::new().rewrite(node, &context)
                })?
                .data;
            let optimizer = Optimizer::with_rules(vec![
                Arc::new(DecorrelatePredicateSubquery::new()),
                Arc::new(OptimizeProjections::new()),
            ]);
            return analyze(optimizer.optimize(plan, &context, |_, _| {})?);
        }
        result
    }
}

#[cfg(feature = "core")]
impl TimestampLiterals {
    fn contains(plan: &LogicalPlan, predicate: fn(&Expr) -> bool) -> Result<bool> {
        use datafusion_common::tree_node::TreeNodeRecursion::{Continue, Stop};
        Ok(plan.apply_with_subqueries(|node| {
            Ok(if Self::node_contains(node, predicate)? {
                Stop
            } else {
                Continue
            })
        })? == Stop)
    }

    fn node_contains(plan: &LogicalPlan, predicate: fn(&Expr) -> bool) -> Result<bool> {
        use datafusion_common::tree_node::TreeNodeRecursion::{Continue, Stop};
        Ok(plan.apply_expressions(|expr| {
            Ok(if expr.exists(|e| Ok(predicate(e)))? {
                Stop
            } else {
                Continue
            })
        })? == Stop)
    }

    // Spark's ConvertToLocalRelation evaluates projections and filters over
    // VALUES before NullPropagation. Leave their casts in execution order.
    fn is_local(mut plan: &LogicalPlan) -> bool {
        loop {
            plan = match plan {
                LogicalPlan::Projection(p) => &p.input,
                LogicalPlan::Filter(f) => &f.input,
                LogicalPlan::Limit(l) => &l.input,
                LogicalPlan::SubqueryAlias(a) => &a.input,
                LogicalPlan::EmptyRelation(empty) => return !empty.produce_one_row,
                _ => return matches!(plan, LogicalPlan::Values(_)),
            };
        }
    }

    fn input_schema(plan: &LogicalPlan) -> Result<datafusion_common::DFSchema> {
        Ok(match plan {
            LogicalPlan::TableScan(scan) => {
                datafusion_common::DFSchema::try_from_qualified_schema(
                    scan.table_name.clone(),
                    &scan.source.schema(),
                )?
            }
            _ => datafusion_expr::utils::merge_schema(&plan.inputs()),
        })
    }

    fn resolve_node(
        plan: LogicalPlan,
        config: &ConfigOptions,
        volatile: &mut bool,
    ) -> Result<Transformed<LogicalPlan>> {
        use datafusion::optimizer::utils::NamePreserver;
        let schema = Self::input_schema(&plan)?;
        let filter = matches!(plan, LogicalPlan::Filter(_));
        let names = NamePreserver::new(&plan);
        plan.map_expressions(|expr| {
            let name = names.save(&expr);
            let result = expr.transform_up(|expr| {
                *volatile |= expr.is_volatile_node();
                // EXISTS can appear inside a projection or an OR, where
                // DataFusion cannot turn it into a semi join. Its SELECT
                // list is still unused, even if the input is empty.
                if let Expr::Exists(mut e) = expr {
                    use datafusion_expr::logical_plan::Projection;
                    let plan = &mut e.subquery.subquery;
                    if !Self::contains(plan, |v| {
                        Self::timestamp_start(v).is_some() || v.is_volatile_node()
                    })? {
                        return Ok(Transformed::no(Expr::Exists(e)));
                    }
                    let mut keep_local_row = false;
                    let mut changed =
                        Self::prune_exists(plan, false, config, &mut keep_local_row)?;
                    if keep_local_row {
                        // Spark evaluates the local projection before pruning
                        // unused fields. A mark join can retain just the first
                        // field, so make it depend on the full local row.
                        let fields = plan
                            .schema()
                            .columns()
                            .into_iter()
                            .map(Expr::Column)
                            .collect();
                        let row = datafusion_functions::core::expr_fn::r#struct(fields);
                        *plan = Arc::new(LogicalPlan::Projection(Projection::try_new(
                            vec![row],
                            Arc::clone(plan),
                        )?));
                        changed = true;
                    }
                    return Ok(Transformed::new_transformed(Expr::Exists(e), changed));
                }
                if filter && let Some(value) = Self::fold_rand_comparison(&expr, config) {
                    return Ok(Transformed::yes(value));
                }
                let Some(start) = Self::timestamp_start(&expr) else {
                    return Ok(Transformed::no(expr));
                };
                Self::resolve_special(expr, start, &schema, config)
            })?;
            Ok(result.update_data(|expr| name.restore(expr)))
        })
    }

    fn prune_exists(
        plan: &mut Arc<LogicalPlan>,
        in_union: bool,
        config: &ConfigOptions,
        keep_local_row: &mut bool,
    ) -> Result<bool> {
        use datafusion::optimizer::{
            OptimizerContext, OptimizerRule, optimize_projections::OptimizeProjections,
        };
        use datafusion_expr::{
            lit,
            logical_plan::{Projection, Union},
        };
        let placeholders = || -> Result<Vec<Expr>> {
            if in_union {
                plan.schema()
                    .iter()
                    .map(|(q, f)| {
                        Ok(lit(ScalarValue::try_new_null(f.data_type())?)
                            .alias_qualified(q.cloned(), f.name()))
                    })
                    .collect::<Result<_>>()
            } else {
                Ok(vec![lit(1)])
            }
        };
        // An ORDER BY on an unselected field has a projection above the
        // sort to hide that field. Both shapes have the same live keys.
        let sorted = match plan.as_ref() {
            LogicalPlan::Projection(p) => &p.input,
            _ => &*plan,
        };
        if let LogicalPlan::Sort(sort) = sorted.as_ref() {
            if Self::is_local(&sort.input) {
                return Ok(false);
            }
            // Make the unused SELECT list explicit. Let DataFusion trace
            // the sort keys through aliases and keep only their producers.
            let expr = placeholders()?;
            let out =
                LogicalPlan::Projection(Projection::try_new(expr, Arc::clone(sorted))?);
            let context =
                OptimizerContext::new_with_config_options(Arc::new(config.clone()));
            let mut out = OptimizeProjections::new().rewrite(out, &context)?.data;
            // Spark drops a single-row sort after constant folding. Keep a
            // failing key intact for normal analysis and the LIMIT 0 retry.
            if let LogicalPlan::Projection(p) = &mut out
                && let LogicalPlan::Sort(s) = p.input.as_ref()
                && Self::max_rows(&s.input).is_some_and(|n| n <= 1)
                && let LogicalPlan::Projection(keys) = s.input.as_ref()
                && Self::node_contains(&s.input, |e| Self::timestamp_start(e).is_some())?
                && Self::propagate(
                    s.input.as_ref().clone(),
                    config,
                    None,
                    keys.input.schema(),
                )
                .is_ok()
                && s.fetch != Some(0)
            {
                p.input = Arc::clone(&keys.input);
            }
            *plan = Arc::new(out);
            return Ok(true);
        }
        match plan.as_ref() {
            LogicalPlan::Projection(p) => {
                if Self::is_local(plan) {
                    *keep_local_row |= config.execution.enable_ansi_mode
                        && p.expr.len() > 1
                        && Self::node_contains(plan, |e| {
                            Self::timestamp_start(e).is_some()
                        })?;
                    return Ok(false);
                }

                // UNION ALL uses field positions. A local sibling may
                // need every output, but none of this branch's values
                // are observed. Preserve the names and types only.
                if in_union
                    || Self::node_contains(plan, |e| Self::timestamp_start(e).is_some())?
                {
                    *plan = Arc::new(LogicalPlan::Projection(Projection::try_new(
                        placeholders()?,
                        Arc::clone(&p.input),
                    )?));
                    return Ok(true);
                }
                Ok(false)
            }
            LogicalPlan::Limit(l) => {
                let mut limit = l.clone();
                if Self::prune_exists(&mut limit.input, in_union, config, keep_local_row)?
                {
                    *plan = Arc::new(LogicalPlan::Limit(limit));
                    return Ok(true);
                }
                Ok(false)
            }
            LogicalPlan::Union(u) => {
                let mut inputs = u.inputs.clone();
                let mut changed = false;
                for input in &mut inputs {
                    changed |= Self::prune_exists(input, true, config, keep_local_row)?;
                }
                if changed {
                    *plan = Arc::new(LogicalPlan::Union(Union::try_new(inputs)?));
                }
                Ok(changed)
            }
            _ => Ok(false),
        }
    }

    // Spark's OptimizeRand removes inequalities outside [0, 1). Inside
    // that range a filter stays volatile, even at the last double below 1.
    fn fold_rand_comparison(expr: &Expr, config: &ConfigOptions) -> Option<Expr> {
        use datafusion::optimizer::simplify_expressions::ExprSimplifier;
        use datafusion_expr::{
            Operator::{Gt, GtEq, Lt, LtEq},
            lit,
        };
        let is_rand = |e: &Expr| matches!(e, Expr::ScalarFunction(f) if f.func.inner().is::<RandomFunc>());
        let b = match expr {
            Expr::IsNull(e) | Expr::IsNotNull(e) if is_rand(e) => {
                return Some(lit(matches!(expr, Expr::IsNotNull(_))));
            }
            Expr::BinaryExpr(b) => b,
            _ => return None,
        };
        let (op, bound) = if is_rand(&b.left) {
            (b.op, &b.right)
        } else if is_rand(&b.right) {
            (b.op.swap()?, &b.left)
        } else {
            return None;
        };
        // Only reduce literal arithmetic and coercions here. In
        // particular, timestamp calls need their own ANSI checks.
        let unsupported = |e: &Expr| {
            Ok(!matches!(
                e,
                Expr::Literal(_, _)
                    | Expr::Cast(_)
                    | Expr::Negative(_)
                    | Expr::BinaryExpr(_)
            ))
        };
        if !matches!(op, Gt | GtEq | Lt | LtEq) || bound.exists(unsupported).ok()? {
            return None;
        }
        let context = datafusion_expr::simplify::SimplifyContext::builder()
            .with_config_options(Arc::new(config.clone()))
            .build();
        let bound = ExprSimplifier::new(context)
            .simplify(bound.as_ref().clone())
            .ok()?;
        let value = match bound.as_literal()? {
            v if v.is_null() => return Some(lit(ScalarValue::Boolean(None))),
            ScalarValue::Float64(Some(v)) => *v,
            _ => return None,
        };
        if value >= 1.0 {
            Some(lit(matches!(op, Lt | LtEq)))
        } else if value < 0.0 || (value == 0.0 && matches!(op, Lt | GtEq)) {
            Some(lit(matches!(op, Gt | GtEq)))
        } else {
            None
        }
    }

    fn timestamp_start(expr: &Expr) -> Option<usize> {
        let Expr::ScalarFunction(call) = expr else {
            return None;
        };
        let func = call.func.inner();
        if func.is::<super::timestampadd::SparkTimestampAdd>() {
            Some(2)
        } else if func.is::<super::timestampdiff::SparkTimestampDiff>() {
            Some(1)
        } else {
            None
        }
    }

    // Spark defers constant cast errors in conditional branches, but
    // not under AND or OR.
    fn conditional(e: &Expr) -> bool {
        matches!(e, Expr::Case(_))
            || matches!(e, Expr::ScalarFunction(f) if f.func.short_circuits() || f.func.name() == "if")
    }

    fn propagate(
        plan: LogicalPlan,
        config: &ConfigOptions,
        union_filter: Option<&Expr>,
        schema: &datafusion_common::DFSchema,
    ) -> Result<Transformed<LogicalPlan>> {
        use datafusion::optimizer::utils::NamePreserver;
        let local = Self::is_local(&plan);
        let input = match &plan {
            LogicalPlan::Projection(p) => Some(Arc::clone(&p.input)),
            LogicalPlan::Filter(f) => Some(Arc::clone(&f.input)),
            _ => None,
        };
        if input.is_some()
            && let Some(rewritten) = Self::rewrite_union(&plan, config)?
        {
            return Ok(Transformed::yes(rewritten));
        }
        let names = NamePreserver::new(&plan);
        let mut inputs = NullPropagation::default();
        plan.map_expressions(|expr| {
            let name = names.save(&expr);
            // Constant folding defers errors inside a conditional, where
            // pruning can remove a row-dependent cast before it executes.
            let depth = std::cell::Cell::new(0usize);
            let row_branch = std::cell::Cell::new(false);
            let result = expr.transform_down_up(
                |mut expr| {
                    // A single remaining COALESCE argument is unconditional.
                    // Remove the wrapper before counting conditional depth.
                    use datafusion_functions::core::{
                        coalesce::CoalesceFunc, nvl::NVLFunc,
                    };
                    let mut changed = false;
                    while !local
                        && config.execution.enable_ansi_mode
                        && let Expr::ScalarFunction(f) = &expr
                        && (f.func.inner().is::<CoalesceFunc>()
                            || f.func.inner().is::<NVLFunc>())
                        && expr.exists(|e| Ok(Self::timestamp_start(e).is_some()))?
                    {
                        let mut args = f.args.iter().filter(|v| {
                            !matches!(
                                inputs.operand(v, input.as_deref(), config, true),
                                Operand::Null
                            )
                        });
                        let (Some(only), None) = (args.next(), args.next()) else {
                            break;
                        };
                        expr = only.clone();
                        changed = true;
                    }
                    if Self::conditional(&expr) {
                        if depth.get() == 0 {
                            row_branch.set(inputs.row_dependent(
                                &expr,
                                schema,
                                input.as_deref(),
                                config,
                            )?);
                        }
                        depth.set(depth.get() + 1);
                    }
                    Ok(Transformed::new_transformed(expr, changed))
                },
                |expr| {
                    if Self::conditional(&expr) {
                        depth.set(depth.get() - 1);
                        if depth.get() == 0
                            && !row_branch.get()
                            && !local
                            && config.execution.enable_ansi_mode
                            && !expr.is_volatile()
                            && expr.exists(|e| {
                                Ok(Self::timestamp_start(e).is_some()
                                    && !e.any_column_refs())
                            })?
                        {
                            return Self::fold_constant_branch(expr, schema, config);
                        }
                    }
                    if Self::timestamp_start(&expr).is_none() {
                        return Ok(Transformed::no(expr));
                    }
                    if local
                        && !union_filter
                            .is_some_and(|p| Self::requires_non_null(p, &expr))
                    {
                        return Ok(Transformed::no(expr));
                    }
                    Self::rewrite(
                        expr,
                        schema,
                        config,
                        input.as_deref(),
                        depth.get() > 0,
                        row_branch.get(),
                    )
                },
            )?;
            Ok(result.update_data(|expr| name.restore(expr)))
        })
    }

    // A foldable conditional runs before a scan, even on empty input.
    // Simplify the guard first so unused arms cannot raise cast errors.
    fn fold_constant_branch(
        expr: Expr,
        schema: &datafusion_common::DFSchema,
        config: &ConfigOptions,
    ) -> Result<Transformed<Expr>> {
        use datafusion::optimizer::simplify_expressions::ExprSimplifier;
        use datafusion_common::tree_node::TreeNodeRecursion::{Continue, Jump};
        use datafusion_expr::simplify::SimplifyContext;
        let context = SimplifyContext::builder()
            .with_config_options(Arc::new(config.clone()))
            .with_schema(Arc::new(schema.clone()))
            .build();
        // DataFusion simplifies searched CASE. Match Spark's equivalent
        // comparison for a simple CASE with a literal base as well.
        let mut branch = expr.clone();
        if let Expr::Case(c) = &mut branch
            && c.expr.as_deref().is_some_and(|e| e.as_literal().is_some())
            && let Some(base) = c.expr.take()
        {
            for (when, _) in &mut c.when_then_expr {
                **when = base.as_ref().clone().eq(when.as_ref().clone());
            }
        }
        let Ok(folded) = ExprSimplifier::new(context).simplify(branch) else {
            return Ok(Transformed::no(expr));
        };
        if matches!(folded, Expr::Literal(_, _)) {
            // Keep a selected literal even with optimizer simplification
            // off. Evaluating the discarded arguments can still fail.
            return Ok(Transformed::yes(folded));
        }
        if folded.any_column_refs() || folded.is_volatile() {
            return Ok(Transformed::no(expr));
        }
        // DataFusion lowers COALESCE to CASE. Its first predicate is
        // required, even if the other arguments are never evaluated.
        let required = match &folded {
            Expr::Case(c) if let Some((first, _)) = c.when_then_expr.first() => {
                c.expr.as_deref().unwrap_or(first)
            }
            _ => &folded,
        };
        required.apply(|e| {
            if Self::timestamp_start(e).is_some() {
                Self::rewrite(e.clone(), schema, config, None, false, false)?;
            }
            Ok(if e.short_circuits() { Jump } else { Continue })
        })?;
        Ok(Transformed::no(expr))
    }

    // Before pushing a filter through UNION, Spark can infer IS NOT NULL
    // on a comparison's inputs. Even a VALUES branch is then empty if one
    // required input is constant NULL. IS NULL and null-safe equality differ.
    fn requires_non_null(predicate: &Expr, value: &Expr) -> bool {
        use datafusion_expr::Operator;
        fn strict_path(expr: &Expr, value: &Expr) -> bool {
            if expr == value {
                return true;
            }
            match expr {
                Expr::BinaryExpr(b) if b.op.returns_null_on_null() => {
                    strict_path(&b.left, value) || strict_path(&b.right, value)
                }
                Expr::Cast(c) => strict_path(&c.expr, value),
                Expr::TryCast(c) => strict_path(&c.expr, value),
                Expr::Negative(e) | Expr::Not(e) => strict_path(e, value),
                Expr::ScalarFunction(f) if strict(&f.func) => {
                    f.args.iter().any(|e| strict_path(e, value))
                }
                _ => false,
            }
        }
        match predicate {
            Expr::BinaryExpr(b) if b.op == Operator::And => {
                Self::requires_non_null(&b.left, value)
                    || Self::requires_non_null(&b.right, value)
            }
            Expr::IsNotNull(e) => strict_path(e, value),
            Expr::Not(e) if let Expr::IsNull(arg) = e.as_ref() => strict_path(arg, value),
            _ => strict_path(predicate, value),
        }
    }

    // Expression traversal stops at subqueries. Moving a volatile subquery
    // below UNION would turn one evaluation into one per input.
    fn can_push(expr: &Expr, layer: &LogicalPlan, needed: &mut [bool]) -> Result<bool> {
        let schema = layer.inputs()[0].schema();
        let mut require = |column: &datafusion_common::Column| {
            let Ok(index) = schema.index_of_column(column) else {
                return false;
            };
            needed[index] = true;
            true
        };
        let blocked = expr.exists(|e| {
            let q = match e {
                Expr::Column(c) => return Ok(!require(c)),
                Expr::ScalarSubquery(q) if q.outer_ref_columns.is_empty() => q,
                Expr::Exists(x) => &x.subquery,
                Expr::InSubquery(x) => &x.subquery,
                Expr::ScalarSubquery(_) | Expr::SetComparison(_) => return Ok(true),
                _ => return Ok(e.is_volatile_node()),
            };
            // Each branch restores the UNION's column names and aliases.
            // Retain filter keys that are referenced only inside EXISTS.
            for outer in &q.outer_ref_columns {
                if !matches!(outer, Expr::OuterReferenceColumn(_, c) if require(c)) {
                    return Ok(true);
                }
            }
            if matches!(e, Expr::Exists(_)) {
                Self::exists_volatile(&q.subquery, false)
            } else {
                Self::contains(&q.subquery, Expr::is_volatile_node)
            }
        })?;
        Ok(!blocked)
    }

    // EXISTS ignores output values. Spark also removes sorts on at
    // most one row. OFFSET observes the row count, so DISTINCT below
    // it must retain its input values. Filters and live sorts can read
    // projected values, and must keep their full volatility check.
    fn exists_volatile(plan: &LogicalPlan, has_offset: bool) -> Result<bool> {
        use datafusion_expr::logical_plan::{Distinct, SkipType};
        match plan {
            LogicalPlan::Projection(p) => Self::exists_volatile(&p.input, has_offset),
            LogicalPlan::SubqueryAlias(a) => Self::exists_volatile(&a.input, has_offset),
            LogicalPlan::Sort(s) if Self::max_rows(&s.input).is_some_and(|n| n <= 1) => {
                Self::exists_volatile(&s.input, has_offset)
            }
            LogicalPlan::Limit(l) => {
                let has_offset =
                    has_offset || !matches!(l.get_skip_type()?, SkipType::Literal(0));
                Ok(Self::node_contains(plan, Expr::is_volatile_node)?
                    || Self::exists_volatile(&l.input, has_offset)?)
            }
            LogicalPlan::Distinct(Distinct::All(input)) if !has_offset => {
                Self::exists_volatile(input, false)
            }
            LogicalPlan::Union(u) => {
                for input in &u.inputs {
                    if Self::exists_volatile(input, has_offset)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            _ => Self::contains(plan, Expr::is_volatile_node),
        }
    }

    // Spark removes a LIMIT that cannot discard any rows before pushing
    // filters through UNION. DataFusion's max_rows() does not inspect table
    // functions. For integer range(), use the bounds without reading a batch.
    fn max_rows(plan: &LogicalPlan) -> Option<usize> {
        use datafusion::functions_table::generate_series::{
            GenerateSeriesTable, GenericSeriesState,
        };
        match plan {
            LogicalPlan::Projection(p) => Self::max_rows(&p.input),
            LogicalPlan::SubqueryAlias(a) => Self::max_rows(&a.input),
            LogicalPlan::Filter(f)
                if matches!(
                    f.predicate.as_literal(),
                    Some(ScalarValue::Boolean(Some(false)))
                ) =>
            {
                Some(0)
            }
            LogicalPlan::Filter(f) => Self::max_rows(&f.input),
            LogicalPlan::Sort(s) => Self::max_rows(&s.input),
            LogicalPlan::Union(u) => u
                .inputs
                .iter()
                .try_fold(0usize, |sum, p| sum.checked_add(Self::max_rows(p)?)),
            LogicalPlan::TableScan(s) if s.fetch.is_none() => {
                let provider =
                    datafusion::datasource::source_as_provider(&s.source).ok()?;
                let generator = provider
                    .downcast_ref::<GenerateSeriesTable>()?
                    .as_generator(1)
                    .ok()?;
                let guard = generator.read();
                let range = guard.as_any().downcast_ref::<GenericSeriesState<i64>>()?;
                if range.include_end() || *range.step() == 0 {
                    return None;
                }
                if (*range.step() > 0 && range.start() >= range.end())
                    || (*range.step() < 0 && range.start() <= range.end())
                {
                    return Some(0);
                }
                usize::try_from(
                    range
                        .start()
                        .abs_diff(*range.end())
                        .div_ceil(range.step().unsigned_abs()),
                )
                .ok()
            }
            _ => plan.max_rows(),
        }
    }

    // Spark checks deterministic projections and filters separately for
    // each UNION ALL input. An operand can be NULL in just one branch.
    fn rewrite_union(
        plan: &LogicalPlan,
        config: &ConfigOptions,
    ) -> Result<Option<LogicalPlan>> {
        use datafusion_expr::logical_plan::{FetchType, Projection, SkipType};
        let mut path: Vec<&LogicalPlan> = Vec::new();
        let mut limits = Vec::new();
        let mut node = plan;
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
                LogicalPlan::Limit(l)
                    if matches!(l.get_skip_type()?, SkipType::Literal(0))
                        && let FetchType::Literal(fetch) = l.get_fetch_type()?
                        && fetch.is_none_or(|n| {
                            Self::max_rows(&l.input).is_some_and(|rows| rows <= n)
                        }) =>
                {
                    node = &l.input;
                    continue;
                }
                LogicalPlan::Union(u) => break u,
                _ => return Ok(None),
            };
            path.push(node);
            node = input;
        };
        // Only copy live projection expressions. An unused rand() must
        // neither block the rewrite nor be evaluated on every branch.
        let mut layers = Vec::new();
        let mut outer = Vec::new();
        let mut needed = vec![true; plan.schema().fields().len()];
        for layer in path {
            let mut exprs = layer.expressions();
            if let LogicalPlan::Projection(p) = layer {
                exprs = exprs
                    .into_iter()
                    .zip(needed)
                    .filter_map(|(e, used)| used.then_some(e))
                    .collect();
                if exprs.is_empty() {
                    return Ok(None);
                }
                needed = vec![false; p.input.schema().fields().len()];
            }
            for expr in &exprs {
                if !Self::can_push(expr, layer, &mut needed)? {
                    return Ok(None);
                }
            }
            if let LogicalPlan::Projection(p) = layer {
                // Keep independent subquery outputs above the UNION even
                // if the session plans scalar subqueries as joins.
                if layers.is_empty() && exprs.iter().any(Expr::contains_scalar_subquery) {
                    let mut pushed = Vec::new();
                    for (expr, field) in exprs.into_iter().zip(p.schema.columns()) {
                        if expr.contains_scalar_subquery() && !expr.any_column_refs() {
                            outer.push(expr);
                        } else {
                            pushed.push(expr);
                            // Read the unqualified UNION field and restore
                            // the original output qualifier for the parent.
                            let column = Expr::Column(
                                datafusion_common::Column::new_unqualified(&field.name),
                            );
                            outer.push(if field.relation.is_some() {
                                column.alias_qualified(field.relation, field.name)
                            } else {
                                column
                            });
                        }
                    }
                    if pushed.is_empty() {
                        return Ok(None);
                    }
                    if pushed.len() == outer.len() {
                        outer.clear();
                    }
                    exprs = pushed;
                }
            }
            layers.push((layer, exprs));
        }
        // Reanalyze only the outer node. A nested union may itself split.
        // Keep the original plan if no branch simplifies.
        let filter = match plan {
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
                LogicalPlan::Projection(Projection::try_new(expr, Arc::clone(input))?)
            };
            for (layer, exprs) in layers.iter().rev() {
                branch = layer.with_new_exprs(exprs.clone(), vec![branch])?;
            }
            let schema = datafusion_expr::utils::merge_schema(&branch.inputs());
            let rewritten = Self::propagate(branch, config, filter, &schema)?;
            changed |= rewritten.transformed;
            *input = Arc::new(rewritten.data);
        }
        if !changed {
            return Ok(None);
        }
        if outer.is_empty() {
            result.schema = Arc::clone(plan.schema());
        } else {
            result = datafusion_expr::logical_plan::Union::try_new(result.inputs)?;
        }
        // UNION drops field qualifiers when its schema is recomputed. A
        // filter must still expose the input alias to the parent projection.
        let mut result = LogicalPlan::Union(result);
        if let LogicalPlan::Filter(f) = plan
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
        if !outer.is_empty() {
            result = LogicalPlan::Projection(Projection::try_new_with_schema(
                outer,
                Arc::new(result),
                Arc::clone(plan.schema()),
            )?);
        }
        Ok(Some(result))
    }

    fn resolve_special(
        mut expr: Expr,
        start: usize,
        schema: &datafusion_common::DFSchema,
        config: &ConfigOptions,
    ) -> Result<Transformed<Expr>> {
        use super::special::SpecialDateTime;

        let Expr::ScalarFunction(call) = &mut expr else {
            return Ok(Transformed::no(expr));
        };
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

    fn rewrite(
        mut expr: Expr,
        schema: &datafusion_common::DFSchema,
        config: &ConfigOptions,
        input: Option<&LogicalPlan>,
        conditional: bool,
        row_branch: bool,
    ) -> Result<Transformed<Expr>> {
        use datafusion_expr::ExprSchemable;
        let Expr::ScalarFunction(call) = &mut expr else {
            return Ok(Transformed::no(expr));
        };
        use Operand::*;
        use datafusion_expr::lit;
        let [_, first, second] = call.args.as_mut_slice() else {
            return Ok(Transformed::no(expr));
        };
        let mut inputs = NullPropagation::default();
        let left = inputs.operand(first, input, config, conditional);
        let right = inputs.operand(second, input, config, conditional);
        // Spark folds constant casts left to right before scanning any
        // rows. A literal NULL removes the call before either cast, whereas
        // one discovered by folding can only skip the following cast.
        if !conditional
            && config.execution.enable_ansi_mode
            && !matches!(left, Null)
            && !matches!(right, Null)
        {
            let tz = config
                .execution
                .time_zone
                .as_ref()
                .map_or("UTC", |tz| tz.as_str());
            let add = call
                .func
                .inner()
                .is::<super::timestampadd::SparkTimestampAdd>();
            for (operand, quantity) in [(&left, add), (&right, false)] {
                if operand.is_null() && !matches!(operand, RowNull) {
                    break;
                }
                if let Constant(v, _) = operand {
                    if quantity {
                        super::timestampadd::cast_quantity(
                            ColumnarValue::Scalar(v.clone()),
                            EvalMode::Ansi,
                        )?;
                    } else if v.data_type().is_string() {
                        timestamp(
                            ColumnarValue::Scalar(v.clone()),
                            tz,
                            EvalMode::Ansi,
                            None,
                        )?;
                    }
                }
            }
        }
        // The first constant cast must still run if the second input
        // only becomes NULL during constant folding or CASE pruning.
        if let Constant(v, _) = &left
            && !v.is_null()
            && right.is_null()
            && !matches!(right, Null)
            && !(conditional
                && (matches!(right, RowNull)
                    || (row_branch && matches!(right, PrunedNull(_)))))
        {
            *second = lit(ScalarValue::try_new_null(&second.get_type(schema)?)?);
            return Ok(Transformed::yes(expr));
        }
        if left.is_null() || right.is_null() {
            let null = ScalarValue::try_new_null(&expr.get_type(schema)?)?;
            return Ok(Transformed::yes(lit(null)));
        }
        Ok(Transformed::no(expr))
    }
}

// Native DataFusion string functions can be null-intolerant in Spark
// without implementing is_strict or the SparkNullability simplify hook.
#[cfg(feature = "core")]
fn strict(udf: &datafusion_expr::ScalarUDF) -> bool {
    udf.is_strict() || inherits_nullability(udf)
}

// Strictness alone only guarantees a NULL output for a NULL input.
// For self-comparisons the reverse direction matters too.
#[cfg(feature = "core")]
fn inherits_nullability(udf: &datafusion_expr::ScalarUDF) -> bool {
    use datafusion_functions::{regex, string, unicode};
    let f = udf.inner();
    f.is::<crate::function::math::abs::SparkAbs>()
        || f.is::<crate::function::string::length::SparkLengthFunc>()
        || f.is::<crate::function::string::substring::SparkSubstring>()
        || f.is::<string::lower::LowerFunc>()
        || f.is::<string::upper::UpperFunc>()
        || f.is::<string::replace::ReplaceFunc>()
        || f.is::<string::repeat::RepeatFunc>()
        || f.is::<string::bit_length::BitLengthFunc>()
        || f.is::<string::octet_length::OctetLengthFunc>()
        || f.is::<unicode::initcap::InitcapFunc>()
        || f.is::<unicode::lpad::LPadFunc>()
        || f.is::<unicode::rpad::RPadFunc>()
        || f.is::<unicode::left::LeftFunc>()
        || f.is::<unicode::reverse::ReverseFunc>()
        || f.is::<unicode::substrindex::SubstrIndexFunc>()
        || f.is::<regex::regexpreplace::RegexpReplaceFunc>()
}

// Spark can simplify x = x only for non-nullable inputs. It can also
// simplify x <=> x for nullable inputs, unless it pushes the comparison
// into the branches of a foldable conditional first.
#[cfg(feature = "core")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Comparison {
    NonNull,
    Nullable,
    Conditional,
}

// Spark propagates a literal NULL before it folds casts. A NULL found by
// folding a constant, or by pruning a row-dependent CASE, comes later.
#[cfg(feature = "core")]
#[derive(Clone, Default)]
enum Operand {
    Null,
    Constant(ScalarValue, Comparison),
    // A foldable input can also become NULL by simplifying a conditional
    // after Spark defers a failing fold in an enclosing branch.
    PrunedNull(Comparison),
    RowNull,
    // A non-nullable input whose self-comparison Spark can eliminate.
    Input,
    // A projected expression has a constant cast that could not fold.
    // It must run before a consuming conditional can discard the column.
    Required,
    #[default]
    Row,
}

#[cfg(feature = "core")]
impl Operand {
    fn non_null(&self) -> bool {
        matches!(self, Self::Input | Self::Constant(_, Comparison::NonNull))
    }

    fn is_null(&self) -> bool {
        match self {
            Self::Null | Self::PrunedNull(_) | Self::RowNull => true,
            Self::Constant(v, _) => v.is_null(),
            Self::Input | Self::Required | Self::Row => false,
        }
    }
}

#[cfg(feature = "core")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pruned<'a> {
    Null,
    // NULLIF becomes an IF. Its result can be known to be NULL while
    // Spark still pushes a surrounding comparison into its branches.
    ConditionalNull,
    Bool(bool),
    // Spark simplifies self-comparisons after pushing expressions
    // into branches, one pass later than a literal Boolean.
    Compared(bool),
    NonNull,
    Other(&'a Expr),
}

#[cfg(feature = "core")]
impl Pruned<'_> {
    fn is_null(self) -> bool {
        matches!(self, Self::Null | Self::ConditionalNull)
    }

    fn after_comparison(self) -> Self {
        match self {
            Self::ConditionalNull => Self::Null,
            _ => self,
        }
    }

    fn conditional(self) -> bool {
        match self {
            Self::ConditionalNull | Self::Other(Expr::Case(_)) => true,
            Self::Other(Expr::ScalarFunction(f)) => {
                f.func.name() == "if"
                    || f.func
                        .inner()
                        .is::<datafusion_functions::core::nullif::NullIfFunc>()
            }
            _ => false,
        }
    }
}

// Memoize projected inputs so repeated references in successive projections
// (e.g. coalesce(ts, ts)) do not expand the expression tree.
#[cfg(feature = "core")]
#[derive(Default)]
struct NullPropagation {
    columns: std::collections::HashMap<(*const LogicalPlan, usize), Operand>,
}

#[cfg(feature = "core")]
impl NullPropagation {
    // Spark checks whether the whole conditional is foldable, including
    // simple CASE operands and nested arms. NullPropagation has already
    // removed null checks on non-nullable inputs, including NVL2's test.
    fn row_dependent(
        &mut self,
        expr: &Expr,
        schema: &datafusion_common::DFSchema,
        input: Option<&LogicalPlan>,
        config: &ConfigOptions,
    ) -> Result<bool> {
        use datafusion_common::tree_node::TreeNodeRecursion::{Continue, Jump, Stop};
        use datafusion_expr::ExprSchemable;
        use datafusion_functions::core::nvl2::NVL2Func;
        let result = expr.apply(|e| {
            Ok(match e {
                Expr::IsNull(v) | Expr::IsNotNull(v) if !v.nullable(schema)? => Jump,
                Expr::ScalarFunction(f)
                    if f.func.inner().is::<NVL2Func>()
                        && !f.args[0].nullable(schema)? =>
                {
                    if self.row_dependent(&f.args[1], schema, input, config)?
                        || self.row_dependent(&f.args[2], schema, input, config)?
                    {
                        Stop
                    } else {
                        Jump
                    }
                }
                // The timestamp's own operands determine when its NULL
                // is known. Only the enclosing branch can defer its cast.
                _ if TimestampLiterals::timestamp_start(e).is_some() => Jump,
                // A projected literal remains foldable when Spark inlines
                // it into the outer conditional.
                Expr::Column(c) => match self.lookup(input, c, config) {
                    Operand::Constant(_, _) | Operand::Null => Jump,
                    _ => Stop,
                },
                _ if e.is_volatile_node() => Stop,
                _ => Continue,
            })
        })?;
        Ok(result == Stop)
    }

    fn lookup(
        &mut self,
        input: Option<&LogicalPlan>,
        column: &datafusion_common::Column,
        config: &ConfigOptions,
    ) -> Operand {
        input
            .and_then(|p| {
                p.schema()
                    .index_of_column(column)
                    .ok()
                    .map(|i| self.column(p, i, config))
            })
            .unwrap_or_default()
    }

    fn column(
        &mut self,
        plan: &LogicalPlan,
        index: usize,
        config: &ConfigOptions,
    ) -> Operand {
        let key = (std::ptr::from_ref(plan), index);
        if let Some(result) = self.columns.get(&key) {
            return result.clone();
        }
        let result = match plan {
            LogicalPlan::Projection(p) => {
                self.operand(&p.expr[index], Some(&p.input), config, false)
            }
            LogicalPlan::SubqueryAlias(a) => self.column(&a.input, index, config),
            LogicalPlan::Limit(l) => self.column(&l.input, index, config),
            LogicalPlan::Sort(s) => self.column(&s.input, index, config),
            LogicalPlan::Filter(f) => self.column(&f.input, index, config),
            LogicalPlan::Distinct(datafusion_expr::logical_plan::Distinct::All(p)) => {
                self.column(p, index, config)
            }
            LogicalPlan::Window(w) if index < w.input.schema().fields().len() => {
                self.column(&w.input, index, config)
            }
            // Follow grouping keys and join columns only when the plan
            // preserves them. An outer join may introduce new NULLs.
            LogicalPlan::Aggregate(a)
                if index < a.group_expr.len()
                    && !plan.schema().field(index).is_nullable() =>
            {
                self.operand(&a.group_expr[index], Some(&a.input), config, false)
            }
            LogicalPlan::Join(_) if !plan.schema().field(index).is_nullable() => {
                let (qualifier, field) = plan.schema().qualified_field(index);
                plan.inputs()
                    .into_iter()
                    .find_map(|p| {
                        p.schema()
                            .index_of_column_by_name(qualifier, field.name())
                            .map(|i| self.column(p, i, config))
                    })
                    .unwrap_or(Operand::Row)
            }
            // Leave mixed inputs to the branch rewrite.
            LogicalPlan::Union(u)
                if u.inputs.iter().all(|p| {
                    !TimestampLiterals::is_local(p)
                        && matches!(self.column(p, index, config), Operand::Null)
                }) =>
            {
                Operand::Null
            }
            LogicalPlan::TableScan(_)
            | LogicalPlan::Aggregate(_)
            | LogicalPlan::Window(_)
                if !plan.schema().field(index).is_nullable() =>
            {
                Operand::Input
            }
            _ => Operand::Row,
        };
        self.columns.insert(key, result.clone());
        result
    }

    // After Spark defers a failing cast inside a branch, it can still
    // simplify self-comparisons and discard branches before retrying.
    // Keep the selected expression without evaluating arbitrary guards.
    fn pruning<'a>(
        e: &'a Expr,
        schema: &datafusion_common::DFSchema,
        resolve: &mut impl FnMut(&Expr) -> Operand,
    ) -> Pruned<'a> {
        use Pruned::*;
        use datafusion_expr::{
            ExprSchemable,
            Operator::*,
            expr::{Cast, TryCast},
        };
        use datafusion_functions::core::{
            coalesce::CoalesceFunc, nullif::NullIfFunc, nvl::NVLFunc, nvl2::NVL2Func,
        };
        let unknown = Other(e);
        let mut value = |v: &'a Expr| Self::pruning(v, schema, resolve);
        let known = |v: &Expr| matches!(v.nullable(schema), Ok(false));
        // Spark's unsuffixed integer literals are INT. DataFusion can
        // insert a round trip through BIGINT for the same comparison.
        fn int_literal(e: &Expr) -> Option<ScalarValue> {
            match e {
                Expr::Literal(v, _) if v.data_type().is_integer() => Some(v.clone()),
                Expr::Cast(c)
                    if matches!(
                        c.field.data_type(),
                        DataType::Int32 | DataType::Int64
                    ) =>
                {
                    int_literal(&c.expr)?.cast_to(c.field.data_type()).ok()
                }
                _ => None,
            }
        }
        let equal = |a: &Expr, b: &Expr| {
            known(a)
                && !a.is_volatile()
                && (a == b
                    || int_literal(a)
                        .zip(int_literal(b))
                        .is_some_and(|(a, b)| a == b))
        };
        match e {
            Expr::Literal(v, _) if v.is_null() => Null,
            Expr::Literal(ScalarValue::Boolean(Some(v)), _) => Bool(*v),
            Expr::Cast(Cast { expr, field }) | Expr::TryCast(TryCast { expr, field }) => {
                let to = field.data_type();
                let selected = value(expr);
                let source = match selected {
                    v if v.is_null() || v.conditional() => return v,
                    Bool(_) | Compared(_) if to == &DataType::Boolean => return selected,
                    Bool(_) | Compared(_) | NonNull => expr.as_ref(),
                    Other(v) if v != expr.as_ref() && resolve(v).non_null() => v,
                    _ => return unknown,
                };
                // A cast can preserve nullability but change the value.
                // Leave the conversion itself to the expression simplifier.
                if Self::preserves_non_null(
                    source,
                    to,
                    matches!(e, Expr::TryCast(_)),
                    schema,
                )
                .unwrap_or(false)
                {
                    NonNull
                } else {
                    unknown
                }
            }
            Expr::Not(v) => match value(v) {
                Bool(b) => Bool(!b),
                Compared(b) => Compared(!b),
                Other(_) => unknown,
                v => v,
            },
            Expr::IsTrue(v)
            | Expr::IsFalse(v)
            | Expr::IsNotTrue(v)
            | Expr::IsNotFalse(v) => match value(v) {
                Null | ConditionalNull => {
                    Bool(matches!(e, Expr::IsNotTrue(_) | Expr::IsNotFalse(_)))
                }
                Bool(b) => Bool(b == matches!(e, Expr::IsTrue(_) | Expr::IsNotFalse(_))),
                Compared(b) => {
                    Compared(b == matches!(e, Expr::IsTrue(_) | Expr::IsNotFalse(_)))
                }
                Other(_) | NonNull => unknown,
            },
            Expr::IsNull(v) | Expr::IsNotNull(v) if known(v) => {
                Bool(matches!(e, Expr::IsNotNull(_)))
            }
            Expr::BinaryExpr(b) => {
                let (l, r) = (&b.left, &b.right);
                match b.op {
                    And | Or => {
                        let decisive = Bool(b.op == Or);
                        match (
                            Self::pruning(l, schema, resolve),
                            Self::pruning(r, schema, resolve),
                        ) {
                            (a, b) if a == decisive || b == decisive => decisive,
                            (Bool(_), v) | (v, Bool(_)) => v,
                            (Compared(a), Compared(c)) => {
                                Compared(if b.op == Or { a || c } else { a && c })
                            }
                            (Compared(a), _) | (_, Compared(a)) if a == (b.op == Or) => {
                                Compared(a)
                            }
                            (Null, Null) => Null,
                            _ => unknown,
                        }
                    }
                    IsDistinctFrom | IsNotDistinctFrom if l == r && !l.is_volatile() => {
                        // A foldable conditional on both sides is expanded
                        // into different comparisons in each branch.
                        let pushed = match l.as_ref() {
                            Expr::Column(_) => matches!(
                                resolve(l),
                                Operand::Constant(_, Comparison::Conditional)
                                    | Operand::PrunedNull(Comparison::Conditional)
                            ),
                            v => {
                                !v.any_column_refs()
                                    && Self::pruning(v, schema, resolve).conditional()
                            }
                        };
                        if pushed {
                            unknown
                        } else {
                            Compared(b.op == IsNotDistinctFrom)
                        }
                    }
                    Eq | NotEq | Lt | LtEq | Gt | GtEq
                        if (l == r && !l.is_volatile() && resolve(l).non_null())
                            || (l != r && equal(l, r)) =>
                    {
                        Compared(matches!(b.op, Eq | LtEq | GtEq))
                    }
                    Eq | NotEq | IsDistinctFrom | IsNotDistinctFrom => {
                        match (
                            Self::pruning(l, schema, resolve),
                            Self::pruning(r, schema, resolve),
                        ) {
                            (Bool(x) | Compared(x), Bool(y) | Compared(y)) => Compared(
                                (x == y) == matches!(b.op, Eq | IsNotDistinctFrom),
                            ),
                            _ => unknown,
                        }
                    }
                    _ => unknown,
                }
            }
            Expr::InList(l)
                if !l.list.is_empty() && l.list.iter().all(|v| *v == l.list[0]) =>
            {
                let item = &l.list[0];
                if equal(&l.expr, item) {
                    Bool(!l.negated)
                } else if let (Bool(a) | Compared(a), Bool(b) | Compared(b)) =
                    (value(&l.expr), value(item))
                {
                    Compared((a == b) != l.negated)
                } else {
                    unknown
                }
            }
            Expr::Case(c) => {
                if c.expr.as_deref().is_some_and(|base| value(base).is_null()) {
                    return c.else_expr.as_deref().map_or(Null, value);
                }
                let mut uncertain = false;
                let mut compared = false;
                let mut selected = c.else_expr.as_deref();
                for (when, then) in &c.when_then_expr {
                    let test = match c.expr.as_deref() {
                        Some(base) if equal(base, when) => Compared(true),
                        Some(_) if !value(when).is_null() => unknown,
                        _ => value(when),
                    };
                    compared |= matches!(test, Compared(_));
                    match test {
                        Bool(false) | Compared(false) | Null | ConditionalNull => {
                            continue;
                        }
                        Bool(true) | Compared(true) => {
                            selected = Some(then);
                            break;
                        }
                        Other(_) | NonNull if value(then) != Null => {
                            return unknown;
                        }
                        Other(_) | NonNull => uncertain = true,
                    }
                }
                match selected.map_or(Null, value) {
                    v if uncertain && !v.is_null() => unknown,
                    v if compared => v.after_comparison(),
                    v => v,
                }
            }
            Expr::ScalarFunction(f) => match f.args.as_slice() {
                [cond, yes, no] if f.func.name() == "if" => match value(cond) {
                    Compared(b) => value(if b { yes } else { no }).after_comparison(),
                    Bool(true) => value(yes),
                    Bool(false) | Null | ConditionalNull => value(no),
                    _ if value(yes) == Null && value(no) == Null => Null,
                    Other(_) | NonNull => unknown,
                },
                [cond, yes, no] if f.func.inner().is::<NVL2Func>() => match value(yes) {
                    v if known(cond) => v,
                    Null | ConditionalNull if value(no).is_null() => Null,
                    _ => unknown,
                },
                [a, b] if f.func.inner().is::<NullIfFunc>() => {
                    // Direct columns and constant casts need the producer's
                    // nullability proof from operand(), not the schema alone.
                    let proven = match a {
                        Expr::Column(_) => false,
                        Expr::Cast(_) | Expr::TryCast(_) => a.any_column_refs(),
                        _ => true,
                    };
                    match (value(a), value(b)) {
                        (Null | ConditionalNull, _) => Null,
                        (v, Null | ConditionalNull) => v,
                        (Other(x), Other(y)) if proven && equal(x, y) => ConditionalNull,
                        _ if proven && equal(a, b) => ConditionalNull,
                        _ => unknown,
                    }
                }
                args if f.func.inner().is::<CoalesceFunc>()
                    || f.func.inner().is::<NVLFunc>() =>
                {
                    // A nullable first choice can still fall through.
                    // Keep the whole COALESCE for the nullability check.
                    match args.iter().map(value).find(|&v| !v.is_null()) {
                        Some(Other(v)) if !known(v) => unknown,
                        Some(v) => v,
                        None => Null,
                    }
                }
                args if strict(&f.func) && args.iter().any(|a| value(a).is_null()) => {
                    Null
                }
                _ => unknown,
            },
            _ => unknown,
        }
    }

    // A string cast can be nullable in Spark even when DataFusion uses
    // the input's nullability. TRY_CAST also makes narrowing nullable.
    fn preserves_non_null(
        expr: &Expr,
        to: &DataType,
        try_cast: bool,
        schema: &datafusion_common::DFSchema,
    ) -> Result<bool> {
        use crate::function::type_coercion::tightest_common_type;
        use datafusion_expr::ExprSchemable;
        // Spark uses INT for unsuffixed integer literals that fit.
        let t = match expr.as_literal() {
            Some(ScalarValue::Int64(Some(n))) if i32::try_from(*n).is_ok() => {
                DataType::Int32
            }
            _ => expr.get_type(schema)?,
        };
        if to.is_string() || (t == DataType::Boolean && &t == to) {
            return Ok(true);
        }
        if try_cast {
            return Ok(t.is_integer()
                && to.is_numeric()
                && tightest_common_type(&t, to, false).as_ref() == Some(to));
        }
        // date_format coerces its input to nanoseconds in DataFusion.
        // Spark keeps the same timestamp.
        Ok(match (&t, to) {
            (DataType::Timestamp(_, a), DataType::Timestamp(_, b)) => a == b,
            (DataType::Boolean, _) => to.is_integer(),
            (_, DataType::Boolean) => t.is_integer(),
            _ if t.is_integer() && to.is_decimal() => {
                tightest_common_type(&t, to, true).as_ref() == Some(to)
            }
            _ => {
                &t == to
                    || t.is_integer() && to.is_integer()
                    || t.is_numeric() && to.is_floating()
            }
        })
    }

    fn operand(
        &mut self,
        arg: &Expr,
        input: Option<&LogicalPlan>,
        config: &ConfigOptions,
        guarded: bool,
    ) -> Operand {
        use Operand::*;
        use datafusion::optimizer::simplify_expressions::ExprSimplifier;
        use datafusion_expr::{
            ExprSchemable, Operator,
            simplify::{ExprSimplifyResult, SimplifyContext},
        };
        use datafusion_functions::core::nullif::NullIfFunc;
        use datafusion_functions::core::{
            coalesce::CoalesceFunc, nvl::NVLFunc, nvl2::NVL2Func,
        };

        match arg {
            Expr::Literal(v, _) => {
                return if v.is_null() {
                    Null
                } else {
                    Constant(v.clone(), Comparison::NonNull)
                };
            }
            Expr::Alias(a) => return self.operand(&a.expr, input, config, guarded),
            Expr::Column(c) => return self.lookup(input, c, config),
            _ => {}
        }
        let mut context =
            SimplifyContext::builder().with_config_options(Arc::new(config.clone()));
        if let Some(plan) = input {
            context = context.with_schema(Arc::clone(plan.schema()));
        }
        let context = context.build();
        let is_null = |e: &Expr| e.as_literal().is_some_and(ScalarValue::is_null);
        // Apply only NULL propagation here. In particular, do not evaluate
        // TRY_CAST or simplify a conditional until this pass is complete.
        let propagate = |e: Expr| -> Result<Transformed<Expr>> {
            let null = match &e {
                Expr::Column(c) => matches!(self.lookup(input, c, config), Null),
                Expr::IsNull(arg) | Expr::IsNotNull(arg)
                    if !arg.nullable(context.schema())? =>
                {
                    return Ok(Transformed::yes(datafusion_expr::lit(matches!(
                        e,
                        Expr::IsNotNull(_)
                    ))));
                }
                // NVL2 expands to IF(test IS NOT NULL, yes, no). A non-nullable
                // test makes the condition constant before folding the branches.
                Expr::ScalarFunction(f)
                    if f.func.inner().is::<NVL2Func>()
                        && !f.args[0].nullable(context.schema())? =>
                {
                    let mut args = f.args.clone();
                    args[0] = datafusion_expr::lit(true);
                    return Ok(Transformed::yes(f.func.call(args)));
                }
                // Spark turns a comparison with a literal NULL into a
                // null check before it can eliminate self-comparisons.
                Expr::BinaryExpr(b)
                    if matches!(
                        b.op,
                        Operator::IsDistinctFrom | Operator::IsNotDistinctFrom
                    ) && (is_null(&b.left) || is_null(&b.right)) =>
                {
                    let other = if is_null(&b.left) { &b.right } else { &b.left };
                    let other = other.as_ref().clone();
                    return Ok(Transformed::yes(if b.op == Operator::IsDistinctFrom {
                        other.is_not_null()
                    } else {
                        other.is_null()
                    }));
                }
                Expr::Cast(c) => is_null(&c.expr),
                Expr::TryCast(c) => is_null(&c.expr),
                Expr::BinaryExpr(b) if b.op == Operator::StringConcat => {
                    let args = vec![b.left.as_ref().clone(), b.right.as_ref().clone()];
                    return Ok(Transformed::yes(
                        crate::function::string::concat().call(args),
                    ));
                }
                Expr::BinaryExpr(b) => {
                    b.op.returns_null_on_null() && (is_null(&b.left) || is_null(&b.right))
                }
                Expr::ScalarFunction(f) if f.args.iter().any(is_null) => {
                    // SparkNullability implements simplify for Spark functions.
                    // The native string functions lack that hook and strictness metadata.
                    let func = f.func.inner();
                    // CONCAT_WS ignores NULL values after the separator.
                    // Keep the separator even when no values remain.
                    let concat_ws = func
                        .is::<crate::function::string::concat_ws::SparkConcatWs>()
                        && !is_null(&f.args[0]);
                    if strict(&f.func) {
                        true
                    } else if func.is::<CoalesceFunc>()
                        || func.is::<NVLFunc>()
                        || concat_ws
                    {
                        let mut args = f.args.clone();
                        args.retain(|a| !is_null(a));
                        match args.len() {
                            0 => true,
                            1 if !concat_ws => {
                                return Ok(Transformed::yes(args.remove(0)));
                            }
                            _ => return Ok(Transformed::yes(f.func.call(args))),
                        }
                    } else {
                        matches!(f.func.simplify(f.args.clone(), &context), Ok(ExprSimplifyResult::Simplified(v)) if is_null(&v))
                    }
                }
                _ => false,
            };
            Ok(if null {
                Transformed::yes(datafusion_expr::lit(ScalarValue::try_new_null(
                    &e.get_type(context.schema())?,
                )?))
            } else {
                Transformed::no(e)
            })
        };
        let Ok(early) = arg.clone().transform_up(propagate) else {
            return Row;
        };
        if is_null(&early.data) {
            return Null;
        }
        // Spark can eliminate a self-comparison on a non-nullable
        // attribute. Follow its producer: DataFusion also marks a failing
        // string cast non-nullable. An inline expression can still run
        // before NULLIF unless a conditional defers its evaluation.
        let has_columns = early.data.any_column_refs();
        let non_nullable = |this: &mut Self, e: &Expr| {
            e.exists(|v| {
                Ok(!match v {
                    Expr::Alias(_) => true,
                    Expr::Column(c) => {
                        matches!(this.lookup(input, c, config), Input)
                    }
                    Expr::Cast(c) => {
                        let to = c.field.data_type();
                        Self::preserves_non_null(&c.expr, to, false, context.schema())?
                        || (has_columns && to == &DataType::Date32 && c.expr.as_literal().is_some_and(|v| {
                            v.cast_to(to).is_ok_and(|d| !d.is_null())
                        }))
                    }
                    Expr::TryCast(c) => Self::preserves_non_null(&c.expr, c.field.data_type(), true, context.schema())?,
                    Expr::BinaryExpr(b)
                        if matches!(b.op, Operator::Modulo | Operator::Divide) =>
                    {
                        false
                    }
                    Expr::ScalarFunction(f) => {
                        use datafusion_functions::string::{
                            btrim::BTrimFunc, ltrim::LtrimFunc, rtrim::RtrimFunc,
                        };
                        let func = f.func.inner();
                        inherits_nullability(&f.func)
                            || func.is::<crate::function::string::concat::SparkConcat>()
                            || func.is::<RandomFunc>()
                            // These functions can use nullable return fields
                            // even when every child is known to be non-null.
                            || func.is::<datafusion_functions::math::nans::IsNanFunc>()
                            || func.is::<datafusion_functions::datetime::to_char::ToCharFunc>()
                            || f.func.name() == "if"
                            // TRIM inherits nullability but Spark does not
                            // propagate trim(NULL) before constant folding.
                            || func.is::<BTrimFunc>()
                            || func.is::<LtrimFunc>()
                            || func.is::<RtrimFunc>()
                            // Spark DATE_TRUNC may return NULL for an invalid unit.
                            || (!func.is::<super::date_trunc::SparkDateTrunc>()
                                && !v.nullable(context.schema())?)
                    }
                    _ => !v.nullable(context.schema())?,
                })
            })
            .is_ok_and(|unsafe_input| !unsafe_input)
        };
        let comparable = |this: &mut Self, e: &Expr| match e {
            // The condition can read volatile or nullable inputs. Only
            // the possible results determine a projected value's nullability.
            Expr::Case(c) => {
                c.else_expr.as_ref().is_some_and(|v| non_nullable(this, v))
                    && c.when_then_expr.iter().all(|(_, v)| non_nullable(this, v))
            }
            Expr::ScalarFunction(f) if f.func.name() == "if" => {
                f.args.iter().skip(1).all(|v| non_nullable(this, v))
            }
            Expr::ScalarFunction(f)
                if f.func.inner().is::<CoalesceFunc>()
                    || f.func.inner().is::<NVLFunc>() =>
            {
                f.args.iter().any(|arg| non_nullable(this, arg))
            }
            _ => non_nullable(this, e),
        };
        if (has_columns || early.data.is_volatile()) && comparable(self, &early.data) {
            return Input;
        }
        // A cast or unary strict function preserves a NULL selected by
        // branch pruning, including when coercion wraps a projected column.
        let mut inner = &early.data;
        loop {
            match inner {
                Expr::Cast(c) => inner = &c.expr,
                Expr::TryCast(c) => inner = &c.expr,
                Expr::Column(c)
                    if let kind @ PrunedNull(_) = self.lookup(input, c, config) =>
                {
                    return kind;
                }
                Expr::ScalarFunction(f) if f.func.inner().is::<NullIfFunc>() => {
                    if is_null(&f.args[0]) {
                        return PrunedNull(Comparison::Nullable);
                    }
                    let a = &f.args[0];
                    if a == &f.args[1]
                        && (guarded || matches!(a, Expr::Column(_)))
                        && !a.is_volatile()
                    {
                        match self.operand(a, input, config, true) {
                            Input => return RowNull,
                            Constant(_, Comparison::NonNull) | PrunedNull(_) => {
                                return PrunedNull(Comparison::Nullable);
                            }
                            _ => {}
                        }
                    }
                    break;
                }
                Expr::ScalarFunction(f) if f.args.len() == 1 && strict(&f.func) => {
                    inner = &f.args[0]
                }
                _ => break,
            }
        }
        // A CASE whose *test* depends on the row needs a later pass
        // than one with a literal test and a column only in its arms.
        let row_test = matches!(inner, Expr::Case(c)
            if c.when_then_expr.iter().any(|(test,_)|test.any_column_refs()));
        let selected = Self::pruning(&early.data, context.schema(), &mut |v| {
            self.operand(v, input, config, true)
        });
        let pruned = selected.is_null();
        let comparison = match selected {
            v if v.conditional() => Comparison::Conditional,
            Pruned::Bool(_) | Pruned::Compared(_) | Pruned::NonNull => {
                Comparison::NonNull
            }
            Pruned::Other(v) if !has_columns => {
                if let Some(lit) = v.as_literal()
                    && !lit.is_null()
                    && early
                        .data
                        .get_type(context.schema())
                        .is_ok_and(|t| t == lit.data_type())
                {
                    // Float literals can lose decimal scale during parsing.
                    // Equal floats alone cannot prove Spark chose this arm.
                    let ambiguous = early.data.exists(|e| {
                        Ok(matches!(e, Expr::BinaryExpr(b) if b.left == b.right
                            && matches!(b.left.as_literal(), Some(ScalarValue::Float64(_)))))
                    }).unwrap_or(true);
                    if !ambiguous {
                        return Constant(lit.clone(), Comparison::NonNull);
                    }
                    Comparison::Nullable
                } else if comparable(self, v) {
                    Comparison::NonNull
                } else {
                    Comparison::Nullable
                }
            }
            _ => Comparison::Nullable,
        };
        let mut foldable = !early.data.is_volatile();
        let mut required = false;
        let Ok(expr) = early.data.transform_up(|e| {
            if let Expr::Column(c) = &e {
                match self.lookup(input, c, config) {
                    Constant(v, _) => {
                        return Ok(Transformed::yes(datafusion_expr::lit(v)));
                    }
                    kind @ (RowNull | PrunedNull(_)) => {
                        foldable &= matches!(kind, PrunedNull(_));
                        return Ok(Transformed::yes(datafusion_expr::lit(
                            ScalarValue::try_new_null(&e.get_type(context.schema())?)?,
                        )));
                    }
                    Required => {
                        required = true;
                        foldable = false;
                    }
                    _ => foldable = false,
                }
            }
            Ok(Transformed::no(e))
        }) else {
            return Row;
        };
        if required {
            return Required;
        }
        // A cast of a column can disappear with a null-safe comparison.
        // In a projection such as CAST('bad' AS INT) + id, Spark tries
        // the constant child first, unless a conditional defers it.
        if !guarded && !foldable && config.execution.enable_ansi_mode {
            use datafusion_common::tree_node::TreeNodeRecursion::{Continue, Jump, Stop};
            let check = expr.data.apply(|e| {
                if TimestampLiterals::conditional(e) {
                    return Ok(Jump);
                }
                if let Expr::Cast(c) = e
                    && !c.expr.any_column_refs()
                    && !c.expr.is_volatile()
                    && !ExprSimplifier::new(context.clone())
                        .simplify(e.clone())
                        .is_ok_and(|v| v.as_literal().is_some())
                {
                    return Ok(Stop);
                }
                Ok(Continue)
            });
            if matches!(check, Ok(Stop)) {
                return Required;
            }
        }
        if !foldable
            && !expr
                .data
                .exists(|e| {
                    Ok(matches!(e, Expr::Case(_) | Expr::TryCast(_)) || is_null(e))
                })
                .unwrap_or(false)
        {
            return Row;
        }
        if !foldable && guarded && row_test && !arg.is_volatile() {
            // DataFusion can fold a self-comparison based solely on field
            // nullability. Only use the result proved from its producer.
            return if pruned {
                PrunedNull(Comparison::Nullable)
            } else {
                Row
            };
        }
        let simplifier = ExprSimplifier::new(context);
        let Ok(folded) = simplifier.simplify(expr.data) else {
            return Row;
        };
        match folded {
            Expr::Literal(v, _) if v.is_null() && foldable && pruned => {
                PrunedNull(comparison)
            }
            Expr::Literal(v, _) if foldable => Constant(v, comparison),
            Expr::Literal(v, _) if v.is_null() => RowNull,
            Expr::Case(c)
                if c.when_then_expr.iter().all(|(_, v)| is_null(v))
                    && c.else_expr.as_deref().is_none_or(is_null) =>
            {
                RowNull
            }
            _ => Row,
        }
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
