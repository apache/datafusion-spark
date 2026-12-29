// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Decide which constant casts Spark still folds after an invalid input is
//! found. This pass runs only on the error path, before projection pruning.

use std::sync::Arc;

use datafusion::optimizer::{
    OptimizerConfig, OptimizerContext, OptimizerRule, eliminate_limit::EliminateLimit,
    simplify_expressions::ExprSimplifier, utils::NamePreserver,
};
use datafusion_common::{
    Result, ScalarValue,
    alias::AliasGenerator,
    tree_node::{Transformed, TreeNode},
};
use datafusion_expr::{
    Distinct, Expr, JoinType, LogicalPlan, lit,
    logical_plan::{EmptyRelation, FetchType, Projection},
    simplify::SimplifyContext,
};

// Spark defers failed folds in conditional branches. Boolean AND and OR
// still fold both operands.
pub(crate) fn conditional(e: &Expr) -> bool {
    matches!(e, Expr::Case(_))
        || matches!(e, Expr::ScalarFunction(f) if f.func.short_circuits() || f.func.name() == "if")
}

pub(crate) fn node_contains(
    plan: &LogicalPlan,
    predicate: fn(&Expr) -> bool,
) -> Result<bool> {
    use datafusion_common::tree_node::TreeNodeRecursion::{Continue, Stop};
    Ok(plan.apply_expressions(|expr| {
        Ok(if expr.exists(|e| Ok(predicate(e)))? {
            Stop
        } else {
            Continue
        })
    })? == Stop)
}

// Spark removes a LIMIT that cannot discard any rows before pushing
// filters through UNION. DataFusion's max_rows() does not inspect table
// functions. For integer range(), use the bounds without reading a batch.
pub(crate) fn max_rows(plan: &LogicalPlan) -> Option<usize> {
    use datafusion::functions_table::generate_series::{
        GenerateSeriesTable, GenericSeriesState,
    };
    match plan {
        LogicalPlan::Distinct(Distinct::All(p)) => max_rows(p),
        LogicalPlan::Window(w) => max_rows(&w.input),
        // A grand total can produce a row even on empty input. Multiple
        // grouping sets can also produce more groups than input rows.
        LogicalPlan::Aggregate(a) => match a.group_expr.as_slice() {
            [] => Some(1),
            [Expr::GroupingSet(_)] => None,
            _ => max_rows(&a.input),
        },
        LogicalPlan::Join(j) => match j.join_type {
            JoinType::LeftAnti | JoinType::LeftSemi | JoinType::LeftMark => {
                max_rows(&j.left)
            }
            JoinType::RightAnti | JoinType::RightSemi | JoinType::RightMark => {
                max_rows(&j.right)
            }
            kind => {
                let (l, r) = (max_rows(&j.left)?, max_rows(&j.right)?);
                let floor = match kind {
                    JoinType::Left => l,
                    JoinType::Right => r,
                    JoinType::Full => l.checked_add(r)?,
                    _ => 0,
                };
                Some(floor.max(l.checked_mul(r)?))
            }
        },
        LogicalPlan::Projection(p) => max_rows(&p.input),
        LogicalPlan::SubqueryAlias(a) => max_rows(&a.input),
        LogicalPlan::Filter(f)
            if matches!(
                f.predicate.as_literal(),
                Some(ScalarValue::Boolean(Some(false)))
            ) =>
        {
            Some(0)
        }
        LogicalPlan::Filter(f) => max_rows(&f.input),
        LogicalPlan::Sort(s) => max_rows(&s.input),
        LogicalPlan::Union(u) => u
            .inputs
            .iter()
            .try_fold(0usize, |sum, p| sum.checked_add(max_rows(p)?)),
        LogicalPlan::TableScan(s) if s.fetch.is_none() => {
            let provider = datafusion::datasource::source_as_provider(&s.source).ok()?;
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

// Spark's ConvertToLocalRelation evaluates projections and filters over
// VALUES before NullPropagation. Leave their casts in execution order.
pub(crate) fn is_local(mut plan: &LogicalPlan) -> bool {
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

// Table function scans with different arguments (e.g. range(0) and
// range(1)) can compare equal. If both SELECT lists become the same
// literal, simplification can merge two independent EXISTS predicates.
pub(crate) fn exists_value(aliases: &AliasGenerator) -> Expr {
    lit(1).alias(aliases.next("__exists"))
}

// Projection and alias nodes preserve row count. We can also skip
// DISTINCT if all that matters is whether there are any rows.
fn projected_input(mut input: &Arc<LogicalPlan>, distinct: bool) -> &Arc<LogicalPlan> {
    loop {
        input = match input.as_ref() {
            LogicalPlan::Projection(p) => &p.input,
            LogicalPlan::SubqueryAlias(a) => &a.input,
            LogicalPlan::Distinct(Distinct::All(p)) if distinct => p,
            _ => return input,
        };
    }
}

// Stop at operators that can read projected values, including filters and
// sorts. An OFFSET can also make the number of distinct keys observable.
fn exists_input(
    plan: &mut Arc<LogicalPlan>,
    distinct: bool,
    aliases: &AliasGenerator,
) -> Result<bool> {
    let input = projected_input(plan, distinct);
    let next = match input.as_ref() {
        LogicalPlan::Limit(l) => {
            // LIMIT 1 can collapse a grouping-only aggregate to a projection.
            // An OFFSET or a larger limit keeps the grouping.
            let distinct = distinct
                && l.skip.is_none()
                && matches!(l.get_fetch_type()?, FetchType::Literal(Some(0 | 1)));
            let mut limit = l.clone();
            if !exists_input(&mut limit.input, distinct, aliases)? {
                return Ok(false);
            }
            LogicalPlan::Limit(limit)
        }
        LogicalPlan::Union(u) => {
            // All branches must keep the same width. A local branch may
            // still require its original values, so change them together.
            let mut inputs = u.inputs.clone();
            for branch in &mut inputs {
                if !exists_input(branch, false, aliases)? {
                    return Ok(false);
                }
            }
            LogicalPlan::Union(datafusion_expr::Union::try_new(inputs)?)
        }
        _ if Arc::ptr_eq(input, plan) || is_local(input) => return Ok(false),
        _ => {
            let value = exists_value(aliases);
            LogicalPlan::Projection(Projection::try_new(vec![value], Arc::clone(input))?)
        }
    };
    *plan = Arc::new(next);
    Ok(true)
}

// Spark inlines a bare SELECT without FROM into the conditional.
// Even a LIMIT 1 makes it a separate plan with its own folds.
fn independent_subquery(e: &Expr) -> bool {
    let Expr::ScalarSubquery(s) = e else {
        return false;
    };
    let input = projected_input(&s.subquery, false);
    !matches!(input.as_ref(), LogicalPlan::EmptyRelation(e) if e.produce_one_row)
}

fn prune_subqueries(
    node: LogicalPlan,
    context: &OptimizerContext,
) -> Result<Transformed<LogicalPlan>> {
    if !node_contains(&node, |e| {
        matches!(e, Expr::Exists(_) | Expr::ScalarSubquery(_))
    })? {
        return Ok(Transformed::no(node));
    }
    let names = NamePreserver::new(&node);
    let schema = datafusion_expr::utils::merge_schema(&node.inputs());
    let info = SimplifyContext::builder()
        .with_config_options(context.options())
        .with_schema(Arc::new(schema))
        .build();
    let simplifier = ExprSimplifier::new(info);
    node.map_expressions(|expr| {
        let name = names.save(&expr);
        expr.transform_down(|mut e| {
            if let Expr::Exists(exists) = &mut e {
                let changed = exists_input(
                    &mut exists.subquery.subquery,
                    true,
                    context.alias_generator(),
                )?;
                return Ok(Transformed::new_transformed(e, changed));
            }
            if conditional(&e)
                && e.contains_scalar_subquery()
                && !e.exists(|v| Ok(independent_subquery(v)))?
                && let Ok(simpler) = simplifier.simplify(e.clone())
                && !simpler.contains_scalar_subquery()
            {
                return Ok(Transformed::yes(simpler));
            }
            Ok(Transformed::no(e))
        })
        .map(|v| v.update_data(|e| name.restore(e)))
    })
}

// Inspect a parent LIMIT before rewriting its children. Spark drops a
// redundant limit before it replaces LIMIT 0 with an empty relation.
pub(crate) fn prune(
    plan: LogicalPlan,
    context: &OptimizerContext,
) -> Result<LogicalPlan> {
    plan.transform_down_with_subqueries(|mut node| {
        if let LogicalPlan::Limit(l) = &node
            && matches!(l.get_fetch_type()?, FetchType::Literal(Some(0)))
            && l.skip.is_none()
            && max_rows(&l.input) == Some(0)
        {
            // A nested LIMIT with an explicit OFFSET is pushed below that
            // offset. Its outer projection still participates in folding.
            let input = projected_input(&l.input, false).as_ref();
            if matches!(input, LogicalPlan::Limit(inner) if inner.skip.is_some()) {
                return Ok(Transformed::new(
                    l.input.as_ref().clone(),
                    true,
                    datafusion_common::tree_node::TreeNodeRecursion::Jump,
                ));
            }
            return Ok(Transformed::yes(l.input.as_ref().clone()));
        }
        // Only a literal false join condition is unreachable at this
        // stage. Folding 1 = 2 here would suppress a required cast error.
        if let LogicalPlan::Join(j) = &mut node
            && matches!(
                j.filter.as_ref().and_then(Expr::as_literal),
                Some(ScalarValue::Boolean(Some(false)))
            )
        {
            let empty = |schema| {
                LogicalPlan::EmptyRelation(EmptyRelation {
                    schema,
                    produce_one_row: false,
                })
            };
            let input = match j.join_type {
                JoinType::Left
                | JoinType::LeftSemi
                | JoinType::LeftAnti
                | JoinType::LeftMark => &mut j.right,
                JoinType::Right
                | JoinType::RightSemi
                | JoinType::RightAnti
                | JoinType::RightMark => &mut j.left,
                JoinType::Inner => {
                    return Ok(Transformed::yes(empty(Arc::clone(&j.schema))));
                }
                JoinType::Full => return Ok(Transformed::no(node)),
            };
            *input = Arc::new(empty(Arc::clone(input.schema())));
            return Ok(Transformed::yes(node));
        }
        EliminateLimit::new()
            .rewrite(node, context)?
            .transform_parent(|n| prune_subqueries(n, context))
    })
    .map(|p| p.data)
}
