// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Queries: `WITH`, set operations, `SELECT`, `ORDER BY`, `LIMIT` and pipe
//! operators.
//!
//! The `SELECT` planning follows the structure of DataFusion's
//! `select_to_plan`: plan the projection against the `FROM` clause, find the
//! aggregate and window functions, add `Aggregate` and `Window` nodes, then
//! rewrite the projection, `HAVING`, `QUALIFY` and `ORDER BY` to refer to
//! their outputs.

use std::sync::Arc;

use arrow::datatypes::DataType;
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_common::{
    Column, DFSchema, Result, ScalarValue, TableReference, not_impl_err, plan_err,
};
use datafusion_expr::expr::GroupingSet;
use datafusion_expr::logical_plan::builder::LogicalPlanBuilderOptions;
use datafusion_expr::planner::ContextProvider;
use datafusion_expr::utils::{
    expr_as_column_expr, find_aggregate_exprs, find_window_exprs,
};
use datafusion_expr::{
    Expr, LogicalPlan, LogicalPlanBuilder, Partitioning, Sort, SortExpr, lit,
};

use super::expr::{as_cast, sort_expr};
use super::using::{end_key_scope, project_visible, visible_fields};
use super::utils::{
    check_columns_satisfy_exprs, column_expr, rebase_expr, resolve_columns,
    resolve_select_output, select_item_ref, unalias,
};
use super::{PlannerContext, SparkSqlPlanner, normalize_name};
use crate::ast::{
    self, GroupBy, GroupByItem, GroupByModifier, GroupingSetsElement, Limit, Literal,
    NamedWindow, OrderByExpr, PipeOperator, Query, Select, SelectItem, SetExpr,
    SetOperator, SetQuantifier, Wildcard,
};

/// The clauses of a query that apply to its body.
struct Organization<'q> {
    order_by: &'q [OrderByExpr],
    distribute_by: &'q [ast::Expr],
    cluster_by: bool,
    windows: &'q [NamedWindow],
}

impl<'q> Organization<'q> {
    fn of(query: &'q Query) -> Self {
        Self {
            order_by: &query.order_by,
            distribute_by: &query.distribute_by,
            cluster_by: query.cluster_by,
            windows: &query.windows,
        }
    }

    fn none() -> Organization<'static> {
        Organization {
            order_by: &[],
            distribute_by: &[],
            cluster_by: false,
            windows: &[],
        }
    }
}

impl<S: ContextProvider> SparkSqlPlanner<'_, S> {
    pub(crate) fn plan_query(
        &self,
        query: &Query,
        outer: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        let mut ctx = outer.clone();
        if let Some(with) = &query.with {
            for cte in &with.ctes {
                let mut cte_ctx = ctx.for_derived();
                if with.recursive {
                    cte_ctx.ctes.insert(normalize_name(&cte.name), None);
                }
                let plan = self.plan_query(&cte.query, &mut cte_ctx)?;
                let plan = if cte.columns.is_empty() {
                    plan
                } else {
                    let alias = ast::TableAlias {
                        name: None,
                        columns: cte.columns.clone(),
                    };
                    self.apply_table_alias(plan, Some(&alias))?
                };
                ctx.ctes
                    .insert(normalize_name(&cte.name), Some(Arc::new(plan)));
            }
        }
        let organization = Organization::of(query);
        let plan = match &query.body {
            SetExpr::Select(select) => {
                self.plan_select(select, &organization, &mut ctx)?
            }
            body => {
                if !query.windows.is_empty() {
                    return not_impl_err!(
                        "A WINDOW clause after a set operation is not supported"
                    );
                }
                let plan = self.plan_set_expr(body, &mut ctx)?;
                let sorts = self.plan_output_order_by(
                    &plan,
                    query.order_by.as_slice(),
                    &mut ctx,
                )?;
                let plan = self.distribute(plan, &organization, &mut ctx)?;
                sort(plan, sorts)
            }
        };
        let plan =
            self.plan_limit(plan, query.limit.as_ref(), query.offset.as_ref(), &mut ctx)?;
        let plan = query
            .pipe_operators
            .iter()
            .try_fold(plan, |plan, operator| {
                self.plan_pipe_operator(plan, operator, &mut ctx)
            })?;
        end_key_scope(project_visible(plan)?)
    }

    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    pub(crate) fn plan_set_expr(
        &self,
        body: &SetExpr,
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        match body {
            SetExpr::Select(select) => {
                self.plan_select(select, &Organization::none(), ctx)
            }
            SetExpr::Query(query) => self.plan_query(query, ctx),
            SetExpr::SetOperation {
                op,
                quantifier,
                left,
                right,
            } => {
                let left = self.plan_set_expr(left, ctx)?;
                let right = self.plan_set_expr(right, ctx)?;
                set_operation(left, *op, *quantifier, right)
            }
            SetExpr::Values(values) => self.plan_values(values, ctx),
            SetExpr::Table(name) => self.plan_table_name(name, ctx),
            SetExpr::Extension(node) => {
                let planned = self
                    .with_extension_context(ctx, |ext, p| ext.plan_query_body(node, p))?;
                planned.ok_or_else(|| {
                    datafusion_common::plan_datafusion_err!(
                        "No planner extension can plan the query {node}"
                    )
                })
            }
        }
    }

    fn plan_select(
        &self,
        select: &Select,
        organization: &Organization<'_>,
        outer: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        if !select.hints.is_empty() {
            log::debug!("Ignoring query hints: {:?}", select.hints);
        }
        let mut ctx = outer.clone();
        ctx.aliases.clear();
        ctx.select_output.clear();
        ctx.windows.clear();
        for window in select.windows.iter().chain(organization.windows) {
            ctx.windows
                .insert(window.name.value.to_lowercase(), window.spec.clone());
        }

        // FROM, LATERAL VIEW, WHERE
        let mut plan = self.plan_from(&select.from, &mut ctx)?;
        for view in &select.lateral_views {
            plan = self.plan_lateral_view(plan, view, &mut ctx)?;
        }
        if let Some(selection) = &select.selection {
            let predicate = self.plan_expr(selection, plan.schema(), &mut ctx)?;
            if !find_aggregate_exprs(std::iter::once(&predicate)).is_empty() {
                return plan_err!(
                    "Aggregate functions are not allowed in WHERE; use HAVING"
                );
            }
            if !find_window_exprs(std::iter::once(&predicate)).is_empty() {
                return plan_err!(
                    "Window functions are not allowed in WHERE; use QUALIFY"
                );
            }
            plan = LogicalPlanBuilder::from(plan).filter(predicate)?.build()?;
        }
        let base = plan;
        let base_schema = Arc::clone(base.schema());

        // The select list
        let wildcard = [SelectItem::Wildcard(Wildcard {
            qualifier: None,
            except: vec![],
        })];
        let items = if select.projection.is_empty() {
            &wildcard[..]
        } else {
            &select.projection[..]
        };
        let select_exprs = self.plan_select_items(items, &base, &mut ctx)?;

        // GROUP BY, HAVING, QUALIFY and ORDER BY may refer to select aliases.
        for expr in &select_exprs {
            if let Expr::Alias(alias) = expr {
                ctx.aliases
                    .entry(alias.name.to_lowercase())
                    .or_insert_with(|| (*alias.expr).clone());
            }
        }
        let group_by = match &select.group_by {
            None => vec![],
            Some(GroupBy::All) => select_exprs
                .iter()
                .map(unalias)
                .filter(|e| find_aggregate_exprs(std::iter::once(*e)).is_empty())
                .cloned()
                .collect(),
            Some(GroupBy::Items { items, modifier }) => self.plan_group_by(
                items,
                *modifier,
                &select_exprs,
                &base_schema,
                &mut ctx,
            )?,
        };
        let having = select
            .having
            .as_ref()
            .map(|h| self.plan_expr(h, &base_schema, &mut ctx))
            .transpose()?;
        let qualify = select
            .qualify
            .as_ref()
            .map(|q| self.plan_expr(q, &base_schema, &mut ctx))
            .transpose()?;
        // These see the output of the `SELECT` first, then its input.
        ctx.select_output = select_exprs.clone();
        let mut order_by =
            self.plan_select_order_by(organization.order_by, &base_schema, &mut ctx)?;
        let distribute_by =
            self.plan_distribute_by(organization, &base_schema, &mut ctx)?;
        ctx.select_output.clear();
        // `CLUSTER BY x` is `DISTRIBUTE BY x SORT BY x`.
        if organization.cluster_by
            && let Some(exprs) = &distribute_by
        {
            order_by.extend(exprs.iter().map(|e| SortExpr::new(e.clone(), true, true)));
        }

        // Aggregation
        let mut aggr_exprs = find_aggregate_exprs(
            select_exprs
                .iter()
                .chain(having.iter())
                .chain(qualify.iter())
                .chain(order_by.iter().map(|s| &s.expr)),
        );
        aggr_exprs.dedup();
        let (plan, mut select_exprs, having, qualify, mut order_by) =
            if !group_by.is_empty() || !aggr_exprs.is_empty() {
                self.aggregate(
                    &base,
                    select_exprs,
                    having,
                    qualify,
                    order_by,
                    group_by,
                    aggr_exprs,
                )?
            } else if having.is_some() {
                return plan_err!("HAVING requires GROUP BY or an aggregate function");
            } else {
                (base, select_exprs, None, qualify, order_by)
            };
        let plan = match having {
            Some(having) => LogicalPlanBuilder::from(plan).having(having)?.build()?,
            None => plan,
        };

        // Window functions
        let window_exprs = find_window_exprs(
            select_exprs
                .iter()
                .chain(qualify.iter())
                .chain(order_by.iter().map(|s| &s.expr)),
        );
        let (plan, qualify) = if window_exprs.is_empty() {
            (plan, qualify)
        } else {
            let plan = LogicalPlanBuilder::window_plan(plan, window_exprs.clone())?;
            select_exprs = select_exprs
                .iter()
                .map(|e| rebase_expr(e, &window_exprs, &plan))
                .collect::<Result<_>>()?;
            order_by = order_by
                .into_iter()
                .map(|s| Ok(s.with_expr(rebase_expr(&s.expr, &window_exprs, &plan)?)))
                .collect::<Result<_>>()?;
            let qualify = qualify
                .map(|q| rebase_expr(&q, &window_exprs, &plan))
                .transpose()?;
            (plan, qualify)
        };
        let plan = match qualify {
            Some(qualify) => {
                if window_exprs.is_empty() {
                    return plan_err!(
                        "QUALIFY requires a window function in the SELECT list or QUALIFY"
                    );
                }
                LogicalPlanBuilder::from(plan).filter(qualify)?.build()?
            }
            None => plan,
        };

        // Projection, DISTINCT, DISTRIBUTE BY, ORDER BY
        let mut distribute_by = distribute_by
            .map(|exprs| {
                exprs
                    .into_iter()
                    .map(|e| resolve_select_output(e, &select_exprs))
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        let mut order_by = order_by
            .into_iter()
            .map(|s| {
                let expr = resolve_select_output(s.expr.clone(), &select_exprs)?;
                Ok(s.with_expr(expr))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut projected = LogicalPlanBuilder::from(plan.clone())
            .project(select_exprs.clone())?
            .build()?;
        let output: Vec<Expr> = projected
            .schema()
            .iter()
            .map(|(q, f)| column_expr(q, f))
            .collect();
        // Columns of the input that are not selected are added for the sort,
        // under names that cannot clash with the output.
        let mut missing: Vec<Column> = distribute_by
            .iter()
            .flatten()
            .chain(order_by.iter().map(|s| &s.expr))
            .flat_map(Expr::column_refs)
            .filter(|c| !projected.schema().has_column(c))
            .cloned()
            .collect();
        missing.sort();
        missing.dedup();
        if !missing.is_empty() {
            if select.distinct {
                return plan_err!(
                    "For SELECT DISTINCT, ORDER BY expressions must appear in the select list: {}",
                    missing[0]
                );
            }
            let name = |i: usize| format!("__sort_{i}");
            let added = missing
                .iter()
                .enumerate()
                .map(|(i, c)| Expr::Column(c.clone()).alias(name(i)));
            projected = LogicalPlanBuilder::from(plan)
                .project(select_exprs.into_iter().chain(added))?
                .build()?;
            let use_added = |expr: Expr| {
                expr.transform(|e| {
                    let index = match &e {
                        Expr::Column(c) => missing.iter().position(|m| m == c),
                        _ => None,
                    };
                    Ok(match index {
                        Some(i) => {
                            Transformed::yes(Expr::Column(Column::from_name(name(i))))
                        }
                        None => Transformed::no(e),
                    })
                })
                .data()
            };
            for expr in distribute_by.iter_mut().flatten() {
                *expr = use_added(std::mem::take(expr))?;
            }
            for sort in &mut order_by {
                sort.expr = use_added(std::mem::take(&mut sort.expr))?;
            }
        }
        let mut builder = LogicalPlanBuilder::from(projected);
        if select.distinct {
            builder = builder.distinct()?;
        }
        if let Some(exprs) = distribute_by {
            builder = builder.repartition(Partitioning::DistributeBy(exprs))?;
        }
        let mut plan = sort(builder.build()?, order_by);
        if !missing.is_empty() {
            plan = LogicalPlanBuilder::from(plan).project(output)?.build()?;
        }
        end_key_scope(plan)
    }

    /// Plans the select list against `plan`, expanding wildcards.
    pub(crate) fn plan_select_items(
        &self,
        items: &[SelectItem],
        plan: &LogicalPlan,
        ctx: &mut PlannerContext,
    ) -> Result<Vec<Expr>> {
        let schema = plan.schema();
        let mut exprs = vec![];
        for item in items {
            match item {
                SelectItem::Expr { expr, alias } => {
                    let planned = self.plan_expr(expr, schema, ctx)?;
                    exprs.push(match (alias, &planned) {
                        (Some(alias), _) => planned.alias(alias.value.clone()),
                        (None, Expr::Column(_) | Expr::Alias(_)) => planned,
                        (None, _) => planned.alias(column_name(expr)),
                    });
                }
                SelectItem::MultiAlias { expr, .. } => {
                    return not_impl_err!(
                        "Generators with several aliases, such as {expr} AS (...), are not supported"
                    );
                }
                SelectItem::Wildcard(wildcard) => {
                    let mut columns: Vec<Expr> = self
                        .wildcard_fields(wildcard.qualifier.as_ref(), schema)?
                        .into_iter()
                        .map(|(q, f)| column_expr(q, f))
                        .collect();
                    for name in &wildcard.except {
                        let reference = match name.0.as_slice() {
                            [single] => ast::Expr::Identifier(single.clone()),
                            parts => ast::Expr::CompoundIdentifier(parts.to_vec()),
                        };
                        let excluded = self.plan_expr(&reference, schema, ctx)?;
                        if !matches!(excluded, Expr::Column(_)) {
                            return not_impl_err!(
                                "EXCEPT of a nested field such as {name} is not supported"
                            );
                        }
                        let before = columns.len();
                        columns.retain(|c| c != &excluded);
                        if columns.len() == before {
                            return plan_err!(
                                "EXCEPT column {name} is not in the select list"
                            );
                        }
                    }
                    exprs.extend(columns);
                }
            }
        }
        Ok(exprs)
    }

    fn plan_group_by(
        &self,
        items: &[GroupByItem],
        modifier: Option<GroupByModifier>,
        select_exprs: &[Expr],
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Vec<Expr>> {
        let mut plain = vec![];
        let mut sets_per_item: Vec<Vec<Vec<Expr>>> = vec![];
        let mut analytic = false;
        for item in items {
            match item {
                GroupByItem::Expr(expr) => {
                    let expr =
                        self.plan_group_by_expr(expr, select_exprs, schema, ctx)?;
                    sets_per_item.push(vec![vec![expr.clone()]]);
                    plain.push(expr);
                }
                other => {
                    analytic = true;
                    sets_per_item.push(self.grouping_sets_of(
                        other,
                        select_exprs,
                        schema,
                        ctx,
                    )?);
                }
            }
        }
        if let Some(modifier) = modifier {
            if analytic {
                return plan_err!(
                    "WITH ROLLUP and WITH CUBE cannot be combined with ROLLUP, CUBE or GROUPING SETS"
                );
            }
            return Ok(vec![Expr::GroupingSet(match modifier {
                GroupByModifier::Rollup => GroupingSet::Rollup(plain),
                GroupByModifier::Cube => GroupingSet::Cube(plain),
            })]);
        }
        if !analytic {
            return Ok(plain);
        }
        // Each grouping set is one choice from every item.
        let mut sets: Vec<Vec<Expr>> = vec![vec![]];
        for item_sets in sets_per_item {
            check_grouping_sets(sets.len().saturating_mul(item_sets.len()))?;
            sets = sets
                .iter()
                .flat_map(|prefix| {
                    item_sets.iter().map(move |set| {
                        let mut combined = prefix.clone();
                        for e in set {
                            if !combined.contains(e) {
                                combined.push(e.clone());
                            }
                        }
                        combined
                    })
                })
                .collect();
        }
        Ok(vec![Expr::GroupingSet(GroupingSet::GroupingSets(sets))])
    }

    /// The grouping sets that `ROLLUP`, `CUBE` or `GROUPING SETS` expands to.
    fn grouping_sets_of(
        &self,
        item: &GroupByItem,
        select_exprs: &[Expr],
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Vec<Vec<Expr>>> {
        let plan_set = |set: &Vec<ast::Expr>, ctx: &mut PlannerContext| {
            set.iter()
                .map(|e| self.plan_group_by_expr(e, select_exprs, schema, ctx))
                .collect::<Result<Vec<_>>>()
        };
        Ok(match item {
            GroupByItem::Expr(expr) => {
                vec![vec![self.plan_group_by_expr(
                    expr,
                    select_exprs,
                    schema,
                    ctx,
                )?]]
            }
            GroupByItem::Rollup(sets) => {
                let sets = sets
                    .iter()
                    .map(|s| plan_set(s, ctx))
                    .collect::<Result<Vec<_>>>()?;
                // Every prefix is a grouping set, so check before copying them.
                check_grouping_sets(sets.len().saturating_add(1))?;
                (0..=sets.len()).rev().map(|n| sets[..n].concat()).collect()
            }
            GroupByItem::Cube(sets) => {
                let sets = sets
                    .iter()
                    .map(|s| plan_set(s, ctx))
                    .collect::<Result<Vec<_>>>()?;
                let n = sets.len();
                check_grouping_sets(1usize.checked_shl(n as u32).unwrap_or(usize::MAX))?;
                (0..1usize << n)
                    .rev()
                    .map(|mask| {
                        (0..n)
                            .filter(|i| mask & (1 << (n - 1 - i)) != 0)
                            .flat_map(|i| sets[i].clone())
                            .collect()
                    })
                    .collect()
            }
            GroupByItem::GroupingSets(elements) => {
                let mut result = vec![];
                for element in elements {
                    match element {
                        GroupingSetsElement::Set(set) => result.push(plan_set(set, ctx)?),
                        GroupingSetsElement::Nested(item) => result.extend(
                            self.grouping_sets_of(item, select_exprs, schema, ctx)?,
                        ),
                    }
                    check_grouping_sets(result.len())?;
                }
                result
            }
        })
    }

    /// A `GROUP BY` expression: an ordinal into the select list, a select
    /// alias, or an expression over the input.
    fn plan_group_by_expr(
        &self,
        expr: &ast::Expr,
        select_exprs: &[Expr],
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        if let Some(position) = ordinal(expr) {
            let selected = select_item_at(select_exprs, position, "GROUP BY")?;
            if !find_aggregate_exprs(std::iter::once(selected)).is_empty() {
                return plan_err!(
                    "GROUP BY position {position} refers to an aggregate function"
                );
            }
            return Ok(selected.clone());
        }
        let planned = self.plan_expr(expr, schema, ctx)?;
        if !find_window_exprs(std::iter::once(&planned)).is_empty() {
            return plan_err!("Window functions are not allowed in GROUP BY");
        }
        Ok(planned)
    }

    /// `ORDER BY` items for a `SELECT`: ordinals and unqualified names refer to
    /// the select list, which takes precedence over input columns.
    fn plan_select_order_by(
        &self,
        items: &[OrderByExpr],
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Vec<SortExpr>> {
        items
            .iter()
            .map(|item| {
                if let Some(position) = ordinal(&item.expr) {
                    select_item_at(&ctx.select_output, position, "ORDER BY")?;
                    let selected = select_item_ref(&ctx.select_output, position - 1);
                    return Ok(sort_expr(selected, item));
                }
                let expr = self.plan_expr(&item.expr, schema, ctx)?;
                Ok(sort_expr(expr, item))
            })
            .collect()
    }

    /// `ORDER BY` items for the output of a set operation or other query
    /// body, where ordinals refer to output columns.
    fn plan_output_order_by(
        &self,
        plan: &LogicalPlan,
        items: &[OrderByExpr],
        ctx: &mut PlannerContext,
    ) -> Result<Vec<SortExpr>> {
        let schema = plan.schema();
        let columns = visible_fields(schema);
        items
            .iter()
            .map(|item| {
                if let Some(position) = ordinal(&item.expr) {
                    if position == 0 || position > columns.len() {
                        return plan_err!(
                            "ORDER BY position {position} is not in the select list (valid positions are 1 to {})",
                            columns.len()
                        );
                    }
                    let (q, f) = columns[position - 1];
                    return Ok(sort_expr(column_expr(q, f), item));
                }
                Ok(sort_expr(self.plan_expr(&item.expr, schema, ctx)?, item))
            })
            .collect()
    }

    fn plan_distribute_by(
        &self,
        organization: &Organization<'_>,
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Option<Vec<Expr>>> {
        if organization.distribute_by.is_empty() {
            return Ok(None);
        }
        let exprs = organization
            .distribute_by
            .iter()
            .map(|e| self.plan_expr(e, schema, ctx))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(exprs))
    }

    /// `DISTRIBUTE BY` or `CLUSTER BY` on the output of a query body.
    fn distribute(
        &self,
        plan: LogicalPlan,
        organization: &Organization<'_>,
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        let schema = Arc::clone(plan.schema());
        match self.plan_distribute_by(organization, &schema, ctx)? {
            Some(exprs) => LogicalPlanBuilder::from(plan)
                .repartition(Partitioning::DistributeBy(exprs))?
                .build(),
            None => Ok(plan),
        }
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn aggregate(
        &self,
        input: &LogicalPlan,
        select_exprs: Vec<Expr>,
        having: Option<Expr>,
        qualify: Option<Expr>,
        order_by: Vec<SortExpr>,
        group_by: Vec<Expr>,
        aggr_exprs: Vec<Expr>,
    ) -> Result<(
        LogicalPlan,
        Vec<Expr>,
        Option<Expr>,
        Option<Expr>,
        Vec<SortExpr>,
    )> {
        let options =
            LogicalPlanBuilderOptions::new().with_add_implicit_group_by_exprs(true);
        let plan = LogicalPlanBuilder::from(input.clone())
            .with_options(options)
            .aggregate(group_by, aggr_exprs.clone())?
            .build()?;
        let LogicalPlan::Aggregate(aggregate) = &plan else {
            return datafusion_common::internal_err!("Expected an aggregate plan");
        };
        let mut projection_exprs = vec![];
        for expr in &aggregate.group_expr {
            match expr {
                Expr::GroupingSet(
                    GroupingSet::Rollup(exprs) | GroupingSet::Cube(exprs),
                ) => projection_exprs.extend(exprs.iter().cloned()),
                Expr::GroupingSet(GroupingSet::GroupingSets(lists)) => {
                    for e in lists.iter().flatten() {
                        if !projection_exprs.contains(e) {
                            projection_exprs.push(e.clone());
                        }
                    }
                }
                _ => projection_exprs.push(expr.clone()),
            }
        }
        projection_exprs.extend(aggr_exprs);
        let projection_exprs = projection_exprs
            .iter()
            .map(|e| resolve_columns(e, input))
            .collect::<Result<Vec<_>>>()?;
        let columns = projection_exprs
            .iter()
            .map(|e| expr_as_column_expr(e, input))
            .collect::<Result<Vec<_>>>()?;

        let select_exprs = select_exprs
            .iter()
            .map(|e| rebase_expr(e, &projection_exprs, input))
            .collect::<Result<Vec<_>>>()?;
        check_columns_satisfy_exprs(&columns, &select_exprs, "SELECT")?;
        let rebase_one = |e: Option<Expr>, clause: &str| -> Result<Option<Expr>> {
            e.map(|e| {
                let e = rebase_expr(&e, &projection_exprs, input)?;
                check_columns_satisfy_exprs(&columns, std::slice::from_ref(&e), clause)?;
                Ok(e)
            })
            .transpose()
        };
        let having = rebase_one(having, "HAVING")?;
        let qualify = rebase_one(qualify, "QUALIFY")?;
        let mut valid = columns.clone();
        valid.extend(select_exprs.iter().filter_map(|e| match e {
            Expr::Alias(alias) => {
                Some(Expr::Column(Column::new_unqualified(alias.name.clone())))
            }
            _ => None,
        }));
        let order_by = order_by
            .into_iter()
            .map(|s| {
                let e = rebase_expr(&s.expr, &projection_exprs, input)?;
                check_columns_satisfy_exprs(
                    &valid,
                    std::slice::from_ref(&e),
                    "ORDER BY",
                )?;
                Ok(s.with_expr(e))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((plan, select_exprs, having, qualify, order_by))
    }

    fn plan_limit(
        &self,
        plan: LogicalPlan,
        limit: Option<&Limit>,
        offset: Option<&ast::Expr>,
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        let empty = DFSchema::empty();
        let mut count = |e: &ast::Expr| -> Result<Expr> {
            Ok(match self.plan_expr(e, &empty, ctx)? {
                Expr::Literal(ScalarValue::Int32(Some(n)), _) => lit(i64::from(n)),
                other => other,
            })
        };
        let fetch = match limit {
            Some(Limit::Expr(e)) => Some(count(e)?),
            Some(Limit::All) | None => None,
        };
        let skip = offset.map(&mut count).transpose()?;
        if fetch.is_none() && skip.is_none() {
            return Ok(plan);
        }
        LogicalPlanBuilder::from(plan)
            .limit_by_expr(skip, fetch)?
            .build()
    }

    fn plan_pipe_operator(
        &self,
        plan: LogicalPlan,
        operator: &PipeOperator,
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        let schema = Arc::clone(plan.schema());
        match operator {
            PipeOperator::Select(items) => {
                let exprs = self.plan_select_items(items, &plan, ctx)?;
                end_key_scope(LogicalPlanBuilder::from(plan).project(exprs)?.build()?)
            }
            PipeOperator::Extend(items) => {
                let mut exprs: Vec<Expr> = visible_fields(&schema)
                    .into_iter()
                    .map(|(q, f)| column_expr(q, f))
                    .collect();
                exprs.extend(self.plan_select_items(items, &plan, ctx)?);
                LogicalPlanBuilder::from(plan).project(exprs)?.build()
            }
            PipeOperator::Set(assignments) => {
                // Spark projects after each assignment, so a later one sees
                // the values that the earlier ones set.
                let mut plan = plan;
                for (column, value) in assignments {
                    let schema = Arc::clone(plan.schema());
                    let fields = visible_fields(&schema);
                    let mut exprs: Vec<Expr> =
                        fields.iter().map(|(q, f)| column_expr(*q, f)).collect();
                    let position = fields
                        .iter()
                        .position(|(_, f)| f.name().eq_ignore_ascii_case(&column.value))
                        .ok_or_else(|| {
                            datafusion_common::plan_datafusion_err!(
                                "|> SET column {} is not in the input",
                                column.value
                            )
                        })?;
                    let name = fields[position].1.name().clone();
                    exprs[position] = self.plan_expr(value, &schema, ctx)?.alias(name);
                    plan = LogicalPlanBuilder::from(plan).project(exprs)?.build()?;
                }
                Ok(plan)
            }
            PipeOperator::Drop(columns) => {
                let exprs: Vec<Expr> = visible_fields(&schema)
                    .into_iter()
                    .filter(|(_, f)| {
                        !columns
                            .iter()
                            .any(|c| c.value.eq_ignore_ascii_case(f.name()))
                    })
                    .map(|(q, f)| column_expr(q, f))
                    .collect();
                LogicalPlanBuilder::from(plan).project(exprs)?.build()
            }
            PipeOperator::As(alias) => LogicalPlanBuilder::from(project_visible(plan)?)
                .alias(TableReference::bare(normalize_name(alias)))?
                .build(),
            PipeOperator::Where(predicate) => {
                let predicate = self.plan_expr(predicate, &schema, ctx)?;
                LogicalPlanBuilder::from(plan).filter(predicate)?.build()
            }
            PipeOperator::Limit { limit, offset } => {
                self.plan_limit(plan, limit.as_ref(), offset.as_ref(), ctx)
            }
            PipeOperator::OrderBy(items) => {
                let sorts = self.plan_output_order_by(&plan, items, ctx)?;
                Ok(sort(plan, sorts))
            }
            PipeOperator::Aggregate {
                aggregates,
                group_by,
            } => {
                let group_exprs = self.plan_select_items(group_by, &plan, ctx)?;
                let aggr_exprs = self.plan_select_items(aggregates, &plan, ctx)?;
                LogicalPlanBuilder::from(plan)
                    .aggregate(group_exprs, aggr_exprs)?
                    .build()
            }
            PipeOperator::Join(join) => self.plan_join(plan, join, ctx),
            PipeOperator::SetOperation {
                op,
                quantifier,
                query,
            } => {
                let right = self.plan_query(query, ctx)?;
                set_operation(project_visible(plan)?, *op, *quantifier, right)
            }
        }
    }
}

/// Fails if a `GROUP BY` expands to more grouping sets than DataFusion
/// allows, before they are built.
fn check_grouping_sets(count: usize) -> Result<()> {
    const MAX_GROUPING_SETS: usize = 4096;
    if count > MAX_GROUPING_SETS {
        return plan_err!(
            "GROUP BY expands to more than {MAX_GROUPING_SETS} grouping sets"
        );
    }
    Ok(())
}

/// Whether structs in two types, at any depth, name their fields differently.
/// Spark combines such structs by position. DataFusion matches the fields by
/// name where it can, which swaps the values of `(a, b)` and `(b, a)`.
fn struct_names_differ(left: &DataType, right: &DataType) -> bool {
    match (left, right) {
        (DataType::Struct(left), DataType::Struct(right)) => {
            left.len() == right.len()
                && left.iter().zip(right).any(|(l, r)| {
                    l.name() != r.name()
                        || struct_names_differ(l.data_type(), r.data_type())
                })
        }
        (DataType::List(left), DataType::List(right)) => {
            struct_names_differ(left.data_type(), right.data_type())
        }
        (DataType::Map(left, _), DataType::Map(right, _)) => {
            match (left.data_type(), right.data_type()) {
                // The names of the entries themselves do not matter.
                (DataType::Struct(left), DataType::Struct(right)) => left
                    .iter()
                    .zip(right)
                    .any(|(l, r)| struct_names_differ(l.data_type(), r.data_type())),
                _ => false,
            }
        }
        _ => false,
    }
}

fn set_operation(
    left: LogicalPlan,
    op: SetOperator,
    quantifier: SetQuantifier,
    right: LogicalPlan,
) -> Result<LogicalPlan> {
    let all = quantifier == SetQuantifier::All;
    if all && op != SetOperator::Union {
        // DataFusion plans these as semi and anti joins, so one matching row
        // on the right keeps or removes every copy on the left.
        let name = match op {
            SetOperator::Intersect => "INTERSECT",
            _ => "EXCEPT",
        };
        return not_impl_err!("{name} ALL is not supported");
    }
    let columns = left.schema().fields().iter().zip(right.schema().fields());
    for (l, r) in columns {
        if struct_names_differ(l.data_type(), r.data_type()) {
            return not_impl_err!(
                "{op:?} of structs with different field names is not supported: {} and {}",
                l.data_type(),
                r.data_type()
            );
        }
    }
    let (left, right) = super::coercion::widen_set_operation_inputs(left, right)?;
    match op {
        SetOperator::Union if all => LogicalPlanBuilder::from(left).union(right)?.build(),
        SetOperator::Union => LogicalPlanBuilder::from(left)
            .union_distinct(right)?
            .build(),
        SetOperator::Intersect => LogicalPlanBuilder::intersect(left, right, false),
        SetOperator::Except => LogicalPlanBuilder::except(left, right, false),
    }
}

/// Sorts `plan` by expressions over its output.
///
/// `LogicalPlanBuilder::sort` would resolve the columns again, and take an
/// output column for the input column of the same name.
fn sort(plan: LogicalPlan, sorts: Vec<SortExpr>) -> LogicalPlan {
    if sorts.is_empty() {
        return plan;
    }
    LogicalPlan::Sort(Sort {
        expr: sorts,
        input: Arc::new(plan),
        fetch: None,
    })
}

/// The name of `NOT (name)`, if `negated`.
fn negate(negated: bool, name: String) -> String {
    if negated {
        format!("(NOT {name})")
    } else {
        name
    }
}

/// The name Spark gives an unaliased select-list expression, approximately.
#[cfg_attr(feature = "recursive_protection", recursive::recursive)]
fn column_name(expr: &ast::Expr) -> String {
    use ast::{BinaryOp, CastKind, Expr, IsTest, UnaryOp};
    match expr {
        Expr::Literal(literal) => match literal {
            Literal::String(s) => s.clone(),
            Literal::Number(digits, _) => digits.clone(),
            Literal::Boolean(b) => b.to_string(),
            _ => expr.to_string(),
        },
        Expr::Identifier(name) => name.value.clone(),
        Expr::CompoundIdentifier(parts) => {
            parts.last().map_or_else(String::new, |p| p.value.clone())
        }
        Expr::Field { expr, field } => format!("{}.{}", column_name(expr), field.value),
        Expr::Subscript { expr, index } => {
            format!("{}[{}]", column_name(expr), column_name(index))
        }
        Expr::Nested(inner) => column_name(inner),
        Expr::Subquery(_) => "scalarsubquery()".to_string(),
        Expr::Exists(_) => "exists()".to_string(),
        Expr::Binary { left, op, right } => {
            let (left, right) = (column_name(left), column_name(right));
            match op {
                BinaryOp::StringConcat => format!("concat({left}, {right})"),
                BinaryOp::NotEq => format!("(NOT ({left} = {right}))"),
                op => format!("({left} {} {right})", op.as_str()),
            }
        }
        Expr::Unary { op, expr } => {
            let name = column_name(expr);
            match op {
                UnaryOp::Minus
                    if matches!(**expr, Expr::Literal(Literal::Number(..))) =>
                {
                    format!("-{name}")
                }
                UnaryOp::Minus => format!("(- {name})"),
                UnaryOp::Plus => format!("(+ {name})"),
                UnaryOp::Not => format!("(NOT {name})"),
                UnaryOp::BitwiseNot => format!("~{name}"),
            }
        }
        Expr::Is {
            expr,
            negated,
            test: IsTest::Null,
        } => {
            let not = if *negated { "NOT " } else { "" };
            format!("({} IS {not}NULL)", column_name(expr))
        }
        Expr::InList {
            expr,
            list,
            negated,
        } => {
            let list: Vec<_> = list.iter().map(column_name).collect();
            negate(
                *negated,
                format!("({} IN ({}))", column_name(expr), list.join(", ")),
            )
        }
        Expr::Between {
            expr,
            negated,
            low,
            high,
        } => negate(
            *negated,
            format!(
                "between({}, {}, {})",
                column_name(expr),
                column_name(low),
                column_name(high)
            ),
        ),
        Expr::Like {
            expr,
            negated,
            case_insensitive: false,
            pattern: ast::LikePattern::One(pattern),
            escape: None,
        } => negate(
            *negated,
            format!("{} LIKE {}", column_name(expr), column_name(pattern)),
        ),
        Expr::Case {
            operand: None,
            conditions,
            else_result,
        } => {
            let mut name = "CASE".to_string();
            for (when, then) in conditions {
                name +=
                    &format!(" WHEN {} THEN {}", column_name(when), column_name(then));
            }
            if let Some(result) = else_result {
                name += &format!(" ELSE {}", column_name(result));
            }
            name + " END"
        }
        Expr::Cast {
            kind,
            expr,
            data_type,
        } => {
            let function = match kind {
                CastKind::TryCast => "TRY_CAST",
                _ => "CAST",
            };
            format!("{function}({} AS {data_type})", column_name(expr))
        }
        Expr::Function(f) if f.over.is_none() && f.filter.is_none() => {
            // `int(x)` is named after `x`.
            if let Some((arg, _)) = as_cast(f) {
                return column_name(arg);
            }
            let name = f.name.to_string().to_lowercase();
            let args: Vec<String> = f
                .args
                .iter()
                .map(|arg| match arg {
                    ast::FunctionArg::Unnamed(e) => column_name(e),
                    ast::FunctionArg::Wildcard(None) if name == "count" => {
                        "1".to_string()
                    }
                    other => other.to_string(),
                })
                .collect();
            let distinct = if f.distinct { "DISTINCT " } else { "" };
            format!("{name}({distinct}{})", args.join(", "))
        }
        _ => expr.to_string(),
    }
}

/// The 1-based position that an integer literal in `GROUP BY` or
/// `ORDER BY` refers to.
fn ordinal(expr: &ast::Expr) -> Option<usize> {
    match expr {
        ast::Expr::Literal(Literal::Number(digits, None)) => digits.parse().ok(),
        // Spark drops the parentheses before it looks for an ordinal.
        ast::Expr::Nested(inner) => ordinal(inner),
        _ => None,
    }
}

/// The select-list expression at 1-based `position`, without its alias.
fn select_item_at<'e>(
    select_exprs: &'e [Expr],
    position: usize,
    clause: &str,
) -> Result<&'e Expr> {
    if position == 0 || position > select_exprs.len() {
        return plan_err!(
            "{clause} position {position} is not in the select list (valid positions are 1 to {})",
            select_exprs.len()
        );
    }
    Ok(unalias(&select_exprs[position - 1]))
}
