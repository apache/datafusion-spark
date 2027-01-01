// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Relations in `FROM`: tables, subqueries, inline tables, table functions,
//! joins and `LATERAL VIEW`.

use std::sync::Arc;

use arrow::datatypes::DataType;
use datafusion_common::{
    Column, DFSchema, NullHandling, Result, TableReference, UnnestOptions, not_impl_err,
    plan_datafusion_err, plan_err,
};
use datafusion_expr::planner::ContextProvider;
use datafusion_expr::{
    Expr, ExprSchemable, JoinType, LogicalPlan, LogicalPlanBuilder, Operator, col, lit,
    when,
};

use super::coercion::widen_decimal_float;
use super::expr::widened_binary;
use super::using::{
    KeySide, QualifiedField, is_internal, key_qualifier, project_visible, visible_fields,
};
use super::utils::{Lookup, column_expr, lookup_column};
use super::{PlannerContext, SparkSqlPlanner, normalize_name, table_reference};
use crate::ast::{
    self, FunctionArg, JoinConstraint, JoinKind, LateralView, TableAlias, TableFactor,
    TableWithJoins, Values,
};

impl<S: ContextProvider> SparkSqlPlanner<'_, S> {
    /// Plans a `FROM` clause. No `FROM` clause is a single row with no columns.
    ///
    /// A comma is a cross join with the precedence of `JOIN`, as Spark has it
    /// unless `spark.sql.ansi.relationPrecedence` is set: `a, b JOIN c` is
    /// `(a, b) JOIN c`.
    pub(crate) fn plan_from(
        &self,
        from: &[TableWithJoins],
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        let Some((first, rest)) = from.split_first() else {
            return LogicalPlanBuilder::empty(true).build();
        };
        let mut plan = self.plan_table_with_joins(first, ctx)?;
        for relation in rest {
            let right = self.plan_table_factor(&relation.relation, ctx)?;
            plan = LogicalPlanBuilder::from(plan).cross_join(right)?.build()?;
            for join in &relation.joins {
                plan = self.plan_join(plan, join, ctx)?;
            }
        }
        Ok(plan)
    }

    pub(crate) fn plan_table_with_joins(
        &self,
        table: &TableWithJoins,
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        let mut plan = self.plan_table_factor(&table.relation, ctx)?;
        for join in &table.joins {
            plan = self.plan_join(plan, join, ctx)?;
        }
        Ok(plan)
    }

    pub(crate) fn plan_join(
        &self,
        left: LogicalPlan,
        join: &ast::Join,
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        let right = self.plan_table_factor(&join.relation, ctx)?;
        let join_type = match join.kind {
            JoinKind::Inner | JoinKind::Cross => JoinType::Inner,
            JoinKind::LeftOuter => JoinType::Left,
            JoinKind::RightOuter => JoinType::Right,
            JoinKind::FullOuter => JoinType::Full,
            JoinKind::LeftSemi => JoinType::LeftSemi,
            JoinKind::LeftAnti => JoinType::LeftAnti,
        };
        let keys = match &join.constraint {
            JoinConstraint::On(condition) => {
                let schema = left.schema().join(right.schema())?;
                let condition = self.plan_expr(condition, &schema, ctx)?;
                return LogicalPlanBuilder::from(left)
                    .join_on(right, join_type, [condition])?
                    .build();
            }
            JoinConstraint::None => vec![],
            JoinConstraint::Using(columns) => {
                columns.iter().map(|c| c.value.clone()).collect()
            }
            JoinConstraint::Natural => {
                let right = visible_fields(right.schema());
                visible_fields(left.schema())
                    .into_iter()
                    .map(|(_, l)| l.name())
                    .filter(|l| {
                        right.iter().any(|(_, r)| r.name().eq_ignore_ascii_case(l))
                    })
                    .cloned()
                    .collect()
            }
        };
        if !keys.is_empty() {
            return join_using(left, right, join_type, &keys);
        }
        let builder = LogicalPlanBuilder::from(left);
        if join_type == JoinType::Inner {
            builder.cross_join(right)?.build()
        } else {
            builder.join_on(right, join_type, [lit(true)])?.build()
        }
    }

    /// Plans a relation in a `FROM` clause.
    pub(crate) fn plan_table_factor(
        &self,
        factor: &TableFactor,
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        match factor {
            TableFactor::Table {
                name,
                time_travel,
                sample,
                alias,
            } => {
                if time_travel.is_some() {
                    return not_impl_err!(
                        "Time travel (VERSION AS OF, TIMESTAMP AS OF) is not supported"
                    );
                }
                if sample.is_some() {
                    return not_impl_err!("TABLESAMPLE is not supported");
                }
                let plan = self.plan_table_name(name, ctx)?;
                self.apply_table_alias(plan, alias.as_ref())
            }
            TableFactor::Derived {
                lateral,
                subquery,
                alias,
            } => {
                if *lateral {
                    return not_impl_err!("LATERAL subqueries are not supported");
                }
                let plan = self.plan_query(subquery, &mut ctx.for_derived())?;
                self.apply_table_alias(plan, alias.as_ref())
            }
            TableFactor::Function {
                lateral,
                name,
                args,
                alias,
            } => {
                if *lateral {
                    return not_impl_err!("LATERAL table functions are not supported");
                }
                let plan = self.plan_table_function(name, args, ctx)?;
                self.apply_table_alias(plan, alias.as_ref())
            }
            TableFactor::Values(values) => self.plan_values(values, ctx),
            TableFactor::NestedJoin { table, alias } => {
                let plan = self.plan_table_with_joins(table, ctx)?;
                self.apply_table_alias(plan, alias.as_ref())
            }
            TableFactor::Pivot(_) => not_impl_err!("PIVOT is not supported"),
            TableFactor::Unpivot(_) => not_impl_err!("UNPIVOT is not supported"),
            TableFactor::Extension(node) => {
                let planned = self
                    .with_extension_context(ctx, |ext, p| ext.plan_relation(node, p))?;
                planned.ok_or_else(|| {
                    plan_datafusion_err!(
                        "No planner extension can plan the relation {node}"
                    )
                })
            }
        }
    }

    /// Plans a table or CTE by name.
    pub(crate) fn plan_table_name(
        &self,
        name: &ast::ObjectName,
        ctx: &PlannerContext,
    ) -> Result<LogicalPlan> {
        if let [single] = name.0.as_slice()
            && let Some(cte) = ctes_lookup(ctx, single)
        {
            let Some(cte) = cte else {
                // DataFusion runs recursive queries without Spark's limits on
                // the number of steps and rows, so one may never end.
                return not_impl_err!(
                    "The recursive CTE {single} is not supported: it refers to itself"
                );
            };
            return LogicalPlanBuilder::from(cte.as_ref().clone())
                .alias(TableReference::bare(normalize_name(single)))?
                .build();
        }
        let table = table_reference(name)?;
        let source = self.context.get_table_source(table.clone())?;
        LogicalPlanBuilder::scan(table, source, None)?.build()
    }

    fn plan_table_function(
        &self,
        name: &ast::ObjectName,
        args: &[FunctionArg],
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        if name.0.len() != 1 {
            return not_impl_err!(
                "Qualified table function names such as {name} are not supported"
            );
        }
        let function = name.0[0].value.to_lowercase();
        let empty = DFSchema::empty();
        let args = args
            .iter()
            .map(|arg| match arg {
                FunctionArg::Unnamed(expr) => self.plan_expr(expr, &empty, ctx),
                _ => not_impl_err!(
                    "Table function {function} only takes positional arguments"
                ),
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .map(|arg| widen_integer(arg, &empty))
            .collect();
        let source = self.context.get_table_function_source(&function, args)?;
        LogicalPlanBuilder::scan(TableReference::bare(function), source, None)?.build()
    }

    /// Plans `VALUES`, naming the columns `col1`, `col2`, ... as Spark does,
    /// unless the alias names them.
    pub(crate) fn plan_values(
        &self,
        values: &Values,
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        let empty = DFSchema::empty();
        let width = values.rows.first().map_or(0, Vec::len);
        let rows = values
            .rows
            .iter()
            .map(|row| {
                if row.len() != width {
                    return plan_err!(
                        "All rows of VALUES must have the same number of columns: expected {width}, found {}",
                        row.len()
                    );
                }
                row.iter()
                    .map(|e| self.plan_expr(e, &empty, ctx))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let rows = super::coercion::widen_values(rows, &empty);
        let plan = LogicalPlanBuilder::values(rows)?.build()?;
        let names: Vec<String> =
            match values.alias.as_ref().filter(|a| !a.columns.is_empty()) {
                Some(alias) => {
                    if alias.columns.len() != width {
                        return plan_err!(
                            "The alias of VALUES names {} columns, but there are {width}",
                            alias.columns.len()
                        );
                    }
                    alias.columns.iter().map(|c| c.value.clone()).collect()
                }
                None => (1..=width).map(|i| format!("col{i}")).collect(),
            };
        let projection: Vec<Expr> = plan
            .schema()
            .fields()
            .iter()
            .zip(&names)
            .map(|(f, name)| col(Column::from_name(f.name())).alias(name))
            .collect();
        let builder = LogicalPlanBuilder::from(plan).project(projection)?;
        match values.alias.as_ref().and_then(|a| a.name.as_ref()) {
            Some(name) => builder
                .alias(TableReference::bare(normalize_name(name)))?
                .build(),
            None => builder.build(),
        }
    }

    /// Applies `[AS] name [(columns)]` to a relation.
    pub(crate) fn apply_table_alias(
        &self,
        plan: LogicalPlan,
        alias: Option<&TableAlias>,
    ) -> Result<LogicalPlan> {
        let Some(alias) = alias else {
            return Ok(plan);
        };
        let plan = project_visible(plan)?;
        let plan = if alias.columns.is_empty() {
            plan
        } else {
            let fields = plan.schema().iter().collect::<Vec<_>>();
            if fields.len() != alias.columns.len() {
                return plan_err!(
                    "The alias names {} columns, but the relation has {}",
                    alias.columns.len(),
                    fields.len()
                );
            }
            let projection: Vec<Expr> = fields
                .into_iter()
                .zip(&alias.columns)
                .map(|((q, f), name)| column_expr(q, f).alias(name.value.clone()))
                .collect();
            LogicalPlanBuilder::from(plan)
                .project(projection)?
                .build()?
        };
        match &alias.name {
            Some(name) => LogicalPlanBuilder::from(plan)
                .alias(TableReference::bare(normalize_name(name)))?
                .build(),
            None => Ok(plan),
        }
    }

    /// Plans `LATERAL VIEW [OUTER] explode(array) [table] AS column`.
    pub(crate) fn plan_lateral_view(
        &self,
        plan: LogicalPlan,
        view: &LateralView,
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        let ast::Expr::Function(function) = &view.function else {
            return plan_err!("LATERAL VIEW requires a generator function");
        };
        let name = function.name.to_string().to_lowercase();
        let outer = view.outer || name == "explode_outer";
        if name != "explode" && name != "explode_outer" {
            return not_impl_err!(
                "LATERAL VIEW {name} is not supported; only explode is"
            );
        }
        let [FunctionArg::Unnamed(arg)] = function.args.as_slice() else {
            return plan_err!("{name} takes exactly one argument");
        };
        let schema = Arc::clone(plan.schema());
        let arg = self.plan_expr(arg, &schema, ctx)?;
        if !matches!(
            arg.get_type(&schema)?,
            DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(..)
        ) {
            return not_impl_err!(
                "LATERAL VIEW {name} of a non-array value is not supported"
            );
        }
        if view.column_aliases.len() > 1 {
            return plan_err!("{name} of an array produces one column");
        }
        let internal = format!("__lateral_view_{}", schema.fields().len());
        let mut projection: Vec<Expr> =
            schema.iter().map(|(q, f)| column_expr(q, f)).collect();
        projection.push(arg.alias(internal.clone()));
        let null_handling = if outer {
            NullHandling::PreserveAndExpandEmpty
        } else {
            NullHandling::Drop
        };
        let plan = LogicalPlanBuilder::from(plan)
            .project(projection)?
            .unnest_column_with_options(
                Column::from_name(&internal),
                UnnestOptions::new().with_null_handling(null_handling),
            )?
            .build()?;
        let column_name = view
            .column_aliases
            .first()
            .map_or_else(|| "col".to_string(), |c| c.value.clone());
        let qualifier = view
            .table_alias
            .as_ref()
            .map(|t| TableReference::bare(normalize_name(t)));
        let mut projection: Vec<Expr> =
            schema.iter().map(|(q, f)| column_expr(q, f)).collect();
        projection.push(
            col(Column::from_name(internal)).alias_qualified(qualifier, column_name),
        );
        LogicalPlanBuilder::from(plan).project(projection)?.build()
    }
}

/// Joins on the columns `names`, which must be in both inputs, and projects
/// the visible keys, then the other columns. See [`super::using`].
fn join_using(
    left: LogicalPlan,
    right: LogicalPlan,
    join_type: JoinType,
    names: &[String],
) -> Result<LogicalPlan> {
    let schema = left.schema().join(right.schema())?;
    let mut conditions = vec![];
    let mut projection = vec![];
    let mut replaced = vec![];
    let left_only = matches!(join_type, JoinType::LeftSemi | JoinType::LeftAnti);
    for name in names {
        let (left_qualifier, left_field) = using_column(left.schema(), name)?;
        let (right_qualifier, right_field) = using_column(right.schema(), name)?;
        let left_key = column_expr(left_qualifier, left_field);
        let right_key = column_expr(right_qualifier, right_field);
        conditions.push(widened_binary(
            left_key.clone(),
            Operator::Eq,
            right_key.clone(),
            &schema,
        ));
        if left_only {
            // Only the left side is visible, so its key keeps its name.
            replaced.push(left_key.clone());
            projection.push(left_key);
            continue;
        }
        replaced.extend(
            [(left_qualifier, &left_key), (right_qualifier, &right_key)]
                .into_iter()
                .filter(|(q, _)| q.is_none_or(is_internal))
                .map(|(_, key)| key.clone()),
        );
        let (key, name, side) = match join_type {
            JoinType::Right => (right_key, right_field.name(), KeySide::Right),
            JoinType::Full => {
                let sides = widen_decimal_float(vec![left_key, right_key], &schema);
                let [left_key, right_key]: [Expr; 2] =
                    sides.try_into().expect("two sides");
                let key = when(left_key.clone().is_not_null(), left_key)
                    .otherwise(right_key)?;
                (key, left_field.name(), KeySide::Neither)
            }
            _ => (left_key, left_field.name(), KeySide::Left),
        };
        let qualifier = key_qualifier(left_qualifier, right_qualifier, side);
        projection.push(key.alias_qualified(Some(qualifier), name));
    }
    let joined = LogicalPlanBuilder::from(left)
        .join_on(right, join_type, conditions)?
        .build()?;
    // The key of an earlier join is replaced by the key of this one, and the
    // keys of a semi or anti join are already first.
    projection.extend(
        joined
            .schema()
            .iter()
            .map(|(q, f)| column_expr(q, f))
            .filter(|column| !replaced.contains(column)),
    );
    LogicalPlanBuilder::from(joined)
        .project(projection)?
        .build()
}

/// The column `name` of one input of a `USING` join.
fn using_column<'s>(schema: &'s DFSchema, name: &str) -> Result<QualifiedField<'s>> {
    match lookup_column(schema, None, name) {
        Lookup::Found(q, f) => Ok((q, f)),
        Lookup::Ambiguous(c) => plan_err!(
            "USING column {name} is ambiguous, could be: {}",
            c.join(", ")
        ),
        Lookup::NotFound => {
            plan_err!("USING column {name} is not in both sides of the join")
        }
    }
}

fn ctes_lookup<'c>(
    ctx: &'c PlannerContext,
    name: &ast::Ident,
) -> Option<&'c Option<Arc<LogicalPlan>>> {
    ctx.ctes.get(&normalize_name(name)).or_else(|| {
        ctx.ctes
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(&name.value))
            .map(|(_, v)| v)
    })
}

/// Casts an integer table function argument to `BIGINT`. Spark types `1` as
/// an `INT`, but DataFusion's table functions such as `range` and
/// `generate_series` take `BIGINT`s.
fn widen_integer(arg: Expr, schema: &DFSchema) -> Expr {
    match arg.get_type(schema) {
        Ok(DataType::Int8 | DataType::Int16 | DataType::Int32) => {
            datafusion_expr::cast(arg, DataType::Int64)
        }
        _ => arg,
    }
}
