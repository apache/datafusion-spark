// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Plans the Spark SQL [AST](crate::ast) into a DataFusion [`LogicalPlan`].
//!
//! The planner resolves tables and functions through a [`ContextProvider`],
//! the same interface DataFusion's own SQL planner uses, and follows Spark's
//! semantics where they differ from DataFusion's:
//!
//! * Identifiers are compared case-insensitively.
//! * Integer literals are `INT` when they fit, and `1.5` is a `DECIMAL(2,1)`.
//! * A `DECIMAL` mixed with a `FLOAT` or `DOUBLE` widens to `DOUBLE`.
//! * `/` on integers returns a `DOUBLE`, `DIV` returns a `BIGINT`.
//! * `VALUES` columns are named `col1`, `col2`, ...
//! * `ORDER BY` puts nulls first for ascending order and last for descending.
//! * `UNION`, `INTERSECT` and `EXCEPT` without a quantifier are `DISTINCT`.
//! * `GROUP BY` and `ORDER BY` accept select-list aliases and ordinals.
//!
//! ```
//! # use datafusion_spark_sql::planner::SparkSqlPlanner;
//! # use datafusion_spark_sql::parser::parse_statement;
//! # fn plan(context: &impl datafusion_expr::planner::ContextProvider) -> datafusion_common::Result<()> {
//! let statement = parse_statement("SELECT 1 + 2").unwrap();
//! let plan = SparkSqlPlanner::new(context).statement_to_plan(&statement)?;
//! # Ok(())
//! # }
//! ```

mod coercion;
mod expr;
mod literal;
mod query;
mod relation;
mod resolve;
mod statement;
#[cfg(test)]
mod tests;
mod types;
mod using;
mod utils;

use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::Arc;

use arrow::datatypes::{DataType, FieldRef};
use datafusion_common::{DFSchema, DFSchemaRef, Result, TableReference};
use datafusion_expr::planner::ContextProvider;
use datafusion_expr::{Expr, LogicalPlan};

use crate::ast::{self, ExtensionNode, Ident, ObjectName, Query, Statement, TableFactor};

pub use resolve::{resolve_table_references, resolve_table_references_with};

/// Plans parsed Spark SQL into DataFusion logical plans.
pub struct SparkSqlPlanner<'a, S: ContextProvider> {
    context: &'a S,
    extensions: Vec<Arc<dyn PlannerExtension>>,
}

impl<'a, S: ContextProvider> SparkSqlPlanner<'a, S> {
    pub fn new(context: &'a S) -> Self {
        Self {
            context,
            extensions: vec![],
        }
    }

    /// Sets the extensions that plan
    /// [`ExtensionNode`]s, consulted in order.
    pub fn with_extensions(mut self, extensions: Vec<Arc<dyn PlannerExtension>>) -> Self {
        self.extensions = extensions;
        self
    }

    /// Plans a statement.
    pub fn statement_to_plan(&self, statement: &Statement) -> Result<LogicalPlan> {
        self.plan_statement(statement, &mut PlannerContext::default())
    }

    /// Plans a query.
    pub fn query_to_plan(&self, query: &Query) -> Result<LogicalPlan> {
        self.plan_query(query, &mut PlannerContext::default())
    }

    /// Plans an expression against `schema`.
    pub fn sql_to_expr(&self, expr: &ast::Expr, schema: &DFSchema) -> Result<Expr> {
        self.plan_expr(expr, schema, &mut PlannerContext::default())
    }

    /// Converts a Spark data type to an Arrow data type.
    pub fn data_type(&self, data_type: &ast::DataType) -> Result<DataType> {
        self.convert_data_type(data_type)
    }

    /// Runs `f` for each extension until one returns `Some`.
    fn with_extension_context<T>(
        &self,
        ctx: &PlannerContext,
        f: impl Fn(&dyn PlannerExtension, &dyn PlanningContext) -> Result<Option<T>>,
    ) -> Result<Option<T>> {
        if self.extensions.is_empty() {
            return Ok(None);
        }
        let planning = ExtensionPlanningContext {
            planner: self,
            ctx: ctx.clone(),
        };
        for extension in &self.extensions {
            if let Some(result) = f(extension.as_ref(), &planning)? {
                return Ok(Some(result));
            }
        }
        Ok(None)
    }
}

/// Plans syntax added by a
/// [`ParserExtension`](crate::parser::ParserExtension).
///
/// Each hook receives an [`ExtensionNode`] and returns `Ok(None)` if the
/// extension does not handle it. Hooks plan child nodes through the
/// [`PlanningContext`].
pub trait PlannerExtension: Debug + Send + Sync {
    /// The tables an extension node reads or writes, so that they can be
    /// fetched before planning. See [`resolve_table_references_with`].
    fn table_references(&self, _node: &ExtensionNode) -> Vec<TableReference> {
        vec![]
    }

    /// Plans a [`Statement::Extension`].
    fn plan_statement(
        &self,
        _node: &ExtensionNode,
        _planner: &dyn PlanningContext,
    ) -> Result<Option<LogicalPlan>> {
        Ok(None)
    }

    /// Plans a [`SetExpr::Extension`](crate::ast::SetExpr::Extension) query
    /// body.
    fn plan_query_body(
        &self,
        _node: &ExtensionNode,
        _planner: &dyn PlanningContext,
    ) -> Result<Option<LogicalPlan>> {
        Ok(None)
    }

    /// Plans a [`TableFactor::Extension`] relation.
    fn plan_relation(
        &self,
        _node: &ExtensionNode,
        _planner: &dyn PlanningContext,
    ) -> Result<Option<LogicalPlan>> {
        Ok(None)
    }

    /// Plans an [`Expr::Extension`](crate::ast::Expr::Extension) against
    /// `schema`.
    fn plan_expr(
        &self,
        _node: &ExtensionNode,
        _schema: &DFSchema,
        _planner: &dyn PlanningContext,
    ) -> Result<Option<Expr>> {
        Ok(None)
    }
}

/// The core planner, as seen by a [`PlannerExtension`].
pub trait PlanningContext {
    fn context_provider(&self) -> &dyn ContextProvider;
    fn plan_statement(&self, statement: &Statement) -> Result<LogicalPlan>;
    fn plan_query(&self, query: &Query) -> Result<LogicalPlan>;
    fn plan_relation(&self, relation: &TableFactor) -> Result<LogicalPlan>;
    fn plan_expr(&self, expr: &ast::Expr, schema: &DFSchema) -> Result<Expr>;
    fn plan_data_type(&self, data_type: &ast::DataType) -> Result<DataType>;
    /// The table reference for a name, normalized as the planner does.
    fn table_reference(&self, name: &ObjectName) -> Result<TableReference>;
}

struct ExtensionPlanningContext<'p, 'a, S: ContextProvider> {
    planner: &'p SparkSqlPlanner<'a, S>,
    ctx: PlannerContext,
}

impl<S: ContextProvider> PlanningContext for ExtensionPlanningContext<'_, '_, S> {
    fn context_provider(&self) -> &dyn ContextProvider {
        self.planner.context
    }

    fn plan_statement(&self, statement: &Statement) -> Result<LogicalPlan> {
        self.planner
            .plan_statement(statement, &mut self.ctx.clone())
    }

    fn plan_query(&self, query: &Query) -> Result<LogicalPlan> {
        self.planner.plan_query(query, &mut self.ctx.clone())
    }

    fn plan_relation(&self, relation: &TableFactor) -> Result<LogicalPlan> {
        self.planner
            .plan_table_factor(relation, &mut self.ctx.clone())
    }

    fn plan_expr(&self, expr: &ast::Expr, schema: &DFSchema) -> Result<Expr> {
        self.planner.plan_expr(expr, schema, &mut self.ctx.clone())
    }

    fn plan_data_type(&self, data_type: &ast::DataType) -> Result<DataType> {
        self.planner.convert_data_type(data_type)
    }

    fn table_reference(&self, name: &ObjectName) -> Result<TableReference> {
        table_reference(name)
    }
}

/// State that changes while planning: names in scope and the enclosing
/// queries of a subquery.
#[derive(Debug, Clone, Default)]
pub(crate) struct PlannerContext {
    /// Common table expressions in scope, by normalized name. `None` is the
    /// one being defined in a `WITH RECURSIVE`.
    ctes: HashMap<String, Option<Arc<LogicalPlan>>>,
    /// Schemas of the enclosing queries, innermost last, for correlated
    /// subqueries.
    outer_schemas: Vec<DFSchemaRef>,
    /// Parameters of the enclosing lambdas.
    lambda_params: HashMap<String, FieldRef>,
    /// Named windows of the current `SELECT`, by lowercase name.
    windows: HashMap<String, ast::WindowSpec>,
    /// Whether the partition or sort expressions of a window are being
    /// planned, where a window function is not allowed.
    in_window_spec: bool,
    /// Select-list aliases that `GROUP BY`, `HAVING`, `QUALIFY` and
    /// `ORDER BY` may refer to, by lowercase name.
    aliases: HashMap<String, Expr>,
    /// The select list, while planning the clauses that resolve names against
    /// the output of the `SELECT` before its input.
    select_output: Vec<Expr>,
}

impl PlannerContext {
    /// A context for a subquery: the names in scope, but not the current
    /// query's aliases.
    fn for_subquery(&self, outer: DFSchemaRef) -> Self {
        let mut ctx = self.clone();
        ctx.outer_schemas.push(outer);
        ctx.aliases.clear();
        ctx.select_output.clear();
        ctx.windows.clear();
        ctx.in_window_spec = false;
        ctx
    }

    /// A context for a derived table or CTE, which cannot see the current
    /// query's columns.
    fn for_derived(&self) -> Self {
        let mut ctx = self.clone();
        ctx.aliases.clear();
        ctx.select_output.clear();
        ctx.windows.clear();
        ctx
    }
}

/// The name of an identifier as the catalog sees it: unquoted names are
/// lower-cased, as DataFusion does, so they match tables registered in
/// lower case.
pub(crate) fn normalize_name(ident: &Ident) -> String {
    if ident.quoted {
        ident.value.clone()
    } else {
        ident.value.to_lowercase()
    }
}

/// The table reference for a possibly qualified name.
pub(crate) fn table_reference(name: &ObjectName) -> Result<TableReference> {
    let parts: Vec<String> = name.0.iter().map(normalize_name).collect();
    Ok(match parts.as_slice() {
        [table] => TableReference::bare(table.as_str()),
        [schema, table] => TableReference::partial(schema.as_str(), table.as_str()),
        [catalog, schema, table] => {
            TableReference::full(catalog.as_str(), schema.as_str(), table.as_str())
        }
        _ => {
            return datafusion_common::plan_err!(
                "Table name {name} has more than three parts"
            );
        }
    })
}
