// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Running Spark SQL on a DataFusion [`SessionContext`] (requires the `core`
//! feature).
//!
//! ```
//! # use datafusion::prelude::SessionContext;
//! # use datafusion::common::Result;
//! use datafusion_spark_sql::session::SparkSqlContext;
//!
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() -> Result<()> {
//! let ctx = SessionContext::new();
//! let batches = ctx.spark_sql("SELECT 5 / 2 AS x").await?.collect().await?;
//! # Ok(())
//! # }
//! ```

use std::collections::HashMap;
use std::future::Future;
use std::sync::Arc;

use arrow::datatypes::DataType;
use datafusion::catalog::TableFunctionArgs;
use datafusion::common::{
    DFSchema, DataFusionError, ResolvedTableReference, Result, TableReference,
    not_impl_err, plan_datafusion_err, plan_err,
};
use datafusion::config::ConfigOptions;
use datafusion::dataframe::DataFrame;
use datafusion::datasource::provider_as_source;
use datafusion::execution::context::SessionState;
use datafusion::logical_expr::planner::{ContextProvider, ExprPlanner};
use datafusion::logical_expr::simplify::SimplifyContext;
use datafusion::logical_expr::var_provider::{VarType, is_system_variables};
use datafusion::logical_expr::{
    AggregateUDF, Expr, HigherOrderUDF, LogicalPlan, ScalarUDF, TableSource, WindowUDF,
};
use datafusion::optimizer::simplify_expressions::ExprSimplifier;
use datafusion::prelude::SessionContext;

use crate::ast::{SelectItem, Statement};
use crate::parser::{ParseError, Parser, ParserExtension, parse_sql_with};
use crate::planner::{PlannerExtension, SparkSqlPlanner, resolve_table_references_with};

/// Parses and plans Spark SQL against a [`SessionState`], with optional
/// parser and planner extensions.
#[derive(Debug, Clone, Default)]
pub struct SparkSql {
    parser_extensions: Vec<Arc<dyn ParserExtension>>,
    planner_extensions: Vec<Arc<dyn PlannerExtension>>,
}

impl SparkSql {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_parser_extension(mut self, extension: Arc<dyn ParserExtension>) -> Self {
        self.parser_extensions.push(extension);
        self
    }

    pub fn with_planner_extension(
        mut self,
        extension: Arc<dyn PlannerExtension>,
    ) -> Self {
        self.planner_extensions.push(extension);
        self
    }

    /// Parses SQL text into statements.
    pub fn parse(&self, sql: &str) -> Result<Vec<Statement>> {
        parse_sql_with(sql, &self.parser_extensions)
            .map_err(|e| DataFusionError::External(Box::new(e)))
    }

    /// Plans one statement, fetching the tables it refers to first.
    pub async fn statement_to_plan(
        &self,
        state: &SessionState,
        statement: &Statement,
    ) -> Result<LogicalPlan> {
        let tables = resolve_table_references_with(statement, &self.planner_extensions);
        let provider = SessionContextProvider::try_new(state, tables).await?;
        SparkSqlPlanner::new(&provider)
            .with_extensions(self.planner_extensions.clone())
            .statement_to_plan(statement)
    }

    /// Parses and plans SQL text holding exactly one statement.
    pub async fn create_logical_plan(
        &self,
        state: &SessionState,
        sql: &str,
    ) -> Result<LogicalPlan> {
        let mut statements = self.parse(sql)?;
        if statements.len() != 1 {
            return plan_err!("Expected one SQL statement, found {}", statements.len());
        }
        let statement = statements.pop().unwrap();
        self.statement_to_plan(state, &statement).await
    }

    /// Parses and plans one expression against `schema`, with an alias if it
    /// has one, as the items of `DataFrame.selectExpr` may. It cannot have a
    /// subquery that reads a table.
    pub fn create_logical_expr(
        &self,
        state: &SessionState,
        sql: &str,
        schema: &DFSchema,
    ) -> Result<Expr> {
        let parse = || {
            let mut parser = Parser::new_with(sql, &self.parser_extensions)?;
            let item = parser.parse_select_item()?;
            parser.expect_eof()?;
            Ok(item)
        };
        let item = parse().map_err(|e: ParseError| {
            DataFusionError::External(Box::new(e.with_location(sql)))
        })?;
        let SelectItem::Expr { expr, alias } = item else {
            return not_impl_err!("{sql:?} is not supported as an expression");
        };
        let provider = SessionContextProvider {
            state,
            tables: HashMap::new(),
        };
        let expr = SparkSqlPlanner::new(&provider)
            .with_extensions(self.planner_extensions.clone())
            .sql_to_expr(&expr, schema)?;
        Ok(match alias {
            Some(alias) => expr.alias(alias.value),
            None => expr,
        })
    }

    /// Runs SQL text holding one statement on `ctx`. Like
    /// [`SessionContext::sql`], DDL and `SET` statements take effect
    /// immediately.
    pub async fn sql(&self, ctx: &SessionContext, sql: &str) -> Result<DataFrame> {
        let plan = self.create_logical_plan(&ctx.state(), sql).await?;
        ctx.execute_logical_plan(plan).await
    }
}

/// Adds [`spark_sql`](SparkSqlContext::spark_sql) to [`SessionContext`].
pub trait SparkSqlContext {
    /// Runs one Spark SQL statement, as [`SessionContext::sql`] runs one
    /// DataFusion SQL statement.
    fn spark_sql(&self, sql: &str) -> impl Future<Output = Result<DataFrame>> + Send;
}

impl SparkSqlContext for SessionContext {
    fn spark_sql(&self, sql: &str) -> impl Future<Output = Result<DataFrame>> + Send {
        let sql = sql.to_string();
        async move { SparkSql::new().sql(self, &sql).await }
    }
}

/// A [`ContextProvider`] over a [`SessionState`], with the tables a
/// statement refers to fetched in advance.
///
/// Adapted from the private `SessionContextProvider` in DataFusion's
/// `session_state.rs`. It leaves out the hooks that [`SparkSqlPlanner`] never
/// calls: `get_relation_planners` and `get_type_planner`, which take
/// `sqlparser` nodes, and `create_cte_work_table`, since recursive CTEs are
/// not supported. A `RelationPlanner` or `TypePlanner` registered on the
/// session thus has no effect here; use a [`PlannerExtension`] instead.
pub struct SessionContextProvider<'a> {
    state: &'a SessionState,
    tables: HashMap<ResolvedTableReference, Arc<dyn TableSource>>,
}

impl<'a> SessionContextProvider<'a> {
    /// Fetches `references` from the session's catalogs. Tables that do not
    /// exist are left out, so planning reports them.
    pub async fn try_new(
        state: &'a SessionState,
        references: impl IntoIterator<Item = TableReference>,
    ) -> Result<Self> {
        let mut tables = HashMap::new();
        for table in references {
            let resolved = resolve(state, table);
            if tables.contains_key(&resolved) {
                continue;
            }
            if let Ok(schema) = state.schema_for_ref(resolved.clone())
                && let Some(provider) = schema.table(&resolved.table).await?
            {
                tables.insert(resolved, provider_as_source(provider));
            }
        }
        Ok(Self { state, tables })
    }
}

fn resolve(state: &SessionState, table: TableReference) -> ResolvedTableReference {
    let catalog = &state.config_options().catalog;
    table.resolve(&catalog.default_catalog, &catalog.default_schema)
}

impl ContextProvider for SessionContextProvider<'_> {
    fn get_table_source(&self, name: TableReference) -> Result<Arc<dyn TableSource>> {
        let resolved = resolve(self.state, name.clone());
        self.tables
            .get(&resolved)
            .cloned()
            .ok_or_else(|| plan_datafusion_err!("Table or view not found: {name}"))
    }

    fn get_table_function_source(
        &self,
        name: &str,
        args: Vec<Expr>,
    ) -> Result<Arc<dyn TableSource>> {
        let function = self
            .state
            .table_functions()
            .get(name)
            .cloned()
            .ok_or_else(|| plan_datafusion_err!("Table function not found: {name}"))?;
        let simplify_context = SimplifyContext::builder()
            .with_config_options(Arc::clone(self.state.config_options()))
            .with_query_execution_start_time(
                self.state.execution_props().query_execution_start_time,
            )
            .build();
        let simplifier = ExprSimplifier::new(simplify_context);
        let schema = DFSchema::empty();
        let args = args
            .into_iter()
            .map(|arg| {
                simplifier
                    .coerce(arg, &schema)
                    .and_then(|e| simplifier.simplify(e))
            })
            .collect::<Result<Vec<_>>>()?;
        let provider = function
            .create_table_provider_with_args(TableFunctionArgs::new(&args, self.state))?;
        Ok(provider_as_source(provider))
    }

    fn get_expr_planners(&self) -> &[Arc<dyn ExprPlanner>] {
        self.state.expr_planners()
    }

    fn get_function_meta(&self, name: &str) -> Option<Arc<ScalarUDF>> {
        self.state.scalar_functions().get(name).cloned()
    }

    fn get_higher_order_meta(&self, name: &str) -> Option<Arc<HigherOrderUDF>> {
        self.state.higher_order_functions().get(name).cloned()
    }

    fn get_aggregate_meta(&self, name: &str) -> Option<Arc<AggregateUDF>> {
        self.state.aggregate_functions().get(name).cloned()
    }

    fn get_window_meta(&self, name: &str) -> Option<Arc<WindowUDF>> {
        self.state.window_functions().get(name).cloned()
    }

    fn get_variable_type(&self, variable_names: &[String]) -> Option<DataType> {
        if variable_names.is_empty() {
            return None;
        }
        let kind = if is_system_variables(variable_names) {
            VarType::System
        } else {
            VarType::UserDefined
        };
        self.state
            .execution_props()
            .var_providers
            .as_ref()
            .and_then(|providers| providers.get(&kind)?.get_type(variable_names))
    }

    fn options(&self) -> &ConfigOptions {
        self.state.config_options()
    }

    fn udf_names(&self) -> Vec<String> {
        self.state.scalar_functions().keys().cloned().collect()
    }

    fn higher_order_function_names(&self) -> Vec<String> {
        self.state
            .higher_order_functions()
            .keys()
            .cloned()
            .collect()
    }

    fn udaf_names(&self) -> Vec<String> {
        self.state.aggregate_functions().keys().cloned().collect()
    }

    fn udwf_names(&self) -> Vec<String> {
        self.state.window_functions().keys().cloned().collect()
    }
}
