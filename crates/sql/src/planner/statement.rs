// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Statements other than queries.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::datatypes::{Field, Schema};
use datafusion_common::{
    Column, DFSchema, Result, ScalarValue, not_impl_err, plan_datafusion_err, plan_err,
};
use datafusion_expr::TableType;
use datafusion_expr::dml::InsertOp;
use datafusion_expr::logical_plan::EmptyRelation;
use datafusion_expr::logical_plan::information_schema::ColumnsDetail;
use datafusion_expr::planner::ContextProvider;
use datafusion_expr::{
    CreateCatalogSchema, CreateExternalTable, CreateMemoryTable, CreateView,
    DdlStatement, DropTable, DropView, Expr, ExprSchemable, LogicalPlan,
    LogicalPlanBuilder, ResetVariable, SetVariable, Statement as PlanStatement, lit,
};

use super::{PlannerContext, SparkSqlPlanner, normalize_name, table_reference};
use crate::ast::{
    self, CreateTable, ExplainMode, Insert, Literal, ObjectType, Statement, ViewKind,
};

impl<S: ContextProvider> SparkSqlPlanner<'_, S> {
    pub(crate) fn plan_statement(
        &self,
        statement: &Statement,
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        match statement {
            Statement::Query(query) => self.plan_query(query, ctx),
            Statement::Explain { mode, statement } => {
                let plan = self.plan_statement(statement, ctx)?;
                let verbose =
                    matches!(mode, ExplainMode::Extended | ExplainMode::Codegen);
                LogicalPlanBuilder::from(plan)
                    .explain(verbose, false)?
                    .build()
            }
            Statement::SetConfig { key, value } => match (key, value) {
                (Some(key), Some(value)) => Ok(LogicalPlan::Statement(
                    PlanStatement::SetVariable(SetVariable {
                        variable: config_key(key),
                        value: unquote(value),
                    }),
                )),
                _ => not_impl_err!(
                    "SET without a value is not supported; use SET key = value"
                ),
            },
            Statement::ResetConfig { key } => match key {
                Some(key) => Ok(LogicalPlan::Statement(PlanStatement::ResetVariable(
                    ResetVariable {
                        variable: config_key(key),
                    },
                ))),
                None => not_impl_err!("RESET without a key is not supported"),
            },
            Statement::CreateView(view) => {
                if view.if_not_exists {
                    return not_impl_err!("CREATE VIEW IF NOT EXISTS is not supported");
                }
                if view.kind == ViewKind::GlobalTemporary {
                    return not_impl_err!(
                        "CREATE GLOBAL TEMPORARY VIEW is not supported"
                    );
                }
                let name = table_reference(&view.name)?;
                if view.or_replace
                    && view.kind == ViewKind::Temporary
                    && let Ok(existing) = self.context.get_table_source(name.clone())
                    && existing.table_type() != TableType::View
                {
                    // Spark keeps temporary views in their own namespace, so a
                    // temporary view never replaces a table. DataFusion has one
                    // namespace and would deregister the table, and its rows.
                    return plan_err!(
                        "CREATE OR REPLACE TEMPORARY VIEW cannot replace the table {name}"
                    );
                }
                let plan = self.plan_query(&view.query, ctx)?;
                let plan = if view.columns.is_empty() {
                    plan
                } else {
                    let alias = ast::TableAlias {
                        name: None,
                        columns: view.columns.iter().map(|(c, _)| c.clone()).collect(),
                    };
                    self.apply_table_alias(plan, Some(&alias))?
                };
                Ok(LogicalPlan::Ddl(DdlStatement::CreateView(CreateView {
                    name,
                    input: Arc::new(plan),
                    or_replace: view.or_replace,
                    definition: Some(view.query.to_string()),
                    // DataFusion's views already live in the session, which is
                    // what Spark's temporary views are; it cannot execute
                    // `temporary` views.
                    temporary: false,
                })))
            }
            Statement::CreateTable(table) => self.plan_create_table(table, ctx),
            Statement::CreateSchema {
                if_not_exists,
                name,
                ..
            } => Ok(LogicalPlan::Ddl(DdlStatement::CreateCatalogSchema(
                CreateCatalogSchema {
                    schema_name: name
                        .0
                        .iter()
                        .map(normalize_name)
                        .collect::<Vec<_>>()
                        .join("."),
                    if_not_exists: *if_not_exists,
                    schema: Arc::new(DFSchema::empty()),
                },
            ))),
            Statement::Insert(insert) => self.plan_insert(insert, ctx),
            Statement::Drop {
                object_type,
                if_exists,
                name,
                ..
            } => {
                let name = table_reference(name)?;
                let schema = Arc::new(DFSchema::empty());
                match object_type {
                    ObjectType::Table => {
                        Ok(LogicalPlan::Ddl(DdlStatement::DropTable(DropTable {
                            name,
                            if_exists: *if_exists,
                            schema,
                        })))
                    }
                    ObjectType::View => {
                        Ok(LogicalPlan::Ddl(DdlStatement::DropView(DropView {
                            name,
                            if_exists: *if_exists,
                            schema,
                        })))
                    }
                    ObjectType::Schema => not_impl_err!("DROP SCHEMA is not supported"),
                    ObjectType::Function => {
                        not_impl_err!("DROP FUNCTION is not supported")
                    }
                }
            }
            Statement::DescribeTable {
                name,
                partition,
                column,
                ..
            } => {
                if !partition.is_empty() || column.is_some() {
                    return not_impl_err!(
                        "DESCRIBE of a partition or column is not supported"
                    );
                }
                let table = table_reference(name)?;
                self.context.get_table_source(table.clone())?;
                LogicalPlanBuilder::show_columns(table, ColumnsDetail::Describe)?.build()
            }
            Statement::DescribeQuery { query } => {
                let plan = self.plan_query(query, ctx)?;
                LogicalPlanBuilder::describe(Arc::new(plan.schema().as_arrow().clone()))?
                    .build()
            }
            Statement::ShowTables {
                views: false,
                schema: None,
                pattern: None,
            } => LogicalPlanBuilder::show_tables()?.build(),
            Statement::ShowFunctions { pattern } => {
                LogicalPlanBuilder::show_functions(pattern.clone())?.build()
            }
            Statement::ShowColumns {
                table,
                schema: None,
            } => {
                let table = table_reference(table)?;
                self.context.get_table_source(table.clone())?;
                LogicalPlanBuilder::show_columns(table, ColumnsDetail::Basic)?.build()
            }
            Statement::Extension(node) => {
                let planned = self
                    .with_extension_context(ctx, |ext, p| ext.plan_statement(node, p))?;
                planned.ok_or_else(|| {
                    plan_datafusion_err!(
                        "No planner extension can plan the statement {node}"
                    )
                })
            }
            other => not_impl_err!("Statement is not supported: {other}"),
        }
    }

    fn plan_create_table(
        &self,
        table: &CreateTable,
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        if table.like.is_some() {
            return not_impl_err!("CREATE TABLE ... LIKE is not supported");
        }
        if !table.partitioned_by.is_empty() {
            return not_impl_err!("CREATE TABLE ... PARTITIONED BY is not supported");
        }
        let name = table_reference(&table.name)?;
        let fields = table
            .columns
            .iter()
            .map(|c| {
                let data_type = c.data_type.as_ref().ok_or_else(|| {
                    plan_datafusion_err!("Column {} has no type", c.name.value)
                })?;
                Ok(Field::new(
                    c.name.value.clone(),
                    self.convert_data_type(data_type)?,
                    !c.not_null,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let empty = DFSchema::empty();
        let column_defaults = table
            .columns
            .iter()
            .filter_map(|c| c.default.as_ref().map(|d| (c, d)))
            .map(|(c, d)| Ok((c.name.value.clone(), self.plan_expr(d, &empty, ctx)?)))
            .collect::<Result<Vec<_>>>()?;

        let mut options = HashMap::new();
        // Spark reads the `path` option as the location.
        let mut location = table.location.clone();
        for option in &table.options {
            let value = match &option.value {
                Some(ast::Expr::Literal(Literal::String(s))) => s.clone(),
                Some(other) => other.to_string(),
                None => "true".to_string(),
            };
            if !option.key.eq_ignore_ascii_case("path") {
                options.insert(option.key.clone(), value);
            } else if location.replace(value).is_some() {
                return plan_err!(
                    "LOCATION and the path option both set the location of a table; only specify one of them"
                );
            }
        }

        if let Some(location) = location {
            let Some(format) = &table.using else {
                return not_impl_err!(
                    "CREATE TABLE ... LOCATION requires USING <format>"
                );
            };
            if table.query.is_some() {
                return not_impl_err!(
                    "CREATE TABLE ... LOCATION ... AS query is not supported"
                );
            }
            let schema = DFSchema::try_from(Schema::new(fields))?;
            return Ok(LogicalPlan::Ddl(DdlStatement::CreateExternalTable(
                Box::new(
                    CreateExternalTable::builder(
                        name,
                        location,
                        format.value.to_uppercase(),
                        Arc::new(schema),
                    )
                    .with_if_not_exists(table.if_not_exists)
                    .with_or_replace(table.or_replace)
                    .with_options(options)
                    .with_column_defaults(column_defaults.into_iter().collect())
                    .build(),
                ),
            )));
        }
        if table.external {
            return plan_err!("CREATE EXTERNAL TABLE requires a LOCATION");
        }

        let input = match &table.query {
            Some(query) => {
                if !table.columns.is_empty() {
                    return plan_err!(
                        "CREATE TABLE ... AS SELECT cannot also define columns; Spark does not allow a schema in CTAS"
                    );
                }
                self.plan_query(query, ctx)?
            }
            None => LogicalPlan::EmptyRelation(EmptyRelation {
                produce_one_row: false,
                schema: Arc::new(DFSchema::try_from(Schema::new(fields))?),
            }),
        };
        Ok(LogicalPlan::Ddl(DdlStatement::CreateMemoryTable(
            CreateMemoryTable {
                name,
                constraints: Default::default(),
                input: Arc::new(input),
                if_not_exists: table.if_not_exists,
                or_replace: table.or_replace,
                column_defaults,
                temporary: false,
            },
        )))
    }

    fn plan_insert(
        &self,
        insert: &Insert,
        ctx: &mut PlannerContext,
    ) -> Result<LogicalPlan> {
        if !insert.partition.is_empty() {
            return not_impl_err!("INSERT ... PARTITION is not supported");
        }
        if insert.if_not_exists {
            return not_impl_err!("INSERT ... IF NOT EXISTS is not supported");
        }
        let table = table_reference(&insert.table)?;
        let target = self.context.get_table_source(table.clone())?;
        let target_schema = target.schema();
        let source = self.plan_query(&insert.source, ctx)?;
        let source_schema = Arc::clone(source.schema());

        // For each target column, the index of the source column that fills it.
        let mut value_indices: Vec<Option<usize>> =
            vec![None; target_schema.fields().len()];
        let find_target = |name: &str| {
            target_schema
                .fields()
                .iter()
                .position(|f| f.name().eq_ignore_ascii_case(name))
                .ok_or_else(|| {
                    plan_datafusion_err!("Column {name} is not in table {table}")
                })
        };
        if insert.by_name {
            for (i, field) in source_schema.fields().iter().enumerate() {
                let index = find_target(field.name())?;
                if value_indices[index].is_some() {
                    return plan_err!(
                        "Ambiguous column name in the input of INSERT BY NAME: {}",
                        field.name()
                    );
                }
                value_indices[index] = Some(i);
            }
        } else if insert.columns.is_empty() {
            if source_schema.fields().len() != target_schema.fields().len() {
                return plan_err!(
                    "INSERT into {table} needs {} columns, but the query produces {}",
                    target_schema.fields().len(),
                    source_schema.fields().len()
                );
            }
            value_indices = (0..target_schema.fields().len()).map(Some).collect();
        } else {
            if insert.columns.len() != source_schema.fields().len() {
                return plan_err!(
                    "INSERT names {} columns, but the query produces {}",
                    insert.columns.len(),
                    source_schema.fields().len()
                );
            }
            for (i, column) in insert.columns.iter().enumerate() {
                let index = find_target(&column.value)?;
                if value_indices[index].is_some() {
                    return plan_err!("Column {} is named twice in INSERT", column.value);
                }
                value_indices[index] = Some(i);
            }
        }
        let projection = value_indices
            .into_iter()
            .enumerate()
            .map(|(i, source_index)| {
                let target_field = target_schema.field(i);
                let expr = match source_index {
                    Some(s) => {
                        Expr::Column(Column::from(source_schema.qualified_field(s)))
                    }
                    None => target
                        .get_column_default(target_field.name())
                        .cloned()
                        .unwrap_or_else(|| lit(ScalarValue::Null)),
                };
                Ok(expr
                    .cast_to(target_field.data_type(), &source_schema)?
                    .alias(target_field.name()))
            })
            .collect::<Result<Vec<_>>>()?;
        let source = LogicalPlanBuilder::from(source)
            .project(projection)?
            .build()?;
        let op = if insert.overwrite {
            InsertOp::Overwrite
        } else {
            InsertOp::Append
        };
        LogicalPlanBuilder::insert_into(source, table, target, op)?.build()
    }
}

/// The DataFusion configuration key for a Spark configuration key.
fn config_key(key: &str) -> String {
    match key.to_lowercase().as_str() {
        "spark.sql.ansi.enabled" => "datafusion.execution.enable_ansi_mode".to_string(),
        "spark.sql.session.timezone" => "datafusion.execution.time_zone".to_string(),
        _ => key.to_string(),
    }
}

/// A `SET` value without surrounding quotes.
fn unquote(value: &str) -> String {
    let value = value.trim();
    for quote in ['\'', '"', '`'] {
        if value.len() >= 2 && value.starts_with(quote) && value.ends_with(quote) {
            return value[1..value.len() - 1].to_string();
        }
    }
    value.to_string()
}
