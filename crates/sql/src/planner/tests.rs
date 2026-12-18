// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Plans for representative queries, against a [`ContextProvider`] test
//! double with two tables and the DataFusion and Spark functions.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Schema};
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::context::SessionState;
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, TableReference, plan_datafusion_err};
use datafusion_expr::logical_plan::builder::LogicalTableSource;
use datafusion_expr::planner::{ContextProvider, ExprPlanner};
use datafusion_expr::{AggregateUDF, HigherOrderUDF, ScalarUDF, TableSource, WindowUDF};
use datafusion_spark::SessionStateBuilderSpark;

use super::SparkSqlPlanner;
use crate::parser::parse_statement;

struct TestContext {
    state: SessionState,
    tables: HashMap<String, Arc<dyn TableSource>>,
}

impl TestContext {
    fn new() -> Self {
        let state = SessionStateBuilder::new()
            .with_default_features()
            .with_spark_features()
            .build();
        let table = |fields: Vec<Field>| -> Arc<dyn TableSource> {
            Arc::new(LogicalTableSource::new(Arc::new(Schema::new(fields))))
        };
        let mut tables = HashMap::new();
        tables.insert(
            "t".to_string(),
            table(vec![
                Field::new("a", DataType::Int32, true),
                Field::new("b", DataType::Utf8, true),
            ]),
        );
        tables.insert(
            "u".to_string(),
            table(vec![
                Field::new("a", DataType::Int32, true),
                Field::new("c", DataType::Float64, true),
            ]),
        );
        Self { state, tables }
    }
}

impl ContextProvider for TestContext {
    fn get_table_source(&self, name: TableReference) -> Result<Arc<dyn TableSource>> {
        self.tables
            .get(name.table())
            .cloned()
            .ok_or_else(|| plan_datafusion_err!("Table or view not found: {name}"))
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

    fn get_variable_type(&self, _: &[String]) -> Option<DataType> {
        None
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

fn plan(sql: &str) -> String {
    let context = TestContext::new();
    let statement = parse_statement(sql).unwrap();
    SparkSqlPlanner::new(&context)
        .statement_to_plan(&statement)
        .unwrap_or_else(|e| panic!("planning {sql}: {e}"))
        .display_indent()
        .to_string()
}

fn plan_error(sql: &str) -> String {
    let context = TestContext::new();
    let statement = parse_statement(sql).unwrap();
    SparkSqlPlanner::new(&context)
        .statement_to_plan(&statement)
        .unwrap_err()
        .to_string()
}

#[test]
fn filter_and_projection() {
    assert_eq!(
        plan("SELECT A + 1, b AS B2 FROM T WHERE a > 1"),
        "Projection: t.a + Int32(1) AS (A + 1), t.b AS B2\
         \n  Filter: t.a > Int32(1)\
         \n    TableScan: t"
    );
}

#[test]
fn division_is_fractional() {
    assert_eq!(
        plan("SELECT a / 2, a DIV 2 FROM t"),
        "Projection: CAST(t.a AS Float64) / CAST(Int32(2) AS Float64) AS (a / 2), \
         CAST(t.a AS Int64) / CAST(Int32(2) AS Int64) AS (a DIV 2)\
         \n  TableScan: t"
    );
}

#[test]
fn group_by_alias_and_having_alias() {
    assert_eq!(
        plan(
            "SELECT b AS k, count(*) AS n FROM t GROUP BY k HAVING n > 1 ORDER BY 2 DESC"
        ),
        "Sort: n DESC NULLS LAST\
         \n  Projection: t.b AS k, count(Int64(1)) AS n\
         \n    Filter: count(Int64(1)) > Int32(1)\
         \n      Aggregate: groupBy=[[t.b]], aggr=[[count(Int64(1))]]\
         \n        TableScan: t"
    );
}

#[test]
fn values_use_spark_column_names() {
    assert_eq!(
        plan("SELECT * FROM VALUES (1, 'a') AS v"),
        "Projection: v.col1, v.col2\
         \n  SubqueryAlias: v\
         \n    Projection: column1 AS col1, column2 AS col2\
         \n      Values: (Int32(1), Utf8(\"a\"))"
    );
}

#[test]
fn union_without_quantifier_is_distinct() {
    assert_eq!(
        plan("SELECT a FROM t UNION SELECT a FROM u"),
        "Distinct:\
         \n  Union\
         \n    Projection: t.a\
         \n      TableScan: t\
         \n    Projection: u.a\
         \n      TableScan: u"
    );
}

#[test]
fn order_by_defaults_to_nulls_first_ascending() {
    assert_eq!(
        plan("SELECT a FROM t ORDER BY a, b DESC"),
        "Projection: t.a\
         \n  Sort: t.a ASC NULLS FIRST, t.b DESC NULLS LAST\
         \n    Projection: t.a, t.b\
         \n      TableScan: t"
    );
}

#[test]
fn correlated_exists() {
    assert_eq!(
        plan("SELECT a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a)"),
        "Projection: t.a\
         \n  Filter: EXISTS (<subquery>)\
         \n    Subquery:\
         \n      Projection: Int32(1) AS 1\
         \n        Filter: u.a = outer_ref(t.a)\
         \n          TableScan: u\
         \n    TableScan: t"
    );
}

#[test]
fn unsupported_syntax_is_named() {
    assert!(
        plan_error("WITH RECURSIVE r AS (SELECT 1) SELECT * FROM r")
            .contains("WITH RECURSIVE")
    );
    assert!(
        plan_error("SELECT * FROM t PIVOT (count(*) FOR b IN ('x'))").contains("PIVOT")
    );
    assert!(plan_error("SELECT a FROM t GROUP BY 3").contains("GROUP BY position 3"));
}
