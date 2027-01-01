// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! End-to-end tests: Spark SQL parsed and planned by this crate, executed by
//! DataFusion with the Spark functions registered.

#![cfg(feature = "core")]

use std::fmt;
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, IntervalUnit, TimeUnit};
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion::common::{Result, ScalarValue, TableReference};
use datafusion::error::DataFusionError;
use datafusion::execution::SessionStateBuilder;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::SessionContext;
use datafusion_spark::SessionStateBuilderSpark;
use datafusion_spark_sql::ast::{ExtensionNode, Ident, Statement};
use datafusion_spark_sql::parser::{PResult, Parser, ParserExtension, parse_query};
use datafusion_spark_sql::planner::{PlannerExtension, PlanningContext};
use datafusion_spark_sql::session::{SparkSql, SparkSqlContext};

async fn context() -> SessionContext {
    let state = SessionStateBuilder::new()
        .with_default_features()
        .with_spark_features()
        .build();
    let ctx = SessionContext::new_with_state(state);
    for sql in [
        "CREATE TABLE t (a INT, b VARCHAR, c DOUBLE) AS VALUES \
         (1, 'x', 1.5), (2, 'y', NULL), (3, NULL, 3.5), (NULL, 'x', 4.0)",
        "CREATE TABLE u (a INT, d VARCHAR) AS VALUES (1, 'one'), (3, 'three'), (5, 'five')",
        "CREATE TABLE arrays (id INT, xs INT[]) AS VALUES (1, [1, 2]), (2, []), (3, NULL)",
    ] {
        ctx.sql(sql).await.unwrap().collect().await.unwrap();
    }
    ctx
}

async fn run(ctx: &SessionContext, sql: &str) -> String {
    let batches = ctx
        .spark_sql(sql)
        .await
        .unwrap_or_else(|e| panic!("planning {sql}: {e}"))
        .collect()
        .await
        .unwrap_or_else(|e| panic!("running {sql}: {e}"));
    pretty_format_batches(&batches).unwrap().to_string()
}

async fn query(sql: &str) -> String {
    run(&context().await, sql).await
}

async fn types(sql: &str) -> Vec<DataType> {
    let df = context().await.spark_sql(sql).await.unwrap();
    df.schema()
        .fields()
        .iter()
        .map(|f| f.data_type().clone())
        .collect()
}

async fn error(sql: &str) -> String {
    match context().await.spark_sql(sql).await {
        Ok(df) => match df.collect().await {
            Ok(_) => panic!("{sql} should fail"),
            Err(e) => e.to_string(),
        },
        Err(e) => e.to_string(),
    }
}

fn lines(table: &str) -> Vec<&str> {
    table.lines().collect()
}

#[tokio::test]
async fn literal_types() {
    assert_eq!(
        types("SELECT 1, 2147483648, 1.5, 1e3, 7Y, 2S, 3L, 4.0F, 5.0D, 6.5BD, 'a', X'0A', NULL").await,
        vec![
            DataType::Int32,
            DataType::Int64,
            DataType::Decimal128(2, 1),
            DataType::Float64,
            DataType::Int8,
            DataType::Int16,
            DataType::Int64,
            DataType::Float32,
            DataType::Float64,
            DataType::Decimal128(2, 1),
            DataType::Utf8,
            DataType::Binary,
            DataType::Null,
        ]
    );
    assert_eq!(types("SELECT -2147483648").await, vec![DataType::Int32]);
    assert_eq!(
        types("SELECT DATE '2020-01-01', TIMESTAMP_NTZ '2020-01-01 00:00:00'").await,
        vec![
            DataType::Date32,
            DataType::Timestamp(TimeUnit::Microsecond, None)
        ]
    );
}

#[tokio::test]
async fn spark_arithmetic() {
    let result = query("SELECT 5 / 2, 5 DIV 2, 7 % 3").await;
    assert_eq!(
        lines(&result),
        vec![
            "+---------+-----------+---------+",
            "| (5 / 2) | (5 DIV 2) | (7 % 3) |",
            "+---------+-----------+---------+",
            "| 2.5     | 2         | 1       |",
            "+---------+-----------+---------+",
        ]
    );
    assert_eq!(
        types("SELECT 5 / 2, 5 DIV 2").await,
        vec![DataType::Float64, DataType::Int64]
    );
    let result =
        query("SELECT 'a' || 'b' AS s, 1 <=> NULL AS n, NULL <=> NULL AS m").await;
    assert!(result.contains("| ab | false | true |"), "{result}");
    let result = query("SELECT shiftleft(1, 3) AS l, 8 >> 1 AS r, -8 >>> 28 AS u").await;
    assert!(result.contains("| 8 | 4 | 15 |"), "{result}");
}

#[tokio::test]
async fn case_insensitive_names() {
    let result = query("SELECT T.A, B FROM T WHERE A = 1").await;
    assert!(result.contains("| 1 | x |"), "{result}");
}

#[tokio::test]
async fn group_by_ordinal_and_alias() {
    let expected = vec![
        "+---+---+",
        "| k | n |",
        "+---+---+",
        "|   | 1 |",
        "| x | 2 |",
        "| y | 1 |",
        "+---+---+",
    ];
    let result = query("SELECT b AS k, count(*) AS n FROM t GROUP BY 1 ORDER BY 1").await;
    assert_eq!(lines(&result), expected);
    let result = query("SELECT b AS k, count(*) AS n FROM t GROUP BY k ORDER BY k").await;
    assert_eq!(lines(&result), expected);
    let result = query("SELECT b, count(*) FROM t GROUP BY ALL ORDER BY b").await;
    assert_eq!(lines(&result).len(), 7, "{result}");
    let result =
        query("SELECT b, sum(a) AS s FROM t GROUP BY b HAVING s > 1 ORDER BY s DESC")
            .await;
    assert!(
        !result.contains("| x | 1 |") && result.contains("| y | 2 |"),
        "{result}"
    );
}

#[tokio::test]
async fn order_by_nulls_default() {
    let result = query("SELECT a FROM t ORDER BY a").await;
    assert_eq!(lines(&result)[3], "|   |", "{result}");
    let result = query("SELECT a FROM t ORDER BY a DESC").await;
    assert_eq!(lines(&result)[6], "|   |", "{result}");
    let result = query("SELECT a, c FROM t ORDER BY c DESC NULLS FIRST, a").await;
    assert_eq!(lines(&result)[3], "| 2 |     |", "{result}");
}

#[tokio::test]
async fn order_by_column_not_selected() {
    let result = query("SELECT b FROM t WHERE a IS NOT NULL ORDER BY a DESC").await;
    assert_eq!(lines(&result)[3], "|   |", "{result}");
}

#[tokio::test]
async fn values_and_aliases() {
    let result = query("SELECT * FROM VALUES (1, 'a'), (2, 'b')").await;
    assert!(result.contains("| col1 | col2 |"), "{result}");
    let result = query("SELECT x, y FROM VALUES (1, 'a') AS v(x, y)").await;
    assert!(result.contains("| 1 | a |"), "{result}");
    let result = query("VALUES (1, 2) AS t(a, b)").await;
    assert!(result.contains("| a | b |"), "{result}");
    let result = query("SELECT * FROM (SELECT 1, 2) AS s(p, q)").await;
    assert!(result.contains("| p | q |"), "{result}");
}

#[tokio::test]
async fn set_operations_default_to_distinct() {
    let result = query("SELECT 1 AS x UNION SELECT 1 UNION SELECT 2 ORDER BY x").await;
    assert_eq!(lines(&result).len(), 6, "{result}");
    let result = query("SELECT 1 AS x UNION ALL SELECT 1").await;
    assert_eq!(lines(&result).len(), 6, "{result}");
    let result = query("SELECT a FROM t INTERSECT SELECT a FROM u ORDER BY 1").await;
    assert!(
        result.contains("| 1 |") && result.contains("| 3 |"),
        "{result}"
    );
    let result = query("SELECT a FROM u EXCEPT SELECT a FROM t").await;
    assert!(
        result.contains("| 5 |") && !result.contains("| 1 |"),
        "{result}"
    );
}

#[tokio::test]
async fn joins() {
    let result = query("SELECT t.a, d FROM t JOIN u ON t.a = u.a ORDER BY t.a").await;
    assert_eq!(lines(&result).len(), 6, "{result}");
    let result = query("SELECT * FROM t JOIN u USING (a) ORDER BY a").await;
    assert!(result.contains("| a | b | c   | d     |"), "{result}");
    let result = query("SELECT count(*) FROM t LEFT ANTI JOIN u ON t.a = u.a").await;
    assert!(result.contains("| 2 "), "{result}");
    let result = query("SELECT count(*) FROM t LEFT SEMI JOIN u ON t.a = u.a").await;
    assert!(result.contains("| 2 "), "{result}");
    let result = query("SELECT count(*) FROM t, u").await;
    assert!(result.contains("| 12 "), "{result}");
    let result = query("SELECT a, d FROM t NATURAL JOIN u ORDER BY a").await;
    assert!(result.contains("| 3 | three |"), "{result}");
}

#[tokio::test]
async fn subqueries() {
    let result = query("SELECT a FROM t WHERE a IN (SELECT a FROM u) ORDER BY a").await;
    assert_eq!(lines(&result).len(), 6, "{result}");
    let result = query(
        "SELECT a FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.a = t.a) ORDER BY a",
    )
    .await;
    assert_eq!(lines(&result).len(), 6, "{result}");
    let result = query("SELECT (SELECT max(a) FROM u) AS m").await;
    assert!(result.contains("| 5 |"), "{result}");
    let result =
        query("SELECT a, (SELECT max(d) FROM u WHERE u.a = t.a) AS d FROM t WHERE a = 3")
            .await;
    assert!(result.contains("| 3 | three |"), "{result}");
}

#[tokio::test]
async fn windows() {
    let result = query(
        "SELECT a, row_number() OVER (ORDER BY a) AS r, sum(a) OVER w AS s FROM t \
         WHERE a IS NOT NULL WINDOW w AS (ORDER BY a ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) \
         ORDER BY a",
    )
    .await;
    assert!(result.contains("| 3 | 3 | 6 |"), "{result}");
    let result = query(
        "SELECT a FROM t WHERE a IS NOT NULL QUALIFY row_number() OVER (ORDER BY a DESC) = 1",
    )
    .await;
    assert!(result.contains("| 3 |"), "{result}");
}

#[tokio::test]
async fn ctes() {
    let result = query(
        "WITH x AS (SELECT a FROM t WHERE a > 1), y(z) AS (SELECT a * 10 FROM x) \
         SELECT z FROM y ORDER BY z",
    )
    .await;
    assert!(
        result.contains("| 20 |") && result.contains("| 30 |"),
        "{result}"
    );
}

#[tokio::test]
async fn lateral_view_explode() {
    let result =
        query("SELECT id, x FROM arrays LATERAL VIEW explode(xs) e AS x ORDER BY id, x")
            .await;
    assert_eq!(lines(&result).len(), 6, "{result}");
    let result = query(
        "SELECT id, e.x FROM arrays LATERAL VIEW OUTER explode(xs) e AS x ORDER BY id, x",
    )
    .await;
    assert_eq!(lines(&result).len(), 8, "{result}");
}

#[tokio::test]
async fn grouping_sets() {
    let result =
        query("SELECT b, count(*) AS n FROM t GROUP BY ROLLUP (b) ORDER BY b, n").await;
    assert!(
        result.contains("|   | 1 |") && result.contains("|   | 4 |"),
        "{result}"
    );
    let result = query(
        "SELECT b, count(*) AS n FROM t GROUP BY GROUPING SETS ((b), ()) ORDER BY n DESC",
    )
    .await;
    assert!(lines(&result)[3].contains("| 4 |"), "{result}");
}

#[tokio::test]
async fn expressions() {
    let result = query(
        "SELECT CASE WHEN a > 1 THEN 'big' ELSE 'small' END AS s, a BETWEEN 1 AND 2 AS bt, \
         b LIKE 'x%' AS l, b RLIKE '^y' AS r, CAST(a AS STRING) AS cs, a::BIGINT AS dc \
         FROM t WHERE a = 2",
    )
    .await;
    assert!(
        result.contains("| big | true | false | true | 2  | 2  |"),
        "{result}"
    );
    let result = query(
        "SELECT EXTRACT(YEAR FROM DATE '2024-03-05') AS y, SUBSTRING('spark' FROM 2 FOR 3) AS s, \
         TRIM(BOTH 'x' FROM 'xxaxx') AS t, POSITION('a' IN 'spark') AS p",
    )
    .await;
    assert!(result.contains("| 2024 | par | a | 3 |"), "{result}");
    let result = query(
        "SELECT array(1, 2, 3)[0] AS e, named_struct('k', 1).k AS f, (1 AS x, 2 AS y).y AS g, \
         STRUCT(a, b AS bb).bb AS h FROM t WHERE a = 1",
    )
    .await;
    assert!(result.contains("| 1 | 1 | 2 | x |"), "{result}");
    let result =
        query("SELECT (a, b) IN ((1, 'x'), (2, 'z')) AS m FROM t ORDER BY a NULLS LAST")
            .await;
    assert!(lines(&result)[3].contains("true"), "{result}");
}

#[tokio::test]
async fn intervals() {
    assert_eq!(
        types("SELECT INTERVAL '1' YEAR, INTERVAL 1 DAY 2 HOURS").await,
        vec![
            DataType::Interval(IntervalUnit::YearMonth),
            DataType::Duration(TimeUnit::Microsecond),
        ]
    );
}

#[tokio::test]
async fn pipe_operators() {
    let result =
        query("FROM t |> WHERE a > 1 |> SELECT a, b |> ORDER BY a DESC |> LIMIT 1").await;
    assert!(result.contains("| 3 |   |"), "{result}");
    let result = query("TABLE u |> AGGREGATE count(*) AS n").await;
    assert!(result.contains("| 3 |"), "{result}");
}

#[tokio::test]
async fn statements() {
    let ctx = context().await;
    run(&ctx, "CREATE TEMPORARY VIEW v AS SELECT a + 1 AS a1 FROM t").await;
    let result = run(&ctx, "SELECT max(a1) FROM v").await;
    assert!(result.contains("| 4 "), "{result}");
    run(&ctx, "CREATE TABLE w AS SELECT a FROM u WHERE a > 1").await;
    run(&ctx, "INSERT INTO w VALUES (7)").await;
    let result = run(&ctx, "SELECT count(*) FROM w").await;
    assert!(result.contains("| 3 "), "{result}");
    run(&ctx, "DROP TABLE w").await;
    run(&ctx, "SET spark.sql.session.timeZone = 'UTC'").await;
    assert_eq!(
        ctx.state()
            .config_options()
            .execution
            .time_zone
            .as_ref()
            .map(|t| t.to_string()),
        Some("UTC".to_string())
    );
    let result = run(&ctx, "EXPLAIN SELECT a FROM t").await;
    assert!(result.contains("logical_plan"), "{result}");
}

#[tokio::test]
async fn clear_errors() {
    assert!(
        error("SELECT nope FROM t")
            .await
            .contains("Cannot resolve column `nope`")
    );
    assert!(
        error("SELECT * FROM t TABLESAMPLE (10 PERCENT)")
            .await
            .contains("TABLESAMPLE")
    );
    assert!(
        error("SELECT a, count(*) FROM t")
            .await
            .contains("GROUP BY")
    );
    assert!(
        error("SELECT nofunc(1)")
            .await
            .contains("Unknown function `nofunc`")
    );
}

// ---------------------------------------------------------------------------
// Extensions
// ---------------------------------------------------------------------------

/// `SHOW ROW COUNT table`: a statement added by an extension.
#[derive(Debug, Clone, PartialEq)]
struct ShowRowCount(Ident);

impl fmt::Display for ShowRowCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SHOW ROW COUNT {}", self.0)
    }
}

#[derive(Debug)]
struct RowCountParser;

impl ParserExtension for RowCountParser {
    fn parse_statement(&self, p: &mut Parser<'_>) -> PResult<Option<Statement>> {
        if !p.eat_keywords(&["SHOW", "ROW", "COUNT"]) {
            return Ok(None);
        }
        let table = p.parse_ident()?;
        Ok(Some(Statement::Extension(ExtensionNode::new(
            ShowRowCount(table),
        ))))
    }
}

#[derive(Debug)]
struct RowCountPlanner;

impl PlannerExtension for RowCountPlanner {
    fn table_references(&self, node: &ExtensionNode) -> Vec<TableReference> {
        match node.downcast_ref::<ShowRowCount>() {
            Some(ShowRowCount(table)) => {
                vec![TableReference::bare(table.value.to_lowercase())]
            }
            None => vec![],
        }
    }

    fn plan_statement(
        &self,
        node: &ExtensionNode,
        planner: &dyn PlanningContext,
    ) -> Result<Option<LogicalPlan>> {
        let Some(ShowRowCount(table)) = node.downcast_ref::<ShowRowCount>() else {
            return Ok(None);
        };
        let query = parse_query(&format!("SELECT count(*) AS row_count FROM {table}"))
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        planner.plan_query(&query).map(Some)
    }
}

#[tokio::test]
async fn parser_and_planner_extensions() {
    let ctx = context().await;
    let spark = SparkSql::new()
        .with_parser_extension(Arc::new(RowCountParser))
        .with_planner_extension(Arc::new(RowCountPlanner));
    let statements = spark.parse("SHOW ROW COUNT u").unwrap();
    assert_eq!(statements[0].to_string(), "SHOW ROW COUNT u");
    let batches = spark
        .sql(&ctx, "SHOW ROW COUNT u")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let result = pretty_format_batches(&batches).unwrap().to_string();
    assert!(result.contains("| 3 "), "{result}");
    // The core parser does not know the statement.
    assert!(SparkSql::new().parse("SHOW ROW COUNT u").is_err());
}

/// One row of one column, as text.
async fn scalar(sql: &str) -> String {
    let table = query(sql).await;
    let row = table
        .lines()
        .nth(3)
        .unwrap_or_else(|| panic!("{sql}\n{table}"));
    row.trim_matches(|c| c == '|' || c == ' ').to_string()
}

/// Spark widens a `DECIMAL` mixed with a `FLOAT` or `DOUBLE` to `DOUBLE`,
/// where DataFusion would pick a `DECIMAL`. The cases follow the Spark tests
/// in apache/datafusion#27213.
#[tokio::test]
async fn decimal_mixed_with_double_is_double() {
    // Comparisons do not round the double to a decimal.
    for sql in [
        "SELECT CAST(1e-20 AS DOUBLE) > 0.0",
        "SELECT arrow_cast(1e-20, 'Dictionary(Int32, Float64)') > 0.0",
        "SELECT CAST(1e-20 AS DOUBLE) IN (0.0, CAST(1e-20 AS DOUBLE))",
        "SELECT CAST(1e-20 AS DOUBLE) BETWEEN 0.0 AND 1.0",
        "SELECT CASE CAST(1e-20 AS DOUBLE) WHEN 0.0 THEN false ELSE true END",
    ] {
        assert_eq!(scalar(sql).await, "true", "{sql}");
    }

    // NaN and doubles beyond the decimal's range survive.
    assert_eq!(
        scalar(
            "SELECT count(*) FROM VALUES (CAST(1e20 AS DOUBLE)), (CAST('NaN' AS DOUBLE)) AS t(x) \
             WHERE x > 0.5"
        )
        .await,
        "2"
    );
    assert_eq!(
        scalar(
            "SELECT count(*) FROM VALUES (COALESCE(CAST('NaN' AS DOUBLE), 1.5)), \
             (COALESCE(CAST(1e20 AS DOUBLE), 1.5)), (1.0) AS t(x) WHERE x > 0.5"
        )
        .await,
        "3"
    );

    for (sql, expected) in [
        (
            "SELECT CASE WHEN true THEN CAST(1 AS DOUBLE) ELSE 1.5 END",
            DataType::Float64,
        ),
        (
            "SELECT COALESCE(CAST('NaN' AS DOUBLE), 1.5)",
            DataType::Float64,
        ),
        (
            "SELECT COALESCE(1.5, CAST(NULL AS FLOAT))",
            DataType::Float64,
        ),
        ("SELECT if(true, 1.5, CAST(2 AS DOUBLE))", DataType::Float64),
        ("SELECT 1.5 * CAST(2 AS DOUBLE)", DataType::Float64),
        // Without a FLOAT or DOUBLE, decimals keep Spark's decimal arithmetic.
        ("SELECT 1.5 + 1", DataType::Decimal128(12, 1)),
        (
            "SELECT x FROM (SELECT CAST(1 AS DOUBLE) AS x UNION ALL SELECT 1.5) t",
            DataType::Float64,
        ),
        (
            "SELECT x FROM (SELECT 1.5 AS x INTERSECT SELECT CAST(1.5 AS DOUBLE)) t",
            DataType::Float64,
        ),
        // An explicit cast is kept.
        (
            "SELECT x FROM VALUES (CAST(COALESCE(CAST(1 AS DOUBLE), 1.5) AS DECIMAL(5,2))) AS t(x)",
            DataType::Decimal128(5, 2),
        ),
    ] {
        assert_eq!(types(sql).await, vec![expected], "{sql}");
    }

    // Each VALUES column is widened on its own.
    assert_eq!(
        types(
            "SELECT x, y FROM VALUES (1.25, 1.25), (2.5e0, 2.5), (NULL, NULL) AS t(x, y)"
        )
        .await,
        vec![DataType::Float64, DataType::Decimal128(3, 2)]
    );

    // An insert still casts to the column's type.
    let ctx = context().await;
    run(&ctx, "CREATE TABLE target (x DECIMAL(5,2))").await;
    run(
        &ctx,
        "INSERT INTO target VALUES (COALESCE(CAST(1 AS DOUBLE), 1.5))",
    )
    .await;
    assert!(run(&ctx, "SELECT x FROM target").await.contains("| 1.00 |"));
}

#[tokio::test]
async fn out_of_range_literals_and_table_function_arguments() {
    assert!(
        error("SELECT 1e999")
            .await
            .contains("out of range for DOUBLE")
    );
    assert!(
        error("SELECT 1e39F")
            .await
            .contains("out of range for FLOAT")
    );
    // `generate_series` takes BIGINTs, and Spark types `1` as an INT.
    assert_eq!(
        lines(&query("SELECT value FROM generate_series(1, 3L, 1)").await)[3..6],
        ["| 1     |", "| 2     |", "| 3     |"]
    );
}

/// The rows of a query's result, without the table borders.
async fn rows(sql: &str) -> Vec<String> {
    let table = query(sql).await;
    let lines = lines(&table);
    lines[1..lines.len() - 1]
        .iter()
        .filter(|line| !line.starts_with('+'))
        .map(|line| {
            let cells: Vec<_> =
                line.trim_matches('|').split('|').map(str::trim).collect();
            cells.join(",")
        })
        .collect()
}

#[tokio::test]
async fn insert_by_name_rejects_duplicate_columns() {
    let ctx = context().await;
    run(&ctx, "CREATE TABLE trg(a INT, b INT) USING parquet").await;
    let err = ctx
        .spark_sql("INSERT INTO trg BY NAME SELECT 1 AS a, 2 AS A")
        .await
        .unwrap_err();
    assert!(err.to_string().contains("Ambiguous column name"), "{err}");
    let count = run(&ctx, "SELECT count(*) AS n FROM trg").await;
    assert_eq!(lines(&count)[3], "| 0 |");

    run(&ctx, "INSERT INTO trg BY NAME SELECT 1 AS B, 2 AS A").await;
    let table = run(&ctx, "SELECT * FROM trg").await;
    assert_eq!(lines(&table)[3], "| 2 | 1 |");
}

#[tokio::test]
async fn path_option_is_the_table_location() {
    let file = std::env::temp_dir().join(format!(
        "datafusion_spark_sql_path_option_{}.json",
        std::process::id()
    ));
    std::fs::write(&file, "{\"v\":42}\n").unwrap();
    let path = file.display();
    let ctx = context().await;
    for (table, options) in [
        ("e1", format!("OPTIONS (path '{path}')")),
        ("e2", format!("OPTIONS (PATH '{path}')")),
        ("e3", format!("LOCATION '{path}'")),
        ("e5", format!("OPTIONS ('path' '{path}')")),
        ("e6", format!("OPTIONS ('path' = '{path}')")),
    ] {
        run(
            &ctx,
            &format!("CREATE TABLE {table}(v INT) USING json {options}"),
        )
        .await;
        let result = run(&ctx, &format!("SELECT * FROM {table}")).await;
        assert_eq!(lines(&result)[3], "| 42 |", "{options}");
    }
    let err = ctx
        .spark_sql(&format!(
            "CREATE TABLE e4(v INT) USING json OPTIONS (path '{path}') LOCATION '{path}'"
        ))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("only specify one"), "{err}");
    std::fs::remove_file(&file).unwrap();
}

#[tokio::test]
async fn decimal_and_double_compare_as_double_everywhere() {
    assert_eq!(
        rows(
            "SELECT 1e-20 IS NOT DISTINCT FROM 0.0 AS a, 1e-20 <=> 0.0 AS b, \
             1e-20 IS DISTINCT FROM 0.0 AS c, 1e-20 IN (SELECT 0.0) AS d, \
             0.0 IN (SELECT 1e-20) AS e, 0.0 NOT IN (SELECT 1e-20) AS f, \
             (1, 1e-20) IN ((1, 0.0)) AS g"
        )
        .await,
        ["a,b,c,d,e,f,g", "false,false,true,false,false,true,false"]
    );
    for join in ["JOIN", "NATURAL JOIN"] {
        let using = if join == "JOIN" { "USING (k)" } else { "" };
        let sql = format!(
            "SELECT count(*) AS n FROM (SELECT 1e-20 AS k) l {join} (SELECT 0.0 AS k) r {using}"
        );
        assert_eq!(rows(&sql).await, ["n", "0"], "{sql}");
    }
    // The key keeps the type of the side it comes from. A full join widens it.
    let join = |kind: &str| {
        format!(
            "SELECT k FROM (SELECT 1.0 AS k) l {kind} JOIN (SELECT 1e0 AS k) r USING (k)"
        )
    };
    assert_eq!(types(&join("INNER")).await, [DataType::Decimal128(2, 1)]);
    assert_eq!(types(&join("RIGHT")).await, [DataType::Float64]);
    assert_eq!(types(&join("FULL")).await, [DataType::Float64]);
    assert_eq!(rows(&join("INNER")).await, ["k", "1.0"]);
}

#[tokio::test]
async fn row_in_list_compares_null_fields_as_equal() {
    assert_eq!(
        rows(
            "SELECT (1, CAST(NULL AS INT)) IN ((1, CAST(NULL AS INT))) AS a, \
             (1, CAST(NULL AS INT)) NOT IN ((1, 2)) AS b, \
             (1, NULL) IN ((1, 2)) AS c, (1, NULL) IN ((2, 3), (1, NULL)) AS d"
        )
        .await,
        ["a,b,c,d", "true,true,false,true"]
    );
}

#[tokio::test]
async fn names_that_differ_in_case_are_ambiguous() {
    for sql in [
        "SELECT id FROM (SELECT 1 AS id) l CROSS JOIN (SELECT 2 AS ID) r",
        "SELECT a FROM (SELECT 1 AS a, 2 AS A) t",
        "SELECT t.a FROM (SELECT 1 AS a, 2 AS A) t",
        "SELECT 1 FROM (SELECT 1 AS id) l CROSS JOIN (SELECT 2 AS ID) r \
         WHERE EXISTS (SELECT 1 FROM u WHERE a = id)",
        // The key of the first join is one column, and `c.k` is another.
        "SELECT k FROM (SELECT 1 AS k) a JOIN (SELECT 1 AS k) b USING (k) \
         JOIN (SELECT 3 AS k) c ON true",
        // The key is an ordinary column outside the query.
        "SELECT k FROM (SELECT k, a.k FROM (SELECT 1 AS k) a JOIN (SELECT 1 AS k) b USING (k))",
    ] {
        let err = error(sql).await;
        assert!(err.contains("is ambiguous"), "{sql}: {err}");
    }
    // A select alias comes before the input for ORDER BY.
    assert_eq!(
        rows("SELECT l.id AS id FROM (SELECT 1 AS id) l, (SELECT 2 AS id) r ORDER BY id")
            .await,
        ["id", "1"]
    );
}

#[tokio::test]
async fn using_joins_expose_one_key() {
    let l = "(SELECT 0 AS a, 1 AS k) l";
    let r = "(SELECT 2 AS k, 9 AS b) r";
    for (sql, expected) in [
        (
            format!(
                "SELECT k, l.k AS lk, r.k AS rk FROM {l} FULL JOIN {r} USING (k) ORDER BY k"
            ),
            vec!["k,lk,rk", "1,1,", "2,,2"],
        ),
        (
            format!("SELECT * FROM {l} FULL JOIN {r} USING (k) ORDER BY k"),
            vec!["k,a,b", "1,0,", "2,,9"],
        ),
        (
            format!("SELECT * FROM {l} NATURAL FULL JOIN {r} ORDER BY k"),
            vec!["k,a,b", "1,0,", "2,,9"],
        ),
        (
            format!("SELECT * FROM {l} NATURAL RIGHT JOIN {r}"),
            vec!["k,a,b", "2,,9"],
        ),
        (
            format!("SELECT k, l.k FROM {l} LEFT JOIN {r} USING (k)"),
            vec!["k,k", "1,1"],
        ),
        (
            format!(
                "SELECT k, count(*) AS n FROM {l} FULL JOIN {r} USING (k) GROUP BY k ORDER BY k"
            ),
            vec!["k,n", "1,1", "2,1"],
        ),
        (
            "WITH l AS (SELECT 0 AS a, 1 AS k), r AS (SELECT 2 AS k, 9 AS b) \
             SELECT x.* FROM (l FULL JOIN r USING (k)) x ORDER BY x.k"
                .to_string(),
            vec!["k,a,b", "1,0,", "2,,9"],
        ),
        (
            format!("SELECT * EXCEPT (k) FROM {l} RIGHT JOIN {r} USING (k)"),
            vec!["a,b", ",9"],
        ),
        (
            format!("SELECT * FROM {l} LEFT SEMI JOIN (SELECT 1 AS k) s USING (k)"),
            vec!["k,a", "1,0"],
        ),
        (
            "SELECT * FROM (SELECT 0 AS a, 1 AS k, 2 AS j) l \
             LEFT ANTI JOIN (SELECT 5 AS k, 2 AS j) s USING (j, k)"
                .to_string(),
            vec!["j,k,a", "2,1,0"],
        ),
        (
            format!(
                "SELECT *, l.k AS lk FROM {l} JOIN (SELECT 1 AS k, 3 AS c) m USING (k) \
                 LEFT SEMI JOIN (SELECT 3 AS c) s USING (c)"
            ),
            vec!["c,k,a,lk", "3,1,0,1"],
        ),
        (
            "SELECT * FROM (SELECT 1 AS K) l JOIN (SELECT 1 AS k) r USING (k)"
                .to_string(),
            vec!["K", "1"],
        ),
        (
            "SELECT *, a.k AS ak, b.k AS bk, c.k AS ck FROM (SELECT 1 AS k) a \
             FULL JOIN (SELECT 2 AS k) b USING (k) \
             FULL JOIN (SELECT 2 AS k, 7 AS z) c USING (k) ORDER BY k"
                .to_string(),
            vec!["k,z,ak,bk,ck", "1,,1,,", "2,7,,2,2"],
        ),
        (
            format!("FROM {l} |> FULL JOIN {r} USING (k) |> ORDER BY k"),
            vec!["k,a,b", "1,0,", "2,,9"],
        ),
        (
            format!("FROM {l} |> RIGHT JOIN {r} USING (k) |> DROP k"),
            vec!["a,b", ",9"],
        ),
        (
            format!("FROM {l} |> RIGHT JOIN {r} USING (k) |> SET k = 5"),
            vec!["k,a,b", "5,,9"],
        ),
        (
            format!("FROM {l} |> RIGHT JOIN {r} USING (k) |> EXTEND r.k + 1 AS c"),
            vec!["k,a,b,c", "2,,9,3"],
        ),
        (
            format!("FROM {l} |> RIGHT JOIN {r} USING (k) |> AS x |> SELECT x.k"),
            vec!["k", "2"],
        ),
        (
            format!(
                "SELECT k FROM {l} RIGHT JOIN {r} USING (k) \
                 WHERE EXISTS (SELECT 1 FROM (SELECT 2 AS j) s WHERE j = k)"
            ),
            vec!["k", "2"],
        ),
    ] {
        assert_eq!(rows(&sql).await, expected, "{sql}");
    }
}

#[tokio::test]
async fn natural_join_without_shared_names_keeps_its_type() {
    assert_eq!(
        rows(
            "SELECT a, b FROM (SELECT 1 AS a) l \
             NATURAL LEFT JOIN (SELECT 2 AS b WHERE false) r"
        )
        .await,
        ["a,b", "1,"]
    );
}

#[tokio::test]
async fn grouping_set_products_are_limited() {
    let columns: Vec<String> = (0..13).map(|i| format!("{i} AS c{i}")).collect();
    let from = format!("FROM (SELECT {}) t", columns.join(", "));
    let names = |range: std::ops::Range<usize>| {
        range
            .map(|i| format!("c{i}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let err = error(&format!(
        "SELECT count(*) {from} GROUP BY CUBE({}), CUBE({})",
        names(0..7),
        names(7..13)
    ))
    .await;
    assert!(err.contains("grouping sets"), "{err}");
    let cube = format!("CUBE({})", names(0..12));
    let err = error(&format!(
        "SELECT count(*) {from} GROUP BY GROUPING SETS ({cube}, {cube})"
    ))
    .await;
    assert!(err.contains("grouping sets"), "{err}");
    // 4,096 grouping sets is allowed.
    let sql = format!(
        "SELECT count(*) {from} GROUP BY CUBE({}), CUBE({})",
        names(0..6),
        names(6..12)
    );
    context().await.spark_sql(&sql).await.unwrap();
}

#[tokio::test]
async fn extreme_literals_are_errors() {
    for sql in [
        "SELECT 1e-2147483648BD",
        "SELECT 1e2147483647BD",
        "SELECT 0e2147483647BD",
        "SELECT 1e38BD",
        "SELECT 1e-39BD",
        "SELECT X'中'",
        "SELECT X'+F'",
    ] {
        let err = error(sql).await;
        assert!(
            err.contains("DECIMAL precision") || err.contains("Invalid hex"),
            "{sql}: {err}"
        );
    }
    assert_eq!(
        types("SELECT 1e37BD, 0e10BD, 0BD, 0.00BD, 0e-5BD, 0.0e3BD").await,
        [
            DataType::Decimal128(38, 0),
            DataType::Decimal128(11, 0),
            DataType::Decimal128(1, 0),
            DataType::Decimal128(2, 2),
            DataType::Decimal128(5, 5),
            DataType::Decimal128(3, 0),
        ]
    );
}

#[tokio::test]
async fn except_all_and_intersect_all_are_not_supported() {
    for op in ["EXCEPT ALL", "MINUS ALL", "INTERSECT ALL"] {
        let err = error(&format!(
            "SELECT x FROM VALUES (1), (1) AS l(x) {op} SELECT 1"
        ))
        .await;
        assert!(err.contains("not supported"), "{op}: {err}");
    }
}

#[tokio::test]
async fn count_distinct_star_counts_distinct_rows() {
    assert_eq!(
        rows("SELECT count(DISTINCT *) AS n FROM VALUES (1), (2), (2), (NULL) AS t(a)")
            .await,
        ["n", "2"]
    );
    assert_eq!(
        rows("SELECT count(*) AS n FROM VALUES (1), (2), (NULL) AS t(a)").await,
        ["n", "3"]
    );
}

#[tokio::test]
async fn map_of_two_arrays_has_one_entry() {
    assert_eq!(
        rows("SELECT cardinality(map(array(1, 2), array(3, 4))) AS n").await,
        ["n", "1"]
    );
}

#[tokio::test]
async fn recursive_ctes_are_not_supported() {
    for sql in [
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 3) SELECT n FROM r",
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM R) SELECT n FROM r",
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT (SELECT max(n) FROM r)) SELECT n FROM r",
        // Also if there is a table of that name, as in Spark.
        "WITH RECURSIVE t AS (SELECT a FROM t) SELECT a FROM t",
    ] {
        let err = error(sql).await;
        assert!(err.contains("recursive CTE"), "{sql}: {err}");
    }
    for (sql, expected) in [
        (
            "WITH RECURSIVE r AS (SELECT 1 AS n UNION SELECT 1) SELECT n FROM r",
            "1",
        ),
        (
            "WITH RECURSIVE r AS (WITH r AS (SELECT 5 AS n) SELECT n FROM r) SELECT n FROM r",
            "5",
        ),
        (
            "WITH RECURSIVE r AS (SELECT 1 AS n), s AS (SELECT n + 1 AS n FROM r) SELECT n FROM s",
            "2",
        ),
    ] {
        assert_eq!(rows(sql).await, ["n", expected], "{sql}");
    }
}

#[tokio::test]
async fn order_by_resolves_names_in_the_output_first() {
    let t = "FROM VALUES (1, 30), (2, 10), (3, 20) t(a, b)";
    for (select, expected) in [
        (
            "SELECT b AS a, a AS src {t} ORDER BY abs(a)",
            ["10,2", "20,3", "30,1"],
        ),
        (
            "SELECT -b AS a, a AS src {t} ORDER BY a + a, t.b",
            ["-30,1", "-20,3", "-10,2"],
        ),
        (
            "SELECT -b AS a, a AS src {t} ORDER BY abs(t.a)",
            ["-30,1", "-10,2", "-20,3"],
        ),
        // The input column is not selected, and its name is an alias.
        (
            "SELECT -b AS a, 0 AS z {t} ORDER BY abs(t.a)",
            ["-30,0", "-10,0", "-20,0"],
        ),
        (
            "SELECT DISTINCT b AS a, a AS src {t} ORDER BY abs(a)",
            ["10,2", "20,3", "30,1"],
        ),
        (
            "SELECT b AS a, a AS src {t} SORT BY abs(a)",
            ["10,2", "20,3", "30,1"],
        ),
        (
            "SELECT -b AS a, count(*) AS c {t} GROUP BY b ORDER BY abs(a)",
            ["-10,1", "-20,1", "-30,1"],
        ),
        (
            "SELECT a, sum(b) AS b {t} GROUP BY a ORDER BY abs(b)",
            ["2,10", "3,20", "1,30"],
        ),
        (
            "SELECT a, sum(b) AS b {t} GROUP BY a ORDER BY sum(b)",
            ["2,10", "3,20", "1,30"],
        ),
        (
            "SELECT b AS a, row_number() OVER (ORDER BY a) AS r {t} ORDER BY -int(r)",
            ["20,3", "10,2", "30,1"],
        ),
        (
            "SELECT -a AS a, b {t} ORDER BY named_struct('x', a).x",
            ["-3,20", "-2,10", "-1,30"],
        ),
        // Input columns without a qualifier.
        (
            "SELECT b AS a, a AS src FROM (SELECT * {t}) ORDER BY abs(a)",
            ["10,2", "20,3", "30,1"],
        ),
        (
            "SELECT b AS a, a AS src FROM (SELECT * {t}) ORDER BY a",
            ["10,2", "20,3", "30,1"],
        ),
        (
            "(SELECT b AS a, a AS src FROM (SELECT * {t})) ORDER BY abs(a)",
            ["10,2", "20,3", "30,1"],
        ),
        (
            "FROM (SELECT * {t}) |> SELECT b AS a, a AS src |> ORDER BY a",
            ["10,2", "20,3", "30,1"],
        ),
    ] {
        let sql = select.replace("{t}", t);
        assert_eq!(rows(&sql).await[1..], expected, "{sql}");
    }
    // A field of a selected struct comes before a column of the input.
    for (select, expected) in [
        (
            "SELECT named_struct('a', -a) AS t {t} ORDER BY t.a",
            ["{a: -3}", "{a: -2}", "{a: -1}"],
        ),
        ("SELECT b AS t {t} ORDER BY t.a", ["30", "10", "20"]),
    ] {
        let sql = select.replace("{t}", t);
        assert_eq!(rows(&sql).await[1..], expected, "{sql}");
    }
    let err =
        error("SELECT a AS k, b AS K FROM VALUES (1, 2), (2, 1) t(a, b) ORDER BY K")
            .await;
    assert!(err.contains("ambiguous"), "{err}");
    // Only `l.id` is selected.
    let joined = "SELECT l.id, r.v FROM (SELECT 1 AS id) l, (SELECT 2 AS id, 3 AS v) r ORDER BY id";
    assert_eq!(rows(joined).await, ["id,v", "1,3"]);
    let key = "SELECT k, l.k FROM (SELECT 1 AS k) l JOIN (SELECT 1 AS k) r USING (k) ORDER BY k";
    assert_eq!(rows(key).await, ["k,k", "1,1"]);
}

#[tokio::test]
async fn order_by_does_not_evaluate_the_output_again() {
    let sorted = rows("SELECT rand() AS x FROM range(200) ORDER BY x + 1").await;
    let xs: Vec<f64> = sorted[1..].iter().map(|x| x.parse().unwrap()).collect();
    assert!(xs.is_sorted(), "{xs:?}");
    // The second of two equal expressions. DataFusion's physical plan takes
    // the first one, so this checks the logical plan.
    let df = context()
        .await
        .spark_sql("SELECT rand() AS x, rand() AS y FROM range(200) ORDER BY y")
        .await
        .unwrap();
    let plan = df.logical_plan().to_string();
    assert!(plan.starts_with("Sort: y ASC"), "{plan}");
}

#[tokio::test]
async fn row_in_list_evaluates_the_left_row_once() {
    for list in [
        "(true, 0), (false, 0)",
        "(true, 0), (false, 0), (true, 1), (false, 1)",
    ] {
        let sql = format!(
            "SELECT count(*) AS n FROM range(1000) WHERE (rand() < 0.5D, 0) NOT IN ({list})"
        );
        assert_eq!(rows(&sql).await, ["n", "0"], "{sql}");
    }
}

#[tokio::test]
async fn row_in_list_has_one_type_per_field() {
    for (predicate, expected) in [
        (
            "(1, 9007199254740993BD) IN ((1, 9007199254740992BD), (1, 0D))",
            "true",
        ),
        (
            "(1, 9007199254740993BD) IN ((1, 9007199254740992BD))",
            "false",
        ),
        (
            "((1, 9007199254740993BD)) IN (((1, 9007199254740992BD)), (1, 0D))",
            "true",
        ),
        ("(1, (1e-20, 2)) IN ((1, (0.0, 2)))", "false"),
        ("(1, (1e-20, 2)) IN ((1, (1e-20, 2)))", "true"),
        ("(1, '1') IN ((1, 1))", "true"),
        ("(1 AS x, 2 AS y) IN ((1, 2))", "true"),
        ("(1, 2L) IN ((1L, 2))", "true"),
        ("(1, 2) IN ((NULL, 2), (1, 2.0))", "true"),
    ] {
        assert_eq!(
            rows(&format!("SELECT {predicate} AS hit")).await,
            ["hit", expected],
            "{predicate}"
        );
    }
    // Null fields of columns, with short and long lists.
    for more in ["", ", (7, 'a'), (8, 'b'), (9, 'c'), (10, 'd')"] {
        assert_eq!(
            rows(&format!(
                "SELECT a, (a, b) IN ((3, NULL), (NULL, 'x'){more}) AS m FROM t ORDER BY a"
            ))
            .await,
            ["a,m", ",true", "1,false", "2,false", "3,true"]
        );
    }
    let df = context()
        .await
        .spark_sql("SELECT a FROM t WHERE (a, b) IN ((?, ?))")
        .await
        .unwrap()
        .with_param_values(vec![ScalarValue::from(2i32), ScalarValue::from("y")])
        .unwrap();
    assert_eq!(df.count().await.unwrap(), 1);
}

#[tokio::test]
async fn nested_decimals_and_doubles_compare_as_doubles() {
    assert_eq!(
        rows(
            "SELECT array(1e-20) IN (SELECT array(0.0)) AS a, \
             array(0.0) IN (SELECT array(1e-20)) AS b, \
             array(array(1e-20)) IN (SELECT array(array(0.0))) AS c"
        )
        .await,
        ["a,b,c", "false,false,false"]
    );
    for (left, right) in [
        ("array(1e-20)", "array(0.0)"),
        ("array(0.0)", "array(1e-20)"),
        (
            "named_struct('a', 1, 'b', array(1e-20))",
            "named_struct('a', 1, 'b', array(0.0))",
        ),
    ] {
        let sql = format!(
            "SELECT count(*) AS n FROM (SELECT {left} AS k UNION SELECT {right} AS k) t"
        );
        assert_eq!(rows(&sql).await, ["n", "2"], "{sql}");
    }
    assert_eq!(
        rows("SELECT map('a', 1e-20) AS k UNION ALL SELECT map('a', 0.0)")
            .await
            .len(),
        3
    );
}

#[tokio::test]
async fn map_widens_keys_and_values_separately() {
    let map = |key: DataType, value: DataType| {
        DataType::Map(
            Arc::new(Field::new(
                "entries",
                DataType::Struct(
                    vec![
                        Field::new("key", key, false),
                        Field::new("value", value, true),
                    ]
                    .into(),
                ),
                false,
            )),
            false,
        )
    };
    assert_eq!(
        types("SELECT map(1.5, 'a', CAST(1e-20 AS DOUBLE), 'b')").await,
        [map(DataType::Float64, DataType::Utf8)]
    );
    assert_eq!(
        types("SELECT map('k', 1.5, 'j', CAST(1e-20 AS DOUBLE))").await,
        [map(DataType::Utf8, DataType::Float64)]
    );
    assert_eq!(
        rows(
            "SELECT map(1.5, 'a', CAST(1e-16 AS DOUBLE), 'b', CAST(2e-16 AS DOUBLE), 'c') AS m"
        )
        .await,
        ["m", "{1.5: a, 1e-16: b, 2e-16: c}"]
    );
}

#[tokio::test]
async fn a_table_can_have_the_name_of_the_using_key() {
    let ctx = context().await;
    run(&ctx, "CREATE SCHEMA `中`").await;
    run(&ctx, "CREATE TABLE `中`.__using(k INT) USING parquet").await;
    run(&ctx, "INSERT INTO `中`.__using VALUES (1), (2)").await;
    let result = run(
        &ctx,
        "SELECT * FROM `中`.__using JOIN (SELECT 1 AS k) r USING (k)",
    )
    .await;
    assert_eq!(lines(&result)[3..], ["| 1 |", "+---+"]);
}

#[tokio::test]
async fn interval_overflow_is_an_error() {
    for sql in [
        "SELECT INTERVAL 85070591730234615865843651857942052864 YEAR",
        "SELECT INTERVAL 85070591730234615865843651857942052864 WEEK",
        "SELECT INTERVAL 170141183460469231731687303715884105727 DAY",
        "SELECT INTERVAL '170141183460469231731687303715884105727.9' MICROSECOND",
        "SELECT INTERVAL 170141183460469231731687303715884105727 MONTH 1 MONTH",
        "SELECT INTERVAL 1 MONTH 170141183460469231731687303715884105727 MICROSECOND",
        "SELECT -INTERVAL '-2147483648' MONTH",
        "SELECT -INTERVAL '-9223372036854775808' MICROSECOND",
        "SELECT sum(a) OVER (ORDER BY CAST('2020-01-01' AS TIMESTAMP) RANGE BETWEEN \
         INTERVAL 9223372036854775807 MICROSECOND PRECEDING AND CURRENT ROW) FROM t",
    ] {
        let err = error(sql).await;
        assert!(err.contains("out of range"), "{sql}: {err}");
    }
    assert_eq!(
        types("SELECT INTERVAL '-2147483648' MONTH").await,
        [DataType::Interval(IntervalUnit::YearMonth)]
    );
}

#[tokio::test]
async fn arrays_of_decimals_and_doubles_are_arrays_of_doubles() {
    assert_eq!(
        types("SELECT x FROM VALUES (array(1.5)), (array(CAST('NaN' AS DOUBLE))), (NULL) AS t(x)")
            .await[0]
            .to_string(),
        "List(Float64, field: 'element')"
    );
}

#[tokio::test]
async fn doubled_quotes_are_quotes() {
    assert_eq!(
        rows(
            "SELECT 'it''s' AS a, \"x\"\"y\" AS b, 'a' 'b' AS c, '''' AS d, 'a'\"b\" AS e"
        )
        .await,
        ["a,b,c,d,e", "it's,x\"y,ab,',ab"]
    );
}

#[tokio::test]
async fn select_items_have_spark_names() {
    let sql = "SELECT count(*), sum(a + 1), -sum(a), CAST(1 AS STRING), 'x' || 'y', \
               1 != 2, NOT true, 2L, 3.0D, (1 IS NOT NULL), 'x' LIKE 'y', 1 NOT IN (1, 2), \
               3 BETWEEN 1 AND 2, CASE WHEN true THEN 2 END FROM t";
    assert_eq!(
        rows(sql).await[0],
        "count(1),sum((a + 1)),(- sum(a)),CAST(1 AS STRING),concat(x, y),\
         (NOT (1 = 2)),(NOT true),2,3.0,(1 IS NOT NULL),x LIKE y,(NOT (1 IN (1, 2))),\
         between(3, 1, 2),CASE WHEN true THEN 2 END"
    );
}

#[tokio::test]
async fn casts_written_as_functions() {
    assert_eq!(
        rows(
            "SELECT int('1') + 1, Double(2), string(int(3.7)), date('2020-01-02') AS d, \
              decimal('4.4') AS e, boolean('t') AS f, bigint(NULL) IS NULL AS g"
        )
        .await,
        ["(1 + 1),2,3.7,d,e,f,g", "2,2.0,3,2020-01-02,4,true,true"]
    );
    assert_eq!(
        types("SELECT tinyint(1), smallint(2), int(3), bigint(4), float(5), decimal(6), binary('7')")
            .await,
        vec![
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::Float32,
            DataType::Decimal128(10, 0),
            DataType::Binary,
        ]
    );
    // Spark counts seconds where Arrow counts microseconds.
    for sql in [
        "SELECT timestamp(1700000000)",
        "SELECT timestamp(1.5)",
        "SELECT bigint(timestamp('2020-01-01'))",
        "SELECT double(timestamp('2020-01-01'))",
    ] {
        let err = error(sql).await;
        assert!(err.contains("not supported"), "{sql}: {err}");
    }
    assert!(error("SELECT int(1, 2)").await.contains("WRONG_NUM_ARGS"));
    assert!(error("SELECT int(DISTINCT 1)").await.contains("DISTINCT"));
    // Spark has no function for the other names of types.
    for name in ["long", "integer", "byte", "varchar", "timestamp_ntz"] {
        let err = error(&format!("SELECT {name}(1)")).await;
        assert!(err.contains("Unknown function"), "{name}: {err}");
    }
}

#[tokio::test]
async fn temporary_view_does_not_replace_a_table() {
    let ctx = context().await;
    run(&ctx, "CREATE TABLE keep USING parquet AS SELECT 1 AS x").await;
    let err = ctx
        .spark_sql("CREATE OR REPLACE TEMPORARY VIEW keep AS SELECT 2 AS x")
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("cannot replace the table"),
        "{err}"
    );
    let result = run(&ctx, "SELECT x FROM keep").await;
    assert_eq!(lines(&result)[3], "| 1 |");
    // A view can be replaced by another one.
    run(&ctx, "CREATE OR REPLACE TEMPORARY VIEW v AS SELECT 1 AS x").await;
    run(&ctx, "CREATE OR REPLACE TEMPORARY VIEW v AS SELECT 2 AS x").await;
    let result = run(&ctx, "SELECT x FROM v").await;
    assert_eq!(lines(&result)[3], "| 2 |");
}

#[tokio::test]
async fn window_functions_are_not_allowed_in_window_specs() {
    for sql in [
        "SELECT row_number() OVER w WINDOW w AS (ORDER BY row_number() OVER w)",
        "SELECT row_number() OVER (ORDER BY row_number() OVER ())",
        "SELECT count(*) OVER (PARTITION BY count(*) OVER ()) FROM t",
    ] {
        let err = error(sql).await;
        assert!(
            err.contains("cannot be used in the PARTITION BY"),
            "{sql}: {err}"
        );
    }
}

#[tokio::test]
async fn qualified_star_puts_the_using_key_first() {
    let ctx = context().await;
    run(&ctx, "CREATE TABLE outrows(k INT, a INT) USING parquet").await;
    run(
        &ctx,
        "INSERT INTO outrows SELECT l.* FROM (SELECT 0 AS a, 1 AS k) l \
         JOIN (SELECT 1 AS k) r USING (k)",
    )
    .await;
    let result = run(&ctx, "SELECT k, a FROM outrows").await;
    assert_eq!(lines(&result)[3], "| 1 | 0 |");
    // Both sides keep their key, whatever the join.
    let join = |star: &str, kind: &str| {
        format!(
            "SELECT {star} FROM (SELECT 0 AS a, 1 AS k) l \
             {kind} JOIN (SELECT 5 AS b, 2 AS k) r USING (k) ORDER BY k NULLS LAST"
        )
    };
    for (star, kind, expected) in [
        ("r.*", "LEFT", vec!["| k | b |", "|   |   |"]),
        ("l.*", "LEFT", vec!["| k | a |", "| 1 | 0 |"]),
        ("r.*", "RIGHT", vec!["| k | b |", "| 2 | 5 |"]),
        ("l.*", "RIGHT", vec!["| k | a |", "|   |   |"]),
        ("l.*", "FULL", vec!["| k | a |", "| 1 | 0 |", "|   |   |"]),
        ("r.*", "FULL", vec!["| k | b |", "| 2 | 5 |", "|   |   |"]),
    ] {
        let result = query(&join(star, kind)).await;
        let rows: Vec<_> = lines(&result)
            .into_iter()
            .filter(|l| l.starts_with('|'))
            .collect();
        assert_eq!(rows, expected, "{star} of a {kind} join");
    }
    let chain = "(SELECT 0 AS a, 1 AS k) l JOIN (SELECT 5 AS b, 1 AS k, 7 AS j) m USING (k) \
                 JOIN (SELECT 6 AS c, 7 AS j) n USING (j)";
    for (star, header) in [
        ("l.*", "| k | a |"),
        ("m.*", "| k | j | b |"),
        ("n.*", "| j | c |"),
        ("*", "| j | k | a | b | c |"),
        ("l.*, m.*", "| k | a | k | j | b |"),
    ] {
        let result = query(&format!("SELECT {star} FROM {chain}")).await;
        assert_eq!(lines(&result)[1], header, "{star}");
    }
}

/// Expected results are from Spark 4.2.0.
#[tokio::test]
async fn comma_has_the_precedence_of_join() {
    let result = query(
        "SELECT c.k, a.x FROM (VALUES (1), (2)) a(x), (SELECT 1 AS k WHERE false) b \
         RIGHT JOIN (VALUES (7)) c(k) ON b.k = c.k",
    )
    .await;
    assert_eq!(lines(&result)[3..], ["| 7 |   |", "+---+---+"]);
    // The condition and the `USING` key can refer to any earlier relation.
    let result = query(
        "SELECT count(*) AS n FROM (VALUES (1), (2)) a(k), (VALUES (5)) b(z) \
         JOIN (VALUES (1), (9)) c(k) ON a.k = c.k",
    )
    .await;
    assert_eq!(lines(&result)[3], "| 1 |");
    let result = query(
        "SELECT * FROM (VALUES (1, 2)) a(k, x), (VALUES (3, 4)) b(k2, y) \
         JOIN (VALUES (1, 5)) c(k, z) USING (k)",
    )
    .await;
    assert_eq!(lines(&result)[1], "| k | x | k2 | y | z |");
    assert_eq!(lines(&result)[3], "| 1 | 2 | 3  | 4 | 5 |");
}

/// Expected results are from Spark 4.2.0.
#[tokio::test]
async fn row_fields_are_named_after_columns() {
    let names = |t: &DataType| match t {
        DataType::Struct(fields) => {
            fields.iter().map(|f| f.name().clone()).collect::<Vec<_>>()
        }
        t => panic!("{t} is not a struct"),
    };
    let result = types(
        "SELECT (A, t.b, a + 1, (a), 1 AS x), struct(A, t.b, a + 1, (a), 1 AS x) FROM t",
    )
    .await;
    assert_eq!(names(&result[0]), ["A", "b", "col3", "a", "x"]);
    assert_eq!(names(&result[1]), ["A", "b", "col3", "a", "x"]);
    let result = types(
        "SELECT (m['x'], s['f'], s.f, arr[0]) FROM \
         (SELECT map('x', 1) AS m, named_struct('f', 1) AS s, array(1) AS arr)",
    )
    .await;
    assert_eq!(names(&result[0]), ["x", "f", "f", "col4"]);
    let result =
        query("SELECT r.a FROM (SELECT (a, b) AS r FROM VALUES (1, 2) t(a, b))").await;
    assert_eq!(lines(&result)[3], "| 1 |");
}

/// Spark compares structs by position, so the names do not matter.
#[tokio::test]
async fn rows_are_compared_by_position() {
    let result = query(
        "SELECT (b, a) = (a, b) AS c1, (b, a) <=> (a, b) AS c2, \
         (b, a) IS DISTINCT FROM (a, b) AS c3, (b, a) IN ((a, b)) AS c4, \
         (a, b) BETWEEN (b, a) AND (b, a) AS c5, (a, b) = (1, 2) AS c6, \
         CASE (b, a) WHEN (a, b) THEN 'same' ELSE 'different' END AS c7 \
         FROM VALUES (1, 2) t(a, b)",
    )
    .await;
    let row: Vec<_> = lines(&result)[3].split('|').map(str::trim).collect();
    assert_eq!(
        row[1..8],
        [
            "false",
            "false",
            "true",
            "false",
            "false",
            "true",
            "different"
        ]
    );
}

#[tokio::test]
async fn set_operations_do_not_match_struct_fields_by_name() {
    for right in ["(b, a)", "struct(b, a)", "(5, 6)"] {
        let err = error(&format!(
            "SELECT (a, b) AS r FROM VALUES (1, 2) t(a, b) \
             UNION ALL SELECT {right} FROM VALUES (1, 2) t(a, b)"
        ))
        .await;
        assert!(err.contains("different field names"), "{err}");
    }
    let result = query(
        "SELECT (a, c) AS r FROM t WHERE a = 1 UNION SELECT (a, c) FROM t WHERE a = 1",
    )
    .await;
    assert_eq!(lines(&result)[3], "| {a: 1, c: 1.5} |");
}

/// Expected results are from Spark 4.2.0.
#[tokio::test]
async fn date_and_interval_arithmetic() {
    let utc = || DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
    let ntz = || DataType::Timestamp(TimeUnit::Microsecond, None);
    for (sql, data_type, value) in [
        (
            "DATE '2020-01-01' + INTERVAL 1 DAY",
            DataType::Date32,
            "2020-01-02",
        ),
        (
            "DATE '2020-01-01' - INTERVAL '1' DAY",
            DataType::Date32,
            "2019-12-31",
        ),
        (
            "DATE '2020-01-01' - INTERVAL '1 day'",
            DataType::Date32,
            "2019-12-31",
        ),
        (
            "DATE '2020-01-01' + -INTERVAL 1 DAY",
            DataType::Date32,
            "2019-12-31",
        ),
        (
            "INTERVAL 2 WEEK + DATE '2020-01-01'",
            DataType::Date32,
            "2020-01-15",
        ),
        (
            "DATE '2020-01-31' + INTERVAL 1 MONTH",
            DataType::Date32,
            "2020-02-29",
        ),
        // Fields smaller than a day make a TIMESTAMP, even for whole days.
        (
            "DATE '2020-01-01' + INTERVAL 24 HOUR",
            utc(),
            "2020-01-02T00:00:00Z",
        ),
        (
            "DATE '2020-01-01' - INTERVAL 1 HOUR",
            utc(),
            "2019-12-31T23:00:00Z",
        ),
        (
            "DATE '2020-01-01' + INTERVAL 1 DAY 2 HOUR",
            utc(),
            "2020-01-02T02:00:00Z",
        ),
        (
            "DATE '2020-01-01' + INTERVAL '1 02' DAY TO HOUR",
            utc(),
            "2020-01-02T02:00:00Z",
        ),
        (
            "TIMESTAMP '2020-01-01 00:00:00' + INTERVAL 1 DAY",
            utc(),
            "2020-01-02T00:00:00Z",
        ),
        (
            "TIMESTAMP_NTZ '2020-01-01 00:00:00' - INTERVAL 1 HOUR",
            ntz(),
            "2019-12-31T23:00:00",
        ),
        (
            "TIMESTAMP_NTZ '2020-01-31 00:00:00' + INTERVAL 1 MONTH",
            ntz(),
            "2020-02-29T00:00:00",
        ),
        (
            "DATE '2020-01-03' - DATE '2020-01-01'",
            DataType::Duration(TimeUnit::Microsecond),
            "PT172800S",
        ),
    ] {
        let sql = format!("SELECT {sql} AS x");
        assert_eq!(types(&sql).await, [data_type], "{sql}");
        let result = query(&sql).await;
        assert_eq!(lines(&result)[3].trim_matches(['|', ' ']), value, "{sql}");
    }
    // The type of the interval does not say whether the result is a DATE.
    let err =
        error("SELECT d + i FROM (SELECT DATE '2020-01-01' AS d, INTERVAL 1 DAY AS i)");
    assert!(err.await.contains("not a literal to a DATE"));
    let result =
        query("SELECT ts + i AS x FROM (SELECT TIMESTAMP '2020-01-01 00:00:00' AS ts, INTERVAL 1 DAY AS i)")
            .await;
    assert!(result.contains("2020-01-02T00:00:00Z"), "{result}");
}

/// Spark adds the days of an interval in local time. Expected results are
/// from Spark 4.2.0, where the clocks go forward on 2020-03-08.
#[tokio::test]
async fn interval_days_follow_the_session_time_zone() {
    let ctx = context().await;
    run(&ctx, "SET TIME ZONE 'America/Los_Angeles'").await;
    for (sql, value) in [
        (
            "TIMESTAMP '2020-03-07 12:00:00' + INTERVAL 1 DAY",
            "2020-03-08T12:00:00-07:00",
        ),
        (
            "TIMESTAMP '2020-03-07 12:00:00' + INTERVAL 24 HOUR",
            "2020-03-08T12:00:00-07:00",
        ),
        (
            "TIMESTAMP '2020-03-09 01:00:00' - INTERVAL 25 HOUR",
            "2020-03-08T00:00:00-08:00",
        ),
    ] {
        let result = run(&ctx, &format!("SELECT {sql} AS x")).await;
        assert!(result.contains(value), "{sql}\n{result}");
    }
    let err = ctx
        .spark_sql("SELECT ts + i FROM (SELECT TIMESTAMP '2020-03-07 12:00:00' AS ts, INTERVAL 1 DAY AS i)")
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("time zone America/Los_Angeles"), "{err}");
}

#[tokio::test]
async fn timestamps_default_to_utc() {
    let spark = types(
        "SELECT CAST('2020-01-01' AS TIMESTAMP), spark_cast('2020-01-01', 'timestamp')",
    )
    .await;
    assert_eq!(
        spark[0],
        DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
    );
    assert_eq!(spark[0], spark[1]);
}

/// Trees just under the parser's height limit plan on the 2 MiB stack of a
/// Tokio worker. DataFusion's own recursion needs more without optimizations,
/// so the trees are smaller then.
#[test]
fn tall_trees_do_not_overflow_the_stack() {
    let height = if cfg!(debug_assertions) { 200 } else { 950 };
    let plan = |sql: String| {
        std::thread::Builder::new()
            .stack_size(2 << 20)
            .spawn(move || {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(async {
                        let state = context().await.state();
                        SparkSql::new().create_logical_plan(&state, &sql).await
                    })
                    .map(|_| ())
            })
            .unwrap()
            .join()
            .unwrap()
            .unwrap()
    };
    plan(format!("SELECT a{} FROM t", " + a".repeat(height)));
    plan(format!(
        "SELECT * FROM t WHERE a = 0{}",
        " OR a = 1".repeat(height)
    ));
    plan(format!("SELECT a{} FROM t", "::int".repeat(height)));
    plan(format!(
        "SELECT a FROM t{}",
        " UNION ALL SELECT a FROM t".repeat(height)
    ));
}

#[tokio::test]
async fn like_any_copies_the_value_only_when_it_is_safe() {
    let result = query(
        "SELECT count(*) AS n FROM range(1000) \
         WHERE (CASE WHEN value % 2 = 0 THEN 'ax' ELSE 'bx' END) LIKE ANY ('a_', 'b_')",
    )
    .await;
    assert_eq!(lines(&result)[3], "| 1000 |");
    // Each pattern would draw its own random number, and miss some rows.
    let err = error(
        "SELECT count(*) FROM range(1000) \
         WHERE (CASE WHEN rand() < 0.5D THEN 'ax' ELSE 'bx' END) LIKE ANY ('a_', 'b_')",
    )
    .await;
    assert!(err.contains("non-deterministic"), "{err}");
    // One pattern does not copy the value.
    query("SELECT 'a' LIKE ANY (CASE WHEN rand() < 0.5D THEN 'a' ELSE 'b' END)").await;
    // The value is not copied into each pattern at every level.
    let mut sql = "'x'".to_string();
    for _ in 0..20 {
        sql = format!("CAST({sql} LIKE ANY ('x', 'y') AS STRING)");
    }
    let err = error(&format!("SELECT {sql}")).await;
    assert!(err.contains("not supported"), "{err}");
}

#[tokio::test]
async fn pipe_set_assignments_see_earlier_ones() {
    let result = query("FROM VALUES (1, 0) AS t(a, b) |> SET a = a + 1, b = a").await;
    assert_eq!(lines(&result)[3], "| 2 | 2 |");
}

#[tokio::test]
async fn rollup_size_is_checked_before_expanding() {
    let columns = vec!["a"; 10_000].join(", ");
    let err = error(&format!(
        "SELECT count(*) FROM VALUES (1) t(a) GROUP BY ROLLUP({columns})"
    ))
    .await;
    assert!(err.contains("grouping sets"), "{err}");
}

#[tokio::test]
async fn parenthesized_ordinals_are_ordinals() {
    let result =
        query("SELECT x FROM VALUES (1), (2) AS t(x) ORDER BY (1), x DESC LIMIT 1").await;
    assert_eq!(lines(&result)[3], "| 1 |");
    let result =
        query("FROM VALUES (1), (2) AS t(x) |> ORDER BY 1, x DESC |> LIMIT 1").await;
    assert_eq!(lines(&result)[3], "| 1 |");
    let result =
        query("FROM VALUES (2, 1), (1, 2) AS t(x, y) |> ORDER BY (2) DESC").await;
    assert_eq!(lines(&result)[3], "| 1 | 2 |");
}
