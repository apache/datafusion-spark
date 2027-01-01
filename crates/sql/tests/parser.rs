// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Parser tests. Each statement is parsed, printed and parsed again: the two
//! trees must be equal, and printing must be stable.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use datafusion_spark_sql::ast::*;
use datafusion_spark_sql::lexer::TokenKind;
use datafusion_spark_sql::parser::{
    PResult, Parser, ParserExtension, parse_expr, parse_sql, parse_sql_with,
    parse_statement,
};

/// Parses `sql`, checks that it round-trips, and returns the printed form.
fn roundtrip(sql: &str) -> String {
    let statement = parse_statement(sql).unwrap_or_else(|e| panic!("{sql}\n{e}"));
    let printed = statement.to_string();
    let reparsed = parse_statement(&printed)
        .unwrap_or_else(|e| panic!("printed SQL did not parse\n{sql}\n{printed}\n{e}"));
    assert_eq!(statement, reparsed, "\n{sql}\n{printed}");
    assert_eq!(printed, reparsed.to_string());
    printed
}

/// Checks that `sql` round-trips and prints as `expected`.
fn canonical(sql: &str, expected: &str) {
    assert_eq!(roundtrip(sql), expected, "\n{sql}");
}

/// Checks that `sql` round-trips and prints unchanged.
fn same(sql: &str) {
    canonical(sql, sql);
}

fn expr(sql: &str) -> Expr {
    parse_expr(sql).unwrap_or_else(|e| panic!("{sql}\n{e}"))
}

#[test]
fn literals() {
    same("SELECT 1, 10Y, 2S, 3L, 1.5, 4.0F, 5.0D, 6.0BD, 1e3, 1.5E-2");
    same("SELECT 'a', TRUE, FALSE, NULL, X'0AFF'");
    canonical(r#"SELECT "hello" 'world'"#, "SELECT 'helloworld'");
    canonical(r"SELECT 'S\'par\'k'", r"SELECT 'S\'par\'k'");
    canonical(r"SELECT r'\n'", r"SELECT '\\n'");
    canonical("SELECT 'it''s'", r"SELECT 'it\'s'");
    canonical("SELECT r'a''b'", "SELECT 'ab'");
    same("SELECT DATE '2020-01-01', TIMESTAMP '2020-01-01 00:00:00'");
    same(
        "SELECT TIMESTAMP_NTZ '2020-01-01 00:00:00', TIMESTAMP_LTZ '2022-01-01 00:00:00'",
    );
    assert_eq!(
        expr("10Y"),
        Expr::Literal(Literal::Number("10".into(), Some(NumberSuffix::TinyInt)))
    );
    // A number followed by letters is a name, as in Spark.
    assert_eq!(expr("1st"), Expr::Identifier(Ident::new("1st")));
}

#[test]
fn intervals() {
    same("SELECT INTERVAL '2 seconds'");
    same("SELECT INTERVAL 1 YEAR 2 MONTH");
    canonical(
        "SELECT INTERVAL '1' YEAR '2' MONTHS",
        "SELECT INTERVAL '1' YEAR '2' MONTH",
    );
    same("SELECT INTERVAL '1-2' YEAR TO MONTH");
    same("SELECT INTERVAL -1 DAY");
    same("SELECT CAST(10 AS INTERVAL DAY), CAST('1-2' AS INTERVAL YEAR TO MONTH)");
}

#[test]
fn operators_and_precedence() {
    same("SELECT a + b * c, (a + b) * c, a - b - c, a - (b - c)");
    same("SELECT a || b, a DIV b, a % b, -a, +a, ~a");
    canonical("SELECT !a, a == b, a != b", "SELECT NOT a, a = b, a <> b");
    same("SELECT a <=> b, a & b | c ^ d");
    same("SELECT 8 >> 1, -8 >>> 1, 1 << 2");
    same("SELECT a = 1 AND b = 2 OR NOT c = 3");
    same("SELECT a IS NULL, a IS NOT NULL, a IS TRUE, a IS NOT FALSE, a IS UNKNOWN");
    same("SELECT a IS DISTINCT FROM b, a IS NOT DISTINCT FROM b");
    same("SELECT a BETWEEN 1 AND 2, a NOT BETWEEN b + 1 AND c");
    same("SELECT a IN (1, 2), a NOT IN (SELECT b FROM t)");
    canonical(
        "SELECT 1 ! IN (3, 4), 1 ! BETWEEN 0 AND 2",
        "SELECT 1 NOT IN (3, 4), 1 NOT BETWEEN 0 AND 2",
    );
    canonical("SELECT a IS ! NULL FROM t", "SELECT a IS NOT NULL FROM t");
    same("SELECT a LIKE 'x%', a NOT ILIKE 'y' ESCAPE '/', a LIKE ANY ('a%', 'b%')");
    canonical(
        "SELECT a RLIKE 'x', a REGEXP 'y'",
        "SELECT a RLIKE 'x', a RLIKE 'y'",
    );
    // `NOT` binds more loosely than predicates, as in Spark.
    assert!(matches!(
        expr("NOT a IS NULL"),
        Expr::Unary { op: UnaryOp::Not, expr } if matches!(*expr, Expr::Is { .. })
    ));
    // Comparisons bind more tightly than predicates.
    assert!(matches!(expr("a = b IS NULL"), Expr::Is { .. }));
}

#[test]
fn programmatic_trees_print_with_parentheses() {
    let sum = Expr::Binary {
        left: Box::new(Expr::Identifier(Ident::new("a"))),
        op: BinaryOp::Plus,
        right: Box::new(Expr::Identifier(Ident::new("b"))),
    };
    let product = Expr::Binary {
        left: Box::new(sum),
        op: BinaryOp::Multiply,
        right: Box::new(Expr::Identifier(Ident::new("c"))),
    };
    assert_eq!(product.to_string(), "(a + b) * c");
}

#[test]
fn expressions() {
    same("SELECT CASE WHEN a = 1 THEN 'x' ELSE 'y' END, CASE a WHEN 1 THEN 2 END");
    same("SELECT CAST(a AS BIGINT), TRY_CAST(a AS DECIMAL(10, 2)), a::STRING");
    canonical(
        "SELECT CAST(a AS LONG), CAST(b AS INTEGER)",
        "SELECT CAST(a AS BIGINT), CAST(b AS INT)",
    );
    same("SELECT CAST(a AS ARRAY<STRUCT<x: INT, y: MAP<STRING, ARRAY<INT>>>>)");
    canonical(
        "SELECT CAST(a AS STRUCT<x INT, y:STRING>)",
        "SELECT CAST(a AS STRUCT<x: INT, y: STRING>)",
    );
    same("SELECT CAST(a AS STRING COLLATE UTF8_LCASE) FROM t");
    same("SELECT a[0], m['k'], s.f, f(x).g, a[0].b, arr[i + 1][j]");
    same("SELECT transform(arr, x -> x + 1), aggregate(arr, 0, (acc, x) -> acc + x)");
    same("SELECT exists(arr, x -> x > 1) FROM t");
    same("SELECT EXISTS (SELECT 1), (SELECT max(a) FROM t)");
    same("SELECT (1, 2), (1 AS a, 2 AS b)");
    same("SELECT STRUCT(a, b AS c, t.*), STRUCT(*)");
    same("SELECT EXTRACT(YEAR FROM ts), EXTRACT(yr FROM ts)");
    same(
        "SELECT TRIM(BOTH FROM s), TRIM(LEADING 'x' FROM s), TRIM('x' FROM s), trim(s), TRIM(s, 'x')",
    );
    same("SELECT SUBSTRING(s FROM 1 FOR 2), substring(s, 1, 2), POSITION('a' IN s)");
    same("SELECT OVERLAY(s PLACING 'x' FROM 1 FOR 2)");
    same("SELECT a COLLATE UTF8_LCASE, ?, :name");
    same("SELECT v:price, v:a.b[0]['c']::DECIMAL(5, 2), typeof(v:age) FROM t");
    same("SELECT TIME '00:00:00', CAST(a AS TIME(6)), CAST('1 second' AS INTERVAL)");
    same("SELECT current_date, current_timestamp()");
    same("SELECT `weird``name`, `a b`.c FROM `t`");
}

#[test]
fn functions_aggregates_and_windows() {
    same("SELECT count(*), count(DISTINCT a), sum(a) FILTER (WHERE b > 0)");
    canonical(
        "SELECT count(ALL a), first(a IGNORE NULLS)",
        "SELECT count(a), first(a) IGNORE NULLS",
    );
    same("SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY a DESC)");
    same("SELECT f(a => 1, b => 'x'), db.f(1)");
    same("SELECT row_number() OVER (PARTITION BY a ORDER BY b DESC NULLS LAST)");
    same(
        "SELECT sum(a) OVER (ORDER BY b ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)",
    );
    same("SELECT sum(a) OVER (ORDER BY b RANGE BETWEEN 1 PRECEDING AND 2 FOLLOWING)");
    same("SELECT sum(a) OVER w, avg(a) OVER (w) FROM t WINDOW w AS (PARTITION BY c)");
    canonical(
        "SELECT sum(a) OVER (DISTRIBUTE BY c SORT BY d ROWS 2 PRECEDING) FROM t",
        "SELECT sum(a) OVER (PARTITION BY c ORDER BY d ROWS 2 PRECEDING) FROM t",
    );
}

#[test]
fn select_clauses() {
    canonical(
        "SELECT DISTINCT a, b AS c, d e FROM t WHERE a > 1",
        "SELECT DISTINCT a, b AS c, d AS e FROM t WHERE a > 1",
    );
    canonical("SELECT a e FROM t", "SELECT a AS e FROM t");
    same("SELECT * FROM t");
    same("SELECT t.*, * EXCEPT (a, s.f1) FROM t");
    same("SELECT a, count(*) FROM t GROUP BY a HAVING count(*) > 1");
    same("SELECT a FROM t GROUP BY ALL");
    canonical("SELECT all, b FROM t", "SELECT all, b FROM t");
    same("SELECT a, b FROM t GROUP BY ROLLUP (a, b), CUBE ((a, b), c)");
    same("SELECT a FROM t GROUP BY GROUPING SETS ((a), (a, b), ())");
    same("SELECT a FROM t GROUP BY GROUPING SETS (GROUPING SETS ((a), ()))");
    same("SELECT a FROM t GROUP BY a, b WITH ROLLUP");
    canonical(
        "SELECT a FROM t GROUP BY a, b GROUPING SETS (a, (a, b), ())",
        "SELECT a FROM t GROUP BY GROUPING SETS ((a), (a, b), ())",
    );
    same("SELECT a FROM t GROUP BY (a + b) * 2");
    same("SELECT a FROM t ORDER BY a DESC NULLS FIRST, 2 LIMIT 10 OFFSET 5");
    same("SELECT a FROM t SORT BY a");
    same("SELECT a FROM t DISTRIBUTE BY a SORT BY b");
    same("SELECT a FROM t CLUSTER BY a");
    same("SELECT a FROM t LIMIT ALL");
    same("SELECT a, row_number() OVER (ORDER BY a) AS r FROM t QUALIFY r = 1");
    same("SELECT /*+ BROADCAST(s), MERGE(t) */ a FROM t JOIN s ON t.k = s.k");
    same("SELECT explode(m) AS (k, v) FROM t");
}

#[test]
fn relations() {
    same("SELECT * FROM a JOIN b ON a.k = b.k LEFT JOIN c USING (k)");
    canonical(
        "SELECT * FROM a INNER JOIN b ON x LEFT OUTER JOIN c ON y RIGHT OUTER JOIN d ON z FULL OUTER JOIN e ON w",
        "SELECT * FROM a JOIN b ON x LEFT JOIN c ON y RIGHT JOIN d ON z FULL JOIN e ON w",
    );
    canonical(
        "SELECT * FROM a SEMI JOIN b ON x ANTI JOIN c ON y",
        "SELECT * FROM a LEFT SEMI JOIN b ON x LEFT ANTI JOIN c ON y",
    );
    same("SELECT * FROM a CROSS JOIN b ON a.k = b.k");
    same("SELECT * FROM a NATURAL JOIN b NATURAL LEFT JOIN c");
    same("SELECT * FROM a, b AS x, c AS y(p, q)");
    canonical("SELECT * FROM t x", "SELECT * FROM t AS x");
    same("SELECT * FROM (SELECT 1) AS s, LATERAL (SELECT s.x) AS l");
    same("SELECT * FROM (a JOIN b ON a.k = b.k) AS j");
    same("SELECT * FROM range(10), range(1, 10) AS r(id)");
    same("SELECT * FROM VALUES (1, 'a'), (2, 'b') AS t(a, b)");
    canonical(
        "SELECT * FROM VALUES 1, 2, 3 AS t(a)",
        "SELECT * FROM VALUES (1), (2), (3) AS t(a)",
    );
    same("SELECT * FROM (VALUES (1), (2) AS (c))");
    same("SELECT * FROM t VERSION AS OF 1");
    same("SELECT * FROM t TIMESTAMP AS OF '2020-01-01'");
    canonical(
        "SELECT * FROM t FOR SYSTEM_VERSION AS OF 1",
        "SELECT * FROM t VERSION AS OF 1",
    );
    same("SELECT * FROM t TABLESAMPLE (10 PERCENT)");
    same("SELECT * FROM t TABLESAMPLE (BUCKET 1 OUT OF 4) AS s");
    same("SELECT * FROM t PIVOT (sum(x) AS s FOR c IN ('a' AS a, 'b'))");
    same("SELECT * FROM t PIVOT (avg(x) + 1 AS a FOR (c, d) IN ((1, 'a'), (2, 'b')))");
    same("SELECT * FROM t UNPIVOT INCLUDE NULLS (v FOR n IN (a, b AS bb))");
    same("SELECT * FROM t LATERAL VIEW explode(arr) e AS x");
    same("SELECT * FROM t LATERAL VIEW OUTER posexplode(arr) e AS p, x");
    // A table named like a time travel keyword can still be aliased.
    same("SELECT * FROM t AS version");
}

#[test]
fn queries() {
    same("WITH c AS (SELECT 1 AS a), d(x) AS (SELECT 2) SELECT * FROM c, d");
    same(
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 3) SELECT * FROM r",
    );
    same("SELECT 1 UNION SELECT 2 UNION ALL SELECT 3");
    same("SELECT 1 UNION DISTINCT SELECT 2 EXCEPT ALL SELECT 3");
    canonical("SELECT 1 MINUS SELECT 2", "SELECT 1 EXCEPT SELECT 2");
    same("SELECT 1 UNION SELECT 2 INTERSECT SELECT 3");
    same("(SELECT 1 UNION SELECT 2) INTERSECT SELECT 3");
    same("(SELECT a FROM t ORDER BY a LIMIT 1) UNION ALL (SELECT b FROM s)");
    same("VALUES (1, 2) AS t(a, b)");
    same("VALUES (1, 2), (3, 4)");
    same("TABLE t");
    same("TABLE db.t UNION ALL TABLE s");
    same("FROM t SELECT a WHERE a > 1");
    same("FROM t");
    same("SELECT * FROM (TABLE t)");
    same("FROM t |> WHERE a > 1 |> SELECT a, b |> ORDER BY a |> LIMIT 10");
    same("SELECT 1 AS x |> UNION ALL TABLE t");
    same("FROM t |> AGGREGATE count(*) AS c GROUP BY a |> AS s |> EXTEND c + 1 AS d");
    same("FROM t |> SET a = 1 |> DROP b |> LEFT JOIN s ON t.k = s.k");
}

#[test]
fn statements() {
    same("EXPLAIN SELECT 1");
    same("EXPLAIN FORMATTED SELECT 1");
    same("EXPLAIN EXTENDED SELECT * FROM t");
    canonical(
        "SET spark.sql.ansi.enabled=true",
        "SET spark.sql.ansi.enabled = true",
    );
    same("SET spark.sql.ansi.enabled");
    same("SET");
    canonical(
        "SET TIME ZONE 'UTC'",
        "SET spark.sql.session.timeZone = UTC",
    );
    same("RESET");
    same("RESET spark.sql.ansi.enabled");
    canonical("USE DATABASE db", "USE db");
    same(
        "CREATE TABLE t (a INT NOT NULL COMMENT 'x', b STRING DEFAULT 'y') USING parquet",
    );
    canonical(
        "CREATE TABLE t (a INT) USING parquet OPTIONS (path '/tmp/x', 'k' = 1) PARTITIONED BY (b) LOCATION '/x' COMMENT 'c' TBLPROPERTIES ('a' = '1')",
        "CREATE TABLE t (a INT) USING parquet OPTIONS ('path' = '/tmp/x', 'k' = 1) PARTITIONED BY (b) LOCATION '/x' COMMENT 'c' TBLPROPERTIES ('a' = '1')",
    );
    same("CREATE TABLE IF NOT EXISTS t USING parquet AS SELECT 1 AS a");
    canonical(
        "CREATE TABLE t AS VALUES (1)",
        "CREATE TABLE t AS VALUES (1)",
    );
    same("CREATE OR REPLACE TEMPORARY VIEW v (a COMMENT 'x', b) AS SELECT 1, 2");
    same("CREATE GLOBAL TEMPORARY VIEW v AS SELECT 1");
    same("CREATE VIEW v COMMENT 'x' TBLPROPERTIES ('a' = '1') AS SELECT 1");
    same("CREATE VIEW v AS VALUES (1, 2) AS t(a, b)");
    same("CREATE SCHEMA IF NOT EXISTS s COMMENT 'x' LOCATION '/tmp/d'");
    same("INSERT INTO t VALUES (1, 2)");
    same("INSERT INTO t (a, b) SELECT 1, 2");
    canonical(
        "INSERT OVERWRITE t PARTITION (p = 1) SELECT 1",
        "INSERT OVERWRITE TABLE t PARTITION (p = 1) SELECT 1",
    );
    same("INSERT INTO t BY NAME SELECT 1 AS a");
    same("DROP TABLE IF EXISTS db.t PURGE");
    same("DROP VIEW v");
    same("DROP SCHEMA s CASCADE");
    same("DROP TEMPORARY FUNCTION IF EXISTS f");
    same("TRUNCATE TABLE t");
    canonical("DESC t", "DESCRIBE TABLE t");
    canonical("DESC TABLE t", "DESCRIBE TABLE t");
    canonical(
        "DESC EXTENDED t PARTITION (p = 1)",
        "DESCRIBE TABLE EXTENDED t PARTITION (p = 1)",
    );
    canonical("DESC FORMATTED t c", "DESCRIBE TABLE EXTENDED t c");
    canonical("DESC QUERY SELECT 1", "DESCRIBE QUERY SELECT 1");
    canonical("DESCRIBE SELECT 1", "DESCRIBE QUERY SELECT 1");
    same("SHOW TABLES IN db LIKE 't*'");
    canonical("SHOW DATABASES", "SHOW SCHEMAS");
    canonical("SHOW USER FUNCTIONS LIKE 'a*'", "SHOW FUNCTIONS LIKE 'a*'");
    canonical("SHOW COLUMNS FROM t", "SHOW COLUMNS IN t");
    same("CACHE LAZY TABLE t AS SELECT 1");
    same("UNCACHE TABLE IF EXISTS t");
    same("CLEAR CACHE");
    same("REFRESH TABLE t");
}

#[test]
fn multiple_statements_and_comments() {
    let statements = parse_sql(
        "-- leading comment\nSELECT 1; /* block /* nested */ */ SELECT 2;;\nSELECT 3 -- trailing",
    )
    .unwrap();
    assert_eq!(statements.len(), 3);
}

#[test]
fn errors_have_locations() {
    let err = parse_sql("SELECT 1 +\n)").unwrap_err();
    assert_eq!(
        err.to_string(),
        "Expected an expression, found ')' at line 2, column 1"
    );
    let err = parse_sql("SELECT 'unterminated").unwrap_err();
    assert_eq!(
        err.to_string(),
        "unterminated string literal at line 1, column 8"
    );
    let err = parse_sql("SELECT CAST(a AS FOO)").unwrap_err();
    assert_eq!(
        err.to_string(),
        "Unsupported data type 'FOO' at line 1, column 18"
    );
}

#[test]
fn deep_nesting_is_an_error_not_a_crash() {
    let sql = format!("SELECT {}1{}", "(".repeat(10_000), ")".repeat(10_000));
    let err = parse_sql(&sql).unwrap_err();
    assert!(err.message.contains("nested too deeply"), "{err}");
}

#[test]
fn long_operator_chains_are_limited() {
    // 900 operators is under the default limit and must not overflow the
    // stack when the tree is printed, cloned, compared and dropped.
    let sql = format!(
        "SELECT * FROM t WHERE a = 0{}",
        (1..900).map(|i| format!(" OR a = {i}")).collect::<String>()
    );
    let statements = std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(move || {
            let statements = parse_sql(&sql).unwrap();
            assert_eq!(statements.clone(), statements);
            statements[0].to_string().len()
        })
        .unwrap()
        .join()
        .unwrap();
    assert!(statements > 0);

    let sql = format!("SELECT 1{}", " + 1".repeat(200_000));
    let err = parse_sql(&sql).unwrap_err();
    assert!(err.message.contains("nested too deeply"), "{err}");
    // Parentheses do not reset the count.
    let half = " + 1".repeat(700);
    let union = " UNION ALL SELECT 1".repeat(700);
    for sql in [
        format!("SELECT 1{half}{half}"),
        format!("SELECT (1{half}){half}"),
        format!("SELECT 1 + (1{half}){half}"),
        format!("SELECT abs(1{half}){half}"),
        format!("SELECT (SELECT 1{half}){half}"),
        format!("SELECT position(1{half}, 'a'){half}"),
        format!("(SELECT 1{union}){union}"),
        format!(
            "SELECT * FROM t{}",
            " PIVOT (sum(a) FOR b IN (1))".repeat(1_400)
        ),
    ] {
        let err = parse_sql(&sql).unwrap_err();
        assert!(err.message.contains("nested too deeply"), "{err}");
    }
    // Chains side by side do not add up.
    parse_sql(&format!("SELECT (1{half}), (1{half}), f(1{half}, 1{half})")).unwrap();
    let sql = format!("SELECT 1{}", " UNION ALL SELECT 1".repeat(5_000));
    let err = parse_sql(&sql).unwrap_err();
    assert!(err.message.contains("nested too deeply"), "{err}");
}

#[test]
fn nested_explains_are_limited() {
    same("EXPLAIN EXPLAIN SELECT 1");
    let err = parse_sql(&format!("{}SELECT 1", "EXPLAIN ".repeat(300))).unwrap_err();
    assert!(err.message.contains("nested too deeply"), "{err}");
}

/// Counts the `?` parameters that the parser visits.
#[derive(Debug, Default)]
struct Visits(AtomicUsize);

impl ParserExtension for Visits {
    fn parse_prefix(&self, p: &mut Parser<'_>) -> PResult<Option<Expr>> {
        if p.peek().kind == TokenKind::Placeholder {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
        Ok(None)
    }
}

#[test]
fn nested_grouping_sets_are_limited() {
    let nested = |levels: usize| {
        format!(
            "SELECT 1 GROUP BY {}(1){}",
            "GROUPING SETS (".repeat(levels),
            ")".repeat(levels)
        )
    };
    let err = parse_sql(&nested(1001)).unwrap_err();
    assert!(err.message.contains("nested too deeply"), "{err}");
    let parse = |levels: usize, depth: usize, height: usize| {
        Parser::new(&nested(levels))
            .unwrap()
            .with_max_depth(depth)
            .with_max_tree_height(height)
            .parse_statements()
    };
    parse(4, 20, 20).unwrap();
    assert!(parse(4, 3, 20).is_err());
    assert!(parse(4, 20, 3).is_err());
}

#[test]
fn grouping_sets_parse_expressions_once() {
    let mut sql = "SELECT ?".to_string();
    for _ in 0..14 {
        sql = format!("SELECT 1 GROUP BY GROUPING SETS ((1 + ({sql})) + 1)");
    }
    let visits = Arc::new(Visits::default());
    let extensions: Vec<Arc<dyn ParserExtension>> =
        vec![Arc::clone(&visits) as Arc<dyn ParserExtension>];
    parse_sql_with(&sql, &extensions).unwrap();
    assert_eq!(visits.0.load(Ordering::Relaxed), 1);

    canonical(
        "SELECT 1 FROM t GROUP BY GROUPING SETS ((a + b) * 2, (a, b), (), (c))",
        "SELECT 1 FROM t GROUP BY GROUPING SETS (((a + b) * 2), (a, b), (), (c))",
    );
    roundtrip("SELECT 1 FROM t GROUP BY GROUPING SETS ((a, b) IS NULL, ((a), b))");
    roundtrip("SELECT 1 FROM t GROUP BY ROLLUP ((a + b) * 2 > 1 AND c, (a, b))");
    roundtrip(
        "SELECT 1 FROM t GROUP BY GROUPING SETS ((a AS x, b AS y).x, ((SELECT 1), a))",
    );
}

#[test]
fn calls_with_special_syntax_parse_arguments_once() {
    for (open, close) in [
        ("trim(", ")"),
        ("substring(", ", 1, 3)"),
        ("position(", ", 'a')"),
        ("overlay(", ", 'a', 1)"),
    ] {
        let sql = format!("SELECT {}?{}, ?", open.repeat(16), close.repeat(16));
        let visits = Arc::new(Visits::default());
        let extensions: Vec<Arc<dyn ParserExtension>> =
            vec![Arc::clone(&visits) as Arc<dyn ParserExtension>];
        let statements = parse_sql_with(&sql, &extensions).unwrap();
        assert_eq!(visits.0.load(Ordering::Relaxed), 2, "{open}");
        let tree = format!("{statements:?}");
        assert!(tree.contains("Positional(0)"), "{open}");
        assert!(tree.contains("Positional(1)"), "{open}");
        assert!(!tree.contains("Positional(2)"), "{open}");
    }

    // A grouping expression that starts with a parenthesis.
    let tree = format!(
        "{:?}",
        parse_sql("SELECT 1 FROM t GROUP BY GROUPING SETS ((? + 1) * 2), a = ?").unwrap()
    );
    assert!(tree.contains("Positional(1)") && !tree.contains("Positional(2)"));

    for sql in [
        "SELECT trim(s)",
        "SELECT trim(s, 'x')",
        "SELECT trim(BOTH 'x' FROM s)",
        "SELECT trim('x' FROM s)",
        "SELECT trim(str => s)",
        "SELECT trim(DISTINCT s)",
        "SELECT substring(s FROM 1 FOR 2)",
        "SELECT substr(s, 1) OVER (ORDER BY a)",
        "SELECT position('a' IN s)",
        "SELECT position(a AND b, s)",
        "SELECT position(a = b OR NOT c, s)",
        "SELECT overlay(s PLACING 'x' FROM 1)",
        "SELECT overlay(s, 'x', 1)",
    ] {
        roundtrip(sql);
    }
}

#[test]
fn line_comments_end_like_spark() {
    // A carriage return ends the comment, so the filter is not swallowed.
    canonical(
        "INSERT INTO t SELECT 1 -- note\rWHERE false",
        "INSERT INTO t SELECT 1 WHERE FALSE",
    );
    canonical("SELECT 1 -- note\r\nWHERE false", "SELECT 1 WHERE FALSE");
    // A backslash before a line feed continues the comment.
    canonical("SELECT 1 -- note \\\nWHERE false", "SELECT 1");
    canonical("SELECT 1 -- note \\\r\nWHERE false", "SELECT 1 WHERE FALSE");
}

#[test]
fn property_keys_are_single_strings() {
    let printed =
        roundtrip("CREATE TABLE e (v INT) USING json OPTIONS ('path' '/tmp/x')");
    assert!(printed.contains("'path' = '/tmp/x'"), "{printed}");
}

#[test]
fn only_functions_are_dropped_as_temporary() {
    same("DROP TEMPORARY FUNCTION f");
    for sql in ["DROP TEMPORARY TABLE t", "DROP TEMPORARY VIEW v"] {
        assert!(parse_sql(sql).is_err(), "{sql}");
    }
}

#[test]
fn nested_hints_share_the_limits() {
    let mut sql = "SELECT 1".to_string();
    for _ in 0..10 {
        sql = format!("SELECT /*+ H(({sql})) */ 1");
    }
    let err = Parser::new(&sql)
        .unwrap()
        .with_max_depth(4)
        .parse_statements()
        .unwrap_err();
    assert!(err.message.contains("nested too deeply"), "{err}");
    let err = Parser::new(&sql)
        .unwrap()
        .with_max_tree_height(4)
        .parse_statements()
        .unwrap_err();
    assert!(err.message.contains("nested too deeply"), "{err}");
}
