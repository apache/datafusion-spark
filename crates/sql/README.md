<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# datafusion-spark-sql

A [Spark SQL] parser and logical planner for [Apache DataFusion].

`datafusion-spark-sql` parses Spark SQL into its own AST and plans that AST into a DataFusion
`LogicalPlan` with Spark's semantics. It uses neither the `sqlparser-rs` parser nor DataFusion's SQL
planner, so Spark syntax and semantics can be added here without changes to either. `sqlparser` is
still compiled as a dependency of `datafusion-expr`, whose `ExprPlanner` takes its operator type.

```rust
use datafusion_spark_sql::parser::parse_sql;

let statements = parse_sql("SELECT abs(1Y), 'hello' 'world', 8 >>> 1")?;
println!("{}", statements[0]); // SELECT abs(1Y), 'helloworld', 8 >>> 1
```

## Design

- **One dialect.** The lexer and parser implement Spark SQL only, following
  [`SqlBaseLexer.g4`] and [`SqlBaseParser.g4`]. There are no dialect flags, and no syntax from
  other databases.
- **Hand-written recursive descent, with a Pratt parser for expressions.** Each infix rule returns
  its binding power with its parse action, and the binding powers follow the order of the
  alternatives in Spark's grammar (`NOT` binds more loosely than `IS`/`IN`/`LIKE`, which bind
  more loosely than comparisons, and so on).
- **Zero-copy lexer.** Tokens borrow from the SQL text. Keywords are matched by text, not a
  keyword enum, so extensions can add keywords freely.
- **Concrete, owned AST.** Every node implements `Display`, producing SQL that parses back to an
  equal tree.
- **Extensions.** `ParserExtension` hooks run before the core rules for statements, prefix and
  infix expressions, table factors and tokens. A hook returns `None` to fall back to the core
  grammar, and builds on the core rules, which are public methods on `Parser`. Extension syntax
  is held in `Extension` variants as a type-erased `ExtensionNode` that downcasts back to the
  extension's own type. `PlannerExtension` plans those nodes. Several extensions can be
  combined, the same way DataFusion's `ExprPlanner`s are.

## Testing

`tests/parser.rs` checks that statements parse, print, and parse again to an equal tree.

`examples/spark_golden_files.rs` parses every query in Spark's SQL golden files that Spark itself
parses (`sql/core/src/test/resources/sql-tests/results`):

```shell
git clone --depth 1 --branch v4.1.3 --filter=blob:none --sparse https://github.com/apache/spark.git
(cd spark && git sparse-checkout set sql/core/src/test/resources/sql-tests/results)
cargo run --release -p datafusion-spark-sql --example spark_golden_files -- \
    spark/sql/core/src/test/resources/sql-tests/results --failures failures.txt
```

[Spark SQL]: https://spark.apache.org/docs/latest/sql-ref.html
[Apache DataFusion]: https://datafusion.apache.org/
[`SqlBaseLexer.g4`]: https://github.com/apache/spark/blob/v4.1.3/sql/api/src/main/antlr4/org/apache/spark/sql/catalyst/parser/SqlBaseLexer.g4
[`SqlBaseParser.g4`]: https://github.com/apache/spark/blob/v4.1.3/sql/api/src/main/antlr4/org/apache/spark/sql/catalyst/parser/SqlBaseParser.g4
