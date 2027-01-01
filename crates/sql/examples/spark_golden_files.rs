// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Parses the queries in Spark's SQL golden files and reports how many parse.
//!
//! Spark's `SQLQueryTestSuite` records each query with its result in
//! `sql/core/src/test/resources/sql-tests/results/**/*.sql.out`. A query
//! counts if Spark parsed it, that is, if its result is not a
//! `ParseException`.
//!
//! ```text
//! git clone --depth 1 --branch v4.1.3 --filter=blob:none --sparse \
//!     https://github.com/apache/spark.git
//! (cd spark && git sparse-checkout set sql/core/src/test/resources/sql-tests/results)
//! cargo run -p datafusion-spark-sql --example spark_golden_files -- \
//!     spark/sql/core/src/test/resources/sql-tests/results [--failures failures.txt]
//! ```

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use datafusion_spark_sql::parser::parse_sql;

fn collect(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("failed to read directory") {
        let path = entry.expect("failed to read entry").path();
        if path.is_dir() {
            collect(&path, files);
        } else if path.to_string_lossy().ends_with(".sql.out") {
            files.push(path);
        }
    }
}

/// The queries in a golden file that Spark parsed.
fn queries(text: &str) -> Vec<String> {
    let mut queries = vec![];
    for block in text.split("-- !query\n").skip(1) {
        let Some((sql, rest)) = block.split_once("-- !query schema\n") else {
            continue;
        };
        let output = rest.split_once("-- !query output\n").map_or("", |(_, o)| o);
        if output
            .lines()
            .next()
            .unwrap_or("")
            .contains("ParseException")
        {
            continue;
        }
        queries.push(sql.trim().to_string());
    }
    queries
}

/// The error message with its location removed, to group similar errors.
fn error_kind(message: &str) -> String {
    message
        .split(" at line ")
        .next()
        .unwrap_or(message)
        .to_string()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args
        .first()
        .expect("usage: spark_golden_files <results dir> [--failures FILE]");
    let failures_file = args
        .iter()
        .position(|a| a == "--failures")
        .and_then(|i| args.get(i + 1));

    let mut files = vec![];
    collect(Path::new(dir), &mut files);
    files.sort();

    let (mut total, mut parsed) = (0, 0);
    let mut kinds: HashMap<String, usize> = HashMap::new();
    let mut failures = String::new();
    for file in &files {
        let text = std::fs::read_to_string(file).expect("failed to read file");
        for sql in queries(&text) {
            total += 1;
            match parse_sql(&sql) {
                Ok(_) => parsed += 1,
                Err(e) => {
                    *kinds.entry(error_kind(&e.message)).or_default() += 1;
                    let name = file.strip_prefix(dir).unwrap_or(file).display();
                    writeln!(failures, "-- {name}: {e}\n{sql}\n").unwrap();
                }
            }
        }
    }

    println!(
        "{parsed} of {total} queries parsed ({:.1}%), from {} files",
        100.0 * parsed as f64 / total.max(1) as f64,
        files.len()
    );
    let mut kinds: Vec<_> = kinds.into_iter().collect();
    kinds.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    println!("\nMost common errors:");
    for (kind, count) in kinds.iter().take(40) {
        println!("{count:>6}  {kind}");
    }
    if let Some(path) = failures_file {
        std::fs::write(path, failures).expect("failed to write failures");
    }
}
