// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Benchmarks common Spark regex patterns with `java_regex`. `benches/java/JavaRegexBench.java`
//! runs the same patterns
//! on the same rows with `java.util.regex`, for comparison.

use criterion::{Criterion, criterion_group, criterion_main};
use datafusion_spark::java_regex::JavaRegex;
use std::hint::black_box;

const ROWS: usize = 20_000;

/// The patterns, with the names that `JavaRegexBench.java` uses too.
const PATTERNS: &[(&str, &str)] = &[
    ("literal", "failed"),
    ("digits", r"\d+"),
    ("date groups", r"(\d{4})-(\d{2})-(\d{2})"),
    ("email anchored", r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$"),
    ("url host", r"^https?://([^/]+)"),
    ("word boundary", r"\bfoo\b"),
    ("case-insensitive", r"(?i)error|warn"),
    ("csv field", r"[^,]+"),
    ("contains", r".*timeout.*"),
    ("whitespace", r"\s+"),
];

/// A small generator that `JavaRegexBench.java` repeats exactly, so both see the same rows.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[self.next(items.len() as u64) as usize]
    }
}

/// Log lines, emails, URLs and comma-separated words, some of them with non-ASCII text.
fn rows() -> Vec<String> {
    let words = [
        "error", "warn", "info", "user", "login", "failed", "request", "GET", "POST",
        "timeout", "Foo", "foo", "bar", "café", "naïve", "données",
    ];
    let mut rng = Lcg(42);
    (0..ROWS)
        .map(|_| {
            let kind = rng.next(10);
            let year = 2000 + rng.next(27);
            let month = 1 + rng.next(12);
            let day = 1 + rng.next(28);
            let count = 3 + rng.next(6);
            let text: Vec<&str> = (0..count).map(|_| rng.pick(&words)).collect();
            let text = text.join(" ");
            if kind < 3 {
                let level = rng.pick(&["ERROR", "WARN", "INFO"]);
                let id = rng.next(1_000_000);
                format!("{year}-{month:02}-{day:02} {level} {text} id={id}")
            } else if kind < 5 {
                let user = rng.next(9999);
                let domain = rng.pick(&["example", "mail", "corp"]);
                let tld = rng.pick(&["com", "org", "io"]);
                format!("user{user}@{domain}.{tld}")
            } else if kind < 7 {
                let sub = rng.pick(&["www.", "api.", ""]);
                let site = rng.pick(&["site", "shop", "data"]);
                let path = rng.pick(&["a", "b", "c"]);
                let page = rng.next(999);
                format!("https://{sub}{site}.com/{path}/{page}?q={text}")
            } else {
                text.replace(' ', ",")
            }
        })
        .collect()
}

fn bench(c: &mut Criterion) {
    let rows = rows();
    for &(name, pattern) in PATTERNS {
        let re = JavaRegex::new(pattern).unwrap();
        c.bench_function(&format!("compile/{name}"), |b| {
            b.iter(|| JavaRegex::new(black_box(pattern)).unwrap())
        });
        // like rlike: whether each row matches
        c.bench_function(&format!("rlike/{name}"), |b| {
            b.iter(|| rows.iter().filter(|r| re.is_match(r).unwrap()).count())
        });
        // like regexp_extract_all: every match with its groups
        c.bench_function(&format!("extract/{name}"), |b| {
            b.iter(|| {
                rows.iter()
                    .flat_map(|r| re.captures_iter(r))
                    .map(|c| c.unwrap().len())
                    .sum::<usize>()
            })
        });
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
