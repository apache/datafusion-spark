// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::hint::black_box;
use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array};
use arrow::datatypes::{DataType, Field};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use datafusion_common::config::ConfigOptions;
use datafusion_expr::{ColumnarValue, ScalarFunctionArgs, ScalarUDF};
use datafusion_spark::function::math::div::SparkDiv;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const ROWS: usize = 8192;

/// `ROWS` BIGINTs from `value`, with `null_density` of them NULL.
fn bigints(null_density: f32, value: impl Fn(&mut StdRng) -> i64) -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(42);
    Arc::new(Int64Array::from_iter((0..ROWS).map(|_| {
        (rng.random::<f32>() >= null_density).then(|| value(&mut rng))
    })))
}

fn criterion_benchmark(c: &mut Criterion) {
    let mut group = c.benchmark_group("div");
    group.throughput(Throughput::Elements(ROWS as u64));
    for (null_density, nulls) in [(0.0, "no_nulls"), (0.1, "10pct_nulls")] {
        let dividends = bigints(null_density, |rng| rng.random::<i64>());
        // Divisors are never zero, so ANSI mode runs to completion.
        let divisors = bigints(null_density, |rng| rng.random_range(1..1_000_000_i64));
        let field = Arc::new(Field::new("a", DataType::Int64, true));
        for ansi in [false, true] {
            let mut config_options = ConfigOptions::default();
            config_options.execution.enable_ansi_mode = ansi;
            // `div` reads ANSI mode from the config it was updated with.
            let udf = ScalarUDF::from(SparkDiv::new());
            let udf = udf
                .inner()
                .with_updated_config(&config_options)
                .unwrap_or(udf);
            let config_options = Arc::new(config_options);
            let args = vec![
                ColumnarValue::Array(Arc::clone(&dividends)),
                ColumnarValue::Array(Arc::clone(&divisors)),
            ];
            let mode = if ansi { "ansi" } else { "legacy" };
            group.bench_function(
                BenchmarkId::new(format!("bigint_{mode}"), nulls),
                |b| {
                    b.iter(|| {
                        black_box(
                            udf.invoke_with_args(ScalarFunctionArgs {
                                args: args.clone(),
                                arg_fields: vec![Arc::clone(&field), Arc::clone(&field)],
                                number_rows: ROWS,
                                return_field: Arc::clone(&field),
                                config_options: Arc::clone(&config_options),
                            })
                            .unwrap(),
                        )
                    })
                },
            );
        }
    }
    group.finish();
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
