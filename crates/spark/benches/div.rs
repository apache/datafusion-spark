// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::hint::black_box;
use std::sync::Arc;

use arrow::array::{ArrayRef, Decimal128Array, Int64Array};
use arrow::datatypes::{DataType, Field};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use datafusion_common::config::ConfigOptions;
use datafusion_expr::{ColumnarValue, ScalarFunctionArgs, ScalarUDFImpl};
use datafusion_spark::function::math::div::SparkDiv;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

const ROWS: usize = 8192;

/// `ROWS` values from `value`, with `null_density` of them NULL.
fn values(null_density: f32, value: impl Fn(&mut StdRng) -> i128) -> Vec<Option<i128>> {
    let mut rng = StdRng::seed_from_u64(42);
    (0..ROWS)
        .map(|_| (rng.random::<f32>() >= null_density).then(|| value(&mut rng)))
        .collect()
}

fn bigints(values: Vec<Option<i128>>) -> ArrayRef {
    Arc::new(Int64Array::from_iter(
        values.into_iter().map(|v| v.map(|v| v as i64)),
    ))
}

fn decimals(values: Vec<Option<i128>>, precision: u8, scale: i8) -> ArrayRef {
    Arc::new(
        Decimal128Array::from(values)
            .with_precision_and_scale(precision, scale)
            .unwrap(),
    )
}

fn criterion_benchmark(c: &mut Criterion) {
    let udf = SparkDiv::new();
    let mut group = c.benchmark_group("div");
    group.throughput(Throughput::Elements(ROWS as u64));
    for (null_density, nulls) in [(0.0, "no_nulls"), (0.1, "10pct_nulls")] {
        let dividends = values(null_density, |rng| i128::from(rng.random::<i64>()));
        // Divisors are never zero, so ANSI mode runs to completion.
        let divisors = values(null_density, |rng| {
            i128::from(rng.random_range(1..1_000_000_i64))
        });
        let cases = [
            (
                "bigint",
                bigints(dividends.clone()),
                bigints(divisors.clone()),
            ),
            (
                "decimal_18_2",
                decimals(
                    dividends
                        .iter()
                        .map(|v| v.map(|v| v % 10_i128.pow(18)))
                        .collect(),
                    18,
                    2,
                ),
                decimals(divisors.clone(), 10, 2),
            ),
        ];
        for (name, left, right) in cases {
            for ansi in [false, true] {
                let mut config_options = ConfigOptions::default();
                config_options.execution.enable_ansi_mode = ansi;
                let config_options = Arc::new(config_options);
                let args = vec![
                    ColumnarValue::Array(Arc::clone(&left)),
                    ColumnarValue::Array(Arc::clone(&right)),
                ];
                let arg_fields = vec![
                    Arc::new(Field::new("a", left.data_type().clone(), true)),
                    Arc::new(Field::new("b", right.data_type().clone(), true)),
                ];
                let mode = if ansi { "ansi" } else { "legacy" };
                group.bench_function(
                    BenchmarkId::new(format!("{name}_{mode}"), nulls),
                    |b| {
                        b.iter(|| {
                            black_box(
                                udf.invoke_with_args(ScalarFunctionArgs {
                                    args: args.clone(),
                                    arg_fields: arg_fields.clone(),
                                    number_rows: ROWS,
                                    return_field: Arc::new(Field::new(
                                        "f",
                                        DataType::Int64,
                                        true,
                                    )),
                                    config_options: Arc::clone(&config_options),
                                })
                                .unwrap(),
                            )
                        })
                    },
                );
            }
        }
    }
    group.finish();
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
