// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::array::*;
use arrow::datatypes::*;
use criterion::{Criterion, criterion_group, criterion_main};
use datafusion_common::config::ConfigOptions;
use datafusion_expr::{ColumnarValue, ScalarFunctionArgs, ScalarUDFImpl};
use datafusion_spark::function::json::to_json::SparkToJson;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::hint::black_box;
use std::sync::Arc;

const ROWS: usize = 8192;

/// A struct of three columns with random values, a tenth of them NULL.
fn random_struct<T: ArrowPrimitiveType>(
    value: impl Fn(&mut StdRng) -> T::Native,
) -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(42);
    let columns = ["a", "b", "c"].map(|name| {
        let array: PrimitiveArray<T> = (0..ROWS)
            .map(|_| (!rng.random_bool(0.1)).then(|| value(&mut rng)))
            .collect();
        let field = Field::new(name, T::DATA_TYPE, true);
        (Arc::new(field), Arc::new(array) as ArrayRef)
    });
    Arc::new(StructArray::from(columns.to_vec()))
}

fn criterion_benchmark(c: &mut Criterion) {
    let inputs = [
        (
            "double, whole numbers",
            random_struct::<Float64Type>(|r| r.random_range(0..1_000_000) as f64),
        ),
        (
            "double, two decimals",
            random_struct::<Float64Type>(|r| {
                r.random_range(0..1_000_000_000) as f64 / 100.0
            }),
        ),
        (
            "double, below 1e-5",
            random_struct::<Float64Type>(|r| r.random::<f64>() * 1e-5),
        ),
        (
            "float, 0 to 1",
            random_struct::<Float32Type>(|r| r.random::<f32>()),
        ),
        (
            "bigint",
            random_struct::<Int64Type>(|r| r.random::<i64>() >> r.random_range(0..64)),
        ),
    ];
    let to_json = SparkToJson::new();
    let config_options = Arc::new(ConfigOptions::default());
    for (name, array) in inputs {
        let arg_field = Arc::new(Field::new("s", array.data_type().clone(), true));
        c.bench_function(&format!("to_json: {name}"), |b| {
            b.iter(|| {
                let args = ScalarFunctionArgs {
                    args: vec![ColumnarValue::Array(Arc::clone(&array))],
                    arg_fields: vec![Arc::clone(&arg_field)],
                    number_rows: ROWS,
                    return_field: Arc::new(Field::new("to_json", DataType::Utf8, true)),
                    config_options: Arc::clone(&config_options),
                };
                black_box(to_json.invoke_with_args(black_box(args)).unwrap())
            })
        });
    }
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
