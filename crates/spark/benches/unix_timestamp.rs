// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::array::*;
use arrow::datatypes::*;
use criterion::{Criterion, criterion_group, criterion_main};
use datafusion_common::config::ConfigOptions;
use datafusion_expr::{ColumnarValue, ScalarFunctionArgs, ScalarUDFImpl};
use datafusion_spark::function::datetime::unix::SparkUnixTimestamp;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::hint::black_box;
use std::sync::Arc;

const SIZE: usize = 8192;
const NULL_DENSITY: f32 = 0.1;

fn generate<T: ArrowPrimitiveType<Native = i64>>() -> PrimitiveArray<T> {
    let mut rng = StdRng::seed_from_u64(42);
    // Random ticks over the whole signed i64 range, before and after epoch
    (0..SIZE)
        .map(|_| {
            if rng.random::<f32>() < NULL_DENSITY {
                None
            } else {
                Some(rng.random::<i64>())
            }
        })
        .collect()
}

fn run_benchmark(
    c: &mut Criterion,
    func: SparkUnixTimestamp,
    input_unit: &str,
    array: &ArrayRef,
) {
    let args = vec![ColumnarValue::Array(Arc::clone(array))];
    let arg_fields: Vec<_> = args
        .iter()
        .enumerate()
        .map(|(idx, arg)| Field::new(format!("arg_{idx}"), arg.data_type(), true).into())
        .collect();
    let config_options = Arc::new(ConfigOptions::default());

    c.bench_function(
        &format!("{}/input={input_unit}/size={SIZE}", func.name()),
        |b| {
            b.iter(|| {
                black_box(
                    func.invoke_with_args(ScalarFunctionArgs {
                        args: args.clone(),
                        arg_fields: arg_fields.clone(),
                        number_rows: SIZE,
                        return_field: Arc::new(Field::new("f", DataType::Int64, true)),
                        config_options: Arc::clone(&config_options),
                    })
                    .unwrap(),
                )
            })
        },
    );
}

fn criterion_benchmark(c: &mut Criterion) {
    let nanos: ArrayRef = Arc::new(generate::<TimestampNanosecondType>());
    let micros: ArrayRef = Arc::new(generate::<TimestampMicrosecondType>());

    // Nanosecond input divides by 10^3, 10^6 and 10^9
    run_benchmark(c, SparkUnixTimestamp::microseconds(), "ns", &nanos);
    run_benchmark(c, SparkUnixTimestamp::milliseconds(), "ns", &nanos);
    run_benchmark(c, SparkUnixTimestamp::seconds(), "ns", &nanos);
    // Microseconds are Spark's TIMESTAMP unit: divides by 10^3 and 10^6
    run_benchmark(c, SparkUnixTimestamp::milliseconds(), "us", &micros);
    run_benchmark(c, SparkUnixTimestamp::seconds(), "us", &micros);
    // Control: the same unit needs no division and takes the cast path
    run_benchmark(c, SparkUnixTimestamp::microseconds(), "us", &micros);
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
