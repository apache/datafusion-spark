// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Benchmarks for numeric casts with `spark_cast`, ported from Comet's
//! `native/spark-expr/benches/cast_numeric.rs`.

use arrow::array::{ArrayRef, Decimal128Array, Float64Array, Int32Array, Int64Array};
use arrow::datatypes::DataType;
use criterion::{Criterion, criterion_group, criterion_main};
use datafusion_expr::ColumnarValue;
use datafusion_spark::EvalMode;
use datafusion_spark::function::conversion::cast::{SparkCastOptions, spark_cast};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::hint::black_box;
use std::sync::Arc;

const NUM_ROWS: usize = 8192;

/// Random values in `range`, with every tenth row NULL.
fn int32_array(range: std::ops::Range<i32>) -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(42);
    let array: Int32Array = (0..NUM_ROWS)
        .map(|i| (i % 10 != 0).then(|| rng.random_range(range.clone())))
        .collect();
    Arc::new(array)
}

/// Random values in `range`, with every tenth row NULL.
fn int64_array(range: std::ops::Range<i64>) -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(42);
    let array: Int64Array = (0..NUM_ROWS)
        .map(|i| (i % 10 != 0).then(|| rng.random_range(range.clone())))
        .collect();
    Arc::new(array)
}

/// Random values in `range`, with every tenth row NULL.
fn float64_array(range: std::ops::Range<f64>) -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(42);
    let array: Float64Array = (0..NUM_ROWS)
        .map(|i| (i % 10 != 0).then(|| rng.random_range(range.clone())))
        .collect();
    Arc::new(array)
}

/// Random unscaled values in `range` at `precision` and `scale`, with every
/// tenth row NULL.
fn decimal128_array(range: std::ops::Range<i128>, precision: u8, scale: i8) -> ArrayRef {
    let mut rng = StdRng::seed_from_u64(42);
    let array: Decimal128Array = (0..NUM_ROWS)
        .map(|i| (i % 10 != 0).then(|| rng.random_range(range.clone())))
        .collect();
    Arc::new(array.with_precision_and_scale(precision, scale).unwrap())
}

fn bench_cast(
    c: &mut Criterion,
    name: &str,
    array: &ArrayRef,
    to_type: &DataType,
    eval_mode: EvalMode,
) {
    let options = SparkCastOptions::new(eval_mode);
    c.bench_function(name, |b| {
        b.iter(|| {
            black_box(
                spark_cast(ColumnarValue::Array(Arc::clone(array)), to_type, &options)
                    .unwrap(),
            )
        })
    });
}

fn criterion_benchmark(c: &mut Criterion) {
    // Narrowing wraps in LEGACY mode, so any INT can be cast.
    let ints = int32_array(i32::MIN..i32::MAX);
    bench_cast(
        c,
        "cast_int_to_int: i32 -> i8",
        &ints,
        &DataType::Int8,
        EvalMode::Legacy,
    );
    bench_cast(
        c,
        "cast_int_to_int: i32 -> i16",
        &ints,
        &DataType::Int16,
        EvalMode::Legacy,
    );
    // Widening goes through Arrow's cast.
    bench_cast(
        c,
        "cast_int_to_int: i32 -> i64",
        &ints,
        &DataType::Int64,
        EvalMode::Legacy,
    );

    // ANSI mode checks every value, so these all fit.
    let longs = int64_array(i64::from(i32::MIN)..i64::from(i32::MAX));
    bench_cast(
        c,
        "cast_int_to_int: i64 -> i32",
        &longs,
        &DataType::Int32,
        EvalMode::Legacy,
    );
    bench_cast(
        c,
        "cast_int_to_int: i64 -> i32, ANSI",
        &longs,
        &DataType::Int32,
        EvalMode::Ansi,
    );
    bench_cast(
        c,
        "cast_int_to_int: i64 -> i32, TRY",
        &longs,
        &DataType::Int32,
        EvalMode::Try,
    );

    // Every INT fits DECIMAL(20, 2), so this takes the pass without a check.
    bench_cast(
        c,
        "cast_int_to_decimal: i32 -> decimal(20, 2)",
        &ints,
        &DataType::Decimal128(20, 2),
        EvalMode::Legacy,
    );
    // A BIGINT may not fit DECIMAL(15, 4), so each value is checked. These
    // all fit, so ANSI mode raises no error.
    let small_longs = int64_array(-99_999_999_999..99_999_999_999);
    bench_cast(
        c,
        "cast_int_to_decimal: i64 -> decimal(15, 4)",
        &small_longs,
        &DataType::Decimal128(15, 4),
        EvalMode::Legacy,
    );
    bench_cast(
        c,
        "cast_int_to_decimal: i64 -> decimal(15, 4), ANSI",
        &small_longs,
        &DataType::Decimal128(15, 4),
        EvalMode::Ansi,
    );

    // Every value has a fixed width, so the bytes are written in one pass.
    bench_cast(
        c,
        "cast_int_to_binary: i32 -> binary",
        &ints,
        &DataType::Binary,
        EvalMode::Legacy,
    );
    bench_cast(
        c,
        "cast_int_to_binary: i64 -> binary",
        &longs,
        &DataType::Binary,
        EvalMode::Legacy,
    );

    // DOUBLEs in the range of INT, so ANSI mode raises no error.
    let doubles = float64_array(f64::from(i32::MIN)..f64::from(i32::MAX));
    bench_cast(
        c,
        "cast_float_to_int: f64 -> i32",
        &doubles,
        &DataType::Int32,
        EvalMode::Legacy,
    );
    bench_cast(
        c,
        "cast_float_to_int: f64 -> i32, ANSI",
        &doubles,
        &DataType::Int32,
        EvalMode::Ansi,
    );
    let small_doubles = float64_array(-128.0..127.0);
    bench_cast(
        c,
        "cast_float_to_int: f64 -> i8, ANSI",
        &small_doubles,
        &DataType::Int8,
        EvalMode::Ansi,
    );

    // Every DECIMAL(10, 2) fits an INT, so no value is checked. A DECIMAL(18, 2)
    // may not, so ANSI mode checks each value. These all fit.
    let small_decimals = decimal128_array(-9_999_999_999..9_999_999_999, 10, 2);
    let wide_decimals = decimal128_array(-9_999_999_999..9_999_999_999, 18, 2);
    bench_cast(
        c,
        "cast_decimal_to_int: decimal(10, 2) -> i32",
        &small_decimals,
        &DataType::Int32,
        EvalMode::Legacy,
    );
    bench_cast(
        c,
        "cast_decimal_to_int: decimal(10, 2) -> i32, ANSI",
        &small_decimals,
        &DataType::Int32,
        EvalMode::Ansi,
    );
    bench_cast(
        c,
        "cast_decimal_to_int: decimal(18, 2) -> i32, ANSI",
        &wide_decimals,
        &DataType::Int32,
        EvalMode::Ansi,
    );
    // Above precision 18 the result goes through the nearest double. Unscaled
    // values within 2^53 convert with one division, larger ones would be
    // parsed as text. These all fit an INT.
    let exact_decimals = decimal128_array(-(1 << 53)..1 << 53, 38, 18);
    let large_decimals = decimal128_array(-(1 << 90)..1 << 90, 38, 18);
    bench_cast(
        c,
        "cast_decimal_to_int: decimal(38, 18) below 2^53 -> i32, TRY",
        &exact_decimals,
        &DataType::Int32,
        EvalMode::Try,
    );
    bench_cast(
        c,
        "cast_decimal_to_int: decimal(38, 18) above 2^53 -> i32, TRY",
        &large_decimals,
        &DataType::Int32,
        EvalMode::Try,
    );
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
