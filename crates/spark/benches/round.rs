// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::array::*;
use arrow::datatypes::*;
use criterion::{Criterion, criterion_group, criterion_main};
use datafusion_common::ScalarValue;
use datafusion_common::config::ConfigOptions;
use datafusion_expr::{ColumnarValue, ScalarFunctionArgs, ScalarUDFImpl};
use datafusion_spark::function::math::round::SparkRound;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::hint::black_box;
use std::sync::Arc;

const SIZE: usize = 8192;
const NULL_DENSITY: f32 = 0.1;

fn generate<T: ArrowPrimitiveType>(
    mut value: impl FnMut(&mut StdRng) -> T::Native,
) -> PrimitiveArray<T> {
    let mut rng = StdRng::seed_from_u64(42);
    (0..SIZE)
        .map(|_| {
            if rng.random::<f32>() < NULL_DENSITY {
                None
            } else {
                Some(value(&mut rng))
            }
        })
        .collect()
}

fn run_benchmark(
    c: &mut Criterion,
    name: &str,
    array: &ArrayRef,
    scale: i32,
    enable_ansi_mode: bool,
) {
    let round_func = SparkRound::new();
    let return_type = array.data_type().clone();
    let args = vec![
        ColumnarValue::Array(Arc::clone(array)),
        ColumnarValue::Scalar(ScalarValue::Int32(Some(scale))),
    ];
    let arg_fields: Vec<_> = args
        .iter()
        .enumerate()
        .map(|(idx, arg)| Field::new(format!("arg_{idx}"), arg.data_type(), true).into())
        .collect();
    let mut config_options = ConfigOptions::default();
    config_options.execution.enable_ansi_mode = enable_ansi_mode;
    let config_options = Arc::new(config_options);

    c.bench_function(
        &format!("{name}/scale={scale}/ansi={enable_ansi_mode}/size={SIZE}"),
        |b| {
            b.iter(|| {
                black_box(
                    round_func
                        .invoke_with_args(ScalarFunctionArgs {
                            args: args.clone(),
                            arg_fields: arg_fields.clone(),
                            number_rows: SIZE,
                            return_field: Arc::new(Field::new(
                                "f",
                                return_type.clone(),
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

fn criterion_benchmark(c: &mut Criterion) {
    // Integer tests

    // The ends are cut by 10 so that no value overflows at scale -1 for ANSI.
    // Each type runs at -1 and at its largest factor that fits in the type.

    // This case for Int8 also stands for Int16, which takes the same widened code path
    let int8: ArrayRef = Arc::new(generate::<Int8Type>(|rng| {
        rng.random_range(i8::MIN + 10..=i8::MAX - 10)
    }));
    let int32: ArrayRef = Arc::new(generate::<Int32Type>(|rng| {
        rng.random_range(i32::MIN + 10..=i32::MAX - 10)
    }));
    let int64: ArrayRef = Arc::new(generate::<Int64Type>(|rng| {
        rng.random_range(i64::MIN + 10..=i64::MAX - 10)
    }));
    // Multiples of 10 make the rounding direction predictable at scale -1
    let int32_multiples: ArrayRef = Arc::new(generate::<Int32Type>(|rng| {
        rng.random_range(i32::MIN / 10..=i32::MAX / 10) * 10
    }));
    let int64_multiples: ArrayRef = Arc::new(generate::<Int64Type>(|rng| {
        rng.random_range(i64::MIN / 10..=i64::MAX / 10) * 10
    }));

    // Float tests
    let float64: ArrayRef = Arc::new(generate::<Float64Type>(|rng| {
        rng.random_range(-1_000_000_000.0..1_000_000_000.0)
    }));

    let cases: [(&str, ArrayRef, &[i32]); 6] = [
        ("round_int8", int8, &[-1, -2]),
        // Int32 at scale -10 handles the first factor that overflows i32
        ("round_int32", int32, &[-1, -9, -10]),
        // Int64 at scale 0 returns the input unchanged, which shows the call overhead
        ("round_int64", int64, &[0, -1, -18]),
        ("round_int32_multiples_of_10", int32_multiples, &[-1]),
        ("round_int64_multiples_of_10", int64_multiples, &[-1]),
        ("round_float64", float64, &[-1]),
    ];
    for (name, array, scales) in cases {
        for &scale in scales {
            for enable_ansi_mode in [false, true] {
                run_benchmark(c, name, &array, scale, enable_ansi_mode);
            }
        }
    }
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
