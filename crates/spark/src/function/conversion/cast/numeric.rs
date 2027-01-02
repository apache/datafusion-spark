// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Casts from numeric types.
//!
//! Ported from Comet's `native/spark-expr/src/conversion_funcs/numeric.rs`.

use std::fmt::{Display, LowerExp};
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, BinaryArray, PrimitiveArray,
};
use arrow::buffer::{BooleanBuffer, NullBuffer, OffsetBuffer};
use arrow::datatypes::{
    DataType, Decimal128Type, DecimalType, Float32Type, Float64Type, Int8Type, Int16Type,
    Int32Type, Int64Type, TimestampMicrosecondType, validate_decimal_precision_and_scale,
};
use arrow::temporal_conversions::MICROSECONDS;
use datafusion_common::{DataFusionError, Result, internal_err};
use num_traits::{AsPrimitive, Bounded, Float};

use crate::function::decimal_utils::{decimal128_to_f64, java_big_decimal_text};
use crate::function::float_utils::java_float_text;
use crate::{EvalMode, SparkError};

/// Casts integral seconds since the epoch to a timestamp, like Spark's
/// `SECONDS.toMicros`, which saturates on overflow in every eval mode.
pub(super) fn cast_int_to_timestamp(
    array: &ArrayRef,
    target_tz: &Option<Arc<str>>,
) -> Result<ArrayRef> {
    fn micros<T>(array: &ArrayRef) -> PrimitiveArray<TimestampMicrosecondType>
    where
        T: ArrowPrimitiveType,
        T::Native: Into<i64>,
    {
        array
            .as_primitive::<T>()
            .unary(|seconds| seconds.into().saturating_mul(MICROSECONDS))
    }

    let micros = match array.data_type() {
        DataType::Int8 => micros::<Int8Type>(array),
        DataType::Int16 => micros::<Int16Type>(array),
        DataType::Int32 => micros::<Int32Type>(array),
        DataType::Int64 => micros::<Int64Type>(array),
        other => return internal_err!("cast_int_to_timestamp: unexpected {other}"),
    };
    Ok(Arc::new(micros.with_timezone_opt(target_tz.clone())))
}

/// Casts fractional seconds since the epoch to a timestamp. Spark widens a
/// `FLOAT` to `DOUBLE` first.
///
/// | Mode   | NaN or infinite      | Out of range                   |
/// |--------|----------------------|--------------------------------|
/// | LEGACY | NULL                 | Saturates, like Scala's `toLong` |
/// | ANSI   | `CAST_INVALID_INPUT` | `CAST_OVERFLOW`                |
/// | TRY    | NULL                 | NULL                           |
///
/// Comet returns NULL for an out-of-range value in LEGACY mode, while Spark's
/// `doubleToTimestamp` saturates.
pub(super) fn cast_float_to_timestamp(
    array: &ArrayRef,
    target_tz: &Option<Arc<str>>,
    eval_mode: EvalMode,
) -> Result<ArrayRef> {
    let micros = match array.data_type() {
        DataType::Float32 => {
            float_to_timestamp(array.as_primitive::<Float32Type>(), eval_mode)?
        }
        DataType::Float64 => {
            float_to_timestamp(array.as_primitive::<Float64Type>(), eval_mode)?
        }
        other => return internal_err!("cast_float_to_timestamp: unexpected {other}"),
    };
    Ok(Arc::new(micros.with_timezone_opt(target_tz.clone())))
}

fn float_to_timestamp<T>(
    array: &PrimitiveArray<T>,
    eval_mode: EvalMode,
) -> Result<PrimitiveArray<TimestampMicrosecondType>>
where
    T: ArrowPrimitiveType,
    T::Native: Into<f64>,
{
    Ok(match eval_mode {
        EvalMode::Legacy => float_to_micros_nulling(array, f64::is_finite),
        EvalMode::Try => float_to_micros_nulling(array, |seconds| {
            float_timestamp_micros(seconds).is_some()
        }),
        // `try_unary` skips null slots, so a NaN under a null is not raised.
        EvalMode::Ansi => array.try_unary(|value| {
            let seconds = value.into();
            float_timestamp_micros(seconds)
                .ok_or_else(|| DataFusionError::from(float_timestamp_error(seconds)))
        })?,
    })
}

/// Converts seconds to microseconds, and nulls the rows where `is_valid` is
/// false. `as` saturates, like Scala's `Double.toLong`.
///
/// The conversion and the validity check are separate passes, so both
/// vectorize, and an array where nothing becomes null keeps its null buffer.
fn float_to_micros_nulling<T>(
    array: &PrimitiveArray<T>,
    is_valid: impl Fn(f64) -> bool,
) -> PrimitiveArray<TimestampMicrosecondType>
where
    T: ArrowPrimitiveType,
    T::Native: Into<f64>,
{
    let micros = array.unary(|value| (value.into() * MICROSECONDS as f64) as i64);
    let values = array.values();
    let valid = BooleanBuffer::collect_bool(array.len(), |i| is_valid(values[i].into()));
    if valid.count_set_bits() == array.len() {
        return micros;
    }
    let nulls = NullBuffer::union(array.nulls(), Some(&NullBuffer::new(valid)));
    let (_, values, _) = micros.into_parts();
    PrimitiveArray::new(values, nulls)
}

/// Seconds since the epoch as microseconds, or `None` when the value is NaN,
/// infinite, or out of range, like Spark's `doubleToTimestampAnsi`.
fn float_timestamp_micros(seconds: f64) -> Option<i64> {
    // Spark's check from `DoubleExactNumeric.toLong` is
    // `floor(x) <= Long.MaxValue && ceil(x) >= Long.MinValue`, with the bounds
    // converted to double. Doubles that large are whole numbers, so it is a
    // bounds check, which NaN and infinity fail. A value that passes is
    // truncated toward zero.
    let micros = seconds * MICROSECONDS as f64;
    (i64::MIN as f64..=i64::MAX as f64)
        .contains(&micros)
        .then_some(micros as i64)
}

/// The ANSI error for a value [`float_timestamp_micros`] rejects. The source
/// type is `DOUBLE` even for a `FLOAT` array, because Spark widens it first.
fn float_timestamp_error(seconds: f64) -> SparkError {
    if !seconds.is_finite() {
        SparkError::InvalidInputInCastToDatetime {
            value: java_double_literal(seconds),
            from_type: "DOUBLE".to_string(),
            to_type: "TIMESTAMP".to_string(),
        }
    } else {
        // The overflow is in the conversion of the product to a long.
        SparkError::CastOverflow {
            value: java_double_literal(seconds * MICROSECONDS as f64),
            from_type: "DOUBLE".to_string(),
            to_type: "BIGINT".to_string(),
        }
    }
}

/// A double as Spark's `toSQLValue` writes it for an error: `NaN`, `Infinity`
/// and `-Infinity` as words, and otherwise Java's `Double.toString` with a `D`
/// suffix, such as `128.0D` or `1.0E25D`.
fn java_double_literal(value: f64) -> String {
    if value.is_finite() {
        format!("{}D", java_float_text(value))
    } else {
        java_float_sql_text(value)
    }
}

/// A float as Spark's `toSQLValue` writes it for an error: `NaN`, `Infinity`
/// and `-Infinity` as words, and otherwise Java's `Float.toString` with no
/// suffix, such as `3.0E9`.
fn java_float_sql_text<T>(value: T) -> String
where
    T: LowerExp + Float,
{
    if value.is_nan() {
        "NaN".to_string()
    } else if value.is_infinite() {
        if value.is_sign_positive() {
            "Infinity"
        } else {
            "-Infinity"
        }
        .to_string()
    } else {
        java_float_text(value)
    }
}

/// Narrows an integral type, as Spark's `castToInt`, `castToShort` and
/// `castToByte` do:
///
/// | Mode   | Out of range                      |
/// |--------|-----------------------------------|
/// | LEGACY | Keeps the low-order bits          |
/// | ANSI   | `CAST_OVERFLOW`                   |
/// | TRY    | NULL                              |
///
/// In LEGACY mode Spark narrows to `SMALLINT` and `TINYINT` through `INT`, which
/// keeps the same low-order bits as narrowing directly.
pub(super) fn cast_int_to_int(
    array: &ArrayRef,
    to_type: &DataType,
    eval_mode: EvalMode,
) -> Result<ArrayRef> {
    use DataType::*;
    // Spark's `toSQLValue` writes a BIGINT with an `L` suffix and a SMALLINT
    // with an `S` suffix in the error message.
    match (array.data_type(), to_type) {
        (Int64, Int32) => {
            narrow_int::<Int64Type, Int32Type>(array, eval_mode, "BIGINT", "INT", "L")
        }
        (Int64, Int16) => narrow_int::<Int64Type, Int16Type>(
            array, eval_mode, "BIGINT", "SMALLINT", "L",
        ),
        (Int64, Int8) => {
            narrow_int::<Int64Type, Int8Type>(array, eval_mode, "BIGINT", "TINYINT", "L")
        }
        (Int32, Int16) => {
            narrow_int::<Int32Type, Int16Type>(array, eval_mode, "INT", "SMALLINT", "")
        }
        (Int32, Int8) => {
            narrow_int::<Int32Type, Int8Type>(array, eval_mode, "INT", "TINYINT", "")
        }
        (Int16, Int8) => narrow_int::<Int16Type, Int8Type>(
            array, eval_mode, "SMALLINT", "TINYINT", "S",
        ),
        (from, to) => {
            internal_err!("cast_int_to_int: unexpected cast from {from} to {to}")
        }
    }
}

fn narrow_int<F, T>(
    array: &ArrayRef,
    eval_mode: EvalMode,
    from_type: &str,
    to_type: &str,
    literal_suffix: &str,
) -> Result<ArrayRef>
where
    F: ArrowPrimitiveType,
    T: ArrowPrimitiveType,
    F::Native: AsPrimitive<T::Native> + Display,
    T::Native: TryFrom<F::Native>,
{
    let array = array.as_primitive::<F>();
    // Whether every slot fits, including the slots under nulls. A `fold` that
    // does not short-circuit vectorizes, where `all` does not. When everything
    // fits, ANSI and TRY give the same result as the wrapping cast.
    let all_fit = || {
        array.values().iter().fold(true, |fits, value| {
            fits & T::Native::try_from(*value).is_ok()
        })
    };
    let result: PrimitiveArray<T> = match eval_mode {
        // A wrapping `as` keeps the low-order bits. It cannot fail, so it maps
        // the values in one pass and keeps the null buffer.
        EvalMode::Legacy => array.unary(|value| value.as_()),
        EvalMode::Ansi | EvalMode::Try if all_fit() => array.unary(|value| value.as_()),
        EvalMode::Try => array.unary_opt(|value| T::Native::try_from(value).ok()),
        // `try_unary` skips null slots, so a value under a null is not raised.
        EvalMode::Ansi => array.try_unary(|value| {
            T::Native::try_from(value).map_err(|_| {
                DataFusionError::from(SparkError::CastOverflow {
                    value: format!("{value}{literal_suffix}"),
                    from_type: from_type.to_string(),
                    to_type: to_type.to_string(),
                })
            })
        })?,
    };
    Ok(Arc::new(result))
}

/// Casts an integral type to `DECIMAL(precision, scale)`, as Spark's
/// `castToDecimal` does with `changePrecision`:
///
/// | Mode   | Does not fit                 |
/// |--------|------------------------------|
/// | LEGACY | NULL                         |
/// | ANSI   | `NUMERIC_VALUE_OUT_OF_RANGE` |
/// | TRY    | NULL                         |
///
/// The ANSI error shows the integer before scaling, because Spark's
/// `Decimal.changePrecision` only updates the value when it succeeds.
pub(super) fn cast_int_to_decimal(
    array: &ArrayRef,
    precision: u8,
    scale: i8,
    eval_mode: EvalMode,
) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::Int8 => int_to_decimal::<Int8Type>(array, precision, scale, eval_mode),
        DataType::Int16 => {
            int_to_decimal::<Int16Type>(array, precision, scale, eval_mode)
        }
        DataType::Int32 => {
            int_to_decimal::<Int32Type>(array, precision, scale, eval_mode)
        }
        DataType::Int64 => {
            int_to_decimal::<Int64Type>(array, precision, scale, eval_mode)
        }
        other => internal_err!("cast_int_to_decimal: unexpected {other}"),
    }
}

fn int_to_decimal<T>(
    array: &ArrayRef,
    precision: u8,
    scale: i8,
    eval_mode: EvalMode,
) -> Result<ArrayRef>
where
    T: ArrowPrimitiveType,
    T::Native: Into<i128> + Bounded,
{
    // The scale is then at most 38, so `10^scale` fits an `i128`.
    validate_decimal_precision_and_scale::<Decimal128Type>(precision, scale)?;
    let array = array.as_primitive::<T>();

    // `10^scale`, computed once. A negative scale rounds instead.
    let multiplier = u32::try_from(scale).ok().map(|scale| 10_i128.pow(scale));
    let fits = |value: i128| {
        match multiplier {
            Some(multiplier) => value.checked_mul(multiplier),
            None => Some(round_to_negative_scale(value, scale)),
        }
        .filter(|scaled| Decimal128Type::is_valid_decimal_precision(*scaled, precision))
    };

    // When both bounds of the source type fit, every value does, so neither the
    // multiplication nor the precision check can fail, and one pass without a
    // check is enough. It also scales the slots under nulls, which hold values
    // of the same type, and keeps the null buffer.
    let decimals: PrimitiveArray<Decimal128Type> = if fits(T::Native::min_value().into())
        .is_some()
        && fits(T::Native::max_value().into()).is_some()
    {
        match multiplier {
            Some(multiplier) => array.unary(|value| value.into() * multiplier),
            None => array.unary(|value| round_to_negative_scale(value.into(), scale)),
        }
    } else {
        // `unary_opt` only maps the valid slots, and nulls a value that does
        // not fit.
        let decimals = array.unary_opt(|value| fits(value.into()));
        // A null count above the input's means a value did not fit. Only then
        // does ANSI mode look for the first one, for Spark's error.
        if eval_mode == EvalMode::Ansi
            && decimals.null_count() > array.null_count()
            && let Some(value) = array
                .iter()
                .flatten()
                .map(Into::<i128>::into)
                .find(|value| fits(*value).is_none())
        {
            return Err(SparkError::NumericValueOutOfRange {
                value: value.to_string(),
                precision,
                scale,
            }
            .into());
        }
        decimals
    };
    Ok(Arc::new(
        decimals.with_precision_and_scale(precision, scale)?,
    ))
}

/// The unscaled value of `value` at a negative `scale`, which Spark only allows
/// with `spark.sql.legacy.allowNegativeScaleOfDecimal`. It rounds half up, as
/// Spark's `Decimal.changePrecision` does.
fn round_to_negative_scale(value: i128, scale: i8) -> i128 {
    // An integral value has fewer digits than any divisor that overflows, so it
    // rounds to 0.
    let Some(divisor) = 10_i128.checked_pow(u32::from(scale.unsigned_abs())) else {
        return 0;
    };
    let (quotient, dropped) = (value / divisor, value % divisor);
    if dropped.unsigned_abs() * 2 >= divisor.unsigned_abs() {
        quotient + dropped.signum()
    } else {
        quotient
    }
}

/// Casts an integral type to `BINARY`, as Spark's `NumberConverter.toBinary`
/// does: the big-endian bytes of the value, at the width of its type, so a
/// `TINYINT` is 1 byte and a `BIGINT` is 8.
///
/// Spark only allows this cast in LEGACY mode: it is in `Cast.canCast`, but
/// not in `canAnsiCast`, which `canTryCast` also uses for scalar types.
pub(super) fn cast_int_to_binary(array: &ArrayRef) -> Result<ArrayRef> {
    Ok(match array.data_type() {
        DataType::Int8 => {
            int_to_binary(array.as_primitive::<Int8Type>(), i8::to_be_bytes)
        }
        DataType::Int16 => {
            int_to_binary(array.as_primitive::<Int16Type>(), i16::to_be_bytes)
        }
        DataType::Int32 => {
            int_to_binary(array.as_primitive::<Int32Type>(), i32::to_be_bytes)
        }
        DataType::Int64 => {
            int_to_binary(array.as_primitive::<Int64Type>(), i64::to_be_bytes)
        }
        other => return internal_err!("cast_int_to_binary: unexpected {other}"),
    })
}

/// Every value has the same width, so the bytes are written in one pass and
/// the offsets step by `N`, where Comet appends each row to a builder. A slot
/// under a null keeps its bytes, which Arrow allows, and the null buffer is
/// reused.
fn int_to_binary<T, const N: usize>(
    array: &PrimitiveArray<T>,
    to_be_bytes: impl Fn(T::Native) -> [u8; N],
) -> ArrayRef
where
    T: ArrowPrimitiveType,
{
    let values: Vec<u8> = array
        .values()
        .iter()
        .flat_map(|value| to_be_bytes(*value))
        .collect();
    let offsets = OffsetBuffer::from_lengths(std::iter::repeat_n(N, array.len()));
    Arc::new(BinaryArray::new(
        offsets,
        values.into(),
        array.nulls().cloned(),
    ))
}

/// Casts a `FLOAT` or `DOUBLE` to an integral type, as Spark's `castToInt`,
/// `castToLong`, `castToShort` and `castToByte` do:
///
/// | Mode   | Not in range, NaN or infinite                       |
/// |--------|-----------------------------------------------------|
/// | LEGACY | Truncates and saturates, and NaN is 0, like `d2i`   |
/// | ANSI   | `CAST_OVERFLOW`                                     |
/// | TRY    | NULL                                                |
///
/// A `FLOAT` widens to a `DOUBLE` exactly, so both go through `f64` with the
/// same results.
pub(super) fn cast_float_to_int(
    array: &ArrayRef,
    to_type: &DataType,
    eval_mode: EvalMode,
) -> Result<ArrayRef> {
    use DataType::*;
    // Spark writes a DOUBLE in the error with a `D` suffix, and a FLOAT without
    // one.
    match (array.data_type(), to_type) {
        (Float32, Int8) => float_to_int::<Float32Type, Int8Type>(
            array,
            eval_mode,
            "FLOAT",
            "TINYINT",
            java_float_sql_text,
        ),
        (Float32, Int16) => float_to_int::<Float32Type, Int16Type>(
            array,
            eval_mode,
            "FLOAT",
            "SMALLINT",
            java_float_sql_text,
        ),
        (Float32, Int32) => float_to_int::<Float32Type, Int32Type>(
            array,
            eval_mode,
            "FLOAT",
            "INT",
            java_float_sql_text,
        ),
        (Float32, Int64) => float_to_int::<Float32Type, Int64Type>(
            array,
            eval_mode,
            "FLOAT",
            "BIGINT",
            java_float_sql_text,
        ),
        (Float64, Int8) => float_to_int::<Float64Type, Int8Type>(
            array,
            eval_mode,
            "DOUBLE",
            "TINYINT",
            java_double_literal,
        ),
        (Float64, Int16) => float_to_int::<Float64Type, Int16Type>(
            array,
            eval_mode,
            "DOUBLE",
            "SMALLINT",
            java_double_literal,
        ),
        (Float64, Int32) => float_to_int::<Float64Type, Int32Type>(
            array,
            eval_mode,
            "DOUBLE",
            "INT",
            java_double_literal,
        ),
        (Float64, Int64) => float_to_int::<Float64Type, Int64Type>(
            array,
            eval_mode,
            "DOUBLE",
            "BIGINT",
            java_double_literal,
        ),
        (from, to) => {
            internal_err!("cast_float_to_int: unexpected cast from {from} to {to}")
        }
    }
}

fn float_to_int<F, T>(
    array: &ArrayRef,
    eval_mode: EvalMode,
    from_type: &str,
    to_type: &str,
    literal: fn(F::Native) -> String,
) -> Result<ArrayRef>
where
    F: ArrowPrimitiveType,
    F::Native: Into<f64>,
    T: ArrowPrimitiveType,
    T::Native: FromDouble,
{
    let array = array.as_primitive::<F>();
    let exact = |value: F::Native| T::Native::exact(value.into());
    let legacy = |value: F::Native| T::Native::legacy(value.into());
    // Whether every slot fits, including the slots under nulls. A `fold` that
    // does not short-circuit vectorizes. Where a value fits, the LEGACY
    // conversion gives the same result as the exact one.
    let all_fit = || {
        array
            .values()
            .iter()
            .fold(true, |fits, value| fits & exact(*value).is_some())
    };
    let result: PrimitiveArray<T> = match eval_mode {
        EvalMode::Legacy => array.unary(legacy),
        EvalMode::Ansi | EvalMode::Try if all_fit() => array.unary(legacy),
        EvalMode::Try => array.unary_opt(exact),
        // `try_unary` skips null slots, so a value under a null is not raised.
        EvalMode::Ansi => array.try_unary(|value| {
            exact(value).ok_or_else(|| {
                DataFusionError::from(SparkError::CastOverflow {
                    value: literal(value),
                    from_type: from_type.to_string(),
                    to_type: to_type.to_string(),
                })
            })
        })?,
    };
    Ok(Arc::new(result))
}

/// Spark's conversions from a double to an integral type.
trait FromDouble: Sized {
    /// LEGACY mode: `Numeric.toInt` or `toLong`, which truncate toward zero and
    /// saturate, with NaN as 0, like the JVM's `d2i` and `d2l` and Rust's `as`.
    /// `SMALLINT` and `TINYINT` then keep the low-order bits of the `INT`.
    fn legacy(value: f64) -> Self;

    /// ANSI mode: `DoubleExactNumeric.toInt` or `toLong`, which require
    /// `floor(x) <= MAX && ceil(x) >= MIN` with the bounds as doubles. NaN fails
    /// both. `SMALLINT` and `TINYINT` then require the `INT` to fit.
    fn exact(value: f64) -> Option<Self>;
}

fn fits_range(value: f64, min: f64, max: f64) -> bool {
    value.floor() <= max && value.ceil() >= min
}

impl FromDouble for i64 {
    fn legacy(value: f64) -> Self {
        value as i64
    }

    fn exact(value: f64) -> Option<Self> {
        fits_range(value, i64::MIN as f64, i64::MAX as f64).then_some(value as i64)
    }
}

impl FromDouble for i32 {
    fn legacy(value: f64) -> Self {
        value as i32
    }

    fn exact(value: f64) -> Option<Self> {
        fits_range(value, f64::from(i32::MIN), f64::from(i32::MAX))
            .then_some(value as i32)
    }
}

impl FromDouble for i16 {
    fn legacy(value: f64) -> Self {
        value as i32 as i16
    }

    fn exact(value: f64) -> Option<Self> {
        i32::exact(value).and_then(|value| i16::try_from(value).ok())
    }
}

impl FromDouble for i8 {
    fn legacy(value: f64) -> Self {
        value as i32 as i8
    }

    fn exact(value: f64) -> Option<Self> {
        i32::exact(value).and_then(|value| i8::try_from(value).ok())
    }
}

/// Casts a `DECIMAL` to an integral type, as Spark's `castToInt`, `castToLong`,
/// `castToShort` and `castToByte` do:
///
/// | Mode   | Not in range                                                |
/// |--------|-------------------------------------------------------------|
/// | LEGACY | Truncates toward zero and keeps the low-order bits          |
/// | ANSI   | `CAST_OVERFLOW`                                             |
/// | TRY    | NULL                                                        |
///
/// LEGACY is `Decimal.toLong` and then `toInt`, `toShort` or `toByte`, which
/// truncate exactly. ANSI and TRY to `BIGINT` are `roundToLong`, which also
/// truncates exactly.
///
/// ANSI and TRY to `INT`, `SMALLINT` and `TINYINT` go through `roundToInt`,
/// which depends on how Spark holds the decimal. A compact decimal, held in a
/// `long`, truncates exactly. An expanded one, held in a `BigDecimal`, becomes
/// the nearest double, is checked with `floor` and `ceil`, and is truncated as
/// a double, so `1.99999999999999999999` gives 2 and `2147483647.9999999999`
/// overflows `INT`. Spark reads a column of precision 18 or less as compact and
/// a wider one as expanded, so this keys on the precision. A literal, which
/// Spark always holds expanded, can still differ at precision 18 or less (see
/// apache/datafusion-comet#7866). So can a wide decimal computed from a compact
/// one, which Spark keeps compact: for a `DECIMAL(18, 17)` column `d` holding
/// `1.99999999999999999`, `CAST(CAST(d AS DECIMAL(22, 17)) AS INT)` is 1 in
/// Spark and 2 here.
pub(super) fn cast_decimal_to_int(
    array: &ArrayRef,
    to_type: &DataType,
    eval_mode: EvalMode,
) -> Result<ArrayRef> {
    let DataType::Decimal128(precision, scale) = *array.data_type() else {
        return internal_err!("cast_decimal_to_int: unexpected {}", array.data_type());
    };
    let integral = DecimalIntegral::new(precision, scale)?;
    let cast = DecimalToInt {
        precision,
        scale,
        integral,
        eval_mode,
    };
    match to_type {
        DataType::Int8 => cast.round_to_int::<Int8Type>(array, "TINYINT"),
        DataType::Int16 => cast.round_to_int::<Int16Type>(array, "SMALLINT"),
        DataType::Int32 => cast.round_to_int::<Int32Type>(array, "INT"),
        DataType::Int64 => cast.apply::<Int64Type>(array, "BIGINT", true, |value| {
            integral
                .exact(value)
                .and_then(|value| i64::try_from(value).ok())
        }),
        other => internal_err!("cast_decimal_to_int: unexpected target {other}"),
    }
}

struct DecimalToInt {
    precision: u8,
    scale: i8,
    integral: DecimalIntegral,
    eval_mode: EvalMode,
}

impl DecimalToInt {
    /// `roundToInt` and then the range of the target. Above precision 18 the
    /// decimal is expanded, so it goes through the nearest double, with the same
    /// check as a `DOUBLE` cast.
    fn round_to_int<T>(&self, array: &ArrayRef, to_type: &str) -> Result<ArrayRef>
    where
        T: ArrowPrimitiveType,
        T::Native: Into<i128> + Bounded + FromDouble + TryFrom<i128>,
        i128: AsPrimitive<T::Native>,
    {
        let (scale, integral) = (self.scale, self.integral);
        if self.precision > 18 {
            self.apply::<T>(array, to_type, false, |value| {
                if value.unsigned_abs() > 1 << 53
                    && let DecimalIntegral::Divide(divisor) = integral
                {
                    let whole = value / divisor;
                    let rest = (value - whole * divisor).abs();
                    // Below 2^31 a double is within 2^-23 of the exact value
                    if whole.unsigned_abs() < 1 << 31 && divisor - rest > divisor >> 20 {
                        return T::Native::try_from(whole).ok();
                    }
                }
                T::Native::exact(decimal128_to_f64(value, scale))
            })
        } else {
            self.apply::<T>(array, to_type, true, |value| {
                integral
                    .exact(value)
                    .and_then(|value| T::Native::try_from(value).ok())
            })
        }
    }

    /// `truncates` says whether `exact` truncates toward zero like LEGACY, so
    /// that a value which fits gives the same result either way. Only then can
    /// the checks below be skipped.
    fn apply<T>(
        &self,
        array: &ArrayRef,
        to_type: &str,
        truncates: bool,
        exact: impl Fn(i128) -> Option<T::Native>,
    ) -> Result<ArrayRef>
    where
        T: ArrowPrimitiveType,
        T::Native: Into<i128> + Bounded,
        i128: AsPrimitive<T::Native>,
    {
        let (precision, scale, integral) = (self.precision, self.scale, self.integral);
        let decimals = array.as_primitive::<Decimal128Type>();
        let legacy = |value: i128| -> T::Native { integral.wrapping(value).as_() };

        // When the largest integral part the type can hold, 10^(precision -
        // scale) - 1, fits the target, every value does, and no check is needed.
        let always_fits = truncates
            && u32::try_from(i32::from(precision) - i32::from(scale))
                .ok()
                .and_then(|digits| 10_i128.checked_pow(digits))
                .is_some_and(|limit| {
                    limit - 1 <= T::Native::max_value().into()
                        && 1 - limit >= T::Native::min_value().into()
                });

        // The division is most of the cost, so LEGACY uses `try_unary` with a
        // closure that cannot fail. It skips the slots under nulls, which
        // `unary` would divide.
        let result: PrimitiveArray<T> = match self.eval_mode {
            EvalMode::Legacy => {
                decimals.try_unary(|value| Ok::<_, DataFusionError>(legacy(value)))?
            }
            EvalMode::Ansi | EvalMode::Try if always_fits => {
                decimals.try_unary(|value| Ok::<_, DataFusionError>(legacy(value)))?
            }
            // Otherwise check every slot, including the slots under nulls, with a
            // `fold` that does not short-circuit, so it vectorizes. Where a value
            // fits, the LEGACY conversion gives the same result as the exact one.
            EvalMode::Ansi | EvalMode::Try
                if truncates
                    && decimals
                        .values()
                        .iter()
                        .fold(true, |fits, value| fits & exact(*value).is_some()) =>
            {
                decimals.unary(legacy)
            }
            EvalMode::Try => decimals.unary_opt(&exact),
            // `try_unary` skips null slots, so a value under a null is not raised.
            EvalMode::Ansi => decimals.try_unary(|value| {
                exact(value).ok_or_else(|| {
                    // Spark's `Literal.sql` for a decimal, such as `128.00BD`
                    DataFusionError::from(SparkError::CastOverflow {
                        value: format!(
                            "{}BD",
                            java_big_decimal_text(&value.to_string(), scale)
                        ),
                        from_type: format!("DECIMAL({precision},{scale})"),
                        to_type: to_type.to_string(),
                    })
                })
            })?,
        };
        Ok(Arc::new(result))
    }
}

/// How the unscaled value of a `DECIMAL` becomes its integral part.
#[derive(Debug, Clone, Copy)]
enum DecimalIntegral {
    /// Divide by `10^scale`, for a scale of 0 or more.
    Divide(i128),
    /// The same, for a precision of 18 or less, where the unscaled value fits
    /// an `i64`. An `i64` division gives the same result as an `i128` one and
    /// is much cheaper.
    DivideNarrow(i64),
    /// Multiply by `10^-scale`, for a negative scale, which Spark only allows
    /// with `spark.sql.legacy.allowNegativeScaleOfDecimal`.
    Multiply(i128),
}

impl DecimalIntegral {
    fn new(precision: u8, scale: i8) -> Result<Self> {
        match 10_i128.checked_pow(u32::from(scale.unsigned_abs())) {
            Some(factor) if scale >= 0 && precision <= 18 => {
                Ok(Self::DivideNarrow(factor as i64))
            }
            Some(factor) if scale >= 0 => Ok(Self::Divide(factor)),
            Some(factor) => Ok(Self::Multiply(factor)),
            None => internal_err!("unsupported decimal scale {scale}"),
        }
    }

    /// Truncates toward zero. For a negative scale, the product keeps its
    /// low-order bits, as `BigDecimal.longValue` does.
    fn wrapping(self, value: i128) -> i128 {
        match self {
            Self::Divide(divisor) => value / divisor,
            Self::DivideNarrow(divisor) => i128::from(value as i64 / divisor),
            Self::Multiply(multiplier) => value.wrapping_mul(multiplier),
        }
    }

    /// Truncates toward zero, or `None` if the integral part overflows.
    fn exact(self, value: i128) -> Option<i128> {
        match self {
            Self::Divide(divisor) => Some(value / divisor),
            Self::DivideNarrow(divisor) => Some(i128::from(value as i64 / divisor)),
            Self::Multiply(multiplier) => value.checked_mul(multiplier),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        BinaryArray, Decimal128Array, Float32Array, Float64Array, Int8Array, Int16Array,
        Int32Array, Int64Array, TimestampMicrosecondArray,
    };

    fn utc() -> Option<Arc<str>> {
        Some("UTC".into())
    }

    fn micros(array: &ArrayRef) -> &TimestampMicrosecondArray {
        array.as_primitive::<TimestampMicrosecondType>()
    }

    #[test]
    fn test_int_to_timestamp() {
        let array: ArrayRef = Arc::new(Int8Array::from(vec![Some(-128), None, Some(1)]));
        let result = cast_int_to_timestamp(&array, &utc()).unwrap();
        assert_eq!(
            micros(&result),
            &TimestampMicrosecondArray::from(vec![
                Some(-128_000_000),
                None,
                Some(1_000_000)
            ])
            .with_timezone("UTC")
        );
    }

    #[test]
    fn test_int_to_timestamp_saturates() {
        let array: ArrayRef = Arc::new(Int64Array::from(vec![i64::MAX, i64::MIN]));
        let result = cast_int_to_timestamp(&array, &None).unwrap();
        assert_eq!(micros(&result).values(), &[i64::MAX, i64::MIN]);
        assert_eq!(
            result.data_type(),
            &DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None)
        );
    }

    fn float_input() -> ArrayRef {
        Arc::new(Float64Array::from(vec![
            Some(1.5),
            Some(-1.0000005),
            None,
            Some(f64::NAN),
            Some(f64::INFINITY),
            Some(1e19),
            Some(-1e19),
        ]))
    }

    #[test]
    fn test_float_to_timestamp_legacy() {
        let result =
            cast_float_to_timestamp(&float_input(), &utc(), EvalMode::Legacy).unwrap();
        assert_eq!(
            micros(&result),
            &TimestampMicrosecondArray::from(vec![
                Some(1_500_000),
                // Truncated toward zero.
                Some(-1_000_000),
                None,
                None,
                None,
                Some(i64::MAX),
                Some(i64::MIN),
            ])
            .with_timezone("UTC")
        );
    }

    #[test]
    fn test_float_to_timestamp_try() {
        let result =
            cast_float_to_timestamp(&float_input(), &utc(), EvalMode::Try).unwrap();
        assert_eq!(
            micros(&result),
            &TimestampMicrosecondArray::from(vec![
                Some(1_500_000),
                Some(-1_000_000),
                None,
                None,
                None,
                None,
                None,
            ])
            .with_timezone("UTC")
        );
    }

    #[test]
    fn test_float_to_timestamp_ansi() {
        let cast = |value: f64| {
            let array: ArrayRef = Arc::new(Float64Array::from(vec![value]));
            cast_float_to_timestamp(&array, &utc(), EvalMode::Ansi)
        };
        assert_eq!(micros(&cast(1.5).unwrap()).value(0), 1_500_000);

        let error = cast(f64::NAN).unwrap_err();
        assert_eq!(
            SparkError::find(&error),
            Some(&SparkError::InvalidInputInCastToDatetime {
                value: "NaN".to_string(),
                from_type: "DOUBLE".to_string(),
                to_type: "TIMESTAMP".to_string(),
            }),
            "{error}"
        );
        let error = cast(f64::NEG_INFINITY).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("The value -Infinity of the type \"DOUBLE\""),
            "{error}"
        );

        let error = cast(1e19).unwrap_err();
        assert_eq!(
            SparkError::find(&error),
            Some(&SparkError::CastOverflow {
                value: "1.0E25D".to_string(),
                from_type: "DOUBLE".to_string(),
                to_type: "BIGINT".to_string(),
            }),
            "{error}"
        );

        // A NaN under a null is not an error.
        let array: ArrayRef = Arc::new(Float64Array::new(
            vec![f64::NAN].into(),
            Some(vec![false].into()),
        ));
        let result = cast_float_to_timestamp(&array, &utc(), EvalMode::Ansi).unwrap();
        assert!(result.is_null(0));
    }

    #[test]
    fn test_float_to_timestamp_keeps_null_buffer_when_nothing_becomes_null() {
        let array: ArrayRef = Arc::new(Float64Array::from(vec![1.0, 2.0]));
        for eval_mode in [EvalMode::Legacy, EvalMode::Try] {
            let result = cast_float_to_timestamp(&array, &None, eval_mode).unwrap();
            assert!(result.nulls().is_none(), "{eval_mode:?}");
        }
    }

    #[test]
    fn test_float32_widens_to_double() {
        let array: ArrayRef = Arc::new(Float32Array::from(vec![0.1f32]));
        let result = cast_float_to_timestamp(&array, &None, EvalMode::Legacy).unwrap();
        // 0.1f32 is 0.100000001490116... as a double.
        assert_eq!(micros(&result).value(0), 100_000);
    }

    #[test]
    fn test_java_double_literal() {
        assert_eq!(java_double_literal(1e25), "1.0E25D");
        assert_eq!(java_double_literal(-1.2345e19), "-1.2345E19D");
        assert_eq!(java_double_literal(f64::INFINITY), "Infinity");
    }

    #[test]
    fn test_int_to_int_legacy_keeps_low_order_bits() {
        let longs: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(2_147_483_648),
            Some(-2_147_483_649),
            Some(4_294_967_296),
            Some(i64::MAX),
            Some(300),
            None,
        ]));
        let result = cast_int_to_int(&longs, &DataType::Int32, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Int32Type>(),
            &Int32Array::from(vec![
                Some(i32::MIN),
                Some(i32::MAX),
                Some(0),
                Some(-1),
                Some(300),
                None
            ])
        );
        let result = cast_int_to_int(&longs, &DataType::Int8, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Int8Type>(),
            &Int8Array::from(vec![Some(0), Some(-1), Some(0), Some(-1), Some(44), None])
        );

        let ints: ArrayRef = Arc::new(Int32Array::from(vec![32_768, 128]));
        let result = cast_int_to_int(&ints, &DataType::Int16, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Int16Type>(),
            &Int16Array::from(vec![i16::MIN, 128])
        );
        let result = cast_int_to_int(&ints, &DataType::Int8, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Int8Type>(),
            &Int8Array::from(vec![0, i8::MIN])
        );

        let shorts: ArrayRef = Arc::new(Int16Array::from(vec![300, -129]));
        let result = cast_int_to_int(&shorts, &DataType::Int8, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Int8Type>(),
            &Int8Array::from(vec![44, 127])
        );
    }

    #[test]
    fn test_int_to_int_in_range_matches_in_every_mode() {
        let longs: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(i64::from(i32::MIN)),
            Some(i64::from(i32::MAX)),
            Some(0),
            None,
        ]));
        for eval_mode in [EvalMode::Legacy, EvalMode::Ansi, EvalMode::Try] {
            let result = cast_int_to_int(&longs, &DataType::Int32, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Int32Type>(),
                &Int32Array::from(vec![Some(i32::MIN), Some(i32::MAX), Some(0), None]),
                "{eval_mode:?}"
            );
        }
    }

    #[test]
    fn test_int_to_int_try_returns_null_on_overflow() {
        let longs: ArrayRef =
            Arc::new(Int64Array::from(vec![Some(2_147_483_648), Some(7)]));
        let result = cast_int_to_int(&longs, &DataType::Int32, EvalMode::Try).unwrap();
        assert_eq!(
            result.as_primitive::<Int32Type>(),
            &Int32Array::from(vec![None, Some(7)])
        );
    }

    /// A value under a null that does not fit fails the up-front check, so the
    /// per-row path runs, and the null stays null in ANSI and TRY mode.
    #[test]
    fn test_int_to_int_value_under_null_takes_the_checked_path() {
        let longs = Int64Array::new(
            vec![i64::MAX, 7, -8].into(),
            Some(NullBuffer::from(vec![false, true, true])),
        );
        let array: ArrayRef = Arc::new(longs);
        for eval_mode in [EvalMode::Ansi, EvalMode::Try] {
            let result = cast_int_to_int(&array, &DataType::Int16, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Int16Type>(),
                &Int16Array::from(vec![None, Some(7), Some(-8)]),
                "{eval_mode:?}"
            );
        }
    }

    /// The value in the error has Spark's literal suffix for its source type.
    #[test]
    fn test_int_to_int_ansi_overflow() {
        let cases: [(ArrayRef, DataType, &str); 6] = [
            (
                Arc::new(Int64Array::from(vec![2_147_483_648])),
                DataType::Int32,
                "The value 2147483648L of the type \"BIGINT\" cannot be cast to \"INT\" \
                 due to an overflow.",
            ),
            (
                Arc::new(Int64Array::from(vec![32_768])),
                DataType::Int16,
                "The value 32768L of the type \"BIGINT\" cannot be cast to \"SMALLINT\"",
            ),
            (
                Arc::new(Int64Array::from(vec![-129])),
                DataType::Int8,
                "The value -129L of the type \"BIGINT\" cannot be cast to \"TINYINT\"",
            ),
            (
                Arc::new(Int32Array::from(vec![-32_769])),
                DataType::Int16,
                "The value -32769 of the type \"INT\" cannot be cast to \"SMALLINT\"",
            ),
            (
                Arc::new(Int32Array::from(vec![128])),
                DataType::Int8,
                "The value 128 of the type \"INT\" cannot be cast to \"TINYINT\"",
            ),
            (
                Arc::new(Int16Array::from(vec![128])),
                DataType::Int8,
                "The value 128S of the type \"SMALLINT\" cannot be cast to \"TINYINT\"",
            ),
        ];
        for (array, to_type, message) in cases {
            let error = cast_int_to_int(&array, &to_type, EvalMode::Ansi).unwrap_err();
            assert_eq!(
                SparkError::find(&error).map(SparkError::error_class),
                Some("CAST_OVERFLOW"),
                "{error}"
            );
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    fn test_int_to_int_ansi_ignores_value_under_null() {
        let longs = Int64Array::new(
            vec![i64::MAX, 1].into(),
            Some(NullBuffer::from(vec![false, true])),
        );
        let array: ArrayRef = Arc::new(longs);
        let result = cast_int_to_int(&array, &DataType::Int32, EvalMode::Ansi).unwrap();
        assert_eq!(
            result.as_primitive::<Int32Type>(),
            &Int32Array::from(vec![None, Some(1)])
        );
    }

    #[test]
    fn test_int_to_int_sliced_input() {
        let longs: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(i64::MAX),
            Some(2_147_483_648),
            None,
            Some(5),
        ]));
        let sliced = longs.slice(1, 3);
        let result =
            cast_int_to_int(&sliced, &DataType::Int32, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Int32Type>(),
            &Int32Array::from(vec![Some(i32::MIN), None, Some(5)])
        );
    }

    fn decimals(values: Vec<Option<i128>>, precision: u8, scale: i8) -> Decimal128Array {
        Decimal128Array::from(values)
            .with_precision_and_scale(precision, scale)
            .unwrap()
    }

    /// Every INT fits `DECIMAL(20, 2)`, so this takes the unchecked pass.
    #[test]
    fn test_int_to_decimal_when_every_value_fits() {
        let ints: ArrayRef = Arc::new(Int32Array::from(vec![
            Some(i32::MIN),
            Some(0),
            Some(i32::MAX),
            None,
        ]));
        for eval_mode in [EvalMode::Legacy, EvalMode::Ansi, EvalMode::Try] {
            let result = cast_int_to_decimal(&ints, 20, 2, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Decimal128Type>(),
                &decimals(
                    vec![
                        Some(i128::from(i32::MIN) * 100),
                        Some(0),
                        Some(i128::from(i32::MAX) * 100),
                        None
                    ],
                    20,
                    2
                ),
                "{eval_mode:?}"
            );
        }
    }

    #[test]
    fn test_int_to_decimal_null_when_it_does_not_fit() {
        let longs: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(12),
            Some(123),
            Some(-100),
            None,
        ]));
        for eval_mode in [EvalMode::Legacy, EvalMode::Try] {
            // DECIMAL(3, 1) holds values up to 99.9.
            let result = cast_int_to_decimal(&longs, 3, 1, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Decimal128Type>(),
                &decimals(vec![Some(120), None, None, None], 3, 1),
                "{eval_mode:?}"
            );
        }
    }

    /// The multiplication by `10^scale` overflows an `i128` before the
    /// precision check.
    #[test]
    fn test_int_to_decimal_scaling_overflow_is_null() {
        let longs: ArrayRef = Arc::new(Int64Array::from(vec![i64::MAX, 1]));
        let result = cast_int_to_decimal(&longs, 38, 20, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Decimal128Type>(),
            &decimals(vec![None, Some(10_i128.pow(20))], 38, 20)
        );
    }

    /// The error shows the integer before scaling, as Spark's does.
    #[test]
    fn test_int_to_decimal_ansi_out_of_range() {
        let ints: ArrayRef = Arc::new(Int32Array::from(vec![Some(5), None, Some(123)]));
        let error = cast_int_to_decimal(&ints, 3, 1, EvalMode::Ansi).unwrap_err();
        assert_eq!(
            SparkError::find(&error).map(SparkError::error_class),
            Some("NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION"),
            "{error}"
        );
        assert!(
            error
                .to_string()
                .contains("123 cannot be represented as Decimal(3, 1)."),
            "{error}"
        );
    }

    #[test]
    fn test_int_to_decimal_ansi_ignores_value_under_null() {
        let longs = Int64Array::new(
            vec![1_000_000, 7].into(),
            Some(NullBuffer::from(vec![false, true])),
        );
        let array: ArrayRef = Arc::new(longs);
        let result = cast_int_to_decimal(&array, 2, 0, EvalMode::Ansi).unwrap();
        assert_eq!(
            result.as_primitive::<Decimal128Type>(),
            &decimals(vec![None, Some(7)], 2, 0)
        );
    }

    /// A negative scale rounds half up, away from zero.
    #[test]
    fn test_int_to_decimal_negative_scale_rounds_half_up() {
        // Not every INT fits DECIMAL(5, -2), so this takes the checked path.
        let ints: ArrayRef = Arc::new(Int32Array::from(vec![149, 150, -150, 151, -49]));
        let result = cast_int_to_decimal(&ints, 5, -2, EvalMode::Ansi).unwrap();
        assert_eq!(
            result.as_primitive::<Decimal128Type>(),
            &decimals(vec![Some(1), Some(2), Some(-2), Some(2), Some(0)], 5, -2)
        );
    }

    /// Every TINYINT rounds to -1, 0 or 1 at scale -2, which fits DECIMAL(5, -2),
    /// so this takes the pass without a check.
    #[test]
    fn test_int_to_decimal_negative_scale_when_every_value_fits() {
        let bytes: ArrayRef = Arc::new(Int8Array::from(vec![
            Some(-128),
            Some(-50),
            Some(-49),
            Some(49),
            Some(50),
            Some(127),
            None,
        ]));
        for eval_mode in [EvalMode::Legacy, EvalMode::Ansi, EvalMode::Try] {
            let result = cast_int_to_decimal(&bytes, 5, -2, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Decimal128Type>(),
                &decimals(
                    vec![Some(-1), Some(-1), Some(0), Some(0), Some(1), Some(1), None],
                    5,
                    -2
                ),
                "{eval_mode:?}"
            );
        }
    }
    fn binaries(values: Vec<Option<&[u8]>>) -> BinaryArray {
        BinaryArray::from(values)
    }

    /// The big-endian bytes at the width of the source type, as Spark's
    /// `NumberConverter.toBinary`.
    #[test]
    fn test_int_to_binary() {
        let bytes: ArrayRef = Arc::new(Int8Array::from(vec![Some(1), Some(-1), None]));
        assert_eq!(
            cast_int_to_binary(&bytes).unwrap().as_binary::<i32>(),
            &binaries(vec![Some(&[0x01]), Some(&[0xff]), None])
        );

        let shorts: ArrayRef = Arc::new(Int16Array::from(vec![258, -2]));
        assert_eq!(
            cast_int_to_binary(&shorts).unwrap().as_binary::<i32>(),
            &binaries(vec![Some(&[0x01, 0x02]), Some(&[0xff, 0xfe])])
        );

        let ints: ArrayRef =
            Arc::new(Int32Array::from(vec![Some(1), None, Some(i32::MIN)]));
        assert_eq!(
            cast_int_to_binary(&ints).unwrap().as_binary::<i32>(),
            &binaries(vec![
                Some(&[0x00, 0x00, 0x00, 0x01]),
                None,
                Some(&[0x80, 0x00, 0x00, 0x00])
            ])
        );

        let longs: ArrayRef = Arc::new(Int64Array::from(vec![0x0102_0304_0506_0708, -1]));
        assert_eq!(
            cast_int_to_binary(&longs).unwrap().as_binary::<i32>(),
            &binaries(vec![
                Some(&[0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08]),
                Some(&[0xff; 8])
            ])
        );
    }

    /// The offsets start at 0 for a sliced input, and the nulls follow the slice.
    #[test]
    fn test_int_to_binary_sliced_input() {
        let ints: ArrayRef =
            Arc::new(Int32Array::from(vec![Some(7), Some(256), None, Some(-256)]));
        let sliced = ints.slice(1, 3);
        let result = cast_int_to_binary(&sliced).unwrap();
        let result = result.as_binary::<i32>();
        assert_eq!(result.value_offsets(), &[0, 4, 8, 12]);
        assert_eq!(
            result,
            &binaries(vec![
                Some(&[0x00, 0x00, 0x01, 0x00]),
                None,
                Some(&[0xff, 0xff, 0xff, 0x00])
            ])
        );
    }

    /// Spark rejects integral to BINARY in ANSI and TRY mode, because the cast
    /// is not in `Cast.canAnsiCast`.
    #[test]
    fn test_int_to_binary_is_legacy_only() {
        use crate::function::conversion::cast::{SparkCastOptions, cast_array};
        let ints: ArrayRef = Arc::new(Int32Array::from(vec![1]));
        for eval_mode in [EvalMode::Ansi, EvalMode::Try] {
            let error = cast_array(
                Arc::clone(&ints),
                &DataType::Binary,
                &SparkCastOptions::new(eval_mode),
            )
            .unwrap_err();
            assert!(
                matches!(error, DataFusionError::NotImplemented(_)),
                "{eval_mode:?}: {error}"
            );
            assert!(
                error
                    .to_string()
                    .contains("cast from INT to BINARY is not supported"),
                "{eval_mode:?}: {error}"
            );
        }
    }

    fn doubles(values: Vec<Option<f64>>) -> ArrayRef {
        Arc::new(Float64Array::from(values))
    }

    /// The formatting itself is `java_float_text`, tested in `float_utils`. This
    /// covers the `D` suffix and the words for NaN and infinity.
    #[test]
    fn test_float_sql_text() {
        assert_eq!(java_double_literal(128.0), "128.0D");
        assert_eq!(java_double_literal(2_147_483_648.0), "2.147483648E9D");
        assert_eq!(java_double_literal(f64::NAN), "NaN");
        assert_eq!(java_double_literal(f64::NEG_INFINITY), "-Infinity");
        assert_eq!(java_float_sql_text(3e9_f32), "3.0E9");
        assert_eq!(java_float_sql_text(0.1_f32), "0.1");
        assert_eq!(java_float_sql_text(f32::INFINITY), "Infinity");
    }

    #[test]
    fn test_float_to_int_legacy_truncates_and_saturates() {
        let values = doubles(vec![
            Some(1.9),
            Some(-1.9),
            Some(f64::NAN),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(3e9),
            None,
        ]);
        let result =
            cast_float_to_int(&values, &DataType::Int32, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Int32Type>(),
            &Int32Array::from(vec![
                Some(1),
                Some(-1),
                Some(0),
                Some(i32::MAX),
                Some(i32::MIN),
                Some(i32::MAX),
                None
            ])
        );
        let result =
            cast_float_to_int(&values, &DataType::Int64, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Int64Type>(),
            &Int64Array::from(vec![
                Some(1),
                Some(-1),
                Some(0),
                Some(i64::MAX),
                Some(i64::MIN),
                Some(3_000_000_000),
                None
            ])
        );
    }

    /// TINYINT and SMALLINT go through INT, which saturates, and then keep the
    /// low-order bits.
    #[test]
    fn test_float_to_narrow_int_legacy_goes_through_int() {
        let values = doubles(vec![Some(300.7), Some(1e10), Some(-1e10), Some(f64::NAN)]);
        let result =
            cast_float_to_int(&values, &DataType::Int8, EvalMode::Legacy).unwrap();
        // 300 is 0x12C, i32::MAX ends in 0xFF and i32::MIN in 0x00
        assert_eq!(
            result.as_primitive::<Int8Type>(),
            &Int8Array::from(vec![44, -1, 0, 0])
        );
        let floats: ArrayRef = Arc::new(Float32Array::from(vec![32768.5_f32]));
        let result =
            cast_float_to_int(&floats, &DataType::Int16, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Int16Type>(),
            &Int16Array::from(vec![i16::MIN])
        );
    }

    /// `floor(x) <= MAX && ceil(x) >= MIN`, with the bounds as doubles.
    #[test]
    fn test_float_to_int_ansi_range_check() {
        let values = doubles(vec![
            Some(2_147_483_647.9),
            Some(-2_147_483_648.9),
            Some(127.9),
            Some(-128.9),
        ]);
        let result =
            cast_float_to_int(&values, &DataType::Int32, EvalMode::Ansi).unwrap();
        assert_eq!(
            result.as_primitive::<Int32Type>(),
            &Int32Array::from(vec![i32::MAX, i32::MIN, 127, -128])
        );
        let small = doubles(vec![Some(127.9), Some(-128.9)]);
        let result = cast_float_to_int(&small, &DataType::Int8, EvalMode::Ansi).unwrap();
        assert_eq!(
            result.as_primitive::<Int8Type>(),
            &Int8Array::from(vec![127, -128])
        );
        // 2^63 passes the check, because i64::MAX as a double is 2^63, and
        // saturates, as in Spark.
        let big = doubles(vec![Some(9_223_372_036_854_775_808.0)]);
        let result = cast_float_to_int(&big, &DataType::Int64, EvalMode::Ansi).unwrap();
        assert_eq!(result.as_primitive::<Int64Type>().value(0), i64::MAX);
        // A FLOAT of 2^31 is above INT's bound.
        let floats: ArrayRef = Arc::new(Float32Array::from(vec![2_147_483_648.0_f32]));
        assert!(cast_float_to_int(&floats, &DataType::Int32, EvalMode::Ansi).is_err());
    }

    /// The value in the error is Java's `toString`, with a `D` suffix for a
    /// DOUBLE and none for a FLOAT.
    #[test]
    fn test_float_to_int_ansi_overflow_message() {
        let cases: [(ArrayRef, DataType, &str); 6] = [
            (
                doubles(vec![Some(2_147_483_648.0)]),
                DataType::Int32,
                "The value 2.147483648E9D of the type \"DOUBLE\" cannot be cast to \"INT\" \
                 due to an overflow.",
            ),
            (
                doubles(vec![Some(128.0)]),
                DataType::Int8,
                "The value 128.0D of the type \"DOUBLE\" cannot be cast to \"TINYINT\"",
            ),
            (
                doubles(vec![Some(1e19)]),
                DataType::Int64,
                "The value 1.0E19D of the type \"DOUBLE\" cannot be cast to \"BIGINT\"",
            ),
            (
                doubles(vec![Some(f64::NAN)]),
                DataType::Int32,
                "The value NaN of the type \"DOUBLE\" cannot be cast to \"INT\"",
            ),
            (
                Arc::new(Float32Array::from(vec![3e9_f32])),
                DataType::Int32,
                "The value 3.0E9 of the type \"FLOAT\" cannot be cast to \"INT\"",
            ),
            (
                Arc::new(Float32Array::from(vec![-32768.5_f32 * 2.0])),
                DataType::Int16,
                "The value -65537.0 of the type \"FLOAT\" cannot be cast to \"SMALLINT\"",
            ),
        ];
        for (array, to_type, message) in cases {
            let error = cast_float_to_int(&array, &to_type, EvalMode::Ansi).unwrap_err();
            assert_eq!(
                SparkError::find(&error).map(SparkError::error_class),
                Some("CAST_OVERFLOW"),
                "{error}"
            );
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    fn test_float_to_int_try_returns_null() {
        let values = doubles(vec![
            Some(1.5),
            Some(f64::NAN),
            Some(3e9),
            Some(128.0),
            None,
        ]);
        let result = cast_float_to_int(&values, &DataType::Int32, EvalMode::Try).unwrap();
        assert_eq!(
            result.as_primitive::<Int32Type>(),
            &Int32Array::from(vec![Some(1), None, None, Some(128), None])
        );
        let result = cast_float_to_int(&values, &DataType::Int8, EvalMode::Try).unwrap();
        assert_eq!(
            result.as_primitive::<Int8Type>(),
            &Int8Array::from(vec![Some(1), None, None, None, None])
        );
        // 2^63 passes Spark's check for BIGINT, because Long.MaxValue as a double
        // is 2^63, and saturates, as `try_cast` does. Arrow's cast, which TRY used
        // before, returns NULL. 2^64 is out of range.
        let big = doubles(vec![
            Some(9_223_372_036_854_775_808.0),
            Some(18_446_744_073_709_551_616.0),
        ]);
        let result = cast_float_to_int(&big, &DataType::Int64, EvalMode::Try).unwrap();
        assert_eq!(
            result.as_primitive::<Int64Type>(),
            &Int64Array::from(vec![Some(i64::MAX), None])
        );
        let arrow = arrow::compute::cast(&big, &DataType::Int64).unwrap();
        assert!(arrow.is_null(0), "Arrow's cast returns NULL for 2^63");
    }

    /// A NaN under a null fails the up-front check, so the per-row path runs,
    /// and the null stays null.
    #[test]
    fn test_float_to_int_value_under_null() {
        let values = Float64Array::new(
            vec![f64::NAN, 7.5].into(),
            Some(NullBuffer::from(vec![false, true])),
        );
        let array: ArrayRef = Arc::new(values);
        for eval_mode in [EvalMode::Ansi, EvalMode::Try] {
            let result = cast_float_to_int(&array, &DataType::Int32, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Int32Type>(),
                &Int32Array::from(vec![None, Some(7)]),
                "{eval_mode:?}"
            );
        }
    }

    fn decimal_array(values: Vec<Option<i128>>, precision: u8, scale: i8) -> ArrayRef {
        Arc::new(decimals(values, precision, scale))
    }

    #[test]
    fn test_decimal_to_int_legacy_truncates() {
        // 123.45, -123.99
        let values = decimal_array(vec![Some(12_345), Some(-12_399), None], 10, 2);
        let result =
            cast_decimal_to_int(&values, &DataType::Int32, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Int32Type>(),
            &Int32Array::from(vec![Some(123), Some(-123), None])
        );
    }

    /// LEGACY is `toLong` and then `toInt`, `toShort` or `toByte`, which keep the
    /// low-order bits.
    #[test]
    fn test_decimal_to_int_legacy_wraps() {
        let values = decimal_array(vec![Some(2_147_483_648), Some(300)], 20, 0);
        let result =
            cast_decimal_to_int(&values, &DataType::Int32, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Int32Type>(),
            &Int32Array::from(vec![i32::MIN, 300])
        );
        let result =
            cast_decimal_to_int(&values, &DataType::Int8, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Int8Type>(),
            &Int8Array::from(vec![0, 44])
        );
        let big = decimal_array(vec![Some(1_i128 << 63)], 38, 0);
        let result =
            cast_decimal_to_int(&big, &DataType::Int64, EvalMode::Legacy).unwrap();
        assert_eq!(result.as_primitive::<Int64Type>().value(0), i64::MIN);
    }

    /// The minimum of each type fits in ANSI mode (apache/datafusion-comet#7806).
    #[test]
    fn test_decimal_to_int_ansi_accepts_the_minimum() {
        let cases: [(i128, DataType); 4] = [
            (i128::from(i8::MIN), DataType::Int8),
            (i128::from(i16::MIN), DataType::Int16),
            (i128::from(i32::MIN), DataType::Int32),
            (i128::from(i64::MIN), DataType::Int64),
        ];
        for (value, to_type) in cases {
            let values = decimal_array(vec![Some(value)], 20, 0);
            let result = cast_decimal_to_int(&values, &to_type, EvalMode::Ansi).unwrap();
            let result = arrow::compute::cast(&result, &DataType::Int64).unwrap();
            assert_eq!(
                result.as_primitive::<Int64Type>().value(0) as i128,
                value,
                "{to_type}"
            );
        }
    }

    /// At precision 18 or less Spark's decimal is compact, and `roundToInt`
    /// truncates exactly, so values just inside each bound fit.
    #[test]
    fn test_decimal_to_int_compact_truncates_exactly() {
        // -2147483648.99999999 and 2147483647.99999999
        let ints = decimal_array(
            vec![
                Some(-214_748_364_899_999_999),
                Some(214_748_364_799_999_999),
            ],
            18,
            8,
        );
        let result =
            cast_decimal_to_int(&ints, &DataType::Int32, EvalMode::Ansi).unwrap();
        assert_eq!(
            result.as_primitive::<Int32Type>(),
            &Int32Array::from(vec![i32::MIN, i32::MAX])
        );
        // -32768.9999999999999
        let shorts = decimal_array(vec![Some(-327_689_999_999_999_999)], 18, 13);
        let result =
            cast_decimal_to_int(&shorts, &DataType::Int16, EvalMode::Ansi).unwrap();
        assert_eq!(result.as_primitive::<Int16Type>().value(0), i16::MIN);
    }

    /// Above precision 18 Spark's decimal is expanded, and `roundToInt` goes
    /// through the nearest double, which can round past either bound.
    #[test]
    fn test_decimal_to_int_expanded_goes_through_double() {
        // -2147483648.9999999999 and 2147483647.9999999999 round to -2^31 - 1 and
        // 2^31
        let ints = decimal_array(
            vec![
                Some(-21_474_836_489_999_999_999),
                Some(21_474_836_479_999_999_999),
            ],
            20,
            10,
        );
        for row in 0..2 {
            let one = ints.slice(row, 1);
            assert!(
                cast_decimal_to_int(&one, &DataType::Int32, EvalMode::Ansi).is_err(),
                "row {row}"
            );
            let result =
                cast_decimal_to_int(&one, &DataType::Int32, EvalMode::Try).unwrap();
            assert!(result.is_null(0), "row {row}");
        }
        // BIGINT still truncates exactly, with `roundToLong`, and LEGACY with
        // `toLong`
        let result =
            cast_decimal_to_int(&ints, &DataType::Int64, EvalMode::Ansi).unwrap();
        assert_eq!(
            result.as_primitive::<Int64Type>(),
            &Int64Array::from(vec![-2_147_483_648, 2_147_483_647])
        );
        let result =
            cast_decimal_to_int(&ints, &DataType::Int32, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_primitive::<Int32Type>(),
            &Int32Array::from(vec![i32::MIN, i32::MAX])
        );

        // -32768.99999999999999999 rounds to -32769, out of SMALLINT's range
        let shorts = decimal_array(vec![Some(-3_276_899_999_999_999_999_999)], 22, 17);
        assert!(cast_decimal_to_int(&shorts, &DataType::Int16, EvalMode::Ansi).is_err());
    }

    /// The nearest double can also change a value inside the range:
    /// 1.99999999999999999999 is 2.0 as a double.
    #[test]
    fn test_decimal_to_int_expanded_rounds_inside_the_range() {
        let values = decimal_array(vec![Some(199_999_999_999_999_999_999), None], 22, 20);
        for eval_mode in [EvalMode::Ansi, EvalMode::Try] {
            let result =
                cast_decimal_to_int(&values, &DataType::Int32, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Int32Type>(),
                &Int32Array::from(vec![Some(2), None]),
                "{eval_mode:?}"
            );
            let result =
                cast_decimal_to_int(&values, &DataType::Int8, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Int8Type>().value(0),
                2,
                "{eval_mode:?}"
            );
        }
        // LEGACY's `toLong` truncates exactly
        let result =
            cast_decimal_to_int(&values, &DataType::Int32, EvalMode::Legacy).unwrap();
        assert_eq!(result.as_primitive::<Int32Type>().value(0), 1);

        // Every DECIMAL(20, 11) fits an INT, but the result still comes from the
        // double: 999999999.99999999999 is 1e9
        let wide = decimal_array(vec![Some(99_999_999_999_999_999_999)], 20, 11);
        let result =
            cast_decimal_to_int(&wide, &DataType::Int32, EvalMode::Ansi).unwrap();
        assert_eq!(result.as_primitive::<Int32Type>().value(0), 1_000_000_000);
    }

    /// The value in the error is Spark's `Literal.sql`, such as `128.00BD`.
    #[test]
    fn test_decimal_to_int_ansi_overflow_message() {
        let cases: [(ArrayRef, DataType, &str); 3] = [
            (
                decimal_array(vec![Some(12_800)], 10, 2),
                DataType::Int8,
                "The value 128.00BD of the type \"DECIMAL(10,2)\" cannot be cast to \"TINYINT\" \
                 due to an overflow.",
            ),
            (
                decimal_array(vec![Some(2_147_483_648)], 12, 0),
                DataType::Int32,
                "The value 2147483648BD of the type \"DECIMAL(12,0)\" cannot be cast to \"INT\"",
            ),
            (
                decimal_array(vec![Some(1_i128 << 63)], 38, 0),
                DataType::Int64,
                "The value 9223372036854775808BD of the type \"DECIMAL(38,0)\" cannot be cast \
                 to \"BIGINT\"",
            ),
        ];
        for (array, to_type, message) in cases {
            let error =
                cast_decimal_to_int(&array, &to_type, EvalMode::Ansi).unwrap_err();
            assert_eq!(
                SparkError::find(&error).map(SparkError::error_class),
                Some("CAST_OVERFLOW"),
                "{error}"
            );
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    fn test_decimal_to_int_try_returns_null() {
        let values = decimal_array(vec![Some(12_700), Some(12_800), None], 10, 2);
        let result =
            cast_decimal_to_int(&values, &DataType::Int8, EvalMode::Try).unwrap();
        assert_eq!(
            result.as_primitive::<Int8Type>(),
            &Int8Array::from(vec![Some(127), None, None])
        );
    }

    /// Every DECIMAL(5, 2) fits an INT, so no value is checked, and a value
    /// under a null that would not fit another type is not raised.
    #[test]
    fn test_decimal_to_int_when_every_value_fits() {
        let values = decimal_array(vec![Some(99_999), Some(-99_999), None], 5, 2);
        for eval_mode in [EvalMode::Legacy, EvalMode::Ansi, EvalMode::Try] {
            let result =
                cast_decimal_to_int(&values, &DataType::Int32, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Int32Type>(),
                &Int32Array::from(vec![Some(999), Some(-999), None]),
                "{eval_mode:?}"
            );
        }
    }

    #[test]
    fn test_decimal_to_int_ansi_ignores_value_under_null() {
        let values = Decimal128Array::new(
            vec![1_i128 << 100, 700].into(),
            Some(NullBuffer::from(vec![false, true])),
        )
        .with_precision_and_scale(38, 2)
        .unwrap();
        let array: ArrayRef = Arc::new(values);
        for eval_mode in [EvalMode::Ansi, EvalMode::Try] {
            let result =
                cast_decimal_to_int(&array, &DataType::Int32, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Int32Type>(),
                &Int32Array::from(vec![None, Some(7)]),
                "{eval_mode:?}"
            );
        }
    }

    /// A negative scale multiplies, and the error writes the value as Java's
    /// `BigDecimal.toString` does, in scientific notation.
    #[test]
    fn test_decimal_to_int_negative_scale() {
        // 123E2 is 12300
        let values = decimal_array(vec![Some(123)], 5, -2);
        let result =
            cast_decimal_to_int(&values, &DataType::Int32, EvalMode::Ansi).unwrap();
        assert_eq!(result.as_primitive::<Int32Type>().value(0), 12_300);
        let error =
            cast_decimal_to_int(&values, &DataType::Int8, EvalMode::Ansi).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("The value 1.23E+4BD of the type \"DECIMAL(5,-2)\""),
            "{error}"
        );
    }
}
