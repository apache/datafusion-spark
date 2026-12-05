// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Casts from `BOOLEAN`.
//!
//! Ported from Comet's `native/spark-expr/src/conversion_funcs/boolean.rs`,
//! except the cast to `DECIMAL`, which Comet runs in the JVM.
//!
//! Spark allows every cast here in each eval mode, except the cast to
//! `TIMESTAMP`, which it only allows in LEGACY mode. `cast_array` checks the
//! mode before calling [`cast_boolean`].

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, PrimitiveArray, StringBuilder,
};
use arrow::buffer::NullBuffer;
use arrow::datatypes::{
    DataType, Decimal128Type, Float32Type, Float64Type, Int8Type, Int16Type, Int32Type,
    Int64Type, TimestampMicrosecondType,
};
use datafusion_common::{Result, internal_err};

use crate::{EvalMode, SparkError};

/// Casts a `BOOLEAN` array to `to_type`, which must be one of the types Spark
/// can cast a `BOOLEAN` to.
pub(super) fn cast_boolean(
    array: &ArrayRef,
    to_type: &DataType,
    eval_mode: EvalMode,
) -> Result<ArrayRef> {
    use DataType::*;
    Ok(match to_type {
        Int8 => cast_boolean_to_numeric::<Int8Type>(array),
        Int16 => cast_boolean_to_numeric::<Int16Type>(array),
        Int32 => cast_boolean_to_numeric::<Int32Type>(array),
        Int64 => cast_boolean_to_numeric::<Int64Type>(array),
        Float32 => cast_boolean_to_numeric::<Float32Type>(array),
        Float64 => cast_boolean_to_numeric::<Float64Type>(array),
        Utf8 => cast_boolean_to_utf8(array),
        Timestamp(_, tz @ Some(_)) => cast_boolean_to_timestamp(array, tz),
        Decimal128(precision, scale) => {
            cast_boolean_to_decimal(array, *precision, *scale, eval_mode)?
        }
        other => return internal_err!("cast_boolean: unexpected target {other}"),
    })
}

/// true is 1 and false is 0, as in Spark. `from_unary` maps every slot in one
/// pass and keeps the null buffer, where Arrow's cast checks each row for null.
fn cast_boolean_to_numeric<T>(array: &ArrayRef) -> ArrayRef
where
    T: ArrowPrimitiveType,
    T::Native: From<bool>,
{
    Arc::new(PrimitiveArray::<T>::from_unary(
        array.as_boolean(),
        T::Native::from,
    ))
}

/// "true" or "false", as in Spark, into a builder sized for the longest value,
/// where Arrow's cast formats each row through a dynamic formatter.
fn cast_boolean_to_utf8(array: &ArrayRef) -> ArrayRef {
    let bools = array.as_boolean();
    let mut builder = StringBuilder::with_capacity(bools.len(), bools.len() * 5);
    for value in bools.iter() {
        match value {
            Some(true) => builder.append_value("true"),
            Some(false) => builder.append_value("false"),
            None => builder.append_null(),
        }
    }
    Arc::new(builder.finish())
}

/// true is 1 microsecond after the epoch and false is the epoch, as in Spark's
/// `castToTimestamp`. Unlike a number, a boolean is not read as seconds.
///
/// Spark only allows this cast in LEGACY mode: it is in `Cast.canCast`, but not
/// in `canAnsiCast`, which `canTryCast` also uses for scalar types.
fn cast_boolean_to_timestamp(array: &ArrayRef, target_tz: &Option<Arc<str>>) -> ArrayRef {
    let micros = PrimitiveArray::<TimestampMicrosecondType>::from_unary(
        array.as_boolean(),
        i64::from,
    );
    Arc::new(micros.with_timezone_opt(target_tz.clone()))
}

/// Spark's `castToDecimal` for a boolean is `toPrecision` of 1 or 0. 0 fits
/// every precision and scale. 1 needs one integral digit, so it does not fit
/// when the scale equals the precision, as in `DECIMAL(1, 1)`:
///
/// | Mode   | true does not fit                    |
/// |--------|--------------------------------------|
/// | LEGACY | NULL                                 |
/// | ANSI   | `NUMERIC_VALUE_OUT_OF_RANGE`         |
/// | TRY    | NULL                                 |
///
/// A negative scale, which Spark only allows with
/// `spark.sql.legacy.allowNegativeScaleOfDecimal`, rounds 1 half up to 0.
fn cast_boolean_to_decimal(
    array: &ArrayRef,
    precision: u8,
    scale: i8,
    eval_mode: EvalMode,
) -> Result<ArrayRef> {
    let bools = array.as_boolean();
    let one = match u8::try_from(scale) {
        Err(_) => Some(0),
        Ok(scale) if scale < precision => Some(10_i128.pow(u32::from(scale))),
        Ok(_) => None,
    };

    let decimals =
        match one {
            Some(one) => PrimitiveArray::<Decimal128Type>::from_unary(bools, |b| {
                if b { one } else { 0 }
            }),
            // `true_count` only counts valid slots, so a true under a null is not
            // raised.
            None if eval_mode == EvalMode::Ansi && bools.true_count() > 0 => {
                return Err(SparkError::NumericValueOutOfRange {
                    value: "1".to_string(),
                    precision,
                    scale,
                }
                .into());
            }
            // Every true becomes NULL, and false stays 0.
            None => {
                let false_rows = NullBuffer::new(!bools.values());
                let nulls = NullBuffer::union(bools.nulls(), Some(&false_rows));
                PrimitiveArray::<Decimal128Type>::new(vec![0; bools.len()].into(), nulls)
            }
        };
    Ok(Arc::new(
        decimals.with_precision_and_scale(precision, scale)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::conversion::cast::{SparkCastOptions, cast_array};
    use arrow::array::{
        BooleanArray, Decimal128Array, Float32Array, Float64Array, Int8Array, Int16Array,
        Int32Array, Int64Array, StringArray, TimestampMicrosecondArray,
        TimestampMicrosecondBuilder,
    };
    use arrow::datatypes::TimeUnit;
    use datafusion_common::DataFusionError;

    fn bools() -> ArrayRef {
        Arc::new(BooleanArray::from(vec![Some(true), Some(false), None]))
    }

    fn cast(
        array: ArrayRef,
        to_type: &DataType,
        eval_mode: EvalMode,
    ) -> Result<ArrayRef> {
        cast_array(array, to_type, &SparkCastOptions::new(eval_mode))
    }

    fn timestamp(tz: Option<&str>) -> DataType {
        DataType::Timestamp(TimeUnit::Microsecond, tz.map(Into::into))
    }

    #[test]
    fn test_boolean_to_numeric() {
        for eval_mode in [EvalMode::Legacy, EvalMode::Ansi, EvalMode::Try] {
            let result = cast(bools(), &DataType::Int8, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Int8Type>(),
                &Int8Array::from(vec![Some(1), Some(0), None])
            );
            let result = cast(bools(), &DataType::Int16, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Int16Type>(),
                &Int16Array::from(vec![Some(1), Some(0), None])
            );
            let result = cast(bools(), &DataType::Int32, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Int32Type>(),
                &Int32Array::from(vec![Some(1), Some(0), None])
            );
            let result = cast(bools(), &DataType::Int64, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Int64Type>(),
                &Int64Array::from(vec![Some(1), Some(0), None])
            );
            let result = cast(bools(), &DataType::Float32, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Float32Type>(),
                &Float32Array::from(vec![Some(1.0), Some(0.0), None])
            );
            let result = cast(bools(), &DataType::Float64, eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Float64Type>(),
                &Float64Array::from(vec![Some(1.0), Some(0.0), None])
            );
        }
    }

    #[test]
    fn test_boolean_to_string() {
        let result = cast(bools(), &DataType::Utf8, EvalMode::Legacy).unwrap();
        assert_eq!(
            result.as_string::<i32>(),
            &StringArray::from(vec![Some("true"), Some("false"), None])
        );
    }

    /// The native kernels replace Arrow's cast for these targets, so on a
    /// sliced input with nulls they must give the same arrays.
    #[test]
    fn test_boolean_casts_match_arrow_cast() {
        let input: ArrayRef = Arc::new(BooleanArray::from(vec![
            Some(false),
            Some(true),
            None,
            Some(false),
            None,
            Some(true),
        ]));
        let sliced = input.slice(1, 5);
        for to_type in [
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::Float32,
            DataType::Float64,
            DataType::Utf8,
        ] {
            for array in [&input, &sliced] {
                let actual = cast(Arc::clone(array), &to_type, EvalMode::Legacy).unwrap();
                let expected = arrow::compute::cast(array, &to_type).unwrap();
                assert_eq!(&actual, &expected, "{to_type}");
            }
        }
    }

    #[test]
    fn test_boolean_to_timestamp_is_one_microsecond() {
        for tz in ["UTC", "America/Los_Angeles"] {
            let result = cast(bools(), &timestamp(Some(tz)), EvalMode::Legacy).unwrap();
            assert_eq!(
                result.as_primitive::<TimestampMicrosecondType>(),
                &TimestampMicrosecondArray::from(vec![Some(1), Some(0), None])
                    .with_timezone(tz)
            );
        }
    }

    /// `from_unary` also maps the slots under nulls, which must stay null.
    #[test]
    fn test_boolean_to_timestamp_keeps_nulls_of_a_slice() {
        // The slice starts on a null whose value bit is set.
        let bits = BooleanArray::from(vec![false, true, false, true]);
        let masked = BooleanArray::new(
            bits.values().clone(),
            Some(NullBuffer::from(vec![true, false, true, false])),
        );
        let input = masked.slice(1, 3);
        let mut expected = TimestampMicrosecondBuilder::with_capacity(input.len());
        for i in 0..input.len() {
            if input.is_null(i) {
                expected.append_null();
            } else {
                expected.append_value(i64::from(input.value(i)));
            }
        }
        let expected = expected.finish().with_timezone("UTC");

        let result =
            cast(Arc::new(input), &timestamp(Some("UTC")), EvalMode::Legacy).unwrap();
        assert_eq!(result.as_primitive::<TimestampMicrosecondType>(), &expected);
    }

    /// Spark rejects BOOLEAN to TIMESTAMP in ANSI and TRY mode, because the
    /// cast is not in `Cast.canAnsiCast`.
    #[test]
    fn test_boolean_to_timestamp_is_legacy_only() {
        for eval_mode in [EvalMode::Ansi, EvalMode::Try] {
            let error = cast(bools(), &timestamp(Some("UTC")), eval_mode).unwrap_err();
            assert!(
                matches!(error, DataFusionError::NotImplemented(_)),
                "{eval_mode:?}: {error}"
            );
            assert!(
                error
                    .to_string()
                    .contains("cast from BOOLEAN to TIMESTAMP is not supported"),
                "{eval_mode:?}: {error}"
            );
        }
    }

    #[test]
    fn test_boolean_to_timestamp_ntz_is_unsupported() {
        let error = cast(bools(), &timestamp(None), EvalMode::Legacy).unwrap_err();
        assert!(
            matches!(error, DataFusionError::NotImplemented(_)),
            "{error}"
        );
        assert!(
            error
                .to_string()
                .contains("cast from BOOLEAN to TIMESTAMP_NTZ is not supported"),
            "{error}"
        );
    }

    #[test]
    fn test_boolean_to_decimal() {
        for eval_mode in [EvalMode::Legacy, EvalMode::Ansi, EvalMode::Try] {
            let result = cast(bools(), &DataType::Decimal128(10, 2), eval_mode).unwrap();
            assert_eq!(
                result.as_primitive::<Decimal128Type>(),
                &Decimal128Array::from(vec![Some(100), Some(0), None])
                    .with_precision_and_scale(10, 2)
                    .unwrap()
            );
        }

        // 1 needs exactly one integral digit.
        let result =
            cast(bools(), &DataType::Decimal128(38, 37), EvalMode::Ansi).unwrap();
        assert_eq!(
            result.as_primitive::<Decimal128Type>().value(0),
            10_i128.pow(37)
        );
    }

    #[test]
    fn test_boolean_to_decimal_without_an_integral_digit() {
        let expected = Decimal128Array::from(vec![None, Some(0), None])
            .with_precision_and_scale(1, 1)
            .unwrap();
        for eval_mode in [EvalMode::Legacy, EvalMode::Try] {
            let result = cast(bools(), &DataType::Decimal128(1, 1), eval_mode).unwrap();
            assert_eq!(result.as_primitive::<Decimal128Type>(), &expected);
        }

        let error =
            cast(bools(), &DataType::Decimal128(1, 1), EvalMode::Ansi).unwrap_err();
        assert_eq!(
            SparkError::find(&error).map(SparkError::error_class),
            Some("NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION"),
            "{error}"
        );
        assert!(
            error.to_string().contains(
                "[NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION]  1 cannot be represented as \
                 Decimal(1, 1)."
            ),
            "{error}"
        );
    }

    /// Only a valid true is out of range, so ANSI mode does not raise an error
    /// for false, NULL, or a true under a null.
    #[test]
    fn test_boolean_to_decimal_ansi_ignores_false_and_null() {
        let bits = BooleanArray::from(vec![false, true, false]);
        let input = BooleanArray::new(
            bits.values().clone(),
            Some(NullBuffer::from(vec![true, false, false])),
        );
        let result =
            cast(Arc::new(input), &DataType::Decimal128(2, 2), EvalMode::Ansi).unwrap();
        assert_eq!(
            result.as_primitive::<Decimal128Type>(),
            &Decimal128Array::from(vec![Some(0), None, None])
                .with_precision_and_scale(2, 2)
                .unwrap()
        );
    }

    #[test]
    fn test_boolean_to_decimal_with_negative_scale_rounds_to_zero() {
        let result = cast(bools(), &DataType::Decimal128(3, -1), EvalMode::Ansi).unwrap();
        assert_eq!(
            result.as_primitive::<Decimal128Type>(),
            &Decimal128Array::from(vec![Some(0), Some(0), None])
                .with_precision_and_scale(3, -1)
                .unwrap()
        );
    }
}
