// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::*;
use arrow::compute::kernels::arity::unary;
use arrow::datatypes::{
    ArrowPrimitiveType, DECIMAL128_MAX_PRECISION, DataType, Decimal32Type, Decimal64Type,
    Decimal128Type, DecimalType, FieldRef, Float16Type, Float32Type, Float64Type,
    Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type,
    UInt64Type,
};
use datafusion_common::{
    DataFusionError, Result, ScalarValue, exec_datafusion_err, exec_err, internal_err,
    plan_err,
};
use datafusion_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_macros::user_doc;

use crate::EvalMode;
use crate::function::nullability::{SparkNullability, spark_nullability};

/// Spark's `Floor` is a null-intolerant `UnaryMathExpression`, which is always nullable.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant_always_nullable();

/// Spark-compatible `floor` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#floor>
#[user_doc(
    doc_section(label = "Math Functions"),
    description = "Returns the largest whole number not greater than `expr`, or `expr` rounded down to `scale` decimal places when `scale` is given. \
        Unlike DataFusion's `floor`, which keeps the input type, the one-argument form returns BIGINT for integer and floating-point inputs, and `DECIMAL(p - s + 1, 0)` for `DECIMAL(p, s)` with `s > 0`. Decimals with a scale of 0 are returned unchanged. Floating-point values outside the BIGINT range saturate to its minimum or maximum (so Infinity returns 9223372036854775807), and NaN returns 0. \
        The two-argument form first casts `expr` to DECIMAL (integers to `DECIMAL(3, 0)`, `DECIMAL(5, 0)`, `DECIMAL(10, 0)` or `DECIMAL(20, 0)`, FLOAT to `DECIMAL(14, 7)`, DOUBLE to `DECIMAL(30, 15)`) and returns `DECIMAL(min(p - s + 1 + min(s, scale), 38), min(s, scale))` for `scale >= 0` and `DECIMAL(min(max(p - s + 1, 1 - scale), 38), 0)` for `scale < 0`; a negative `scale` rounds to the left of the decimal point. `scale` must be a foldable INT literal: a NULL, non-literal or non-INT scale fails with `NON_FOLDABLE_ARGUMENT`. FLOAT and DOUBLE values that do not fit the cast decimal are NULL with ANSI mode off and an error with it on, and NaN and Infinity become NULL. A result that does not fit its DECIMAL precision fails with `NUMERIC_VALUE_OUT_OF_RANGE`. Returns NULL if `expr` is NULL. Decimal32, Decimal64 and Decimal256 inputs are not supported by the one-argument form; the two-argument form accepts Decimal32 and Decimal64 (widened to Decimal128) but not Decimal256.",
    syntax_example = "floor(expr[, scale])",
    sql_example = r#"```sql
> SELECT floor(-1.1);
-2
> SELECT floor(-123.45::DECIMAL(5, 2));
-124
> SELECT floor('Infinity'::DOUBLE);
9223372036854775807
> SELECT floor(3.1411, 3);
3.141
> SELECT floor(3.1411, -3);
0
> SELECT floor(-0.35, 1);
-0.4
```"#,
    argument(
        name = "expr",
        description = "Numeric expression: integer, floating-point or decimal. NULL returns NULL."
    ),
    argument(
        name = "scale",
        description = "Optional foldable INT literal with the number of decimal places. Defaults to 0. A negative value rounds to the left of the decimal point. A NULL, non-literal or non-INT scale fails with `NON_FOLDABLE_ARGUMENT`."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkFloor {
    signature: Signature,
}

impl Default for SparkFloor {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkFloor {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

/// Spark's `NON_FOLDABLE_ARGUMENT` error for `floor`'s `scale` (SQLSTATE 42K08).
fn non_foldable_scale_error() -> DataFusionError {
    DataFusionError::Plan("[NON_FOLDABLE_ARGUMENT] The function `floor` requires the parameter `scale` to be a foldable expression of the type \"INT\", but the actual argument is a non-foldable. SQLSTATE: 42K08".to_string())
}

fn wrong_num_args_error(actual: usize) -> DataFusionError {
    DataFusionError::Plan(format!(
        "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION] The `floor` requires 1 or 2 parameters but the actual number is {actual}. Please, refer to 'https://spark.apache.org/docs/latest/sql-ref-functions.html' for a fix. SQLSTATE: 42605"
    ))
}

/// The layout of a dictionary-encoded argument is the layout of its values.
fn unwrap_dictionary(data_type: &DataType) -> &DataType {
    match data_type {
        DataType::Dictionary(_, value_type) => value_type.as_ref(),
        other => other,
    }
}

/// The one-argument coercion: the input type is kept, as `Signature::numeric(1, ...)`
/// did before. A NULL literal becomes DOUBLE, as in `bround`.
fn coerce_one_arg(value_type: &DataType) -> Result<DataType> {
    match unwrap_dictionary(value_type) {
        DataType::Null => Ok(DataType::Float64),
        t if t.is_numeric() => Ok(t.clone()),
        other => plan_err!("floor requires a numeric input, got {other}"),
    }
}

/// The two-argument coercion: the value keeps its type (the cast to DECIMAL
/// happens in `invoke_with_args`, so that FLOAT and DOUBLE go through Spark's
/// cast), except that Decimal32 and Decimal64 are widened to Decimal128.
/// The scale must already be exactly INT: it is checked before any coercion,
/// so `2L` or `CAST(2 AS SMALLINT)` is rejected with `NON_FOLDABLE_ARGUMENT`.
fn coerce_two_args(
    value_type: &DataType,
    scale_type: &DataType,
) -> Result<Vec<DataType>> {
    let value_type = match unwrap_dictionary(value_type) {
        DataType::Null => DataType::Decimal128(38, 18),
        DataType::Decimal32(p, s)
        | DataType::Decimal64(p, s)
        | DataType::Decimal128(p, s) => DataType::Decimal128(*p, *s),
        DataType::Decimal256(..) => {
            return plan_err!("floor does not support Decimal256 inputs");
        }
        t if t.is_numeric() => t.clone(),
        other => {
            return plan_err!("floor requires a numeric or decimal input, got {other}");
        }
    };
    if !matches!(unwrap_dictionary(scale_type), DataType::Int32) {
        return Err(non_foldable_scale_error());
    }
    Ok(vec![value_type, DataType::Int32])
}

/// The decimal Spark casts a numeric input to (`DecimalType.forType`): the
/// decimal that holds every value of the input type. Mirrors `decimal_for_type`
/// in `function/implicit_cast.rs`.
fn decimal_for_input_type(data_type: &DataType) -> Option<(u8, i8)> {
    use DataType::*;
    let (precision, scale) = match data_type {
        Int8 | UInt8 => (3, 0),
        Int16 | UInt16 => (5, 0),
        Int32 | UInt32 => (10, 0),
        Int64 | UInt64 => (20, 0),
        Float16 | Float32 => (14, 7),
        Float64 => (30, 15),
        Decimal32(p, s) | Decimal64(p, s) | Decimal128(p, s) => (*p, *s),
        _ => return None,
    };
    Some((precision, scale))
}

/// Spark's `RoundBase` result type for `DECIMAL(p, s)` rounded to `scale`
/// places, as in `bround::decimal_return_type`. A shared helper for `ceil`
/// and `round` can replace the copies when `ceil(expr, scale)` is done.
fn decimal_return_type(precision: u8, input_scale: i8, scale: i32) -> DataType {
    let (p, s) = (i32::from(precision), i32::from(input_scale));
    let max = i32::from(DECIMAL128_MAX_PRECISION);
    let (new_p, new_s) = if scale >= 0 {
        let new_s = s.min(scale);
        ((p - s + 1 + new_s).min(max), new_s)
    } else {
        ((p - s + 1).max(1 - scale).min(max), 0)
    };
    DataType::Decimal128(new_p as u8, new_s as i8)
}

/// Reads the `scale` argument for the two-argument form from the literal
/// arguments of `return_field_from_args`.
///
/// A `scale` that is not an INT literal yet (for example `1 + 1`, which the
/// optimizer folds later) returns `None`, and the caller uses a provisional
/// type; the final type is computed once the scale is folded (see `bround`).
/// Any other non-INT literal, including a NULL scale, is an error.
fn scale_from_return_field_args(args: &ReturnFieldArgs) -> Result<Option<i32>> {
    match args.scalar_arguments.get(1) {
        Some(Some(ScalarValue::Int32(Some(scale)))) => Ok(Some(*scale)),
        Some(Some(_)) => Err(non_foldable_scale_error()),
        _ => Ok(None),
    }
}

/// The one-argument return type, as before: BIGINT for integers and floats,
/// `DECIMAL(p - s + 1, 0)` for decimals with a scale, unchanged otherwise.
fn return_type_one_arg(data_type: &DataType) -> Result<DataType> {
    match data_type {
        DataType::Decimal128(p, s) if *s > 0 => {
            let new_p = (*p - *s as u8 + 1).clamp(1, 38);
            Ok(DataType::Decimal128(new_p, 0))
        }
        DataType::Decimal128(p, s) => Ok(DataType::Decimal128(*p, *s)),
        DataType::Float32
        | DataType::Float64
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64 => Ok(DataType::Int64),
        _ => exec_err!("found unsupported return type {:?}", data_type),
    }
}

impl ScalarUDFImpl for SparkFloor {
    fn name(&self) -> &str {
        "floor"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        match arg_types {
            [value_type] => Ok(vec![coerce_one_arg(value_type)?]),
            [value_type, scale_type] => coerce_two_args(value_type, scale_type),
            _ => Err(wrong_num_args_error(arg_types.len())),
        }
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be called instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let return_type = match args.arg_fields.len() {
            1 => return_type_one_arg(args.arg_fields[0].data_type())?,
            2 => {
                let (precision, input_scale) =
                    match decimal_for_input_type(args.arg_fields[0].data_type()) {
                        Some((precision, input_scale)) => (precision, input_scale),
                        None => {
                            return plan_err!(
                                "floor requires a numeric or decimal input, got {}",
                                args.arg_fields[0].data_type()
                            );
                        }
                    };
                let scale = match scale_from_return_field_args(&args)? {
                    Some(scale) => scale,
                    // Not a literal yet: use the input scale as a provisional
                    // type, so the value is unchanged (see `bround`).
                    None => i32::from(input_scale),
                };
                decimal_return_type(precision, input_scale, scale)
            }
            n => return Err(wrong_num_args_error(n)),
        };
        Ok(NULLABILITY.return_field(self.name(), return_type, args.arg_fields))
    }

    spark_nullability!(NULLABILITY);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        match args.args.len() {
            1 => spark_floor(&args.args, args.return_field.data_type()),
            2 => spark_floor_scale(
                &args.args,
                args.return_field.data_type(),
                EvalMode::from_config(&args.config_options),
            ),
            n => exec_err!("floor requires 1 or 2 arguments, got {n}"),
        }
    }
}

macro_rules! apply_int64 {
    ($value:expr, $arr_type:ty, $scalar_variant:path, $f:expr) => {
        match $value {
            ColumnarValue::Array(array) => {
                let result: Int64Array = unary(array.as_primitive::<$arr_type>(), $f);
                Ok(ColumnarValue::Array(Arc::new(result)))
            }
            ColumnarValue::Scalar($scalar_variant(v)) => {
                Ok(ColumnarValue::Scalar(ScalarValue::Int64(v.map($f))))
            }
            other => internal_err!(
                "floor: data type mismatch — expected scalar of type {} but got {:?}",
                stringify!($scalar_variant),
                other.data_type()
            ),
        }
    };
}

fn spark_floor(args: &[ColumnarValue], return_type: &DataType) -> Result<ColumnarValue> {
    let value = &args[0];
    match value.data_type() {
        DataType::Float32 => {
            apply_int64!(value, Float32Type, ScalarValue::Float32, |x| x.floor()
                as i64)
        }
        DataType::Float64 => {
            apply_int64!(value, Float64Type, ScalarValue::Float64, |x| x.floor()
                as i64)
        }
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
            value.cast_to(&DataType::Int64, None)
        }
        DataType::Decimal128(_, scale) if scale > 0 => {
            let divisor = 10_i128.pow_wrapping(scale as u32);
            let floor_to_whole = |x: i128| {
                let (d, r) = (x / divisor, x % divisor);
                if r < 0 { d - 1 } else { d }
            };
            match value {
                ColumnarValue::Array(array) => {
                    let result: Decimal128Array =
                        unary(array.as_primitive::<Decimal128Type>(), floor_to_whole);
                    Ok(ColumnarValue::Array(Arc::new(
                        result.with_data_type(return_type.clone()),
                    )))
                }
                ColumnarValue::Scalar(ScalarValue::Decimal128(v, _, _)) => {
                    let DataType::Decimal128(new_p, new_s) = return_type else {
                        return internal_err!(
                            "floor: data type mismatch — expected Decimal128 return type but got {:?}",
                            return_type
                        );
                    };
                    Ok(ColumnarValue::Scalar(ScalarValue::Decimal128(
                        v.map(floor_to_whole),
                        *new_p,
                        *new_s,
                    )))
                }
                other => internal_err!(
                    "floor: data type mismatch — expected Decimal128 scalar but got {:?}",
                    other.data_type()
                ),
            }
        }
        DataType::Decimal128(_, _) => Ok(value.clone()),
        other => exec_err!("Unsupported data type {other:?} for function floor"),
    }
}

/// The outcome of converting a float to a decimal: a value, NULL (NaN or
/// Infinity, in both modes), or an overflow (the value does not fit the
/// target precision).
enum FloatCast {
    Value(i128),
    Null,
    Overflow,
}

/// Converts a finite float to the unscaled integer of `Decimal128(precision, scale)`,
/// following Spark's cast: the shortest decimal representation
/// (`BigDecimal.valueOf(double)`), rounded HALF_UP to `scale`.
///
/// This must not use Arrow's float-to-decimal cast: Arrow multiplies by
/// `10^scale`, so `2.68` becomes `2.6799999999999997 * 100 = 267.999...` and
/// floors to `2.67`, while Spark's cast gives `2.68`.
///
/// Returns `FloatCast::Null` for NaN and +/-Infinity, which become NULL in
/// both modes, and `FloatCast::Overflow` when the value does not fit the
/// target precision.
fn float_to_decimal(value: f64, precision: u8, scale: i8) -> FloatCast {
    if !value.is_finite() {
        return FloatCast::Null;
    }
    if value == 0.0 {
        return FloatCast::Value(0);
    }
    // The shortest representation, as in `bround_float_digits`: at most 17
    // significant digits, so the digits fit in a u64.
    let text = format!("{:e}", value.abs());
    let (mantissa, exponent) = text.split_once('e').unwrap_or((text.as_str(), "0"));
    let mut digits: u64 = 0;
    let mut fraction_len: i64 = 0;
    let mut in_fraction = false;
    for byte in mantissa.bytes() {
        if byte == b'.' {
            in_fraction = true;
        } else {
            digits = digits * 10 + u64::from(byte - b'0');
            fraction_len += i64::from(in_fraction);
        }
    }
    let point_exp = exponent.parse::<i64>().unwrap_or(0) - fraction_len;
    // value = digits * 10^point_exp; the target unscaled value is
    // value * 10^scale, rounded HALF_UP.
    let shift = point_exp + i64::from(scale);
    let unscaled: i128 = if shift >= 0 {
        if shift > 38 {
            return FloatCast::Overflow;
        }
        match (digits as i128).checked_mul(10_i128.pow(shift as u32)) {
            Some(v) => v,
            None => return FloatCast::Overflow,
        }
    } else {
        let dropped = -shift;
        if dropped >= 18 {
            // 10^dropped exceeds the digits: 2 * digits < 10^18 <= 10^dropped,
            // so HALF_UP cannot round the value up.
            0
        } else {
            let factor = 10_u64.pow(dropped as u32);
            let quotient = digits / factor;
            let remainder = digits % factor;
            if remainder * 2 >= factor {
                (quotient + 1) as i128
            } else {
                quotient as i128
            }
        }
    };
    if unscaled >= 10_i128.pow(precision as u32) {
        return FloatCast::Overflow;
    }
    FloatCast::Value(if value < 0.0 { -unscaled } else { unscaled })
}

/// Spark's `NUMERIC_VALUE_OUT_OF_RANGE` error for a FLOAT or DOUBLE that does
/// not fit the decimal it is cast to, with ANSI mode on. The exact wording is
/// unverified against Spark 4.0; see the PR description.
fn numeric_out_of_range_cast_error(
    value: f64,
    precision: u8,
    scale: i8,
) -> DataFusionError {
    exec_datafusion_err!(
        "[NUMERIC_VALUE_OUT_OF_RANGE] Cannot cast {value} to Decimal({precision}, {scale}): the value is out of range. If necessary set \"spark.sql.ansi.enabled\" to \"false\" to bypass this error. SQLSTATE: 22003"
    )
}

/// Widens an integer or small-decimal array to `Decimal128` with the given
/// precision and scale, without changing any value.
fn decimal_array_from_int<T>(
    array: &PrimitiveArray<T>,
    precision: u8,
    scale: i8,
) -> ArrayRef
where
    T: ArrowPrimitiveType,
    T::Native: Into<i128>,
{
    let result: Decimal128Array = array
        .unary::<_, Decimal128Type>(|x| x.into())
        .with_data_type(DataType::Decimal128(precision, scale));
    Arc::new(result)
}

/// Converts float values to `Decimal128(precision, scale)` through
/// `float_to_decimal`. A value that does not fit is NULL with ANSI mode off
/// and an error with it on; NaN and Infinity are NULL in both modes.
fn decimal_array_from_floats(
    values: impl Iterator<Item = Option<f64>>,
    precision: u8,
    scale: i8,
    eval_mode: EvalMode,
) -> Result<ArrayRef> {
    let mut out = Vec::new();
    for value in values {
        let value = match value {
            None => None,
            Some(v) => match float_to_decimal(v, precision, scale) {
                FloatCast::Value(unscaled) => Some(unscaled),
                FloatCast::Null => None,
                FloatCast::Overflow => {
                    if eval_mode == EvalMode::Ansi {
                        return Err(numeric_out_of_range_cast_error(v, precision, scale));
                    }
                    None
                }
            },
        };
        out.push(value);
    }
    let result = Decimal128Array::from_iter(out)
        .with_data_type(DataType::Decimal128(precision, scale));
    Ok(Arc::new(result))
}

/// Converts the first argument to a `Decimal128` array, as Spark's implicit
/// cast to DECIMAL does (`DecimalType.forType`): integers widen exactly,
/// decimals keep their value, and floats go through the shortest decimal
/// representation, rounded HALF_UP to the cast scale (see `float_to_decimal`).
/// A NULL input gives an all-NULL array.
fn to_decimal_array(array: &ArrayRef, eval_mode: EvalMode) -> Result<ArrayRef> {
    Ok(match array.data_type() {
        DataType::Null => new_null_array(&DataType::Decimal128(38, 18), array.len()),
        DataType::Int8 => decimal_array_from_int(array.as_primitive::<Int8Type>(), 3, 0),
        DataType::Int16 => {
            decimal_array_from_int(array.as_primitive::<Int16Type>(), 5, 0)
        }
        DataType::Int32 => {
            decimal_array_from_int(array.as_primitive::<Int32Type>(), 10, 0)
        }
        DataType::Int64 => {
            decimal_array_from_int(array.as_primitive::<Int64Type>(), 20, 0)
        }
        DataType::UInt8 => {
            decimal_array_from_int(array.as_primitive::<UInt8Type>(), 3, 0)
        }
        DataType::UInt16 => {
            decimal_array_from_int(array.as_primitive::<UInt16Type>(), 5, 0)
        }
        DataType::UInt32 => {
            decimal_array_from_int(array.as_primitive::<UInt32Type>(), 10, 0)
        }
        DataType::UInt64 => {
            decimal_array_from_int(array.as_primitive::<UInt64Type>(), 20, 0)
        }
        DataType::Float16 => decimal_array_from_floats(
            array
                .as_primitive::<Float16Type>()
                .iter()
                .map(|v| v.map(f64::from)),
            14,
            7,
            eval_mode,
        )?,
        DataType::Float32 => decimal_array_from_floats(
            array
                .as_primitive::<Float32Type>()
                .iter()
                .map(|v| v.map(f64::from)),
            14,
            7,
            eval_mode,
        )?,
        DataType::Float64 => decimal_array_from_floats(
            array.as_primitive::<Float64Type>().iter(),
            30,
            15,
            eval_mode,
        )?,
        DataType::Decimal32(p, s) => {
            decimal_array_from_int(array.as_primitive::<Decimal32Type>(), *p, *s)
        }
        DataType::Decimal64(p, s) => {
            decimal_array_from_int(array.as_primitive::<Decimal64Type>(), *p, *s)
        }
        DataType::Decimal128(_, _) => Arc::clone(array),
        DataType::Decimal256(..) => {
            return exec_err!("floor does not support Decimal256 inputs");
        }
        other => {
            return exec_err!("Unsupported data type {other:?} for function floor");
        }
    })
}

/// `value` divided by `10^exp`, rounded toward negative infinity.
/// `exp` may be arbitrarily large: when `10^exp` exceeds the value's
/// magnitude the quotient is 0 for a non-negative value and -1 for a negative
/// one.
fn floor_div_pow10(value: i128, exp: i64) -> i128 {
    if exp <= 0 {
        return value;
    }
    if exp > 38 {
        // 10^exp > i128::MAX >= |value|.
        return if value < 0 { -1 } else { 0 };
    }
    let divisor = 10_i128.pow(exp as u32);
    let quotient = value / divisor;
    let remainder = value % divisor;
    if remainder < 0 {
        quotient - 1
    } else {
        quotient
    }
}

/// Floors an unscaled decimal value to `scale` places (FLOOR rounding mode:
/// toward negative infinity), returning the unscaled integer at `new_scale`.
///
/// `value` is the unscaled integer at `input_scale`. The result is checked
/// against `new_precision`/`new_scale` and fails with
/// `NUMERIC_VALUE_OUT_OF_RANGE` when it does not fit, as Spark's `Decimal.set`
/// does.
fn floor_decimal(
    value: i128,
    input_scale: i8,
    scale: i32,
    new_precision: u8,
    new_scale: i8,
) -> Result<i128> {
    let floored = if scale >= 0 {
        let dropped = i64::from(input_scale) - i64::from(scale);
        if dropped <= 0 {
            value
        } else {
            floor_div_pow10(value, dropped)
        }
    } else {
        let shift = i64::from(input_scale) + (-i64::from(scale));
        let quotient = floor_div_pow10(value, shift);
        if quotient == 0 {
            0
        } else {
            let factor = 10_i128
                .checked_pow((-i64::from(scale)) as u32)
                .ok_or_else(|| {
                    exec_datafusion_err!(
                        "[NUMERIC_VALUE_OUT_OF_RANGE] The floored value cannot be represented as Decimal({new_precision}, {new_scale})"
                    )
                })?;
            quotient.checked_mul(factor).ok_or_else(|| {
                exec_datafusion_err!(
                    "[NUMERIC_VALUE_OUT_OF_RANGE] The floored value cannot be represented as Decimal({new_precision}, {new_scale})"
                )
            })?
        }
    };
    Decimal128Type::validate_decimal_precision(floored, new_precision, new_scale)
        .map_err(|_| {
            exec_datafusion_err!(
                "[NUMERIC_VALUE_OUT_OF_RANGE] The floored value cannot be represented as Decimal({new_precision}, {new_scale})"
            )
        })?;
    Ok(floored)
}

fn floor_decimal_array(
    array: &Decimal128Array,
    input_scale: i8,
    scale: i32,
    return_type: &DataType,
) -> Result<ArrayRef> {
    let (precision, new_scale) = match return_type {
        DataType::Decimal128(p, s) => (*p, *s),
        other => {
            return internal_err!(
                "floor: expected a Decimal128 return type, got {other}"
            );
        }
    };
    let result = array
        .try_unary::<_, Decimal128Type, _>(|value| {
            floor_decimal(value, input_scale, scale, precision, new_scale)
        })?
        .with_data_type(return_type.clone());
    Ok(Arc::new(result))
}

fn spark_floor_scale(
    args: &[ColumnarValue],
    return_type: &DataType,
    eval_mode: EvalMode,
) -> Result<ColumnarValue> {
    let scale = match &args[1] {
        ColumnarValue::Scalar(ScalarValue::Int32(Some(scale))) => *scale,
        _ => return Err(non_foldable_scale_error()),
    };
    let is_scalar = matches!(args[0], ColumnarValue::Scalar(_));
    let num_rows = match &args[0] {
        ColumnarValue::Array(array) => array.len(),
        ColumnarValue::Scalar(_) => 1,
    };
    let array = args[0].to_array(num_rows)?;
    let decimal = to_decimal_array(&array, eval_mode)?;
    let input_scale = match decimal.data_type() {
        DataType::Decimal128(_, s) => *s,
        other => {
            return internal_err!("floor: expected a Decimal128 array, got {other}");
        }
    };
    let result = floor_decimal_array(
        decimal.as_primitive::<Decimal128Type>(),
        input_scale,
        scale,
        return_type,
    )?;
    if is_scalar {
        Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
            &result, 0,
        )?))
    } else {
        Ok(ColumnarValue::Array(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{AsArray, Decimal128Array, Float64Array};
    use arrow::datatypes::Field;

    #[test]
    fn test_decimal_return_type() {
        // scale >= 0: (p - s + 1 + min(s, scale), min(s, scale))
        assert_eq!(decimal_return_type(5, 4, 3), DataType::Decimal128(5, 3));
        assert_eq!(decimal_return_type(5, 4, 10), DataType::Decimal128(6, 4));
        assert_eq!(decimal_return_type(2, 1, 0), DataType::Decimal128(2, 0));
        // scale < 0: (max(p - s + 1, 1 - scale), 0)
        assert_eq!(decimal_return_type(5, 4, -3), DataType::Decimal128(4, 0));
        assert_eq!(decimal_return_type(2, 0, -1), DataType::Decimal128(3, 0));
        assert_eq!(decimal_return_type(38, 0, -1), DataType::Decimal128(38, 0));
        assert_eq!(decimal_return_type(10, 0, 0), DataType::Decimal128(11, 0));
    }

    #[test]
    fn test_floor_decimal() {
        // floor(123.45, 0) = 123
        assert_eq!(floor_decimal(12345, 2, 0, 4, 0).unwrap(), 123);
        // floor(-123.45, 0) = -124
        assert_eq!(floor_decimal(-12345, 2, 0, 4, 0).unwrap(), -124);
        // floor(-9.9, 0) = -10
        assert_eq!(floor_decimal(-99, 1, 0, 2, 0).unwrap(), -10);
        // floor(3.1411, -3) = 0
        assert_eq!(floor_decimal(31411, 4, -3, 4, 0).unwrap(), 0);
        // floor(-3.1411, -3) = -1000
        assert_eq!(floor_decimal(-31411, 4, -3, 4, 0).unwrap(), -1000);
        // floor(-99, -1) = -100
        assert_eq!(floor_decimal(-99, 0, -1, 3, 0).unwrap(), -100);
        // floor(135.135, -2) = 100
        assert_eq!(floor_decimal(135135, 3, -2, 4, 0).unwrap(), 100);
        // floor(2.5, 2) = 2.5: the scale is larger than the input scale
        assert_eq!(floor_decimal(25, 1, 2, 3, 1).unwrap(), 25);
        // floor(-0.35, 1) = -0.4
        assert_eq!(floor_decimal(-35, 2, 1, 3, 1).unwrap(), -4);
        // floor(5, 0) = 5
        assert_eq!(floor_decimal(5, 0, 0, 11, 0).unwrap(), 5);
        // The 38-digit overflow: -(10^38 - 1) floored to -1 needs 39 digits.
        let value = -(10_i128.pow(38) - 1);
        assert!(floor_decimal(value, 0, -1, 38, 0).is_err());
        // The same value at the positive end fits: 10^37 - 1 floors to
        // 10^37 - 10, which has 37 digits.
        let value = 10_i128.pow(37) - 1;
        assert_eq!(
            floor_decimal(value, 0, -1, 38, 0).unwrap(),
            10_i128.pow(37) - 10
        );
    }

    #[test]
    fn test_float_to_decimal() {
        // 2.68 as a double is 2.67999...: Spark's cast keeps it as 2.68.
        assert!(matches!(
            float_to_decimal(2.68, 30, 15),
            FloatCast::Value(2_680_000_000_000_000)
        ));
        assert!(matches!(
            float_to_decimal(-2.675, 30, 15),
            FloatCast::Value(-2_675_000_000_000_000)
        ));
        // FLOAT 0.1f is 0.10000000149...: the cast rounds HALF_UP to 0.1000000.
        assert!(matches!(
            float_to_decimal(f64::from(0.1f32), 14, 7),
            FloatCast::Value(1_000_000)
        ));
        // 1e14 fits DECIMAL(30, 15); 1e16 does not.
        assert!(matches!(
            float_to_decimal(1e14, 30, 15),
            FloatCast::Value(100_000_000_000_000_000_000_000_000_000)
        ));
        assert!(matches!(
            float_to_decimal(1e16, 30, 15),
            FloatCast::Overflow
        ));
        assert!(matches!(
            float_to_decimal(f64::NAN, 30, 15),
            FloatCast::Null
        ));
        assert!(matches!(
            float_to_decimal(f64::INFINITY, 30, 15),
            FloatCast::Null
        ));
        assert!(matches!(
            float_to_decimal(-f64::INFINITY, 30, 15),
            FloatCast::Null
        ));
        assert!(matches!(float_to_decimal(0.0, 30, 15), FloatCast::Value(0)));
        assert!(matches!(
            float_to_decimal(-0.0, 30, 15),
            FloatCast::Value(0)
        ));
    }

    #[test]
    fn test_return_field_two_args() {
        let func = SparkFloor::new();
        let arg_fields = vec![
            Arc::new(Field::new("expr", DataType::Decimal128(5, 2), true)),
            Arc::new(Field::new("scale", DataType::Int32, false)),
        ];
        let scale = ScalarValue::Int32(Some(1));
        let field = func
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &arg_fields,
                scalar_arguments: &[None, Some(&scale)],
            })
            .unwrap();
        assert_eq!(field.data_type(), &DataType::Decimal128(5, 1));
        assert!(field.is_nullable());

        // A NULL scale fails with NON_FOLDABLE_ARGUMENT.
        let null_scale = ScalarValue::Int32(None);
        let err = func
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &arg_fields,
                scalar_arguments: &[None, Some(&null_scale)],
            })
            .unwrap_err();
        assert!(err.to_string().contains("NON_FOLDABLE_ARGUMENT"));

        // A BIGINT scale literal fails too: the scale must be exactly INT.
        let long_scale = ScalarValue::Int64(Some(2));
        let err = func
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &arg_fields,
                scalar_arguments: &[None, Some(&long_scale)],
            })
            .unwrap_err();
        assert!(err.to_string().contains("NON_FOLDABLE_ARGUMENT"));
    }

    #[test]
    fn test_spark_floor_scale_scalar() {
        // floor(123.45, 1) = 123.4
        let result = spark_floor_scale(
            &[
                ColumnarValue::Scalar(ScalarValue::Decimal128(Some(12345), 5, 2)),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(1))),
            ],
            &DataType::Decimal128(5, 1),
            EvalMode::Legacy,
        )
        .unwrap();
        let ColumnarValue::Scalar(scalar) = result else {
            panic!("expected a scalar, got {result:?}");
        };
        assert_eq!(scalar, ScalarValue::Decimal128(Some(1234), 5, 1));

        // floor(CAST(2.68 AS DOUBLE), 2) = 2.68 (Spark's cast, not Arrow's).
        let result = spark_floor_scale(
            &[
                ColumnarValue::Scalar(ScalarValue::Float64(Some(2.68))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(2))),
            ],
            &DataType::Decimal128(18, 2),
            EvalMode::Legacy,
        )
        .unwrap();
        let ColumnarValue::Scalar(scalar) = result else {
            panic!("expected a scalar, got {result:?}");
        };
        assert_eq!(scalar, ScalarValue::Decimal128(Some(268), 18, 2));

        // floor(CAST(1e16 AS DOUBLE), 2) is NULL with ANSI mode off.
        let result = spark_floor_scale(
            &[
                ColumnarValue::Scalar(ScalarValue::Float64(Some(1e16))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(2))),
            ],
            &DataType::Decimal128(18, 2),
            EvalMode::Legacy,
        )
        .unwrap();
        let ColumnarValue::Scalar(scalar) = result else {
            panic!("expected a scalar, got {result:?}");
        };
        assert_eq!(scalar, ScalarValue::Decimal128(None, 18, 2));

        // ... and an error with ANSI mode on.
        let err = spark_floor_scale(
            &[
                ColumnarValue::Scalar(ScalarValue::Float64(Some(1e16))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(2))),
            ],
            &DataType::Decimal128(18, 2),
            EvalMode::Ansi,
        )
        .unwrap_err();
        assert!(err.to_string().contains("NUMERIC_VALUE_OUT_OF_RANGE"));

        // A non-literal scale fails with NON_FOLDABLE_ARGUMENT.
        let array = Float64Array::from(vec![Some(2.5)]);
        let err = spark_floor_scale(
            &[
                ColumnarValue::Scalar(ScalarValue::Float64(Some(2.5))),
                ColumnarValue::Array(Arc::new(array)),
            ],
            &DataType::Decimal128(18, 2),
            EvalMode::Legacy,
        )
        .unwrap_err();
        assert!(err.to_string().contains("NON_FOLDABLE_ARGUMENT"));
    }

    #[test]
    fn test_spark_floor_scale_array() {
        let array = Decimal128Array::from(vec![Some(12345), Some(-12345), None])
            .with_data_type(DataType::Decimal128(5, 2));
        let result = spark_floor_scale(
            &[
                ColumnarValue::Array(Arc::new(array)),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(0))),
            ],
            &DataType::Decimal128(4, 0),
            EvalMode::Legacy,
        )
        .unwrap();
        let ColumnarValue::Array(result) = result else {
            panic!("expected an array");
        };
        let result = result.as_primitive::<Decimal128Type>();
        assert_eq!(result.value(0), 123);
        assert_eq!(result.value(1), -124);
        assert!(result.is_null(2));
    }
}
