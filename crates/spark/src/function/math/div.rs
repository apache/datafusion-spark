// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, Int64Array, PrimitiveArray};
use arrow::buffer::{BooleanBuffer, NullBuffer, ScalarBuffer};
use arrow::datatypes::{
    ArrowNativeTypeOp, ArrowPrimitiveType, DECIMAL128_MAX_PRECISION, DataType,
    Decimal128Type, DurationMicrosecondType, Int64Type, IntervalUnit,
    IntervalYearMonthType, TimeUnit, i256,
};
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{
    DataFusionError, Result, exec_datafusion_err, exec_err, internal_err, plan_err,
};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes, decimal_for_type};
use crate::function::nullability::{SparkNullability, spark_nullability};
use crate::function::type_coercion::{ansi_string_promotion, spark_sql_type};
use crate::{EvalMode, SparkError};

/// Spark's `DivModLike` is null-intolerant and always nullable, because a zero divisor or a
/// decimal overflow returns NULL when ANSI mode is off.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant_always_nullable();

/// Spark's `QueryExecutionErrors.divideByZeroError`.
const DIVIDE_BY_ZERO_ERROR: &str = r#"[DIVIDE_BY_ZERO] Division by zero. Use `try_divide` to tolerate divisor being 0 and return NULL instead. If necessary set "spark.sql.ansi.enabled" to "false" to bypass this error. SQLSTATE: 22012"#;

/// Spark's `QueryExecutionErrors.overflowInIntegralDivideError`.
const INTEGRAL_DIVIDE_OVERFLOW_ERROR: &str = r#"[ARITHMETIC_OVERFLOW] Overflow in integral divide. Use 'try_divide' to tolerate overflow and return NULL instead. If necessary set "spark.sql.ansi.enabled" to "false" to bypass this error. SQLSTATE: 22003"#;

/// The `ArithmeticException` that Java's `BigDecimal.divideToIntegralValue` throws, which Spark
/// raises in both modes.
const DIVISION_IMPOSSIBLE_ERROR: &str = "Division impossible";

const YEAR_MONTH: DataType = DataType::Interval(IntervalUnit::YearMonth);
const DAY_TIME: DataType = DataType::Duration(TimeUnit::Microsecond);

/// Spark-compatible `div` expression (`IntegralDivide`).
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#div>
#[user_doc(
    doc_section(label = "Math Functions"),
    description = "Divides `expr1` by `expr2`, truncating toward zero, and returns a BIGINT. \
        Integral operands are cast to BIGINT, and one next to a DECIMAL to the DECIMAL of its type. \
        With ANSI mode on, a string next to an integral operand is cast to BIGINT. \
        Both operands can also be year-month or day-time intervals of the same kind. A zero divisor \
        returns NULL, or a DIVIDE_BY_ZERO error when ANSI mode is enabled. With ANSI mode on, \
        `Long.MinValue div -1` raises ARITHMETIC_OVERFLOW instead of wrapping, and a DECIMAL \
        quotient that overflows DECIMAL(p1 - s1 + s2, 0) raises NUMERIC_VALUE_OUT_OF_RANGE \
        instead of returning NULL. A DECIMAL quotient outside the BIGINT range keeps its low 64 \
        bits in both modes, and one with more than 39 significant digits raises `Division \
        impossible` in both modes, as Java's `BigDecimal.divideToIntegralValue` does. Returns NULL \
        if either operand is NULL.",
    syntax_example = "div(expr1, expr2)",
    sql_example = r#"```sql
> SELECT div(7, 2), div(-7, 2);
3 -3
> SELECT div(CAST(7.9 AS DECIMAL(3,1)), CAST(2.5 AS DECIMAL(2,1)));
3
```"#,
    argument(
        name = "expr1",
        description = "Dividend: an integral, DECIMAL or interval expression."
    ),
    argument(
        name = "expr2",
        description = "Divisor: an integral or DECIMAL expression, or an interval of the same kind as `expr1`."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkDiv {
    /// Two `Any` arguments: this checks the argument count and tracks ANSI mode. Spark coerces
    /// the operands of a binary operator with its own rules, which `coerce_types` follows.
    input_types: SparkInputTypes,
}

impl Default for SparkDiv {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkDiv {
    pub fn new() -> Self {
        let input_types = SparkInputTypes::new(
            vec![SparkInputType::Any, SparkInputType::Any],
            Volatility::Immutable,
        );
        Self { input_types }
    }
}

impl ScalarUDFImpl for SparkDiv {
    fn name(&self) -> &str {
        "div"
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let arg_types = self.input_types.coerce(self.name(), arg_types)?;
        let ansi_mode = self.input_types.ansi_mode();
        let [left, right] = take_function_args(self.name(), &arg_types)?;
        Ok(operand_types(left, right, ansi_mode)?.to_vec())
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let input_types = self.input_types.with_config(config)?;
        Some(ScalarUDF::from(Self { input_types }))
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int64)
    }

    spark_nullability!(NULLABILITY, return_type);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let eval_mode = EvalMode::from_config(&args.config_options);
        make_scalar_function(|args: &[ArrayRef]| div_arrays(args, eval_mode), vec![])(
            &args.args,
        )
    }
}

/// How Spark's type coercion sees one operand of `div`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operand {
    Null,
    Integral,
    Decimal(u8, i8),
    YearMonth,
    DayTime,
    String,
    Float,
    Other,
}

impl Operand {
    fn of(data_type: &DataType) -> Self {
        match data_type {
            DataType::Null => Self::Null,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
                Self::Integral
            }
            DataType::Decimal32(p, s)
            | DataType::Decimal64(p, s)
            | DataType::Decimal128(p, s) => Self::Decimal(*p, *s),
            DataType::Interval(IntervalUnit::YearMonth) => Self::YearMonth,
            DataType::Duration(TimeUnit::Microsecond) => Self::DayTime,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Self::String,
            DataType::Float32 | DataType::Float64 => Self::Float,
            _ => Self::Other,
        }
    }
}

/// The operand types Spark divides, following `IntegralDivide.inputType` and its type coercion:
/// `DecimalPrecision` casts an integral operand next to a DECIMAL to the DECIMAL of its type,
/// `IntegralDivision` casts other integral operands to BIGINT, and with ANSI mode on
/// `AnsiStringPromotionTypeCoercion` casts a string next to an integral operand to BIGINT.
fn operand_types(
    left: &DataType,
    right: &DataType,
    ansi_mode: bool,
) -> Result<[DataType; 2]> {
    use Operand::*;
    let decimal = |p, s| DataType::Decimal128(p, s);
    let types = match (Operand::of(left), Operand::of(right)) {
        (Null | Integral, Null | Integral) => Some([DataType::Int64, DataType::Int64]),
        // With ANSI mode on, a string next to an integral operand is promoted to BIGINT.
        (String, Integral) | (Integral, String)
            if ansi_mode
                && ansi_string_promotion(left, right) == Some(DataType::Int64) =>
        {
            Some([DataType::Int64, DataType::Int64])
        }
        (Decimal(p1, s1), Decimal(p2, s2)) => Some([decimal(p1, s1), decimal(p2, s2)]),
        (Decimal(p, s), Null) => Some([decimal(p, s), decimal(p, s)]),
        (Null, Decimal(p, s)) => Some([decimal(p, s), decimal(p, s)]),
        (Decimal(p, s), Integral) => decimal_for_type(right).map(|r| [decimal(p, s), r]),
        (Integral, Decimal(p, s)) => decimal_for_type(left).map(|l| [l, decimal(p, s)]),
        (YearMonth, YearMonth | Null) | (Null, YearMonth) => {
            Some([YEAR_MONTH, YEAR_MONTH])
        }
        (DayTime, DayTime | Null) | (Null, DayTime) => Some([DAY_TIME, DAY_TIME]),
        _ => None,
    };
    match types {
        Some(types) => Ok(types),
        None => mismatch_err(left, right, ansi_mode),
    }
}

/// Spark's `DATATYPE_MISMATCH` error for operands that `div` does not accept. Spark reports the
/// types after the coercion rules that ran before it rejected them.
fn mismatch_err<T>(left: &DataType, right: &DataType, ansi_mode: bool) -> Result<T> {
    use Operand::*;
    let (l, r) = (Operand::of(left), Operand::of(right));
    // With ANSI mode on, `AnsiStringPromotionTypeCoercion` casts a string and the other operand
    // to one type, so Spark reports that type for both.
    let promoted = ansi_mode
        .then(|| ansi_string_promotion(left, right))
        .flatten();
    // The type Spark reports for `operand` when its coercion changed it next to `other`.
    let coerced = |operand: Operand, other: Operand| match (operand, other) {
        (Null, String) if ansi_mode => Some("STRING"),
        (Null, _) => Some("VOID"),
        (Integral, _) => Some("BIGINT"),
        // With ANSI mode off, `PromoteStrings` casts a string to DOUBLE next to anything but an
        // interval.
        (String, YearMonth | DayTime) => None,
        (String, _) if !ansi_mode => Some("DOUBLE"),
        // `DecimalPrecision` casts a DECIMAL next to a floating-point number, or a string that
        // became DOUBLE, to DOUBLE. The floating-point operand keeps its type.
        (Decimal(..), Float | String) => Some("DOUBLE"),
        _ => None,
    };
    let sql_type =
        |operand: Operand, data_type: &DataType, other: Operand| match &promoted {
            Some(promoted) => spark_sql_type(promoted),
            None => coerced(operand, other)
                .map_or_else(|| spark_sql_type(data_type), str::to_string),
        };
    let (left, right) = (sql_type(l, left, r), sql_type(r, right, l));
    if left == right {
        plan_err!(
            "[DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE] Cannot resolve \"div\" due to data type \
             mismatch: the binary operator requires the input type (\"BIGINT\" or \"DECIMAL\" \
             or \"INTERVAL YEAR TO MONTH\" or \"INTERVAL DAY TO SECOND\"), not \"{left}\". \
             SQLSTATE: 42K09"
        )
    } else {
        plan_err!(
            "[DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES] Cannot resolve \"div\" due to data type \
             mismatch: the left and right operands of the binary operator have incompatible \
             types (\"{left}\" and \"{right}\"). SQLSTATE: 42K09"
        )
    }
}

fn div_arrays(args: &[ArrayRef], eval_mode: EvalMode) -> Result<ArrayRef> {
    let [left, right] = take_function_args("div", args)?;
    match (left.data_type(), right.data_type()) {
        (DataType::Int64, DataType::Int64) => divide_integers(
            left.as_primitive::<Int64Type>(),
            right.as_primitive::<Int64Type>(),
            eval_mode,
            true,
        ),
        // Spark divides interval values as INT months or BIGINT microseconds. It only checks
        // `Long.MinValue div -1` for BIGINT operands, so these wrap in both modes.
        (
            DataType::Interval(IntervalUnit::YearMonth),
            DataType::Interval(IntervalUnit::YearMonth),
        ) => divide_integers(
            left.as_primitive::<IntervalYearMonthType>(),
            right.as_primitive::<IntervalYearMonthType>(),
            eval_mode,
            false,
        ),
        (
            DataType::Duration(TimeUnit::Microsecond),
            DataType::Duration(TimeUnit::Microsecond),
        ) => divide_integers(
            left.as_primitive::<DurationMicrosecondType>(),
            right.as_primitive::<DurationMicrosecondType>(),
            eval_mode,
            false,
        ),
        (&DataType::Decimal128(p1, s1), &DataType::Decimal128(_, s2)) => divide_decimals(
            left.as_primitive::<Decimal128Type>(),
            right.as_primitive::<Decimal128Type>(),
            &DecimalQuotient::new(p1, s1, s2)?,
            eval_mode,
        ),
        (left, right) => internal_err!("`div` received {left} and {right}"),
    }
}

/// Divides integral values as Java does: truncating toward zero, and wrapping
/// `MIN div -1` unless `check_overflow` is set and ANSI mode is on.
fn divide_integers<T>(
    left: &PrimitiveArray<T>,
    right: &PrimitiveArray<T>,
    eval_mode: EvalMode,
    check_overflow: bool,
) -> Result<ArrayRef>
where
    T: ArrowPrimitiveType,
    T::Native: Into<i64>,
{
    let (dividends, divisors) = (left.values(), right.values());
    let len = dividends.len();
    let nulls = NullBuffer::union(left.nulls(), right.nulls());
    let nulls = if eval_mode == EvalMode::Ansi {
        // `MIN div -1` is the only integral division that overflows. Non-short-circuit
        // operators keep this loop branch free.
        let (minus_one, min) =
            (T::Native::ONE.neg_wrapping(), T::Native::MIN_TOTAL_ORDER);
        let raises = BooleanBuffer::collect_bool(len, |i| {
            let (dividend, divisor) = (dividends[i], divisors[i]);
            divisor.is_zero()
                | (check_overflow & (divisor == minus_one) & (dividend == min))
        });
        let raises = match &nulls {
            Some(nulls) => &raises & nulls.inner(),
            None => raises,
        };
        // Raise the error of the first row that fails, as Spark evaluates rows in order.
        if let Some(row) = raises.set_indices().next() {
            return if divisors[row].is_zero() {
                exec_err!("{DIVIDE_BY_ZERO_ERROR}")
            } else {
                exec_err!("{INTEGRAL_DIVIDE_OVERFLOW_ERROR}")
            };
        }
        // Any zero divisor left is in a NULL row.
        nulls
    } else {
        let divisor_is_nonzero =
            BooleanBuffer::collect_bool(len, |i| !divisors[i].is_zero());
        NullBuffer::union(nulls.as_ref(), Some(&NullBuffer::new(divisor_is_nonzero)))
    };
    let values: ScalarBuffer<i64> = dividends
        .iter()
        .zip(divisors.iter())
        .map(|(&dividend, &divisor)| {
            if divisor.is_zero() {
                0
            } else {
                dividend.div_wrapping(divisor).into()
            }
        })
        .collect();
    Ok(Arc::new(Int64Array::new(values, nulls)))
}

fn divide_decimals(
    left: &PrimitiveArray<Decimal128Type>,
    right: &PrimitiveArray<Decimal128Type>,
    quotient: &DecimalQuotient,
    eval_mode: EvalMode,
) -> Result<ArrayRef> {
    let (dividends, divisors) = (left.values(), right.values());
    let len = dividends.len();
    let nulls = NullBuffer::union(left.nulls(), right.nulls());
    let is_valid = |i: usize| nulls.as_ref().is_none_or(|nulls| nulls.is_valid(i));
    // Each row's quotient in 128 bits. The rare rows whose scaled operands do not fit in 128
    // bits are computed in 256 bits afterwards.
    let mut wide_rows = vec![];
    let mut quotients: Vec<i128> = dividends
        .iter()
        .zip(divisors.iter())
        .enumerate()
        .map(|(row, (&dividend, &divisor))| {
            quotient.narrow(dividend, divisor).unwrap_or_else(|| {
                wide_rows.push(row);
                0
            })
        })
        .collect();
    let mut impossible_rows = vec![];
    for row in wide_rows {
        let wide = quotient.wide(dividends[row], divisors[row]);
        // `i128::MAX` is outside every bound, so the row overflows below.
        quotients[row] = quotient.fit(wide).unwrap_or(i128::MAX);
        if is_valid(row) && exceeds_39_significant_digits(wide) {
            impossible_rows.push(row);
        }
    }
    let bound = quotient.bound;
    let in_range = BooleanBuffer::collect_bool(len, |i| {
        (divisors[i] != 0) & (quotients[i] > -bound) & (quotients[i] < bound)
    });
    // Raise the error of the first row that fails, as Spark evaluates rows in order. With ANSI
    // mode off, only `Division impossible` raises.
    let first_error = if eval_mode == EvalMode::Ansi {
        let fails = !&in_range;
        let fails = match &nulls {
            Some(nulls) => &fails & nulls.inner(),
            None => fails,
        };
        fails.set_indices().next()
    } else {
        impossible_rows.first().copied()
    };
    if let Some(row) = first_error {
        return Err(quotient.error(dividends[row], divisors[row]));
    }
    let nulls = NullBuffer::union(nulls.as_ref(), Some(&NullBuffer::new(in_range)));
    // `BigDecimal.longValue` keeps the low 64 bits.
    let values: ScalarBuffer<i64> = quotients.iter().map(|&q| q as i64).collect();
    Ok(Arc::new(Int64Array::new(values, nulls)))
}

/// Spark's integral division of two DECIMALs: `Decimal.quot`, the exact quotient truncated
/// toward zero, checked against `IntegralDivide.resultDecimalType` and converted with
/// `BigDecimal.longValue`.
struct DecimalQuotient {
    /// Multipliers that bring the dividend and divisor to the same scale.
    dividend_multiplier: i128,
    divisor_multiplier: i128,
    /// `DECIMAL(p1 - s1 + s2, 0)` bounded to 1..=38 digits.
    precision: u8,
    /// `10^precision`: quotients at least this large in magnitude overflow.
    bound: i128,
}

impl DecimalQuotient {
    fn new(p1: u8, s1: i8, s2: i8) -> Result<Self> {
        let ten = |exponent: u32| match 10_i128.checked_pow(exponent) {
            Some(power) => Ok(power),
            None => exec_err!("`div` does not support DECIMAL scales {s1} and {s2}"),
        };
        let scale_difference = i32::from(s2) - i32::from(s1);
        let precision = (i32::from(p1) - i32::from(s1) + i32::from(s2))
            .clamp(1, i32::from(DECIMAL128_MAX_PRECISION)) as u8;
        Ok(Self {
            dividend_multiplier: ten(scale_difference.max(0).unsigned_abs())?,
            divisor_multiplier: ten(scale_difference.min(0).unsigned_abs())?,
            precision,
            bound: ten(u32::from(precision))?,
        })
    }

    /// The quotient in 128 bits, using 64-bit division when the scaled operands fit, or `None`
    /// when they do not fit in 128 bits. A zero divisor gives 0, which becomes NULL.
    fn narrow(&self, dividend: i128, divisor: i128) -> Option<i128> {
        if divisor == 0 {
            return Some(0);
        }
        let dividend = dividend.checked_mul(self.dividend_multiplier)?;
        let divisor = divisor.checked_mul(self.divisor_multiplier)?;
        match (i64::try_from(dividend), i64::try_from(divisor)) {
            (Ok(dividend), Ok(divisor)) if !(dividend == i64::MIN && divisor == -1) => {
                Some(i128::from(dividend / divisor))
            }
            _ => dividend.checked_div(divisor),
        }
    }

    /// The quotient in 256 bits. Both scaled operands are below `2^127 * 10^38` in magnitude.
    /// `divisor` is not zero.
    fn wide(&self, dividend: i128, divisor: i128) -> i256 {
        (i256::from_i128(dividend) * i256::from_i128(self.dividend_multiplier))
            / (i256::from_i128(divisor) * i256::from_i128(self.divisor_multiplier))
    }

    /// `quotient` as an i128 if it fits `resultDecimalType`.
    fn fit(&self, quotient: i256) -> Option<i128> {
        let bound = i256::from_i128(self.bound);
        (quotient > -bound && quotient < bound).then(|| quotient.as_i128())
    }

    /// Spark's error for a row that fails: a zero divisor, a quotient over 39 significant
    /// digits, or one that overflows `resultDecimalType`.
    fn error(&self, dividend: i128, divisor: i128) -> DataFusionError {
        if divisor == 0 {
            return exec_datafusion_err!("{DIVIDE_BY_ZERO_ERROR}");
        }
        let quotient = self
            .narrow(dividend, divisor)
            .map_or_else(|| self.wide(dividend, divisor), i256::from_i128);
        if exceeds_39_significant_digits(quotient) {
            return exec_datafusion_err!("{DIVISION_IMPOSSIBLE_ERROR}");
        }
        SparkError::NumericValueOutOfRange {
            value: quotient.to_string(),
            precision: self.precision,
            scale: 0,
        }
        .into()
    }
}

/// Whether `BigDecimal.divideToIntegralValue` with Spark's `MathContext(39, DOWN)` throws for the
/// integral quotient `quotient`. It rounds the quotient down to 39 significant digits, and throws
/// when that loses part of the integral value: the quotient has more than 39 digits and is not a
/// multiple of `10^(digits - 39)`.
fn exceeds_39_significant_digits(quotient: i256) -> bool {
    let magnitude = quotient.wrapping_abs();
    let ten = i256::from_i128(10);
    // `10^39`; a quotient below it has at most 39 digits.
    let mut power = i256::from_i128(10_i128.pow(38)) * ten;
    let mut extra_digits = 0;
    while magnitude >= power {
        extra_digits += 1;
        match power.checked_mul(ten) {
            Some(next) => power = next,
            None => break,
        }
    }
    extra_digits > 0
        && magnitude % i256::from_i128(10_i128.pow(extra_digits)) != i256::ZERO
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Decimal128Array, IntervalYearMonthArray};

    fn run(left: ArrayRef, right: ArrayRef, ansi: bool) -> Result<Int64Array> {
        Ok(
            div_arrays(&[left, right], EvalMode::from_ansi_enabled(ansi))?
                .as_primitive::<Int64Type>()
                .clone(),
        )
    }

    fn longs(values: Vec<Option<i64>>) -> ArrayRef {
        Arc::new(Int64Array::from(values))
    }

    #[test]
    fn divides_longs_like_java() -> Result<()> {
        let result = run(
            longs(vec![
                Some(7),
                Some(-7),
                Some(i64::MIN),
                Some(5),
                None,
                Some(1),
            ]),
            longs(vec![Some(2), Some(2), Some(-1), Some(0), Some(1), None]),
            false,
        )?;
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            vec![Some(3), Some(-3), Some(i64::MIN), None, None, None]
        );
        Ok(())
    }

    #[test]
    fn ansi_mode_raises_the_first_error_in_row_order() {
        let err = |left, right| {
            run(longs(left), longs(right), true)
                .unwrap_err()
                .to_string()
        };
        assert!(
            err(vec![Some(1), Some(i64::MIN)], vec![Some(0), Some(-1)])
                .contains("[DIVIDE_BY_ZERO]")
        );
        assert!(
            err(vec![Some(i64::MIN), Some(1)], vec![Some(-1), Some(0)])
                .contains("Overflow in integral divide")
        );
    }

    #[test]
    fn ansi_mode_ignores_rows_with_a_null_operand() -> Result<()> {
        let result = run(
            longs(vec![None, Some(4)]),
            longs(vec![Some(0), Some(2)]),
            true,
        )?;
        assert_eq!(result.iter().collect::<Vec<_>>(), vec![None, Some(2)]);
        Ok(())
    }

    #[test]
    fn year_month_intervals_wrap_as_int() -> Result<()> {
        let months = |values: Vec<i32>| -> ArrayRef {
            Arc::new(IntervalYearMonthArray::from(values))
        };
        let result = run(months(vec![13, i32::MIN]), months(vec![-1, -1]), true)?;
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            vec![Some(-13), Some(i64::from(i32::MIN))]
        );
        Ok(())
    }

    #[test]
    fn decimal_quotients_keep_their_low_64_bits_and_overflow_to_null() -> Result<()> {
        let decimals = |values: Vec<i128>, p: u8, s: i8| -> Result<ArrayRef> {
            Ok(Arc::new(
                Decimal128Array::from(values).with_precision_and_scale(p, s)?,
            ))
        };
        // 10^20 div 1 keeps the low 64 bits of 10^20. 79 div 25 at scale 1 is 3.
        let result = run(
            decimals(vec![10_i128.pow(21), 79], 38, 1)?,
            decimals(vec![10, 25], 2, 1)?,
            false,
        )?;
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            vec![Some(7766279631452241920), Some(3)]
        );
        // (10^38 - 1) div 0.1 needs 39 digits, more than DECIMAL(38, 0).
        let max = decimals(vec![10_i128.pow(38) - 1], 38, 0)?;
        let tenth = decimals(vec![1], 1, 1)?;
        let overflow = run(Arc::clone(&max), Arc::clone(&tenth), false)?;
        assert_eq!(overflow.iter().collect::<Vec<_>>(), vec![None]);
        let err = run(max, tenth, true).unwrap_err().to_string();
        assert!(err.contains("999999999999999999999999999999999999990 cannot be represented as Decimal(38, 0)"), "{err}");
        Ok(())
    }

    #[test]
    fn decimal_quotients_over_39_digits_are_impossible_unless_exact() -> Result<()> {
        let decimals = |values: Vec<i128>, p: u8, s: i8| -> Result<ArrayRef> {
            Ok(Arc::new(
                Decimal128Array::from(values).with_precision_and_scale(p, s)?,
            ))
        };
        // 10^37 div 0.00003 is 333...3 with 42 digits, which 39 digits cannot hold.
        for ansi in [false, true] {
            let err = run(
                decimals(vec![10_i128.pow(37)], 38, 0)?,
                decimals(vec![3], 5, 5)?,
                ansi,
            )
            .unwrap_err()
            .to_string();
            assert!(err.contains(DIVISION_IMPOSSIBLE_ERROR), "{err}");
        }
        // (10^38 - 1) div 0.00001 has 43 digits but ends in five zeros, so it only overflows.
        let result = run(
            decimals(vec![10_i128.pow(38) - 1], 38, 0)?,
            decimals(vec![1], 5, 5)?,
            false,
        )?;
        assert_eq!(result.iter().collect::<Vec<_>>(), vec![None]);
        Ok(())
    }

    #[test]
    fn day_time_intervals_wrap_in_ansi_mode() -> Result<()> {
        let micros = |values: Vec<i64>| -> ArrayRef {
            Arc::new(arrow::array::DurationMicrosecondArray::from(values))
        };
        let result = run(micros(vec![i64::MIN, 7]), micros(vec![-1, 2]), true)?;
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            vec![Some(i64::MIN), Some(3)]
        );
        Ok(())
    }

    #[test]
    fn mismatch_errors_report_the_types_after_spark_coercion() {
        let err = |left: DataType, right: DataType, ansi: bool| {
            operand_types(&left, &right, ansi).unwrap_err().to_string()
        };
        let wrong_type = |ty: &str| {
            format!(
                "BINARY_OP_WRONG_TYPE] Cannot resolve \"div\" due to data type mismatch: the binary operator requires the input type (\"BIGINT\" or \"DECIMAL\" or \"INTERVAL YEAR TO MONTH\" or \"INTERVAL DAY TO SECOND\"), not \"{ty}\""
            )
        };
        let diff_types = |l: &str, r: &str| format!("types (\"{l}\" and \"{r}\")");
        let cases = [
            (
                DataType::Utf8,
                DataType::Int32,
                false,
                diff_types("DOUBLE", "BIGINT"),
            ),
            (DataType::Utf8, DataType::Utf8, false, wrong_type("DOUBLE")),
            (DataType::Utf8, DataType::Utf8, true, wrong_type("STRING")),
            (DataType::Null, DataType::Utf8, true, wrong_type("STRING")),
            (
                DataType::Null,
                DataType::Utf8,
                false,
                diff_types("VOID", "DOUBLE"),
            ),
            (
                DataType::Decimal128(2, 0),
                DataType::Float64,
                false,
                wrong_type("DOUBLE"),
            ),
            (
                DataType::Decimal128(2, 0),
                DataType::Utf8,
                true,
                wrong_type("DOUBLE"),
            ),
            (
                DataType::Float64,
                DataType::Null,
                false,
                diff_types("DOUBLE", "VOID"),
            ),
            (
                DataType::Int8,
                DataType::Float64,
                true,
                diff_types("BIGINT", "DOUBLE"),
            ),
            (
                YEAR_MONTH,
                DataType::Utf8,
                false,
                diff_types("INTERVAL YEAR TO MONTH", "STRING"),
            ),
            // `DecimalPrecision` widens the DECIMAL to DOUBLE but keeps a FLOAT.
            (
                DataType::Decimal128(5, 2),
                DataType::Float32,
                false,
                diff_types("DOUBLE", "FLOAT"),
            ),
            (
                DataType::Float32,
                DataType::Decimal128(5, 2),
                true,
                diff_types("FLOAT", "DOUBLE"),
            ),
            // With ANSI mode on, a string and the other operand become one promoted type.
            (
                DataType::Utf8,
                DataType::Float64,
                true,
                wrong_type("DOUBLE"),
            ),
            (
                DataType::Float32,
                DataType::Utf8,
                true,
                wrong_type("DOUBLE"),
            ),
            (
                DataType::Utf8,
                DataType::Boolean,
                true,
                wrong_type("BOOLEAN"),
            ),
            (DataType::Date32, DataType::Utf8, true, wrong_type("DATE")),
            (DataType::Utf8, DataType::Binary, true, wrong_type("BINARY")),
        ];
        for (left, right, ansi, expected) in cases {
            let actual = err(left.clone(), right.clone(), ansi);
            assert!(
                actual.contains(&expected),
                "{left} div {right} (ansi={ansi}): {actual}"
            );
        }
    }

    #[test]
    fn decimal_rows_with_wide_operands_but_a_narrow_quotient_keep_their_value()
    -> Result<()> {
        // 10^37 at scale 0 is scaled by 10^30 to meet the divisor's scale, which overflows 128
        // bits, but 10^37 div 0.5 is 2 * 10^37 and fits DECIMAL(38, 0).
        let dividends: ArrayRef = Arc::new(
            Decimal128Array::from(vec![10_i128.pow(37), -(10_i128.pow(37)), 7])
                .with_precision_and_scale(38, 0)?,
        );
        let divisors: ArrayRef = Arc::new(
            Decimal128Array::from(vec![5 * 10_i128.pow(29); 3])
                .with_precision_and_scale(38, 30)?,
        );
        let result = run(dividends, divisors, true)?;
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            vec![
                Some(137479910280134656),
                Some(-137479910280134656),
                Some(14)
            ]
        );
        Ok(())
    }

    #[test]
    fn decimal_errors_follow_row_order_in_ansi_mode() -> Result<()> {
        let decimals = |values: Vec<Option<i128>>, p: u8, s: i8| -> Result<ArrayRef> {
            Ok(Arc::new(
                Decimal128Array::from(values).with_precision_and_scale(p, s)?,
            ))
        };
        let max = 10_i128.pow(38) - 1;
        // Row 0 is NULL, row 1 overflows, row 2 divides by zero: the overflow comes first.
        let err = run(
            decimals(vec![None, Some(max), Some(1)], 38, 0)?,
            decimals(vec![Some(0), Some(1), Some(0)], 1, 1)?,
            true,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("NUMERIC_VALUE_OUT_OF_RANGE"), "{err}");
        let err = run(
            decimals(vec![Some(1), Some(max)], 38, 0)?,
            decimals(vec![Some(0), Some(1)], 1, 1)?,
            true,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("[DIVIDE_BY_ZERO]"), "{err}");
        Ok(())
    }
}
