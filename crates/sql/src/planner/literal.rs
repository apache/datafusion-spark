// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Literal values, typed as Spark types them.
//!
//! * An integer is `INT` if it fits, else `BIGINT`, else `DECIMAL(n, 0)`.
//! * A number with a point and no exponent is a `DECIMAL` with the written
//!   precision and scale, so `1.50` is `DECIMAL(3, 2)`.
//! * A number with an exponent is a `DOUBLE`.
//! * Suffixes force a type: `Y` TINYINT, `S` SMALLINT, `L` BIGINT, `F`
//!   FLOAT, `D` DOUBLE, `BD` DECIMAL.
//!
//! Intervals follow Spark's Arrow conversion: year-month intervals are
//! `Interval(YearMonth)`, day-time intervals are `Duration(Microsecond)`, and
//! intervals mixing both (Spark's legacy `CalendarInterval`) are
//! `Interval(MonthDayNano)`.

use arrow::datatypes::IntervalMonthDayNano;
use datafusion_common::{
    DataFusionError, Result, ScalarValue, internal_err, plan_datafusion_err, plan_err,
};

use crate::ast::{self, IntervalUnit, Literal, NumberSuffix, UnaryOp};

const MAX_DECIMAL_PRECISION: i64 = 38;
const MICROS_PER_SECOND: i128 = 1_000_000;
pub(crate) const MICROS_PER_DAY: i128 = 86_400 * MICROS_PER_SECOND;

/// The value of a numeric literal. `negative` applies a leading minus sign,
/// so that `-2147483648` is an `INT` as in Spark.
pub(crate) fn number(
    digits: &str,
    suffix: Option<NumberSuffix>,
    negative: bool,
) -> Result<ScalarValue> {
    let text = if negative {
        format!("-{digits}")
    } else {
        digits.to_string()
    };
    let is_integral = !digits.contains(['.', 'e', 'E']);
    let out_of_range = |type_name: &str| {
        plan_datafusion_err!("Numeric literal {text} is out of range for {type_name}")
    };
    Ok(match suffix {
        Some(NumberSuffix::TinyInt) => {
            ScalarValue::Int8(Some(text.parse().map_err(|_| out_of_range("TINYINT"))?))
        }
        Some(NumberSuffix::SmallInt) => {
            ScalarValue::Int16(Some(text.parse().map_err(|_| out_of_range("SMALLINT"))?))
        }
        Some(NumberSuffix::BigInt) => {
            ScalarValue::Int64(Some(text.parse().map_err(|_| out_of_range("BIGINT"))?))
        }
        Some(NumberSuffix::Float) => ScalarValue::Float32(Some(
            text.parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| out_of_range("FLOAT"))?,
        )),
        Some(NumberSuffix::Double) => ScalarValue::Float64(Some(
            finite_double(&text).ok_or_else(|| out_of_range("DOUBLE"))?,
        )),
        Some(NumberSuffix::Decimal) => decimal(&text)?,
        None if is_integral => {
            if let Ok(v) = text.parse::<i32>() {
                ScalarValue::Int32(Some(v))
            } else if let Ok(v) = text.parse::<i64>() {
                ScalarValue::Int64(Some(v))
            } else {
                decimal(&text)?
            }
        }
        None if digits.contains(['e', 'E']) => ScalarValue::Float64(Some(
            finite_double(&text).ok_or_else(|| out_of_range("DOUBLE"))?,
        )),
        None => decimal(&text)?,
    })
}

/// Parses a `DOUBLE` literal. Rust reads `1e999` as infinity, but Spark
/// rejects it as out of range.
fn finite_double(text: &str) -> Option<f64> {
    text.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Parses a decimal number, which may have an exponent, into a `DECIMAL`
/// with the precision and scale Spark's `BigDecimal` gives it.
fn decimal(text: &str) -> Result<ScalarValue> {
    let (negative, unsigned) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let (mantissa, exponent) = match unsigned.find(['e', 'E']) {
        Some(i) => (
            &unsigned[..i],
            unsigned[i + 1..]
                .parse::<i32>()
                .map_err(|_| plan_datafusion_err!("Invalid decimal literal {text}"))?,
        ),
        None => (unsigned, 0),
    };
    let (int_part, frac_part) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    // Check the precision before padding: the exponent can ask for billions of
    // zeros, and as an `i32` it can overflow the scale.
    let scale = frac_part.len() as i64 - i64::from(exponent);
    let zeros = (-scale).max(0);
    let scale = scale.max(0);
    let digits = format!("{int_part}{frac_part}");
    let significant = digits.trim_start_matches('0');
    let precision = (significant.len().max(1) as i64 + zeros).max(scale);
    if precision > MAX_DECIMAL_PRECISION {
        return plan_err!(
            "Numeric literal {text} has {precision} digits, more than the maximum DECIMAL precision of {MAX_DECIMAL_PRECISION}"
        );
    }
    let significant = format!("{significant}{}", "0".repeat(zeros as usize));
    let unscaled: i128 = if significant.is_empty() {
        0
    } else {
        significant
            .parse()
            .map_err(|_| plan_datafusion_err!("Invalid decimal literal {text}"))?
    };
    let unscaled = if negative { -unscaled } else { unscaled };
    Ok(ScalarValue::Decimal128(
        Some(unscaled),
        precision as u8,
        scale as i8,
    ))
}

/// The bytes of a hex string literal. An odd number of digits is padded on
/// the left with a zero, as Spark does.
pub(crate) fn hex_string(hex: &str) -> Result<ScalarValue> {
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return plan_err!("Invalid hex string literal X'{hex}'");
    }
    let padded = if hex.len() % 2 == 1 {
        format!("0{hex}")
    } else {
        hex.to_string()
    };
    let bytes = (0..padded.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&padded[i..i + 2], 16))
        .collect::<std::result::Result<Vec<u8>, _>>()
        .map_err(|_| plan_datafusion_err!("Invalid hex string literal X'{hex}'"))?;
    Ok(ScalarValue::Binary(Some(bytes)))
}

/// The parts of an interval as Spark's `CalendarInterval` holds them.
#[derive(Default)]
struct IntervalParts {
    months: i128,
    days: i128,
    micros: i128,
    has_year_month: bool,
    has_day_time: bool,
}

fn interval_overflow() -> DataFusionError {
    plan_datafusion_err!("Interval value is out of range")
}

/// `total + value * factor`, failing on overflow.
fn add_scaled(total: i128, value: i128, factor: i128) -> Result<i128> {
    value
        .checked_mul(factor)
        .and_then(|v| total.checked_add(v))
        .ok_or_else(interval_overflow)
}

impl IntervalParts {
    fn add(&mut self, unit: IntervalUnit, value: &str) -> Result<()> {
        use IntervalUnit::*;
        match unit {
            Year | Month => {
                let n: i128 = value.parse().map_err(|_| {
                    plan_datafusion_err!(
                        "Interval value '{value}' for {} must be an integer",
                        unit.as_str()
                    )
                })?;
                let months = if unit == Year { 12 } else { 1 };
                self.months = add_scaled(self.months, n, months)?;
                self.has_year_month = true;
            }
            Week => {
                self.days = add_scaled(self.days, scaled(value, 1)?, 7)?;
                self.has_day_time = true;
            }
            Day => {
                // A fractional day becomes microseconds.
                if value.contains('.') {
                    let micros = scaled(value, MICROS_PER_DAY)?;
                    self.micros = add_scaled(self.micros, micros, 1)?;
                } else {
                    self.days = add_scaled(self.days, scaled(value, 1)?, 1)?;
                }
                self.has_day_time = true;
            }
            Hour | Minute | Second | Millisecond | Microsecond => {
                let factor = match unit {
                    Hour => 3_600 * MICROS_PER_SECOND,
                    Minute => 60 * MICROS_PER_SECOND,
                    Second => MICROS_PER_SECOND,
                    Millisecond => 1_000,
                    _ => 1,
                };
                self.micros = add_scaled(self.micros, scaled(value, factor)?, 1)?;
                self.has_day_time = true;
            }
        }
        Ok(())
    }

    fn into_scalar(self) -> Result<ScalarValue> {
        if self.has_year_month && !self.has_day_time {
            let months = i32::try_from(self.months).map_err(|_| interval_overflow())?;
            return Ok(ScalarValue::IntervalYearMonth(Some(months)));
        }
        if !self.has_year_month {
            let micros = add_scaled(self.micros, self.days, MICROS_PER_DAY)?;
            let micros = i64::try_from(micros).map_err(|_| interval_overflow())?;
            return Ok(ScalarValue::DurationMicrosecond(Some(micros)));
        }
        let months = i32::try_from(self.months).map_err(|_| interval_overflow())?;
        let days = i32::try_from(self.days).map_err(|_| interval_overflow())?;
        let nanos = add_scaled(0, self.micros, 1_000)?;
        let nanos = i64::try_from(nanos).map_err(|_| interval_overflow())?;
        Ok(ScalarValue::IntervalMonthDayNano(Some(
            IntervalMonthDayNano::new(months, days, nanos),
        )))
    }
}

/// `value` times `factor`, exactly, truncating digits below one unit.
fn scaled(value: &str, factor: i128) -> Result<i128> {
    let invalid = || plan_datafusion_err!("Invalid interval value '{value}'");
    let (negative, unsigned) = match value.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, value.strip_prefix('+').unwrap_or(value)),
    };
    let (int_part, frac_part) = unsigned.split_once('.').unwrap_or((unsigned, ""));
    if int_part.is_empty() && frac_part.is_empty() {
        return Err(invalid());
    }
    let whole: i128 = if int_part.is_empty() {
        0
    } else {
        int_part.parse().map_err(|_| invalid())?
    };
    let mut result = whole.checked_mul(factor).ok_or_else(invalid)?;
    let mut unit = factor;
    for c in frac_part.chars() {
        let digit = c.to_digit(10).ok_or_else(invalid)? as i128;
        unit /= 10;
        if unit == 0 {
            break;
        }
        result = add_scaled(result, digit, unit)?;
    }
    Ok(if negative { -result } else { result })
}

/// The interval `-value`, failing on overflow.
pub(crate) fn negate_interval(value: ScalarValue) -> Result<ScalarValue> {
    Ok(match value {
        ScalarValue::IntervalYearMonth(Some(v)) => ScalarValue::IntervalYearMonth(Some(
            v.checked_neg().ok_or_else(interval_overflow)?,
        )),
        ScalarValue::DurationMicrosecond(Some(v)) => ScalarValue::DurationMicrosecond(
            Some(v.checked_neg().ok_or_else(interval_overflow)?),
        ),
        ScalarValue::IntervalMonthDayNano(Some(v)) => {
            ScalarValue::IntervalMonthDayNano(Some(IntervalMonthDayNano::new(
                v.months.checked_neg().ok_or_else(interval_overflow)?,
                v.days.checked_neg().ok_or_else(interval_overflow)?,
                v.nanoseconds.checked_neg().ok_or_else(interval_overflow)?,
            )))
        }
        other => return internal_err!("Cannot negate {other}"),
    })
}

/// An interval as `Interval(MonthDayNano)`, which DataFusion's window frames
/// accept for `RANGE` offsets.
pub(crate) fn as_month_day_nano(value: ScalarValue) -> Result<ScalarValue> {
    let value = match value {
        ScalarValue::IntervalYearMonth(Some(months)) => {
            IntervalMonthDayNano::new(months, 0, 0)
        }
        ScalarValue::DurationMicrosecond(Some(micros)) => {
            let nanos = micros.checked_mul(1_000).ok_or_else(interval_overflow)?;
            IntervalMonthDayNano::new(0, 0, nanos)
        }
        ScalarValue::IntervalMonthDayNano(Some(v)) => v,
        other => return Ok(other),
    };
    Ok(ScalarValue::IntervalMonthDayNano(Some(value)))
}

/// The text of an interval value: a number or string literal, optionally
/// with a sign.
fn interval_value_text(expr: &ast::Expr) -> Result<String> {
    match expr {
        ast::Expr::Literal(Literal::Number(digits, None)) => Ok(digits.clone()),
        ast::Expr::Literal(Literal::String(s)) => Ok(s.trim().to_string()),
        ast::Expr::Unary { op, expr } => {
            let inner = interval_value_text(expr)?;
            Ok(match op {
                UnaryOp::Minus => match inner.strip_prefix('-') {
                    Some(positive) => positive.to_string(),
                    None => format!("-{inner}"),
                },
                UnaryOp::Plus => inner,
                _ => return plan_err!("Invalid interval value {expr}"),
            })
        }
        _ => plan_err!("Invalid interval value {expr}"),
    }
}

/// Whether an interval literal is an `INTERVAL DAY`, with no smaller fields.
/// The Arrow type does not say, and Spark adds only these to a `DATE` without
/// making it a `TIMESTAMP`. `None` if `expr` is not an interval literal.
pub(crate) fn is_day_interval(expr: &ast::Expr) -> Option<bool> {
    let is_day = |unit| matches!(unit, IntervalUnit::Day | IntervalUnit::Week);
    match expr {
        ast::Expr::Nested(expr)
        | ast::Expr::Unary {
            op: UnaryOp::Minus | UnaryOp::Plus,
            expr,
        } => is_day_interval(expr),
        ast::Expr::Interval(ast::Interval::Units(units)) => {
            Some(units.iter().all(|(_, unit)| is_day(*unit)))
        }
        ast::Expr::Interval(ast::Interval::String(text)) => Some(
            text.split_whitespace()
                .filter_map(IntervalUnit::from_word)
                .all(is_day),
        ),
        ast::Expr::Interval(ast::Interval::Range { .. }) => Some(false),
        _ => None,
    }
}

/// The value of an interval literal.
pub(crate) fn interval(interval: &ast::Interval) -> Result<ScalarValue> {
    let mut parts = IntervalParts::default();
    match interval {
        ast::Interval::Units(units) => {
            for (value, unit) in units {
                parts.add(*unit, &interval_value_text(value)?)?;
            }
        }
        ast::Interval::String(text) => {
            let words: Vec<&str> = text.split_whitespace().collect();
            let words = match words.first() {
                Some(first) if first.eq_ignore_ascii_case("interval") => &words[1..],
                _ => &words[..],
            };
            if words.is_empty() || words.len() % 2 != 0 {
                return plan_err!("Cannot parse the interval string '{text}'");
            }
            for pair in words.chunks(2) {
                let unit = IntervalUnit::from_word(pair[1]).ok_or_else(|| {
                    plan_datafusion_err!(
                        "Invalid interval unit '{}' in '{text}'",
                        pair[1]
                    )
                })?;
                parts.add(unit, pair[0])?;
            }
        }
        ast::Interval::Range { value, from, to } => {
            let text = interval_value_text(value)?;
            parse_range(&mut parts, &text, *from, *to)?;
        }
    }
    parts.into_scalar()
}

/// Parses a value like `'1-2'` for `YEAR TO MONTH` or `'1 02:03:04.5'` for
/// `DAY TO SECOND`.
fn parse_range(
    parts: &mut IntervalParts,
    text: &str,
    from: IntervalUnit,
    to: IntervalUnit,
) -> Result<()> {
    use IntervalUnit::*;
    let order = [Year, Month, Day, Hour, Minute, Second];
    let start = order.iter().position(|u| *u == from);
    let end = order.iter().position(|u| *u == to);
    let (Some(start), Some(end)) = (start, end) else {
        return plan_err!(
            "Invalid interval range {} TO {}",
            from.as_str(),
            to.as_str()
        );
    };
    if start >= end || (start < 2) != (end < 2) {
        return plan_err!(
            "Invalid interval range {} TO {}",
            from.as_str(),
            to.as_str()
        );
    }
    let (negative, unsigned) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let fields: Vec<&str> = unsigned
        .split(|c: char| c == '-' || c == ':' || c.is_whitespace())
        .filter(|f| !f.is_empty())
        .collect();
    let units = &order[start..=end];
    if fields.len() != units.len() {
        return plan_err!(
            "Interval string '{text}' does not match {} TO {}",
            from.as_str(),
            to.as_str()
        );
    }
    for (unit, field) in units.iter().zip(fields) {
        let value = if negative {
            format!("-{field}")
        } else {
            field.to_string()
        };
        parts.add(*unit, &value)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        assert_eq!(
            number("1", None, false).unwrap(),
            ScalarValue::Int32(Some(1))
        );
        assert_eq!(
            number("2147483648", None, true).unwrap(),
            ScalarValue::Int32(Some(i32::MIN))
        );
        assert_eq!(
            number("2147483648", None, false).unwrap(),
            ScalarValue::Int64(Some(2147483648))
        );
        assert_eq!(
            number("1.50", None, false).unwrap(),
            ScalarValue::Decimal128(Some(150), 3, 2)
        );
        assert_eq!(
            number("0.5", None, false).unwrap(),
            ScalarValue::Decimal128(Some(5), 1, 1)
        );
        assert_eq!(
            number("1e3", None, false).unwrap(),
            ScalarValue::Float64(Some(1000.0))
        );
        assert_eq!(
            number("10", Some(NumberSuffix::TinyInt), false).unwrap(),
            ScalarValue::Int8(Some(10))
        );
        assert!(number("1000", Some(NumberSuffix::TinyInt), false).is_err());
        assert_eq!(
            number("1.5", Some(NumberSuffix::Decimal), false).unwrap(),
            ScalarValue::Decimal128(Some(15), 2, 1)
        );
        assert_eq!(
            number("12345678901234567890", None, false).unwrap(),
            ScalarValue::Decimal128(Some(12345678901234567890), 20, 0)
        );
    }

    #[test]
    fn intervals() {
        let units = |v: &[(&str, IntervalUnit)]| {
            interval(&ast::Interval::Units(
                v.iter()
                    .map(|(n, u)| {
                        (ast::Expr::Literal(Literal::Number(n.to_string(), None)), *u)
                    })
                    .collect(),
            ))
            .unwrap()
        };
        assert_eq!(
            units(&[("1", IntervalUnit::Year), ("2", IntervalUnit::Month)]),
            ScalarValue::IntervalYearMonth(Some(14))
        );
        assert_eq!(
            units(&[("1", IntervalUnit::Day), ("1.5", IntervalUnit::Second)]),
            ScalarValue::DurationMicrosecond(Some(86_401_500_000))
        );
        assert_eq!(
            interval(&ast::Interval::String("2 seconds".to_string())).unwrap(),
            ScalarValue::DurationMicrosecond(Some(2_000_000))
        );
        assert_eq!(
            interval(&ast::Interval::Range {
                value: Box::new(ast::Expr::Literal(Literal::String("-1-2".to_string()))),
                from: IntervalUnit::Year,
                to: IntervalUnit::Month,
            })
            .unwrap(),
            ScalarValue::IntervalYearMonth(Some(-14))
        );
        assert_eq!(
            units(&[("1", IntervalUnit::Month), ("1", IntervalUnit::Day)]),
            ScalarValue::IntervalMonthDayNano(Some(IntervalMonthDayNano::new(1, 1, 0)))
        );
        assert_eq!(
            hex_string("ABC").unwrap(),
            ScalarValue::Binary(Some(vec![0x0A, 0xBC]))
        );
    }
}
