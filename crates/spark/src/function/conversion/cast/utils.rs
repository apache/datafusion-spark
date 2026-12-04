// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fmt::LowerExp;
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, GenericStringArray};

/// Removes trailing zeros from the fraction of a second in timestamps that
/// Arrow formatted, as Spark does:
///
/// | Arrow                     | Spark                    |
/// |---------------------------|--------------------------|
/// | `1970-01-01 05:29:59.900` | `1970-01-01 05:29:59.9`  |
/// | `1970-01-01 05:29:59.990` | `1970-01-01 05:29:59.99` |
/// | `1970-01-01 05:30:00`     | `1970-01-01 05:30:00`    |
/// | `1970-01-01 05:30:00.001` | `1970-01-01 05:30:00.001`|
pub(super) fn remove_trailing_zeroes(array: &ArrayRef) -> ArrayRef {
    let result = array
        .as_string::<i32>()
        .iter()
        .map(|s| s.map(trim_fraction_zeroes))
        .collect::<GenericStringArray<i32>>();
    Arc::new(result)
}

fn trim_fraction_zeroes(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0')
    } else {
        s
    }
}

/// Formats a finite float the way Java's `Double.toString` / `Float.toString`
/// do, which is what Spark's `to_json` writes:
///
/// - `1e-3 <= |x| < 1e7`: plain decimal with at least one fraction digit
///   (`1.0`, `0.001`, `123.456`)
/// - otherwise: scientific notation `d.dddE<exp>` with at least one fraction
///   digit and no `+` in the exponent (`1.0E-5`, `1.23456789E8`, `1.0E10`)
///
/// The digits are the shortest that round-trip, taken from Rust's `{:e}`
/// formatting, which is also what Java produces (JDK 19+; older JDKs
/// occasionally emit one more digit).
pub(crate) fn java_float_text<F: LowerExp>(value: F) -> String {
    // e.g. "1.23456789e8", "1e-5", "-0e0"
    let exp_form = format!("{value:e}");
    let (sign, rest) = match exp_form.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", exp_form.as_str()),
    };
    // `{:e}` always has the form <digits>[.<digits>]e<exp>; if it ever did
    // not, the exponent form is still a valid JSON number
    let Some((mantissa, exp)) = rest.split_once('e') else {
        return exp_form;
    };
    let Ok(exp) = exp.parse::<i32>() else {
        return exp_form;
    };
    // all significant digits; `exp` is the decimal exponent of the first one
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();

    let mut text = String::with_capacity(digits.len() + 8);
    text.push_str(sign);
    if (-3..7).contains(&exp) {
        if exp < 0 {
            text.push_str("0.");
            text.extend(std::iter::repeat_n('0', (-exp - 1) as usize));
            text.push_str(&digits);
        } else {
            let int_len = exp as usize + 1;
            if digits.len() <= int_len {
                text.push_str(&digits);
                text.extend(std::iter::repeat_n('0', int_len - digits.len()));
                text.push_str(".0");
            } else {
                text.push_str(&digits[..int_len]);
                text.push('.');
                text.push_str(&digits[int_len..]);
            }
        }
    } else {
        let (first, rest) = digits.split_at(1);
        text.push_str(first);
        text.push('.');
        text.push_str(if rest.is_empty() { "0" } else { rest });
        text.push('E');
        text.push_str(&exp.to_string());
    }
    text
}

/// Formats a decimal the way Java's `BigDecimal.toString` does, which is what
/// Spark's `to_json` writes. `unscaled` is the signed unscaled value as text.
///
/// With `adjusted = -scale + (digits - 1)`: plain notation when `scale >= 0`
/// and `adjusted >= -6` (`1.50`, `0.000001`), scientific notation otherwise
/// (`0E-10`, `1.0E-7`, `1.23E+4`; the exponent always carries a sign). Both
/// forms are valid JSON numbers, so they are written unquoted.
pub(crate) fn java_big_decimal_text(unscaled: &str, scale: i8) -> String {
    let (sign, coefficient) = match unscaled.strip_prefix('-') {
        Some(coefficient) => ("-", coefficient),
        None => ("", unscaled),
    };
    let adjusted = -(scale as i64) + (coefficient.len() as i64 - 1);

    let mut text = String::with_capacity(coefficient.len() + 8);
    text.push_str(sign);
    if scale >= 0 && adjusted >= -6 {
        let scale = scale as usize;
        if scale == 0 {
            text.push_str(coefficient);
        } else if coefficient.len() > scale {
            let (int, frac) = coefficient.split_at(coefficient.len() - scale);
            text.push_str(int);
            text.push('.');
            text.push_str(frac);
        } else {
            text.push_str("0.");
            text.extend(std::iter::repeat_n('0', scale - coefficient.len()));
            text.push_str(coefficient);
        }
    } else {
        // the coefficient of an integer has at least one digit
        let (first, rest) = coefficient.split_at(1);
        text.push_str(first);
        if !rest.is_empty() {
            text.push('.');
            text.push_str(rest);
        }
        text.push('E');
        if adjusted >= 0 {
            text.push('+');
        }
        text.push_str(&adjusted.to_string());
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::StringArray;

    #[test]
    fn test_drops_trailing_zeroes() {
        let strings: ArrayRef = Arc::new(StringArray::from(vec![
            Some("1970-01-01 05:29:59.900"),
            Some("1970-01-01 05:29:59.990"),
            Some("1970-01-01 05:29:59.999"),
            Some("1970-01-01 05:30:00"),
            Some("1970-01-01 05:30:00.001"),
            Some("1970-01-01 05:30:00.123400"),
            None,
        ]));
        assert_eq!(
            remove_trailing_zeroes(&strings).as_string::<i32>(),
            &StringArray::from(vec![
                Some("1970-01-01 05:29:59.9"),
                Some("1970-01-01 05:29:59.99"),
                Some("1970-01-01 05:29:59.999"),
                Some("1970-01-01 05:30:00"),
                Some("1970-01-01 05:30:00.001"),
                Some("1970-01-01 05:30:00.1234"),
                None,
            ])
        );
    }

    #[test]
    fn test_java_float_text() {
        // Java Double.toString: plain decimal for 1e-3 <= |x| < 1e7, else scientific
        let cases: [(f64, &str); 14] = [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (1.5, "1.5"),
            (123.456, "123.456"),
            (0.001, "0.001"),
            (0.0001, "1.0E-4"),
            (1e-5, "1.0E-5"),
            (9999999.0, "9999999.0"),
            (1e7, "1.0E7"),
            (123456789.0, "1.23456789E8"),
            (1e10, "1.0E10"),
            (-2.5e-8, "-2.5E-8"),
            (f64::MAX, "1.7976931348623157E308"),
        ];
        for (value, expected) in cases {
            assert_eq!(java_float_text(value), expected, "value {value:?}");
        }
        // Float.toString uses the shortest digits of the f32 value
        let cases: [(f32, &str); 4] = [
            (0.1, "0.1"),
            (1e10, "1.0E10"),
            (3.0, "3.0"),
            (f32::MAX, "3.4028235E38"),
        ];
        for (value, expected) in cases {
            assert_eq!(java_float_text(value), expected, "value {value:?}");
        }
    }

    #[test]
    fn test_java_big_decimal_text() {
        // Java BigDecimal.toString: plain when scale >= 0 and adjusted >= -6,
        // scientific (signed exponent) otherwise
        let cases: [(&str, i8, &str); 13] = [
            ("0", 10, "0E-10"),  // 0 as decimal(38,10)
            ("10", 8, "1.0E-7"), // 0.0000001 as decimal(10,8)
            ("150", 2, "1.50"),
            ("123", 0, "123"),
            ("1", 6, "0.000001"), // adjusted = -6: still plain
            ("1", 7, "1E-7"),     // adjusted = -7: scientific, single digit
            ("-5", 2, "-0.05"),
            ("0", 2, "0.00"),
            ("0", 0, "0"),
            ("-123", 8, "-0.00000123"), // adjusted = -6: still plain
            ("-123", 9, "-1.23E-7"),    // adjusted = -7: scientific
            ("123", -2, "1.23E+4"),     // negative scale: exponent gets a '+'
            (
                "12345678901234567890123456789012345678",
                10,
                "1234567890123456789012345678.9012345678",
            ),
        ];
        for (unscaled, scale, expected) in cases {
            assert_eq!(
                java_big_decimal_text(unscaled, scale),
                expected,
                "unscaled {unscaled} scale {scale}"
            );
        }
    }
}
