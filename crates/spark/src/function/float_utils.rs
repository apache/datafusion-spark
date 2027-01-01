// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use num_traits::Float;
use std::fmt::LowerExp;

/// The shortest round-trip digits as `{:e}` prints them, except that Java prints the
/// closest two digits when the shortest is one digit and they differ: `4.9e-324`, not
/// `5e-324`.
pub(crate) fn java_exp_form<F: LowerExp + Float>(value: F) -> String {
    let exp_form = format!("{value:e}");
    // Only subnormals can differ.
    if !exp_form.contains('.') && value.is_subnormal() {
        let two_digits = format!("{value:.1e}");
        if !two_digits.contains(".0e") {
            return two_digits;
        }
    }
    exp_form
}

/// Formats a finite float as Java's `Double.toString` / `Float.toString` do,
/// which is what Spark prints for a DOUBLE or FLOAT:
///
/// - `1e-3 <= |x| < 1e7`: plain decimal with at least one fraction digit
///   (`1.0`, `0.001`, `123.456`)
/// - otherwise: scientific notation `d.dddE<exp>` with at least one fraction
///   digit and no `+` in the exponent (`1.0E-5`, `1.23456789E8`, `1.0E10`)
///
/// The digits are the shortest that round-trip, taken from Rust's `{:e}`
/// formatting, which is also what Java produces (JDK 19+; older JDKs
/// occasionally emit one more digit).
pub(crate) fn java_float_text<F: LowerExp + Float>(value: F) -> String {
    // e.g. "1.23456789e8", "1e-5", "-0e0"
    let exp_form = java_exp_form(value);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_java_float_text() {
        // Java Double.toString: plain decimal for 1e-3 <= |x| < 1e7, else scientific
        let cases: [(f64, &str); 17] = [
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
            (f64::from_bits(1), "4.9E-324"),
            (f64::from_bits(2), "9.9E-324"),
            (f64::from_bits(20), "9.9E-323"),
        ];
        for (value, expected) in cases {
            assert_eq!(java_float_text(value), expected, "value {value:?}");
        }
        // Float.toString uses the shortest digits of the f32 value
        let cases: [(f32, &str); 7] = [
            (0.1, "0.1"),
            (1e10, "1.0E10"),
            (3.0, "3.0"),
            (f32::MAX, "3.4028235E38"),
            (f32::from_bits(1), "1.4E-45"),
            (f32::from_bits(2), "2.8E-45"),
            (f32::from_bits(71), "9.9E-44"),
        ];
        for (value, expected) in cases {
            assert_eq!(java_float_text(value), expected, "value {value:?}");
        }
    }
}
