// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use num_traits::Float;
use std::fmt::{Arguments, LowerExp};
use std::io::{Cursor, Write};

/// A float in scientific notation, formatted on the stack. The longest text is that of
/// `-2.2250738585072014e-308`.
pub(crate) struct ExpForm {
    bytes: [u8; 24],
    len: usize,
}

impl ExpForm {
    fn new(text: Arguments) -> Self {
        let mut cursor = Cursor::new([0; 24]);
        cursor
            .write_fmt(text)
            .expect("a float in scientific notation fits");
        Self {
            len: cursor.position() as usize,
            bytes: cursor.into_inner(),
        }
    }

    pub(crate) fn as_str(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len]).expect("float text is ASCII")
    }
}

/// The shortest round-trip digits as `{:e}` prints them, except that Java prints the
/// closest two digits when the shortest is one digit and they differ: `4.9e-324`, not
/// `5e-324`.
pub(crate) fn java_exp_form<F: LowerExp + Float>(value: F) -> ExpForm {
    let exp_form = ExpForm::new(format_args!("{value:e}"));
    // Only subnormals can differ.
    if value.is_subnormal() && !exp_form.as_str().contains('.') {
        let two_digits = ExpForm::new(format_args!("{value:.1e}"));
        if !two_digits.as_str().contains(".0e") {
            return two_digits;
        }
    }
    exp_form
}

/// Writes a finite float as Java's `Double.toString` / `Float.toString` do,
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
pub(crate) fn write_java_float_text<F: LowerExp + Float>(value: F, out: &mut Vec<u8>) {
    // e.g. "1.23456789e8", "1e-5", "-0e0"
    let exp_form = java_exp_form(value);
    let text = match exp_form.as_str().strip_prefix('-') {
        Some(text) => {
            out.push(b'-');
            text
        }
        None => exp_form.as_str(),
    };
    // `{:e}` always has the form <digit>[.<digits>]e<exp>
    let (mantissa, exp_text) = text.split_once('e').unwrap_or((text, "0"));
    let (int, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let (int, fraction) = (int.as_bytes(), fraction.as_bytes());

    match exp_text.parse::<i32>() {
        Ok(exp @ -3..0) => {
            out.extend_from_slice(&b"0.00"[..(1 - exp) as usize]);
            out.extend_from_slice(int);
            out.extend_from_slice(fraction);
        }
        Ok(exp @ 0..7) => {
            let exp = exp as usize;
            out.extend_from_slice(int);
            if fraction.len() > exp {
                out.extend_from_slice(&fraction[..exp]);
                out.push(b'.');
                out.extend_from_slice(&fraction[exp..]);
            } else {
                out.extend_from_slice(fraction);
                out.extend(std::iter::repeat_n(b'0', exp - fraction.len()));
                out.extend_from_slice(b".0");
            }
        }
        _ => {
            out.extend_from_slice(int);
            out.push(b'.');
            out.extend_from_slice(if fraction.is_empty() { b"0" } else { fraction });
            out.push(b'E');
            out.extend_from_slice(exp_text.as_bytes());
        }
    }
}

/// [`write_java_float_text`] as an owned `String`.
pub(crate) fn java_float_text<F: LowerExp + Float>(value: F) -> String {
    let mut text = Vec::with_capacity(24);
    write_java_float_text(value, &mut text);
    String::from_utf8(text).expect("float text is ASCII")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_java_float_text() {
        // Java Double.toString: plain decimal for 1e-3 <= |x| < 1e7, else scientific
        let cases: [(f64, &str); 21] = [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (1.5, "1.5"),
            (123.456, "123.456"),
            (1200.0, "1200.0"),
            (1234567.5, "1234567.5"),
            (0.001, "0.001"),
            (-0.0123, "-0.0123"),
            (0.0001, "1.0E-4"),
            (1e-5, "1.0E-5"),
            (9999999.0, "9999999.0"),
            (1e7, "1.0E7"),
            (123456789.0, "1.23456789E8"),
            (1e10, "1.0E10"),
            (-2.5e-8, "-2.5E-8"),
            (f64::MAX, "1.7976931348623157E308"),
            (-f64::MIN_POSITIVE, "-2.2250738585072014E-308"),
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
