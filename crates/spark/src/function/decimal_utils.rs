// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

/// Formats a decimal as Spark's `Decimal.toString` does, which delegates to Java's
/// `BigDecimal.toString`. `unscaled` is the signed unscaled value as text.
///
/// With `adjusted = -scale + (digits - 1)`: plain notation when `scale >= 0`
/// and `adjusted >= -6` (`1.50`, `0.000001`), scientific notation otherwise
/// (`0E-10`, `1.0E-7`, `1.23E+4`; the exponent always carries a sign).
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

/// Powers of ten that are exact doubles (`5^22 < 2^53`), the same table as
/// Java's `BigDecimal.DOUBLE_10_POW`.
const F64_EXACT_POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
    1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// The largest integer magnitude that converts to a double without rounding.
const F64_EXACT_INT_LIMIT: u128 = 1 << 53;

/// The double nearest to a decimal's exact value, ties to even, as Spark's
/// `Decimal.toDouble`, which is Java's `BigDecimal.doubleValue`.
///
/// When the unscaled value and the power of ten are both exact doubles, one
/// IEEE division or multiplication is correctly rounded, as Java does too.
/// Otherwise the decimal is parsed as text, which Rust rounds correctly.
/// Arrow's cast computes `(unscaled as f64) / 10^scale`, which rounds twice,
/// so once `|unscaled| > 2^53` it can be one ulp off.
///
/// Ported from Comet's `decimal128_to_f64` (apache/datafusion-comet#7802).
pub(crate) fn decimal128_to_f64(unscaled: i128, scale: i8) -> f64 {
    if scale == 0 {
        return unscaled as f64;
    }
    if unscaled.unsigned_abs() <= F64_EXACT_INT_LIMIT {
        // Within 2^53, the conversion through an `i64` is exact.
        let mantissa = (unscaled as i64) as f64;
        match scale {
            1..=22 => return mantissa / F64_EXACT_POW10[scale as usize],
            -22..=-1 => return mantissa * F64_EXACT_POW10[scale.unsigned_abs() as usize],
            _ => {}
        }
    }
    parse_exact_decimal(unscaled, scale)
}

/// `unscaled * 10^-scale`, parsed from text, which rounds correctly. The text
/// is written into a stack buffer, so it does not allocate.
fn parse_exact_decimal(unscaled: i128, scale: i8) -> f64 {
    use std::io::Write;
    // A sign, up to 39 digits, `e`, and an exponent of up to 4 characters
    let mut buffer = [0u8; 48];
    let mut cursor = &mut buffer[..];
    write!(cursor, "{unscaled}e{}", -i32::from(scale))
        .expect("the buffer holds any i128 and exponent");
    let remaining = cursor.len();
    let written = buffer.len() - remaining;
    std::str::from_utf8(&buffer[..written])
        .expect("the text is ASCII")
        .parse()
        .expect("the text is a well-formed float")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decimal128_to_f64_is_correctly_rounded() {
        let cases: [(i128, i8, f64); 8] = [
            (12_345, 2, 123.45),
            (-5, 1, -0.5),
            (123, -2, 12_300.0),
            (42, 0, 42.0),
            // `(unscaled as f64) / 10^18` rounds twice and gives 12345.678899999999
            (12_345_678_900_000_000_000_000, 18, 12_345.678_9),
            // 1.99999999999999999999 is nearer to 2.0 than to any other double
            (199_999_999_999_999_999_999, 20, 2.0),
            // 2147483647.9999999999 rounds up to 2^31
            (21_474_836_479_999_999_999, 10, 2_147_483_648.0),
            (i128::MAX, 0, 1.7014118346046923e38),
        ];
        for (unscaled, scale, expected) in cases {
            assert_eq!(
                decimal128_to_f64(unscaled, scale),
                expected,
                "unscaled {unscaled} scale {scale}"
            );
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
