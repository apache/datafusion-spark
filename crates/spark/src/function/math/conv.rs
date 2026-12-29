// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::EvalMode;
use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::nullability::{SparkNullability, spark_nullability};
use arrow::array::{
    Array, ArrayAccessor, ArrayBuilder, ArrayRef, AsArray, GenericStringBuilder,
    Int32Array, OffsetSizeTrait, StringViewBuilder,
};
use arrow::datatypes::DataType;
use datafusion_common::cast::as_int32_array;
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, exec_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

/// Spark's `Conv` is a null-intolerant `TernaryExpression` whose result is
/// always nullable: an out-of-range base or an empty input returns NULL even
/// when every argument is non-NULL.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant_always_nullable();

/// Spark's `ARITHMETIC_OVERFLOW` for `conv`, from
/// `QueryExecutionErrors.overflowInConvError`.
const ARITHMETIC_OVERFLOW_ERROR: &str = "[ARITHMETIC_OVERFLOW] Overflow in function conv(). If necessary set \"spark.sql.ansi.enabled\" to \"false\" to bypass this error. SQLSTATE: 22003";

/// Spark-compatible `conv` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#conv>
#[user_doc(
    doc_section(label = "Math Functions"),
    description = "Converts the number written in `num` from base `from_base` to base \
        `to_base` and returns it as a string, porting Spark's `NumberConverter` (Hive's \
        `UDFConv`). DataFusion has no built-in `conv`. The input is parsed into an \
        unsigned 64-bit value, stopping at the first character that is not a digit in \
        `from_base`; a positive `to_base` prints that value unsigned, a negative \
        `to_base` prints it signed. Digits above 9 are printed in upper case. \
        Overflow while parsing saturates to `-1` (all bits set) with ANSI off and \
        raises an `ARITHMETIC_OVERFLOW` error with ANSI on. Returns NULL if any \
        argument is NULL, if a base is out of range, or if `num` is empty after \
        trimming.",
    syntax_example = "conv(num, from_base, to_base)",
    sql_example = r#"```sql
> SELECT conv('100', 2, 10);
4
> SELECT conv(-10, 16, -10);
-16
> SELECT conv('-15', 10, 16);
FFFFFFFFFFFFFFF1
> SELECT conv('11abc', 10, 16);
B
> SELECT conv('92233720368547758070', 10, 16);
FFFFFFFFFFFFFFFF
```"#,
    argument(
        name = "num",
        description = "Number to convert, cast to STRING. Only ASCII spaces are trimmed. \
            NULL returns NULL."
    ),
    argument(
        name = "from_base",
        description = "Base of `num`, cast to INT. Must be in 2..36, otherwise NULL."
    ),
    argument(
        name = "to_base",
        description = "Base to convert to, cast to INT. Its absolute value must \
            be in 2..36, otherwise NULL. A positive value prints the result unsigned, a \
            negative value signed."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkConv {
    input_types: SparkInputTypes,
}

impl Default for SparkConv {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkConv {
    pub fn new() -> Self {
        Self {
            // Spark's `Conv.inputTypes`
            input_types: SparkInputTypes::new(
                vec![
                    SparkInputType::String,
                    SparkInputType::Integer,
                    SparkInputType::Integer,
                ],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for SparkConv {
    fn name(&self) -> &str {
        "conv"
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.input_types.coerce(self.name(), arg_types)
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let input_types = self.input_types.with_config(config)?;
        Some(ScalarUDF::from(Self { input_types }))
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        // Spark's `Conv.dataType` is the type of `num`.
        Ok(arg_types[0].clone())
    }

    spark_nullability!(NULLABILITY, return_type);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let eval_mode = EvalMode::from_config(&args.config_options);
        make_scalar_function(
            move |arrays: &[ArrayRef]| spark_conv(arrays, eval_mode),
            vec![],
        )(&args.args)
    }
}

fn spark_conv(args: &[ArrayRef], eval_mode: EvalMode) -> Result<ArrayRef> {
    let from_bases = as_int32_array(&args[1])?;
    let to_bases = as_int32_array(&args[2])?;
    let len = args[0].len();
    match args[0].data_type() {
        DataType::Utf8 => spark_conv_generic(
            &args[0].as_string::<i32>(),
            from_bases,
            to_bases,
            eval_mode,
            GenericStringBuilder::<i32>::with_capacity(len, len * 8),
        ),
        DataType::LargeUtf8 => spark_conv_generic(
            &args[0].as_string::<i64>(),
            from_bases,
            to_bases,
            eval_mode,
            GenericStringBuilder::<i64>::with_capacity(len, len * 8),
        ),
        DataType::Utf8View => spark_conv_generic(
            &args[0].as_string_view(),
            from_bases,
            to_bases,
            eval_mode,
            StringViewBuilder::with_capacity(len),
        ),
        other => exec_err!(
            "Unsupported data type {other:?} for function spark_conv, expected Utf8View, Utf8 or LargeUtf8."
        ),
    }
}

/// Row-wise `conv`, generic over the input string array and its builder,
/// following `substring`'s pattern so the output keeps the input's string type.
fn spark_conv_generic<'a, Source, Builder>(
    nums: &Source,
    from_bases: &Int32Array,
    to_bases: &Int32Array,
    eval_mode: EvalMode,
    mut builder: Builder,
) -> Result<ArrayRef>
where
    Source: ArrayAccessor<Item = &'a str>,
    Builder: ConvBuilder,
{
    // One scratch buffer for the whole batch: each row renders into its
    // tail, so no row allocates a `String`.
    let mut temp = [0u8; MAX_OUTPUT_LENGTH];
    for i in 0..nums.len() {
        if nums.is_null(i) || from_bases.is_null(i) || to_bases.is_null(i) {
            builder.append_null();
            continue;
        }
        match spark_conv_value(
            nums.value(i).as_bytes(),
            from_bases.value(i),
            to_bases.value(i),
            eval_mode,
            &mut temp,
        )? {
            Some(len) => builder.append_value(
                std::str::from_utf8(&temp[MAX_OUTPUT_LENGTH - len..])
                    .expect("conv output is ASCII"),
            ),
            None => builder.append_null(),
        }
    }
    Ok(builder.finish())
}

/// A string builder that `spark_conv_generic` can append to, following
/// `substring`'s `SubstringBuilder`.
trait ConvBuilder: ArrayBuilder {
    fn append_value(&mut self, val: &str);
    fn append_null(&mut self);
}

impl<O: OffsetSizeTrait> ConvBuilder for GenericStringBuilder<O> {
    fn append_value(&mut self, val: &str) {
        GenericStringBuilder::append_value(self, val);
    }
    fn append_null(&mut self) {
        GenericStringBuilder::append_null(self);
    }
}

impl ConvBuilder for StringViewBuilder {
    fn append_value(&mut self, val: &str) {
        StringViewBuilder::append_value(self, val);
    }
    fn append_null(&mut self) {
        StringViewBuilder::append_null(self);
    }
}

/// Converts one row, porting Spark's `NumberConverter.convert`:
/// `sql/catalyst/src/main/scala/org/apache/spark/sql/catalyst/util/NumberConverter.scala`
///
/// Writes the result into the tail of `out` (at most `MAX_OUTPUT_LENGTH` bytes) and returns
/// its length, or `Ok(None)` for NULL: an out-of-range base, or an empty input after
/// trimming. Overflow while parsing saturates to `-1` (all bits set) with ANSI
/// off and raises `ARITHMETIC_OVERFLOW` with ANSI on. The caller owns `out` and may reuse it
/// for the next row: only `out[MAX_OUTPUT_LENGTH - len..]` holds this row's output.
fn spark_conv_value(
    num: &[u8],
    from_base: i32,
    to_base: i32,
    eval_mode: EvalMode,
    out: &mut [u8; MAX_OUTPUT_LENGTH],
) -> Result<Option<usize>> {
    // Only ASCII spaces are trimmed, like `UTF8String.trim`.
    let mut start = 0;
    let mut end = num.len();
    while start < end && num[start] == b' ' {
        start += 1;
    }
    while end > start && num[end - 1] == b' ' {
        end -= 1;
    }
    let num = &num[start..end];

    if !(2..=36).contains(&from_base) {
        return Ok(None);
    }
    // `Math.abs(toBase)`: `i32::MIN` has no absolute value, so it is out of range.
    let abs_to_base = match to_base.checked_abs() {
        Some(abs) if (2..=36).contains(&abs) => abs,
        _ => return Ok(None),
    };
    if num.is_empty() {
        return Ok(None);
    }

    let (negative, digits) = if num[0] == b'-' {
        (true, &num[1..])
    } else {
        (false, num)
    };

    // Parse the digits into an unsigned 64-bit value, stopping at the first
    // character that is not a digit in `from_base`.
    let mut value: u64 = 0;
    let mut overflow = false;
    for &byte in digits {
        let Some(digit) = char_digit(byte, from_base) else {
            break;
        };
        let digit = digit as u64;
        if value > (u64::MAX - digit) / from_base as u64 {
            overflow = true;
            break;
        }
        value = value * from_base as u64 + digit;
    }
    if overflow {
        if eval_mode == EvalMode::Ansi {
            return exec_err!("{ARITHMETIC_OVERFLOW_ERROR}");
        }
        value = u64::MAX;
    }

    // Apply the sign, following the bit-level rules of `NumberConverter`: a
    // negative input with a positive `to_base` is printed as its unsigned
    // two's complement, unless the magnitude already fills 64 bits, in which
    // case it saturates to `-1`; a negative `to_base` prints the value signed.
    let mut negative = negative;
    let mut value = value as i64;
    if negative && to_base > 0 {
        value = if value < 0 { -1 } else { -value };
    }
    if to_base < 0 && value < 0 {
        // Java's `long` arithmetic wraps, so `-Long.MIN_VALUE` stays `Long.MIN_VALUE`.
        value = value.wrapping_neg();
        negative = true;
    }

    // Render the unsigned value in `abs_to_base`, most significant digit
    // first, directly into the tail of `out`: the digits are already ASCII,
    // so the caller appends the slice without copying through a `String`.
    let mut pos = MAX_OUTPUT_LENGTH;
    let mut remaining = value as u64;
    if remaining == 0 {
        pos -= 1;
        out[pos] = b'0';
    } else {
        while remaining != 0 {
            let quotient = remaining / abs_to_base as u64;
            let digit = (remaining - quotient * abs_to_base as u64) as usize;
            pos -= 1;
            out[pos] = DIGITS[digit];
            remaining = quotient;
        }
    }
    if negative && to_base < 0 {
        // `MAX_OUTPUT_LENGTH` is 64 digits plus the sign, so there is
        // always room for `-` before the first digit.
        pos -= 1;
        out[pos] = b'-';
    }
    Ok(Some(MAX_OUTPUT_LENGTH - pos))
}

/// The digits `NumberConverter` prints, in order: digits above 9 are upper case.
const DIGITS: &[u8; 36] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// The longest possible output: 64 digits for `Long.MinValue` in base -2,
/// plus a leading `-` (`NumberConverter.MAX_OUTPUT_LENGTH`).
const MAX_OUTPUT_LENGTH: usize = 65;

/// Java's `Character.digit` for one byte, as Spark's `char2byte` uses it:
/// only ASCII letters and digits are digits. Every other byte stops parsing,
/// including non-ASCII bytes, which are negative as signed bytes in Java.
fn char_digit(byte: u8, radix: i32) -> Option<u32> {
    let digit = match byte {
        b'0'..=b'9' => (byte - b'0') as u32,
        b'a'..=b'z' => (byte - b'a') as u32 + 10,
        b'A'..=b'Z' => (byte - b'A') as u32 + 10,
        _ => return None,
    };
    if digit < radix as u32 {
        Some(digit)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::utils::test::test_scalar_function;
    use arrow::array::{LargeStringArray, StringArray, StringViewArray};
    use arrow::datatypes::Field;
    use datafusion_common::ScalarValue;
    use datafusion_expr::ReturnFieldArgs;
    use std::sync::Arc;

    /// Calls [`spark_conv_value`] and renders its output as a `String`, for tests.
    fn conv_value(
        num: &str,
        from_base: i32,
        to_base: i32,
        eval_mode: EvalMode,
    ) -> Result<Option<String>> {
        let mut out = [0u8; MAX_OUTPUT_LENGTH];
        let len =
            spark_conv_value(num.as_bytes(), from_base, to_base, eval_mode, &mut out)?;
        Ok(len.map(|n| {
            std::str::from_utf8(&out[MAX_OUTPUT_LENGTH - n..])
                .expect("conv output is ASCII")
                .to_string()
        }))
    }

    /// Direct tests of the ported `NumberConverter` logic, including the
    /// examples from the issue and the edge cases it lists.
    #[test]
    fn test_conv_value_issue_examples() {
        for (num, from_base, to_base, expected) in [
            ("100", 2, 10, Some("4")),
            ("3", 10, 2, Some("11")),
            ("big", 36, 16, Some("3A48")),
            ("11abc", 10, 16, Some("B")),
            ("9223372036854775808", 10, 16, Some("8000000000000000")),
            ("92233720368547758070", 10, 16, Some("FFFFFFFFFFFFFFFF")),
            ("-9223372036854775807", 36, 10, Some("18446744073709551615")),
            ("9223372036854775807", 36, 10, Some("18446744073709551615")),
            (
                "100000000000000000000000000000000000000000000000000000000000000000",
                2,
                8,
                Some("1777777777777777777777"),
            ),
            ("-15", 10, -16, Some("-F")),
            ("-15", 10, 16, Some("FFFFFFFFFFFFFFF1")),
            ("-10", 16, -10, Some("-16")),
        ] {
            let result = conv_value(num, from_base, to_base, EvalMode::Legacy).unwrap();
            assert_eq!(
                result.as_deref(),
                expected,
                "conv({num:?}, {from_base}, {to_base})"
            );
        }
    }

    #[test]
    fn test_conv_value_null_cases() {
        // Out-of-range bases and empty input return NULL.
        for (num, from_base, to_base) in [
            ("1234", 1, 10),
            ("1234", 37, 10),
            ("1234", 10, 37),
            ("1234", 10, -37),
            ("1234", 10, 0),
            ("1234", 10, 1),
            ("1234", 10, -1),
            ("1234", 10, i32::MIN),
            ("", 10, 16),
            ("   ", 10, 16),
        ] {
            let result = conv_value(num, from_base, to_base, EvalMode::Legacy).unwrap();
            assert_eq!(
                result, None,
                "conv({num:?}, {from_base}, {to_base}) should be NULL"
            );
        }
    }

    #[test]
    fn test_conv_value_trim_and_invalid_digits() {
        for (num, from_base, to_base, expected) in [
            // Only ASCII spaces are trimmed.
            (" 10 ", 10, 2, "1010"),
            // A leading tab is an invalid digit, so there are no valid digits.
            ("\t10", 10, 2, "0"),
            // Parsing stops at the first invalid digit.
            ("11abc", 10, 16, "B"),
            ("1.5", 10, 2, "1"),
            // No valid digits gives 0.
            ("zz", 10, 10, "0"),
            ("-", 10, 10, "0"),
            // Lower- and upper-case letters are accepted; output is upper case.
            ("ff", 16, 10, "255"),
            ("FF", 16, 10, "255"),
            ("z", 36, 10, "35"),
            ("Z", 36, 10, "35"),
            ("10", 10, 36, "A"),
            // Non-ASCII bytes are invalid digits, checked one byte at a time.
            ("é", 10, 10, "0"),
            ("1é2", 10, 10, "1"),
        ] {
            let result = conv_value(num, from_base, to_base, EvalMode::Legacy).unwrap();
            assert_eq!(
                result.as_deref(),
                Some(expected),
                "conv({num:?}, {from_base}, {to_base})"
            );
        }
    }

    #[test]
    fn test_conv_value_sign_rules() {
        for (num, from_base, to_base, expected) in [
            // Negative input with a positive to_base prints unsigned.
            ("-15", 10, 16, "FFFFFFFFFFFFFFF1"),
            // Negative input with a negative to_base prints signed.
            ("-15", 10, -16, "-F"),
            // A magnitude that already fills 64 bits saturates to -1.
            ("-9223372036854775808", 10, 16, "FFFFFFFFFFFFFFFF"),
            // Long.MinValue with a negative to_base is the longest output.
            (
                "9223372036854775808",
                10,
                -2,
                "-1000000000000000000000000000000000000000000000000000000000000000",
            ),
            ("9223372036854775808", 10, -16, "-8000000000000000"),
            ("-9223372036854775808", 10, -16, "-8000000000000000"),
            // Zero stays zero; a negative zero keeps its sign with a negative base.
            ("0", 10, 2, "0"),
            ("0", 10, -2, "0"),
            ("-0", 10, 10, "0"),
            ("-0", 10, -10, "-0"),
            ("-0", 10, -2, "-0"),
        ] {
            let result = conv_value(num, from_base, to_base, EvalMode::Legacy).unwrap();
            assert_eq!(
                result.as_deref(),
                Some(expected),
                "conv({num:?}, {from_base}, {to_base})"
            );
        }
    }

    #[test]
    fn test_conv_value_overflow_ansi() {
        for (num, from_base, to_base) in [
            ("92233720368547758070", 10, 16),
            ("-92233720368547758070", 10, 16),
            ("9223372036854775807", 36, 16),
        ] {
            // ANSI off saturates to -1, i.e. all bits set.
            let legacy = conv_value(num, from_base, to_base, EvalMode::Legacy).unwrap();
            assert_eq!(
                legacy.as_deref(),
                Some("FFFFFFFFFFFFFFFF"),
                "conv({num:?}, {from_base}, {to_base}) with ANSI off"
            );
            // ANSI on raises ARITHMETIC_OVERFLOW.
            let err = conv_value(num, from_base, to_base, EvalMode::Ansi)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("[ARITHMETIC_OVERFLOW]"),
                "conv({num:?}, {from_base}, {to_base}) with ANSI on: {err}"
            );
            assert!(
                err.contains("Overflow in function conv()"),
                "conv({num:?}, {from_base}, {to_base}) with ANSI on: {err}"
            );
            assert!(err.ends_with("SQLSTATE: 22003"), "{err}");
        }
    }

    #[test]
    fn test_conv_value_reuses_output_buffer() {
        // A long output followed by a short one must not leak the tail of the
        // first row into the second: only `out[MAX_OUTPUT_LENGTH - len..]` is output.
        let mut out = [0u8; MAX_OUTPUT_LENGTH];
        let len =
            spark_conv_value(b"9223372036854775808", 10, -2, EvalMode::Legacy, &mut out)
                .unwrap()
                .expect("a value");
        assert_eq!(len, MAX_OUTPUT_LENGTH);
        let len = spark_conv_value(b"0", 10, 10, EvalMode::Legacy, &mut out)
            .unwrap()
            .expect("a value");
        assert_eq!(len, 1);
        assert_eq!(&out[MAX_OUTPUT_LENGTH - len..], b"0");
    }

    #[test]
    fn test_conv_scalar() -> Result<()> {
        test_scalar_function!(
            SparkConv::new(),
            vec![
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("100".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(2))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(10))),
            ],
            Ok(Some("4")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // NULL in any argument returns NULL.
        test_scalar_function!(
            SparkConv::new(),
            vec![
                ColumnarValue::Scalar(ScalarValue::Utf8(None)),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(2))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(10))),
            ],
            Ok(None),
            &str,
            DataType::Utf8,
            StringArray
        );
        test_scalar_function!(
            SparkConv::new(),
            vec![
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("100".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Int32(None)),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(10))),
            ],
            Ok(None),
            &str,
            DataType::Utf8,
            StringArray
        );
        // An out-of-range base returns NULL, not an error.
        test_scalar_function!(
            SparkConv::new(),
            vec![
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("1234".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(10))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(37))),
            ],
            Ok(None),
            &str,
            DataType::Utf8,
            StringArray
        );
        // LargeUtf8 keeps its type.
        test_scalar_function!(
            SparkConv::new(),
            vec![
                ColumnarValue::Scalar(ScalarValue::LargeUtf8(Some("big".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(36))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(16))),
            ],
            Ok(Some("3A48")),
            &str,
            DataType::LargeUtf8,
            LargeStringArray
        );
        // Utf8View keeps its type.
        test_scalar_function!(
            SparkConv::new(),
            vec![
                ColumnarValue::Scalar(ScalarValue::Utf8View(Some("ff".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(16))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(10))),
            ],
            Ok(Some("255")),
            &str,
            DataType::Utf8View,
            StringViewArray
        );
        Ok(())
    }

    #[test]
    fn test_conv_return_field_keeps_input_type_and_is_always_nullable() {
        let func = SparkConv::new();
        for input_type in [DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View] {
            let field = Arc::new(Field::new("num", input_type.clone(), false));
            let from = Arc::new(Field::new("from_base", DataType::Int32, false));
            let to = Arc::new(Field::new("to_base", DataType::Int32, false));
            let result = func
                .return_field_from_args(ReturnFieldArgs {
                    arg_fields: &[field, from, to],
                    scalar_arguments: &[],
                })
                .unwrap();
            assert_eq!(
                result.data_type(),
                &input_type,
                "return type should be the type of num"
            );
            assert!(
                result.is_nullable(),
                "conv is always nullable, even for non-nullable inputs"
            );
        }
    }
}
