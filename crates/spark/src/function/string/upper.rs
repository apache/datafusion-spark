// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::array::{Array, ArrayRef, LargeStringArray, StringArray};
use arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::cast::{
    as_binary_array, as_binary_view_array, as_large_binary_array,
};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, ScalarValue, internal_err, plan_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility,
};
use datafusion_functions::string::upper::UpperFunc;
use datafusion_macros::user_doc;
use std::sync::Arc;

use crate::function::implicit_cast::{
    SparkInputType, SparkInputTypes, spark_layout, spark_sql_type,
};
use crate::function::nullability::{SparkNullability, spark_nullability};

/// Spark's `Upper` is a null-intolerant `UnaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `upper` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#upper>
#[user_doc(
    doc_section(label = "String Functions"),
    description = "Returns `str` with every character converted to uppercase, using \
        the full Unicode case mapping on code points, so the output can be longer \
        than the input (`ß` becomes `SS`). ASCII-only input takes a per-byte fast \
        path. NULL returns NULL, and an empty string returns an empty string. \
        Unlike DataFusion's `upper`, other atomic values (integers, decimals, \
        booleans, binary, dates and times) are cast to a string first, so \
        `upper(123)` is `123`, and `ucase` is an alias. FLOAT, DOUBLE, TIMESTAMP \
        and interval inputs are not accepted: DataFusion's cast to a string formats \
        them differently from Spark (see apache/datafusion-spark#88). Binary input \
        is decoded as UTF-8, replacing invalid byte sequences with U+FFFD, like \
        `make_valid_utf8`. The mapping follows the locale-insensitive root rules, \
        not Turkish rules, so `i` becomes `I` and `İ` stays `İ`. The case mapping \
        follows the Rust standard library Unicode tables.",
    syntax_example = "upper(str)",
    alternative_syntax = "ucase(str)",
    sql_example = r#"```sql
> SELECT upper('SparkSql');
SPARKSQL
> SELECT ucase('SparkSql');
SPARKSQL
> SELECT upper('ß');
SS
> SELECT upper('ςαλατα');
ΣΑΛΑΤΑ
> SELECT upper(NULL);
NULL
```"#,
    argument(
        name = "str",
        description = "String expression. Other atomic values are cast to a string \
            first, except FLOAT, DOUBLE, TIMESTAMP and interval inputs, which are \
            rejected. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkUpper {
    input_types: SparkInputTypes,
    aliases: Vec<String>,
}

impl Default for SparkUpper {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkUpper {
    pub fn new() -> Self {
        Self {
            // Spark's `Upper.inputTypes`: `ImplicitCastInputTypes` with `StringType`,
            // so the analyzer casts other atomic inputs to STRING before the function
            // runs, and the kernel only has to handle strings.
            input_types: SparkInputTypes::new(
                vec![SparkInputType::String],
                Volatility::Immutable,
            ),
            aliases: vec![String::from("ucase")],
        }
    }
}

impl ScalarUDFImpl for SparkUpper {
    fn name(&self) -> &str {
        "upper"
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if arg_types.len() == 1 {
            let layout = spark_layout(&arg_types[0]);
            // FLOAT, DOUBLE, TIMESTAMP and interval inputs are not accepted for
            // now: DataFusion's cast to a string formats them differently from
            // Spark (for example `upper(CAST(1e20 AS DOUBLE))` is `1E20` here but
            // `1.0E20` in Spark), so accepting them would silently return wrong
            // results. See apache/datafusion-spark#88 for the CAST work that
            // would close the gap.
            if matches!(
                layout,
                DataType::Float16
                    | DataType::Float32
                    | DataType::Float64
                    | DataType::Timestamp(_, _)
                    | DataType::Interval(_)
                    | DataType::Duration(_)
            ) {
                return plan_err!(
                    "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The first parameter of \
                     `upper` requires the \"STRING\" type, however it has the type \"{}\". \
                     SQLSTATE: 42K09",
                    spark_sql_type(&layout)
                );
            }
            // Binary input stays binary so the kernel can decode it lossily
            // (see `upper_decode_binary_args`): letting the analyzer cast it
            // to a string would fail on invalid UTF-8, while Spark decodes it
            // with U+FFFD replacements.
            if layout.is_binary() {
                return Ok(vec![layout]);
            }
        }
        self.input_types.coerce(self.name(), arg_types)
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let input_types = self.input_types.with_config(config)?;
        Some(ScalarUDF::from(Self {
            input_types,
            aliases: self.aliases.clone(),
        }))
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        // Binary input is decoded to a string by the kernel, so the result is
        // a string type even though the input stays binary through coercion.
        let return_type = match args.arg_fields[0].data_type() {
            DataType::Binary | DataType::BinaryView => DataType::Utf8,
            DataType::LargeBinary => DataType::LargeUtf8,
            other => other.clone(),
        };
        Ok(NULLABILITY.return_field(self.name(), return_type, args.arg_fields))
    }

    spark_nullability!(NULLABILITY);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        // DataFusion's `upper` already implements Spark's kernel: the full Unicode
        // case mapping on code points (`char::to_uppercase`) with an ASCII fast
        // path, for `Utf8`, `LargeUtf8` and `Utf8View`, scalar and array, and it
        // preserves NULLs. Spark's `Upper` only adds the implicit cast to STRING
        // (handled by `SparkInputTypes` above) and the `ucase` alias, so delegate
        // to it instead of re-implementing the kernel.
        //
        // Binary input is decoded lossily first (invalid UTF-8 bytes become
        // U+FFFD), like `make_valid_utf8`: the analyzer would otherwise cast it
        // to a string, which fails on invalid UTF-8, while Spark decodes it.
        let args = if args
            .args
            .first()
            .is_some_and(|arg| arg.data_type().is_binary())
        {
            upper_decode_binary_args(args)?
        } else {
            args
        };
        UpperFunc::new().invoke_with_args(args)
    }
}

/// Decode a binary argument to a string, replacing invalid UTF-8 byte
/// sequences with U+FFFD, like `make_valid_utf8`.
///
/// The argument, its field and the return field are all rewritten to the
/// matching string type, so the `upper` kernel sees a plain string array.
fn upper_decode_binary_args(mut args: ScalarFunctionArgs) -> Result<ScalarFunctionArgs> {
    let Some(string_type) = binary_string_type(&args.args[0].data_type()) else {
        return Ok(args);
    };
    args.args[0] = match &args.args[0] {
        ColumnarValue::Array(array) => {
            ColumnarValue::Array(binary_to_string_array(array)?)
        }
        ColumnarValue::Scalar(scalar) => {
            ColumnarValue::Scalar(binary_to_string_scalar(scalar)?)
        }
    };
    args.arg_fields[0] = Arc::new(Field::new(
        args.arg_fields[0].name(),
        string_type.clone(),
        args.arg_fields[0].is_nullable(),
    ));
    args.return_field = Arc::new(Field::new(
        args.return_field.name(),
        string_type,
        args.return_field.is_nullable(),
    ));
    Ok(args)
}

/// The string type a binary type decodes to, or `None` when the type is not binary.
fn binary_string_type(data_type: &DataType) -> Option<DataType> {
    match data_type {
        DataType::Binary | DataType::BinaryView => Some(DataType::Utf8),
        DataType::LargeBinary => Some(DataType::LargeUtf8),
        _ => None,
    }
}

/// Decode a binary array to a string array, replacing invalid UTF-8 byte
/// sequences with U+FFFD.
fn binary_to_string_array(array: &ArrayRef) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::Binary => Ok(Arc::new(
            as_binary_array(array)?
                .iter()
                .map(|x| x.map(String::from_utf8_lossy))
                .collect::<StringArray>(),
        )),
        DataType::BinaryView => Ok(Arc::new(
            as_binary_view_array(array)?
                .iter()
                .map(|x| x.map(String::from_utf8_lossy))
                .collect::<StringArray>(),
        )),
        DataType::LargeBinary => Ok(Arc::new(
            as_large_binary_array(array)?
                .iter()
                .map(|x| x.map(String::from_utf8_lossy))
                .collect::<LargeStringArray>(),
        )),
        data_type => internal_err!("upper does not support binary input: {data_type}"),
    }
}

/// Decode a binary scalar to a string scalar, replacing invalid UTF-8 byte
/// sequences with U+FFFD.
fn binary_to_string_scalar(scalar: &ScalarValue) -> Result<ScalarValue> {
    match scalar {
        ScalarValue::Binary(bytes) => Ok(ScalarValue::Utf8(
            bytes
                .as_ref()
                .map(|b| String::from_utf8_lossy(b).into_owned()),
        )),
        ScalarValue::BinaryView(bytes) => Ok(ScalarValue::Utf8View(
            bytes
                .as_ref()
                .map(|b| String::from_utf8_lossy(b).into_owned()),
        )),
        ScalarValue::LargeBinary(bytes) => Ok(ScalarValue::LargeUtf8(
            bytes
                .as_ref()
                .map(|b| String::from_utf8_lossy(b).into_owned()),
        )),
        scalar => {
            internal_err!(
                "upper does not support binary input: {}",
                scalar.data_type()
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::utils::test::test_scalar_function;
    use arrow::array::{
        Array, BinaryArray, LargeStringArray, StringArray, StringViewArray,
    };
    use arrow::datatypes::{Field, IntervalUnit, TimeUnit};
    use datafusion_common::ScalarValue;
    use std::sync::Arc;

    #[test]
    fn test_return_field_keeps_input_type_and_nullability() {
        let func = SparkUpper::new();
        for (input_type, nullable) in [
            (DataType::Utf8, true),
            (DataType::LargeUtf8, false),
            (DataType::Utf8View, true),
        ] {
            let field = Arc::new(Field::new("input", input_type.clone(), nullable));
            let result = func
                .return_field_from_args(ReturnFieldArgs {
                    arg_fields: &[field],
                    scalar_arguments: &[],
                })
                .unwrap();
            assert_eq!(
                result.data_type(),
                &input_type,
                "return type should be the input's string type"
            );
            assert_eq!(
                result.is_nullable(),
                nullable,
                "return nullability should follow the input"
            );
        }
    }

    #[test]
    fn test_upper_scalar() -> Result<()> {
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "SparkSql".to_string()
            )))],
            Ok(Some("SPARKSQL")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // One-to-many mapping: the output is longer than the input.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "ß".to_string()
            )))],
            Ok(Some("SS")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // Final sigma maps to Σ, like medial sigma.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "ςαλατα".to_string()
            )))],
            Ok(Some("ΣΑΛΑΤΑ")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // Dotless ı (U+0131) uppercases to I.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "ı".to_string()
            )))],
            Ok(Some("I")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // Binary input is decoded lossily: the invalid byte becomes U+FFFD.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Binary(Some(vec![
                0x61, 0xC2, 0x62,
            ])))],
            Ok(Some("A\u{FFFD}B")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // Empty string returns an empty string.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "".to_string()
            )))],
            Ok(Some("")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // NULL returns NULL.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(None))],
            Ok(None),
            &str,
            DataType::Utf8,
            StringArray
        );
        // LargeUtf8 keeps its type.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::LargeUtf8(Some(
                "SparkSql".to_string()
            )))],
            Ok(Some("SPARKSQL")),
            &str,
            DataType::LargeUtf8,
            LargeStringArray
        );
        // Utf8View keeps its type.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8View(Some(
                "SparkSql".to_string()
            )))],
            Ok(Some("SPARKSQL")),
            &str,
            DataType::Utf8View,
            StringViewArray
        );
        Ok(())
    }

    #[test]
    fn test_upper_array() -> Result<()> {
        // Utf8View input keeps its type.
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Array(Arc::new(StringViewArray::from(vec![
                Some("SparkSql"),
                Some("ß"),
                None,
            ])))],
            Ok(Some("SPARKSQL")),
            &str,
            DataType::Utf8View,
            StringViewArray
        );
        // Binary array input is decoded lossily, then uppercased.
        // (The array is built inline: the macro expands its args twice, so a
        // `let`-bound array would be moved twice.)
        test_scalar_function!(
            SparkUpper::new(),
            vec![ColumnarValue::Array(Arc::new(BinaryArray::from(vec![
                Some(b"abc".as_slice()),
                Some([0x61u8, 0xC2, 0x62].as_slice()),
                None,
            ])))],
            Ok(Some("ABC")),
            &str,
            DataType::Utf8,
            StringArray
        );
        Ok(())
    }

    #[test]
    fn test_return_field_maps_binary_to_string() {
        let func = SparkUpper::new();
        for (input_type, expected) in [
            (DataType::Binary, DataType::Utf8),
            (DataType::BinaryView, DataType::Utf8),
            (DataType::LargeBinary, DataType::LargeUtf8),
        ] {
            let field = Arc::new(Field::new("input", input_type, true));
            let result = func
                .return_field_from_args(ReturnFieldArgs {
                    arg_fields: &[field],
                    scalar_arguments: &[],
                })
                .unwrap();
            assert_eq!(
                result.data_type(),
                &expected,
                "binary input should return the matching string type"
            );
        }
    }

    #[test]
    fn test_dictionary_input_coerces_to_value_type() {
        // A dictionary-encoded column is unpacked to its value type before the
        // kernel runs (see `spark_layout`): SQL never hands the kernel a
        // dictionary array, so this is tested at the coercion step.
        let func = SparkUpper::new();
        let dict =
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        assert_eq!(
            func.coerce_types(std::slice::from_ref(&dict)).unwrap(),
            vec![DataType::Utf8]
        );
        // A dictionary of a rejected type is rejected like the type itself.
        let dict_double =
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Float64));
        assert!(
            func.coerce_types(std::slice::from_ref(&dict_double))
                .is_err()
        );
    }

    #[test]
    fn test_rejected_input_types() {
        // FLOAT, DOUBLE, TIMESTAMP and interval inputs are rejected: DataFusion's
        // cast to a string formats them differently from Spark (see #88).
        let func = SparkUpper::new();
        for input in [
            DataType::Float32,
            DataType::Float64,
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            DataType::Interval(IntervalUnit::YearMonth),
            DataType::Interval(IntervalUnit::MonthDayNano),
            DataType::Duration(TimeUnit::Microsecond),
        ] {
            let error = func
                .coerce_types(std::slice::from_ref(&input))
                .unwrap_err()
                .strip_backtrace();
            assert!(
                error.contains(
                    "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The first parameter of \
                     `upper` requires the \"STRING\" type"
                ),
                "{error}"
            );
        }
        // The types that used to be accepted through the cast still are.
        for input in [
            DataType::Int32,
            DataType::Decimal128(10, 2),
            DataType::Boolean,
            DataType::Date32,
            DataType::Binary,
        ] {
            assert!(
                func.coerce_types(std::slice::from_ref(&input)).is_ok(),
                "{input} should still be accepted"
            );
        }
    }
}
