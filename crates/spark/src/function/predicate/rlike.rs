// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::{Arc, LazyLock};

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray};
use arrow::datatypes::{DataType, FieldRef};
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{DataFusionError, Result, ScalarValue, internal_err};
use datafusion_expr::{
    ColumnarValue, DocSection, Documentation, ReturnFieldArgs, ScalarFunctionArgs,
    ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::nullability::{SparkNullability, spark_nullability};
use crate::java_regex::{self, JavaRegex};

/// Runs `$body` with `$name` bound to `$array` as a string array of its actual layout.
macro_rules! with_strings {
    ($array:expr, |$name:ident| $body:expr) => {{
        let array: &ArrayRef = $array;
        match array.data_type() {
            DataType::Utf8 => {
                let $name = array.as_string::<i32>();
                $body
            }
            DataType::LargeUtf8 => {
                let $name = array.as_string::<i64>();
                $body
            }
            DataType::Utf8View => {
                let $name = array.as_string_view();
                $body
            }
            other => internal_err!("rlike expects strings, got {other}"),
        }
    }};
}

/// Spark's `RLike` is a null-intolerant `BinaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `rlike` expression, also registered as `regexp` and `regexp_like`.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#rlike>
///
/// The three names are separate functions, because Spark names the one that was called in
/// its error for an invalid pattern.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkRLike {
    name: &'static str,
    input_types: SparkInputTypes,
}

impl SparkRLike {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            // Spark's `RLike.inputTypes`
            input_types: SparkInputTypes::new(
                vec![SparkInputType::String, SparkInputType::String],
                Volatility::Immutable,
            ),
        }
    }

    pub fn rlike() -> Self {
        Self::new("rlike")
    }

    pub fn regexp() -> Self {
        Self::new("regexp")
    }

    pub fn regexp_like() -> Self {
        Self::new("regexp_like")
    }

    /// Compiles `pattern` as Spark does, with Spark's error for an invalid pattern.
    fn compile(&self, pattern: &str) -> Result<JavaRegex> {
        JavaRegex::new(pattern).map_err(|e| match e {
            java_regex::Error::Syntax { .. } => invalid_pattern(self.name, pattern),
            java_regex::Error::Unsupported(feature) => {
                DataFusionError::NotImplemented(format!(
                    "{}: {feature} is not supported in a regular expression",
                    self.name
                ))
            }
            java_regex::Error::Engine(message) => regex_failed(self.name, &message),
        })
    }

    fn is_match(&self, regex: &JavaRegex, text: &str) -> Result<bool> {
        regex.is_match(text).map_err(|e| match e {
            java_regex::Error::Engine(message) => regex_failed(self.name, &message),
            other => regex_failed(self.name, &other.to_string()),
        })
    }
}

/// Spark's `INVALID_PARAMETER_VALUE.PATTERN`, for a pattern that Java rejects.
fn invalid_pattern(function: &str, pattern: &str) -> DataFusionError {
    // Spark quotes the pattern as a SQL string literal.
    let quoted = pattern.replace('\\', "\\\\").replace('\'', "\\'");
    DataFusionError::Execution(format!(
        "[INVALID_PARAMETER_VALUE.PATTERN] The value of parameter(s) `regexp` in `{function}` is invalid: '{quoted}'. SQLSTATE: 22023"
    ))
}

/// Matching gave up, for example after too much backtracking, where Java would keep going.
fn regex_failed(function: &str, message: &str) -> DataFusionError {
    DataFusionError::Execution(format!(
        "{function}: the regular expression failed: {message}"
    ))
}

impl ScalarUDFImpl for SparkRLike {
    fn name(&self) -> &str {
        self.name
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let types = self.input_types.coerce(self.name(), arg_types)?;
        // Both arguments use the same string layout, so the kernel has one case per layout.
        let target = if types.contains(&DataType::LargeUtf8) {
            DataType::LargeUtf8
        } else if types.contains(&DataType::Utf8View) {
            DataType::Utf8View
        } else {
            DataType::Utf8
        };
        Ok(vec![target; types.len()])
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let input_types = self.input_types.with_config(config)?;
        Some(ScalarUDF::from(Self {
            name: self.name,
            input_types,
        }))
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(NULLABILITY.return_field(self.name(), DataType::Boolean, args.arg_fields))
    }

    spark_nullability!(NULLABILITY);

    fn documentation(&self) -> Option<&Documentation> {
        static RLIKE: LazyLock<Documentation> = LazyLock::new(|| rlike_doc("rlike"));
        static REGEXP: LazyLock<Documentation> = LazyLock::new(|| rlike_doc("regexp"));
        static REGEXP_LIKE: LazyLock<Documentation> =
            LazyLock::new(|| rlike_doc("regexp_like"));
        Some(match self.name {
            "regexp" => &REGEXP,
            "regexp_like" => &REGEXP_LIKE,
            _ => &RLIKE,
        })
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [text, pattern] = take_function_args(self.name(), args.args)?;
        match (text, pattern) {
            (ColumnarValue::Scalar(text), ColumnarValue::Scalar(pattern)) => {
                let result = match (scalar_str(&text)?, scalar_str(&pattern)?) {
                    (Some(text), Some(pattern)) => {
                        Some(self.is_match(&self.compile(pattern)?, text)?)
                    }
                    _ => None,
                };
                Ok(ColumnarValue::Scalar(ScalarValue::Boolean(result)))
            }
            (ColumnarValue::Array(text), ColumnarValue::Scalar(pattern)) => {
                let Some(pattern) = scalar_str(&pattern)? else {
                    return Ok(ColumnarValue::Scalar(ScalarValue::Boolean(None)));
                };
                let regex = self.compile(pattern)?;
                let result = with_strings!(&text, |texts| {
                    texts
                        .iter()
                        .map(|t| t.map(|t| self.is_match(&regex, t)).transpose())
                        .collect::<Result<BooleanArray>>()
                })?;
                Ok(ColumnarValue::Array(Arc::new(result)))
            }
            (text, ColumnarValue::Array(patterns)) => {
                let text = text.into_array(patterns.len())?;
                let result = self.match_rows(&text, &patterns)?;
                Ok(ColumnarValue::Array(Arc::new(result)))
            }
        }
    }
}

impl SparkRLike {
    /// Matches each row against its own pattern. Like Spark, the last compiled pattern is
    /// kept, so a column that repeats a pattern compiles it once.
    fn match_rows(&self, text: &ArrayRef, patterns: &ArrayRef) -> Result<BooleanArray> {
        let mut last: Option<(String, JavaRegex)> = None;
        with_strings!(text, |texts| {
            with_strings!(patterns, |patterns| {
                texts
                    .iter()
                    .zip(patterns.iter())
                    .map(|(text, pattern)| {
                        let (Some(text), Some(pattern)) = (text, pattern) else {
                            return Ok(None);
                        };
                        let regex = match &last {
                            Some((p, regex)) if p == pattern => regex,
                            _ => {
                                let regex = self.compile(pattern)?;
                                &last.insert((pattern.to_string(), regex)).1
                            }
                        };
                        self.is_match(regex, text).map(Some)
                    })
                    .collect::<Result<BooleanArray>>()
            })
        })
    }
}

/// The string in a scalar, or `None` for NULL.
fn scalar_str(value: &ScalarValue) -> Result<Option<&str>> {
    match value {
        ScalarValue::Utf8(s) | ScalarValue::LargeUtf8(s) | ScalarValue::Utf8View(s) => {
            Ok(s.as_deref())
        }
        ScalarValue::Null => Ok(None),
        other => internal_err!("rlike expects strings, got {}", other.data_type()),
    }
}

/// Builds the user docs for `rlike` or one of its other names.
fn rlike_doc(name: &str) -> Documentation {
    Documentation::builder(
        DocSection {
            include: true,
            label: "String Functions",
            description: None,
        },
        "Returns true if the Java regular expression `regexp` matches anywhere in `str`. \
        The pattern uses Java's syntax and behavior, as Spark does, unlike DataFusion's \
        `regexp_like`, which uses the Rust `regex` crate and takes a flags argument. \
        For example, `\\d` and `(?i)` are ASCII-only unless the `U` or `u` flag is set, \
        `.` and `$` treat `\\r` and U+0085, U+2028 and U+2029 as line terminators, and \
        lookaround and backreferences are supported. `rlike`, `regexp` and `regexp_like` \
        are the same function. Returns NULL if either argument is NULL. \
        An invalid pattern raises `[INVALID_PARAMETER_VALUE.PATTERN]`. \
        `\\X`, `\\b{g}`, `\\N{...}` and the `(?c)` flag are not supported yet.",
        format!("{name}(str, regexp)"),
    )
    .with_sql_example(format!(
        r#"```sql
> SELECT {name}('1a 2b 14m', '\d+b');
true
> SELECT {name}('1a 2b 14m', '[a-z]+b');
false
> SELECT {name}('abc' || chr(10), 'abc$');
true
```"#
    ))
    .with_argument("str", "String expression to match. NULL returns NULL.")
    .with_argument(
        "regexp",
        "Java regular expression, which may differ per row. NULL returns NULL.",
    )
    .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Field;

    #[test]
    fn return_field_is_nullable_when_an_argument_is() -> Result<()> {
        for function in [
            SparkRLike::rlike(),
            SparkRLike::regexp(),
            SparkRLike::regexp_like(),
        ] {
            for (text_nullable, pattern_nullable) in
                [(false, false), (true, false), (false, true)]
            {
                let fields = [
                    Arc::new(Field::new("str", DataType::Utf8, text_nullable)),
                    Arc::new(Field::new("regexp", DataType::Utf8, pattern_nullable)),
                ];
                let field = function.return_field_from_args(ReturnFieldArgs {
                    arg_fields: &fields,
                    scalar_arguments: &[None, None],
                })?;
                assert_eq!(field.name(), function.name());
                assert_eq!(field.data_type(), &DataType::Boolean);
                assert_eq!(field.is_nullable(), text_nullable || pattern_nullable);
            }
        }
        Ok(())
    }

    #[test]
    fn invalid_pattern_names_the_function() {
        let err = SparkRLike::regexp().compile("a(").unwrap_err().to_string();
        assert!(
            err.contains("`regexp` in `regexp` is invalid: 'a('"),
            "unexpected error: {err}"
        );
        // Spark escapes backslashes and quotes in the pattern
        let err = SparkRLike::rlike()
            .compile(r"it's(\")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(r"is invalid: 'it\'s(\\'"),
            "unexpected error: {err}"
        );
    }
}
