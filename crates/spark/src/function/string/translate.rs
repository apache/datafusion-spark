// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::borrow::Cow;
use std::collections::HashSet;
use std::iter;
use std::sync::Arc;

use arrow::array::StringArray;
use arrow::datatypes::DataType;
use datafusion_common::cast::as_string_array;
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_functions::unicode::translate as core_translate;
use datafusion_macros::user_doc;

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::nullability::{SparkNullability, spark_nullability};

const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `translate` expression.
/// <https://spark.apache.org/docs/latest/api/sql/index.html#translate>
#[user_doc(
    doc_section(label = "String Functions"),
    description = "Replaces each character of `input` that appears in `from` with the character \
        at the same position in `to`. Uses the UTF8_BINARY collation: characters are Unicode code points \
        and are matched exactly. Characters of `from` past the end of `to` are deleted, as is a character \
        mapped to U+0000, because Spark uses U+0000 to mark a deletion. When a character appears more than \
        once in `from`, its first position decides the mapping. Numbers, booleans, dates, timestamps and \
        binary values are cast to strings; arrays, maps and structs are rejected. Returns NULL if any \
        argument is NULL.",
    syntax_example = "translate(input, from, to)",
    sql_example = r#"```sql
> SELECT translate('AaBbCc', 'abc', '123');
A1B2C3
> SELECT translate('translate', 'rnlt', '12');
1a2sae
```"#,
    argument(name = "input", description = "String expression to translate."),
    argument(name = "from", description = "Characters to replace."),
    argument(
        name = "to",
        description = "Replacement for the character at the same position in `from`."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkTranslate {
    input_types: SparkInputTypes,
}

impl Default for SparkTranslate {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkTranslate {
    pub fn new() -> Self {
        let input_types = SparkInputTypes::new(
            vec![
                SparkInputType::String,
                SparkInputType::String,
                SparkInputType::String,
            ],
            Volatility::Immutable,
        );
        Self { input_types }
    }
}

impl ScalarUDFImpl for SparkTranslate {
    fn name(&self) -> &str {
        "translate"
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let types = self.input_types.coerce(self.name(), arg_types)?;
        // The core kernel accepts any string layout for `input`, but reads `from` and `to` as Utf8.
        Ok(vec![types[0].clone(), DataType::Utf8, DataType::Utf8])
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let input_types = self.input_types.with_config(config)?;
        Some(ScalarUDF::from(Self { input_types }))
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        Ok(arg_types[0].clone())
    }

    spark_nullability!(NULLABILITY, return_type);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, mut args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [input, from, to] =
            take_function_args(self.name(), std::mem::take(&mut args.args))?;
        let (from, to) = rewrite_mapping_args(from, to, args.number_rows)?;
        args.args = vec![input, from, to];
        core_translate().invoke_with_args(args)
    }
}

/// Rewrites the `from` and `to` arguments with [`rewrite_mapping`] so that DataFusion's
/// `translate` applies Spark's mapping, leaving them unchanged when no `to` value contains U+0000.
fn rewrite_mapping_args(
    from: ColumnarValue,
    to: ColumnarValue,
    number_rows: usize,
) -> Result<(ColumnarValue, ColumnarValue)> {
    if !contains_nul(&to)? {
        return Ok((from, to));
    }
    if let (ColumnarValue::Scalar(from_value), ColumnarValue::Scalar(to_value)) =
        (&from, &to)
        && let (Some(Some(from)), Some(Some(to))) =
            (from_value.try_as_str(), to_value.try_as_str())
        && let Some((from, to)) = rewrite_mapping(from, to)
    {
        return Ok((
            ColumnarValue::Scalar(ScalarValue::Utf8(Some(from))),
            ColumnarValue::Scalar(ScalarValue::Utf8(Some(to))),
        ));
    }
    let from = from.to_array(number_rows)?;
    let to = to.to_array(number_rows)?;
    let (from, to): (Vec<_>, Vec<_>) = as_string_array(&from)?
        .iter()
        .zip(as_string_array(&to)?.iter())
        .map(|pair| match pair {
            (Some(from), Some(to)) => match rewrite_mapping(from, to) {
                Some((from, to)) => (Some(Cow::Owned(from)), Some(Cow::Owned(to))),
                None => (Some(Cow::Borrowed(from)), Some(Cow::Borrowed(to))),
            },
            _ => (None, None),
        })
        .unzip();
    Ok((
        ColumnarValue::Array(Arc::new(StringArray::from_iter(from))),
        ColumnarValue::Array(Arc::new(StringArray::from_iter(to))),
    ))
}

/// Whether any value of a Utf8 argument may contain U+0000. Scans the whole values buffer, so
/// it can also see bytes of null or unreferenced slots; that only costs an unneeded rewrite.
fn contains_nul(value: &ColumnarValue) -> Result<bool> {
    Ok(match value {
        ColumnarValue::Scalar(value) => value
            .try_as_str()
            .flatten()
            .is_some_and(|s| s.contains('\0')),
        ColumnarValue::Array(array) => as_string_array(array)?.value_data().contains(&0),
    })
}

/// Rewrites `from` and `to` into an equivalent pair without U+0000 in `to`.
///
/// Spark's `StringTranslate.buildDict` maps the characters of `from` past the end of `to` to
/// U+0000, and `UTF8String.translate` deletes every character mapped to U+0000. So a U+0000 in
/// `to` deletes the character instead of writing U+0000, where DataFusion writes it. DataFusion
/// deletes only the characters past the end of `to`, so this keeps the first mapping of each
/// character and moves the deleted ones to the end of `from`, past the end of the new `to`.
///
/// Returns `None` when `to` has no U+0000, where the two already agree.
fn rewrite_mapping(from: &str, to: &str) -> Option<(String, String)> {
    if !to.contains('\0') {
        return None;
    }
    let mut seen = HashSet::new();
    let (replaced, deleted): (Vec<_>, Vec<_>) = from
        .chars()
        .zip(to.chars().map(Some).chain(iter::repeat(None)))
        .filter(|(from, _)| seen.insert(*from))
        .partition(|(_, to)| to.is_some_and(|to| to != '\0'));
    let from = replaced
        .iter()
        .chain(&deleted)
        .map(|(from, _)| *from)
        .collect();
    let to = replaced.iter().filter_map(|(_, to)| *to).collect();
    Some((from, to))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Field;
    use datafusion_expr::ReturnFieldArgs;

    #[test]
    fn rewrite_mapping_moves_nul_mappings_to_the_end() {
        let cases = [
            // (from, to, expected from, expected to)
            ("b", "\0", "b", ""),
            ("abc", "x\0y", "acb", "xy"),
            // Only the first mapping of a character counts, even when it is a deletion.
            ("aa", "\0x", "a", ""),
            ("aa", "x\0", "a", "x"),
            // A character past the end of `to` is deleted, and extra `to` characters are ignored.
            ("abc", "\0x", "bac", "x"),
            ("a", "\0xyz", "a", ""),
            // U+0000 in `from` is an ordinary character.
            ("\0a", "x\0", "\0a", "x"),
            ("\0", "\0", "\0", ""),
            ("𩸽a花", "🐕\0界", "𩸽花a", "🐕界"),
        ];
        for (from, to, expected_from, expected_to) in cases {
            assert_eq!(
                rewrite_mapping(from, to),
                Some((expected_from.to_string(), expected_to.to_string())),
                "from={from:?} to={to:?}"
            );
        }
    }

    #[test]
    fn rewrite_mapping_keeps_a_to_without_nul() {
        assert_eq!(rewrite_mapping("abc", "xy"), None);
        assert_eq!(rewrite_mapping("a\0", "x"), None);
        assert_eq!(rewrite_mapping("", ""), None);
    }

    #[test]
    fn return_field_matches_spark_nullability() -> Result<()> {
        let function = SparkTranslate::new();
        for nullable in [
            [false; 3],
            [true, false, false],
            [false, true, false],
            [false, false, true],
        ] {
            let fields = [
                Arc::new(Field::new("input", DataType::LargeUtf8, nullable[0])),
                Arc::new(Field::new("from", DataType::Utf8, nullable[1])),
                Arc::new(Field::new("to", DataType::Utf8, nullable[2])),
            ];
            let result = function.return_field_from_args(ReturnFieldArgs {
                arg_fields: &fields,
                scalar_arguments: &[None, None, None],
            })?;
            assert_eq!(result.data_type(), &DataType::LargeUtf8);
            assert_eq!(result.is_nullable(), nullable.contains(&true));
        }
        Ok(())
    }
}
