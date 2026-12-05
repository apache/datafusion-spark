// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::array::{
    Array, ArrayAccessor, ArrayBuilder, ArrayRef, AsArray, GenericStringBuilder,
    OffsetSizeTrait, StringViewBuilder,
};
use arrow::datatypes::{DataType, FieldRef};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, exec_err, internal_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::nullability::{SparkNullability, spark_nullability};

/// Spark's `InitCap` is a null-intolerant `UnaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `initcap` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#initcap>
#[user_doc(
    doc_section(label = "String Functions"),
    description = "Returns `str` with the first letter of each word in titlecase and \
        every other letter in lowercase. A word starts at the beginning of the string \
        or right after an ASCII space; tabs, newlines and punctuation do not start a \
        word, so `initcap('a.b,c')` is `A.b,c`. The titlecase mapping is the ICU one \
        used by Spark 4.0 and later: it differs from uppercase for digraphs (`ǆ` \
        becomes `ǅ`, not `Ǆ`) and can produce several code points (`ß` becomes `Ss`). \
        A capital sigma becomes `ς` at the end of a word and `σ` elsewhere, and `İ` \
        inside a word becomes `i` + U+0307. NULL returns NULL, and an empty string \
        returns an empty string. Other atomic values are cast to a string first, so \
        `initcap(123)` is `123`. DataFusion's `initcap` instead splits words at any \
        non-alphanumeric character and titlecases with uppercase. Only the default \
        `UTF8_BINARY` collation is supported; the Spark 3.x behaviour with ICU \
        mappings off is not implemented.",
    syntax_example = "initcap(str)",
    sql_example = r#"```sql
> SELECT initcap('sPark sql');
Spark Sql
> SELECT initcap('hi THOMAS');
Hi Thomas
> SELECT initcap('a.b,c');
A.b,c
> SELECT initcap('ǆaba');
ǅaba
> SELECT initcap('ß');
Ss
> SELECT initcap('ΘΑΛΑΣΣΙΝΟΣ');
Θαλασσινος
> SELECT initcap(NULL);
NULL
```"#,
    argument(
        name = "str",
        description = "String expression. Other atomic values are cast to a string \
            first. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkInitcap {
    input_types: SparkInputTypes,
}

impl Default for SparkInitcap {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkInitcap {
    pub fn new() -> Self {
        Self {
            // Spark's `InitCap.inputTypes`: `ImplicitCastInputTypes` with
            // `StringType`, so the analyzer casts other atomic inputs to
            // STRING before the function runs, and the kernel only has to
            // handle strings.
            input_types: SparkInputTypes::new(
                vec![SparkInputType::String],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for SparkInitcap {
    fn name(&self) -> &str {
        "initcap"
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

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(NULLABILITY.return_field(
            self.name(),
            args.arg_fields[0].data_type().clone(),
            args.arg_fields,
        ))
    }

    spark_nullability!(NULLABILITY);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        // DataFusion's `initcap` is not compatible: it splits words at any
        // non-alphanumeric character and titlecases with `to_uppercase`,
        // so `initcap('a.b,c')` gives `A.B,C` and `ǆ` becomes `Ǆ`. Write
        // a new kernel instead of delegating to it.
        make_scalar_function(spark_initcap, vec![])(&args.args)
    }
}

fn spark_initcap(args: &[ArrayRef]) -> Result<ArrayRef> {
    match args[0].data_type() {
        DataType::Utf8 => spark_initcap_generic(
            &args[0].as_string::<i32>(),
            GenericStringBuilder::<i32>::new(),
        ),
        DataType::LargeUtf8 => spark_initcap_generic(
            &args[0].as_string::<i64>(),
            GenericStringBuilder::<i64>::new(),
        ),
        DataType::Utf8View => {
            spark_initcap_generic(&args[0].as_string_view(), StringViewBuilder::new())
        }
        other => exec_err!(
            "Unsupported data type {other:?} for function spark_initcap, expected Utf8, LargeUtf8 or Utf8View."
        ),
    }
}

trait InitcapBuilder: ArrayBuilder {
    fn append_value(&mut self, val: &str);
    fn append_null(&mut self);
}

impl<O: OffsetSizeTrait> InitcapBuilder for GenericStringBuilder<O> {
    fn append_value(&mut self, val: &str) {
        GenericStringBuilder::append_value(self, val);
    }
    fn append_null(&mut self) {
        GenericStringBuilder::append_null(self);
    }
}

impl InitcapBuilder for StringViewBuilder {
    fn append_value(&mut self, val: &str) {
        StringViewBuilder::append_value(self, val);
    }
    fn append_null(&mut self) {
        StringViewBuilder::append_null(self);
    }
}

fn spark_initcap_generic<'a, Source, Builder>(
    array: &Source,
    mut builder: Builder,
) -> Result<ArrayRef>
where
    Source: ArrayAccessor<Item = &'a str>,
    Builder: InitcapBuilder,
{
    for i in 0..array.len() {
        if array.is_null(i) {
            builder.append_null();
        } else {
            builder.append_value(&initcap_str(array.value(i)));
        }
    }
    Ok(builder.finish())
}

/// Titlecase the first letter of each word and lowercase the rest, with
/// words split on ASCII space (U+0020) only, matching Spark's `InitCap`
/// for the default `UTF8_BINARY` collation with ICU case mappings enabled
/// (the Spark 4.0+ default).
fn initcap_str(input: &str) -> String {
    if input.is_ascii() {
        return initcap_ascii(input);
    }
    initcap_unicode(input)
}

/// ASCII fast path, mirroring Spark's `UTF8String.toTitleCaseAscii`:
/// lowercase the whole string, then uppercase each byte that starts a
/// word (the first byte, or a byte right after a space).
fn initcap_ascii(input: &str) -> String {
    let mut bytes = input.as_bytes().to_ascii_lowercase();
    let mut word_start = true;
    for byte in bytes.iter_mut() {
        if word_start {
            byte.make_ascii_uppercase();
        }
        word_start = *byte == b' ';
    }
    // Only ASCII case mappings were applied, so the bytes are still valid UTF-8.
    String::from_utf8(bytes).expect("ASCII case mapping preserves valid UTF-8")
}

fn initcap_unicode(input: &str) -> String {
    // Lowercase the whole row once: `str::to_lowercase` applies the Unicode
    // `Final_Sigma` rule with the full `Cased` and `Case_Ignorable` tables,
    // which is what Spark's ICU lowercasing does. Walking the lowered row
    // in step with the input keeps the two aligned: every character
    // lowercases to `c.to_lowercase().count()` characters.
    let lowered = input.to_lowercase();
    let mut lowered_chars = lowered.chars();
    let mut out = String::with_capacity(input.len());
    let mut word_start = true;
    for c in input.chars() {
        if c == ' ' {
            // A space lowercases to itself; consume its one lowered character.
            let _ = lowered_chars.next();
            out.push(' ');
            word_start = true;
            continue;
        }
        let lowered_len = c.to_lowercase().count();
        if word_start {
            // Skip this character's lowercased form; the titlecase mapping
            // replaces it.
            for _ in 0..lowered_len {
                let _ = lowered_chars.next();
            }
            push_titlecase(c, &mut out);
            word_start = false;
        } else {
            for _ in 0..lowered_len {
                if let Some(lc) = lowered_chars.next() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

/// Append the titlecase mapping of one code point.
///
/// Most characters titlecase to their uppercase form, so the fallback is
/// `char::to_uppercase`. The arms below are the code points whose Unicode
/// titlecase mapping differs from their uppercase mapping (verified
/// exhaustively against Unicode 15: 135 code points), in three groups:
/// titlecase is the character itself but uppercase differs (the `Lt`
/// digraphs, Georgian, and Greek letters with ypogegrammeni); titlecase
/// is a different single character (the digraphs and the Greek small
/// letters with ypogegrammeni); and titlecase expands to several code
/// points (`ß`, the ligatures, and the Greek small letters with
/// ypogegrammeni and a tone mark).
fn push_titlecase(c: char, out: &mut String) {
    // Titlecase is the character itself; uppercase would change it
    // (`ǅ` -> `Ǆ`, `ა` -> `Ა`, `ᾈ` -> `ἈΙ`).
    if matches!(c,
        '\u{1C5}' | '\u{1C8}' | '\u{1CB}' | '\u{1F2}'
        | '\u{10D0}'..='\u{10FA}' | '\u{10FD}'..='\u{10FF}'
        | '\u{1F88}'..='\u{1F8F}' | '\u{1F98}'..='\u{1F9F}' | '\u{1FA8}'..='\u{1FAF}'
        | '\u{1FBC}' | '\u{1FCC}' | '\u{1FFC}'
    ) {
        out.push(c);
        return;
    }
    // Greek small letters with ypogegrammeni: titlecase is the `Lt` form,
    // eight code points higher (`ᾀ` -> `ᾈ`).
    if matches!(c,
        '\u{1F80}'..='\u{1F87}' | '\u{1F90}'..='\u{1F97}' | '\u{1FA0}'..='\u{1FA7}'
    ) {
        out.push(
            char::from_u32(u32::from(c) + 8)
                .expect("Greek titlecase form is a valid code point"),
        );
        return;
    }
    match c {
        '\u{1FB3}' => out.push('\u{1FBC}'),
        '\u{1FC3}' => out.push('\u{1FCC}'),
        '\u{1FF3}' => out.push('\u{1FFC}'),
        // Digraphs: titlecase is the mixed form, uppercase the all-caps
        // form and lowercase the all-lowercase form (`ǆ` -> `ǅ`).
        '\u{1C4}' | '\u{1C6}' => out.push('\u{1C5}'),
        '\u{1C7}' | '\u{1C9}' => out.push('\u{1C8}'),
        '\u{1CA}' | '\u{1CC}' => out.push('\u{1CB}'),
        '\u{1F1}' | '\u{1F3}' => out.push('\u{1F2}'),
        // One-to-many titlecase expansions. The Greek ones keep the
        // ypogegrammeni as the combining U+0345, where uppercase uses
        // capital iota U+0399 (`ᾲ` -> `Ὰ` + U+0345).
        '\u{DF}' => out.push_str("Ss"),
        '\u{587}' => out.push_str("\u{535}\u{582}"),
        '\u{1FB2}' => out.push_str("\u{1FBA}\u{345}"),
        '\u{1FB4}' => out.push_str("\u{386}\u{345}"),
        '\u{1FB7}' => out.push_str("\u{391}\u{342}\u{345}"),
        '\u{1FC2}' => out.push_str("\u{1FCA}\u{345}"),
        '\u{1FC4}' => out.push_str("\u{389}\u{345}"),
        '\u{1FC7}' => out.push_str("\u{397}\u{342}\u{345}"),
        '\u{1FF2}' => out.push_str("\u{1FFA}\u{345}"),
        '\u{1FF4}' => out.push_str("\u{38F}\u{345}"),
        '\u{1FF7}' => out.push_str("\u{3A9}\u{342}\u{345}"),
        '\u{FB00}' => out.push_str("Ff"),
        '\u{FB01}' => out.push_str("Fi"),
        '\u{FB02}' => out.push_str("Fl"),
        '\u{FB03}' => out.push_str("Ffi"),
        '\u{FB04}' => out.push_str("Ffl"),
        '\u{FB05}' => out.push_str("St"),
        '\u{FB06}' => out.push_str("St"),
        '\u{FB13}' => out.push_str("\u{544}\u{576}"),
        '\u{FB14}' => out.push_str("\u{544}\u{565}"),
        '\u{FB15}' => out.push_str("\u{544}\u{56B}"),
        '\u{FB16}' => out.push_str("\u{54E}\u{576}"),
        '\u{FB17}' => out.push_str("\u{544}\u{56D}"),
        _ => out.extend(c.to_uppercase()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::utils::test::test_scalar_function;
    use arrow::array::{LargeStringArray, StringArray, StringViewArray};
    use arrow::datatypes::Field;
    use datafusion_common::ScalarValue;
    use std::sync::Arc;

    #[test]
    fn test_return_field_keeps_input_type_and_nullability() {
        let func = SparkInitcap::new();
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
    fn test_initcap_scalar() -> Result<()> {
        test_scalar_function!(
            SparkInitcap::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "sPark sql".to_string()
            )))],
            Ok(Some("Spark Sql")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // Titlecase digraphs, not uppercase.
        test_scalar_function!(
            SparkInitcap::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "ǆaba ǈubav Ǌegova".to_string()
            )))],
            Ok(Some("ǅaba ǈubav ǋegova")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // One-to-many titlecase at the start of a word.
        test_scalar_function!(
            SparkInitcap::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "ß".to_string()
            )))],
            Ok(Some("Ss")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // Word-final sigma becomes ς.
        test_scalar_function!(
            SparkInitcap::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "ΘΑΛΑΣΣΙΝΟΣ".to_string()
            )))],
            Ok(Some("Θαλασσινος")),
            &str,
            DataType::Utf8,
            StringArray
        );
        // Empty string returns an empty string.
        test_scalar_function!(
            SparkInitcap::new(),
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
            SparkInitcap::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(None))],
            Ok(None),
            &str,
            DataType::Utf8,
            StringArray
        );
        // LargeUtf8 keeps its type.
        test_scalar_function!(
            SparkInitcap::new(),
            vec![ColumnarValue::Scalar(ScalarValue::LargeUtf8(Some(
                "hi THOMAS".to_string()
            )))],
            Ok(Some("Hi Thomas")),
            &str,
            DataType::LargeUtf8,
            LargeStringArray
        );
        // Utf8View keeps its type.
        test_scalar_function!(
            SparkInitcap::new(),
            vec![ColumnarValue::Scalar(ScalarValue::Utf8View(Some(
                "hi THOMAS".to_string()
            )))],
            Ok(Some("Hi Thomas")),
            &str,
            DataType::Utf8View,
            StringViewArray
        );
        Ok(())
    }

    #[test]
    fn test_initcap_str_word_boundaries() {
        // Only ASCII space separates words.
        assert_eq!(initcap_str("a.b,c"), "A.b,c");
        assert_eq!(initcap_str("a. b-c"), "A. B-c");
        assert_eq!(initcap_str("a🙃B🙃c"), "A🙃b🙃c");
        assert_eq!(initcap_str("aB 世 de"), "Ab 世 De");
        assert_eq!(initcap_str("o'neil"), "O'neil");
        // Titlecase of U+FB14, and final sigma after case-ignorable
        // characters (`.` is case-ignorable, so it does not end a word).
        assert_eq!(initcap_str("\u{fb14}"), "\u{544}\u{565}");
        assert_eq!(
            initcap_str("\u{391}\u{3a3}.\u{392}"),
            "\u{391}\u{3c3}.\u{3b2}"
        );
        assert_eq!(initcap_str("\u{391}.\u{3a3}"), "\u{391}.\u{3c2}");
        assert_eq!(initcap_str("abc123def"), "Abc123def");
        assert_eq!(initcap_str("a\tb"), "A\tb");
        assert_eq!(initcap_str("a\nb"), "A\nb");
        // Several spaces in a row, and leading/trailing spaces.
        assert_eq!(initcap_str("a  b   c"), "A  B   C");
        assert_eq!(initcap_str("  a  "), "  A  ");
    }

    #[test]
    fn test_initcap_str_titlecase_table() {
        // Digraphs and their titlecase forms.
        assert_eq!(initcap_str("ǆaba"), "ǅaba");
        assert_eq!(initcap_str("ǈubav"), "ǈubav");
        assert_eq!(initcap_str("Ǌegova"), "ǋegova");
        assert_eq!(initcap_str("ǳǱǲ"), "ǲǳǳ");
        // Titlecase is the identity for Georgian and for Greek letters
        // with ypogegrammeni; uppercase would change them.
        assert_eq!(initcap_str("ა"), "ა");
        assert_eq!(initcap_str("ᾈ"), "ᾈ");
        assert_eq!(initcap_str("ᾀ"), "ᾈ");
        assert_eq!(initcap_str("ᾳ"), "ᾼ");
        // One-to-many titlecase expansions.
        assert_eq!(initcap_str("ß"), "Ss");
        assert_eq!(initcap_str("ﬁ"), "Fi");
        assert_eq!(initcap_str("ﬃ"), "Ffi");
        assert_eq!(initcap_str("ᾲ"), "Ὰ\u{345}");
        assert_eq!(initcap_str("ﬓ"), "Մն");
        assert_eq!(initcap_str("և"), "Եւ");
        // Titlecase is the uppercase form for the rest.
        assert_eq!(initcap_str("ῗ"), "Ι\u{308}\u{342}");
        assert_eq!(initcap_str("𐐭𝔸"), "𐐅𝔸");
    }

    #[test]
    fn test_initcap_str_final_sigma() {
        // Σ at the end of a word becomes ς.
        assert_eq!(initcap_str("ΟΣ"), "Ος");
        assert_eq!(initcap_str("ΣΣ"), "Σς");
        // Σ followed by a cased letter becomes σ.
        assert_eq!(initcap_str("ΟΣΑ"), "Οσα");
        // Σ not preceded by a cased letter becomes σ.
        assert_eq!(initcap_str("1Σ"), "1σ");
        assert_eq!(initcap_str(" Σ"), " Σ");
        // A lowercase σ is kept, not turned into ς.
        assert_eq!(initcap_str("θαλασσινοσ"), "Θαλασσινοσ");
        // A combining mark between the sigma and the next letter is
        // skipped, so the sigma is not final.
        assert_eq!(initcap_str("ΟΣ\u{308}Α"), "Οσ\u{308}α");
    }

    #[test]
    fn test_initcap_str_dotted_i() {
        // İ inside a word becomes i + U+0307; at the start it stays İ.
        assert_eq!(initcap_str("FIDELİO"), "Fideli\u{307}o");
        assert_eq!(initcap_str("İo"), "İo");
    }
}
