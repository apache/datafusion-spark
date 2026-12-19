// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, ListArray, NullBufferBuilder, StringArray};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field};
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, exec_datafusion_err, exec_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::nullability::{SparkNullability, spark_nullability};

const NULLABILITY: SparkNullability = SparkNullability::null_intolerant_always_nullable();

/// Spark-compatible `json_object_keys` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#json_object_keys>
#[user_doc(
    doc_section(label = "JSON Functions"),
    description = "Returns the outermost object's keys in document order, including duplicates. \
        An empty object gives an empty array. NULL, non-object and malformed inputs give NULL. \
        Like Spark, accepts single quotes and unescaped control characters inside strings, \
        and stops reading at the closing brace of the outermost object.",
    syntax_example = "json_object_keys(json_object)",
    sql_example = r#"```sql
> SELECT json_object_keys('{"z":0,"a":{"b":1},"z":2}');
[z, a, z]
> SELECT json_object_keys('{}');
[]
> SELECT json_object_keys('[1,2]');
NULL
```"#,
    argument(
        name = "json_object",
        description = "String expression containing a JSON object."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct JsonObjectKeys {
    input_types: SparkInputTypes,
}

impl Default for JsonObjectKeys {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonObjectKeys {
    pub fn new() -> Self {
        Self {
            input_types: SparkInputTypes::check_only(
                vec![SparkInputType::String],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for JsonObjectKeys {
    fn name(&self) -> &str {
        "json_object_keys"
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.input_types.coerce(self.name(), arg_types)
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::new_list(DataType::Utf8, true))
    }

    spark_nullability!(NULLABILITY, return_type);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(json_object_keys_inner, vec![])(&args.args)
    }
}

fn json_object_keys_inner(args: &[ArrayRef]) -> Result<ArrayRef> {
    let [array] = take_function_args("json_object_keys", args)?;
    match array.data_type() {
        DataType::Utf8 => object_keys(array.as_string::<i32>().iter()),
        DataType::LargeUtf8 => object_keys(array.as_string::<i64>().iter()),
        DataType::Utf8View => object_keys(array.as_string_view().iter()),
        DataType::Null => Ok(Arc::new(ListArray::new_null(
            Arc::new(Field::new_list_field(DataType::Utf8, true)),
            array.len(),
        ))),
        other => exec_err!("json_object_keys expects a string, got {other}"),
    }
}

fn object_keys<'a>(
    docs: impl ExactSizeIterator<Item = Option<&'a str>>,
) -> Result<ArrayRef> {
    let mut validity = NullBufferBuilder::new(docs.len());
    let mut rows = Vec::with_capacity(docs.len() + 1);
    rows.push(0);
    let mut bytes = Vec::new();
    let mut offsets = vec![0];
    let mut discarded_keys = false;
    // Jackson counts the outer object toward its limit of 1,000 containers.
    let mut stack = [b'}'; 1000];
    for doc in docs {
        // Append directly to the result buffers. Discard even the first key if a
        // later value turns out to be malformed, including in a nested container.
        let start = (bytes.len(), offsets.len());
        let valid = doc.is_some_and(|doc| {
            Reader(doc)
                .object(&mut stack, |key| {
                    if key.contains('\\') {
                        for c in char::decode_utf16(unescape(key)) {
                            // Java encodes an unpaired UTF-16 surrogate as '?'.
                            bytes.extend_from_slice(
                                c.unwrap_or('?').encode_utf8(&mut [0; 4]).as_bytes(),
                            );
                        }
                    } else {
                        bytes.extend_from_slice(key.as_bytes());
                    }
                    // Check the final length after discarding malformed rows,
                    // before any narrowed offsets become visible to Arrow.
                    offsets.push(bytes.len() as i32);
                })
                .is_some()
        });
        if !valid && offsets.len() != start.1 {
            discarded_keys = true;
            bytes.truncate(start.0);
            offsets.truncate(start.1);
        }
        if bytes.len() > i32::MAX as usize {
            return exec_err!("json_object_keys output exceeds Utf8 offset capacity");
        }
        rows.push(i32::try_from(offsets.len() - 1).map_err(|_| {
            exec_datafusion_err!("json_object_keys output exceeds List offset capacity")
        })?);
        validity.append(valid);
    }
    // Later rows can reuse the discarded space. Before Arrow takes ownership,
    // release any buffer capacity beyond the usual doubling from Vec growth.
    if discarded_keys {
        if bytes.capacity() > 2 * bytes.len() {
            bytes.shrink_to_fit();
        }
        if offsets.capacity() > 2 * offsets.len() {
            offsets.shrink_to_fit();
        }
    }
    let keys = StringArray::new(OffsetBuffer::new(offsets.into()), bytes.into(), None);
    Ok(Arc::new(ListArray::new(
        Arc::new(Field::new_list_field(DataType::Utf8, true)),
        OffsetBuffer::new(rows.into()),
        Arc::new(keys),
        validity.finish(),
    )))
}

/// Jackson's CharTypes.charToHex indexes by the low byte of a UTF-16 unit.
fn hex_digit(unit: u16) -> Option<u16> {
    char::from(unit as u8).to_digit(16).map(|n| n as u16)
}

/// Decode the escapes already validated by `Reader::string`. An escaped
/// surrogate is one UTF-16 unit, so two adjacent escapes can form one key character.
fn unescape(raw: &str) -> impl Iterator<Item = u16> + '_ {
    let mut units = raw.encode_utf16();
    std::iter::from_fn(move || {
        let unit = units.next()?;
        if unit != u16::from(b'\\') {
            return Some(unit);
        }
        Some(match units.next()? as u8 {
            b'u' => {
                let mut n = 0;
                for _ in 0..4 {
                    n = (n << 4) | hex_digit(units.next()?)?;
                }
                n
            }
            b'b' => 8,
            b'f' => 12,
            b'n' => 10,
            b'r' => 13,
            b't' => 9,
            c => u16::from(c),
        })
    })
}

/// Spark skips nested values, but still validates their syntax and Jackson's
/// depth and number limits. A stack of closing delimiters avoids recursion.
struct Reader<'a>(&'a str);

impl<'a> Reader<'a> {
    const BUFFER_SIZE: usize = 4_000;

    fn space(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\r', '\n', '\t']);
    }

    fn eat(&mut self, c: char) -> bool {
        if let Some(tail) = self.0.strip_prefix(c) {
            self.0 = tail;
            true
        } else {
            false
        }
    }

    fn object(
        &mut self,
        stack: &mut [u8; 1000],
        mut key: impl FnMut(&'a str),
    ) -> Option<()> {
        // Jackson falls back to its slow number reader when a token crosses
        // a 4,000 UTF-16 unit input buffer. Locate only borderline tokens and
        // count each intervening substring at most once.
        let mut previous = self.0;
        let mut offset = 0;
        let mut buffer_position = |token: &'a str| {
            for c in previous[..previous.len() - token.len()].chars() {
                // InputStreamReader never splits a surrogate pair across reads.
                let width = c.len_utf16();
                if offset + width > Self::BUFFER_SIZE {
                    offset = 0;
                }
                offset += width;
            }
            previous = token;
            offset % Self::BUFFER_SIZE
        };
        self.space();
        self.0 = self.0.strip_prefix('{')?;
        let mut depth = 1;
        let mut first = true;
        loop {
            self.space();
            let end = char::from(stack[depth - 1]);
            if self.eat(end) {
                depth -= 1;
                if depth == 0 {
                    // Spark stops here even if more input follows.
                    return Some(());
                }
                first = false;
                continue;
            }
            if !first {
                self.0 = self.0.strip_prefix(',')?;
                self.space();
            }
            if end == '}' {
                let name = self.string()?;
                // Jackson limits field names in UTF-16 units. The source byte
                // count is an upper bound even when a name contains escapes.
                if name.len() > 50_000 && unescape(name).nth(50_000).is_some() {
                    return None;
                }
                if depth == 1 {
                    key(name);
                }
                self.space();
                self.0 = self.0.strip_prefix(':')?;
                self.space();
            }
            first = false;
            match self.0.as_bytes().first()? {
                b'[' | b'{' => {
                    *stack.get_mut(depth)? =
                        if self.0.starts_with('[') { b']' } else { b'}' };
                    depth += 1;
                    first = true;
                    self.0 = &self.0[1..];
                }
                quote @ (b'"' | b'\'') => {
                    // Jackson skips double-quoted values. For single quotes it
                    // decodes the string and checks its 20M UTF-16 unit limit
                    // only when a segment fills. Allow one final segment, whose
                    // actual length depends on the reader's previous inputs.
                    const MAX_TEXT: usize = 20_000_000 + 65_536;
                    let single = *quote == b'\'';
                    let value = self.string()?;
                    if single
                        && value.len() > MAX_TEXT
                        && unescape(value).nth(MAX_TEXT).is_some()
                    {
                        return None;
                    }
                }
                b't' => self.0 = self.0.strip_prefix("true")?,
                b'f' => self.0 = self.0.strip_prefix("false")?,
                b'n' => self.0 = self.0.strip_prefix("null")?,
                b'-' | b'0'..=b'9' => self.number(&mut buffer_position)?,
                _ => return None,
            }
        }
    }

    fn string(&mut self) -> Option<&'a str> {
        let quote = self.0.chars().next().filter(|c| matches!(c, '"' | '\''))?;
        self.0 = &self.0[1..];
        let start = self.0;
        loop {
            let i = self.0.find([quote, '\\'])?;
            self.0 = &self.0[i..];
            if self.eat(quote) {
                return Some(&start[..start.len() - self.0.len() - 1]);
            }
            self.0 = &self.0[1..];
            match self.0.as_bytes().first()? {
                b'"' | b'\'' | b'/' | b'\\' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    self.0 = &self.0[1..]
                }
                b'u' => {
                    let mut chars = self.0[1..].chars();
                    let mut remaining = 4;
                    while remaining > 0 {
                        let c = chars.next()?;
                        for &unit in c.encode_utf16(&mut [0; 2]).iter().take(remaining) {
                            hex_digit(unit)?;
                            remaining -= 1;
                        }
                    }
                    self.0 = chars.as_str();
                }
                _ => return None,
            }
        }
    }

    fn digits(&mut self) -> Option<usize> {
        let count = self
            .0
            .as_bytes()
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();
        self.0 = &self.0[count..];
        (count > 0).then_some(count)
    }

    fn number(&mut self, position: impl FnOnce(&'a str) -> usize) -> Option<()> {
        let token = self.0;
        self.eat('-');
        let zero = self.eat('0');
        let mut digits = if zero { 1 } else { self.digits()? };
        let fraction = self.eat('.');
        if fraction {
            digits += self.digits()?;
        }
        let exponent = self.eat('e') || self.eat('E');
        if exponent {
            if !self.eat('-') {
                self.eat('+');
            }
            digits += self.digits()?;
        }
        // ReaderBasedJsonParser._parseNumber2 counts a missing fraction or
        // exponent as -1. The slow path also handles a leading zero.
        if digits == 1001 && fraction != exponent {
            let len = token.len() - self.0.len();
            return (zero || position(token) + len >= Self::BUFFER_SIZE).then_some(());
        }
        (digits <= 1000).then_some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::compute::cast;

    #[test]
    fn escaped_keys_and_invalid_rows_across_string_layouts() -> Result<()> {
        let strings = StringArray::from(vec![
            Some("unused"),
            Some(
                r#"{"":0,"\uD800":1,"\uDC00":2,"\uD800\uDC00":3,"\"\\\/\b\f\n\r\t\'":4}"#,
            ),
            Some(r#"{"bad":1,"value":"\q"}"#),
            Some(r#"{"a":1,"\u12xy":2}"#),
            None,
            Some("{}"),
            Some("{'汉😀':'a\n\t','a\0b':false}"),
        ]);
        for layout in [DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View] {
            let array = cast(&strings, &layout)?.slice(1, 6);
            let result = json_object_keys_inner(&[array])?;
            let lists = result.as_list::<i32>();
            assert_eq!(lists.value_offsets(), &[0, 5, 5, 5, 5, 5, 7]);
            assert_eq!(lists.null_count(), 3);
            assert!(lists.is_valid(4));
            assert_eq!(
                lists.values().as_string::<i32>(),
                &StringArray::from(vec![
                    "",
                    "?",
                    "?",
                    "𐀀",
                    "\"\\/\u{8}\u{c}\n\r\t'",
                    "汉😀",
                    "a\0b"
                ])
            );
        }
        Ok(())
    }

    #[test]
    fn malformed_row_releases_discarded_key_buffers() -> Result<()> {
        let malformed = format!("{{{}", r#""field":1,"#.repeat(4096));
        let result =
            object_keys([Some(malformed.as_str()), Some(r#"{"x":1}"#)].into_iter())?;
        let lists = result.as_list::<i32>();
        assert!(lists.is_null(0));
        assert_eq!(lists.value_offsets(), &[0, 0, 1]);
        let keys = lists.values().as_string::<i32>();
        assert_eq!(keys.value(0), "x");
        // The one remaining key needs one byte and two i32 offsets. Either
        // discarded buffer alone would retain at least 16 KiB.
        let retained = keys.get_buffer_memory_size();
        assert!(retained < 1024, "retained {retained} bytes");
        Ok(())
    }

    #[test]
    fn number_length_limit() -> Result<()> {
        let digits = "8".repeat(1000);
        let docs = ["", "-", "0.", "0e", "1.", "1e", "0.1e", "9"]
            .map(|prefix| format!(r#"{{"n":{prefix}{digits}}}"#));
        let result = object_keys(docs.iter().map(|doc| Some(doc.as_str())))?;
        for row in 0..docs.len() {
            assert_eq!(result.is_valid(row), row < 4, "row {row}");
        }
        // The delimiter is the last character in the first input buffer,
        // then the first character in the second one.
        let at_boundary = format!(r#"{}{{"x":1.{digits}}}"#, " ".repeat(2992));
        let next_buffer = format!(" {at_boundary}");
        let result = object_keys(
            [at_boundary.as_str(), next_buffer.as_str()]
                .into_iter()
                .map(Some),
        )?;
        assert!(result.is_null(0));
        assert!(result.is_valid(1));
        Ok(())
    }

    #[test]
    fn field_name_limit_counts_decoded_utf16_units() -> Result<()> {
        let prefix = "😀".repeat(24_999);
        let at_limit = format!(r#"{{"{prefix}\u0061b":0}}"#);
        let above_limit = format!(r#"{{"outer":{{"{prefix}\u0061bc":0}}}}"#);
        let result = object_keys(
            [at_limit.as_str(), above_limit.as_str()]
                .into_iter()
                .map(Some),
        )?;
        assert!(result.is_valid(0));
        assert!(result.is_null(1));
        Ok(())
    }
}
