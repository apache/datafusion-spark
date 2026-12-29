// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Reads and writes JSON as the Jackson library does with the options that Spark's JSON
//! functions use (`SharedFactory`).
//!
//! `serde_json` does not fit those functions. It rejects strings in single quotes and unescaped
//! control characters, which Spark accepts, and it prints numbers and escapes differently.

use crate::function::float_utils::java_float_text;
use std::borrow::Cow;
use std::fmt::Write;

/// Jackson's `StreamReadConstraints.DEFAULT_MAX_DEPTH`
const MAX_DEPTH: usize = 1000;
/// Jackson's `StreamReadConstraints.DEFAULT_MAX_NUM_LEN`
const MAX_NUMBER_DIGITS: usize = 1000;
/// Jackson's `StreamReadConstraints.DEFAULT_MAX_NAME_LEN`, in UTF-16 units
const MAX_NAME_LENGTH: usize = 50_000;

/// The JSON is malformed or exceeds one of Jackson's limits. Spark's functions return NULL.
#[derive(Debug)]
pub(crate) struct Malformed;

type Result<T> = std::result::Result<T, Malformed>;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Token<'a> {
    StartObject,
    EndObject,
    StartArray,
    EndArray,
    Field(Text<'a>),
    String(Text<'a>),
    Integer(&'a str),
    Float(&'a str),
    True,
    False,
    Null,
}

/// The contents of a string, with its escapes as they were written. The escapes are valid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Text<'a> {
    raw: &'a str,
    has_escapes: bool,
}

impl<'a> Text<'a> {
    /// The string's UTF-16 units. An escape can be half of a surrogate pair.
    fn units(&self) -> impl Iterator<Item = u16> + 'a {
        let mut units = self.raw.encode_utf16();
        std::iter::from_fn(move || {
            let unit = units.next()?;
            if unit != u16::from(b'\\') {
                return Some(unit);
            }
            let escape = units.next()?;
            Some(match u8::try_from(escape).ok()? {
                b'b' => 0x08,
                b'f' => 0x0c,
                b'n' => 0x0a,
                b'r' => 0x0d,
                b't' => 0x09,
                b'u' => (0..4).try_fold(0, |unit, _| {
                    let digit =
                        char::from(u8::try_from(units.next()?).ok()?).to_digit(16)?;
                    Some(unit << 4 | digit as u16)
                })?,
                _ => escape,
            })
        })
    }

    /// The string, or an error if it has half of a surrogate pair, which UTF-8 cannot encode.
    pub(crate) fn decode(&self) -> Result<Cow<'a, str>> {
        if !self.has_escapes {
            return Ok(Cow::Borrowed(self.raw));
        }
        char::decode_utf16(self.units())
            .collect::<std::result::Result<String, _>>()
            .map(Cow::Owned)
            .map_err(|_| Malformed)
    }

    /// Whether this is the string `other`.
    pub(crate) fn is(&self, other: &str) -> bool {
        if self.has_escapes {
            self.units().eq(other.encode_utf16())
        } else {
            self.raw == other
        }
    }
}

/// A streaming parser, as Jackson's `JsonParser`. It reads no further than it is asked to, so
/// nothing after the outermost value is looked at.
pub(crate) struct Parser<'a> {
    rest: &'a str,
    token: Option<Token<'a>>,
    /// The objects and arrays that the parser is in, by the character that ends them.
    open: Vec<char>,
    /// Whether the next value or field is the first of its object or array.
    first: bool,
}

impl<'a> Parser<'a> {
    pub(crate) fn new(json: &'a str) -> Self {
        Self {
            rest: json,
            token: None,
            open: vec![],
            first: true,
        }
    }

    /// The token that [`Self::next`] returned last.
    pub(crate) fn token(&self) -> Option<Token<'a>> {
        self.token
    }

    /// Moves to the next token. The end of the input is an error.
    pub(crate) fn next(&mut self) -> Result<Token<'a>> {
        let token = self.read()?;
        self.token = Some(token);
        Ok(token)
    }

    /// Moves to the end of the object or array that starts at the current token, if one does.
    pub(crate) fn skip_children(&mut self) -> Result<()> {
        if matches!(self.token, Some(Token::StartObject | Token::StartArray)) {
            let depth = self.open.len();
            while self.open.len() >= depth {
                self.next()?;
            }
        }
        Ok(())
    }

    fn skip_whitespace(&mut self) {
        self.rest = self.rest.trim_start_matches([' ', '\t', '\n', '\r']);
    }

    fn eat(&mut self, c: char) -> bool {
        match self.rest.strip_prefix(c) {
            Some(rest) => {
                self.rest = rest;
                true
            }
            None => false,
        }
    }

    fn expect(&mut self, c: char) -> Result<()> {
        self.eat(c).then_some(()).ok_or(Malformed)
    }

    fn read(&mut self) -> Result<Token<'a>> {
        self.skip_whitespace();
        if matches!(self.token, Some(Token::Field(_))) {
            return self.value();
        }
        let Some(&end) = self.open.last() else {
            return self.value();
        };
        if self.eat(end) {
            self.open.pop();
            self.first = false;
            return Ok(if end == '}' {
                Token::EndObject
            } else {
                Token::EndArray
            });
        }
        if !self.first {
            self.expect(',')?;
            self.skip_whitespace();
        }
        self.first = false;
        if end == ']' {
            return self.value();
        }
        let quote = self.quote().ok_or(Malformed)?;
        let name = self.string(quote)?;
        if name.raw.len() > MAX_NAME_LENGTH && name.units().nth(MAX_NAME_LENGTH).is_some()
        {
            return Err(Malformed);
        }
        self.skip_whitespace();
        self.expect(':')?;
        Ok(Token::Field(name))
    }

    fn value(&mut self) -> Result<Token<'a>> {
        if let Some(quote) = self.quote() {
            return Ok(Token::String(self.string(quote)?));
        }
        match self.rest.as_bytes().first() {
            Some(b'{') => self.start('}', Token::StartObject),
            Some(b'[') => self.start(']', Token::StartArray),
            Some(b't') => self.literal("true", Token::True),
            Some(b'f') => self.literal("false", Token::False),
            Some(b'n') => self.literal("null", Token::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(Malformed),
        }
    }

    fn start(&mut self, end: char, token: Token<'a>) -> Result<Token<'a>> {
        if self.open.len() == MAX_DEPTH {
            return Err(Malformed);
        }
        self.rest = &self.rest[1..];
        self.open.push(end);
        self.first = true;
        Ok(token)
    }

    fn literal(&mut self, text: &str, token: Token<'a>) -> Result<Token<'a>> {
        self.rest = self.rest.strip_prefix(text).ok_or(Malformed)?;
        match self.rest.chars().next() {
            Some(c) if c.is_alphanumeric() || c == '_' => Err(Malformed),
            _ => Ok(token),
        }
    }

    fn number(&mut self) -> Result<Token<'a>> {
        let start = self.rest;
        self.eat('-');
        let starts_with_zero = self.eat('0');
        let mut digits = if starts_with_zero { 1 } else { self.digits()? };
        let has_fraction = self.eat('.');
        if has_fraction {
            digits += self.digits()?;
        }
        let has_exponent = self.eat('e') || self.eat('E');
        if has_exponent {
            if !self.eat('-') {
                self.eat('+');
            }
            digits += self.digits()?;
        }
        // Inside an object or array, whatever follows is checked with the next token.
        let at_end =
            self.rest.is_empty() || self.rest.starts_with([' ', '\t', '\n', '\r']);
        // Jackson has a second way to read a number, for one that starts with 0 or reaches the end
        // of its input buffer. That counts one digit too few if the number has a fraction or an
        // exponent, but not both.
        let uncounted = usize::from(
            (starts_with_zero || self.rest.is_empty()) && has_fraction != has_exponent,
        );
        if digits - uncounted > MAX_NUMBER_DIGITS || (self.open.is_empty() && !at_end) {
            return Err(Malformed);
        }
        let text = &start[..start.len() - self.rest.len()];
        Ok(if has_fraction || has_exponent {
            Token::Float(text)
        } else {
            Token::Integer(text)
        })
    }

    /// Skips at least one digit, and returns how many there were.
    fn digits(&mut self) -> Result<usize> {
        let rest = self.rest.trim_start_matches(|c: char| c.is_ascii_digit());
        let count = self.rest.len() - rest.len();
        self.rest = rest;
        if count > 0 { Ok(count) } else { Err(Malformed) }
    }

    /// The quote that a string starts with here, if one does.
    fn quote(&self) -> Option<char> {
        self.rest.chars().next().filter(|c| matches!(c, '"' | '\''))
    }

    fn string(&mut self, quote: char) -> Result<Text<'a>> {
        let text = &self.rest[1..];
        let bytes = text.as_bytes();
        let mut has_escapes = false;
        let mut i = 0;
        loop {
            i += bytes[i..]
                .iter()
                .position(|&b| b == quote as u8 || b == b'\\')
                .ok_or(Malformed)?;
            if bytes[i] != b'\\' {
                self.rest = &text[i + 1..];
                return Ok(Text {
                    raw: &text[..i],
                    has_escapes,
                });
            }
            has_escapes = true;
            match bytes.get(i + 1) {
                Some(b'"' | b'\'' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => {
                    i += 2
                }
                Some(b'u')
                    if bytes
                        .get(i + 2..i + 6)
                        .is_some_and(|hex| hex.iter().all(u8::is_ascii_hexdigit)) =>
                {
                    i += 6
                }
                _ => return Err(Malformed),
            }
        }
    }
}

/// Writes JSON, as Jackson's `JsonGenerator`.
pub(crate) struct Generator {
    out: String,
    /// Jackson's UTF-8 generator writes a character outside the Basic Multilingual Plane as
    /// two escapes, and its text generator writes it as it is.
    escape_surrogates: bool,
    /// For the top level, and each object or array that is open, how many values or fields have
    /// been written to it.
    open: Vec<(Context, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Context {
    Root,
    Object,
    Array,
}

impl Generator {
    /// The generator that writes to a stream of bytes.
    pub(crate) fn utf8() -> Self {
        Self {
            out: String::new(),
            escape_surrogates: true,
            open: vec![(Context::Root, 0)],
        }
    }

    /// The generator that writes to a string.
    pub(crate) fn text() -> Self {
        Self {
            escape_surrogates: false,
            ..Self::utf8()
        }
    }

    pub(crate) fn finish(self) -> String {
        self.out
    }

    /// Writes text as it is, which Jackson does not count as a value.
    pub(crate) fn write_raw(&mut self, text: &str) {
        self.out.push_str(text);
    }

    /// Writes text as it is, as a value.
    pub(crate) fn write_raw_value(&mut self, text: &str) {
        self.before_value();
        self.out.push_str(text);
    }

    pub(crate) fn start_array(&mut self) {
        self.before_value();
        self.out.push('[');
        self.open.push((Context::Array, 0));
    }

    pub(crate) fn end_array(&mut self) {
        self.open.pop();
        self.out.push(']');
    }

    /// Copies the parser's current value, and moves the parser to the end of it.
    pub(crate) fn copy(&mut self, parser: &mut Parser) -> Result<()> {
        let mut depth = 0;
        let mut token = parser.token().ok_or(Malformed)?;
        loop {
            match token {
                Token::StartObject => {
                    self.before_value();
                    self.out.push('{');
                    self.open.push((Context::Object, 0));
                    depth += 1;
                }
                Token::StartArray => {
                    self.start_array();
                    depth += 1;
                }
                Token::EndObject => {
                    self.open.pop();
                    self.out.push('}');
                    depth -= 1;
                }
                Token::EndArray => {
                    self.end_array();
                    depth -= 1;
                }
                Token::Field(name) => {
                    let (_, count) = self.open.last_mut().expect("the top level is open");
                    *count += 1;
                    if *count > 1 {
                        self.out.push(',');
                    }
                    self.write_string(&name)?;
                    self.out.push(':');
                }
                Token::String(text) => {
                    self.before_value();
                    self.write_string(&text)?;
                }
                // Jackson reads it as an `int`, which has no negative zero.
                Token::Integer("-0") => self.write_raw_value("0"),
                Token::Integer(text) => self.write_raw_value(text),
                Token::Float(text) => {
                    let value: f64 = text.parse().map_err(|_| Malformed)?;
                    if value.is_infinite() {
                        let sign = if value < 0.0 { "-" } else { "" };
                        self.write_raw_value(&format!("\"{sign}Infinity\""));
                    } else {
                        self.write_raw_value(&java_float_text(value));
                    }
                }
                Token::True => self.write_raw_value("true"),
                Token::False => self.write_raw_value("false"),
                Token::Null => self.write_raw_value("null"),
            }
            if depth == 0 {
                return Ok(());
            }
            token = parser.next()?;
        }
    }

    /// Writes what separates a value from the one before it.
    fn before_value(&mut self) {
        let (context, count) = self.open.last_mut().expect("the top level is open");
        let separator = match context {
            Context::Root => " ",
            Context::Array => ",",
            // The comma comes before the field's name.
            Context::Object => return,
        };
        *count += 1;
        if *count > 1 {
            self.out.push_str(separator);
        }
    }

    fn write_string(&mut self, text: &Text) -> Result<()> {
        self.out.push('"');
        if text.has_escapes {
            for c in char::decode_utf16(text.units()) {
                match c {
                    Ok(c) => self.write_char(c),
                    Err(e) if self.escape_surrogates => {
                        self.write_escape(e.unpaired_surrogate())
                    }
                    Err(_) => return Err(Malformed),
                }
            }
        } else {
            for c in text.raw.chars() {
                self.write_char(c);
            }
        }
        self.out.push('"');
        Ok(())
    }

    fn write_char(&mut self, c: char) {
        match c {
            '"' => self.out.push_str("\\\""),
            '\\' => self.out.push_str("\\\\"),
            '\u{8}' => self.out.push_str("\\b"),
            '\u{c}' => self.out.push_str("\\f"),
            '\n' => self.out.push_str("\\n"),
            '\r' => self.out.push_str("\\r"),
            '\t' => self.out.push_str("\\t"),
            c if c < ' ' => self.write_escape(c as u16),
            c if c > '\u{ffff}' && self.escape_surrogates => {
                for unit in c.encode_utf16(&mut [0; 2]) {
                    self.write_escape(*unit);
                }
            }
            c => self.out.push(c),
        }
    }

    fn write_escape(&mut self, unit: u16) {
        write!(self.out, "\\u{unit:04X}").expect("writing to a String does not fail");
    }
}
