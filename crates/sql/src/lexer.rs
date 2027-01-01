// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Splits Spark SQL into tokens that borrow from the input.
//!
//! Keywords and operators are not enums: a token is a kind and a slice of the
//! source, and the parser matches keywords by their text. A
//! [`ParserExtension`] can therefore add keywords without touching this module,
//! and new operators through [`ParserExtension::lex_token`].
//!
//! The rules follow Spark's `SqlBaseLexer.g4`:
//!
//! * `'...'` and `"..."` are strings in which a backslash starts an escape.
//!   `r'...'` and `r"..."` are raw strings.
//! * `` `...` `` is a quoted identifier, in which a doubled backtick is a
//!   backtick.
//! * A number may end in a type suffix: `10Y`, `10S`, `10L`, `1.5F`, `1.5D`,
//!   `1.5BD`. A run of letters, digits and underscores that is not a number,
//!   such as `1st`, is an identifier.
//! * `--` comments run to the end of the line, and `/* */` comments nest.
//!   `/*+ ... */` is a hint, returned as a [`TokenKind::Hint`] token.

use std::sync::Arc;

use crate::ast::Span;
use crate::parser::{ParseError, ParserExtension};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    /// An unquoted word: a keyword or an identifier.
    Word,
    /// A backtick-quoted identifier.
    QuotedIdent,
    /// A string literal, including raw strings. The text includes the
    /// quotes and any `r` prefix.
    String,
    /// A number, including any type suffix.
    Number,
    /// `X'...'`
    HexString,
    /// `/*+ ... */`
    Hint,
    /// `?`
    Placeholder,
    /// An operator or punctuation.
    Op,
    Eof,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token<'a> {
    pub kind: TokenKind,
    /// The token's source text, including any quotes.
    pub text: &'a str,
    pub span: Span,
}

impl Token<'_> {
    /// True if this is the unquoted word `word`, in any case.
    pub fn is_word(&self, word: &str) -> bool {
        self.kind == TokenKind::Word && self.text.eq_ignore_ascii_case(word)
    }

    /// True if this is the operator or punctuation `op`.
    pub fn is_op(&self, op: &str) -> bool {
        self.kind == TokenKind::Op && self.text == op
    }

    /// True if this token is an identifier: a word or a quoted identifier.
    pub fn is_name(&self) -> bool {
        matches!(self.kind, TokenKind::Word | TokenKind::QuotedIdent)
    }
}

/// The kind and byte length of a token at the start of the input, as
/// returned by [`ParserExtension::lex_token`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lexeme {
    pub kind: TokenKind,
    pub len: usize,
}

pub type LexResult = Result<Lexeme, &'static str>;

/// Tokenizes `sql` with the core lexer. The result ends with an
/// [`TokenKind::Eof`] token.
pub fn tokenize(sql: &str) -> Result<Vec<Token<'_>>, ParseError> {
    tokenize_with(sql, &[])
}

/// Tokenizes `sql`, giving each extension a chance to read a token before
/// the core lexer does.
pub fn tokenize_with<'a>(
    sql: &'a str,
    extensions: &[Arc<dyn ParserExtension>],
) -> Result<Vec<Token<'a>>, ParseError> {
    if u32::try_from(sql.len()).is_err() {
        return Err(ParseError::new(
            "input is larger than 4GiB",
            Span::new(0, 0),
        ));
    }

    let mut tokens = Vec::with_capacity(sql.len() / 4 + 1);
    let mut pos = 0;
    loop {
        let rest = &sql[pos..];
        let trimmed = rest.trim_ascii_start();
        pos += rest.len() - trimmed.len();
        if trimmed.is_empty() {
            break;
        }

        if let Some(comment) = comment(trimmed) {
            pos += comment.map_err(|message| lex_error(message, pos))?;
            continue;
        }

        let lexeme = extensions
            .iter()
            .find_map(|ext| ext.lex_token(trimmed))
            .unwrap_or_else(|| lex_core(trimmed))
            .map_err(|message| lex_error(message, pos))?;
        let text = trimmed
            .get(..lexeme.len)
            .filter(|text| !text.is_empty())
            .ok_or_else(|| {
                lex_error("extension produced an invalid token length", pos)
            })?;
        let end = pos + lexeme.len;
        tokens.push(Token {
            kind: lexeme.kind,
            text,
            span: span(pos, end),
        });
        pos = end;
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        text: "",
        span: span(pos, pos),
    });
    Ok(tokens)
}

fn span(start: usize, end: usize) -> Span {
    // `tokenize_with` has checked that all offsets fit in a u32.
    Span::new(start as u32, end as u32)
}

fn lex_error(message: &str, pos: usize) -> ParseError {
    ParseError::new(message, span(pos, pos + 1))
}

/// Lexes one token of Spark SQL. `rest` must not be empty.
pub fn lex_core(rest: &str) -> LexResult {
    let bytes = rest.as_bytes();
    match bytes[0] {
        b'\'' | b'"' => quoted_with_backslash(rest, TokenKind::String),
        b'`' => quoted(rest, TokenKind::QuotedIdent),
        b'r' | b'R' if matches!(bytes.get(1), Some(b'\'' | b'"')) => {
            quoted(&rest[1..], TokenKind::String).map(|l| Lexeme {
                kind: TokenKind::String,
                len: l.len + 1,
            })
        }
        b'x' | b'X' if bytes.get(1) == Some(&b'\'') => {
            quoted(&rest[1..], TokenKind::HexString).map(|l| Lexeme {
                kind: TokenKind::HexString,
                len: l.len + 1,
            })
        }
        b'0'..=b'9' => Ok(number_or_word(bytes)),
        b'.' if bytes.get(1).is_some_and(u8::is_ascii_digit) => Ok(number_or_word(bytes)),
        b'?' => Ok(Lexeme {
            kind: TokenKind::Placeholder,
            len: 1,
        }),
        b'/' if rest.starts_with("/*+") => block_comment(rest).map(|len| Lexeme {
            kind: TokenKind::Hint,
            len,
        }),
        b if is_word_byte(b) => Ok(word(bytes)),
        _ => operator(bytes),
    }
}

/// True for bytes that can appear in an unquoted identifier.
pub fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || !b.is_ascii()
}

fn word(bytes: &[u8]) -> Lexeme {
    let len = bytes
        .iter()
        .position(|&b| !is_word_byte(b))
        .unwrap_or(bytes.len());
    Lexeme {
        kind: TokenKind::Word,
        len,
    }
}

/// Text quoted by its first byte, in which a doubled quote is a quote.
pub fn quoted(rest: &str, kind: TokenKind) -> LexResult {
    let bytes = rest.as_bytes();
    let quote = bytes[0];
    let mut i = 1;
    while i < bytes.len() {
        if bytes[i] == quote {
            if kind == TokenKind::QuotedIdent && bytes.get(i + 1) == Some(&quote) {
                i += 2;
                continue;
            }
            return Ok(Lexeme { kind, len: i + 1 });
        }
        i += 1;
    }
    Err("unterminated quoted text")
}

/// Text quoted by its first byte, in which a backslash escapes the next
/// character.
pub fn quoted_with_backslash(rest: &str, kind: TokenKind) -> LexResult {
    let bytes = rest.as_bytes();
    let quote = bytes[0];
    let mut i = 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b if b == quote => return Ok(Lexeme { kind, len: i + 1 }),
            _ => i += 1,
        }
    }
    Err("unterminated string literal")
}

/// Lexes a number with an optional exponent and type suffix. If the run of
/// word characters starting here is not a number, as in `1st`, it is a word.
fn number_or_word(bytes: &[u8]) -> Lexeme {
    let digits = |from: usize| {
        bytes[from.min(bytes.len())..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count()
    };
    let mut len = digits(0);
    let mut fractional = false;
    if bytes.get(len) == Some(&b'.') {
        // `1.` and `1.5` are decimals, but in `1.a` the point is not part of
        // the number.
        let after = bytes.get(len + 1).copied();
        let exponent_follows =
            matches!(after, Some(b'e' | b'E')) && exponent_len(bytes, len + 1).is_some();
        if after.is_none_or(|b| !is_word_byte(b) || b.is_ascii_digit())
            || exponent_follows
        {
            fractional = true;
            len += 1 + digits(len + 1);
        }
    }
    if len == 0 {
        // Only a point: not a number.
        return Lexeme {
            kind: TokenKind::Op,
            len: 1,
        };
    }
    let mut exponent = false;
    if let Some(n) = exponent_len(bytes, len) {
        exponent = true;
        len += n;
    }
    let suffix = suffix_len(&bytes[len..], fractional || exponent);
    let end = len + suffix;
    if bytes.get(end).is_some_and(|&b| is_word_byte(b)) {
        if !fractional && bytes[0] != b'.' {
            // A name that starts with digits, such as `1st` or `10years`.
            return word(bytes);
        }
        // `1.5x`: let the parser report the stray word.
        return Lexeme {
            kind: TokenKind::Number,
            len,
        };
    }
    Lexeme {
        kind: TokenKind::Number,
        len: end,
    }
}

/// The length of an exponent such as `e5` or `E-3` at `at`, if there is one.
fn exponent_len(bytes: &[u8], at: usize) -> Option<usize> {
    if !matches!(bytes.get(at), Some(b'e' | b'E')) {
        return None;
    }
    let sign = usize::from(matches!(bytes.get(at + 1), Some(b'+' | b'-')));
    let digits = bytes
        .get(at + 1 + sign..)?
        .iter()
        .take_while(|b| b.is_ascii_digit())
        .count();
    (digits > 0).then_some(1 + sign + digits)
}

/// The length of the type suffix at the start of `rest`. Integral suffixes
/// are only allowed after an integer.
fn suffix_len(rest: &[u8], fractional: bool) -> usize {
    match rest {
        [b'b' | b'B', b'd' | b'D', ..] => 2,
        [b'f' | b'F' | b'd' | b'D', ..] => 1,
        [b'l' | b'L' | b's' | b'S' | b'y' | b'Y', ..] if !fractional => 1,
        _ => 0,
    }
}

fn operator(bytes: &[u8]) -> LexResult {
    let len = match bytes {
        [b'<', b'=', b'>', ..] => 3,
        [b'<', b'=' | b'>' | b'<', ..]
        | [b'>', b'=', ..]
        | [b'!', b'=', ..]
        | [b'=', b'=' | b'>', ..]
        | [b'|', b'|' | b'>', ..]
        | [b'-', b'>', ..]
        | [b':', b':', ..] => 2,
        // `>>` and `>>>` are read as single `>` tokens, so that
        // `ARRAY<ARRAY<INT>>` closes one bracket at a time. The parser joins
        // adjacent `>` tokens into shift operators.
        [
            b'=' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/' | b'%' | b'(' | b')' | b'['
            | b']' | b'{' | b'}' | b',' | b';' | b'.' | b'|' | b'&' | b'^' | b'~' | b'!'
            | b':',
            ..,
        ] => 1,
        _ => return Err("unexpected character"),
    };
    Ok(Lexeme {
        kind: TokenKind::Op,
        len,
    })
}

/// The length of the comment at the start of `rest`, if there is one. A hint
/// is not a comment.
fn comment(rest: &str) -> Option<Result<usize, &'static str>> {
    match rest.as_bytes() {
        [b'-', b'-', ..] => Some(Ok(line_comment(rest))),
        [b'/', b'*', b'+', ..] => None,
        [b'/', b'*', ..] => Some(block_comment(rest)),
        _ => None,
    }
}

/// The length of the `--` comment at the start of `rest`. As in Spark, it ends
/// at a carriage return or a line feed, and a backslash before a line feed
/// continues it on the next line.
fn line_comment(rest: &str) -> usize {
    let bytes = rest.as_bytes();
    let mut i = 2;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if bytes.get(i + 1) == Some(&b'\n') => i += 2,
            b'\r' | b'\n' => break,
            _ => i += 1,
        }
    }
    if bytes.get(i) == Some(&b'\r') {
        i += 1;
    }
    if bytes.get(i) == Some(&b'\n') {
        i += 1;
    }
    i
}

/// The length of the nested block comment at the start of `rest`.
pub fn block_comment(rest: &str) -> Result<usize, &'static str> {
    let bytes = rest.as_bytes();
    let mut depth = 1;
    let mut i = 2;
    while i + 1 < bytes.len() {
        match (bytes[i], bytes[i + 1]) {
            (b'*', b'/') => {
                depth -= 1;
                i += 2;
                if depth == 0 {
                    return Ok(i);
                }
            }
            (b'/', b'*') => {
                depth += 1;
                i += 2;
            }
            _ => i += 1,
        }
    }
    Err("unterminated block comment")
}

/// The value of a string literal token: quotes removed and, unless the
/// string is raw, escapes resolved as Spark's `unescapeSQLString` does.
pub fn string_value(text: &str) -> String {
    let bytes = text.as_bytes();
    if matches!(bytes[0], b'r' | b'R') {
        return text[2..text.len() - 1].to_string();
    }
    let body = &text[1..text.len() - 1];
    if !body.contains('\\') {
        return body.to_string();
    }
    unescape(body)
}

/// Spark builds the string from UTF-16 code units, so `\u` escapes of a
/// surrogate pair combine into one character. Java's UTF-8 encoder then turns
/// a lone surrogate into `?`, and so does this.
fn unescape(body: &str) -> String {
    let chars: Vec<char> = body.chars().collect();
    let hex_at = |start: usize, len: usize| -> Option<u32> {
        let digits = chars.get(start..start + len)?;
        digits.iter().all(char::is_ascii_hexdigit).then(|| {
            digits
                .iter()
                .fold(0, |n, c| n * 16 + c.to_digit(16).unwrap())
        })
    };
    let mut units: Vec<u16> = Vec::with_capacity(body.len());
    let push = |units: &mut Vec<u16>, c: char| {
        units.extend_from_slice(c.encode_utf16(&mut [0; 2]));
    };
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c != '\\' || i + 1 == chars.len() {
            push(&mut units, c);
            i += 1;
            continue;
        }
        i += 1;
        let next = chars[i];
        if let (Some(code), 'u') = (hex_at(i + 1, 4), next) {
            units.push(code as u16);
            i += 5;
        } else if let (Some(code), 'U') = (hex_at(i + 1, 8), next) {
            // Spark does not check the range, and keeps the low 16 bits of
            // each unit as Java's `toChar` does.
            if code < 0x10000 {
                units.push(code as u16);
            } else {
                units.push(((code - 0x10000) / 0x400 + 0xD800) as u16);
                units.push(((code - 0x10000) % 0x400 + 0xDC00) as u16);
            }
            i += 9;
        } else if let [
            first @ ('0' | '1'),
            second @ '0'..='7',
            third @ '0'..='7',
            ..,
        ] = chars[i..]
        {
            let digit = |c: char| c.to_digit(8).unwrap();
            units.push((digit(first) * 64 + digit(second) * 8 + digit(third)) as u16);
            i += 3;
        } else {
            match next {
                '0' => units.push(0),
                'b' => units.push(0x8),
                'n' => push(&mut units, '\n'),
                'r' => push(&mut units, '\r'),
                't' => push(&mut units, '\t'),
                'Z' => units.push(0x1A),
                // Kept, so that LIKE patterns can escape wildcards.
                '%' | '_' => {
                    push(&mut units, '\\');
                    push(&mut units, next);
                }
                other => push(&mut units, other),
            }
            i += 1;
        }
    }
    char::decode_utf16(units)
        .map(|c| c.unwrap_or('?'))
        .collect()
}

/// The name in a backtick-quoted identifier token.
pub fn quoted_ident_value(text: &str) -> String {
    text[1..text.len() - 1].replace("``", "`")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(sql: &str) -> Vec<(TokenKind, &str)> {
        tokenize(sql)
            .unwrap()
            .into_iter()
            .map(|t| (t.kind, t.text))
            .collect()
    }

    #[test]
    fn numbers_and_suffixes() {
        use TokenKind::*;
        assert_eq!(
            kinds("1 10Y 2s 3L 1.5 .5 1e3 1.5E-2 4.0F 5.0BD 6D 1st"),
            vec![
                (Number, "1"),
                (Number, "10Y"),
                (Number, "2s"),
                (Number, "3L"),
                (Number, "1.5"),
                (Number, ".5"),
                (Number, "1e3"),
                (Number, "1.5E-2"),
                (Number, "4.0F"),
                (Number, "5.0BD"),
                (Number, "6D"),
                (Word, "1st"),
                (Eof, ""),
            ]
        );
    }

    #[test]
    fn strings_and_identifiers() {
        use TokenKind::*;
        assert_eq!(
            kinds(r#"'a\'b' "c" r'\n' `x``y` X'0A'"#),
            vec![
                (String, r"'a\'b'"),
                (String, "\"c\""),
                (String, r"r'\n'"),
                (QuotedIdent, "`x``y`"),
                (HexString, "X'0A'"),
                (Eof, ""),
            ]
        );
        assert_eq!(string_value(r"'a\'b'"), "a'b");
        assert_eq!(string_value(r"r'\n'"), r"\n");
        assert_eq!(string_value(r"'A\101\t'"), "AA\t");
        // Escapes as Spark's `unescapeSQLString` reads them.
        assert_eq!(string_value(r"'\U0001F600'"), "\u{1F600}");
        assert_eq!(string_value(r"'\U00000041'"), "A");
        assert_eq!(string_value(r"'\uD83D\uDE00'"), "\u{1F600}");
        assert_eq!(string_value(r"'\uD83Dx'"), "?x");
        assert_eq!(string_value(r"'\u004'"), "u004");
        assert_eq!(string_value(r"'\200'"), "200");
        assert_eq!(string_value(r"'\177'"), "\u{7F}");
        assert_eq!(string_value(r"'\01x'"), "\x001x");
        assert_eq!(string_value(r"'\0'"), "\0");
        assert_eq!(string_value(r"'\%\_\q'"), r"\%\_q");
        assert_eq!(string_value(r"'a\'"), r"a\");
        assert_eq!(quoted_ident_value("`x``y`"), "x`y");
    }

    #[test]
    fn operators_comments_and_hints() {
        use TokenKind::*;
        assert_eq!(
            kinds("a<=>b /* x /* y */ */ >> -- c\n /*+ BROADCAST(t) */ ::"),
            vec![
                (Word, "a"),
                (Op, "<=>"),
                (Word, "b"),
                (Op, ">"),
                (Op, ">"),
                (Hint, "/*+ BROADCAST(t) */"),
                (Op, "::"),
                (Eof, ""),
            ]
        );
    }
}
