// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Parser for Java's regex syntax.
//!
//! The rules here were found by testing JDK 17's `java.util.regex` as a black box, see
//! `tests/java_regex`. No JDK source code was consulted, as its license is incompatible.

use std::collections::HashMap;

use crate::java_regex::Error;
use crate::java_regex::ast::{Assertion, Look, Node};
use crate::java_regex::charset::CharSet;
use crate::java_regex::{property, tables};

type Result<T> = std::result::Result<T, Error>;

/// How deeply groups and classes may nest.
const MAX_DEPTH: usize = 64;

const CASE_INSENSITIVE: u32 = 1;
const MULTILINE: u32 = 1 << 1;
const DOTALL: u32 = 1 << 2;
const UNICODE_CASE: u32 = 1 << 3;
const COMMENTS: u32 = 1 << 4;
const UNIX_LINES: u32 = 1 << 5;
const UNICODE_CHARACTER_CLASS: u32 = 1 << 6;

/// A parsed pattern.
pub(crate) struct Parsed {
    pub(crate) node: Node,
    /// The number of capturing groups.
    pub(crate) groups: usize,
    pub(crate) group_names: HashMap<String, usize>,
    /// How case-insensitive backreferences compare characters, if there are any.
    pub(crate) backref_case: Option<BackrefCase>,
}

/// The case-insensitive comparison for backreferences: ASCII only, or Unicode with the `u`
/// or `U` flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BackrefCase {
    Ascii,
    Unicode,
}

/// Parses `re` with Java's syntax.
pub(crate) fn parse(re: &str) -> Result<Parsed> {
    let mut p = Parser {
        re,
        flags: 0,
        groups: 0,
        group_names: HashMap::new(),
        backref_case: None,
    };
    let (ix, node) = p.parse_alt(0, 0)?;
    if ix < re.len() {
        // parse_alt only stops early at a `)`
        return Err(error(ix, "Unmatched closing ')'"));
    }
    let groups = p.groups;
    let mut node = node;
    resolve_backrefs(&mut node, groups);
    Ok(Parsed {
        node,
        groups,
        group_names: p.group_names,
        backref_case: p.backref_case,
    })
}

fn error(index: usize, description: &str) -> Error {
    Error::Syntax {
        description: description.to_string(),
        index,
    }
}

fn unsupported(feature: &str) -> Error {
    Error::Unsupported(feature.to_string())
}

/// A node that never matches.
fn never() -> Node {
    Node::Class(CharSet::new())
}

/// A backreference to a group that doesn't exist compiles in Java but never matches.
fn resolve_backrefs(node: &mut Node, groups: usize) {
    match node {
        Node::Backref { group, .. } if *group > groups => *node = never(),
        Node::Concat(nodes) | Node::Alt(nodes) => {
            for node in nodes {
                resolve_backrefs(node, groups);
            }
        }
        Node::Group(node)
        | Node::Look(_, node)
        | Node::Atomic(node)
        | Node::Repeat { node, .. } => resolve_backrefs(node, groups),
        _ => {}
    }
}

/// Whether Java can tell how long a lookbehind's body is at most. It can't with a
/// backreference, or an unbounded repeat of more than one character.
fn has_obvious_max_length(node: &Node) -> bool {
    match node {
        Node::Backref { .. } => false,
        Node::Repeat { node, hi, .. } => {
            (*hi != usize::MAX || node.is_single_char()) && has_obvious_max_length(node)
        }
        Node::Concat(nodes) | Node::Alt(nodes) => {
            nodes.iter().all(has_obvious_max_length)
        }
        Node::Group(node) | Node::Atomic(node) => has_obvious_max_length(node),
        // a lookahead inside matches nothing, so it doesn't add to the length
        _ => true,
    }
}

struct Parser<'a> {
    re: &'a str,
    flags: u32,
    /// Capturing groups opened so far.
    groups: usize,
    group_names: HashMap<String, usize>,
    backref_case: Option<BackrefCase>,
}

/// One item of a character class.
enum ClassItem {
    Char(char),
    Set(CharSet),
}

impl Parser<'_> {
    fn flag(&self, flag: u32) -> bool {
        self.flags & flag != 0
    }

    fn unicode_case(&self) -> bool {
        self.flag(UNICODE_CASE) || self.flag(UNICODE_CHARACTER_CLASS)
    }

    fn case_pairs(&self) -> &'static [(u32, u32)] {
        if self.unicode_case() {
            tables::CASEI_UNICODE
        } else {
            tables::CASEI_ASCII
        }
    }

    fn peek(&self, ix: usize) -> Option<char> {
        self.re[ix..].chars().next()
    }

    fn byte(&self, ix: usize) -> Option<u8> {
        self.re.as_bytes().get(ix).copied()
    }

    /// Skips whitespace and `#` comments when the `x` flag is set.
    fn skip_space(&self, mut ix: usize) -> usize {
        if !self.flag(COMMENTS) {
            return ix;
        }
        let bytes = self.re.as_bytes();
        while ix < bytes.len() {
            match bytes[ix] {
                b' ' | b'\t' | b'\n' | b'\x0B' | b'\x0C' | b'\r' => ix += 1,
                b'#' => {
                    while ix < bytes.len() && bytes[ix] != b'\n' && bytes[ix] != b'\r' {
                        ix += 1;
                    }
                }
                _ => break,
            }
        }
        ix
    }

    /// Adds the case variants of the characters in `set`, if matching is case-insensitive.
    fn fold_case(&self, set: &mut CharSet) {
        if self.flag(CASE_INSENSITIVE) {
            set.add_case_variants(self.case_pairs());
        }
    }

    fn literal(&self, c: char) -> Node {
        if self.flag(CASE_INSENSITIVE) {
            let mut set = CharSet::from_char(c);
            self.fold_case(&mut set);
            Node::Class(set)
        } else {
            Node::Char(c)
        }
    }

    /// The text quoted by a `\Q` at `ix`, which runs to the next `\E` or the end of the
    /// pattern, and the position after it.
    fn quoted(&self, ix: usize) -> (usize, &str) {
        let start = ix + 2;
        match self.re[start..].find("\\E") {
            Some(len) => (start + len + 2, &self.re[start..start + len]),
            None => (self.re.len(), &self.re[start..]),
        }
    }

    fn parse_alt(&mut self, ix: usize, depth: usize) -> Result<(usize, Node)> {
        let (mut ix, first) = self.parse_seq(ix, depth)?;
        if self.byte(ix) != Some(b'|') {
            return Ok((ix, first));
        }
        let mut branches = vec![first];
        while self.byte(ix) == Some(b'|') {
            let (next, branch) = self.parse_seq(ix + 1, depth)?;
            branches.push(branch);
            ix = next;
        }
        Ok((ix, Node::Alt(branches)))
    }

    fn parse_seq(&mut self, mut ix: usize, depth: usize) -> Result<(usize, Node)> {
        let mut children = Vec::new();
        loop {
            ix = self.skip_space(ix);
            match self.byte(ix) {
                None | Some(b'|') | Some(b')') => break,
                _ => {}
            }
            if self.re[ix..].starts_with("\\Q") {
                // Java treats `\Q...\E` like the quoted characters written out, so a
                // quantifier applies to the last one, or to what came before an empty quote.
                let (next, text) = self.quoted(ix);
                children.extend(text.chars().map(|c| self.literal(c)));
                ix = next;
                match children.pop() {
                    Some(last) => {
                        let (next, last) = self.parse_quantifier(ix, last)?;
                        ix = next;
                        children.push(last);
                    }
                    None => self.no_quantifier(ix)?,
                }
                continue;
            }
            let (next, piece) = match self.parse_atom(ix, depth)? {
                (next, Some(atom)) => self.parse_quantifier(next, atom)?,
                (next, None) => {
                    self.no_quantifier(next)?;
                    (next, Node::Empty)
                }
            };
            ix = next;
            match piece {
                Node::Empty => {}
                Node::Concat(parts) => children.extend(parts),
                piece => children.push(piece),
            }
        }
        Ok((
            ix,
            match children.len() {
                0 => Node::Empty,
                1 => children.pop().unwrap(),
                _ => Node::Concat(children),
            },
        ))
    }

    /// Fails if a quantifier follows something that can't be repeated, like `(?i)`.
    fn no_quantifier(&self, ix: usize) -> Result<()> {
        let ix = self.skip_space(ix);
        match self.byte(ix) {
            Some(c @ (b'?' | b'*' | b'+')) => Err(error(
                ix,
                &format!("Dangling meta character '{}'", char::from(c)),
            )),
            Some(b'{') => Err(error(ix, "Illegal repetition")),
            _ => Ok(()),
        }
    }

    fn parse_quantifier(&mut self, ix: usize, atom: Node) -> Result<(usize, Node)> {
        let ix = self.skip_space(ix);
        let (ix, lo, hi) = match self.byte(ix) {
            Some(b'?') => (ix + 1, 0, 1),
            Some(b'*') => (ix + 1, 0, usize::MAX),
            Some(b'+') => (ix + 1, 1, usize::MAX),
            Some(b'{') => self.parse_braces(ix)?,
            _ => return Ok((ix, atom)),
        };
        let ix = self.skip_space(ix);
        let (mut ix, greedy, possessive) = match self.byte(ix) {
            Some(b'?') => (ix + 1, false, false),
            Some(b'+') => (ix + 1, true, true),
            _ => (ix, true, false),
        };
        // Java parses a counted repeat right after a quantifier, and then ignores it.
        while self.byte(self.skip_space(ix)) == Some(b'{') {
            ix = self.parse_braces(self.skip_space(ix))?.0;
        }
        self.no_quantifier(ix)?;
        let node = if atom.is_zero_width() {
            // A zero-width expression matches the same however often it is repeated.
            match (atom, lo) {
                (Node::Empty, _) => Node::Empty,
                (atom, 0) if greedy => Node::Alt(vec![atom, Node::Empty]),
                (atom, 0) => Node::Alt(vec![Node::Empty, atom]),
                (atom, _) => atom,
            }
        } else {
            Node::Repeat {
                node: Box::new(atom),
                lo,
                hi,
                greedy,
            }
        };
        let node = if possessive {
            Node::Atomic(Box::new(node))
        } else {
            node
        };
        Ok((ix, node))
    }

    /// Parses `{n}`, `{n,}` or `{n,m}` starting at the `{`.
    fn parse_braces(&self, start: usize) -> Result<(usize, usize, usize)> {
        // With the `x` flag Java skips spaces in the braces, except before the first number.
        let number = |ix: usize, skip_space: bool| -> Result<Option<(usize, usize)>> {
            let ix = if skip_space { self.skip_space(ix) } else { ix };
            let digits = self.re[ix..].bytes().take_while(u8::is_ascii_digit).count();
            if digits == 0 {
                return Ok(None);
            }
            match self.re[ix..ix + digits].parse::<u32>() {
                Ok(n) if n <= i32::MAX as u32 => Ok(Some((ix + digits, n as usize))),
                _ => Err(error(ix, "Illegal repetition range")),
            }
        };
        let Some((ix, lo)) = number(start + 1, false)? else {
            return Err(error(start, "Illegal repetition"));
        };
        let mut ix = self.skip_space(ix);
        let hi = match self.byte(ix) {
            Some(b'}') => lo,
            Some(b',') => match number(ix + 1, true)? {
                Some((next, hi)) => {
                    ix = next;
                    hi
                }
                None => {
                    ix += 1;
                    usize::MAX
                }
            },
            _ => return Err(error(ix, "Unclosed counted closure")),
        };
        if hi != lo {
            ix = self.skip_space(ix);
            if self.byte(ix) != Some(b'}') {
                return Err(error(ix, "Unclosed counted closure"));
            }
        }
        if hi < lo {
            return Err(error(start, "Illegal repetition range"));
        }
        Ok((ix + 1, lo, hi))
    }

    /// Parses one atom, or `None` for something that matches nothing and can't be
    /// repeated, like `(?i)`.
    fn parse_atom(&mut self, ix: usize, depth: usize) -> Result<(usize, Option<Node>)> {
        let c = self.peek(ix).unwrap();
        let next = ix + c.len_utf8();
        let (next, node) = match c {
            '(' => return self.parse_group(ix, depth),
            '[' => {
                let (next, set) = self.parse_class(ix, depth)?;
                (next, Node::Class(set))
            }
            '\\' => self.parse_escape(ix)?,
            '.' => {
                let mut set = if self.flag(DOTALL) {
                    CharSet::new()
                } else if self.flag(UNIX_LINES) {
                    CharSet::from_char('\n')
                } else {
                    CharSet::from_chars(['\n', '\r', '\u{85}', '\u{2028}', '\u{2029}'])
                };
                set.negate();
                (next, Node::Class(set))
            }
            '^' => (
                next,
                Node::Assertion(if self.flag(MULTILINE) {
                    Assertion::StartLine {
                        unix_lines: self.flag(UNIX_LINES),
                    }
                } else {
                    Assertion::StartText
                }),
            ),
            '$' => (
                next,
                Node::Assertion(if self.flag(MULTILINE) {
                    Assertion::EndLine {
                        unix_lines: self.flag(UNIX_LINES),
                    }
                } else {
                    Assertion::EndTextOrFinalTerminator {
                        unix_lines: self.flag(UNIX_LINES),
                    }
                }),
            ),
            '*' | '+' | '?' => {
                return Err(error(ix, &format!("Dangling meta character '{c}'")));
            }
            '{' => return Err(error(ix, "Illegal repetition")),
            c => (next, self.literal(c)),
        };
        Ok((next, Some(node)))
    }

    fn parse_group(&mut self, ix: usize, depth: usize) -> Result<(usize, Option<Node>)> {
        let depth = depth + 1;
        if depth >= MAX_DEPTH {
            return Err(error(ix, "Pattern is nested too deeply"));
        }
        let saved_flags = self.flags;
        let rest = &self.re[ix + 1..];
        enum Kind {
            Capture(Option<String>),
            NonCapture,
            Atomic,
            Look(Look),
        }
        let at = ix + 2;
        let (body, kind) = match rest.as_bytes() {
            [b'?', b':', ..] => (at + 1, Kind::NonCapture),
            [b'?', b'>', ..] => (at + 1, Kind::Atomic),
            [b'?', b'=', ..] => (at + 1, Kind::Look(Look::Ahead)),
            [b'?', b'!', ..] => (at + 1, Kind::Look(Look::AheadNeg)),
            [b'?', b'<', b'=', ..] => (at + 2, Kind::Look(Look::Behind)),
            [b'?', b'<', b'!', ..] => (at + 2, Kind::Look(Look::BehindNeg)),
            [b'?', b'<', ..] => {
                let (end, name) = self.parse_group_name(at + 1)?;
                (end, Kind::Capture(Some(name)))
            }
            [b'?', ..] => match self.parse_flags(at)? {
                // `(?flags)` changes the flags for the rest of the enclosing group
                (end, false) => return Ok((end, None)),
                (end, true) => (end, Kind::NonCapture),
            },
            _ => (ix + 1, Kind::Capture(None)),
        };

        if let Kind::Capture(ref name) = kind {
            self.groups += 1;
            if let Some(name) = name {
                if self.group_names.contains_key(name) {
                    return Err(error(
                        ix,
                        &format!("Named capturing group <{name}> is already defined"),
                    ));
                }
                self.group_names.insert(name.clone(), self.groups);
            }
        }
        let (end, child) = self.parse_alt(body, depth)?;
        if self.byte(end) != Some(b')') {
            return Err(error(end, "Unclosed group"));
        }
        if matches!(kind, Kind::Look(Look::Behind | Look::BehindNeg))
            && !has_obvious_max_length(&child)
        {
            return Err(error(
                ix,
                "Look-behind group does not have an obvious maximum length",
            ));
        }
        self.flags = saved_flags;
        let node = match kind {
            Kind::Capture(_) => Node::Group(Box::new(child)),
            Kind::NonCapture => child,
            Kind::Atomic => Node::Atomic(Box::new(child)),
            Kind::Look(look) => Node::Look(look, Box::new(child)),
        };
        Ok((end + 1, Some(node)))
    }

    /// Parses a group name after `(?<`, returning the position after the `>`.
    fn parse_group_name(&self, ix: usize) -> Result<(usize, String)> {
        let bytes = self.re.as_bytes();
        if !matches!(bytes.get(ix), Some(b) if b.is_ascii_alphabetic()) {
            return Err(error(
                ix,
                "capturing group name does not start with a Latin letter",
            ));
        }
        let len = bytes[ix..]
            .iter()
            .take_while(|b| b.is_ascii_alphanumeric())
            .count();
        if bytes.get(ix + len) != Some(&b'>') {
            return Err(error(
                ix + len,
                "named capturing group is missing trailing '>'",
            ));
        }
        Ok((ix + len + 1, self.re[ix..ix + len].to_string()))
    }

    /// Parses inline flags starting after `(?`. Returns the position after the closing `)` or
    /// `:`, and whether it was a `:`, which starts a group the flags apply to.
    fn parse_flags(&mut self, mut ix: usize) -> Result<(usize, bool)> {
        let mut negate = false;
        loop {
            let Some(c) = self.peek(ix) else {
                return Err(error(ix, "Unknown inline modifier"));
            };
            let flag = match c {
                'i' => CASE_INSENSITIVE,
                'm' => MULTILINE,
                's' => DOTALL,
                'u' => UNICODE_CASE,
                'x' => COMMENTS,
                'd' => UNIX_LINES,
                'U' => UNICODE_CHARACTER_CLASS,
                'c' => return Err(unsupported("the CANON_EQ flag (?c)")),
                '-' if !negate => {
                    negate = true;
                    ix += 1;
                    continue;
                }
                ')' => return Ok((ix + 1, false)),
                ':' => return Ok((ix + 1, true)),
                _ => return Err(error(ix, "Unknown inline modifier")),
            };
            if negate {
                self.flags &= !flag;
            } else {
                self.flags |= flag;
            }
            ix += 1;
        }
    }

    // --- escapes ---

    /// Parses an escape outside a character class, starting at the `\`.
    fn parse_escape(&mut self, ix: usize) -> Result<(usize, Node)> {
        let Some(c) = self.peek(ix + 1) else {
            return Err(error(ix, "Unexpected internal error"));
        };
        let after = ix + 1 + c.len_utf8();
        let assertion = |a| Ok((after, Node::Assertion(a)));
        // `\Q...\E` is handled by parse_seq
        debug_assert!(c != 'Q');
        match c {
            '1'..='9' => return self.parse_backref(ix + 1),
            'k' => return self.parse_named_backref(ix),
            'b' | 'B' => {
                // only exactly `\b{g}` is a grapheme cluster boundary, `\b{2}` is a repeat
                if c == 'b' && self.re[after..].starts_with("{g}") {
                    return Err(unsupported("grapheme cluster boundaries \\b{g}"));
                }
                return assertion(Assertion::WordBoundary {
                    unicode: self.flag(UNICODE_CHARACTER_CLASS),
                    negated: c == 'B',
                });
            }
            'A' => return assertion(Assertion::StartText),
            'z' => return assertion(Assertion::EndText),
            'Z' => {
                return assertion(Assertion::EndTextOrFinalTerminator {
                    unix_lines: self.flag(UNIX_LINES),
                });
            }
            'G' => return assertion(Assertion::PreviousMatchEnd),
            'R' => {
                let set = CharSet::from_chars([
                    '\n', '\u{B}', '\u{C}', '\r', '\u{85}', '\u{2028}', '\u{2029}',
                ]);
                let crlf = Node::Concat(vec![Node::Char('\r'), Node::Char('\n')]);
                return Ok((after, Node::Alt(vec![crlf, Node::Class(set)])));
            }
            'X' => return Err(unsupported("grapheme clusters \\X")),
            _ => {}
        }
        let (next, item) = self.parse_class_escape(ix)?;
        Ok((
            next,
            match item {
                ClassItem::Char(c) => self.literal(c),
                ClassItem::Set(set) => Node::Class(set),
            },
        ))
    }

    /// Parses `\` followed by digits as a backreference. Java reads as many digits as still
    /// name a group that has been opened, and always at least the first one.
    fn parse_backref(&mut self, ix: usize) -> Result<(usize, Node)> {
        let bytes = self.re.as_bytes();
        let mut group = usize::from(bytes[ix] - b'0');
        let mut end = ix + 1;
        while let Some(d) = bytes.get(end).filter(|b| b.is_ascii_digit()) {
            let longer = group * 10 + usize::from(d - b'0');
            if longer > self.groups {
                break;
            }
            group = longer;
            end += 1;
        }
        Ok((end, self.backref(group)?))
    }

    fn parse_named_backref(&mut self, ix: usize) -> Result<(usize, Node)> {
        let start = ix + 2;
        if self.byte(start) != Some(b'<') {
            return Err(error(
                start,
                "\\k is not followed by '<' for named capturing group",
            ));
        }
        let (end, name) = self.parse_group_name(start + 1)?;
        let Some(&group) = self.group_names.get(&name) else {
            return Err(error(
                ix,
                &format!("named capturing group <{name}> does not exist"),
            ));
        };
        Ok((end, self.backref(group)?))
    }

    fn backref(&mut self, group: usize) -> Result<Node> {
        let case_insensitive = self.flag(CASE_INSENSITIVE);
        if case_insensitive {
            let case = if self.unicode_case() {
                BackrefCase::Unicode
            } else {
                BackrefCase::Ascii
            };
            // fancy-regex compares case-insensitive backreferences the same way for the whole
            // pattern
            if self.backref_case.is_some_and(|c| c != case) {
                return Err(unsupported(
                    "case-insensitive backreferences with and without Unicode case",
                ));
            }
            self.backref_case = Some(case);
        }
        Ok(Node::Backref {
            group,
            case_insensitive,
        })
    }

    /// Parses an escape that stands for a character or a set of characters, starting at the
    /// `\`. These are the escapes that are valid inside a character class.
    fn parse_class_escape(&self, ix: usize) -> Result<(usize, ClassItem)> {
        let Some(c) = self.peek(ix + 1) else {
            return Err(error(ix, "Unexpected internal error"));
        };
        let after = ix + 1 + c.len_utf8();
        let ch = |c: char| Ok((after, ClassItem::Char(c)));
        let set = |table: &[(u32, u32)], negated: bool| {
            let mut set = CharSet::from_table(table);
            if negated {
                set.negate();
            }
            Ok((after, ClassItem::Set(set)))
        };
        let pick = |ascii, unicode| {
            if self.flag(UNICODE_CHARACTER_CLASS) {
                unicode
            } else {
                ascii
            }
        };
        match c {
            't' => ch('\t'),
            'n' => ch('\n'),
            'r' => ch('\r'),
            'f' => ch('\u{C}'),
            'a' => ch('\u{7}'),
            'e' => ch('\u{1B}'),
            '0' => self.parse_octal(ix),
            'x' => self.parse_hex(ix),
            'u' => self.parse_unicode_escape(ix),
            'c' => match self.peek(after) {
                Some(x) => Ok((
                    after + x.len_utf8(),
                    ClassItem::Char(char::from_u32(x as u32 ^ 0x40).unwrap_or(x)),
                )),
                None => Err(error(ix, "Illegal control escape sequence")),
            },
            'd' | 'D' => set(pick(tables::DIGIT, tables::UNICODE_DIGIT), c == 'D'),
            'w' | 'W' => set(pick(tables::WORD, tables::UNICODE_WORD), c == 'W'),
            's' | 'S' => set(pick(tables::SPACE, tables::UNICODE_SPACE), c == 'S'),
            'h' | 'H' => set(tables::HORIZONTAL_SPACE, c == 'H'),
            'v' | 'V' => set(tables::VERTICAL_SPACE, c == 'V'),
            'p' | 'P' => self.parse_property(ix, c == 'P'),
            'N' => Err(unsupported("named characters \\N{...}")),
            c if c.is_ascii_alphanumeric() => {
                Err(error(ix, "Illegal/unsupported escape sequence"))
            }
            c => ch(c),
        }
    }

    /// `\0n`, `\0nn` or `\0mnn` with octal digits, where `m` is at most 3.
    fn parse_octal(&self, ix: usize) -> Result<(usize, ClassItem)> {
        let start = ix + 2;
        let digits: Vec<u32> = self.re[start..]
            .bytes()
            .take(3)
            .take_while(|b| (b'0'..=b'7').contains(b))
            .map(|b| u32::from(b - b'0'))
            .collect();
        let n = match digits.as_slice() {
            [] => return Err(error(ix, "Illegal octal escape sequence")),
            [m, ..] if digits.len() == 3 && *m > 3 => 2,
            _ => digits.len(),
        };
        let value = digits[..n].iter().fold(0, |acc, d| acc * 8 + d);
        Ok((start + n, ClassItem::Char(char::from_u32(value).unwrap())))
    }

    /// `\xhh` or `\x{h...h}`.
    fn parse_hex(&self, ix: usize) -> Result<(usize, ClassItem)> {
        let start = ix + 2;
        let rest = &self.re[start..];
        let (end, value) = if let Some(body) = rest.strip_prefix('{') {
            let len = body.bytes().take_while(u8::is_ascii_hexdigit).count();
            if len == 0 || body.as_bytes().get(len) != Some(&b'}') {
                return Err(error(ix, "Unclosed hexadecimal escape sequence"));
            }
            match u32::from_str_radix(&body[..len], 16) {
                Ok(v) if v <= 0x10FFFF => (start + len + 2, v),
                _ => return Err(error(ix, "Hexadecimal codepoint is too big")),
            }
        } else {
            match rest.get(..2) {
                Some(h) if h.bytes().all(|b| b.is_ascii_hexdigit()) => {
                    (start + 2, u32::from_str_radix(h, 16).unwrap())
                }
                _ => return Err(error(ix, "Illegal hexadecimal escape sequence")),
            }
        };
        Ok((end, self.code_point(value)))
    }

    /// `\uhhhh`. Java combines a high surrogate escape followed by a low surrogate escape into
    /// one character.
    fn parse_unicode_escape(&self, ix: usize) -> Result<(usize, ClassItem)> {
        let four = |at: usize| -> Option<u32> {
            let h = self.re.get(at..at + 4)?;
            if h.bytes().all(|b| b.is_ascii_hexdigit()) {
                u32::from_str_radix(h, 16).ok()
            } else {
                None
            }
        };
        let Some(value) = four(ix + 2) else {
            return Err(error(ix, "Illegal Unicode escape sequence"));
        };
        let end = ix + 6;
        if (0xD800..0xDC00).contains(&value)
            && self.re[end..].starts_with("\\u")
            && let Some(low @ 0xDC00..=0xDFFF) = four(end + 2)
        {
            let c = 0x10000 + ((value - 0xD800) << 10) + (low - 0xDC00);
            return Ok((end + 6, self.code_point(c)));
        }
        Ok((end, self.code_point(value)))
    }

    /// A character given by its code point. A lone surrogate can't occur in UTF-8 text, so it
    /// becomes a set that never matches.
    fn code_point(&self, value: u32) -> ClassItem {
        match char::from_u32(value) {
            Some(c) => ClassItem::Char(c),
            None => ClassItem::Set(CharSet::new()),
        }
    }

    /// `\p{name}`, `\pL`, and their negations with `\P`.
    fn parse_property(&self, ix: usize, negated: bool) -> Result<(usize, ClassItem)> {
        let start = ix + 2;
        let (end, name) = match self.peek(start) {
            Some('{') => {
                let Some(len) = self.re[start + 1..].find('}') else {
                    return Err(error(ix, "Unclosed character family"));
                };
                if len == 0 {
                    return Err(error(ix, "Empty character family"));
                }
                (start + len + 2, &self.re[start + 1..start + 1 + len])
            }
            Some(c) => (start + c.len_utf8(), &self.re[start..start + c.len_utf8()]),
            None => return Err(error(ix, "Illegal character family")),
        };
        let Some(mut set) = property::lookup(name, self.flag(UNICODE_CHARACTER_CLASS))
        else {
            return Err(error(
                ix,
                &format!("Unknown character property name {{{name}}}"),
            ));
        };
        // Unlike `\w` and the other predefined classes, a property gets the case variants of
        // its characters, before it is negated.
        self.fold_case(&mut set);
        if negated {
            set.negate();
        }
        Ok((end, ClassItem::Set(set)))
    }

    // --- character classes ---

    /// Parses a character class starting at the `[`, returning the position after the `]`.
    fn parse_class(&self, ix: usize, depth: usize) -> Result<(usize, CharSet)> {
        let depth = depth + 1;
        if depth >= MAX_DEPTH {
            return Err(error(ix, "Pattern is nested too deeply"));
        }
        let mut ix = ix + 1;
        let negated = self.byte(ix) == Some(b'^');
        if negated {
            ix += 1;
        }
        let (ix, set) = self.parse_class_body(ix, depth, true)?;
        let mut set = set.unwrap_or_default();
        if negated {
            set.negate();
        }
        // parse_class_body stops at the closing `]`
        Ok((ix + 1, set))
    }

    /// Parses the items of a character class up to its closing `]`, and returns the position
    /// of the `]` with the set, or `None` if there were no items. `first` is whether this is the
    /// start of the class, where a `]` is a literal.
    ///
    /// `A&&B` is the intersection of `A` with everything after the `&&`, so `[a&&b&&c]` is
    /// `a ∩ (b ∩ c)`. A `&&` followed by `]` or `&` does nothing, so `[a&&&b]` is the union of
    /// `a`, `&` and `b`, unless nothing came before it either, which is an error.
    fn parse_class_body(
        &self,
        mut ix: usize,
        depth: usize,
        mut first: bool,
    ) -> Result<(usize, Option<CharSet>)> {
        let mut union: Option<CharSet> = None;
        loop {
            ix = self.skip_space(ix);
            let Some(c) = self.peek(ix) else {
                return Err(error(ix, "Unclosed character class"));
            };
            let set = match c {
                ']' if !first => return Ok((ix, union)),
                '[' => {
                    let (next, set) = self.parse_class(ix, depth)?;
                    ix = next;
                    set
                }
                '&' if self.re[ix..].starts_with("&&") => {
                    let after = self.skip_space(ix + 2);
                    if matches!(self.peek(after), Some(']' | '&')) {
                        if union.is_none() {
                            return Err(error(ix, "Bad class syntax"));
                        }
                        ix += 2;
                        first = false;
                        continue;
                    }
                    let (end, right) = self.parse_class_body(ix + 2, depth, false)?;
                    let set = match (union, right) {
                        (Some(mut left), Some(right)) => {
                            left.intersect(&right);
                            Some(left)
                        }
                        (left, None) => left,
                        (None, right) => right,
                    };
                    return Ok((end, set));
                }
                '\\' if self.re[ix..].starts_with("\\Q") => {
                    let (next, text) = self.quoted(ix);
                    ix = next;
                    let mut set = CharSet::from_chars(text.chars());
                    self.fold_case(&mut set);
                    set
                }
                '\\' => {
                    let (next, item) = self.parse_class_escape(ix)?;
                    ix = next;
                    match item {
                        ClassItem::Char(lo) => self.class_range(&mut ix, lo)?,
                        ClassItem::Set(set) => set,
                    }
                }
                c => {
                    ix += c.len_utf8();
                    self.class_range(&mut ix, c)?
                }
            };
            first = false;
            union.get_or_insert_with(CharSet::new).union(&set);
        }
    }

    /// The set for the character `lo` in a class, which may be the start of a range.
    fn class_range(&self, ix: &mut usize, lo: char) -> Result<CharSet> {
        let (next, hi) = self.parse_range_end(*ix, lo)?;
        *ix = next;
        let mut set = CharSet::from_range(lo as u32, hi as u32);
        self.fold_case(&mut set);
        Ok(set)
    }

    /// After a character `lo` in a class, parses `-hi` if it is there.
    fn parse_range_end(&self, ix: usize, lo: char) -> Result<(usize, char)> {
        let dash = self.skip_space(ix);
        if self.byte(dash) != Some(b'-') {
            return Ok((ix, lo));
        }
        let at = self.skip_space(dash + 1);
        let hi = match self.peek(at) {
            None | Some(']') | Some('[') => return Ok((ix, lo)),
            Some('\\') => match self.parse_class_escape(at)? {
                (next, ClassItem::Char(hi)) => (next, hi),
                (_, ClassItem::Set(_)) => {
                    return Err(error(at, "Illegal character range"));
                }
            },
            Some('&') if self.re[at..].starts_with("&&") => return Ok((ix, lo)),
            Some(hi) => (at + hi.len_utf8(), hi),
        };
        if hi.1 < lo {
            return Err(error(at, "Illegal character range"));
        }
        Ok(hi)
    }
}
