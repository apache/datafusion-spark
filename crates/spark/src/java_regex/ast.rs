// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! A parsed Java pattern, and its translation to an equivalent fancy-regex pattern.
//!
//! The translation spells out everything that differs between the two dialects, so the
//! fancy-regex pattern doesn't depend on its flags or on how it reads a construct. Each
//! character class becomes an explicit list of ranges, and the Java assertions become
//! lookarounds.

use std::fmt::Write;
use std::sync::LazyLock;

use crate::java_regex::charset::{CharSet, NEVER};
use crate::java_regex::tables;

/// Repeats whose translation would be larger than this, counting characters and class
/// ranges, run on fancy-regex's backtracking VM, which counts repetitions, instead of the
/// regex crate, which expands them up to a size limit.
const MAX_DELEGATED_SIZE: usize = 10_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Node {
    Empty,
    Char(char),
    /// A set of characters. An empty set never matches.
    Class(CharSet),
    Concat(Vec<Node>),
    Alt(Vec<Node>),
    /// A capturing group. Groups are numbered in the order they open.
    Group(Box<Node>),
    Look(Look, Box<Node>),
    Atomic(Box<Node>),
    Repeat {
        node: Box<Node>,
        lo: usize,
        /// `usize::MAX` for no upper limit.
        hi: usize,
        greedy: bool,
    },
    /// `\R`, a line break: `\r\n` or one of the vertical whitespace characters.
    LineBreak,
    Backref {
        group: usize,
        case_insensitive: bool,
    },
    Assertion(Assertion),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Look {
    Ahead,
    AheadNeg,
    Behind,
    BehindNeg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Assertion {
    /// `\A`, and `^` without the `m` flag.
    StartText,
    /// `\z`.
    EndText,
    /// `\G`.
    PreviousMatchEnd,
    /// `^` with the `m` flag: at the start of the text, or after a line terminator, but not
    /// at the end of the text.
    StartLine { unix_lines: bool },
    /// `$` with the `m` flag: at the end of the text, or before a line terminator.
    EndLine { unix_lines: bool },
    /// `$` without the `m` flag, and `\Z`: at the end of the text, or before a line
    /// terminator that ends the text.
    EndTextOrFinalTerminator { unix_lines: bool },
    /// `\b`, or `\B` when negated. `unicode` is whether the `U` flag is set.
    WordBoundary { unicode: bool, negated: bool },
}

impl Node {
    /// Whether the node only ever matches the empty string.
    pub(crate) fn is_zero_width(&self) -> bool {
        match self {
            Node::Empty | Node::Assertion(_) | Node::Look(..) => true,
            Node::Concat(nodes) | Node::Alt(nodes) => {
                nodes.iter().all(Node::is_zero_width)
            }
            Node::Group(node) | Node::Atomic(node) => node.is_zero_width(),
            _ => false,
        }
    }

    /// Whether `f` holds for the node or any node inside it.
    pub(crate) fn any(&self, f: &impl Fn(&Node) -> bool) -> bool {
        f(self)
            || match self {
                Node::Concat(nodes) | Node::Alt(nodes) => nodes.iter().any(|n| n.any(f)),
                Node::Group(node)
                | Node::Atomic(node)
                | Node::Look(_, node)
                | Node::Repeat { node, .. } => node.any(f),
                _ => false,
            }
    }

    /// Whether the pattern has a `\b` or `\B`.
    pub(crate) fn has_word_boundary(&self) -> bool {
        self.any(&|n| matches!(n, Node::Assertion(Assertion::WordBoundary { .. })))
    }

    /// How many bytes longer the full translation is than the simple one, see
    /// [`Translation::simple`], which writes `\b` and `\B` as they are.
    pub(crate) fn word_boundary_growth(&self) -> usize {
        match self {
            Node::Assertion(Assertion::WordBoundary { unicode, negated }) => {
                WordBoundary::translation(*unicode, *negated).len() - 2
            }
            Node::Concat(nodes) | Node::Alt(nodes) => {
                nodes.iter().map(Node::word_boundary_growth).sum()
            }
            Node::Group(node)
            | Node::Atomic(node)
            | Node::Look(_, node)
            | Node::Repeat { node, .. } => node.word_boundary_growth(),
            _ => 0,
        }
    }

    /// Whether the pattern has a `\G`.
    pub(crate) fn has_previous_match_end(&self) -> bool {
        self.any(&|n| matches!(n, Node::Assertion(Assertion::PreviousMatchEnd)))
    }

    /// Roughly how large the regex crate's program for the node would be.
    fn size(&self) -> usize {
        match self {
            Node::Class(set) => set.range_count().max(1),
            Node::Concat(nodes) | Node::Alt(nodes) => {
                nodes.iter().map(Node::size).fold(0, usize::saturating_add)
            }
            Node::Group(node) | Node::Atomic(node) | Node::Look(_, node) => node.size(),
            Node::LineBreak => 3,
            Node::Repeat { node, lo, hi, .. } => {
                let count = if *hi == usize::MAX { *lo } else { *hi };
                count.max(1).saturating_mul(node.size())
            }
            _ => 1,
        }
    }

    /// The most characters the node can match, counting an unbounded repeat as its minimum.
    pub(crate) fn max_len(&self) -> usize {
        match self {
            Node::Char(_) | Node::Class(_) => 1,
            Node::LineBreak => 2,
            Node::Concat(nodes) => nodes
                .iter()
                .map(Node::max_len)
                .fold(0, usize::saturating_add),
            Node::Alt(nodes) => nodes.iter().map(Node::max_len).max().unwrap_or(0),
            Node::Group(node) | Node::Atomic(node) => node.max_len(),
            Node::Repeat { node, lo, hi, .. } => {
                let count = if *hi == usize::MAX { *lo } else { *hi };
                count.saturating_mul(node.max_len())
            }
            Node::Empty | Node::Look(..) | Node::Assertion(_) | Node::Backref { .. } => 0,
        }
    }

    fn can_match_empty(&self) -> bool {
        match self {
            Node::Char(_) | Node::Class(_) | Node::LineBreak => false,
            Node::Concat(nodes) => nodes.iter().all(Node::can_match_empty),
            Node::Alt(nodes) => nodes.iter().any(Node::can_match_empty),
            Node::Group(node) | Node::Atomic(node) => node.can_match_empty(),
            Node::Repeat { node, lo, .. } => *lo == 0 || node.can_match_empty(),
            // A backreference matches empty when the group captured the empty string.
            Node::Empty | Node::Look(..) | Node::Assertion(_) | Node::Backref { .. } => {
                true
            }
        }
    }

    pub(crate) fn has_group(&self) -> bool {
        self.any(&|n| matches!(n, Node::Group(_)))
    }

    /// Writes the node as a fancy-regex pattern with the default flags.
    pub(crate) fn translate(&self, out: &mut String, opts: Translation) {
        match self {
            Node::Empty => out.push_str("(?:)"),
            Node::Char(c) => push_char(out, *c),
            Node::Class(set) => match set.single() {
                Some(c) => push_char(out, c),
                None => out.push_str(&set.to_class()),
            },
            Node::Concat(nodes) => {
                for node in nodes {
                    node.translate(out, opts);
                }
            }
            Node::Alt(nodes) => {
                out.push_str("(?:");
                for (i, node) in nodes.iter().enumerate() {
                    if i > 0 {
                        out.push('|');
                    }
                    node.translate(out, opts);
                }
                out.push(')');
            }
            Node::Group(node) => {
                out.push('(');
                node.translate(out, opts);
                out.push(')');
            }
            Node::Look(look, node) => {
                out.push_str(match look {
                    Look::Ahead => "(?=",
                    Look::AheadNeg => "(?!",
                    Look::Behind => "(?<=",
                    Look::BehindNeg => "(?<!",
                });
                node.translate(out, opts);
                out.push(')');
            }
            Node::Atomic(node) => {
                out.push_str("(?>");
                node.translate(out, opts);
                out.push(')');
            }
            Node::Repeat {
                node,
                lo,
                hi,
                greedy,
                ..
            } => {
                out.push_str("(?:");
                node.translate(out, opts);
                // An empty lookahead changes nothing, but makes fancy-regex run the repeat on
                // its VM instead of the regex crate. That is needed for large repeats, and
                // for a loop whose body can match empty and captures: Java ends such a loop
                // with an iteration that matches empty, and keeps what it captured, which
                // the regex crate never does.
                let empty_iteration =
                    *hi == usize::MAX && node.can_match_empty() && node.has_group();
                if empty_iteration || self.size() > MAX_DELEGATED_SIZE {
                    out.push_str("(?=)");
                }
                out.push(')');
                match (*lo, *hi) {
                    (lo, usize::MAX) => write!(out, "{{{lo},}}").unwrap(),
                    (lo, hi) if lo == hi => write!(out, "{{{lo}}}").unwrap(),
                    (lo, hi) => write!(out, "{{{lo},{hi}}}").unwrap(),
                }
                if !greedy {
                    out.push('?');
                }
            }
            Node::LineBreak => {
                out.push_str(r"(?:\r\n|[\n\x0B\x0C\r\x{85}\x{2028}\x{2029}])")
            }
            Node::Backref {
                group,
                case_insensitive,
            } => {
                if *case_insensitive {
                    write!(out, "(?i:\\k<{group}>)").unwrap();
                } else {
                    write!(out, "\\k<{group}>").unwrap();
                }
            }
            Node::Assertion(assertion) => assertion.translate(out, opts),
        }
    }
}

/// Writes a literal character, escaping anything that isn't an ASCII letter or digit.
fn push_char(out: &mut String, c: char) {
    if c.is_ascii_alphanumeric() {
        out.push(c);
    } else {
        write!(out, "\\x{{{:X}}}", c as u32).unwrap();
    }
}

/// How to translate a pattern.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Translation {
    /// The pattern only has to work on text where Java's `\b` is fancy-regex's, see
    /// [`word_boundary_is_simple`].
    pub(crate) simple: bool,
    /// The pattern is for a search after an empty match. That search starts one character
    /// after the match, so `\G`, which Java keeps at the end of the previous match, can't
    /// match.
    pub(crate) after_empty: bool,
}

const LINE_TERMINATOR: &str = r"[\n\r\x{85}\x{2028}\x{2029}]";
/// Not between the `\r` and `\n` of a `\r\n`, which Java treats as one line terminator.
const NOT_IN_CRLF: &str = r"(?!(?<=\r)\n)";

impl Assertion {
    fn translate(&self, out: &mut String, opts: Translation) {
        let t = LINE_TERMINATOR;
        match *self {
            Assertion::StartText => out.push_str(r"\A"),
            Assertion::EndText => out.push_str(r"\z"),
            Assertion::PreviousMatchEnd if opts.after_empty => out.push_str(NEVER),
            Assertion::PreviousMatchEnd => out.push_str(r"\G"),
            // never at the end of the text, even when it is empty
            Assertion::StartLine { unix_lines: true } => {
                out.push_str(r"(?!\z)(?:\A|(?<=\n))")
            }
            Assertion::StartLine { unix_lines: false } => {
                write!(out, r"(?!\z)(?:\A|(?<={t}){NOT_IN_CRLF})").unwrap()
            }
            // The regex crate's `$` in CRLF mode, `(?Rm:$)`, is at the end of the text or
            // before `\r` or `\n`, but not between `\r` and `\n`. A single lookahead at the
            // end of a pattern is run by the regex crate.
            Assertion::EndLine { unix_lines: true } => out.push_str(r"(?=\n|\z)"),
            Assertion::EndLine { unix_lines: false } => {
                out.push_str(r"(?=(?Rm:$)|[\x{85}\x{2028}\x{2029}])")
            }
            Assertion::EndTextOrFinalTerminator { unix_lines: true } => {
                out.push_str(r"(?=\n?\z)")
            }
            Assertion::EndTextOrFinalTerminator { unix_lines: false } => {
                out.push_str(r"(?=(?:\r\n|[\r\x{85}\x{2028}\x{2029}]|(?Rm:$)\n)?\z)")
            }
            Assertion::WordBoundary { negated, .. } if opts.simple => {
                out.push_str(if negated { r"\B" } else { r"\b" })
            }
            Assertion::WordBoundary { unicode, negated } => {
                out.push_str(WordBoundary::translation(unicode, negated))
            }
        }
    }
}

struct WordBoundary {
    boundary: String,
    not_boundary: String,
}

impl WordBoundary {
    /// The translation of `\b`, or `\B` when negated, with or without the `U` flag.
    fn translation(unicode: bool, negated: bool) -> &'static str {
        let words = if unicode {
            &*UNICODE_WORD_BOUNDARY
        } else {
            &*WORD_BOUNDARY
        };
        if negated {
            &words.not_boundary
        } else {
            &words.boundary
        }
    }

    /// Word boundaries from lookarounds that test whether the characters before and after
    /// the position are word characters.
    fn new(before: &str, not_before: &str, after: &str, not_after: &str) -> Self {
        WordBoundary {
            boundary: format!("(?:{before}{not_after}|{not_before}{after})"),
            not_boundary: format!("(?:{before}{after}|{not_before}{not_after})"),
        }
    }
}

/// `\b` with the `U` flag, where a word character doesn't depend on its neighbors.
static UNICODE_WORD_BOUNDARY: LazyLock<WordBoundary> = LazyLock::new(|| {
    let word = CharSet::from_table(tables::UNICODE_WORD_BOUNDARY).to_class();
    WordBoundary::new(
        &format!("(?<={word})"),
        &format!("(?<!{word})"),
        &format!("(?={word})"),
        &format!("(?!{word})"),
    )
});

// JDK 17's `\b` without the `U` flag. A character is a word character if it is a letter, a
// digit or `_`. A non-spacing mark (Mn) instead takes on the status of the character before
// it, skipping other marks, but only a letter or digit counts there. Java looks back in
// UTF-16 code units, so a mark after a supplementary character sees a surrogate, as does a
// supplementary mark that is looked at from its right, and neither is a word character
// then. tests/java_regex/oracle/Tables.java checks this model against the JVM.
static WORD_BOUNDARY: LazyLock<WordBoundary> = LazyLock::new(|| {
    let marks = CharSet::from_table(tables::NON_SPACING_MARK);
    let mut bmp = CharSet::from_range(0, 0xFFFF);
    let mut base = CharSet::from_table(tables::LETTER_OR_DIGIT);
    base.add_char('_');
    let mut not_marks = marks.clone();
    not_marks.negate();
    base.intersect(&not_marks);
    let mut letter_or_digit_bmp = CharSet::from_table(tables::LETTER_OR_DIGIT);
    letter_or_digit_bmp.intersect(&bmp);
    bmp.intersect(&marks);
    let (base, ld, mark, mark_bmp) = (
        base.to_class(),
        letter_or_digit_bmp.to_class(),
        marks.to_class(),
        bmp.to_class(),
    );
    // The character before the position, seen from its right. The variable-length
    // lookbehind for a mark only runs after a mark.
    let before = format!("(?:(?<={base})|(?<={mark_bmp})(?<={ld}{mark_bmp}+))");
    let not_before = format!("(?<!{base})(?:(?<!{mark_bmp})|(?<!{ld}{mark_bmp}+))");
    // the character after the position, seen from its left
    let after = format!("(?:(?={base})|(?={mark})(?<={ld}{mark_bmp}*))");
    let not_after = format!("(?!{base})(?:(?!{mark})|(?<!{ld}{mark_bmp}*))");
    WordBoundary::new(&before, &not_before, &after, &not_after)
});

/// Whether Java's `\b`, with or without the `U` flag, finds the same boundaries in `text` as
/// fancy-regex's `\b`, which uses the regex crate's Unicode `\w`. That holds when every
/// character is a word character for all three or for none, and there are no non-spacing
/// marks, whose status in Java depends on the character before them. Most text qualifies,
/// such as all ASCII, and Latin, Greek or CJK text without combining marks.
pub(crate) fn word_boundary_is_simple(text: &str) -> bool {
    static SIMPLE: LazyLock<CharSet> = LazyLock::new(|| {
        let mut java = CharSet::from_table(tables::LETTER_OR_DIGIT);
        java.add_char('_');
        let unicode = CharSet::from_table(tables::UNICODE_WORD_BOUNDARY);
        let regex = regex_crate_word();
        // the characters where all three agree
        let mut all = java.clone();
        all.intersect(&unicode);
        all.intersect(&regex);
        let mut none = java;
        none.union(&unicode);
        none.union(&regex);
        none.negate();
        all.union(&none);
        let mut not_marks = CharSet::from_table(tables::NON_SPACING_MARK);
        not_marks.negate();
        all.intersect(&not_marks);
        all
    });
    text.is_ascii() || text.chars().all(|c| c.is_ascii() || SIMPLE.contains(c))
}

/// The regex crate's Unicode `\w`.
fn regex_crate_word() -> CharSet {
    use regex_syntax::hir::{Class, HirKind};
    let hir = regex_syntax::parse(r"\w").expect("\\w is valid");
    let HirKind::Class(Class::Unicode(class)) = hir.kind() else {
        unreachable!("\\w is a Unicode class");
    };
    let ranges: Vec<(u32, u32)> = class
        .iter()
        .map(|r| (r.start() as u32, r.end() as u32))
        .collect();
    CharSet::from_table(&ranges)
}
