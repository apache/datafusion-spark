// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Regular expressions with the syntax and behavior of Java's `java.util.regex` on JDK 17,
//! which Apache Spark uses for `rlike`, `regexp_replace`, `split` and the other regex
//! functions.
//!
//! The module is public only so that the tests and benchmarks in this repository can use it.
//! It is not part of the supported API, and may change in any release.
//!
//! A [`JavaRegex`] parses the pattern with Java's rules, and translates it into an
//! equivalent pattern for [fancy-regex], which runs it. The translation spells out where
//! Java differs from the regex crate's dialect:
//!
//! - Java's syntax, such as `\Q...\E`, octal escapes like `\0101`, `[a-z&&[^aeiou]]`,
//!   possessive quantifiers, `\p{InGreek}` and the inline flags `(?idmsuxU)`.
//! - Java's line terminators (`\n`, `\r`, `\r\n`, U+0085, U+2028 and U+2029) for `.`, `^`,
//!   `$` and `\Z`, and `$` matching before a final line terminator.
//! - `\w`, `\d`, `\s` and the POSIX classes like `\p{Alpha}` match only ASCII unless the `U`
//!   flag is set, and `(?i)` only folds ASCII unless the `u` or `U` flag is set.
//! - JDK 17's `\b`, which differs from both `\w` and the Unicode definition.
//! - Character properties and classes as defined by JDK 17, which uses Unicode 13.
//!
//! The rules were found by testing JDK 17 as a black box, not from its source code, and
//! `tests/java_regex.rs` compares this module with the JVM on a corpus of patterns.
//!
//! ```
//! use datafusion_spark::java_regex::JavaRegex;
//!
//! let re = JavaRegex::new(r"(?i)\QA.B\E\d+$").unwrap();
//! assert!(re.is_match("xa.b12\n").unwrap());
//! assert!(!re.is_match("xa.b١٢").unwrap()); // \d is ASCII-only
//! ```
//!
//! # Differences from Java
//!
//! - Positions are byte offsets into UTF-8 text, where Java uses UTF-16 code units. Java
//!   can also stop in the middle of a surrogate pair, after an empty match or in a
//!   lookbehind next to a supplementary character, which has no UTF-8 equivalent.
//! - `\X`, `\b{g}`, `\N{...}` and the `CANON_EQ` flag `(?c)` are not supported, and give
//!   [`Error::Unsupported`].
//! - Matching gives up with [`Error::Engine`] after fancy-regex's backtracking limit, where
//!   Java keeps going. A pattern with `\b` finishes compiling the first time it is used on
//!   text with combining marks or other unusual characters, and can return [`Error::Engine`]
//!   then.
//! - A few JDK quirks are not reproduced. Java keeps the groups set in an atomic group or a
//!   possessive repeat after backtracking past it, and never matches some alternatives with
//!   an unbounded repeat in a lookbehind. `tests/java_regex.rs` lists them all.
//!
//! [fancy-regex]: https://docs.rs/fancy-regex

mod ast;
mod charset;
mod parse;
mod property;
#[rustfmt::skip]
mod tables;

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, LazyLock, OnceLock};

use parse::BackrefCase;

/// An error from compiling a pattern, or from running it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Java rejects the pattern. `description` follows Java's description of the error where
    /// it is known, and `index` is the byte offset in the pattern.
    Syntax { description: String, index: usize },
    /// Java accepts the pattern, but it uses a feature that isn't supported here.
    Unsupported(String),
    /// The regex engine failed, for example because matching needed too much backtracking.
    Engine(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Syntax { description, index } => {
                write!(f, "{description} near index {index}")
            }
            Error::Unsupported(feature) => write!(f, "{feature} is not supported"),
            Error::Engine(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for Error {}

fn engine_error(e: fancy_regex::Error) -> Error {
    Error::Engine(e.to_string())
}

/// A compiled regular expression with Java's syntax and behavior.
///
/// Cloning is cheap, as clones share the compiled pattern.
#[derive(Clone)]
pub struct JavaRegex {
    inner: Arc<Inner>,
}

struct Inner {
    pattern: String,
    groups: usize,
    group_names: HashMap<String, usize>,
    backref_fold: Option<fn(char) -> char>,
    /// The translated pattern, for any text.
    translated: String,
    /// The compiled `translated`. A pattern with `\b` compiles it on first use, as Java's
    /// `\b` translates to large lookarounds.
    regex: OnceLock<Result<fancy_regex::Regex, Error>>,
    /// For a pattern with `\b`, a cheaper version for most text, see
    /// [`ast::word_boundary_is_simple`].
    simple: Option<fancy_regex::Regex>,
}

impl fmt::Debug for JavaRegex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JavaRegex")
            .field("pattern", &self.inner.pattern)
            .field("translated", &self.inner.translated)
            .finish()
    }
}

impl JavaRegex {
    /// Compiles a pattern the way `java.util.regex.Pattern.compile(pattern)` does.
    pub fn new(pattern: &str) -> Result<Self, Error> {
        let parsed = parse::parse(pattern)?;
        let backref_fold = parsed.backref_case.map(|case| match case {
            BackrefCase::Ascii => ascii_fold as fn(char) -> char,
            BackrefCase::Unicode => unicode_fold,
        });
        let translate = |simple| {
            let mut out = String::new();
            parsed.node.translate(&mut out, simple);
            out
        };
        let translated = translate(false);
        let regex = OnceLock::new();
        let simple = if parsed.node.has_word_boundary() {
            Some(compile(&translate(true), backref_fold)?)
        } else {
            let _ = regex.set(Ok(compile(&translated, backref_fold)?));
            None
        };
        Ok(JavaRegex {
            inner: Arc::new(Inner {
                pattern: pattern.to_string(),
                groups: parsed.groups,
                group_names: parsed.group_names,
                backref_fold,
                translated,
                regex,
                simple,
            }),
        })
    }

    /// The pattern this was compiled from.
    pub fn as_str(&self) -> &str {
        &self.inner.pattern
    }

    /// The number of capturing groups, like `Matcher.groupCount()`.
    pub fn group_count(&self) -> usize {
        self.inner.groups
    }

    /// The number of the group with the given name.
    pub fn group_index(&self, name: &str) -> Option<usize> {
        self.inner.group_names.get(name).copied()
    }

    /// Whether the pattern matches anywhere in `text`, like `Matcher.find()`.
    pub fn is_match(&self, text: &str) -> Result<bool, Error> {
        self.regex_for(text)?.is_match(text).map_err(engine_error)
    }

    /// The span of the first match at or after byte offset `start`, like
    /// `Matcher.find(start)`. This is cheaper than [`captures_at`](Self::captures_at) when
    /// the groups aren't needed.
    ///
    /// `start` must be at most `text.len()` and on a character boundary.
    pub fn find_at(
        &self,
        text: &str,
        start: usize,
    ) -> Result<Option<Range<usize>>, Error> {
        find_at(self.regex_for(text)?, text, start)
    }

    /// The first match at or after byte offset `start`, like `Matcher.find(start)`. The text
    /// before `start` is still seen by lookbehinds and `\b`, and `\G` matches at `start`.
    ///
    /// `start` must be at most `text.len()` and on a character boundary.
    pub fn captures_at(
        &self,
        text: &str,
        start: usize,
    ) -> Result<Option<Captures>, Error> {
        captures_at(self.regex_for(text)?, self.inner.groups, text, start)
    }

    /// The spans of successive matches in `text`, like repeated calls to `Matcher.find()`.
    /// Each search starts where the previous match ended, or one character later after an
    /// empty match.
    pub fn find_iter<'r, 't>(&'r self, text: &'t str) -> FindIter<'r, 't> {
        FindIter(Searches::new(self, text))
    }

    /// The successive matches in `text`, like [`find_iter`](Self::find_iter) but with the
    /// groups.
    pub fn captures_iter<'r, 't>(&'r self, text: &'t str) -> CapturesIter<'r, 't> {
        CapturesIter(Searches::new(self, text))
    }

    /// The compiled pattern to search `text` with.
    fn regex_for(&self, text: &str) -> Result<&fancy_regex::Regex, Error> {
        let inner = &*self.inner;
        match &inner.simple {
            Some(simple) if ast::word_boundary_is_simple(text) => Ok(simple),
            _ => inner
                .regex
                .get_or_init(|| compile(&inner.translated, inner.backref_fold))
                .as_ref()
                .map_err(Clone::clone),
        }
    }
}

fn compile(
    pattern: &str,
    backref_fold: Option<fn(char) -> char>,
) -> Result<fancy_regex::Regex, Error> {
    fancy_regex::RegexBuilder::new(pattern)
        .backref_fold(backref_fold)
        .build()
        .map_err(engine_error)
}

fn find_at(
    regex: &fancy_regex::Regex,
    text: &str,
    start: usize,
) -> Result<Option<Range<usize>>, Error> {
    let found = regex.find_from_pos(text, start).map_err(engine_error)?;
    Ok(found.map(|m| m.range()))
}

fn captures_at(
    regex: &fancy_regex::Regex,
    groups: usize,
    text: &str,
    start: usize,
) -> Result<Option<Captures>, Error> {
    let Some(captures) = regex.captures_from_pos(text, start).map_err(engine_error)?
    else {
        return Ok(None);
    };
    Ok(Some(Captures {
        spans: (0..=groups)
            .map(|i| captures.get(i).map(|m| m.range()))
            .collect(),
    }))
}

/// The spans of a match and its groups, as byte offsets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Captures {
    spans: Vec<Option<Range<usize>>>,
}

impl Captures {
    /// The span of group `i`, where group 0 is the whole match, or `None` if the group didn't
    /// take part in the match.
    pub fn get(&self, i: usize) -> Option<Range<usize>> {
        self.spans.get(i).cloned().flatten()
    }

    /// The number of groups, including group 0.
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    /// Always `false`, as group 0 is always there.
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }
}

/// Successive searches the way `Matcher.find()` does them.
#[derive(Debug)]
struct Searches<'r, 't> {
    /// The compiled pattern for the text, picked once for all the searches.
    regex: Result<&'r fancy_regex::Regex, Error>,
    groups: usize,
    text: &'t str,
    /// Where the next search starts, or `None` when the searches are done.
    next: Option<usize>,
}

impl<'r, 't> Searches<'r, 't> {
    fn new(regex: &'r JavaRegex, text: &'t str) -> Self {
        Searches {
            regex: regex.regex_for(text),
            groups: regex.inner.groups,
            text,
            next: Some(0),
        }
    }

    /// Runs the next search, and moves past the match it returns.
    fn next<T>(
        &mut self,
        search: impl FnOnce(
            &fancy_regex::Regex,
            usize,
            &str,
            usize,
        ) -> Result<Option<T>, Error>,
        span: impl FnOnce(&T) -> Range<usize>,
    ) -> Option<Result<T, Error>> {
        let start = self.next.take()?;
        let regex = match &self.regex {
            Ok(regex) => *regex,
            Err(e) => return Some(Err(e.clone())),
        };
        let found = match search(regex, self.groups, self.text, start) {
            Ok(found) => found?,
            Err(e) => return Some(Err(e)),
        };
        let m = span(&found);
        self.next = if m.is_empty() {
            self.text[m.end..]
                .chars()
                .next()
                .map(|c| m.end + c.len_utf8())
        } else {
            Some(m.end)
        };
        Some(Ok(found))
    }
}

/// An iterator over the spans of successive matches, see [`JavaRegex::find_iter`].
#[derive(Debug)]
pub struct FindIter<'r, 't>(Searches<'r, 't>);

impl Iterator for FindIter<'_, '_> {
    type Item = Result<Range<usize>, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        self.0.next(
            |regex, _, text, start| find_at(regex, text, start),
            Range::clone,
        )
    }
}

/// An iterator over successive matches with their groups, see
/// [`JavaRegex::captures_iter`].
#[derive(Debug)]
pub struct CapturesIter<'r, 't>(Searches<'r, 't>);

impl Iterator for CapturesIter<'_, '_> {
    type Item = Result<Captures, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        self.0
            .next(captures_at, |c| c.get(0).expect("group 0 is always set"))
    }
}

fn ascii_fold(c: char) -> char {
    c.to_ascii_lowercase()
}

/// Maps each character to a representative of the characters that Java's Unicode
/// case-insensitive matching treats as equal to it.
fn unicode_fold(c: char) -> char {
    static FOLD: LazyLock<HashMap<u32, u32>> = LazyLock::new(|| {
        // union-find over the pairs, with the smallest code point as the representative
        let mut parent: HashMap<u32, u32> = HashMap::new();
        fn find(parent: &mut HashMap<u32, u32>, c: u32) -> u32 {
            let p = *parent.get(&c).unwrap_or(&c);
            if p == c {
                return c;
            }
            let root = find(parent, p);
            parent.insert(c, root);
            root
        }
        for &(a, b) in tables::CASEI_UNICODE {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                parent.insert(ra.max(rb), ra.min(rb));
            }
        }
        let keys: Vec<u32> = parent.keys().copied().collect();
        keys.into_iter()
            .map(|c| (c, find(&mut parent, c)))
            .collect()
    });
    FOLD.get(&(c as u32))
        .and_then(|&r| char::from_u32(r))
        .unwrap_or(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The byte offsets where a zero-width pattern matches.
    fn positions(pattern: &str, text: &str) -> Vec<usize> {
        let re = JavaRegex::new(pattern).unwrap();
        re.captures_iter(text)
            .map(|c| c.unwrap().get(0).unwrap().start)
            .collect()
    }

    #[test]
    fn word_boundary_after_marks() {
        // A mark is a word character after a letter or digit, but not after `_`, a space,
        // or a supplementary character.
        assert_eq!(positions(r"\b", "a\u{301}"), [0, 3]);
        assert_eq!(positions(r"\b", " \u{301}"), [] as [usize; 0]);
        assert_eq!(positions(r"\b", "_\u{301}"), [0, 1]);
        assert_eq!(positions(r"\b", "a\u{301}\u{301} "), [0, 5]);
        assert_eq!(positions(r"\b", "\u{10400}\u{301}"), [0, 4]);
        assert_eq!(positions(r"\b", "a\u{1D167}"), [0]);
        assert_eq!(positions(r"\B", "a\u{301}b"), [1, 3]);
    }

    #[test]
    fn end_before_final_terminator() {
        assert_eq!(positions("$", "ab\r\n"), [2, 4]);
        assert_eq!(positions("$", "ab\n\n"), [3, 4]);
        assert_eq!(positions("$", "ab\u{2028}"), [2, 5]);
        // with `d`, only `\n` ends a line
        assert_eq!(positions("(?d)$", "ab\r\n"), [3, 4]);
    }

    #[test]
    fn errors() {
        assert_eq!(
            JavaRegex::new("a{2,1}").unwrap_err(),
            Error::Syntax {
                description: "Illegal repetition range".to_string(),
                index: 1,
            }
        );
        assert!(matches!(
            JavaRegex::new(r"\X").unwrap_err(),
            Error::Unsupported(_)
        ));
    }

    #[test]
    fn find_iter() {
        let re = JavaRegex::new(r"\b\w+\b").unwrap();
        let words = |text: &str| -> Vec<Range<usize>> {
            re.find_iter(text).map(Result::unwrap).collect()
        };
        assert_eq!(words("ab cd"), [0..2, 3..5]);
        // `\w` is ASCII-only, but `\b` counts é as a word character, so there is no
        // boundary after "caf"
        assert_eq!(words("café x y"), [6..7, 8..9]);
    }

    #[test]
    fn groups() {
        let re = JavaRegex::new("(?<year>\\d{4})-(\\d{2})").unwrap();
        assert_eq!(re.group_count(), 2);
        assert_eq!(re.group_index("year"), Some(1));
        let captures = re.captures_at("on 2026-12", 0).unwrap().unwrap();
        assert_eq!(captures.get(0), Some(3..10));
        assert_eq!(captures.get(2), Some(8..10));
    }
}
