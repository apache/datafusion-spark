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
//! - How `(?i)` applies to ranges and properties, where Java doesn't simply add the case
//!   variants of each character.
//! - JDK 17's `\b`, which differs from both `\w` and the Unicode definition.
//! - Character properties and classes as defined by JDK 17, which uses Unicode 13.
//! - A few JDK quirks, such as a repeated `\R` not backtracking into itself.
//!
//! The rules were found by testing JDK 17 as a black box, not from its source code, and
//! `tests/java_regex.rs` compares this module with the JVM on a corpus of patterns. Other JDK
//! versions differ in places. JDK 11 folds case differently for properties, and JDK 21 has a
//! different `\b` and folds case for supplementary characters in backreferences.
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
//! - `\X`, `\b{g}`, `\N{...}`, the `CANON_EQ` flag `(?c)`, groups or classes nested 64
//!   deep, and a pattern with case-insensitive backreferences both with and without Unicode
//!   case folding are not supported, and give [`Error::Unsupported`]. So does a search of text
//!   with combining marks or other unusual characters, see below, with a pattern that has
//!   more than about 90 `\b` or `\B`.
//! - fancy-regex runs a pattern with the regex crate where it can, and on its own
//!   backtracking VM where the pattern needs it, such as with a backreference, a lookbehind,
//!   `(?m)^`, an atomic group, or a `$` that doesn't end the pattern. The VM gives up with
//!   [`Error::Engine`] where Java keeps going: after 20 million backtracking steps in one
//!   search, which a search over a few megabytes of text without a match can reach, so a row
//!   with many matches can take far longer than one search, and when its stack
//!   reaches a million entries, which a repeat over a long stretch of text can, like
//!   `(?m)^.*$` on a line of a million characters. A pattern with `\b` finishes compiling the
//!   first time it is used on text with combining marks or other unusual characters, and can
//!   return [`Error::Engine`] then.
//! - Java rejects a lookbehind that doesn't have "an obvious maximum length", like
//!   `(?<=(?:ab)+)` or one with a backreference. Its rules depend on how it adds up the
//!   lengths of the parts in 32-bit arithmetic that wraps around, which is not reproduced.
//!   Such a lookbehind is accepted here, and where Java accepts one that wraps, like
//!   `(?<=a*b*)`, Java then never matches it. A lookbehind that can match more than 100,000
//!   characters gives [`Error::Unsupported`], where Java accepts it.
//! - A zero-width group that is repeated, like `()*` or `(\b)*`, is set here, where Java
//!   leaves it unset in most cases. A repeated `\R`, and `\R` in a group of its own, doesn't
//!   backtrack into itself, as in Java, but a longer repeated body with a `\R` in it, like
//!   `(?:x\R)+`, does.
//! - A few other JDK quirks are not reproduced. Java keeps the groups set in an atomic group,
//!   a possessive repeat or a negative lookaround after backtracking past it, and in some
//!   other places, such as a failed alternative with a lookahead, a failed iteration of a
//!   loop, or a lazy loop. Java tries the shortest match of a lookbehind first and doesn't
//!   backtrack into it, which shows in the groups it sets, and the groups set in a lookbehind
//!   can come from a match that doesn't end where the lookbehind does. A counted loop ends at
//!   an iteration that matches empty in Java, even below the minimum, where the body matches
//!   empty only at some positions, like `a(?:\b-?){2}`. A trailing `&&` before the `]` of a
//!   class drops part of the class. And a lookbehind only tries lengths up to Java's maximum,
//!   so it never matches some alternatives with an unbounded repeat. `tests/java_regex.rs`
//!   lists the differences found by testing.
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

use ast::Translation;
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
    /// The pattern for any search.
    regex: Compiled,
    /// For a pattern with `\G`, the pattern for a search after an empty match, compiled on
    /// first use.
    after_empty: Option<OnceLock<Result<Compiled, Error>>>,
    node: Arc<ast::Node>,
    backref_fold: Option<fn(char) -> char>,
}

/// The most bytes a translated pattern may have. Java's `\b` translates to about 90 KB of
/// lookarounds, so this allows about 90 of them, which take about 200 ms to compile.
const MAX_TRANSLATED_LEN: usize = 8 << 20;

/// A translation of the pattern, compiled.
struct Compiled {
    node: Arc<ast::Node>,
    after_empty: bool,
    backref_fold: Option<fn(char) -> char>,
    /// The full translation, compiled. A pattern with `\b` translates and compiles it on
    /// first use, as Java's `\b` translates to large lookarounds.
    regex: OnceLock<Result<fancy_regex::Regex, Error>>,
    /// For a pattern with `\b`, a cheaper version for most text, see
    /// [`ast::word_boundary_is_simple`].
    simple: Option<fancy_regex::Regex>,
    /// Whether the full translation is too large to compile, which only matters for text
    /// that isn't simple.
    too_large: bool,
}

impl Compiled {
    fn new(
        node: Arc<ast::Node>,
        after_empty: bool,
        backref_fold: Option<fn(char) -> char>,
    ) -> Result<Self, Error> {
        let mut compiled = Compiled {
            node,
            after_empty,
            backref_fold,
            regex: OnceLock::new(),
            simple: None,
            too_large: false,
        };
        if compiled.node.has_word_boundary() {
            let simple = compiled.translate(true);
            compiled.too_large =
                simple.len() + compiled.node.word_boundary_growth() > MAX_TRANSLATED_LEN;
            compiled.simple = Some(compile(&simple, backref_fold)?);
        } else {
            let regex = compile(&compiled.translate(false), backref_fold)?;
            let _ = compiled.regex.set(Ok(regex));
        }
        Ok(compiled)
    }

    fn translate(&self, simple: bool) -> String {
        let mut out = String::new();
        let after_empty = self.after_empty;
        self.node.translate(
            &mut out,
            Translation {
                simple,
                after_empty,
            },
        );
        out
    }

    /// The compiled pattern to search `text` with.
    fn regex_for(&self, text: &str) -> Result<&fancy_regex::Regex, Error> {
        match &self.simple {
            Some(simple) if ast::word_boundary_is_simple(text) => Ok(simple),
            _ if self.too_large => Err(Error::Unsupported(
                "a pattern with this many word boundaries on this text".to_string(),
            )),
            _ => self
                .regex
                .get_or_init(|| compile(&self.translate(false), self.backref_fold))
                .as_ref()
                .map_err(Clone::clone),
        }
    }
}

impl fmt::Debug for JavaRegex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JavaRegex")
            .field("pattern", &self.inner.pattern)
            .finish_non_exhaustive()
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
        let node = Arc::new(parsed.node);
        let regex = Compiled::new(Arc::clone(&node), false, backref_fold)?;
        let after_empty = node.has_previous_match_end().then(OnceLock::new);
        Ok(JavaRegex {
            inner: Arc::new(Inner {
                pattern: pattern.to_string(),
                groups: parsed.groups,
                group_names: parsed.group_names,
                regex,
                after_empty,
                node,
                backref_fold,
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
    /// empty match. `\G` stays at the end of the previous match, so it can't match in the
    /// search after an empty match.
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
        self.inner.regex.regex_for(text)
    }

    /// The compiled pattern to search `text` with right after an empty match.
    fn regex_after_empty(&self, text: &str) -> Result<&fancy_regex::Regex, Error> {
        let inner = &*self.inner;
        let Some(compiled) = &inner.after_empty else {
            return self.regex_for(text);
        };
        compiled
            .get_or_init(|| {
                Compiled::new(Arc::clone(&inner.node), true, inner.backref_fold)
            })
            .as_ref()
            .map_err(Clone::clone)?
            .regex_for(text)
    }
}

const BACKTRACK_LIMIT: usize = 20_000_000;

fn compile(
    pattern: &str,
    backref_fold: Option<fn(char) -> char>,
) -> Result<fancy_regex::Regex, Error> {
    fancy_regex::RegexBuilder::new(pattern)
        .backref_fold(backref_fold)
        .backtrack_limit(BACKTRACK_LIMIT)
        .build()
        .map_err(|e| match e {
            fancy_regex::Error::ParseError(
                _,
                fancy_regex::ParseError::RecursionExceeded,
            ) => Error::Unsupported("a pattern nested this deeply".to_string()),
            e => engine_error(e),
        })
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
    re: &'r JavaRegex,
    /// The compiled pattern for the text, picked once for all the searches.
    regex: Result<&'r fancy_regex::Regex, Error>,
    text: &'t str,
    /// Where the next search starts, or `None` when the searches are done.
    next: Option<usize>,
    /// Whether the previous match was empty.
    after_empty: bool,
}

impl<'r, 't> Searches<'r, 't> {
    fn new(re: &'r JavaRegex, text: &'t str) -> Self {
        Searches {
            re,
            regex: re.regex_for(text),
            text,
            next: Some(0),
            after_empty: false,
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
        let regex = if self.after_empty {
            self.re.regex_after_empty(self.text)
        } else {
            self.regex.clone()
        };
        let regex = match regex {
            Ok(regex) => regex,
            Err(e) => return Some(Err(e)),
        };
        let found = match search(regex, self.re.inner.groups, self.text, start) {
            Ok(found) => found?,
            Err(e) => return Some(Err(e)),
        };
        let m = span(&found);
        self.after_empty = m.is_empty();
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
/// case-insensitive matching treats as equal to it. Java compares a backreference one UTF-16
/// unit at a time, so a supplementary character only equals itself there.
fn unicode_fold(c: char) -> char {
    if !c.is_ascii() && c.len_utf16() == 2 {
        return c;
    }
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
    fn long_class_intersection() {
        // parsed without recursing for each `&&`
        let pattern = format!("[a{}]", "&&a".repeat(100_000));
        let re = JavaRegex::new(&pattern).unwrap();
        assert!(re.is_match("a").unwrap());
        assert!(!re.is_match("b").unwrap());
    }

    #[test]
    fn many_word_boundaries() {
        // the full translation of `\b` is only built when text needs it
        let re = JavaRegex::new(&r"\b".repeat(64)).unwrap();
        assert!(re.is_match("e\u{301}").unwrap());
        // too many for the full translation, which only text like that needs
        let re = JavaRegex::new(&r"\b".repeat(1024)).unwrap();
        assert!(re.is_match("abc").unwrap());
        assert!(matches!(
            re.is_match("e\u{301}").unwrap_err(),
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
