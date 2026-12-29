// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Java's `\p{...}` property names. All sets come from JDK 17, see `tests/java_regex/oracle`.

use crate::java_regex::charset::CharSet;
use crate::java_regex::tables;

/// The set of characters for the property `name` in `\p{name}`, or `None` if Java doesn't
/// know the name. `unicode` is whether the `U` flag is set, which changes the POSIX classes,
/// and `case_insensitive` whether the `i` flag is set, see [`cased`].
///
/// Java's names, as found by testing JDK 17:
/// - Without a prefix: a general category (case-sensitive, like `Lu`), a POSIX class like
///   `Lower`, a `java...` class, or `all`.
/// - `Is` and one of the properties in [`tables::UNICODE_PROPERTIES`] in any case, a general
///   category, a script in any case, or one of the names without a prefix.
/// - `In` and a block name in any case.
/// - `key=value`, where the key is `gc`/`general_category`, `sc`/`script` or `blk`/`block` in
///   any case.
pub(crate) fn lookup(
    name: &str,
    unicode: bool,
    case_insensitive: bool,
) -> Option<CharSet> {
    let (property, set) = resolve(name, unicode)?;
    Some(match property {
        Property::Cased(case) if case_insensitive => cased(case, unicode),
        _ => CharSet::from_table(set),
    })
}

/// What a property name refers to, where it matters for case-insensitive matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Property {
    /// A property that means upper case, lower case or title case.
    Cased(Case),
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Case {
    /// The general categories `Lu`, `Ll` and `Lt`.
    Category,
    /// The POSIX classes `Lower` and `Upper`.
    Posix,
    /// The Unicode properties `Lowercase`, `Uppercase` and `Titlecase`, and the `java...`
    /// classes for them.
    Property,
}

/// With the `i` flag, Java matches the other cases only for some properties, and not by
/// adding the case variants of their characters. `\p{Lu}`, `\p{Ll}` and `\p{Lt}` all match
/// `\p{LC}`, `\p{Lower}` and `\p{Upper}` match `[a-zA-Z]`, and the Unicode case properties
/// match all of upper, lower and title case. Other properties don't change. This holds with
/// and without the `u` flag.
fn cased(case: Case, unicode: bool) -> CharSet {
    match case {
        Case::Category => CharSet::from_table(
            find(tables::GENERAL_CATEGORIES, "LC").expect("LC is a category"),
        ),
        Case::Posix if !unicode => {
            let mut set = CharSet::from_range('a' as u32, 'z' as u32);
            set.add_range('A' as u32, 'Z' as u32);
            set
        }
        Case::Posix | Case::Property => {
            let mut set = CharSet::new();
            for name in ["lowercase", "uppercase", "titlecase"] {
                let table = find(tables::UNICODE_PROPERTIES, name).expect("a property");
                set.union(&CharSet::from_table(table));
            }
            set
        }
    }
}

fn resolve(name: &str, unicode: bool) -> Option<(Property, Ranges)> {
    if let Some((key, value)) = name.split_once('=') {
        return match key.to_ascii_lowercase().as_str() {
            "general_category" | "gc" => {
                find(tables::GC_VALUES, value).and_then(category_named)
            }
            "script" | "sc" => script(value).map(other),
            "block" | "blk" => block(value).map(other),
            _ => None,
        };
    }
    if let Some(rest) = name.strip_prefix("In") {
        return block(rest).map(other);
    }
    if let Some(rest) = name.strip_prefix("Is") {
        let lower = rest.to_ascii_lowercase();
        let property = match lower.as_str() {
            "lower" | "lowercase" | "upper" | "uppercase" | "titlecase" => {
                Property::Cased(Case::Property)
            }
            _ => Property::Other,
        };
        return find(tables::UNICODE_PROPERTIES, &lower)
            .map(|set| (property, set))
            .or_else(|| unprefixed(rest, unicode))
            .or_else(|| script(rest).map(other));
    }
    unprefixed(name, unicode)
}

fn other(set: Ranges) -> (Property, Ranges) {
    (Property::Other, set)
}

fn category_named(name: &str) -> Option<(Property, Ranges)> {
    let set = find(tables::GENERAL_CATEGORIES, name)?;
    let property = match name {
        "Lu" | "Ll" | "Lt" => Property::Cased(Case::Category),
        _ => Property::Other,
    };
    Some((property, set))
}

fn unprefixed(name: &str, unicode: bool) -> Option<(Property, Ranges)> {
    if name == "all" {
        return Some(other(ALL));
    }
    if let Some(set) = posix(name, unicode) {
        let property = match name {
            "Lower" | "Upper" if unicode => Property::Cased(Case::Property),
            "Lower" | "Upper" => Property::Cased(Case::Posix),
            _ => Property::Other,
        };
        return Some((property, set));
    }
    if let Some(set) = java(name) {
        let property = match name {
            "javaLowerCase" | "javaUpperCase" | "javaTitleCase" => {
                Property::Cased(Case::Property)
            }
            _ => Property::Other,
        };
        return Some((property, set));
    }
    category_named(name)
}

const ALL: Ranges = &[(0, 0x10FFFF)];

fn script(name: &str) -> Option<Ranges> {
    named(tables::SCRIPT_NAMES, tables::SCRIPTS, name)
}

fn block(name: &str) -> Option<Ranges> {
    named(tables::BLOCK_NAMES, tables::BLOCKS, name)
}

/// Looks up a script or block, whose names Java accepts in any case.
fn named(names: &[(&str, &str)], sets: &[(&str, Ranges)], name: &str) -> Option<Ranges> {
    let canonical = find(names, &name.to_ascii_uppercase())?;
    find(sets, canonical)
}

/// Looks up `name` in a table sorted by name.
fn find<T: Copy>(table: &[(&str, T)], name: &str) -> Option<T> {
    table
        .binary_search_by(|(key, _)| key.cmp(&name))
        .ok()
        .map(|i| table[i].1)
}

type Ranges = &'static [(u32, u32)];

/// The POSIX classes, with their sets without and with the `U` flag.
const POSIX: &[(&str, Ranges, Ranges)] = &[
    ("Lower", tables::POSIX_LOWER, tables::UNICODE_POSIX_LOWER),
    ("Upper", tables::POSIX_UPPER, tables::UNICODE_POSIX_UPPER),
    ("ASCII", tables::POSIX_ASCII, tables::UNICODE_POSIX_ASCII),
    ("Alpha", tables::POSIX_ALPHA, tables::UNICODE_POSIX_ALPHA),
    ("Digit", tables::POSIX_DIGIT, tables::UNICODE_POSIX_DIGIT),
    ("Alnum", tables::POSIX_ALNUM, tables::UNICODE_POSIX_ALNUM),
    ("Punct", tables::POSIX_PUNCT, tables::UNICODE_POSIX_PUNCT),
    ("Graph", tables::POSIX_GRAPH, tables::UNICODE_POSIX_GRAPH),
    ("Print", tables::POSIX_PRINT, tables::UNICODE_POSIX_PRINT),
    ("Blank", tables::POSIX_BLANK, tables::UNICODE_POSIX_BLANK),
    ("Cntrl", tables::POSIX_CNTRL, tables::UNICODE_POSIX_CNTRL),
    ("XDigit", tables::POSIX_XDIGIT, tables::UNICODE_POSIX_XDIGIT),
    ("Space", tables::POSIX_SPACE, tables::UNICODE_POSIX_SPACE),
];

fn posix(name: &str, unicode: bool) -> Option<Ranges> {
    let &(_, ascii, with_u) = POSIX.iter().find(|(n, ..)| *n == name)?;
    Some(if unicode { with_u } else { ascii })
}

fn java(name: &str) -> Option<Ranges> {
    use tables::*;
    Some(match name {
        "javaLowerCase" => JAVA_LOWER_CASE,
        "javaUpperCase" => JAVA_UPPER_CASE,
        "javaTitleCase" => JAVA_TITLE_CASE,
        "javaWhitespace" => JAVA_WHITESPACE,
        "javaSpaceChar" => JAVA_SPACE_CHAR,
        "javaMirrored" => JAVA_MIRRORED,
        "javaLetter" => JAVA_LETTER,
        "javaDigit" => JAVA_DIGIT,
        "javaLetterOrDigit" => JAVA_LETTER_OR_DIGIT,
        "javaAlphabetic" => JAVA_ALPHABETIC,
        "javaIdeographic" => JAVA_IDEOGRAPHIC,
        "javaDefined" => JAVA_DEFINED,
        "javaISOControl" => JAVA_ISO_CONTROL,
        "javaIdentifierIgnorable" => JAVA_IDENTIFIER_IGNORABLE,
        "javaJavaIdentifierStart" => JAVA_JAVA_IDENTIFIER_START,
        "javaJavaIdentifierPart" => JAVA_JAVA_IDENTIFIER_PART,
        "javaUnicodeIdentifierStart" => JAVA_UNICODE_IDENTIFIER_START,
        "javaUnicodeIdentifierPart" => JAVA_UNICODE_IDENTIFIER_PART,
        _ => return None,
    })
}
