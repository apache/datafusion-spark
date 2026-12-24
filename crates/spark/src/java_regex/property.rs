// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Java's `\p{...}` property names. All sets come from JDK 17, see `tests/java_regex/oracle`.

use crate::java_regex::charset::CharSet;
use crate::java_regex::tables;

/// The set of characters for the property `name` in `\p{name}`, or `None` if Java doesn't
/// know the name. `unicode` is whether the `U` flag is set, which changes the POSIX classes.
///
/// Java's names, as found by testing JDK 17:
/// - Without a prefix: a general category (case-sensitive, like `Lu`), a POSIX class like
///   `Lower`, a `java...` class, or `all`.
/// - `Is` and one of the properties in [`tables::UNICODE_PROPERTIES`] in any case, a general
///   category, a script in any case, or one of the names without a prefix.
/// - `In` and a block name in any case.
/// - `key=value`, where the key is `gc`/`general_category`, `sc`/`script` or `blk`/`block` in
///   any case.
pub(crate) fn lookup(name: &str, unicode: bool) -> Option<CharSet> {
    if let Some((key, value)) = name.split_once('=') {
        return match key.to_ascii_lowercase().as_str() {
            "general_category" | "gc" => find(tables::GC_VALUES, value)
                .and_then(|category| find(tables::GENERAL_CATEGORIES, category))
                .map(CharSet::from_table),
            "script" | "sc" => script(value),
            "block" | "blk" => block(value),
            _ => None,
        };
    }
    if let Some(rest) = name.strip_prefix("In") {
        return block(rest);
    }
    if let Some(rest) = name.strip_prefix("Is") {
        return find(tables::UNICODE_PROPERTIES, &rest.to_ascii_lowercase())
            .map(CharSet::from_table)
            .or_else(|| unprefixed(rest, unicode))
            .or_else(|| script(rest));
    }
    unprefixed(name, unicode)
}

fn unprefixed(name: &str, unicode: bool) -> Option<CharSet> {
    if name == "all" {
        return Some(CharSet::all());
    }
    posix(name, unicode)
        .or_else(|| java(name))
        .or_else(|| find(tables::GENERAL_CATEGORIES, name))
        .map(CharSet::from_table)
}

fn script(name: &str) -> Option<CharSet> {
    named(tables::SCRIPT_NAMES, tables::SCRIPTS, name)
}

fn block(name: &str) -> Option<CharSet> {
    named(tables::BLOCK_NAMES, tables::BLOCKS, name)
}

/// Looks up a script or block, whose names Java accepts in any case.
fn named(names: &[(&str, &str)], sets: &[(&str, Ranges)], name: &str) -> Option<CharSet> {
    let canonical = find(names, &name.to_ascii_uppercase())?;
    find(sets, canonical).map(CharSet::from_table)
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
