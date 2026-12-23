// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Sets of code points, used to build Java character classes before handing them to the
//! regex crate as an explicit class.

use std::fmt::Write;

const MAX: u32 = 0x10FFFF;

/// A class that never matches.
pub(crate) const NEVER: &str = r"[^\x{0}-\x{10FFFF}]";

/// A set of code points, as sorted, non-overlapping, non-adjacent inclusive ranges.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CharSet {
    ranges: Vec<(u32, u32)>,
}

impl CharSet {
    pub(crate) fn new() -> Self {
        CharSet { ranges: Vec::new() }
    }

    pub(crate) fn from_char(c: char) -> Self {
        CharSet {
            ranges: vec![(c as u32, c as u32)],
        }
    }

    pub(crate) fn from_range(lo: u32, hi: u32) -> Self {
        let mut set = CharSet::new();
        set.add_range(lo, hi);
        set
    }

    pub(crate) fn from_table(table: &[(u32, u32)]) -> Self {
        let mut set = CharSet {
            ranges: table.to_vec(),
        };
        set.normalize();
        set
    }

    pub(crate) fn from_chars(chars: impl IntoIterator<Item = char>) -> Self {
        let mut set = CharSet {
            ranges: chars.into_iter().map(|c| (c as u32, c as u32)).collect(),
        };
        set.normalize();
        set
    }

    /// The single character in the set, if it has exactly one.
    pub(crate) fn single(&self) -> Option<char> {
        match self.ranges.as_slice() {
            [(lo, hi)] if lo == hi => char::from_u32(*lo),
            _ => None,
        }
    }

    pub(crate) fn add_char(&mut self, c: char) {
        self.add_range(c as u32, c as u32);
    }

    pub(crate) fn add_range(&mut self, lo: u32, hi: u32) {
        debug_assert!(lo <= hi && hi <= MAX);
        self.ranges.push((lo, hi));
        self.normalize();
    }

    pub(crate) fn union(&mut self, other: &CharSet) {
        self.ranges.extend_from_slice(&other.ranges);
        self.normalize();
    }

    pub(crate) fn intersect(&mut self, other: &CharSet) {
        let mut out = Vec::new();
        let (mut i, mut j) = (0, 0);
        while i < self.ranges.len() && j < other.ranges.len() {
            let (a_lo, a_hi) = self.ranges[i];
            let (b_lo, b_hi) = other.ranges[j];
            let lo = a_lo.max(b_lo);
            let hi = a_hi.min(b_hi);
            if lo <= hi {
                out.push((lo, hi));
            }
            if a_hi < b_hi {
                i += 1;
            } else {
                j += 1;
            }
        }
        self.ranges = out;
    }

    pub(crate) fn negate(&mut self) {
        let mut out = Vec::new();
        let mut next = 0u32;
        for &(lo, hi) in &self.ranges {
            if lo > next {
                out.push((next, lo - 1));
            }
            next = hi + 1;
        }
        if next <= MAX {
            out.push((next, MAX));
        }
        self.ranges = out;
    }

    /// Adds every `d` for which a pair `(c, d)` has `c` in the set.
    pub(crate) fn add_case_variants(&mut self, pairs: &[(u32, u32)]) {
        let additions: Vec<(u32, u32)> = pairs
            .iter()
            .filter(|&&(c, _)| self.ranges_contain(c))
            .map(|&(_, d)| (d, d))
            .collect();
        if !additions.is_empty() {
            self.ranges.extend(additions);
            self.normalize();
        }
    }

    pub(crate) fn range_count(&self) -> usize {
        self.ranges.len()
    }

    pub(crate) fn contains(&self, c: char) -> bool {
        self.ranges_contain(c as u32)
    }

    fn ranges_contain(&self, c: u32) -> bool {
        let i = self.ranges.partition_point(|&(_, hi)| hi < c);
        self.ranges.get(i).is_some_and(|&(lo, _)| lo <= c)
    }

    fn normalize(&mut self) {
        self.ranges.sort_unstable();
        let mut out: Vec<(u32, u32)> = Vec::with_capacity(self.ranges.len());
        for &(lo, hi) in &self.ranges {
            match out.last_mut() {
                Some(last) if lo <= last.1.saturating_add(1) => last.1 = last.1.max(hi),
                _ => out.push((lo, hi)),
            }
        }
        self.ranges = out;
    }

    /// Writes the set as a regex crate character class. Surrogates are left out, since they
    /// can't occur in UTF-8 text. An empty set becomes a class that never matches.
    pub(crate) fn to_class(&self) -> String {
        let mut s = String::from("[");
        let mut any = false;
        for &(lo, hi) in &self.ranges {
            // split around the surrogate block
            for (lo, hi) in [(lo, hi.min(0xD7FF)), (lo.max(0xE000), hi)] {
                if lo <= hi {
                    any = true;
                    if lo == hi {
                        write!(s, "\\x{{{lo:X}}}").unwrap();
                    } else {
                        write!(s, "\\x{{{lo:X}}}-\\x{{{hi:X}}}").unwrap();
                    }
                }
            }
        }
        if !any {
            return String::from(NEVER);
        }
        s.push(']');
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_operations() {
        let mut a = CharSet::from_range('a' as u32, 'z' as u32);
        let mut vowels = CharSet::new();
        for c in "aeiou".chars() {
            vowels.add_char(c);
        }
        vowels.negate();
        a.intersect(&vowels);
        assert!(!a.ranges_contain('a' as u32));
        assert!(a.ranges_contain('b' as u32));
        assert!(!a.ranges_contain('A' as u32));
        let mut all = CharSet::from_range(0, MAX);
        all.negate();
        assert_eq!(all, CharSet::new());
        assert_eq!(all.to_class(), r"[^\x{0}-\x{10FFFF}]");
        assert_eq!(
            CharSet::from_range(0xD000, 0xE000).to_class(),
            r"[\x{D000}-\x{D7FF}\x{E000}]"
        );
    }
}
