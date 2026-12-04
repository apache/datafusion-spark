// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark's `levenshtein`, ported from Apache DataFusion Comet
//! (`native/spark-expr/src/string_funcs/levenshtein.rs`).

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, Int32Array, StringArrayType};
use arrow::datatypes::{DataType, Int32Type};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, exec_err, plan_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::nullability::{SparkNullability, spark_nullability};

/// Spark's `Levenshtein` is null-intolerant and nullable when any argument is.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `levenshtein` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#levenshtein>
#[user_doc(
    doc_section(label = "String Functions"),
    description = "Returns the Levenshtein distance between two strings as an INT: the number of \
        single-character insertions, deletions and substitutions needed to change one into the other. \
        A character is a Unicode code point, so a combining sequence counts as several characters. \
        Unlike DataFusion's built-in `levenshtein`, it accepts an optional `threshold` and returns INT for every string type. \
        With `threshold`, returns -1 when the distance is greater than `threshold`; a negative threshold always returns -1. \
        Returns NULL if any argument is NULL.",
    syntax_example = "levenshtein(str1, str2[, threshold])",
    sql_example = r#"```sql
> SELECT levenshtein('kitten', 'sitting');
3
> SELECT levenshtein('kitten', 'sitting', 2);
-1
```"#,
    argument(name = "str1", description = "String expression."),
    argument(name = "str2", description = "String expression."),
    argument(
        name = "threshold",
        description = "Optional INT. The largest distance to compute; a greater distance returns -1."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkLevenshtein {
    /// Spark's `inputTypes` without a threshold.
    two_args: SparkInputTypes,
    /// Spark's `inputTypes` with a threshold.
    three_args: SparkInputTypes,
}

impl Default for SparkLevenshtein {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkLevenshtein {
    pub fn new() -> Self {
        use SparkInputType::{Integer, String};
        Self {
            two_args: SparkInputTypes::new(vec![String, String], Volatility::Immutable),
            three_args: SparkInputTypes::new(
                vec![String, String, Integer],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for SparkLevenshtein {
    fn name(&self) -> &str {
        "levenshtein"
    }

    fn signature(&self) -> &Signature {
        self.two_args.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let mut types = match arg_types.len() {
            2 => self.two_args.coerce(self.name(), arg_types)?,
            3 => self.three_args.coerce(self.name(), arg_types)?,
            n => {
                return plan_err!(
                    "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION] The `{}` requires [2, 3] parameters \
                     but the actual number is {n}. Please, refer to \
                     'https://spark.apache.org/docs/latest/sql-ref-functions.html' for a fix. \
                     SQLSTATE: 42605",
                    self.name()
                );
            }
        };
        // Both strings use one layout, so the kernel has a single string type.
        let string_type = if types[..2].contains(&DataType::LargeUtf8) {
            DataType::LargeUtf8
        } else if types[..2].contains(&DataType::Utf8View) {
            DataType::Utf8View
        } else {
            DataType::Utf8
        };
        types[0] = string_type.clone();
        types[1] = string_type;
        Ok(types)
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let two_args = self.two_args.with_config(config)?;
        let three_args = self.three_args.with_config(config)?;
        Some(ScalarUDF::from(Self {
            two_args,
            three_args,
        }))
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int32)
    }

    spark_nullability!(NULLABILITY, return_type);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(spark_levenshtein_inner, vec![])(&args.args)
    }
}

fn spark_levenshtein_inner(args: &[ArrayRef]) -> Result<ArrayRef> {
    let threshold = match args.get(2) {
        Some(threshold) => {
            Some(threshold.as_primitive_opt::<Int32Type>().ok_or_else(|| {
                datafusion_common::DataFusionError::Internal(format!(
                    "levenshtein expects an INT threshold, got {}",
                    threshold.data_type()
                ))
            })?)
        }
        None => None,
    };
    let (left, right) = (&args[0], &args[1]);
    match (left.data_type(), right.data_type()) {
        (DataType::Utf8, DataType::Utf8) => Ok(levenshtein_array(
            left.as_string::<i32>(),
            right.as_string::<i32>(),
            threshold,
        )),
        (DataType::LargeUtf8, DataType::LargeUtf8) => Ok(levenshtein_array(
            left.as_string::<i64>(),
            right.as_string::<i64>(),
            threshold,
        )),
        (DataType::Utf8View, DataType::Utf8View) => Ok(levenshtein_array(
            left.as_string_view(),
            right.as_string_view(),
            threshold,
        )),
        (l, r) => {
            exec_err!("unsupported data types for function `levenshtein`: ({l}, {r})")
        }
    }
}

fn levenshtein_array<'a, S: StringArrayType<'a> + Copy>(
    left: S,
    right: S,
    threshold: Option<&Int32Array>,
) -> ArrayRef {
    let mut builder = Int32Array::builder(left.len());
    for i in 0..left.len() {
        if left.is_null(i)
            || right.is_null(i)
            || threshold.is_some_and(|threshold| threshold.is_null(i))
        {
            builder.append_null();
            continue;
        }
        let (s, t) = (left.value(i), right.value(i));
        builder.append_value(match threshold {
            Some(threshold) => {
                levenshtein_distance_with_threshold(s, t, threshold.value(i))
            }
            None => levenshtein_distance(s, t),
        });
    }
    Arc::new(builder.finish())
}

/// Largest scratch buffer (in elements) kept between rows. Longer rows allocate their own
/// buffers, so the thread-local ones stay bounded.
const MAX_RETAINED_CAPACITY: usize = 1024;

thread_local! {
    static LEVENSHTEIN_SCRATCH: std::cell::RefCell<(Vec<i32>, Vec<i32>)> =
        std::cell::RefCell::new((Vec::with_capacity(64), Vec::with_capacity(64)));
}

/// Runs `f` with two scratch rows of `len` elements set to `default_val`.
#[inline]
fn with_scratch_buffers<F, R>(len: usize, default_val: i32, f: F) -> R
where
    F: FnOnce(&mut Vec<i32>, &mut Vec<i32>) -> R,
{
    if len > MAX_RETAINED_CAPACITY {
        let mut prev = vec![default_val; len];
        let mut curr = vec![default_val; len];
        f(&mut prev, &mut curr)
    } else {
        LEVENSHTEIN_SCRATCH.with(|scratch| {
            let mut borrow = scratch.borrow_mut();
            let (prev, curr) = &mut *borrow;
            prev.clear();
            prev.resize(len, default_val);
            curr.clear();
            curr.resize(len, default_val);
            f(prev, curr)
        })
    }
}

/// Spark's `UTF8String.levenshteinDistance(other)`: the edit distance between the code points
/// of `s` and `t`.
fn levenshtein_distance(s: &str, t: &str) -> i32 {
    if s.is_ascii() && t.is_ascii() {
        full_levenshtein(s.as_bytes(), t.as_bytes())
    } else {
        let s: Vec<char> = s.chars().collect();
        let t: Vec<char> = t.chars().collect();
        full_levenshtein(&s, &t)
    }
}

/// The full dynamic-programming distance, in O(min(m, n)) space.
fn full_levenshtein<T: PartialEq + Copy>(s: &[T], t: &[T]) -> i32 {
    // Use the shorter input for the row.
    let (s, t) = if s.len() > t.len() { (t, s) } else { (s, t) };
    let m = s.len();
    if m == 0 {
        return t.len() as i32;
    }

    with_scratch_buffers(m + 1, 0, |prev, curr| {
        for (i, val) in prev.iter_mut().enumerate() {
            *val = i as i32;
        }
        for (j, &t_elem) in t.iter().enumerate() {
            // Checking the lengths once lets the compiler drop the bounds checks below.
            assert!(prev.len() > m && curr.len() > m);
            let mut left = (j + 1) as i32;
            curr[0] = left;
            let mut diag = prev[0];
            for i in 1..=m {
                let up = prev[i];
                let cost = if s[i - 1] == t_elem { 0 } else { 1 };
                let val = (up + 1).min(left + 1).min(diag + cost);
                curr[i] = val;
                left = val;
                diag = up;
            }
            std::mem::swap(prev, curr);
        }
        prev[m]
    })
}

/// Spark's `UTF8String.levenshteinDistance(other, threshold)`: the distance if it is at most
/// `threshold`, otherwise -1.
fn levenshtein_distance_with_threshold(s: &str, t: &str, threshold: i32) -> i32 {
    if threshold < 0 {
        return -1;
    }
    if s.is_ascii() && t.is_ascii() {
        banded_levenshtein(s.as_bytes(), t.as_bytes(), threshold)
    } else {
        let s: Vec<char> = s.chars().collect();
        let t: Vec<char> = t.chars().collect();
        banded_levenshtein(&s, &t, threshold)
    }
}

/// The distance up to `threshold`, computing only the diagonal band of cells that can stay
/// within it: O(threshold * max(m, n)) time instead of O(m * n), as Spark's limited compare.
fn banded_levenshtein<T: PartialEq + Copy>(s: &[T], t: &[T], threshold: i32) -> i32 {
    let (s, t) = if s.len() > t.len() { (t, s) } else { (s, t) };
    let (m, n) = (s.len(), t.len());
    // The distance is at least the length difference.
    if (n - m) as u64 > threshold as u64 {
        return -1;
    }
    if m == 0 {
        return n as i32;
    }

    // The distance cannot exceed n, so capping the threshold there keeps `threshold + 1`
    // from overflowing for Integer.MAX_VALUE without changing the result.
    let effective_threshold = threshold.min(n as i32);
    let out_of_band = effective_threshold + 1;

    with_scratch_buffers(m + 1, out_of_band, |prev, curr| {
        for (i, val) in prev.iter_mut().enumerate() {
            *val = if i as i32 <= effective_threshold {
                i as i32
            } else {
                out_of_band
            };
        }

        for (j, &t_elem) in t.iter().enumerate() {
            let j_1 = (j + 1) as i32;
            curr[0] = if j_1 <= effective_threshold {
                j_1
            } else {
                out_of_band
            };

            let min_i = if j_1 > effective_threshold {
                ((j_1 - effective_threshold) as usize).max(1)
            } else {
                1
            };
            let max_i = (j_1 as usize)
                .saturating_add(effective_threshold as usize)
                .min(m);

            if min_i > 1 {
                curr[min_i - 1] = out_of_band;
            }

            assert!(prev.len() > m && curr.len() > m);
            for i in min_i..=max_i {
                let cost = if s[i - 1] == t_elem { 0 } else { 1 };
                curr[i] = (prev[i] + 1).min(curr[i - 1] + 1).min(prev[i - 1] + cost);
            }

            if max_i < m {
                curr[max_i + 1] = out_of_band;
            }

            std::mem::swap(prev, curr);
        }

        let result = prev[m];
        if result <= threshold { result } else { -1 }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance() {
        assert_eq!(levenshtein_distance("kitten", "sitting"), 3);
        assert_eq!(levenshtein_distance("", ""), 0);
        assert_eq!(levenshtein_distance("a", ""), 1);
        assert_eq!(levenshtein_distance("", "a"), 1);
        assert_eq!(levenshtein_distance("abc", "abc"), 0);
        assert_eq!(levenshtein_distance("naïve", "naive"), 1);
        assert_eq!(levenshtein_distance("smörgås", "smorgas"), 2);
    }

    #[test]
    fn threshold_matches_full_distance() {
        // The banded result equals the full distance when it is within the threshold, and
        // -1 otherwise, for every threshold around the distance.
        let inputs = [
            ("", ""),
            ("", "abc"),
            ("kitten", "sitting"),
            ("elephant", "hippo"),
            ("abc", "acb"),
            ("aaaaaa", "b"),
            ("世界千世", "大a界b"),
            ("😀a", "a😀"),
            ("abcdefghij", "jihgfedcba"),
        ];
        for (s, t) in inputs {
            let full = levenshtein_distance(s, t);
            for threshold in -1..=full + 2 {
                let expected = if full <= threshold { full } else { -1 };
                assert_eq!(
                    levenshtein_distance_with_threshold(s, t, threshold),
                    expected,
                    "levenshtein({s:?}, {t:?}, {threshold})"
                );
                assert_eq!(
                    levenshtein_distance_with_threshold(t, s, threshold),
                    expected,
                    "levenshtein({t:?}, {s:?}, {threshold})"
                );
            }
        }
    }

    #[test]
    fn threshold_does_not_overflow() {
        for threshold in [i32::MAX, i32::MAX - 1] {
            assert_eq!(
                levenshtein_distance_with_threshold("frog", "fog", threshold),
                1
            );
            assert_eq!(
                levenshtein_distance_with_threshold("café", "cafe", threshold),
                1
            );
        }
    }

    #[test]
    fn scratch_buffers_stay_bounded() {
        let s = "a".repeat(1500);
        let t = "b".repeat(1500);
        assert_eq!(levenshtein_distance(&s, &t), 1500);
        assert_eq!(levenshtein_distance_with_threshold(&s, &t, 1500), 1500);
        LEVENSHTEIN_SCRATCH.with(|scratch| {
            let borrow = scratch.borrow();
            assert!(borrow.0.capacity() <= MAX_RETAINED_CAPACITY);
            assert!(borrow.1.capacity() <= MAX_RETAINED_CAPACITY);
        });
    }
}
