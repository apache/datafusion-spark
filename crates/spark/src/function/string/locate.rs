// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{
    Array, ArrayAccessor, ArrayRef, AsArray, Int32Builder, PrimitiveArray,
};
use arrow::compute::kernels::cast::cast;
use arrow::datatypes::{DataType, Field, FieldRef, Int32Type};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, ScalarValue, exec_err, plan_datafusion_err, plan_err};
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::{
    ColumnarValue, Documentation, Expr, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility, lit,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};

/// Spark-compatible `locate` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#locate>
#[user_doc(
    doc_section(label = "String Functions"),
    description = "Returns the 1-based position of the first occurrence of `substr` in `str`, counting characters (UTF-8 code points), or 0 if there is no match. The search starts at character position `pos`, which defaults to 1. \
        NULL handling is unusual: a NULL `pos` returns 0, even when the other arguments are NULL, while a NULL `substr` or `str` returns NULL, and a `pos` below 1 returns 0. An empty `substr` returns 1 for any `pos` of 1 or more, even past the end of `str`. \
        Unlike DataFusion's `strpos`, the arguments are (`substr`, `str`), the result is always INT, and `position` is an alias. Only the `UTF8_BINARY` collation is supported.",
    syntax_example = "locate(substr, str[, pos])",
    alternative_syntax = "position(substr, str[, pos])",
    sql_example = r#"```sql
> SELECT locate('bar', 'foobarbar');
4
> SELECT locate('bar', 'foobarbar', 5);
7
> SELECT position('cd', 'abcdef');
3
> SELECT position('xy', 'abcdef');
0
> SELECT locate('aa', 'aaads', NULL);
0
> SELECT locate(NULL, 'aaads');
NULL
```"#,
    argument(
        name = "substr",
        description = "String expression to search for. NULL returns NULL, unless `pos` is NULL, \
            which returns 0."
    ),
    argument(
        name = "str",
        description = "String expression to search in. NULL returns NULL, unless `pos` is NULL, \
            which returns 0."
    ),
    argument(
        name = "pos",
        description = "Optional integer start position, 1-based, counted in characters. \
            NULL returns 0. A value below 1 returns 0."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkLocate {
    input_types_2: SparkInputTypes,
    input_types_3: SparkInputTypes,
    aliases: Vec<String>,
}

impl Default for SparkLocate {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkLocate {
    pub fn new() -> Self {
        Self {
            // Spark's `StringLocate.inputTypes`: `ImplicitCastInputTypes` with
            // `StringType`, `StringType` and `IntegerType`, so the analyzer
            // casts other atomic inputs (numbers, dates) to STRING and the
            // position to INT before the function runs.
            input_types_2: SparkInputTypes::new(
                vec![SparkInputType::String, SparkInputType::String],
                Volatility::Immutable,
            ),
            input_types_3: SparkInputTypes::new(
                vec![
                    SparkInputType::String,
                    SparkInputType::String,
                    SparkInputType::Integer,
                ],
                Volatility::Immutable,
            ),
            aliases: vec![String::from("position")],
        }
    }
}

impl ScalarUDFImpl for SparkLocate {
    fn name(&self) -> &str {
        "locate"
    }

    fn signature(&self) -> &Signature {
        // Both variants use a user-defined signature; the arity is checked in
        // `coerce_types` instead.
        self.input_types_2.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        match arg_types.len() {
            2 => self.input_types_2.coerce(self.name(), arg_types),
            3 => self.input_types_3.coerce(self.name(), arg_types),
            n => plan_err!(
                "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION] The `locate` requires 2 or 3 parameters but \
                 the actual number is {n}. Please, refer to \
                 'https://spark.apache.org/docs/latest/sql-ref-functions.html' for a fix. \
                 SQLSTATE: 42605"
            ),
        }
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let types_2 = self.input_types_2.with_config(config);
        let types_3 = self.input_types_3.with_config(config);
        if types_2.is_none() && types_3.is_none() {
            return None;
        }
        Some(ScalarUDF::from(Self {
            input_types_2: types_2.unwrap_or_else(|| self.input_types_2.clone()),
            input_types_3: types_3.unwrap_or_else(|| self.input_types_3.clone()),
            aliases: self.aliases.clone(),
        }))
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int32)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs<'_>) -> Result<FieldRef> {
        // Spark's `StringLocate.nullable` is `substr.nullable || str.nullable`:
        // the result is nullable only through `substr` and `str`, never through
        // `pos` (a NULL `pos` returns 0, not NULL).
        let nullable = args.arg_fields.iter().take(2).any(|f| f.is_nullable());
        Ok(Arc::new(Field::new(self.name(), DataType::Int32, nullable)))
    }

    fn simplify(
        &self,
        args: Vec<Expr>,
        _info: &SimplifyContext,
    ) -> Result<ExprSimplifyResult> {
        // The default null-propagation must NOT be used here: a NULL `pos`
        // returns 0, not NULL. Follow Spark's evaluation order instead: `pos`,
        // then `substr`, then `str`.
        let is_null = |e: &Expr| matches!(e, Expr::Literal(v, _) if v.is_null());
        if args.len() == 3 && is_null(&args[2]) {
            return Ok(ExprSimplifyResult::Simplified(lit(ScalarValue::Int32(
                Some(0),
            ))));
        }
        if is_null(&args[0]) || is_null(&args[1]) {
            return Ok(ExprSimplifyResult::Simplified(lit(ScalarValue::Int32(
                None,
            ))));
        }
        Ok(ExprSimplifyResult::Original(args))
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(spark_locate, vec![])(&args.args)
    }
}

/// The string layout both string arguments are cast to, so the kernel sees a
/// single layout: the widest of the two, as `contains` does.
fn unify_string_layout(left: &DataType, right: &DataType) -> DataType {
    if left == &DataType::LargeUtf8 || right == &DataType::LargeUtf8 {
        DataType::LargeUtf8
    } else if left == &DataType::Utf8View || right == &DataType::Utf8View {
        DataType::Utf8View
    } else {
        DataType::Utf8
    }
}

/// Casts `array` to `target` when the types differ. `coerce_types` gives both
/// string arguments a string layout, so this only matters when the function is
/// invoked directly.
fn align(array: &ArrayRef, target: &DataType) -> Result<ArrayRef> {
    if array.data_type() == target {
        return Ok(Arc::clone(array));
    }
    Ok(cast(array, target)?)
}

fn spark_locate(args: &[ArrayRef]) -> Result<ArrayRef> {
    if args.len() < 2 || args.len() > 3 {
        return exec_err!("`locate` requires 2 or 3 arguments");
    }
    let substr = &args[0];
    let hay = &args[1];
    if !substr.data_type().is_string() || !hay.data_type().is_string() {
        return exec_err!(
            "Unsupported data type for function locate, expected Utf8, LargeUtf8 or Utf8View, got {} and {}",
            substr.data_type(),
            hay.data_type()
        );
    }
    let target = unify_string_layout(substr.data_type(), hay.data_type());
    let substr = align(substr, &target)?;
    let hay = align(hay, &target)?;
    let pos = match args.get(2) {
        Some(pos) => Some(
            pos.as_primitive_opt::<Int32Type>()
                .ok_or_else(|| plan_datafusion_err!("locate pos must be Int32"))?,
        ),
        None => None,
    };
    match target {
        DataType::Utf8 => {
            locate_typed(substr.as_string::<i32>(), hay.as_string::<i32>(), pos)
        }
        DataType::LargeUtf8 => {
            locate_typed(substr.as_string::<i64>(), hay.as_string::<i64>(), pos)
        }
        DataType::Utf8View => {
            locate_typed(substr.as_string_view(), hay.as_string_view(), pos)
        }
        other => exec_err!(
            "Unsupported data type {other:?} for function locate, expected Utf8, LargeUtf8 or Utf8View."
        ),
    }
}

/// Spark's `StringLocate` evaluation for one row, in Spark's evaluation
/// order: `pos`, then `substr`, then `str`.
///
/// - a NULL `pos` returns 0, even when the other arguments are NULL;
/// - a NULL `substr` or `str` returns NULL;
/// - `pos < 1` returns 0;
/// - an empty `substr` returns 1 for any `pos >= 1`, even past the end of
///   `str` (Spark's `UTF8String.indexOfEmpty` always returns 0, see the TODO
///   for SPARK-48284);
/// - otherwise the 1-based position of the first occurrence of `substr` in
///   `str` at or after character `pos`, counting UTF-8 code points, or 0.
fn locate_row(substr: Option<&str>, hay: Option<&str>, pos: Option<i32>) -> Option<i32> {
    // A NULL `pos` is checked first and returns 0.
    let pos = match pos {
        None => return Some(0),
        Some(pos) => pos,
    };
    let (substr, hay) = match (substr, hay) {
        (Some(substr), Some(hay)) => (substr, hay),
        _ => return None,
    };
    if pos < 1 {
        return Some(0);
    }
    if substr.is_empty() {
        return Some(1);
    }
    Some(locate_str(substr, hay, pos))
}

/// The 1-based character position of the first occurrence of `substr` in
/// `hay` at or after 1-based character position `pos` (`pos >= 1`), or 0.
/// The match is byte-exact, as Spark's `UTF8String.indexOf` is, and the
/// result counts UTF-8 code points, not bytes.
fn locate_str(substr: &str, hay: &str, pos: i32) -> i32 {
    // Byte offset of the (pos - 1)-th character; the end of the string when
    // `pos` is past it, so the search below finds nothing.
    let start = hay
        .char_indices()
        .nth((pos - 1) as usize)
        .map_or(hay.len(), |(byte, _)| byte);
    match hay[start..].find(substr) {
        Some(relative_byte) => {
            let matched_byte = start + relative_byte;
            let chars_before = hay[..matched_byte].chars().count();
            i32::try_from(chars_before)
                .unwrap_or(i32::MAX)
                .saturating_add(1)
        }
        None => 0,
    }
}

fn locate_typed<'a, A: ArrayAccessor<Item = &'a str>>(
    substr: A,
    hay: A,
    pos: Option<&PrimitiveArray<Int32Type>>,
) -> Result<ArrayRef> {
    let mut builder = Int32Builder::with_capacity(hay.len());
    for i in 0..hay.len() {
        let p = match pos {
            Some(pos) => {
                if pos.is_null(i) {
                    None
                } else {
                    Some(pos.value(i))
                }
            }
            None => Some(1),
        };
        let substr = if substr.is_null(i) {
            None
        } else {
            Some(substr.value(i))
        };
        let hay = if hay.is_null(i) {
            None
        } else {
            Some(hay.value(i))
        };
        match locate_row(substr, hay, p) {
            Some(value) => builder.append_value(value),
            None => builder.append_null(),
        }
    }
    Ok(Arc::new(builder.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::utils::test::test_scalar_function;
    use arrow::array::{Int32Array, LargeStringArray, StringArray, StringViewArray};
    use arrow::datatypes::Field;
    use datafusion_common::config::ConfigOptions;
    use std::sync::Arc;

    fn invoke(args: Vec<ColumnarValue>, number_rows: usize) -> Result<ColumnarValue> {
        let arg_fields = args
            .iter()
            .enumerate()
            .map(|(i, a)| Arc::new(Field::new(format!("a{i}"), a.data_type(), true)))
            .collect();
        SparkLocate::new().invoke_with_args(ScalarFunctionArgs {
            args,
            arg_fields,
            number_rows,
            return_field: Arc::new(Field::new("r", DataType::Int32, true)),
            config_options: Arc::new(ConfigOptions::default()),
        })
    }

    fn invoke_int32_array(args: Vec<ColumnarValue>, number_rows: usize) -> Int32Array {
        match invoke(args, number_rows).unwrap() {
            ColumnarValue::Array(a) => {
                a.as_any().downcast_ref::<Int32Array>().unwrap().clone()
            }
            ColumnarValue::Scalar(s) => panic!("expected array, got {s:?}"),
        }
    }

    fn arr(a: impl Array + 'static) -> ColumnarValue {
        ColumnarValue::Array(Arc::new(a))
    }

    fn utf8(s: Option<&str>) -> ColumnarValue {
        ColumnarValue::Scalar(ScalarValue::Utf8(s.map(str::to_string)))
    }

    fn int32(v: Option<i32>) -> ColumnarValue {
        ColumnarValue::Scalar(ScalarValue::Int32(v))
    }

    #[test]
    fn test_locate_scalar() {
        // The issue's examples.
        for (substr, hay, pos, expected) in [
            (Some("bar"), Some("foobarbar"), None, Some(4)),
            (Some("bar"), Some("foobarbar"), Some(5), Some(7)),
            (Some("cd"), Some("abcdef"), None, Some(3)),
            (Some("xy"), Some("abcdef"), None, Some(0)),
            (Some("aa"), Some("aaads"), None, Some(1)),
            (Some("aa"), Some("aaads"), Some(0), Some(0)),
            (Some("aa"), Some("aaads"), Some(1), Some(1)),
            (Some("aa"), Some("aaads"), Some(2), Some(2)),
            (Some("aa"), Some("aaads"), Some(3), Some(0)),
            (Some("de"), Some("aaads"), Some(2), Some(0)),
            // Empty `substr` returns 1, even past the end of `str`.
            (Some(""), Some("abc"), Some(10), Some(1)),
            (Some(""), Some(""), None, Some(1)),
            // `pos` past the end returns 0 for a non-empty `substr`.
            (Some("a"), Some("abc"), Some(10), Some(0)),
            // No match returns 0.
            (Some("z"), Some("abc"), None, Some(0)),
        ] {
            let mut args = vec![utf8(substr), utf8(hay)];
            if let Some(pos) = pos {
                args.push(int32(Some(pos)));
            }
            test_scalar_function!(
                SparkLocate::new(),
                args,
                Ok(expected),
                i32,
                DataType::Int32,
                Int32Array
            );
        }
    }

    #[test]
    fn test_locate_null_pos_returns_zero() {
        // A NULL `pos` returns 0, even when the other arguments are NULL.
        for (substr, hay) in [
            (Some("zz"), Some("aaads")),
            (None, Some("aaads")),
            (Some("aa"), None),
            (None, None),
        ] {
            test_scalar_function!(
                SparkLocate::new(),
                vec![utf8(substr), utf8(hay), int32(None)],
                Ok(Some(0)),
                i32,
                DataType::Int32,
                Int32Array
            );
        }
    }

    #[test]
    fn test_locate_null_substr_or_str_returns_null() {
        for (substr, hay, pos) in [
            (None, Some("aaads"), None),
            (Some("aa"), None, None),
            // `pos <= 0` returns 0 only after the NULL checks.
            (None, Some("aaads"), Some(0)),
            (Some("aa"), None, Some(0)),
        ] {
            let mut args = vec![utf8(substr), utf8(hay)];
            if let Some(pos) = pos {
                args.push(int32(Some(pos)));
            }
            test_scalar_function!(
                SparkLocate::new(),
                args,
                Ok(None),
                i32,
                DataType::Int32,
                Int32Array
            );
        }
    }

    #[test]
    fn test_locate_unicode_counts_code_points() {
        // 'b' is the 3rd character of 'aéb', but the 4th byte.
        test_scalar_function!(
            SparkLocate::new(),
            vec![utf8(Some("b")), utf8(Some("aéb"))],
            Ok(Some(3)),
            i32,
            DataType::Int32,
            Int32Array
        );
        test_scalar_function!(
            SparkLocate::new(),
            vec![utf8(Some("头")), utf8(Some("数据砖头"))],
            Ok(Some(4)),
            i32,
            DataType::Int32,
            Int32Array
        );
        // An astral-plane character counts as one character.
        test_scalar_function!(
            SparkLocate::new(),
            vec![utf8(Some("𝔸")), utf8(Some("a𝔸b"))],
            Ok(Some(2)),
            i32,
            DataType::Int32,
            Int32Array
        );
        test_scalar_function!(
            SparkLocate::new(),
            vec![utf8(Some("b")), utf8(Some("a𝔸b"))],
            Ok(Some(3)),
            i32,
            DataType::Int32,
            Int32Array
        );
    }

    #[test]
    fn test_locate_array_mixed_nulls() {
        let res = invoke_int32_array(
            vec![
                arr(StringArray::from(vec![
                    Some("aa"),
                    Some("aa"),
                    Some("aa"),
                    None,
                    Some("aa"),
                    Some("aa"),
                    Some(""),
                    Some("头"),
                ])),
                arr(StringArray::from(vec![
                    Some("aaads"),
                    Some("aaads"),
                    Some("aaads"),
                    Some("aaads"),
                    None,
                    Some("aaads"),
                    Some("abc"),
                    Some("数据砖头"),
                ])),
                arr(Int32Array::from(vec![
                    Some(1),
                    Some(2),
                    None,
                    Some(1),
                    Some(1),
                    Some(0),
                    Some(10),
                    Some(1),
                ])),
            ],
            8,
        );
        assert_eq!(
            res,
            Int32Array::from(vec![
                Some(1),
                Some(2),
                Some(0),
                None,
                None,
                Some(0),
                Some(1),
                Some(4),
            ])
        );
    }

    #[test]
    fn test_locate_large_utf8_and_view() {
        let res = invoke_int32_array(
            vec![
                arr(LargeStringArray::from(vec![Some("bar"), Some("z")])),
                arr(LargeStringArray::from(vec![Some("foobarbar"), Some("abc")])),
            ],
            2,
        );
        assert_eq!(res, Int32Array::from(vec![Some(4), Some(0)]));

        let res = invoke_int32_array(
            vec![
                arr(StringViewArray::from(vec![Some("bar"), Some("z")])),
                arr(StringViewArray::from(vec![Some("foobarbar"), Some("abc")])),
                arr(Int32Array::from(vec![Some(5), Some(1)])),
            ],
            2,
        );
        assert_eq!(res, Int32Array::from(vec![Some(7), Some(0)]));
    }

    #[test]
    fn test_locate_mixed_layouts() {
        // A Utf8 needle against a LargeUtf8 haystack (and vice versa) must
        // still work: both sides are unified to the widest layout.
        let res = invoke_int32_array(
            vec![
                utf8(Some("bar")),
                arr(LargeStringArray::from(vec![Some("foobarbar")])),
            ],
            1,
        );
        assert_eq!(res, Int32Array::from(vec![Some(4)]));

        let res = invoke_int32_array(
            vec![
                arr(LargeStringArray::from(vec![Some("bar")])),
                utf8(Some("foobarbar")),
            ],
            1,
        );
        assert_eq!(res, Int32Array::from(vec![Some(4)]));
    }

    #[test]
    fn test_return_field_nullable_only_through_substr_and_str() {
        let func = SparkLocate::new();
        let field = |name: &str, nullable: bool| {
            Arc::new(Field::new(name, DataType::Utf8, nullable))
        };
        let pos = Arc::new(Field::new("pos", DataType::Int32, true));
        // Only `pos` nullable: the result is NOT nullable.
        let out = func
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[
                    field("substr", false),
                    field("str", false),
                    Arc::clone(&pos),
                ],
                scalar_arguments: &[],
            })
            .unwrap();
        assert_eq!(out.data_type(), &DataType::Int32);
        assert!(!out.is_nullable());
        // `substr` nullable: the result is nullable.
        let out = func
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[
                    field("substr", true),
                    field("str", false),
                    Arc::clone(&pos),
                ],
                scalar_arguments: &[],
            })
            .unwrap();
        assert!(out.is_nullable());
        // `str` nullable: the result is nullable.
        let out = func
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[field("substr", false), field("str", true), pos],
                scalar_arguments: &[],
            })
            .unwrap();
        assert!(out.is_nullable());
        // Two-argument form: nullable through either string.
        let out = func
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[field("substr", false), field("str", false)],
                scalar_arguments: &[],
            })
            .unwrap();
        assert!(!out.is_nullable());
    }

    #[test]
    fn test_coerce_types() {
        let f = SparkLocate::new();
        assert_eq!(
            f.coerce_types(&[DataType::Utf8, DataType::Utf8]).unwrap(),
            vec![DataType::Utf8, DataType::Utf8]
        );
        assert_eq!(
            f.coerce_types(&[DataType::Utf8, DataType::LargeUtf8, DataType::Int64])
                .unwrap(),
            vec![DataType::Utf8, DataType::LargeUtf8, DataType::Int32]
        );
        // Numeric `substr`/`str` are cast to STRING, other integer `pos` to INT.
        assert_eq!(
            f.coerce_types(&[DataType::Int32, DataType::Int64, DataType::Int16])
                .unwrap(),
            vec![DataType::Utf8, DataType::Utf8, DataType::Int32]
        );
        assert!(f.coerce_types(&[DataType::Utf8]).is_err());
        assert!(
            f.coerce_types(&[
                DataType::Utf8,
                DataType::Utf8,
                DataType::Int32,
                DataType::Int32,
            ])
            .is_err()
        );
    }

    #[test]
    fn test_position_alias() {
        let func = SparkLocate::new();
        assert_eq!(func.aliases().len(), 1);
        assert_eq!(func.aliases()[0], "position");
        assert_eq!(func.name(), "locate");
    }
}
