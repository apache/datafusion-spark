// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use crate::function::conversion::cast::{SparkCastOptions, spark_cast};
use crate::function::nullability::{SparkNullability, spark_nullability};
use crate::{EvalMode, SparkTimeZone};
use arrow::array::{Array, ArrayRef, BooleanArray, Scalar};
use arrow::compute::kernels::cast::cast;
use arrow::compute::kernels::comparison::contains as arrow_contains;
use arrow::datatypes::{DataType, TimeUnit};
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, ScalarValue, exec_err, plan_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_macros::user_doc;

/// Spark's `Contains` is a null-intolerant `StringPredicate`, a `BinaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `contains` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#contains>
#[user_doc(
    doc_section(label = "String Functions"),
    description = "Returns true if `right` is found inside `left`. DataFusion's own `contains` takes only \
        strings; this one also accepts binary. When both arguments are binary the match is on bytes. \
        When one argument is a string and the other is binary, both are compared as bytes, which is \
        the same as Spark casting the binary to a string. Integer, boolean, date, timestamp and \
        decimal arguments are cast to a string first. A timestamp is written as \
        `yyyy-MM-dd HH:mm:ss[.fraction]` in the session time zone (`datafusion.execution.time_zone`, \
        UTC when unset). A decimal is written as Spark does with ANSI mode on \
        (`datafusion.execution.enable_ansi_mode`); with ANSI mode off the cast is not implemented \
        yet and the query fails. Other types are rejected at planning, including floating-point \
        arguments, which Spark casts to a string \
        (see https://github.com/apache/datafusion-spark/issues/347). The match is case-sensitive, and an empty `right` is found in every \
        value, including an empty `left`. Returns NULL if either input is NULL.",
    syntax_example = "contains(left, right)",
    sql_example = r#"```sql
> SELECT contains('Spark SQL', 'Spark');
true
> SELECT contains('Spark SQL', 'SPARK');
false
> SELECT contains(x'537061726b2053514c', x'537061726b');
true
```"#,
    argument(
        name = "left",
        description = "String or binary expression to search in. NULL returns NULL."
    ),
    argument(
        name = "right",
        description = "String or binary expression to search for. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkContains {
    signature: Signature,
}

impl Default for SparkContains {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkContains {
    pub fn new() -> Self {
        Self {
            // A timestamp is cast to a string in `datafusion.execution.time_zone`.
            signature: Signature::user_defined(Volatility::Stable),
        }
    }
}

/// How an argument type takes part in `contains`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Null,
    String,
    Binary,
}

/// Classifies an argument type, returning the type it is coerced to before
/// unification. Types Spark implicitly casts to a string become `Utf8`, either
/// because Arrow's string form matches Spark's or because `invoke_with_args`
/// casts them with Spark's CAST (see [`string_cast_source`]).
fn classify(name: &str, dt: &DataType) -> Result<(Kind, DataType)> {
    match dt {
        DataType::Null => Ok((Kind::Null, DataType::Null)),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            Ok((Kind::String, dt.clone()))
        }
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
            Ok((Kind::Binary, dt.clone()))
        }
        DataType::FixedSizeBinary(_) => Ok((Kind::Binary, DataType::Binary)),
        DataType::Dictionary(_, value) => classify(name, value),
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Boolean
        | DataType::Date32
        | DataType::Timestamp(_, _)
        | DataType::Decimal128(_, _) => Ok((Kind::String, DataType::Utf8)),
        other => plan_err!(
            "Unsupported Data Type: Spark `{name}` function expects STRING or BINARY arguments, got {other}"
        ),
    }
}

/// The type an argument keeps through `coerce_types` when `invoke_with_args`
/// casts it to a string with Spark's CAST, because Arrow's string form of it
/// differs from Spark's.
///
/// A timestamp is kept as microseconds, the only unit `spark_cast` takes and
/// Spark's own.
fn string_cast_source(dt: &DataType) -> Option<DataType> {
    match dt {
        DataType::Dictionary(_, value) => string_cast_source(value),
        DataType::Timestamp(_, tz) => {
            Some(DataType::Timestamp(TimeUnit::Microsecond, tz.clone()))
        }
        DataType::Decimal128(_, _) => Some(dt.clone()),
        _ => None,
    }
}

/// Whether `invoke_with_args` casts an argument of this type to a string.
fn needs_string_cast(dt: &DataType) -> bool {
    matches!(dt, DataType::Timestamp(_, _) | DataType::Decimal128(_, _))
}

/// The widest of two string (or two binary) types, so both sides of the Arrow
/// kernel have the same type.
fn unify(l: &DataType, r: &DataType, binary: bool) -> DataType {
    let (large, view, plain) = if binary {
        (
            DataType::LargeBinary,
            DataType::BinaryView,
            DataType::Binary,
        )
    } else {
        (DataType::LargeUtf8, DataType::Utf8View, DataType::Utf8)
    };
    let is = |t: &DataType| l == t || r == t;
    if is(&large) {
        large
    } else if is(&view) {
        view
    } else {
        plain
    }
}

impl ScalarUDFImpl for SparkContains {
    fn name(&self) -> &str {
        "contains"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [left, right] = take_function_args(self.name(), arg_types)?;
        let (l_kind, l_type) = classify(self.name(), left)?;
        let (r_kind, r_type) = classify(self.name(), right)?;

        // Spark matches bytes when both sides are binary. With a string and a
        // binary it casts the binary to a string, but a UTF8_BINARY string
        // compares as bytes too, so comparing both as binary gives the same
        // answer and does not fail on bytes that are not valid UTF-8.
        let target = if l_kind == Kind::Binary || r_kind == Kind::Binary {
            unify(&l_type, &r_type, true)
        } else {
            unify(&l_type, &r_type, false)
        };
        // An argument that is cast to a string later keeps its own type, and
        // `invoke_with_args` brings the string to the other side's type.
        let coerced =
            |arg: &DataType| string_cast_source(arg).unwrap_or_else(|| target.clone());
        Ok(vec![coerced(left), coerced(right)])
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    spark_nullability!(NULLABILITY, return_type);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [haystack, needle] = take_function_args(self.name(), args.args)?;
        let (haystack, needle) = cast_to_strings(haystack, needle, &args.config_options)?;
        spark_contains(&haystack, &needle)
    }
}

/// Casts a timestamp or decimal argument to a string with Spark's CAST rather
/// than Arrow's, whose output differs. The string is then cast to the type of
/// the other argument, which `coerce_types` chose for both sides, so that a
/// string compared with binary is compared as binary.
fn cast_to_strings(
    haystack: ColumnarValue,
    needle: ColumnarValue,
    config: &ConfigOptions,
) -> Result<(ColumnarValue, ColumnarValue)> {
    let haystack_cast = needs_string_cast(&haystack.data_type());
    let needle_cast = needs_string_cast(&needle.data_type());
    if !haystack_cast && !needle_cast {
        return Ok((haystack, needle));
    }

    let options = spark_cast_options(config);
    let to_string = |arg: ColumnarValue| spark_cast(arg, &DataType::Utf8, &options);
    match (haystack_cast, needle_cast) {
        (true, true) => Ok((to_string(haystack)?, to_string(needle)?)),
        (true, false) => {
            let haystack = match_type(to_string(haystack)?, &needle.data_type())?;
            Ok((haystack, needle))
        }
        _ => {
            let needle = match_type(to_string(needle)?, &haystack.data_type())?;
            Ok((haystack, needle))
        }
    }
}

/// The options of Spark's CAST for the session: its ANSI mode and, as
/// `spark_cast` writes a timestamp in it, its time zone
/// (`datafusion.execution.time_zone`, UTC when unset).
fn spark_cast_options(config: &ConfigOptions) -> SparkCastOptions {
    let timezone = config
        .execution
        .time_zone
        .as_ref()
        .map_or("UTC", |tz| tz.as_str());
    let options = SparkCastOptions::new(EvalMode::from_config(config));
    match SparkTimeZone::parse(timezone) {
        Ok(timezone) => options.with_timezone(timezone),
        Err(e) => options.without_timezone_because(e.to_string()),
    }
}

/// Casts a string to `target` when `target` is another string or binary type.
fn match_type(value: ColumnarValue, target: &DataType) -> Result<ColumnarValue> {
    match target {
        DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Utf8View
        | DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView => value.cast_to(target, None),
        _ => Ok(value),
    }
}

/// Evaluates `contains`, keeping a scalar needle (or haystack) as an Arrow
/// `Scalar` so the kernel can reuse its searcher across rows.
fn spark_contains(
    haystack: &ColumnarValue,
    needle: &ColumnarValue,
) -> Result<ColumnarValue> {
    match (haystack, needle) {
        (ColumnarValue::Array(h), ColumnarValue::Array(n)) => {
            let n = align(n, h.data_type())?;
            Ok(ColumnarValue::Array(Arc::new(arrow_contains(h, &n)?)))
        }
        (ColumnarValue::Array(h), ColumnarValue::Scalar(n)) => {
            if n.is_null() {
                return Ok(null_array(h.len()));
            }
            let n = Scalar::new(scalar_to_array(n, h.data_type())?);
            Ok(ColumnarValue::Array(Arc::new(arrow_contains(h, &n)?)))
        }
        (ColumnarValue::Scalar(h), ColumnarValue::Array(n)) => {
            if h.is_null() {
                return Ok(null_array(n.len()));
            }
            let h = Scalar::new(scalar_to_array(h, n.data_type())?);
            Ok(ColumnarValue::Array(Arc::new(arrow_contains(&h, n)?)))
        }
        (ColumnarValue::Scalar(h), ColumnarValue::Scalar(n)) => {
            if h.is_null() || n.is_null() {
                return Ok(ColumnarValue::Scalar(ScalarValue::Boolean(None)));
            }
            let h = h.to_array()?;
            let n = scalar_to_array(n, h.data_type())?;
            let result = arrow_contains(&Scalar::new(h), &Scalar::new(n))?;
            Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                &result, 0,
            )?))
        }
    }
}

fn null_array(len: usize) -> ColumnarValue {
    ColumnarValue::Array(Arc::new(BooleanArray::new_null(len)))
}

/// Materializes a scalar as a length-1 array of `target` type.
fn scalar_to_array(scalar: &ScalarValue, target: &DataType) -> Result<ArrayRef> {
    align(&scalar.to_array()?, target)
}

/// Casts `array` to `target` when the types differ. `coerce_types` gives both
/// sides the same type, so this only matters when the function is invoked
/// directly; it accepts string and binary types only.
fn align(array: &ArrayRef, target: &DataType) -> Result<ArrayRef> {
    if array.data_type() == target {
        return Ok(Arc::clone(array));
    }
    let is_supported = |dt: &DataType| {
        let dt = match dt {
            DataType::Dictionary(_, value) => value.as_ref(),
            dt => dt,
        };
        matches!(
            dt,
            DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Utf8View
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::BinaryView
        )
    };
    if !is_supported(array.data_type()) || !is_supported(target) {
        return exec_err!(
            "Unsupported Data Type: Spark `contains` function expects STRING or BINARY arguments, got {} and {}",
            target,
            array.data_type()
        );
    }
    Ok(cast(array, target)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        BinaryArray, BinaryViewArray, Decimal128Array, DictionaryArray, LargeBinaryArray,
        LargeStringArray, StringArray, StringViewArray, TimestampMicrosecondArray,
    };
    use arrow::datatypes::{Field, Int32Type};

    fn invoke(args: Vec<ColumnarValue>, number_rows: usize) -> Result<ColumnarValue> {
        invoke_with_config(args, number_rows, ConfigOptions::default())
    }

    fn invoke_with_config(
        args: Vec<ColumnarValue>,
        number_rows: usize,
        config: ConfigOptions,
    ) -> Result<ColumnarValue> {
        let arg_fields = args
            .iter()
            .enumerate()
            .map(|(i, a)| Arc::new(Field::new(format!("a{i}"), a.data_type(), true)))
            .collect();
        SparkContains::new().invoke_with_args(ScalarFunctionArgs {
            args,
            arg_fields,
            number_rows,
            return_field: Arc::new(Field::new("r", DataType::Boolean, true)),
            config_options: Arc::new(config),
        })
    }

    fn invoke_array(args: Vec<ColumnarValue>, number_rows: usize) -> BooleanArray {
        match invoke(args, number_rows).unwrap() {
            ColumnarValue::Array(a) => {
                a.as_any().downcast_ref::<BooleanArray>().unwrap().clone()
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

    #[test]
    fn test_contains_array_scalar() {
        let res = invoke_array(
            vec![
                arr(StringArray::from(vec![
                    Some("hello world"),
                    Some("foo bar"),
                    Some("testing"),
                    None,
                ])),
                utf8(Some("world")),
            ],
            4,
        );
        assert_eq!(
            res,
            BooleanArray::from(vec![Some(true), Some(false), Some(false), None])
        );
    }

    #[test]
    fn test_contains_array_array() {
        let res = invoke_array(
            vec![
                arr(StringArray::from(vec![
                    Some("hello world"),
                    Some("hello"),
                    None,
                    Some("abc"),
                    Some("abc"),
                ])),
                arr(StringArray::from(vec![
                    Some("world"),
                    Some(""),
                    Some("a"),
                    None,
                    Some("d"),
                ])),
            ],
            5,
        );
        assert_eq!(
            res,
            BooleanArray::from(vec![Some(true), Some(true), None, None, Some(false)])
        );
    }

    #[test]
    fn test_contains_scalar_scalar() {
        for (h, n, expected) in [
            (Some("hello world"), Some("world"), Some(true)),
            (Some("hello world"), Some("xyz"), Some(false)),
            (Some("Spark SQL"), Some("SPARK"), Some(false)),
            (Some(""), Some(""), Some(true)),
            (None, Some("a"), None),
            (Some("a"), None, None),
        ] {
            // number_rows > 1 must still produce a scalar result
            let res = invoke(vec![utf8(h), utf8(n)], 3).unwrap();
            match res {
                ColumnarValue::Scalar(s) => {
                    assert_eq!(s, ScalarValue::Boolean(expected), "{h:?} {n:?}")
                }
                ColumnarValue::Array(_) => panic!("expected scalar"),
            }
        }
    }

    #[test]
    fn test_contains_null_needle() {
        let res = invoke_array(
            vec![
                arr(StringArray::from(vec![
                    Some("hello world"),
                    Some("foo bar"),
                ])),
                utf8(None),
            ],
            2,
        );
        assert_eq!(res, BooleanArray::from(vec![None, None]));

        let res = invoke_array(
            vec![
                arr(StringArray::from(vec![
                    Some("hello world"),
                    Some("foo bar"),
                ])),
                ColumnarValue::Scalar(ScalarValue::Null),
            ],
            2,
        );
        assert_eq!(res, BooleanArray::from(vec![None, None]));
    }

    #[test]
    fn test_contains_empty_needle() {
        let res = invoke_array(
            vec![
                arr(StringArray::from(vec![Some("hello world"), Some("")])),
                utf8(Some("")),
            ],
            2,
        );
        assert_eq!(res, BooleanArray::from(vec![true, true]));
    }

    #[test]
    fn test_contains_scalar_array_null_haystack() {
        let res = invoke_array(
            vec![
                utf8(None),
                arr(StringArray::from(vec![
                    Some("hello world"),
                    Some("foo bar"),
                ])),
            ],
            2,
        );
        assert_eq!(res, BooleanArray::from(vec![None, None]));
    }

    #[test]
    fn test_contains_scalar_array() {
        let res = invoke_array(
            vec![
                utf8(Some("hello world")),
                arr(StringArray::from(vec![
                    Some("hello"),
                    Some("world"),
                    Some("foo"),
                    None,
                ])),
            ],
            4,
        );
        assert_eq!(
            res,
            BooleanArray::from(vec![Some(true), Some(true), Some(false), None])
        );
    }

    #[test]
    fn test_contains_scalar_large_utf8() {
        let res = invoke_array(
            vec![
                ColumnarValue::Scalar(ScalarValue::LargeUtf8(Some("abc".to_string()))),
                arr(LargeStringArray::from(vec![
                    Some("a"),
                    Some("bc"),
                    None,
                    Some(""),
                    Some("d"),
                ])),
            ],
            5,
        );
        assert_eq!(
            res,
            BooleanArray::from(vec![
                Some(true),
                Some(true),
                None,
                Some(true),
                Some(false)
            ])
        );
    }

    #[test]
    fn test_contains_scalar_utf8_view() {
        let res = invoke_array(
            vec![
                ColumnarValue::Scalar(ScalarValue::Utf8View(Some("abc".to_string()))),
                arr(StringViewArray::from(vec![
                    Some("a"),
                    Some("bc"),
                    None,
                    Some(""),
                    Some("d"),
                ])),
            ],
            5,
        );
        assert_eq!(
            res,
            BooleanArray::from(vec![
                Some(true),
                Some(true),
                None,
                Some(true),
                Some(false)
            ])
        );
    }

    #[test]
    fn test_contains_scalar_dictionary() {
        let haystack = ScalarValue::Dictionary(
            Box::new(DataType::Int32),
            Box::new(ScalarValue::Utf8(Some("abc".to_string()))),
        );
        let needle = DictionaryArray::<Int32Type>::from_iter(vec![
            Some("a"),
            Some("bc"),
            None,
            Some(""),
            Some("d"),
        ]);
        let res = invoke_array(vec![ColumnarValue::Scalar(haystack), arr(needle)], 5);
        assert_eq!(
            res,
            BooleanArray::from(vec![
                Some(true),
                Some(true),
                None,
                Some(true),
                Some(false)
            ])
        );
    }

    #[test]
    fn test_contains_array_scalar_large_utf8_haystack() {
        // A Utf8 needle is aligned to a LargeUtf8 haystack.
        let res = invoke_array(
            vec![
                arr(LargeStringArray::from(vec![Some("abc"), Some("xyz")])),
                utf8(Some("bc")),
            ],
            2,
        );
        assert_eq!(res, BooleanArray::from(vec![true, false]));
    }

    #[test]
    fn test_contains_scalar_array_empty() {
        let res = invoke_array(
            vec![
                utf8(Some("hello world")),
                arr(StringArray::from(Vec::<Option<&str>>::new())),
            ],
            0,
        );
        assert_eq!(res.len(), 0);
    }

    #[test]
    fn test_contains_binary() {
        let haystack: Vec<Option<&[u8]>> =
            vec![Some(b"Spark SQL"), Some(b"\x00\xff\x01"), Some(b""), None];
        let needle: Vec<Option<&[u8]>> =
            vec![Some(b"Spark"), Some(b"\xff"), Some(b""), Some(b"a")];
        let expected = BooleanArray::from(vec![Some(true), Some(true), Some(true), None]);

        let res = invoke_array(
            vec![
                arr(BinaryArray::from(haystack.clone())),
                arr(BinaryArray::from(needle.clone())),
            ],
            4,
        );
        assert_eq!(res, expected);

        let res = invoke_array(
            vec![
                arr(LargeBinaryArray::from(haystack.clone())),
                arr(LargeBinaryArray::from(needle.clone())),
            ],
            4,
        );
        assert_eq!(res, expected);

        let res = invoke_array(
            vec![
                arr(BinaryViewArray::from(haystack.clone())),
                arr(BinaryViewArray::from(needle)),
            ],
            4,
        );
        assert_eq!(res, expected);

        let res = invoke_array(
            vec![
                arr(BinaryArray::from(haystack)),
                ColumnarValue::Scalar(ScalarValue::Binary(Some(b"\xff".to_vec()))),
            ],
            4,
        );
        assert_eq!(
            res,
            BooleanArray::from(vec![Some(false), Some(true), Some(false), None])
        );

        let res = invoke(
            vec![
                ColumnarValue::Scalar(ScalarValue::Binary(Some(b"Spark SQL".to_vec()))),
                ColumnarValue::Scalar(ScalarValue::Binary(Some(b"SQL".to_vec()))),
            ],
            2,
        )
        .unwrap();
        assert!(matches!(
            res,
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
        ));
    }

    #[test]
    fn test_coerce_types() {
        let f = SparkContains::new();
        let c = |l: DataType, r: DataType| f.coerce_types(&[l, r]).unwrap();
        assert_eq!(
            c(DataType::Utf8, DataType::Utf8),
            vec![DataType::Utf8, DataType::Utf8]
        );
        assert_eq!(
            c(DataType::Utf8, DataType::LargeUtf8),
            vec![DataType::LargeUtf8, DataType::LargeUtf8]
        );
        assert_eq!(
            c(DataType::Utf8View, DataType::Null),
            vec![DataType::Utf8View, DataType::Utf8View]
        );
        assert_eq!(
            c(DataType::Binary, DataType::Utf8),
            vec![DataType::Binary, DataType::Binary]
        );
        assert_eq!(
            c(DataType::Utf8, DataType::BinaryView),
            vec![DataType::BinaryView, DataType::BinaryView]
        );
        assert_eq!(
            c(DataType::Int64, DataType::Int32),
            vec![DataType::Utf8, DataType::Utf8]
        );
        assert_eq!(
            c(DataType::Null, DataType::Null),
            vec![DataType::Utf8, DataType::Utf8]
        );
        assert!(
            f.coerce_types(&[DataType::Float64, DataType::Utf8])
                .is_err()
        );
        assert!(f.coerce_types(&[DataType::Utf8]).is_err());
    }

    #[test]
    fn test_coerce_types_keeps_timestamp_and_decimal() {
        let f = SparkContains::new();
        let c = |l: DataType, r: DataType| f.coerce_types(&[l, r]).unwrap();
        let micros = |tz: Option<&str>| {
            DataType::Timestamp(TimeUnit::Microsecond, tz.map(Into::into))
        };
        let decimal = DataType::Decimal128(10, 8);

        // A timestamp is kept, in microseconds, to be cast with Spark's CAST.
        assert_eq!(
            c(
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                DataType::Utf8
            ),
            vec![micros(None), DataType::Utf8]
        );
        assert_eq!(
            c(DataType::Utf8, micros(Some("UTC"))),
            vec![DataType::Utf8, micros(Some("UTC"))]
        );
        assert_eq!(
            c(micros(Some("UTC")), micros(None)),
            vec![micros(Some("UTC")), micros(None)]
        );
        // The other side takes the type the string meets: binary here, and the
        // wider string type there.
        assert_eq!(
            c(micros(None), DataType::Binary),
            vec![micros(None), DataType::Binary]
        );
        assert_eq!(
            c(decimal.clone(), DataType::LargeUtf8),
            vec![decimal.clone(), DataType::LargeUtf8]
        );
        assert_eq!(
            c(DataType::Null, decimal.clone()),
            vec![DataType::Utf8, decimal.clone()]
        );
        assert_eq!(
            c(decimal.clone(), DataType::Int32),
            vec![decimal, DataType::Utf8]
        );

        // Floating-point arguments are still rejected.
        assert!(f.coerce_types(&[micros(None), DataType::Float64]).is_err());
        assert!(
            f.coerce_types(&[DataType::Float32, DataType::Utf8])
                .is_err()
        );
    }

    /// 2024-01-15 12:30:45.12 UTC, in microseconds since the epoch.
    const MICROS: i64 = 1_705_321_845_120_000;

    #[test]
    fn test_contains_timestamp_ntz() {
        let haystack = || arr(TimestampMicrosecondArray::from(vec![Some(MICROS), None]));
        // A timestamp is written with a space and without trailing zeros of
        // its fraction.
        for (needle, expected) in [
            ("2024-01-15 12:30:45.12", Some(true)),
            (" ", Some(true)),
            (".120", Some(false)),
            ("T", Some(false)),
        ] {
            let res = invoke_array(vec![haystack(), utf8(Some(needle))], 2);
            assert_eq!(
                res,
                BooleanArray::from(vec![expected, None]),
                "needle {needle:?}"
            );
        }

        // A timestamp needle, and a column of needles
        let res = invoke_array(
            vec![
                utf8(Some("on 2024-01-15 12:30:45.12 UTC")),
                arr(TimestampMicrosecondArray::from(vec![Some(MICROS), None])),
            ],
            2,
        );
        assert_eq!(res, BooleanArray::from(vec![Some(true), None]));

        // Both arguments are timestamps
        let res = invoke(
            vec![
                ColumnarValue::Scalar(ScalarValue::TimestampMicrosecond(
                    Some(MICROS),
                    None,
                )),
                ColumnarValue::Scalar(ScalarValue::TimestampMicrosecond(
                    Some(MICROS),
                    None,
                )),
            ],
            3,
        )
        .unwrap();
        assert!(matches!(
            res,
            ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
        ));
    }

    #[test]
    fn test_contains_timestamp_in_session_timezone() {
        let haystack = || {
            arr(TimestampMicrosecondArray::from(vec![Some(MICROS)]).with_timezone("UTC"))
        };
        let in_timezone = |timezone: &str, needle: &str| {
            let mut config = ConfigOptions::default();
            config.execution.time_zone = Some(timezone.parse().unwrap());
            match invoke_with_config(vec![haystack(), utf8(Some(needle))], 1, config)
                .unwrap()
            {
                ColumnarValue::Array(a) => {
                    a.as_any().downcast_ref::<BooleanArray>().unwrap().value(0)
                }
                ColumnarValue::Scalar(s) => panic!("expected array, got {s:?}"),
            }
        };
        assert!(in_timezone("UTC", "12:30:45.12"));
        assert!(in_timezone("Asia/Tokyo", "21:30:45.12"));
        assert!(!in_timezone("Asia/Tokyo", "12:30"));
        assert!(in_timezone("America/New_York", "2024-01-15 07:30:45.12"));
    }

    #[test]
    fn test_contains_timestamp_with_binary() {
        // A timestamp and binary are compared as bytes, so the string form of
        // the timestamp is cast to binary.
        let res = invoke_array(
            vec![
                arr(TimestampMicrosecondArray::from(vec![Some(MICROS)])),
                ColumnarValue::Scalar(ScalarValue::Binary(Some(b"45.12".to_vec()))),
            ],
            1,
        );
        assert_eq!(res, BooleanArray::from(vec![true]));

        let res = invoke_array(
            vec![
                ColumnarValue::Scalar(ScalarValue::LargeBinary(Some(b"45.12".to_vec()))),
                arr(TimestampMicrosecondArray::from(vec![Some(MICROS)])),
            ],
            1,
        );
        assert_eq!(res, BooleanArray::from(vec![false]));
    }

    #[test]
    fn test_contains_decimal() {
        // 0.0000001 as DECIMAL(10,8). Spark writes it as '0.00000010' with ANSI
        // mode on, and as '1.0E-7' with it off.
        let haystack = || {
            arr(Decimal128Array::from(vec![Some(10), None])
                .with_precision_and_scale(10, 8)
                .unwrap())
        };
        let mut ansi = ConfigOptions::default();
        ansi.execution.enable_ansi_mode = true;
        for (needle, expected) in [("0.00000010", true), ("E", false), (".0000001", true)]
        {
            let res =
                invoke_with_config(vec![haystack(), utf8(Some(needle))], 2, ansi.clone())
                    .unwrap();
            let ColumnarValue::Array(res) = res else {
                panic!("expected array")
            };
            assert_eq!(
                res.as_any().downcast_ref::<BooleanArray>().unwrap(),
                &BooleanArray::from(vec![Some(expected), None]),
                "needle {needle:?}"
            );
        }

        // With ANSI mode off the cast is not ported yet. It fails rather than
        // fall back on Arrow's different text.
        let err = invoke(vec![haystack(), utf8(Some("E"))], 2).unwrap_err();
        assert!(
            err.to_string().contains("not implemented yet"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_contains_invalid_type_error() {
        let err = invoke(
            vec![
                ColumnarValue::Scalar(ScalarValue::Int32(Some(123))),
                arr(StringArray::from(vec![Some("1")])),
            ],
            1,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("expects STRING or BINARY"),
            "unexpected error: {err}"
        );
    }
}
