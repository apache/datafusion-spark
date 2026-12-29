// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use crate::function::nullability::{SparkNullability, spark_nullability};
use arrow::array::{
    Array, ArrayAccessor, ArrayBuilder, ArrayRef, AsArray, BinaryViewBuilder,
    GenericBinaryBuilder, Int32Array, Int64Array, OffsetSizeTrait,
};
use arrow::datatypes::{DataType, FieldRef};
use datafusion_common::cast::{as_int32_array, as_int64_array};
use datafusion_common::{Result, ScalarValue, exec_err, plan_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_functions::unicode::lpad::LPadFunc;
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

/// Spark's `LPad` is a null-intolerant expression: a NULL in any argument
/// returns NULL.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `lpad` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#lpad>
#[user_doc(
    doc_section(label = "String Functions"),
    description = "Returns `str` left-padded with `pad` to a length of `len`. \
        If `str` is longer than `len`, it is truncated to its first `len` \
        characters. A `len` of 0 or less returns an empty string, and an \
        empty `pad` never pads. Length is counted in characters (UTF-8 \
        code points) for strings, so a 4-byte character counts as one, and \
        in bytes for binary input. Binary input uses the binary form when \
        there is no `pad` or `pad` is also binary, with a default pad of \
        the zero byte; a negative `len` is an error for binary input. \
        Mixed string and binary arguments use the string form. The default \
        `pad` is a single space. NULL returns NULL.",
    syntax_example = "lpad(str, len[, pad])",
    sql_example = r#"```sql
> SELECT lpad('hi', 5, '??');
???hi
> SELECT lpad('hi', 5);
   hi
> SELECT lpad('hi', 1, '??');
h
> SELECT lpad('hi', 5, 'xy');
xyxhi
> SELECT lpad('hi', -5, 'xy');
-- empty string
> SELECT hex(lpad(unhex('aabb'), 5));
000000AABB
```"#,
    argument(
        name = "str",
        description = "String or binary expression to pad. Other atomic values are \
            cast to a string first. NULL returns NULL."
    ),
    argument(
        name = "len",
        description = "Integer target length, in characters for strings and in \
            bytes for binary input. A value of 0 or less returns an empty \
            string for string input; for binary input a negative value is an \
            error. NULL returns NULL."
    ),
    argument(
        name = "pad",
        description = "Optional string or binary expression to pad with, repeated and \
            cut short as needed. Defaults to a single space for strings and \
            to the zero byte for binary input. An empty pad never pads. NULL \
            returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkLPad {
    signature: Signature,
}

impl Default for SparkLPad {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkLPad {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

/// Whether an argument takes part in `lpad` as a string or as binary.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Null,
    String,
    Binary,
}

/// Classifies an argument type, returning the type it is coerced to before
/// unification. Atomic values Spark implicitly casts to a string become `Utf8`.
fn classify(param: &str, dt: &DataType) -> Result<(Kind, DataType)> {
    match dt {
        DataType::Null => Ok((Kind::Null, DataType::Null)),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            Ok((Kind::String, dt.clone()))
        }
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => {
            Ok((Kind::Binary, dt.clone()))
        }
        DataType::FixedSizeBinary(_) => Ok((Kind::Binary, DataType::Binary)),
        DataType::Dictionary(_, value) => classify(param, value),
        t if t.is_numeric()
            || matches!(
                t,
                DataType::Boolean
                    | DataType::Date32
                    | DataType::Date64
                    | DataType::Timestamp(_, _)
                    | DataType::Time32(_)
                    | DataType::Time64(_)
            ) =>
        {
            Ok((Kind::String, DataType::Utf8))
        }
        other => plan_err!(
            "Unsupported Data Type: Spark `lpad` function expects a STRING or BINARY \
             {param} argument, got {other}"
        ),
    }
}

/// The `len` argument, coerced to INT as Spark's `ImplicitCastInputTypes` does.
fn coerce_len(dt: &DataType) -> Result<DataType> {
    match dt {
        DataType::Null => Ok(DataType::Int32),
        DataType::Dictionary(_, value) => coerce_len(value),
        t if t.is_integer() || t.is_floating() || t.is_decimal() => Ok(DataType::Int32),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Ok(DataType::Int32),
        other => plan_err!(
            "Unsupported Data Type: Spark `lpad` function expects an INT `len` \
             argument, got {other}"
        ),
    }
}

/// The widest of two string types, so both sides of the kernel have the same type.
fn unify_string(l: &DataType, r: &DataType) -> DataType {
    if l == &DataType::LargeUtf8 || r == &DataType::LargeUtf8 {
        DataType::LargeUtf8
    } else if l == &DataType::Utf8View || r == &DataType::Utf8View {
        DataType::Utf8View
    } else {
        DataType::Utf8
    }
}

/// The widest of two binary types, so both sides of the kernel have the same type.
fn unify_binary(l: &DataType, r: &DataType) -> DataType {
    if l == &DataType::LargeBinary || r == &DataType::LargeBinary {
        DataType::LargeBinary
    } else if l == &DataType::BinaryView || r == &DataType::BinaryView {
        DataType::BinaryView
    } else {
        DataType::Binary
    }
}

impl ScalarUDFImpl for SparkLPad {
    fn name(&self) -> &str {
        "lpad"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if arg_types.len() < 2 || arg_types.len() > 3 {
            return plan_err!(
                "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION] The `lpad` requires 2 or 3 \
                 parameters but the actual number is {}. Please, refer to \
                 'https://spark.apache.org/docs/latest/sql-ref-functions.html' \
                 for a fix. SQLSTATE: 42605",
                arg_types.len()
            );
        }
        let (str_kind, str_type) = classify("str", &arg_types[0])?;
        let (pad_kind, pad_type) = match arg_types.get(2) {
            Some(t) => {
                let (kind, ty) = classify("pad", t)?;
                (Some(kind), Some(ty))
            }
            None => (None, None),
        };
        // The binary form is used only when `str` is binary and there is no
        // `pad` or `pad` is also binary. Every other combination uses the
        // string form, with binary arguments cast to strings.
        let binary_form =
            str_kind == Kind::Binary && pad_kind.is_none_or(|k| k == Kind::Binary);
        let str_target = if binary_form {
            match pad_type {
                Some(ref p) => unify_binary(&str_type, p),
                None => str_type.clone(),
            }
        } else {
            let str_as_string = if str_kind == Kind::String {
                str_type.clone()
            } else {
                DataType::Utf8
            };
            let pad_as_string = match (&pad_kind, &pad_type) {
                (Some(Kind::String), Some(t)) => t.clone(),
                _ => DataType::Utf8,
            };
            unify_string(&str_as_string, &pad_as_string)
        };
        let mut targets = vec![str_target.clone(), coerce_len(&arg_types[1])?];
        if arg_types.len() == 3 {
            targets.push(str_target);
        }
        Ok(targets)
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        datafusion_common::internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(NULLABILITY.return_field(
            self.name(),
            args.arg_fields[0].data_type().clone(),
            args.arg_fields,
        ))
    }

    spark_nullability!(NULLABILITY);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let ScalarFunctionArgs {
            args: mut arg_values,
            mut arg_fields,
            number_rows,
            return_field,
            config_options,
        } = args;
        if arg_values.len() < 2 || arg_values.len() > 3 {
            return exec_err!(
                "lpad was called with {} arguments. It requires at least 2 and \
                 at most 3.",
                arg_values.len()
            );
        }
        // The binary form is used only when `str` is binary and there is no
        // `pad` or `pad` is also binary. Every other combination uses the
        // string form.
        let binary_form = arg_values[0].data_type().is_binary()
            && arg_values
                .get(2)
                .is_none_or(|pad| pad.data_type().is_binary());
        if binary_form {
            // The binary kernel reads `len` as INT.
            arg_values[1] = arg_values[1].cast_to(&DataType::Int32, None)?;
            arg_fields[1] = Arc::new(
                arg_fields[1]
                    .as_ref()
                    .clone()
                    .with_data_type(DataType::Int32),
            );
            let func_args = ScalarFunctionArgs {
                args: arg_values,
                arg_fields,
                number_rows,
                return_field,
                config_options,
            };
            let binary_lpad = make_scalar_function(spark_binary_lpad, vec![]);
            return binary_lpad(&func_args.args);
        }
        // Mixed string and binary arguments use the string form, so a binary
        // argument is cast to the string type the planner chose for it.
        for idx in [0, 2] {
            if let (Some(arg), Some(field)) =
                (arg_values.get_mut(idx), arg_fields.get(idx))
            {
                let target = field.data_type();
                if &arg.data_type() != target {
                    *arg = arg.cast_to(target, None)?;
                }
            }
        }
        // DataFusion's `lpad` takes its length as BIGINT, so the INT length is
        // widened first. It counts code points, clamps a negative length to 0,
        // truncates to the first `len` characters and leaves the input unchanged
        // for an empty fill, which is Spark's string semantics; only the binary
        // form needs a kernel of its own.
        arg_values[1] = arg_values[1].cast_to(&DataType::Int64, None)?;
        // DataFusion's `lpad` kernel sizes its output from the raw lengths
        // before clamping them, so a negative array length overflows its
        // capacity (`len as usize`); clamp negatives to 0 first. Spark
        // returns an empty string for those rows anyway.
        arg_values[1] = match &arg_values[1] {
            ColumnarValue::Scalar(ScalarValue::Int64(Some(len))) => {
                ColumnarValue::Scalar(ScalarValue::Int64(Some((*len).max(0))))
            }
            ColumnarValue::Array(array) => {
                let len_array = as_int64_array(array)?;
                let clamped: Int64Array =
                    len_array.iter().map(|v| v.map(|len| len.max(0))).collect();
                ColumnarValue::Array(Arc::new(clamped))
            }
            other => other.clone(),
        };
        arg_fields[1] = Arc::new(
            arg_fields[1]
                .as_ref()
                .clone()
                .with_data_type(DataType::Int64),
        );
        // DataFusion's `lpad` kernel always builds a `Utf8` (or `LargeUtf8`)
        // array, even for `Utf8View` input, so cast the result back to the
        // type the planner chose for the first argument.
        let return_type = return_field.data_type().clone();
        let func_args = ScalarFunctionArgs {
            args: arg_values,
            arg_fields,
            number_rows,
            return_field,
            config_options,
        };
        let result = LPadFunc::new().invoke_with_args(func_args)?;
        if result.data_type() == return_type {
            Ok(result)
        } else {
            result.cast_to(&return_type, None)
        }
    }
}

/// Left-pads one binary value to `len` bytes, repeating `pad` cyclically.
/// Mirrors Spark's `ByteArray.lpad`: a `len` of 0 returns empty bytes, an
/// empty `pad` returns the first `min(len, bytes.length)` bytes, and the
/// default pad is the zero byte. Spark throws a raw
/// `java.lang.NegativeArraySizeException` for a negative `len`; there is no
/// error condition for it, so this raises an execution error instead.
fn pad_bytes(value: &[u8], len: i32, pad: &[u8]) -> Result<Vec<u8>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if len < 0 {
        return exec_err!(
            "lpad: negative length {len} for binary input; Spark throws \
             NegativeArraySizeException"
        );
    }
    let len = len as usize;
    if value.len() >= len {
        return Ok(value[..len].to_vec());
    }
    if pad.is_empty() {
        return Ok(value.to_vec());
    }
    let mut out = Vec::with_capacity(len);
    let mut remaining = len - value.len();
    while remaining >= pad.len() {
        out.extend_from_slice(pad);
        remaining -= pad.len();
    }
    out.extend_from_slice(&pad[..remaining]);
    out.extend_from_slice(value);
    Ok(out)
}

/// The binary kernel, generic over the binary array layout. `pad` is `None`
/// when the call has two arguments, which pads with the zero byte.
fn spark_binary_lpad(args: &[ArrayRef]) -> Result<ArrayRef> {
    let len_array = as_int32_array(&args[1])?;
    match args[0].data_type() {
        DataType::Binary => binary_lpad_generic(
            &args[0].as_binary::<i32>(),
            len_array,
            args.get(2).map(|a| a.as_binary::<i32>()).as_ref(),
            GenericBinaryBuilder::<i32>::new(),
        ),
        DataType::LargeBinary => binary_lpad_generic(
            &args[0].as_binary::<i64>(),
            len_array,
            args.get(2).map(|a| a.as_binary::<i64>()).as_ref(),
            GenericBinaryBuilder::<i64>::new(),
        ),
        DataType::BinaryView => binary_lpad_generic(
            &args[0].as_binary_view(),
            len_array,
            args.get(2).map(|a| a.as_binary_view()).as_ref(),
            BinaryViewBuilder::new(),
        ),
        other => exec_err!(
            "Unsupported data type {other:?} for function lpad, expected Binary, \
             LargeBinary or BinaryView."
        ),
    }
}

/// Appends `NULL` for a NULL in any argument, as `lpad` is null-intolerant.
trait BinaryPadBuilder: ArrayBuilder {
    fn append_value(&mut self, value: &[u8]);
    fn append_null(&mut self);
}

impl<O: OffsetSizeTrait> BinaryPadBuilder for GenericBinaryBuilder<O> {
    fn append_value(&mut self, value: &[u8]) {
        GenericBinaryBuilder::append_value(self, value);
    }
    fn append_null(&mut self) {
        GenericBinaryBuilder::append_null(self);
    }
}

impl BinaryPadBuilder for BinaryViewBuilder {
    fn append_value(&mut self, value: &[u8]) {
        BinaryViewBuilder::append_value(self, value);
    }
    fn append_null(&mut self) {
        BinaryViewBuilder::append_null(self);
    }
}

fn binary_lpad_generic<'a, A, B>(
    str_array: &A,
    len_array: &Int32Array,
    pad_array: Option<&A>,
    mut builder: B,
) -> Result<ArrayRef>
where
    A: ArrayAccessor<Item = &'a [u8]>,
    B: BinaryPadBuilder,
{
    for i in 0..str_array.len() {
        if str_array.is_null(i)
            || len_array.is_null(i)
            || pad_array.is_some_and(|p| p.is_null(i))
        {
            builder.append_null();
            continue;
        }
        let padded = pad_bytes(
            str_array.value(i),
            len_array.value(i),
            pad_array.map_or(&[0u8] as &[u8], |p| p.value(i)),
        )?;
        builder.append_value(&padded);
    }
    Ok(builder.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{BinaryArray, LargeStringArray, StringArray, StringViewArray};
    use arrow::datatypes::Field;
    use datafusion_common::ScalarValue;
    use datafusion_common::config::ConfigOptions;
    use datafusion_expr::{ReturnFieldArgs, ScalarFunctionArgs};

    /// Invokes `lpad` with argument fields built from the coerced types.
    /// The planner would normally coerce the types first; this helper does
    /// the same, so mixed string/binary arguments reach the string form.
    fn invoke_coerced(
        args: Vec<ColumnarValue>,
        number_rows: usize,
    ) -> Result<ColumnarValue> {
        let func = SparkLPad::new();
        let types: Vec<DataType> = args.iter().map(|a| a.data_type()).collect();
        let coerced = func.coerce_types(&types)?;
        let arg_fields: Vec<FieldRef> = coerced
            .iter()
            .enumerate()
            .map(|(i, t)| Arc::new(Field::new(format!("a{i}"), t.clone(), true)))
            .collect();
        let scalar_arguments: Vec<Option<&ScalarValue>> = args
            .iter()
            .map(|a| match a {
                ColumnarValue::Scalar(s) => Some(s),
                ColumnarValue::Array(_) => None,
            })
            .collect();
        let return_field = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &arg_fields,
            scalar_arguments: &scalar_arguments,
        })?;
        func.invoke_with_args(ScalarFunctionArgs {
            args,
            arg_fields,
            number_rows,
            return_field,
            config_options: Arc::new(ConfigOptions::default()),
        })
    }

    #[test]
    fn test_coerce_types() {
        let f = SparkLPad::new();
        let c = |types: &[DataType]| f.coerce_types(types).unwrap();
        assert_eq!(
            c(&[DataType::Utf8, DataType::Int32]),
            vec![DataType::Utf8, DataType::Int32]
        );
        assert_eq!(
            c(&[DataType::Utf8, DataType::Int64]),
            vec![DataType::Utf8, DataType::Int32]
        );
        assert_eq!(
            c(&[DataType::Binary, DataType::Int32]),
            vec![DataType::Binary, DataType::Int32]
        );
        assert_eq!(
            c(&[DataType::Binary, DataType::Int32, DataType::Binary]),
            vec![DataType::Binary, DataType::Int32, DataType::Binary]
        );
        assert_eq!(
            c(&[DataType::Binary, DataType::Int32, DataType::Utf8]),
            vec![DataType::Utf8, DataType::Int32, DataType::Utf8]
        );
        assert_eq!(
            c(&[DataType::Utf8, DataType::Int32, DataType::Binary]),
            vec![DataType::Utf8, DataType::Int32, DataType::Utf8]
        );
        assert_eq!(
            c(&[DataType::Utf8, DataType::Int32, DataType::LargeUtf8]),
            vec![DataType::LargeUtf8, DataType::Int32, DataType::LargeUtf8]
        );
        assert_eq!(
            c(&[DataType::LargeBinary, DataType::Int32, DataType::Binary]),
            vec![
                DataType::LargeBinary,
                DataType::Int32,
                DataType::LargeBinary
            ]
        );
        assert_eq!(
            c(&[DataType::Int64, DataType::Int32]),
            vec![DataType::Utf8, DataType::Int32]
        );
        assert_eq!(
            c(&[DataType::Null, DataType::Null]),
            vec![DataType::Utf8, DataType::Int32]
        );
        assert!(f.coerce_types(&[DataType::Utf8]).is_err());
        assert!(
            f.coerce_types(&[
                DataType::Utf8,
                DataType::Int32,
                DataType::Utf8,
                DataType::Utf8
            ])
            .is_err()
        );
        assert!(
            f.coerce_types(&[
                DataType::List(Arc::new(Field::new("i", DataType::Int32, true))),
                DataType::Int32
            ])
            .is_err()
        );
    }

    #[test]
    fn test_return_field_follows_first_argument() -> Result<()> {
        let func = SparkLPad::new();
        for (input, nullable, expected) in [
            (DataType::Utf8, true, DataType::Utf8),
            (DataType::LargeUtf8, false, DataType::LargeUtf8),
            (DataType::Binary, true, DataType::Binary),
            (DataType::BinaryView, false, DataType::BinaryView),
        ] {
            let fields = vec![
                Arc::new(Field::new("str", input, nullable)),
                Arc::new(Field::new("len", DataType::Int32, false)),
            ];
            let out = func.return_field_from_args(ReturnFieldArgs {
                arg_fields: &fields,
                scalar_arguments: &[None, None],
            })?;
            assert_eq!(out.data_type(), &expected);
            assert_eq!(out.is_nullable(), nullable);
        }
        Ok(())
    }

    #[test]
    fn test_lpad_string() -> Result<()> {
        let cases = vec![
            ("hi", 5, Some("??"), "???hi"),
            ("hi", 1, Some("??"), "h"),
            ("hi", 5, Some("xy"), "xyxhi"),
            ("hi", -5, Some("xy"), ""),
            ("hi", 5, Some(""), "hi"),
            ("", 7, Some("?????"), "???????"),
            ("数据砖头", 3, Some("????"), "数据砖"),
            ("数据砖头", 6, Some("孙行者"), "孙行数据砖头"),
            ("数据砖头", 12, Some("孙行者"), "孙行者孙行者孙行数据砖头"),
            ("数据砖头", -10, Some(""), ""),
            // `e` + combining acute accent counts as two characters.
            ("e\u{301}", 3, Some("x"), "xe\u{301}"),
        ];
        let str_values: Vec<Option<&str>> = cases.iter().map(|c| Some(c.0)).collect();
        let len_values: Vec<i32> = cases.iter().map(|c| c.1).collect();
        let pad_values: Vec<Option<&str>> = cases.iter().map(|c| c.2).collect();
        let expected: Vec<Option<&str>> = cases.iter().map(|c| Some(c.3)).collect();
        let result = invoke_coerced(
            vec![
                ColumnarValue::Array(Arc::new(StringArray::from(str_values))),
                ColumnarValue::Array(Arc::new(Int32Array::from(len_values))),
                ColumnarValue::Array(Arc::new(StringArray::from(pad_values))),
            ],
            11,
        )?
        .into_array(11)?;
        let result = result.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(result, &StringArray::from(expected));
        // The two-argument form pads with a single space by default.
        let result = invoke_coerced(
            vec![
                ColumnarValue::Array(Arc::new(StringArray::from(vec![
                    Some("hi"),
                    Some("hello"),
                ]))),
                ColumnarValue::Array(Arc::new(Int32Array::from(vec![5, 2]))),
            ],
            2,
        )?
        .into_array(2)?;
        let result = result.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(result, &StringArray::from(vec![Some("   hi"), Some("he")]));
        Ok(())
    }

    #[test]
    fn test_lpad_string_view_and_large_utf8() -> Result<()> {
        let result = invoke_coerced(
            vec![
                ColumnarValue::Array(Arc::new(StringViewArray::from(vec![
                    Some("hi"),
                    Some("数据砖头"),
                ]))),
                ColumnarValue::Array(Arc::new(Int32Array::from(vec![5, 6]))),
                ColumnarValue::Array(Arc::new(StringViewArray::from(vec![
                    Some("??"),
                    Some("孙行者"),
                ]))),
            ],
            2,
        )?
        .into_array(2)?;
        let result = result.as_any().downcast_ref::<StringViewArray>().unwrap();
        assert_eq!(
            result,
            &StringViewArray::from(vec![Some("???hi"), Some("孙行数据砖头")])
        );
        let result = invoke_coerced(
            vec![
                ColumnarValue::Array(Arc::new(LargeStringArray::from(vec![Some("hi")]))),
                ColumnarValue::Array(Arc::new(Int32Array::from(vec![5]))),
                ColumnarValue::Array(Arc::new(LargeStringArray::from(vec![Some("??")]))),
            ],
            1,
        )?
        .into_array(1)?;
        let result = result.as_any().downcast_ref::<LargeStringArray>().unwrap();
        assert_eq!(result, &LargeStringArray::from(vec![Some("???hi")]));
        Ok(())
    }

    #[test]
    fn test_lpad_null_intolerant() -> Result<()> {
        let result = invoke_coerced(
            vec![
                ColumnarValue::Array(Arc::new(StringArray::from(vec![
                    None,
                    Some("hi"),
                    Some("hi"),
                ]))),
                ColumnarValue::Array(Arc::new(Int32Array::from(vec![5, 5, 5]))),
                ColumnarValue::Array(Arc::new(StringArray::from(vec![
                    Some("??"),
                    None,
                    Some("??"),
                ]))),
            ],
            3,
        )?
        .into_array(3)?;
        let result = result.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(
            result,
            &StringArray::from(vec![None::<&str>, None, Some("???hi")])
        );
        // A NULL length returns NULL too.
        let result = invoke_coerced(
            vec![
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("hi".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Int32(None)),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("??".to_string()))),
            ],
            1,
        )?;
        let result = result.into_array(1)?;
        let result = result.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(result, &StringArray::from(vec![None::<&str>]));
        Ok(())
    }

    #[test]
    fn test_lpad_binary() -> Result<()> {
        // The three-argument form, with an explicit pad. A NULL pad is not
        // tested here: `lpad` is null-intolerant, so a NULL pad returns
        // NULL (see `test_lpad_binary_null_intolerant`); the two-argument
        // form below is what pads with the zero byte.
        let cases = [
            (
                vec![0xaa, 0xbb],
                5,
                vec![0x11, 0x22],
                vec![0x11, 0x22, 0x11, 0xaa, 0xbb],
            ),
            (
                vec![0xaa],
                6,
                vec![0x1f, 0x2e],
                vec![0x1f, 0x2e, 0x1f, 0x2e, 0x1f, 0xaa],
            ),
            (vec![0xaa, 0xbb, 0xcc], 6, vec![], vec![0xaa, 0xbb, 0xcc]),
            (vec![0xaa, 0xbb], 1, vec![], vec![0xaa]),
        ];
        let str_values: Vec<Option<&[u8]>> =
            cases.iter().map(|c| Some(c.0.as_slice())).collect();
        let len_values: Vec<i32> = cases.iter().map(|c| c.1).collect();
        let pad_values: Vec<Option<&[u8]>> =
            cases.iter().map(|c| Some(c.2.as_slice())).collect();
        let expected: Vec<Option<&[u8]>> =
            cases.iter().map(|c| Some(c.3.as_slice())).collect();
        let result = invoke_coerced(
            vec![
                ColumnarValue::Array(Arc::new(BinaryArray::from(str_values))),
                ColumnarValue::Array(Arc::new(Int32Array::from(len_values))),
                ColumnarValue::Array(Arc::new(BinaryArray::from(pad_values))),
            ],
            4,
        )?
        .into_array(4)?;
        let result = result.as_any().downcast_ref::<BinaryArray>().unwrap();
        assert_eq!(result, &BinaryArray::from(expected));

        // The two-argument form pads with the zero byte by default.
        let cases = [
            (vec![0xaa, 0xbb], 5, vec![0, 0, 0, 0xaa, 0xbb]),
            (vec![0xaa, 0xbb, 0xcc], 2, vec![0xaa, 0xbb]),
            (vec![0xaa, 0xbb], 0, vec![]),
        ];
        let str_values: Vec<Option<&[u8]>> =
            cases.iter().map(|c| Some(c.0.as_slice())).collect();
        let len_values: Vec<i32> = cases.iter().map(|c| c.1).collect();
        let expected: Vec<Option<&[u8]>> =
            cases.iter().map(|c| Some(c.2.as_slice())).collect();
        let result = invoke_coerced(
            vec![
                ColumnarValue::Array(Arc::new(BinaryArray::from(str_values))),
                ColumnarValue::Array(Arc::new(Int32Array::from(len_values))),
            ],
            3,
        )?
        .into_array(3)?;
        let result = result.as_any().downcast_ref::<BinaryArray>().unwrap();
        assert_eq!(result, &BinaryArray::from(expected));
        Ok(())
    }

    #[test]
    fn test_lpad_binary_negative_length_errors() {
        let result = invoke_coerced(
            vec![
                ColumnarValue::Array(Arc::new(BinaryArray::from(vec![Some(
                    &[0xaa, 0xbb][..],
                )]))),
                ColumnarValue::Array(Arc::new(Int32Array::from(vec![-5]))),
            ],
            1,
        );
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("negative length"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn test_lpad_binary_null_intolerant() -> Result<()> {
        let result = invoke_coerced(
            vec![
                ColumnarValue::Array(Arc::new(BinaryArray::from(vec![
                    None,
                    Some(&[0xaa, 0xbb][..]),
                ]))),
                ColumnarValue::Array(Arc::new(Int32Array::from(vec![5, 5]))),
                ColumnarValue::Array(Arc::new(BinaryArray::from(vec![
                    Some(&[0x11, 0x22][..]),
                    None,
                ]))),
            ],
            2,
        )?
        .into_array(2)?;
        let result = result.as_any().downcast_ref::<BinaryArray>().unwrap();
        assert_eq!(result, &BinaryArray::from(vec![None::<&[u8]>, None]));
        Ok(())
    }

    #[test]
    fn test_mixed_string_and_binary_use_string_form() -> Result<()> {
        // `lpad(binary, n, string)` and `lpad(string, n, binary)` both use
        // the string form and return a string, per the Spark spec.
        let result = invoke_coerced(
            vec![
                ColumnarValue::Scalar(ScalarValue::Binary(Some(vec![0x57]))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(5))),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("abc".to_string()))),
            ],
            1,
        )?;
        let result = result.into_array(1)?;
        let result = result.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(result, &StringArray::from(vec![Some("abcaW")]));
        let result = invoke_coerced(
            vec![
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("abc".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(5))),
                ColumnarValue::Scalar(ScalarValue::Binary(Some(vec![0x57]))),
            ],
            1,
        )?;
        let result = result.into_array(1)?;
        let result = result.as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(result, &StringArray::from(vec![Some("WWabc")]));
        Ok(())
    }
}
