// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::borrow::Cow;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, BinaryArrayType, BinaryViewBuilder, GenericBinaryArray,
    GenericBinaryBuilder, GenericStringArray, GenericStringBuilder, Int32Array,
    OffsetSizeTrait, StringArrayType, StringViewBuilder,
};
use arrow::datatypes::{DataType, FieldRef, IntervalUnit};
use datafusion_common::cast::as_int32_array;
use datafusion_common::types::{NativeType, logical_int32, logical_string};
use datafusion_common::{DataFusionError, Result, exec_err, plan_err};
use datafusion_expr::{
    Coercion, ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs,
    ScalarUDFImpl, Signature, TypeSignature, TypeSignatureClass, Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

use crate::function::nullability::{SparkNullability, spark_nullability};

/// Spark's `RPad` is a null-intolerant `TernaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `rpad` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#rpad>
#[user_doc(
    doc_section(label = "String Functions"),
    description = "Returns `str` right-padded with `pad` to a length of `len`. If `str` is longer than `len`, \
        it is truncated to its first `len` characters (or bytes for binary input). Lengths count UTF-8 code points \
        for strings, so a surrogate pair is one character and combining marks count separately; they count bytes \
        for binary input. A `len` of 0 or less returns an empty string, and an empty `pad` never pads. NULL in any \
        argument returns NULL. Unlike DataFusion's `rpad`, `len` is INT, binary input is accepted with a default \
        pad of X'00', and other atomic values are cast to STRING. A negative `len` raises an error for binary input, \
        mirroring Spark's `NegativeArraySizeException`.",
    syntax_example = "rpad(str, len[, pad])",
    sql_example = r#"```sql
> SELECT rpad('hi', 5, '??');
hi???
> SELECT rpad('hi', 1, '??');
h
> SELECT concat('[', rpad('hi', 5), ']');
[hi   ]
> SELECT rpad('hi', 5, 'xy');
hixyx
> SELECT hex(rpad(unhex('aabb'), 5));
AABB000000
> SELECT rpad('hi', -5, 'xy');
-- empty string
> SELECT rpad('hi', NULL);
NULL
```"#,
    argument(
        name = "str",
        description = "String or binary expression. Other atomic values are cast to STRING. NULL returns NULL."
    ),
    argument(
        name = "len",
        description = "Integer length to pad or truncate to. A value of 0 or less returns an empty string, except that a negative value raises an error for binary input. NULL returns NULL."
    ),
    argument(
        name = "pad",
        description = "Optional string or binary pad. Defaults to a single space for strings and X'00' for binary input. An empty pad never pads. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkRPad {
    signature: Signature,
    legacy_always_return_string: bool,
}

impl Default for SparkRPad {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkRPad {
    pub fn new() -> Self {
        let string = Coercion::new_exact(TypeSignatureClass::Native(logical_string()));
        let binary = Coercion::new_exact(TypeSignatureClass::Binary);
        let int32 = Coercion::new_implicit(
            TypeSignatureClass::Native(logical_int32()),
            vec![
                TypeSignatureClass::Integer,
                TypeSignatureClass::Numeric,
                TypeSignatureClass::Decimal,
                TypeSignatureClass::Native(logical_string()),
            ],
            NativeType::Int32,
        );
        Self {
            signature: Signature::one_of(
                vec![
                    TypeSignature::Coercible(vec![string.clone(), int32.clone()]),
                    TypeSignature::Coercible(vec![
                        string.clone(),
                        int32.clone(),
                        string.clone(),
                    ]),
                    TypeSignature::Coercible(vec![binary.clone(), int32.clone()]),
                    TypeSignature::Coercible(vec![
                        binary.clone(),
                        int32.clone(),
                        binary.clone(),
                    ]),
                ],
                Volatility::Immutable,
            )
            .with_parameter_names(vec![
                "str".to_string(),
                "len".to_string(),
                "pad".to_string(),
            ])
            .expect("valid parameter names"),
            legacy_always_return_string: false,
        }
    }

    /// Enables Spark's legacy behavior (`spark.sql.legacy.lpadRpadAlwaysReturnString`):
    /// binary input is treated as a string instead of using the binary form.
    /// For example `SparkRPad::new().with_legacy_always_return_string(true)`.
    pub fn with_legacy_always_return_string(mut self, value: bool) -> Self {
        self.legacy_always_return_string = value;
        self
    }
}

impl ScalarUDFImpl for SparkRPad {
    fn name(&self) -> &str {
        "rpad"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if arg_types.len() != 2 && arg_types.len() != 3 {
            return plan_err!(
                "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION] The `rpad` requires 2 or 3 parameters but the actual number is {}. Please, refer to 'https://spark.apache.org/docs/latest/sql-ref-functions.html' for a fix. SQLSTATE: 42605",
                arg_types.len()
            );
        }
        let len_target = coerce_len(&arg_types[1]).ok_or_else(|| {
            DataFusionError::Plan(format!(
                "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The second parameter of `rpad` requires the \"INT\" type, however it has the type \"{}\". SQLSTATE: 42K09",
                spark_type_name(&arg_types[1])
            ))
        })?;
        // Spark's `PadExpressionBuilderBase` picks the binary form when `str` is
        // BINARY and `pad` is absent or BINARY; every other combination uses the
        // string form. An untyped NULL `pad` carries no type, so it takes the
        // binary form too and is cast to BINARY. `SparkInputTypes` cannot
        // express this dispatch on the pre-cast types (a `OneOf(String, Binary)`
        // would cast binary input to STRING first), so coercion is hand-written
        // here, following its error formats.
        let str_layout = layout(&arg_types[0]);
        let binary_form = !self.legacy_always_return_string
            && str_layout.is_binary()
            && (arg_types.len() == 2
                || layout(&arg_types[2]).is_binary()
                || layout(&arg_types[2]) == DataType::Null);
        if binary_form {
            let mut coerced = vec![str_layout, len_target];
            if let Some(pad) = arg_types.get(2) {
                let pad_layout = layout(pad);
                if pad_layout.is_binary() {
                    coerced.push(pad_layout);
                } else if pad_layout == DataType::Null {
                    coerced.push(DataType::Binary);
                } else {
                    return plan_err!(
                        "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The third parameter of `rpad` requires the \"BINARY\" type, however it has the type \"{}\". SQLSTATE: 42K09",
                        spark_type_name(pad)
                    );
                }
            }
            return Ok(coerced);
        }
        let str_target = coerce_to_string(&arg_types[0]).ok_or_else(|| {
            DataFusionError::Plan(format!(
                "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The first parameter of `rpad` requires the (\"STRING\" or \"BINARY\") type, however it has the type \"{}\". SQLSTATE: 42K09",
                spark_type_name(&arg_types[0])
            ))
        })?;
        let mut coerced = vec![str_target, len_target];
        if let Some(pad) = arg_types.get(2) {
            let pad_target = coerce_to_string(pad).ok_or_else(|| {
                DataFusionError::Plan(format!(
                    "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The third parameter of `rpad` requires the \"STRING\" type, however it has the type \"{}\". SQLSTATE: 42K09",
                    spark_type_name(pad)
                ))
            })?;
            coerced.push(pad_target);
        }
        Ok(coerced)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if args.args.len() < 2 || args.args.len() > 3 {
            return exec_err!(
                "rpad function takes 2 or 3 arguments, got {}",
                args.args.len()
            );
        }
        make_scalar_function(spark_rpad, vec![])(&args.args)
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        datafusion_common::internal_err!(
            "return_type should not be called for Spark rpad"
        )
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        // The result follows `str`: its string or binary layout, collation included.
        Ok(NULLABILITY.return_field(
            self.name(),
            args.arg_fields[0].data_type().clone(),
            args.arg_fields,
        ))
    }

    spark_nullability!(NULLABILITY);
}

/// The layout a function receives for an argument of a type Spark does not have.
///
/// A dictionary has the type of its values (see #349), and a fixed-size binary becomes
/// BINARY, so that a function only has to handle the layouts of Spark's own types.
fn layout(data_type: &DataType) -> DataType {
    match data_type {
        DataType::Dictionary(_, value) => layout(value),
        DataType::FixedSizeBinary(_) => DataType::Binary,
        other => other.clone(),
    }
}

/// Spark's `AtomicType`: every type except NULL, arrays, maps, structs and
/// `CalendarIntervalType`.
fn is_atomic(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Boolean
            | DataType::Interval(IntervalUnit::YearMonth | IntervalUnit::DayTime)
            | DataType::Duration(_)
    ) || data_type.is_numeric()
        || data_type.is_string()
        || data_type.is_binary()
        || is_datetime(data_type)
}

/// Spark's `DatetimeType`: DATE, TIMESTAMP, TIMESTAMP_NTZ and TIME.
fn is_datetime(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Date32
            | DataType::Date64
            | DataType::Timestamp(_, _)
            | DataType::Time32(_)
            | DataType::Time64(_)
    )
}

/// The type `len` is cast to: INT. Untyped NULL takes the default type, numbers and
/// strings cast, anything else is not accepted.
fn coerce_len(data_type: &DataType) -> Option<DataType> {
    let layout = layout(data_type);
    if layout == DataType::Null || layout.is_numeric() || layout.is_string() {
        Some(DataType::Int32)
    } else {
        None
    }
}

/// The type `str` or `pad` is cast to in the string form: a string layout is kept,
/// any other atomic type becomes UTF8, anything else is not accepted.
fn coerce_to_string(data_type: &DataType) -> Option<DataType> {
    let layout = layout(data_type);
    if layout == DataType::Null {
        Some(DataType::Utf8)
    } else if layout.is_string() {
        Some(layout)
    } else if is_atomic(&layout) {
        Some(DataType::Utf8)
    } else {
        None
    }
}

/// The name Spark's `toSQLType` gives a type, for error messages.
fn spark_type_name(data_type: &DataType) -> String {
    use DataType::*;
    match data_type {
        Null => "VOID".to_string(),
        Boolean => "BOOLEAN".to_string(),
        Int8 => "TINYINT".to_string(),
        Int16 => "SMALLINT".to_string(),
        Int32 => "INT".to_string(),
        Int64 => "BIGINT".to_string(),
        UInt8 => "TINYINT UNSIGNED".to_string(),
        UInt16 => "SMALLINT UNSIGNED".to_string(),
        UInt32 => "INT UNSIGNED".to_string(),
        UInt64 => "BIGINT UNSIGNED".to_string(),
        Float16 => "FLOAT".to_string(),
        Float32 => "FLOAT".to_string(),
        Float64 => "DOUBLE".to_string(),
        Decimal128(p, s) => format!("DECIMAL({p},{s})"),
        Decimal256(p, s) => format!("DECIMAL({p},{s})"),
        Utf8 | LargeUtf8 | Utf8View => "STRING".to_string(),
        Binary | LargeBinary | BinaryView => "BINARY".to_string(),
        Date32 => "DATE".to_string(),
        Date64 => "DATE".to_string(),
        Timestamp(_, Some(_)) => "TIMESTAMP".to_string(),
        Timestamp(_, None) => "TIMESTAMP_NTZ".to_string(),
        Interval(IntervalUnit::MonthDayNano) => "INTERVAL".to_string(),
        Interval(IntervalUnit::YearMonth) => "INTERVAL YEAR TO MONTH".to_string(),
        Duration(_) => "INTERVAL DAY TO SECOND".to_string(),
        Time32(_) | Time64(_) => "TIME".to_string(),
        List(field) | LargeList(field) | FixedSizeList(field, _) => {
            format!("ARRAY<{}>", spark_type_name(field.data_type()))
        }
        Struct(fields) => format!(
            "STRUCT<{}>",
            fields
                .iter()
                .map(|f| format!("{}: {}", f.name(), spark_type_name(f.data_type())))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Map(entries, _) => match entries.data_type() {
            Struct(kv) if let [k, v] = &kv[..] => format!(
                "MAP<{}, {}>",
                spark_type_name(k.data_type()),
                spark_type_name(v.data_type())
            ),
            other => format!("MAP<{other}>"),
        },
        Dictionary(_, value) => spark_type_name(value),
        other => other.to_string(),
    }
}

fn spark_rpad(args: &[ArrayRef]) -> Result<ArrayRef> {
    let len_array = as_int32_array(&args[1])?;
    match args[0].data_type() {
        DataType::Utf8 => {
            let str_array = args[0].as_string::<i32>();
            dispatch_string(
                str_array,
                len_array,
                args.get(2),
                GenericStringBuilder::<i32>::new(),
            )
        }
        DataType::LargeUtf8 => {
            let str_array = args[0].as_string::<i64>();
            dispatch_string(
                str_array,
                len_array,
                args.get(2),
                GenericStringBuilder::<i64>::new(),
            )
        }
        DataType::Utf8View => {
            let str_array = args[0].as_string_view();
            dispatch_string(str_array, len_array, args.get(2), StringViewBuilder::new())
        }
        DataType::Binary => {
            let str_array = args[0].as_binary::<i32>();
            dispatch_binary(
                str_array,
                len_array,
                args.get(2),
                GenericBinaryBuilder::<i32>::new(),
            )
        }
        DataType::LargeBinary => {
            let str_array = args[0].as_binary::<i64>();
            dispatch_binary(
                str_array,
                len_array,
                args.get(2),
                GenericBinaryBuilder::<i64>::new(),
            )
        }
        DataType::BinaryView => {
            let str_array = args[0].as_binary_view();
            dispatch_binary(str_array, len_array, args.get(2), BinaryViewBuilder::new())
        }
        other => exec_err!(
            "Unsupported data type {other:?} for function `rpad`, expected Utf8, LargeUtf8, Utf8View, Binary, LargeBinary or BinaryView."
        ),
    }
}

fn dispatch_string<'a, S, B>(
    str_array: &S,
    len_array: &Int32Array,
    pad: Option<&ArrayRef>,
    builder: B,
) -> Result<ArrayRef>
where
    S: StringArrayType<'a>,
    B: RPadStringBuilder,
{
    match pad {
        None => spark_rpad_string_generic(
            str_array,
            len_array,
            None::<&GenericStringArray<i32>>,
            builder,
        ),
        Some(pad) => match pad.data_type() {
            DataType::Utf8 => spark_rpad_string_generic(
                str_array,
                len_array,
                Some(pad.as_string::<i32>()),
                builder,
            ),
            DataType::LargeUtf8 => spark_rpad_string_generic(
                str_array,
                len_array,
                Some(pad.as_string::<i64>()),
                builder,
            ),
            DataType::Utf8View => spark_rpad_string_generic(
                str_array,
                len_array,
                Some(pad.as_string_view()),
                builder,
            ),
            other => exec_err!(
                "Unsupported data type {other:?} for `pad` in function `rpad`, expected Utf8, LargeUtf8 or Utf8View."
            ),
        },
    }
}

fn dispatch_binary<'a, S, B>(
    str_array: &S,
    len_array: &Int32Array,
    pad: Option<&ArrayRef>,
    builder: B,
) -> Result<ArrayRef>
where
    S: BinaryArrayType<'a>,
    B: RPadBinaryBuilder,
{
    match pad {
        None => spark_rpad_binary_generic(
            str_array,
            len_array,
            None::<&GenericBinaryArray<i32>>,
            builder,
        ),
        Some(pad) => match pad.data_type() {
            DataType::Binary => spark_rpad_binary_generic(
                str_array,
                len_array,
                Some(pad.as_binary::<i32>()),
                builder,
            ),
            DataType::LargeBinary => spark_rpad_binary_generic(
                str_array,
                len_array,
                Some(pad.as_binary::<i64>()),
                builder,
            ),
            DataType::BinaryView => spark_rpad_binary_generic(
                str_array,
                len_array,
                Some(pad.as_binary_view()),
                builder,
            ),
            other => exec_err!(
                "Unsupported data type {other:?} for `pad` in function `rpad`, expected Binary, LargeBinary or BinaryView."
            ),
        },
    }
}

trait RPadStringBuilder: ArrayBuilder {
    fn append_value(&mut self, val: &str);
    fn append_null(&mut self);
}

impl<O: OffsetSizeTrait> RPadStringBuilder for GenericStringBuilder<O> {
    fn append_value(&mut self, val: &str) {
        GenericStringBuilder::append_value(self, val);
    }
    fn append_null(&mut self) {
        GenericStringBuilder::append_null(self);
    }
}

impl RPadStringBuilder for StringViewBuilder {
    fn append_value(&mut self, val: &str) {
        StringViewBuilder::append_value(self, val);
    }
    fn append_null(&mut self) {
        StringViewBuilder::append_null(self);
    }
}

trait RPadBinaryBuilder: ArrayBuilder {
    fn append_value(&mut self, val: &[u8]);
    fn append_null(&mut self);
}

impl<O: OffsetSizeTrait> RPadBinaryBuilder for GenericBinaryBuilder<O> {
    fn append_value(&mut self, val: &[u8]) {
        GenericBinaryBuilder::append_value(self, val);
    }
    fn append_null(&mut self) {
        GenericBinaryBuilder::append_null(self);
    }
}

impl RPadBinaryBuilder for BinaryViewBuilder {
    fn append_value(&mut self, val: &[u8]) {
        BinaryViewBuilder::append_value(self, val);
    }
    fn append_null(&mut self) {
        BinaryViewBuilder::append_null(self);
    }
}

fn spark_rpad_string_generic<'a, S, P, B>(
    str_array: &S,
    len_array: &Int32Array,
    pad_array: Option<&P>,
    mut builder: B,
) -> Result<ArrayRef>
where
    S: StringArrayType<'a>,
    P: StringArrayType<'a>,
    B: RPadStringBuilder,
{
    for i in 0..str_array.len() {
        if str_array.is_null(i) || len_array.is_null(i) {
            builder.append_null();
            continue;
        }
        if let Some(pad) = pad_array
            && pad.is_null(i)
        {
            builder.append_null();
            continue;
        }
        let value = str_array.value(i);
        let len = len_array.value(i);
        let pad = pad_array.map(|p| p.value(i)).unwrap_or(" ");
        let padded = rpad_string_value(value, len, pad)?;
        builder.append_value(&padded);
    }
    Ok(builder.finish())
}

fn spark_rpad_binary_generic<'a, S, P, B>(
    str_array: &S,
    len_array: &Int32Array,
    pad_array: Option<&P>,
    mut builder: B,
) -> Result<ArrayRef>
where
    S: BinaryArrayType<'a>,
    P: BinaryArrayType<'a>,
    B: RPadBinaryBuilder,
{
    for i in 0..str_array.len() {
        if str_array.is_null(i) || len_array.is_null(i) {
            builder.append_null();
            continue;
        }
        if let Some(pad) = pad_array
            && pad.is_null(i)
        {
            builder.append_null();
            continue;
        }
        let value = str_array.value(i);
        let len = len_array.value(i);
        let pad = pad_array.map(|p| p.value(i));
        let padded = rpad_binary_value(value, len, pad)?;
        builder.append_value(&padded);
    }
    Ok(builder.finish())
}

/// Pads `value` on the right with `pad` to `len` characters, or truncates it to its
/// first `len` characters. Lengths count UTF-8 code points: a surrogate pair is one
/// character and combining marks count separately, so this is not grapheme-based.
fn rpad_string_value<'a>(value: &'a str, len: i32, pad: &'a str) -> Result<Cow<'a, str>> {
    if len <= 0 {
        return Ok(Cow::Borrowed(""));
    }
    let len = len as usize;
    let value_chars = value.chars().count();
    if value_chars >= len {
        // Truncate to the first `len` characters.
        let end = value
            .char_indices()
            .nth(len)
            .map(|(idx, _)| idx)
            .unwrap_or(value.len());
        return Ok(Cow::Borrowed(&value[..end]));
    }
    if pad.is_empty() {
        return Ok(Cow::Borrowed(value));
    }
    let needed = len - value_chars;
    // Only the first `needed` pad characters can ever be used, so collect at most
    // that many; a longer pad is cut mid-repeat in characters, not bytes.
    let pad_chars: Vec<char> = pad.chars().take(needed).collect();
    let unit_len = pad_chars.len();
    let full_repeats = needed / unit_len;
    let remainder = needed % unit_len;
    // The repeated unit is the whole pad, unless the pad is longer than `needed`,
    // in which case only its first `needed` characters are used.
    let unit: Cow<'_, str> = if unit_len < needed {
        Cow::Borrowed(pad)
    } else {
        let mut s = String::with_capacity(pad_chars.iter().map(|c| c.len_utf8()).sum());
        for c in &pad_chars {
            s.push(*c);
        }
        Cow::Owned(s)
    };
    // Guard against a result over 2^31-1 bytes, where Spark throws
    // `ArithmeticException` (`Math.toIntExact`). The exact Spark error text for
    // this case is unverified; see the PR description.
    let partial_bytes: usize = pad_chars[..remainder].iter().map(|c| c.len_utf8()).sum();
    let result_bytes = value
        .len()
        .checked_add(full_repeats.checked_mul(unit.len()).ok_or_else(|| {
            DataFusionError::Execution(
                "rpad result exceeds the maximum length of 2147483647 bytes".to_string(),
            )
        })?)
        .and_then(|b| b.checked_add(partial_bytes));
    match result_bytes {
        Some(bytes) if bytes <= i32::MAX as usize => {
            let mut out = String::with_capacity(bytes);
            out.push_str(value);
            for _ in 0..full_repeats {
                out.push_str(&unit);
            }
            for c in &pad_chars[..remainder] {
                out.push(*c);
            }
            Ok(Cow::Owned(out))
        }
        _ => exec_err!("rpad result exceeds the maximum length of 2147483647 bytes"),
    }
}

/// Pads `value` on the right with `pad` to `len` bytes, or truncates it to its first
/// `len` bytes. `pad` defaults to a single zero byte. Shared with `lpad`, which uses
/// the same binary kernel with the pad on the left.
pub(crate) fn rpad_binary_value<'a>(
    value: &'a [u8],
    len: i32,
    pad: Option<&'a [u8]>,
) -> Result<Cow<'a, [u8]>> {
    if len < 0 {
        // Spark throws a raw `NegativeArraySizeException` from `new byte[len]`.
        return exec_err!("rpad: negative length {len} for binary input");
    }
    let len = len as usize;
    if len == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    if value.len() >= len {
        return Ok(Cow::Borrowed(&value[..len]));
    }
    let default_pad = [0u8];
    let pad = pad.unwrap_or(&default_pad);
    if pad.is_empty() {
        return Ok(Cow::Borrowed(value));
    }
    let needed = len - value.len();
    let full_repeats = needed / pad.len();
    let remainder = needed % pad.len();
    let mut out = Vec::with_capacity(len);
    out.extend_from_slice(value);
    for _ in 0..full_repeats {
        out.extend_from_slice(pad);
    }
    out.extend_from_slice(&pad[..remainder]);
    Ok(Cow::Owned(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::utils::test::test_scalar_function;
    use arrow::array::{
        BinaryArray, BinaryViewArray, Int32Array, LargeBinaryArray, LargeStringArray,
        StringArray, StringViewArray,
    };
    use arrow::datatypes::Field;
    use datafusion_common::{DataFusionError, ScalarValue};

    macro_rules! test_rpad_string {
        ($INPUT:expr, $LEN:expr, $PAD:expr, $EXPECTED:expr) => {
            test_scalar_function!(
                SparkRPad::new(),
                vec![
                    ColumnarValue::Scalar(ScalarValue::Utf8($INPUT)),
                    ColumnarValue::Scalar(ScalarValue::Int32($LEN)),
                    ColumnarValue::Scalar(ScalarValue::Utf8($PAD)),
                ],
                $EXPECTED,
                &str,
                DataType::Utf8,
                StringArray
            );
            test_scalar_function!(
                SparkRPad::new(),
                vec![
                    ColumnarValue::Scalar(ScalarValue::LargeUtf8($INPUT)),
                    ColumnarValue::Scalar(ScalarValue::Int32($LEN)),
                    ColumnarValue::Scalar(ScalarValue::LargeUtf8($PAD)),
                ],
                $EXPECTED,
                &str,
                DataType::LargeUtf8,
                LargeStringArray
            );
            test_scalar_function!(
                SparkRPad::new(),
                vec![
                    ColumnarValue::Scalar(ScalarValue::Utf8View($INPUT)),
                    ColumnarValue::Scalar(ScalarValue::Int32($LEN)),
                    ColumnarValue::Scalar(ScalarValue::Utf8View($PAD)),
                ],
                $EXPECTED,
                &str,
                DataType::Utf8View,
                StringViewArray
            );
        };
    }

    // The expected value is an owned `Option<Vec<u8>>`, bound once so the
    // slice passed to the test macro does not borrow a temporary.
    macro_rules! test_rpad_binary {
        ($INPUT:expr, $LEN:expr, $PAD:expr, $EXPECTED:expr) => {
            {
                let expected: Option<Vec<u8>> = $EXPECTED;
                test_scalar_function!(
                    SparkRPad::new(),
                    vec![
                        ColumnarValue::Scalar(ScalarValue::Binary($INPUT)),
                        ColumnarValue::Scalar(ScalarValue::Int32($LEN)),
                        ColumnarValue::Scalar(ScalarValue::Binary($PAD)),
                    ],
                    Ok(expected.as_deref()),
                    &[u8],
                    DataType::Binary,
                    BinaryArray
                );
                test_scalar_function!(
                    SparkRPad::new(),
                    vec![
                        ColumnarValue::Scalar(ScalarValue::LargeBinary($INPUT)),
                        ColumnarValue::Scalar(ScalarValue::Int32($LEN)),
                        ColumnarValue::Scalar(ScalarValue::LargeBinary($PAD)),
                    ],
                    Ok(expected.as_deref()),
                    &[u8],
                    DataType::LargeBinary,
                    LargeBinaryArray
                );
                test_scalar_function!(
                    SparkRPad::new(),
                    vec![
                        ColumnarValue::Scalar(ScalarValue::BinaryView($INPUT)),
                        ColumnarValue::Scalar(ScalarValue::Int32($LEN)),
                        ColumnarValue::Scalar(ScalarValue::BinaryView($PAD)),
                    ],
                    Ok(expected.as_deref()),
                    &[u8],
                    DataType::BinaryView,
                    BinaryViewArray
                );
            }
        };
    }

    #[test]
    fn test_rpad_string_values() -> Result<()> {
        test_rpad_string!(
            Some("hi".to_string()),
            Some(5),
            Some("??".to_string()),
            Ok(Some("hi???"))
        );
        test_rpad_string!(
            Some("hi".to_string()),
            Some(1),
            Some("??".to_string()),
            Ok(Some("h"))
        );
        test_rpad_string!(
            Some("hi".to_string()),
            Some(5),
            Some("xy".to_string()),
            Ok(Some("hixyx"))
        );
        // A negative length returns an empty string.
        test_rpad_string!(
            Some("hi".to_string()),
            Some(-5),
            Some("xy".to_string()),
            Ok(Some(""))
        );
        // An empty pad never pads.
        test_rpad_string!(
            Some("hi".to_string()),
            Some(5),
            Some("".to_string()),
            Ok(Some("hi"))
        );
        // Truncation to the first `len` characters.
        test_rpad_string!(
            Some("hello".to_string()),
            Some(2),
            Some("??".to_string()),
            Ok(Some("he"))
        );
        // Unicode: lengths count characters, and a multi-character pad is cut
        // mid-repeat in characters, not bytes.
        test_rpad_string!(
            Some("数据砖头".to_string()),
            Some(5),
            Some("????".to_string()),
            Ok(Some("数据砖头?"))
        );
        test_rpad_string!(
            Some("数据砖头".to_string()),
            Some(6),
            Some("孙行者".to_string()),
            Ok(Some("数据砖头孙行"))
        );
        test_rpad_string!(
            Some("数据砖头".to_string()),
            Some(12),
            Some("孙行者".to_string()),
            Ok(Some("数据砖头孙行者孙行者孙行"))
        );
        test_rpad_string!(
            Some("数据砖头".to_string()),
            Some(3),
            Some("".to_string()),
            Ok(Some("数据砖"))
        );
        test_rpad_string!(
            Some("数据砖头".to_string()),
            Some(-10),
            Some("孙行者".to_string()),
            Ok(Some(""))
        );
        // Supplementary-plane characters each count as one character.
        test_rpad_string!(
            Some("\u{1042d}".to_string()),
            Some(3),
            Some("\u{1d538}".to_string()),
            Ok(Some("\u{1042d}\u{1d538}\u{1d538}"))
        );
        // Combining marks count separately, so this is not grapheme-based:
        // 'e' + U+0301 is two characters, and one 'x' makes three.
        test_rpad_string!(
            Some("e\u{301}".to_string()),
            Some(3),
            Some("x".to_string()),
            Ok(Some("e\u{301}x"))
        );
        Ok(())
    }

    #[test]
    fn test_rpad_default_pad() -> Result<()> {
        // Two arguments: the pad defaults to a single space.
        test_scalar_function!(
            SparkRPad::new(),
            vec![
                ColumnarValue::Scalar(ScalarValue::Utf8(Some("hi".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(5))),
            ],
            Ok(Some("hi   ")),
            &str,
            DataType::Utf8,
            StringArray
        );
        Ok(())
    }

    #[test]
    fn test_rpad_nulls() -> Result<()> {
        test_rpad_string!(None, Some(5), Some("??".to_string()), Ok(None));
        test_rpad_string!(Some("hi".to_string()), None, Some("??".to_string()), Ok(None));
        test_rpad_string!(Some("hi".to_string()), Some(5), None, Ok(None));
        test_rpad_binary!(None, Some(5), Some(vec![0x11, 0x22]), None);
        test_rpad_binary!(
            Some(vec![0xaa, 0xbb]),
            None,
            Some(vec![0x11, 0x22]),
            None
        );
        test_rpad_binary!(Some(vec![0xaa, 0xbb]), Some(5), None, None);
        Ok(())
    }

    #[test]
    fn test_rpad_binary_values() -> Result<()> {
        // The default pad is a single zero byte.
        let expected: Vec<u8> = vec![0xaa, 0xbb, 0x00, 0x00, 0x00];
        test_scalar_function!(
            SparkRPad::new(),
            vec![
                ColumnarValue::Scalar(ScalarValue::Binary(Some(vec![0xaa, 0xbb]))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(5))),
            ],
            Ok(Some(expected.as_slice())),
            &[u8],
            DataType::Binary,
            BinaryArray
        );
        test_rpad_binary!(
            Some(vec![0xaa, 0xbb]),
            Some(5),
            Some(vec![0x11, 0x22]),
            Some(vec![0xaa, 0xbb, 0x11, 0x22, 0x11])
        );
        test_rpad_binary!(
            Some(vec![0xaa]),
            Some(6),
            Some(vec![0x1f, 0x2e]),
            Some(vec![0xaa, 0x1f, 0x2e, 0x1f, 0x2e, 0x1f])
        );
        // Truncation to the first `len` bytes.
        test_rpad_binary!(
            Some(vec![0xaa, 0xbb, 0xcc]),
            Some(2),
            Some(vec![0xff]),
            Some(vec![0xaa, 0xbb])
        );
        // An empty pad never pads; an empty input stays empty.
        test_rpad_binary!(Some(vec![]), Some(6), Some(vec![]), Some(vec![]));
        test_rpad_binary!(
            Some(vec![0xaa, 0xbb]),
            Some(0),
            Some(vec![0x11]),
            Some(vec![])
        );
        Ok(())
    }

    #[test]
    fn test_rpad_binary_negative_len_errors() -> Result<()> {
        // Spark throws a raw `NegativeArraySizeException` from `new byte[len]`.
        test_scalar_function!(
            SparkRPad::new(),
            vec![
                ColumnarValue::Scalar(ScalarValue::Binary(Some(vec![0xaa, 0xbb]))),
                ColumnarValue::Scalar(ScalarValue::Int32(Some(-5))),
            ],
            Err(DataFusionError::Execution(
                "rpad: negative length -5 for binary input".to_string()
            )),
            &[u8],
            DataType::Binary,
            BinaryArray
        );
        Ok(())
    }

    #[test]
    fn test_rpad_string_result_over_i32_max_errors() -> Result<()> {
        // A result over 2^31-1 bytes errors instead of attempting the allocation.
        let err = rpad_string_value("a", i32::MAX, "\u{5b59}").unwrap_err();
        assert!(
            err.to_string()
                .contains("rpad result exceeds the maximum length of 2147483647 bytes"),
            "{err}"
        );
        Ok(())
    }

    #[test]
    fn test_rpad_coerce_types() -> Result<()> {
        let func = SparkRPad::new();
        // Binary form: the layouts are kept.
        assert_eq!(
            func.coerce_types(&[DataType::Binary, DataType::Int64])?,
            vec![DataType::Binary, DataType::Int32]
        );
        assert_eq!(
            func.coerce_types(&[DataType::Binary, DataType::Int64, DataType::Binary])?,
            vec![DataType::Binary, DataType::Int32, DataType::Binary]
        );
        assert_eq!(
            func.coerce_types(&[
                DataType::LargeBinary,
                DataType::Int64,
                DataType::BinaryView
            ])?,
            vec![
                DataType::LargeBinary,
                DataType::Int32,
                DataType::BinaryView
            ]
        );
        // Mixed types use the string form: binary input is cast to STRING.
        assert_eq!(
            func.coerce_types(&[DataType::Binary, DataType::Int64, DataType::Utf8])?,
            vec![DataType::Utf8, DataType::Int32, DataType::Utf8]
        );
        assert_eq!(
            func.coerce_types(&[DataType::Utf8, DataType::Int64, DataType::Binary])?,
            vec![DataType::Utf8, DataType::Int32, DataType::Utf8]
        );
        // Other atomic values cast to STRING; a string `len` casts to INT.
        assert_eq!(
            func.coerce_types(&[DataType::Int32, DataType::Int32])?,
            vec![DataType::Utf8, DataType::Int32]
        );
        assert_eq!(
            func.coerce_types(&[DataType::Utf8, DataType::Utf8])?,
            vec![DataType::Utf8, DataType::Int32]
        );
        // Untyped NULL takes the default types, in the string form.
        assert_eq!(
            func.coerce_types(&[DataType::Null, DataType::Null])?,
            vec![DataType::Utf8, DataType::Int32]
        );
        // The legacy switch forces the string form for binary input.
        let legacy = SparkRPad::new().with_legacy_always_return_string(true);
        assert_eq!(
            legacy.coerce_types(&[DataType::Binary, DataType::Int64])?,
            vec![DataType::Utf8, DataType::Int32]
        );
        // Wrong arity and non-atomic input are Spark errors.
        let err = func
            .coerce_types(&[DataType::Utf8])
            .unwrap_err()
            .strip_backtrace();
        assert!(err.contains("requires 2 or 3 parameters"), "{err}");
        let err = func
            .coerce_types(&[
                DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
                DataType::Int32,
            ])
            .unwrap_err()
            .strip_backtrace();
        assert!(err.contains("DATATYPE_MISMATCH"), "{err}");
        let err = func
            .coerce_types(&[DataType::Utf8, DataType::Boolean])
            .unwrap_err()
            .strip_backtrace();
        assert!(err.contains("requires the \"INT\" type"), "{err}");
        Ok(())
    }

    #[test]
    fn test_rpad_return_field() -> Result<()> {
        let func = SparkRPad::new();
        // The result type follows `str`.
        let binary_field: FieldRef =
            Arc::new(Field::new("col", DataType::Binary, true));
        let out = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &[binary_field],
            scalar_arguments: &[None],
        })?;
        assert_eq!(out.data_type(), &DataType::Binary);
        assert!(out.is_nullable());
        // Nullable when an argument is, not nullable otherwise.
        let nullable_field: FieldRef =
            Arc::new(Field::new("col", DataType::Utf8, true));
        let out = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &[nullable_field],
            scalar_arguments: &[None],
        })?;
        assert!(out.is_nullable());
        let non_nullable_field: FieldRef =
            Arc::new(Field::new("col", DataType::Utf8, false));
        let out = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &[non_nullable_field],
            scalar_arguments: &[None],
        })?;
        assert!(!out.is_nullable());
        Ok(())
    }
}
