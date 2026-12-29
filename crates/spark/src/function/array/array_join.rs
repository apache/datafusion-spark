// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fmt::LowerExp;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, OffsetSizeTrait, PrimitiveArray, StringArray, StringBuilder,
};
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::compute::cast as arrow_cast;
use arrow::datatypes::{
    ArrowNativeType, DataType, Decimal32Type, Decimal128Type, Decimal256Type,
    DecimalType, Field, Float32Type, Float64Type, IntervalDayTime, IntervalDayTimeType,
    IntervalMonthDayNano, IntervalMonthDayNanoType, IntervalYearMonthType,
    Time32MillisecondType, Time32SecondType, Time64MicrosecondType, Time64NanosecondType,
    TimeUnit, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use datafusion_common::{Result, ScalarValue, exec_err, internal_err, plan_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_macros::user_doc;
use num_traits::Float;

use crate::function::conversion::cast::{SparkCastOptions, cast_array};
use crate::function::decimal_utils::java_big_decimal_text;
use crate::function::float_utils::java_float_text;
use crate::function::nullability::{SparkNullability, spark_nullability};
use crate::function::type_coercion::spark_sql_type;
use crate::{EvalMode, SparkTimeZone};

/// Spark's `ArrayJoin` is a null-intolerant `TernaryExpression`. It only
/// returns NULL when an argument is NULL: an empty array gives an empty
/// string, and an array of only NULLs gives an empty string without a
/// replacement.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `array_join` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#array_join>
#[user_doc(
    doc_section(label = "Array Functions"),
    description = "Returns the elements of `array` joined into a single string, with `delimiter` between them. \
        NULL elements are skipped, or written as `nullReplacement` when it is given. The result is NULL when `array`, \
        `delimiter` or `nullReplacement` is NULL, even when the array has no NULL elements, and an empty array gives an \
        empty string. Non-string elements are cast to STRING the way Spark does: numbers, booleans and dates use Spark's \
        formatting, so `2.0` stays `2.0` and `1.0E10` keeps its exponent, decimals keep their scale, and timestamps use the \
        session time zone. A nested array is a planning error, and `delimiter` and `nullReplacement` must already be strings.",
    syntax_example = "array_join(array, delimiter[, nullReplacement])",
    sql_example = r#"```sql
> SELECT array_join(array('hello', 'world'), ' ');
hello world
> SELECT array_join(array('hello', NULL, 'world'), ' ');
hello world
> SELECT array_join(array('hello', NULL, 'world'), ' ', ',');
hello , world
> SELECT array_join(array(2.0, 1.0), ', ');
2.0, 1.0
> SELECT array_join(array(true, false), ', ');
true, false
> SELECT array_join(array(timestamp '2016-11-15 20:54:00.000', timestamp '2016-11-12 20:54:00.000'), ', ');
2016-11-15 20:54:00, 2016-11-12 20:54:00
> SELECT array_join(NULL, ',');
NULL
```"#,
    argument(
        name = "array",
        description = "Array to join. Any element type that can be cast to STRING is accepted; a nested array is a planning error. NULL returns NULL."
    ),
    argument(
        name = "delimiter",
        description = "String written between elements. Must already be a STRING; other types are a planning error. NULL returns NULL."
    ),
    argument(
        name = "nullReplacement",
        description = "String written for each NULL element instead of skipping it. Must already be a STRING. NULL returns NULL, even when the array has no NULL elements."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkArrayJoin {
    signature: Signature,
}

impl Default for SparkArrayJoin {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkArrayJoin {
    pub fn new() -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for SparkArrayJoin {
    fn name(&self) -> &str {
        "array_join"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Utf8)
    }

    spark_nullability!(NULLABILITY, return_type);

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if arg_types.len() != 2 && arg_types.len() != 3 {
            return plan_err!(
                "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION] The `array_join` requires 2 or 3 parameters but \
                 the actual number is {}. Please, refer to \
                 'https://spark.apache.org/docs/latest/sql-ref-functions.html' for a fix. \
                 SQLSTATE: 42605",
                arg_types.len()
            );
        }
        let mut coerced = Vec::with_capacity(arg_types.len());
        // The array is returned unchanged: the kernel converts the elements
        // itself with Spark's CAST, so the planner must not insert an Arrow
        // cast, which would format floats, decimals, binaries and timestamps
        // differently from Spark.
        coerced.push(coerce_array(&arg_types[0])?);
        // The delimiter and the replacement use `ExpectsInputTypes`: they must
        // already be strings, and are not cast.
        coerced.push(coerce_string(&arg_types[1], "second")?);
        if let Some(replacement) = arg_types.get(2) {
            coerced.push(coerce_string(replacement, "third")?);
        }
        Ok(coerced)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if args.args.len() != 2 && args.args.len() != 3 {
            return exec_err!(
                "array_join expects 2 or 3 arguments, got {}",
                args.args.len()
            );
        }
        let is_scalar = args
            .args
            .iter()
            .all(|a| matches!(a, ColumnarValue::Scalar(_)));
        let arrays = ColumnarValue::values_to_arrays(&args.args)?;
        let array = &arrays[0];
        let delimiter = &arrays[1];
        let replacement = arrays.get(2);

        let eval_mode = EvalMode::from_config(&args.config_options);
        let timezone = args
            .config_options
            .execution
            .time_zone
            .as_ref()
            .map_or("UTC", |tz| tz.as_str());
        let cast_options = match SparkTimeZone::parse(timezone) {
            Ok(timezone) => SparkCastOptions::new(eval_mode).with_timezone(timezone),
            Err(e) => SparkCastOptions::new(eval_mode).without_timezone_because(format!(
                "the session time zone '{timezone}' is not supported: {e}"
            )),
        };

        let result = array_join_kernel(array, delimiter, replacement, &cast_options)?;
        if is_scalar {
            Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                &result, 0,
            )?))
        } else {
            Ok(ColumnarValue::Array(result))
        }
    }
}

/// The array argument of `array_join`: any `ARRAY` whose element can be
/// implicitly cast to STRING. The type is returned unchanged, so the planner
/// inserts no cast and the kernel converts the elements itself.
fn coerce_array(array_type: &DataType) -> Result<DataType> {
    // An untyped NULL becomes an `ARRAY<STRING>`, so `array_join(NULL, ',')`
    // is NULL rather than a planning error.
    if array_type.is_null() {
        return Ok(DataType::List(Arc::new(Field::new(
            "item",
            DataType::Utf8,
            true,
        ))));
    }
    let element = match array_type {
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::FixedSizeList(field, _) => field.data_type(),
        other => {
            return plan_err!(
                "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The first parameter of `array_join` \
                 requires the \"ARRAY\" type, however it has the type \"{}\". SQLSTATE: 42K09",
                spark_sql_type(other)
            );
        }
    };
    if element_castable_to_string(element) {
        Ok(array_type.clone())
    } else {
        plan_err!(
            "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The first parameter of `array_join` \
             requires the \"ARRAY<STRING>\" type, however it has the type \"{}\". SQLSTATE: 42K09",
            spark_sql_type(array_type)
        )
    }
}

/// The delimiter and the replacement: they must already be strings, and are
/// not cast. An untyped NULL becomes a `STRING`.
fn coerce_string(arg_type: &DataType, ordinal: &str) -> Result<DataType> {
    if arg_type.is_string() {
        Ok(arg_type.clone())
    } else if arg_type.is_null() {
        Ok(DataType::Utf8)
    } else {
        plan_err!(
            "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The {ordinal} parameter of `array_join` \
             requires the \"STRING\" type, however it has the type \"{}\". SQLSTATE: 42K09",
            spark_sql_type(arg_type)
        )
    }
}

/// Whether an array element of this type can be implicitly cast to STRING, as
/// Spark's `TypeCoercionHelper` requires for `array_join`. A dictionary has
/// the type of its values, and a fixed-size binary becomes BINARY.
fn element_castable_to_string(element: &DataType) -> bool {
    use DataType::*;
    match element {
        Null
        | Boolean
        | Int8
        | Int16
        | Int32
        | Int64
        | UInt8
        | UInt16
        | UInt32
        | UInt64
        | Float32
        | Float64
        | Decimal32(_, _)
        | Decimal128(_, _)
        | Decimal256(_, _)
        | Utf8
        | LargeUtf8
        | Utf8View
        | Binary
        | LargeBinary
        | BinaryView
        | FixedSizeBinary(_)
        | Date32
        | Time32(_)
        | Time64(_)
        | Timestamp(_, _)
        | Interval(_)
        | Duration(_) => true,
        Dictionary(_, value) => element_castable_to_string(value),
        _ => false,
    }
}

/// Joins one array with a delimiter, writing NULL elements as `replacement`
/// when it is given and skipping them otherwise. The result is NULL for a
/// row whose array, delimiter or replacement is NULL.
fn array_join_kernel(
    array: &ArrayRef,
    delimiter: &ArrayRef,
    replacement: Option<&ArrayRef>,
    options: &SparkCastOptions,
) -> Result<ArrayRef> {
    // The string arguments are normalized to `Utf8` first, so the kernel only
    // has to handle one layout. A NULL in any of them makes its row NULL.
    let delimiter = cast_array(Arc::clone(delimiter), &DataType::Utf8, options)?;
    let delimiter = delimiter.as_string::<i32>();
    let replacement = match replacement {
        Some(replacement) => Some(cast_array(
            Arc::clone(replacement),
            &DataType::Utf8,
            options,
        )?),
        None => None,
    };
    let replacement = replacement.as_ref().map(|r| r.as_string::<i32>());

    match array.data_type() {
        DataType::List(_) => {
            let list = array.as_list::<i32>();
            let offsets = list.offsets();
            // Only the values that this (possibly sliced) list refers to are
            // converted, as `array_position` does.
            let base = offsets[0].as_usize();
            let len = offsets[offsets.len() - 1].as_usize() - base;
            let strings = elements_to_strings(&list.values().slice(base, len), options)?;
            let strings = strings.as_string::<i32>();
            Ok(join_offset_rows(
                offsets,
                base,
                list.nulls(),
                strings,
                delimiter,
                replacement,
            ))
        }
        DataType::LargeList(_) => {
            let list = array.as_list::<i64>();
            let offsets = list.offsets();
            let base = offsets[0].as_usize();
            let len = offsets[offsets.len() - 1].as_usize() - base;
            let strings = elements_to_strings(&list.values().slice(base, len), options)?;
            let strings = strings.as_string::<i32>();
            Ok(join_offset_rows(
                offsets,
                base,
                list.nulls(),
                strings,
                delimiter,
                replacement,
            ))
        }
        DataType::FixedSizeList(_, _) => {
            let list = array.as_fixed_size_list();
            let value_length = list.value_length() as usize;
            let values = list
                .values()
                .slice(list.offset() * value_length, list.len() * value_length);
            let strings = elements_to_strings(&values, options)?;
            let strings = strings.as_string::<i32>();
            Ok(join_fixed_size_rows(
                list.len(),
                value_length,
                list.nulls(),
                strings,
                delimiter,
                replacement,
            ))
        }
        other => internal_err!(
            "array_join does not support array type {}",
            spark_sql_type(other)
        ),
    }
}

/// Joins the rows of a `List` or `LargeList`, whose row `i` spans
/// `offsets[i] - base .. offsets[i + 1] - base` in `strings`.
fn join_offset_rows<O: OffsetSizeTrait>(
    offsets: &OffsetBuffer<O>,
    base: usize,
    list_nulls: Option<&NullBuffer>,
    strings: &StringArray,
    delimiter: &StringArray,
    replacement: Option<&StringArray>,
) -> ArrayRef {
    let n_rows = offsets.len() - 1;
    let mut builder = StringBuilder::with_capacity(n_rows, n_rows * 8);
    let mut row_text = String::new();
    for row in 0..n_rows {
        if list_nulls.is_some_and(|n| n.is_null(row))
            || delimiter.is_null(row)
            || replacement.is_some_and(|r| r.is_null(row))
        {
            builder.append_null();
            continue;
        }
        let start = offsets[row].as_usize() - base;
        let end = offsets[row + 1].as_usize() - base;
        join_row_text(
            strings,
            start,
            end,
            delimiter.value(row),
            replacement.map(|r| r.value(row)),
            &mut row_text,
        );
        builder.append_value(&row_text);
    }
    Arc::new(builder.finish())
}

/// Joins the rows of a `FixedSizeList`, whose row `i` spans
/// `i * value_length .. (i + 1) * value_length` in `strings`.
fn join_fixed_size_rows(
    n_rows: usize,
    value_length: usize,
    list_nulls: Option<&NullBuffer>,
    strings: &StringArray,
    delimiter: &StringArray,
    replacement: Option<&StringArray>,
) -> ArrayRef {
    let mut builder = StringBuilder::with_capacity(n_rows, n_rows * 8);
    let mut row_text = String::new();
    for row in 0..n_rows {
        if list_nulls.is_some_and(|n| n.is_null(row))
            || delimiter.is_null(row)
            || replacement.is_some_and(|r| r.is_null(row))
        {
            builder.append_null();
            continue;
        }
        join_row_text(
            strings,
            row * value_length,
            (row + 1) * value_length,
            delimiter.value(row),
            replacement.map(|r| r.value(row)),
            &mut row_text,
        );
        builder.append_value(&row_text);
    }
    Arc::new(builder.finish())
}

/// Appends the joined elements `strings[start..end]` to `out`: each element's
/// text, or `replacement` for a NULL element, with `delimiter` between the
/// parts that are written. A NULL element with no replacement is skipped, and
/// no delimiter is written for it.
fn join_row_text(
    strings: &StringArray,
    start: usize,
    end: usize,
    delimiter: &str,
    replacement: Option<&str>,
    out: &mut String,
) {
    out.clear();
    let mut wrote_any = false;
    for j in start..end {
        let part = if strings.is_null(j) {
            replacement
        } else {
            Some(strings.value(j))
        };
        if let Some(text) = part {
            if wrote_any {
                out.push_str(delimiter);
            }
            out.push_str(text);
            wrote_any = true;
        }
    }
}

/// Converts the elements of an array to strings the way Spark's CAST to
/// STRING does, so the join sees only `Utf8` values.
fn elements_to_strings(
    values: &ArrayRef,
    options: &SparkCastOptions,
) -> Result<ArrayRef> {
    // A dictionary has the type of its values (see #349), and a fixed-size
    // binary becomes BINARY, so the conversion below only has to handle the
    // layouts of Spark's own types.
    let values = match values.data_type() {
        DataType::Dictionary(_, value_type) => arrow_cast(values, value_type)?,
        DataType::FixedSizeBinary(_) => arrow_cast(values, &DataType::Binary)?,
        _ => Arc::clone(values),
    };
    let from_type = values.data_type().clone();
    match from_type {
        // Spark's CAST handles these the same way Arrow does, including the
        // session time zone for timestamps.
        DataType::Null
        | DataType::Utf8
        | DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::Date32 => cast_array(values, &DataType::Utf8, options),
        // LargeUtf8 and Utf8View hold the same strings as Utf8; Arrow's
        // cast only changes the layout, so the values are identical.
        DataType::LargeUtf8 | DataType::Utf8View => {
            Ok(arrow_cast(&values, &DataType::Utf8)?)
        }
        DataType::UInt8 => {
            Ok(primitive_strings(values.as_primitive::<UInt8Type>(), |v| {
                v.to_string()
            }))
        }
        DataType::UInt16 => Ok(primitive_strings(
            values.as_primitive::<UInt16Type>(),
            |v| v.to_string(),
        )),
        DataType::UInt32 => Ok(primitive_strings(
            values.as_primitive::<UInt32Type>(),
            |v| v.to_string(),
        )),
        DataType::UInt64 => Ok(primitive_strings(
            values.as_primitive::<UInt64Type>(),
            |v| v.to_string(),
        )),
        // Spark's timestamps are microseconds since the epoch; a timestamp of
        // another unit, as a SQL literal produces, is converted first.
        DataType::Timestamp(unit, tz) if unit != TimeUnit::Microsecond => {
            let micros =
                arrow_cast(&values, &DataType::Timestamp(TimeUnit::Microsecond, tz))?;
            cast_array(micros, &DataType::Utf8, options)
        }
        DataType::Timestamp(_, _) => cast_array(values, &DataType::Utf8, options),
        DataType::Float32 => Ok(primitive_strings(
            values.as_primitive::<Float32Type>(),
            spark_float_text,
        )),
        DataType::Float64 => Ok(primitive_strings(
            values.as_primitive::<Float64Type>(),
            spark_float_text,
        )),
        DataType::Decimal32(_, _) => Ok(decimal_strings(
            values.as_primitive::<Decimal32Type>(),
            options.eval_mode,
        )),
        DataType::Decimal128(_, _) => Ok(decimal_strings(
            values.as_primitive::<Decimal128Type>(),
            options.eval_mode,
        )),
        DataType::Decimal256(_, _) => Ok(decimal_strings(
            values.as_primitive::<Decimal256Type>(),
            options.eval_mode,
        )),
        DataType::Binary => Ok(binary_strings(values.as_binary::<i32>())),
        DataType::LargeBinary => Ok(binary_strings(values.as_binary::<i64>())),
        DataType::BinaryView => Ok(binary_view_strings(values.as_binary_view())),
        DataType::Time32(TimeUnit::Second) => Ok(primitive_strings(
            values.as_primitive::<Time32SecondType>(),
            |v| format_time_of_day(i64::from(v), 0),
        )),
        DataType::Time32(TimeUnit::Millisecond) => Ok(primitive_strings(
            values.as_primitive::<Time32MillisecondType>(),
            |v| {
                let v = i64::from(v);
                format_time_of_day(
                    v.div_euclid(1_000),
                    (v.rem_euclid(1_000) * 1_000_000) as u32,
                )
            },
        )),
        DataType::Time64(TimeUnit::Microsecond) => Ok(primitive_strings(
            values.as_primitive::<Time64MicrosecondType>(),
            |v| {
                format_time_of_day(
                    v.div_euclid(1_000_000),
                    (v.rem_euclid(1_000_000) * 1_000) as u32,
                )
            },
        )),
        DataType::Time64(TimeUnit::Nanosecond) => Ok(primitive_strings(
            values.as_primitive::<Time64NanosecondType>(),
            |v| {
                format_time_of_day(
                    v.div_euclid(1_000_000_000),
                    v.rem_euclid(1_000_000_000) as u32,
                )
            },
        )),
        DataType::Interval(arrow::datatypes::IntervalUnit::YearMonth) => Ok(
            primitive_strings(values.as_primitive::<IntervalYearMonthType>(), |months| {
                format!(
                    "{} years {} mons",
                    months.div_euclid(12),
                    months.rem_euclid(12)
                )
            }),
        ),
        DataType::Interval(arrow::datatypes::IntervalUnit::DayTime) => {
            Ok(primitive_strings(
                values.as_primitive::<IntervalDayTimeType>(),
                day_time_text,
            ))
        }
        DataType::Interval(arrow::datatypes::IntervalUnit::MonthDayNano) => {
            Ok(primitive_strings(
                values.as_primitive::<IntervalMonthDayNanoType>(),
                month_day_nano_text,
            ))
        }
        DataType::Duration(TimeUnit::Second) => Ok(primitive_strings(
            values.as_primitive::<arrow::datatypes::DurationSecondType>(),
            |v| day_time_text_from_micros(v * 1_000_000),
        )),
        DataType::Duration(TimeUnit::Millisecond) => Ok(primitive_strings(
            values.as_primitive::<arrow::datatypes::DurationMillisecondType>(),
            |v| day_time_text_from_micros(v * 1_000),
        )),
        DataType::Duration(TimeUnit::Microsecond) => Ok(primitive_strings(
            values.as_primitive::<arrow::datatypes::DurationMicrosecondType>(),
            day_time_text_from_micros,
        )),
        DataType::Duration(TimeUnit::Nanosecond) => Ok(primitive_strings(
            values.as_primitive::<arrow::datatypes::DurationNanosecondType>(),
            |v| day_time_text_from_micros(v.div_euclid(1_000)),
        )),
        other => internal_err!(
            "array_join does not support element type {}",
            spark_sql_type(&other)
        ),
    }
}

/// Converts a primitive array to strings with `format`, preserving NULLs.
fn primitive_strings<T, F>(array: &PrimitiveArray<T>, format: F) -> ArrayRef
where
    T: arrow::datatypes::ArrowPrimitiveType,
    F: Fn(T::Native) -> String,
{
    let mut builder = StringBuilder::with_capacity(array.len(), array.len() * 8);
    for value in array.iter() {
        match value {
            Some(v) => builder.append_value(format(v)),
            None => builder.append_null(),
        }
    }
    Arc::new(builder.finish())
}

/// Formats a float the way Spark's CAST to STRING does: Java's
/// `Double.toString` / `Float.toString`, with `NaN` and `Infinity` as words.
fn spark_float_text<F: Float + LowerExp>(value: F) -> String {
    if value.is_nan() {
        "NaN".to_string()
    } else if value.is_infinite() {
        if value.is_sign_positive() {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        }
    } else {
        java_float_text(value)
    }
}

/// Formats a decimal the way Spark's CAST to STRING does. Legacy mode uses
/// Java's `BigDecimal.toString` (`1.50`, `0E-10`); ANSI and TRY modes use the
/// fixed-scale rendering Arrow uses (`1.50`, `0.00000010`).
fn decimal_strings<T>(array: &PrimitiveArray<T>, eval_mode: EvalMode) -> ArrayRef
where
    T: DecimalType,
    T::Native: std::fmt::Display,
{
    let scale = array.scale();
    let legacy = eval_mode == EvalMode::Legacy;
    let mut builder = StringBuilder::with_capacity(array.len(), array.len() * 8);
    for value in array.iter() {
        match value {
            Some(unscaled) => {
                let unscaled = unscaled.to_string();
                let text = if legacy {
                    java_big_decimal_text(&unscaled, scale)
                } else {
                    plain_decimal_text(&unscaled, scale)
                };
                builder.append_value(text);
            }
            None => builder.append_null(),
        }
    }
    Arc::new(builder.finish())
}

/// Renders a decimal at its declared scale, as Arrow does for an ANSI cast:
/// `150` at scale 2 is `1.50`, `0` at scale 2 is `0.00`, `123` at scale -2 is
/// `12300`.
fn plain_decimal_text(unscaled: &str, scale: i8) -> String {
    let (sign, digits) = match unscaled.strip_prefix('-') {
        Some(digits) => ("-", digits),
        None => ("", unscaled),
    };
    if scale <= 0 {
        let mut text = String::with_capacity(digits.len() + (-scale) as usize);
        text.push_str(sign);
        text.push_str(digits);
        text.extend(std::iter::repeat_n('0', (-scale) as usize));
        text
    } else {
        let scale = scale as usize;
        if digits.len() > scale {
            let (int, frac) = digits.split_at(digits.len() - scale);
            format!("{sign}{int}.{frac}")
        } else {
            let mut text = String::with_capacity(scale + 2);
            text.push_str(sign);
            text.push_str("0.");
            text.extend(std::iter::repeat_n('0', scale - digits.len()));
            text.push_str(digits);
            text
        }
    }
}

/// Converts binary elements to strings the way Spark's CAST from BINARY does:
/// the bytes decoded as UTF-8, with invalid sequences replaced by U+FFFD.
fn binary_strings<O: OffsetSizeTrait>(
    array: &arrow::array::GenericBinaryArray<O>,
) -> ArrayRef {
    let mut builder = StringBuilder::with_capacity(array.len(), array.len() * 8);
    for value in array.iter() {
        match value {
            Some(bytes) => builder.append_value(&String::from_utf8_lossy(bytes)),
            None => builder.append_null(),
        }
    }
    Arc::new(builder.finish())
}

fn binary_view_strings(array: &arrow::array::BinaryViewArray) -> ArrayRef {
    let mut builder = StringBuilder::with_capacity(array.len(), array.len() * 8);
    for value in array.iter() {
        match value {
            Some(bytes) => builder.append_value(&String::from_utf8_lossy(bytes)),
            None => builder.append_null(),
        }
    }
    Arc::new(builder.finish())
}

/// Formats a time of day the way Spark's CAST from TIME does: `HH:mm:ss`,
/// with a fraction only when it is not zero, and trailing zeroes trimmed
/// (`01:02:03.5`, not `01:02:03.500000000`).
fn format_time_of_day(total_seconds: i64, nanos: u32) -> String {
    let hours = total_seconds.div_euclid(3600);
    let minutes = total_seconds.rem_euclid(3600).div_euclid(60);
    let seconds = total_seconds.rem_euclid(60);
    if nanos == 0 {
        format!("{hours:02}:{minutes:02}:{seconds:02}")
    } else {
        let fraction = format!("{nanos:09}");
        format!(
            "{hours:02}:{minutes:02}:{seconds:02}.{}",
            fraction.trim_end_matches('0')
        )
    }
}

/// Formats a day-time interval the way Spark's CAST from a day-time interval
/// does: all four parts are always shown, and the seconds carry six fraction
/// digits (`1 days 12 hours 30 mins 1.001000 secs`,
/// `2 days 0 hours 0 mins 0.000000 secs`).
fn day_time_text(value: IntervalDayTime) -> String {
    let micros = i64::from(value.milliseconds) * 1_000;
    day_time_text_from_micros(i64::from(value.days) * 86_400_000_000 + micros)
}

fn day_time_text_from_micros(total_micros: i64) -> String {
    let days = total_micros.div_euclid(86_400_000_000);
    let rem = total_micros.rem_euclid(86_400_000_000);
    let hours = rem.div_euclid(3_600_000_000);
    let rem = rem.rem_euclid(3_600_000_000);
    let mins = rem.div_euclid(60_000_000);
    let rem = rem.rem_euclid(60_000_000);
    let secs = rem.div_euclid(1_000_000);
    let frac = rem.rem_euclid(1_000_000);
    format!("{days} days {hours} hours {mins} mins {secs}.{frac:06} secs")
}

/// Formats a month-day-nanosecond interval the way Spark's CAST from an
/// interval does: each non-zero part is shown, and an all-zero interval is
/// `0 secs` (`13 mons 8 days 1 hours 1 mins 1.000000000 secs`,
/// `1.000000000 secs`).
fn month_day_nano_text(value: IntervalMonthDayNano) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(5);
    if value.months != 0 {
        parts.push(format!("{} mons", value.months));
    }
    if value.days != 0 {
        parts.push(format!("{} days", value.days));
    }
    let nanos = value.nanoseconds;
    let hours = nanos.div_euclid(3_600_000_000_000);
    let rem = nanos.rem_euclid(3_600_000_000_000);
    let mins = rem.div_euclid(60_000_000_000);
    let rem = rem.rem_euclid(60_000_000_000);
    let secs = rem.div_euclid(1_000_000_000);
    let frac = rem.rem_euclid(1_000_000_000);
    if hours != 0 {
        parts.push(format!("{hours} hours"));
    }
    if mins != 0 {
        parts.push(format!("{mins} mins"));
    }
    if secs != 0 || frac != 0 {
        parts.push(format!("{secs}.{frac:09} secs"));
    } else if parts.is_empty() {
        parts.push("0 secs".to_string());
    }
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::utils::test::test_scalar_function;
    use arrow::array::{
        ArrayRef, BinaryBuilder, Decimal128Array, Float64Array, Int64Array,
        IntervalYearMonthArray, ListArray, ListBuilder, StringArray,
    };
    use arrow::datatypes::{Field, Int32Type};
    use datafusion_common::ScalarValue;
    use datafusion_expr::ReturnFieldArgs;

    fn list_of_int64(values: Vec<Option<Vec<Option<i64>>>>) -> ArrayRef {
        let mut builder = ListBuilder::new(Int64Array::builder(0));
        for row in values {
            match row {
                Some(elements) => {
                    for element in elements {
                        builder.values().append_option(element);
                    }
                    builder.append(true);
                }
                None => builder.append(false),
            }
        }
        Arc::new(builder.finish()) as ArrayRef
    }

    fn list_of_float64(values: Vec<Option<Vec<Option<f64>>>>) -> ArrayRef {
        let mut builder = ListBuilder::new(Float64Array::builder(0));
        for row in values {
            match row {
                Some(elements) => {
                    for element in elements {
                        builder.values().append_option(element);
                    }
                    builder.append(true);
                }
                None => builder.append(false),
            }
        }
        Arc::new(builder.finish()) as ArrayRef
    }

    fn invoke(
        array: ArrayRef,
        delimiter: ArrayRef,
        replacement: Option<ArrayRef>,
    ) -> Result<ArrayRef> {
        invoke_with_mode(array, delimiter, replacement, EvalMode::Legacy)
    }

    fn invoke_with_mode(
        array: ArrayRef,
        delimiter: ArrayRef,
        replacement: Option<ArrayRef>,
        eval_mode: EvalMode,
    ) -> Result<ArrayRef> {
        let options = SparkCastOptions::new(eval_mode)
            .with_timezone(SparkTimeZone::parse("UTC").unwrap());
        array_join_kernel(&array, &delimiter, replacement.as_ref(), &options)
    }

    fn strings(array: &ArrayRef) -> Vec<Option<String>> {
        let array = array.as_string::<i32>();
        array.iter().map(|v| v.map(|s| s.to_string())).collect()
    }

    #[test]
    fn test_return_type_is_utf8() -> Result<()> {
        let func = SparkArrayJoin::new();
        assert_eq!(func.return_type(&[])?, DataType::Utf8);
        Ok(())
    }

    #[test]
    fn test_return_field_follows_arg_nullability() -> Result<()> {
        let func = SparkArrayJoin::new();
        let list = Arc::new(Field::new(
            "a",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        ));
        let delim = Arc::new(Field::new("d", DataType::Utf8, false));
        let out = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &[list, Arc::clone(&delim)],
            scalar_arguments: &[None, None],
        })?;
        assert_eq!(out.data_type(), &DataType::Utf8);
        assert!(out.is_nullable(), "nullable when an argument is");

        let list = Arc::new(Field::new(
            "a",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            false,
        ));
        let out = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &[list, delim],
            scalar_arguments: &[None, None],
        })?;
        assert!(!out.is_nullable(), "not nullable when no argument is");
        Ok(())
    }

    #[test]
    fn test_coerce_types_accepts_castable_elements() -> Result<()> {
        let func = SparkArrayJoin::new();
        let cases = [
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true))),
            DataType::List(Arc::new(Field::new("item", DataType::UInt64, true))),
            DataType::List(Arc::new(Field::new("item", DataType::Float64, true))),
            DataType::LargeList(Arc::new(Field::new(
                "item",
                DataType::Decimal128(10, 2),
                true,
            ))),
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Boolean, true)),
                2,
            ),
        ];
        for array_type in cases {
            let coerced = func.coerce_types(&[array_type.clone(), DataType::Utf8])?;
            assert_eq!(coerced, vec![array_type, DataType::Utf8]);
        }
        Ok(())
    }

    #[test]
    fn test_coerce_types_rejects_non_array() {
        let func = SparkArrayJoin::new();
        let err = func
            .coerce_types(&[DataType::Int64, DataType::Utf8])
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE]"),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains(
                "requires the \"ARRAY\" type, however it has the type \"BIGINT\""
            ),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_coerce_types_rejects_nested_array() {
        let func = SparkArrayJoin::new();
        let nested = DataType::List(Arc::new(Field::new(
            "item",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        )));
        let err = func.coerce_types(&[nested, DataType::Utf8]).unwrap_err();
        assert!(
            err.to_string()
                .contains("[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE]"),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string()
                .contains("requires the \"ARRAY<STRING>\" type"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_coerce_types_rejects_non_string_delimiter() {
        let func = SparkArrayJoin::new();
        let array_type =
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));
        let err = func
            .coerce_types(&[array_type, DataType::Int32])
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE]"),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains(
                "The second parameter of `array_join` requires the \"STRING\" type, however it has the type \"INT\""
            ),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_coerce_types_rejects_non_string_replacement() {
        let func = SparkArrayJoin::new();
        let array_type =
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));
        let err = func
            .coerce_types(&[array_type, DataType::Utf8, DataType::Boolean])
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE]"),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains(
                "The third parameter of `array_join` requires the \"STRING\" type, however it has the type \"BOOLEAN\""
            ),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_coerce_types_wrong_arg_count() {
        let func = SparkArrayJoin::new();
        let array_type =
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));
        let err = func.coerce_types(&[array_type]).unwrap_err();
        assert!(
            err.to_string()
                .contains("[WRONG_NUM_ARGS.WITHOUT_SUGGESTION]"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_coerce_types_null_becomes_expected_type() -> Result<()> {
        let func = SparkArrayJoin::new();
        let coerced = func.coerce_types(&[DataType::Null, DataType::Null])?;
        assert_eq!(
            coerced,
            vec![
                DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                DataType::Utf8,
            ]
        );
        Ok(())
    }

    #[test]
    fn test_join_strings() -> Result<()> {
        let array = list_of_int64(vec![
            Some(vec![Some(1), Some(2)]),
            Some(vec![Some(1), None, Some(2)]),
            Some(vec![None]),
            Some(vec![]),
            None,
        ]);
        // Int64 elements are joined after conversion, to keep the test on the
        // kernel rather than on a string builder.
        let delimiter =
            Arc::new(StringArray::from(vec![",", ",", ",", ",", ","])) as ArrayRef;
        let out = invoke(array, delimiter, None)?;
        assert_eq!(
            strings(&out),
            vec![
                Some("1,2".to_string()),
                Some("1,2".to_string()),
                Some("".to_string()),
                Some("".to_string()),
                None,
            ]
        );
        Ok(())
    }

    #[test]
    fn test_join_with_replacement() -> Result<()> {
        let array = list_of_int64(vec![
            Some(vec![Some(1), None, Some(2)]),
            Some(vec![None]),
            Some(vec![Some(1), Some(2)]),
        ]);
        let delimiter = Arc::new(StringArray::from(vec![",", ",", ","])) as ArrayRef;
        let replacement =
            Arc::new(StringArray::from(vec!["NULL", "NULL", "NULL"])) as ArrayRef;
        let out = invoke(array, delimiter, Some(replacement))?;
        assert_eq!(
            strings(&out),
            vec![
                Some("1,NULL,2".to_string()),
                Some("NULL".to_string()),
                Some("1,2".to_string()),
            ]
        );
        Ok(())
    }

    #[test]
    fn test_null_delimiter_or_replacement_gives_null_row() -> Result<()> {
        let array = list_of_int64(vec![
            Some(vec![Some(1)]),
            Some(vec![Some(1)]),
            Some(vec![Some(1)]),
        ]);
        let delimiter =
            Arc::new(StringArray::from(vec![Some(","), None, Some(",")])) as ArrayRef;
        let replacement =
            Arc::new(StringArray::from(vec![Some("NULL"), Some("NULL"), None]))
                as ArrayRef;
        let out = invoke(array, delimiter, Some(replacement))?;
        assert_eq!(strings(&out), vec![Some("1".to_string()), None, None,]);
        Ok(())
    }

    #[test]
    fn test_floats_use_java_to_string() -> Result<()> {
        let array = list_of_float64(vec![Some(vec![
            Some(2.0),
            Some(1.0e10),
            Some(f64::NAN),
            Some(f64::INFINITY),
            Some(-0.0),
        ])]);
        let delimiter = Arc::new(StringArray::from(vec![", "])) as ArrayRef;
        let out = invoke(array, delimiter, None)?;
        assert_eq!(
            strings(&out),
            vec![Some("2.0, 1.0E10, NaN, Infinity, -0.0".to_string())]
        );
        Ok(())
    }

    #[test]
    fn test_decimals_keep_scale() -> Result<()> {
        // DECIMAL(10,8): unscaled 10 is 0.0000001 and 150 is 0.0000015. Legacy
        // mode renders them the way Java's BigDecimal.toString does, while
        // ANSI mode renders them at the declared scale.
        let values = Arc::new(
            Decimal128Array::from(vec![Some(10), Some(150), None])
                .with_precision_and_scale(10, 8)
                .unwrap(),
        ) as ArrayRef;
        let field = Arc::new(Field::new("item", values.data_type().clone(), true));
        let offsets = OffsetBuffer::new(vec![0, 3].into());
        let array = Arc::new(ListArray::new(field, offsets, values, None)) as ArrayRef;
        let delimiter = Arc::new(StringArray::from(vec![", "])) as ArrayRef;

        let out = invoke_with_mode(
            Arc::clone(&array),
            Arc::clone(&delimiter),
            None,
            EvalMode::Legacy,
        )?;
        assert_eq!(strings(&out), vec![Some("1.0E-7, 0.00000150".to_string())]);

        let out = invoke_with_mode(array, delimiter, None, EvalMode::Ansi)?;
        assert_eq!(
            strings(&out),
            vec![Some("0.00000010, 0.00000150".to_string())]
        );
        Ok(())
    }

    #[test]
    fn test_plain_decimal_text() {
        assert_eq!(plain_decimal_text("150", 2), "1.50");
        assert_eq!(plain_decimal_text("0", 2), "0.00");
        assert_eq!(plain_decimal_text("123", 0), "123");
        assert_eq!(plain_decimal_text("123", -2), "12300");
        assert_eq!(plain_decimal_text("-5", 2), "-0.05");
        assert_eq!(plain_decimal_text("10", 8), "0.00000010");
    }

    #[test]
    fn test_format_time_of_day() {
        assert_eq!(format_time_of_day(45296, 0), "12:34:56");
        assert_eq!(format_time_of_day(45296, 500_000_000), "12:34:56.5");
        assert_eq!(format_time_of_day(0, 1_000), "00:00:00.000001");
    }

    #[test]
    fn test_month_day_nano_text() {
        assert_eq!(
            month_day_nano_text(IntervalMonthDayNano {
                months: 13,
                days: 8,
                nanoseconds: 3_661_000_000_000,
            }),
            "13 mons 8 days 1 hours 1 mins 1.000000000 secs"
        );
        assert_eq!(
            month_day_nano_text(IntervalMonthDayNano {
                months: 0,
                days: 0,
                nanoseconds: 0,
            }),
            "0 secs"
        );
        assert_eq!(
            month_day_nano_text(IntervalMonthDayNano {
                months: 0,
                days: 0,
                nanoseconds: 1_000_000_000,
            }),
            "1.000000000 secs"
        );
    }

    #[test]
    fn test_day_time_text() {
        assert_eq!(
            day_time_text(IntervalDayTime {
                days: 1,
                milliseconds: 45_001_001,
            }),
            "1 days 12 hours 30 mins 1.001000 secs"
        );
        assert_eq!(
            day_time_text(IntervalDayTime {
                days: 2,
                milliseconds: 0,
            }),
            "2 days 0 hours 0 mins 0.000000 secs"
        );
    }

    #[test]
    fn test_year_month_intervals_use_years_and_mons() -> Result<()> {
        // YearMonth intervals have no SQL constructor on main yet
        // (`make_ym_interval` is a separate, unmerged PR), so build the array
        // directly instead of going through the `.slt`.
        let values =
            Arc::new(IntervalYearMonthArray::from(vec![Some(14), Some(0)])) as ArrayRef;
        let field = Arc::new(Field::new("item", values.data_type().clone(), true));
        let offsets = OffsetBuffer::new(vec![0, 2].into());
        let array = Arc::new(ListArray::new(field, offsets, values, None)) as ArrayRef;
        let delimiter = Arc::new(StringArray::from(vec![", "])) as ArrayRef;
        let out = invoke(array, delimiter, None)?;
        assert_eq!(
            strings(&out),
            vec![Some("1 years 2 mons, 0 years 0 mons".to_string())]
        );
        Ok(())
    }

    #[test]
    fn test_scalar_args_return_scalar() -> Result<()> {
        // All-scalar input gives a scalar result, as constant folding needs.
        test_scalar_function!(
            SparkArrayJoin::new(),
            vec![
                ColumnarValue::Scalar(ScalarValue::List(Arc::new(
                    ListArray::from_iter_primitive::<Int32Type, _, _>(vec![Some(vec![
                        Some(1),
                        None,
                        Some(2)
                    ],)]),
                ))),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some(",".to_string()))),
            ],
            Ok(Some("1,2")),
            &str,
            DataType::Utf8,
            StringArray
        );
        Ok(())
    }

    #[test]
    fn test_binary_elements_are_lossy_utf8() -> Result<()> {
        let mut builder = ListBuilder::new(BinaryBuilder::new());
        builder.values().append_value(b"a");
        builder.values().append_value([0xff, b'b']);
        builder.append(true);
        let array = Arc::new(builder.finish()) as ArrayRef;
        let delimiter = Arc::new(StringArray::from(vec![","])) as ArrayRef;
        let out = invoke(array, delimiter, None)?;
        assert_eq!(strings(&out), vec![Some("a,\u{FFFD}b".to_string())]);
        Ok(())
    }
}
