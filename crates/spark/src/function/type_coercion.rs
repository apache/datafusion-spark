// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark's rules for finding a common type of several arguments, from its `TypeCoercion`
//! and `AnsiTypeCoercion`, on the Arrow types that Spark's types map to. Also the checks
//! and type names that the errors for those arguments use.
//!
//! These are for functions that need one type for several arguments, such as
//! `array_position`. They are not Spark's implicit casts to a function's declared input
//! types, which the functions do through their [`datafusion_expr::Signature`].

use std::ops::Range;
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Fields, IntervalUnit};
use datafusion_common::{
    DataFusionError, Result, internal_err, plan_datafusion_err, plan_err,
};

/// Spark's `findTightestCommonType`. `ansi_mode` picks between `AnsiTypeCoercion` and
/// `TypeCoercion`, which differ only in that ANSI widens an integer and a FLOAT to DOUBLE.
/// Arrays, maps and structs are widened element by element with this function.
pub(crate) fn tightest_common_type(
    left: &DataType,
    right: &DataType,
    ansi_mode: bool,
) -> Option<DataType> {
    use DataType::*;
    // Spark has no dictionary types. A dictionary-encoded argument, such as a
    // Parquet string column, has the type of its values.
    if let Dictionary(_, value) = left {
        return tightest_common_type(value, right, ansi_mode);
    }
    if let Dictionary(_, value) = right {
        return tightest_common_type(left, value, ansi_mode);
    }
    // Nested types are widened field by field below, which also unwraps nested dictionaries.
    if left == right && !left.is_nested() {
        return Some(left.clone());
    }
    if let (Some(l), Some(r)) = (numeric_precedence(left), numeric_precedence(right)) {
        let wider = if l >= r { left } else { right };
        // With ANSI mode on, an integer and a FLOAT widen to DOUBLE, which holds every INT
        // exactly.
        return Some(if ansi_mode && *wider == Float32 {
            Float64
        } else {
            wider.clone()
        });
    }
    match (left, right) {
        (Null, other) | (other, Null) => Some(other.clone()),
        // Spark has one string type and one binary type.
        (l, r) if l.is_string() && r.is_string() => Some(wider_physical_type(l, r)),
        (l, r) if is_binary(l) && is_binary(r) => Some(wider_physical_type(l, r)),
        // The decimal must hold every value of the integral type.
        (int, Decimal128(p, s)) | (Decimal128(p, s), int) => {
            let digits = integral_digits(int)?;
            (*p as i16 - *s as i16 >= digits).then_some(Decimal128(*p, *s))
        }
        (Date32, ts @ Timestamp(_, _)) | (ts @ Timestamp(_, _), Date32) => {
            Some(ts.clone())
        }
        // TIMESTAMP_NTZ and TIMESTAMP widen to TIMESTAMP.
        (Timestamp(lu, ltz), Timestamp(ru, rtz)) => Some(Timestamp(
            // Arrow orders the units from Second to Nanosecond.
            (*lu).max(*ru),
            ltz.clone().or_else(|| rtz.clone()),
        )),
        _ => complex_type(left, right, &|l, r| tightest_common_type(l, r, ansi_mode)),
    }
}

/// Spark's `findWiderTypeWithoutStringPromotionForTwo`: the tightest common type, then a
/// decimal wide enough for both, then the same for the elements of arrays and the fields of
/// structs. Strings are never promoted. `ansi_mode` picks between `AnsiTypeCoercion` and
/// `TypeCoercion`, which differ only in that ANSI widens an integer and a FLOAT to DOUBLE.
pub(crate) fn wider_type(
    left: &DataType,
    right: &DataType,
    ansi_mode: bool,
) -> Option<DataType> {
    tightest_common_type(left, right, ansi_mode)
        .or_else(|| wider_decimal_type(left, right))
        .or_else(|| complex_type(left, right, &|l, r| wider_type(l, r, ansi_mode)))
}

/// Spark's `findWiderTypeWithoutStringPromotion`: the [`wider_type`] of all `types`, or `None`
/// if there is none.
pub(crate) fn find_wider_type_without_string_promotion(
    types: &[DataType],
    ansi_mode: bool,
) -> Option<DataType> {
    types.iter().try_fold(DataType::Null, |common, t| {
        wider_type(&common, t, ansi_mode)
    })
}

/// Spark's `findWiderTypeForTwo`: the tightest common type, then a decimal wide enough for
/// both, then promotion of a string to the other type, then the same for the elements of
/// arrays, the keys and values of maps and the fields of structs. `ansi_mode` picks between
/// `AnsiTypeCoercion` and `TypeCoercion`, which promote a string differently.
fn wider_type_with_string_promotion(
    left: &DataType,
    right: &DataType,
    ansi_mode: bool,
) -> Option<DataType> {
    tightest_common_type(left, right, ansi_mode)
        .or_else(|| wider_decimal_type(left, right))
        .or_else(|| {
            if ansi_mode {
                ansi_string_promotion(left, right)
            } else {
                string_promotion(left, right)
            }
        })
        .or_else(|| {
            complex_type(left, right, &|l, r| {
                wider_type_with_string_promotion(l, r, ansi_mode)
            })
        })
}

/// Spark's `findWiderCommonType`: the common type of all `types`, with strings promoted, or
/// `None` if there is none.
pub(crate) fn find_wider_common_type(
    types: &[DataType],
    ansi_mode: bool,
) -> Option<DataType> {
    let widen = |common: DataType, t: &DataType| {
        wider_type_with_string_promotion(&common, t, ansi_mode)
    };
    if ansi_mode {
        return types.iter().try_fold(DataType::Null, widen);
    }
    // `TypeCoercion` does not widen associatively when a string is involved, so it widens the
    // distinct types that contain a string first. `(TIMESTAMP, INT, STRING)` is then STRING,
    // rather than depending on the order of the arguments.
    let mut ordered: Vec<&DataType> = Vec::with_capacity(types.len());
    for t in types.iter().filter(|t| has_string_type(t)) {
        if !ordered.contains(&t) {
            ordered.push(t);
        }
    }
    ordered.extend(types.iter().filter(|t| !has_string_type(t)));
    ordered.into_iter().try_fold(DataType::Null, widen)
}

/// How Spark lists the argument types in a `DATA_DIFF_TYPES` error.
#[derive(Debug, Clone, Copy)]
pub(crate) enum DiffTypesList {
    /// `["INT", "ARRAY<INT>"]`, as `If` writes it.
    Bracketed,
    /// `("INT" or "ARRAY<INT>")`, as `TypeUtils.checkForSameTypeInputExpr` writes it, which
    /// is what `CreateArray` uses.
    Alternatives,
}

/// The argument types for a function whose result type merges the types of the arguments in
/// `merged`, like a Spark `ComplexTypeMergingExpression`: each of them becomes their
/// [`find_wider_common_type`], and the other arguments keep their type. Without a common
/// type, it is Spark's `DATA_DIFF_TYPES` error for the function `name`.
pub(crate) fn merge_arg_types(
    name: &str,
    arg_types: &[DataType],
    merged: Range<usize>,
    ansi_mode: bool,
    list: DiffTypesList,
) -> Result<Vec<DataType>> {
    let Some(types) = arg_types.get(merged.clone()) else {
        return internal_err!(
            "`{name}` merges the arguments {merged:?}, but it has {} arguments",
            arg_types.len()
        );
    };
    let Some(common) = find_wider_common_type(types, ansi_mode) else {
        let types = types
            .iter()
            .map(|t| format!("\"{}\"", spark_sql_type(t)))
            .collect::<Vec<_>>();
        let types = match list {
            DiffTypesList::Bracketed => format!("[{}]", types.join(", ")),
            DiffTypesList::Alternatives => format!("({})", types.join(" or ")),
        };
        return plan_err!(
            "[DATATYPE_MISMATCH.DATA_DIFF_TYPES] Input to `{name}` should all be the same \
             type, but it's {types}. SQLSTATE: 42K09"
        );
    };
    let mut arg_types = arg_types.to_vec();
    arg_types[merged].fill(common);
    Ok(arg_types)
}

/// Spark's `hasStringType`: whether the type is a string or an array of them.
fn has_string_type(data_type: &DataType) -> bool {
    match data_type {
        DataType::List(f) | DataType::LargeList(f) | DataType::FixedSizeList(f, _) => {
            has_string_type(f.data_type())
        }
        other => value_type(other).is_string(),
    }
}

/// Spark has no dictionary-encoded types, so one is its value type.
fn value_type(data_type: &DataType) -> &DataType {
    match data_type {
        DataType::Dictionary(_, value) => value_type(value),
        other => other,
    }
}

/// Whether the type is one of Spark's `AtomicType`s, which is every type but `NULL`, an
/// array, map or struct, and a `CalendarIntervalType`.
fn is_atomic(data_type: &DataType) -> bool {
    use DataType::*;
    matches!(
        data_type,
        Boolean
            | Int8
            | Int16
            | Int32
            | Int64
            | Float32
            | Float64
            | Decimal128(_, _)
            | Utf8
            | LargeUtf8
            | Utf8View
            | Binary
            | LargeBinary
            | BinaryView
            | Date32
            | Timestamp(_, _)
            | Time64(_)
            | Interval(IntervalUnit::YearMonth)
            | Duration(_)
    )
}

/// Spark's `TypeCoercion.stringPromotion`: a string and any other atomic type but `BOOLEAN`
/// and `BINARY` promote to the string.
fn string_promotion(left: &DataType, right: &DataType) -> Option<DataType> {
    let (left, right) = (value_type(left), value_type(right));
    match (left, right) {
        (string, other) | (other, string)
            if string.is_string()
                && is_atomic(other)
                && !is_binary(other)
                && *other != DataType::Boolean =>
        {
            Some(string.clone())
        }
        _ => None,
    }
}

/// Spark's `AnsiStringPromotionTypeCoercion.findWiderTypeForString`: a string promotes to
/// BIGINT with an integer, to DOUBLE with a floating-point number or a decimal, and to the
/// type of any other atomic type, except an interval, which has none.
fn ansi_string_promotion(left: &DataType, right: &DataType) -> Option<DataType> {
    use DataType::*;
    let (left, right) = (value_type(left), value_type(right));
    let other = match (left.is_string(), right.is_string()) {
        (true, false) => right,
        (false, true) => left,
        _ => return None,
    };
    match other {
        Int8 | Int16 | Int32 | Int64 => Some(Int64),
        Float32 | Float64 | Decimal128(_, _) => Some(Float64),
        Interval(_) | Duration(_) => None,
        other if is_atomic(other) => Some(other.clone()),
        _ => None,
    }
}

/// Spark's `findWiderTypeForDecimal`, with `DecimalType.boundedPreferIntegralDigits`, which
/// gives up fractional digits rather than integral ones when the precision exceeds 38.
fn wider_decimal_type(left: &DataType, right: &DataType) -> Option<DataType> {
    use DataType::*;
    let (left, right) = (value_type(left), value_type(right));
    let (p1, s1, p2, s2) = match (left, right) {
        (Decimal128(p1, s1), Decimal128(p2, s2)) => {
            (*p1 as i16, *s1 as i16, *p2 as i16, *s2 as i16)
        }
        (int, Decimal128(p, s)) | (Decimal128(p, s), int)
            if integral_digits(int).is_some() =>
        {
            (integral_digits(int)?, 0, *p as i16, *s as i16)
        }
        (Float32 | Float64, Decimal128(_, _)) | (Decimal128(_, _), Float32 | Float64) => {
            return Some(Float64);
        }
        _ => return None,
    };
    let scale = s1.max(s2);
    let range = (p1 - s1).max(p2 - s2);
    let precision = scale + range;
    const MAX_PRECISION: i16 = 38;
    if precision <= MAX_PRECISION {
        Some(Decimal128(precision as u8, scale as i8))
    } else {
        let scale = (scale - (precision - MAX_PRECISION)).max(0);
        Some(Decimal128(MAX_PRECISION as u8, scale as i8))
    }
}

/// Spark's `findTypeForComplex`: widens the elements of arrays, the keys and values of maps,
/// and the fields of structs with `find_type`. A nested field is nullable if it is on either
/// side or if a cast to it can return NULL. Struct fields must have the same names in the same order. Spark compares them
/// ignoring case, but DataFusion cannot cast between structs whose field names differ only
/// in case, so this requires an exact match.
fn complex_type(
    left: &DataType,
    right: &DataType,
    find_type: &dyn Fn(&DataType, &DataType) -> Option<DataType>,
) -> Option<DataType> {
    use DataType::*;
    match (left, right) {
        (
            List(lf) | LargeList(lf) | FixedSizeList(lf, _),
            List(rf) | LargeList(rf) | FixedSizeList(rf, _),
        ) => {
            let item = find_type(lf.data_type(), rf.data_type())?;
            let nullable = nullable_after_cast(lf, rf, &item);
            let field = Arc::new(Field::new(lf.name(), item, nullable));
            Some(match (left, right) {
                (FixedSizeList(_, ln), FixedSizeList(_, rn)) if ln == rn => {
                    FixedSizeList(field, *ln)
                }
                (LargeList(_), _) | (_, LargeList(_)) => LargeList(field),
                _ => List(field),
            })
        }
        (Struct(lf), Struct(rf)) if lf.len() == rf.len() => {
            let fields = lf
                .iter()
                .zip(rf.iter())
                .map(|(a, b)| {
                    if a.name() != b.name() {
                        return None;
                    }
                    let data_type = find_type(a.data_type(), b.data_type())?;
                    let nullable = nullable_after_cast(a, b, &data_type);
                    Some(Field::new(a.name(), data_type, nullable))
                })
                .collect::<Option<Vec<_>>>()?;
            Some(Struct(Fields::from(fields)))
        }
        // The entries are a struct of the key and the value. Spark's `MapType` has no field
        // names, so the key and the value are matched by position.
        (Map(lf, sorted), Map(rf, _)) => {
            let (Struct(lkv), Struct(rkv)) = (lf.data_type(), rf.data_type()) else {
                return None;
            };
            let ([lk, lv], [rk, rv]) = (&lkv[..], &rkv[..]) else {
                return None;
            };
            // Spark rejects a key type that the cast can make NULL (`Cast.forceNullable`).
            let key = find_type(lk.data_type(), rk.data_type()).filter(|key| {
                !force_nullable(lk.data_type(), key)
                    && !force_nullable(rk.data_type(), key)
            })?;
            let value = find_type(lv.data_type(), rv.data_type())?;
            let value_nullable = nullable_after_cast(lv, rv, &value);
            let entries = Struct(Fields::from(vec![
                Field::new(lk.name(), key, false),
                Field::new(lv.name(), value, value_nullable),
            ]));
            Some(Map(
                Arc::new(Field::new(lf.name(), entries, false)),
                *sorted,
            ))
        }
        _ => None,
    }
}

/// Whether the field that both fields widen to is nullable, as in Spark's `findTypeForComplex`:
/// if either field is, or if the cast of either one to `widened` can return NULL.
fn nullable_after_cast(left: &Field, right: &Field, widened: &DataType) -> bool {
    left.is_nullable()
        || right.is_nullable()
        || force_nullable(left.data_type(), widened)
        || force_nullable(right.data_type(), widened)
}

/// Spark's `Cast.forceNullable`, for the casts that these rules produce. Of those, Spark
/// marks only DATE to TIMESTAMP_NTZ, and a string to anything but a string or binary, which
/// is how ANSI promotes a string, as ones that can return NULL.
pub(crate) fn force_nullable(from: &DataType, to: &DataType) -> bool {
    match from {
        DataType::Dictionary(_, value) => force_nullable(value, to),
        _ if from.is_string() => !to.is_string() && !is_binary(to),
        _ => matches!((from, to), (DataType::Date32, DataType::Timestamp(_, None))),
    }
}

/// Spark's `OrderUtils.isOrderable`. Spark cannot order maps or `CalendarIntervalType`, which
/// is `Interval(MonthDayNano)` in Arrow, at any depth.
pub(crate) fn is_orderable(data_type: &DataType) -> bool {
    match data_type {
        DataType::Map(_, _)
        | DataType::Union(_, _)
        | DataType::Interval(IntervalUnit::MonthDayNano) => false,
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _) => is_orderable(field.data_type()),
        DataType::Struct(fields) => fields.iter().all(|f| is_orderable(f.data_type())),
        DataType::Dictionary(_, value) => is_orderable(value),
        _ => true,
    }
}

/// Whether the structs in two types, at any depth, have the same field types. With ANSI mode
/// off, Spark's implicit cast cannot change the field types of a struct, so a function that
/// casts its arguments to their tightest common type rejects such structs, as
/// `array_position` does. With ANSI mode on, Spark widens the field types.
pub(crate) fn struct_field_types_match(left: &DataType, right: &DataType) -> bool {
    use DataType::*;
    match (left, right) {
        (Dictionary(_, l), r) | (r, Dictionary(_, l)) => struct_field_types_match(l, r),
        (
            List(l) | LargeList(l) | FixedSizeList(l, _),
            List(r) | LargeList(r) | FixedSizeList(r, _),
        ) => struct_field_types_match(l.data_type(), r.data_type()),
        // The entries are a struct of the key and the value, which are checked on their own.
        (Map(l, _), Map(r, _)) => match (l.data_type(), r.data_type()) {
            (Struct(l), Struct(r)) => l
                .iter()
                .zip(r.iter())
                .all(|(a, b)| struct_field_types_match(a.data_type(), b.data_type())),
            _ => true,
        },
        (Struct(_), Struct(_)) => same_type(left, right),
        _ => true,
    }
}

/// Whether two types are equal when the nullability of nested fields is ignored, like
/// Spark's `DataTypeUtils.sameType`.
fn same_type(left: &DataType, right: &DataType) -> bool {
    use DataType::*;
    match (left, right) {
        (Dictionary(_, l), r) | (r, Dictionary(_, l)) => same_type(l, r),
        (List(l), List(r)) | (LargeList(l), LargeList(r)) | (Map(l, _), Map(r, _)) => {
            same_type(l.data_type(), r.data_type())
        }
        (FixedSizeList(l, ln), FixedSizeList(r, rn)) => {
            ln == rn && same_type(l.data_type(), r.data_type())
        }
        (Struct(l), Struct(r)) => {
            l.len() == r.len()
                && l.iter().zip(r.iter()).all(|(a, b)| {
                    a.name() == b.name() && same_type(a.data_type(), b.data_type())
                })
        }
        _ => left == right,
    }
}

/// The name Spark's `toSQLType` gives the Spark type that an Arrow type maps to, for error
/// messages. Arrow types without a Spark counterpart use their Arrow name.
pub(crate) fn spark_sql_type(data_type: &DataType) -> String {
    use DataType::*;
    match data_type {
        Null => "VOID".to_string(),
        Boolean => "BOOLEAN".to_string(),
        Int8 => "TINYINT".to_string(),
        Int16 => "SMALLINT".to_string(),
        Int32 => "INT".to_string(),
        Int64 => "BIGINT".to_string(),
        Float32 => "FLOAT".to_string(),
        Float64 => "DOUBLE".to_string(),
        Decimal128(p, s) => format!("DECIMAL({p},{s})"),
        Utf8 | LargeUtf8 | Utf8View => "STRING".to_string(),
        Binary | LargeBinary | BinaryView => "BINARY".to_string(),
        Date32 => "DATE".to_string(),
        Timestamp(_, Some(_)) => "TIMESTAMP".to_string(),
        Timestamp(_, None) => "TIMESTAMP_NTZ".to_string(),
        Interval(IntervalUnit::MonthDayNano) => "INTERVAL".to_string(),
        Interval(IntervalUnit::YearMonth) => "INTERVAL YEAR TO MONTH".to_string(),
        Duration(_) => "INTERVAL DAY TO SECOND".to_string(),
        // Arrow has no TIME precision. Spark's `make_time` returns TIME(6).
        Time64(_) => "TIME(6)".to_string(),
        List(field) | LargeList(field) | FixedSizeList(field, _) => {
            format!("ARRAY<{}>", spark_sql_type(field.data_type()))
        }
        Struct(fields) => format!(
            "STRUCT<{}>",
            fields
                .iter()
                .map(|f| format!(
                    "{}: {}{}",
                    quote_if_needed(f.name()),
                    spark_sql_type(f.data_type()),
                    if f.is_nullable() { "" } else { " NOT NULL" }
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Map(entries, _) => match entries.data_type() {
            Struct(kv) if let [k, v] = &kv[..] => format!(
                "MAP<{}, {}>",
                spark_sql_type(k.data_type()),
                spark_sql_type(v.data_type())
            ),
            other => format!("MAP<{other}>"),
        },
        Dictionary(_, value) => spark_sql_type(value),
        other => other.to_string(),
    }
}

/// Spark's `QuotingUtils.quoteIfNeeded`, which `StructField.sql` uses for field names.
fn quote_if_needed(name: &str) -> String {
    let mut chars = name.chars();
    let plain = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if plain {
        name.to_string()
    } else {
        format!("`{}`", name.replace('`', "``"))
    }
}

/// Unlike [`DataType::is_binary`], this leaves out `FixedSizeBinary`, which
/// [`wider_physical_type`] cannot widen.
fn is_binary(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView
    )
}

/// Of two physical layouts of the same Spark string or binary type, the one that can hold the
/// values of both.
fn wider_physical_type(left: &DataType, right: &DataType) -> DataType {
    use DataType::*;
    match (left, right) {
        (LargeUtf8, _) | (_, LargeUtf8) => LargeUtf8,
        (LargeBinary, _) | (_, LargeBinary) => LargeBinary,
        (Utf8View, _) | (_, Utf8View) => Utf8View,
        (BinaryView, _) | (_, BinaryView) => BinaryView,
        _ => left.clone(),
    }
}

/// The precision of Spark's `DecimalType.forType` for an integral type.
fn integral_digits(data_type: &DataType) -> Option<i16> {
    match data_type {
        DataType::Int8 => Some(3),
        DataType::Int16 => Some(5),
        DataType::Int32 => Some(10),
        DataType::Int64 => Some(20),
        _ => None,
    }
}

/// Spark's `numericPrecedence`, which leaves out decimals.
fn numeric_precedence(data_type: &DataType) -> Option<u8> {
    match data_type {
        DataType::Int8 => Some(0),
        DataType::Int16 => Some(1),
        DataType::Int32 => Some(2),
        DataType::Int64 => Some(3),
        DataType::Float32 => Some(4),
        DataType::Float64 => Some(5),
        _ => None,
    }
}

/// How [`coerce_array_and_element`] handles untyped `NULL` and non-array first arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArrayNullMode {
    /// Reject untyped `NULL` in either argument with `[DATATYPE_MISMATCH.NULL_TYPE]`,
    /// and non-array first arguments with `[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE]`
    /// (`array_contains`).
    RejectAnyNull,
    /// Reject an untyped `NULL` array or `NULL` common element type with
    /// `[DATATYPE_MISMATCH.NULL_TYPE]`, and non-array first arguments with
    /// `[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE]` (`array_position`).
    RejectNullArray,
    /// Report any non-array first argument (including `NULL`) with
    /// `[DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES]`, and accept a `NULL` common
    /// element type (`array_remove`).
    AllowNull,
}

/// Builds Spark's `[DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES]` error for array functions
/// whose element type does not match the search/inserted value.
pub(crate) fn array_diff_types_err(
    name: &str,
    array: &DataType,
    element: &DataType,
) -> DataFusionError {
    plan_datafusion_err!(
        "[DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES] Input to `{name}` should have \
         been \"ARRAY\" followed by a value with same element type, but it's \
         [\"{}\", \"{}\"]. SQLSTATE: 42K09",
        spark_sql_type(array),
        spark_sql_type(element)
    )
}

/// Casts an array's elements and a second argument to a common type computed by
/// `common_type`, enforcing ordering and (unless `allow_struct_widening` is `true`)
/// Spark's non-ANSI struct field match rules.
pub(crate) fn coerce_array_and_element(
    name: &str,
    array: &DataType,
    element: &DataType,
    common_type: fn(&DataType, &DataType) -> Option<DataType>,
    allow_struct_widening: bool,
    null_mode: ArrayNullMode,
) -> Result<Vec<DataType>> {
    let null_type_err = || {
        plan_err!(
            "[DATATYPE_MISMATCH.NULL_TYPE] Null typed values cannot be used as arguments of \
             `{name}`. SQLSTATE: 42K09"
        )
    };
    match null_mode {
        ArrayNullMode::RejectAnyNull if array.is_null() || element.is_null() => {
            return null_type_err();
        }
        ArrayNullMode::RejectNullArray if array.is_null() => return null_type_err(),
        _ => {}
    }
    let (item, large) = match array {
        DataType::List(field) | DataType::FixedSizeList(field, _) => (field, false),
        DataType::LargeList(field) => (field, true),
        other => {
            if matches!(null_mode, ArrayNullMode::AllowNull) {
                return Err(array_diff_types_err(name, array, element));
            }
            return plan_err!(
                "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The first parameter of `{name}` \
                 requires the \"ARRAY\" type, however it has the type \"{}\". SQLSTATE: 42K09",
                spark_sql_type(other)
            );
        }
    };
    let common = common_type(item.data_type(), element).filter(|_| {
        allow_struct_widening || struct_field_types_match(item.data_type(), element)
    });
    let Some(common) = common else {
        return Err(array_diff_types_err(name, array, element));
    };
    if !matches!(null_mode, ArrayNullMode::AllowNull) && common.is_null() {
        return null_type_err();
    }
    if !is_orderable(&common) {
        return plan_err!(
            "[DATATYPE_MISMATCH.INVALID_ORDERING_TYPE] The `{name}` does not support \
             ordering on type \"{}\". SQLSTATE: 42K09",
            spark_sql_type(&common)
        );
    }
    let item = Arc::new(Field::new(item.name(), common.clone(), true));
    let array = if large {
        DataType::LargeList(item)
    } else {
        DataType::List(item)
    };
    Ok(vec![array, common])
}

#[cfg(test)]
mod tests {
    use super::*;
    use DataType::*;

    fn list(item: DataType) -> DataType {
        List(Arc::new(Field::new("item", item, true)))
    }

    fn map(key: DataType, value: DataType) -> DataType {
        let entries = Struct(Fields::from(vec![
            Field::new("key", key, false),
            Field::new("value", value, true),
        ]));
        Map(Arc::new(Field::new("entries", entries, false)), false)
    }

    #[test]
    fn numbers_widen_and_ansi_widens_int_and_float_to_double() {
        assert_eq!(tightest_common_type(&Int32, &Int64, false), Some(Int64));
        assert_eq!(tightest_common_type(&Int32, &Float32, false), Some(Float32));
        assert_eq!(tightest_common_type(&Int32, &Float32, true), Some(Float64));
        assert_eq!(
            tightest_common_type(&Int32, &Decimal128(10, 0), false),
            Some(Decimal128(10, 0))
        );
        assert_eq!(
            tightest_common_type(&Int32, &Decimal128(10, 1), false),
            None
        );
        assert_eq!(tightest_common_type(&Int32, &Utf8, false), None);
    }

    #[test]
    fn string_layouts_widen_to_the_one_that_holds_both() {
        assert_eq!(
            tightest_common_type(&Utf8, &LargeUtf8, false),
            Some(LargeUtf8)
        );
        assert_eq!(
            tightest_common_type(&LargeUtf8, &Utf8, false),
            Some(LargeUtf8)
        );
        assert_eq!(
            tightest_common_type(&Utf8, &Utf8View, false),
            Some(Utf8View)
        );
    }

    #[test]
    fn complex_types_widen_element_by_element() {
        assert_eq!(
            tightest_common_type(&list(Int32), &list(Int64), false),
            Some(list(Int64))
        );
        assert_eq!(
            tightest_common_type(&map(Int32, Int32), &map(Int64, Int16), false),
            Some(map(Int64, Int32))
        );
        let a = Struct(Fields::from(vec![Field::new("a", Int32, false)]));
        let b = Struct(Fields::from(vec![Field::new("b", Int32, false)]));
        // Map entries named differently are matched by position.
        let renamed = Struct(Fields::from(vec![
            Field::new("keys", Int64, false),
            Field::new("values", Int16, true),
        ]));
        let renamed = Map(Arc::new(Field::new("entries", renamed, false)), false);
        assert_eq!(
            tightest_common_type(&map(Int32, Int32), &renamed, false),
            Some(map(Int64, Int32))
        );
        let wide = Struct(Fields::from(vec![Field::new("a", Int64, true)]));
        assert_eq!(tightest_common_type(&a, &wide, false), Some(wide));
        assert_eq!(tightest_common_type(&a, &b, false), None);
    }

    #[test]
    fn map_keys_do_not_widen_from_date_to_timestamp_ntz() {
        let ntz = Timestamp(arrow::datatypes::TimeUnit::Microsecond, None);
        assert_eq!(
            tightest_common_type(&map(Date32, Int32), &map(ntz.clone(), Int32), false),
            None
        );
        assert_eq!(
            tightest_common_type(&map(ntz.clone(), Int32), &map(Date32, Int32), true),
            None
        );
        assert_eq!(
            tightest_common_type(&map(Int32, Date32), &map(Int32, ntz.clone()), false),
            Some(map(Int32, ntz.clone()))
        );
        let date_dictionary = Dictionary(Box::new(Int32), Box::new(Date32));
        assert_eq!(
            tightest_common_type(
                &map(date_dictionary, Int32),
                &map(ntz.clone(), Int32),
                false
            ),
            None
        );
        let tz = Timestamp(arrow::datatypes::TimeUnit::Microsecond, Some("UTC".into()));
        assert_eq!(
            tightest_common_type(&map(Date32, Int32), &map(tz.clone(), Int32), false),
            Some(map(tz, Int32))
        );
    }

    #[test]
    fn struct_field_types_must_match_at_any_depth() {
        let int = Struct(Fields::from(vec![Field::new("a", Int32, false)]));
        let nullable_int = Struct(Fields::from(vec![Field::new("a", Int32, true)]));
        let long = Struct(Fields::from(vec![Field::new("a", Int64, false)]));
        assert!(struct_field_types_match(&int, &nullable_int));
        assert!(!struct_field_types_match(&int, &long));
        assert!(!struct_field_types_match(
            &list(int.clone()),
            &list(long.clone())
        ));
        assert!(!struct_field_types_match(
            &map(Int32, int),
            &map(Int64, long)
        ));
        assert!(struct_field_types_match(&list(Int32), &list(Int64)));
    }

    #[test]
    fn dictionaries_have_the_type_of_their_values() {
        let dictionary = |value: DataType| Dictionary(Box::new(Int32), Box::new(value));
        assert_eq!(
            tightest_common_type(&dictionary(Utf8), &Utf8, false),
            Some(Utf8)
        );
        assert_eq!(
            tightest_common_type(&Int64, &dictionary(Int32), false),
            Some(Int64)
        );
        assert_eq!(tightest_common_type(&dictionary(Utf8), &Int32, false), None);
        let field = |data_type: DataType| {
            Struct(Fields::from(vec![Field::new("a", data_type, true)]))
        };
        assert!(struct_field_types_match(
            &field(dictionary(Utf8)),
            &field(Utf8)
        ));
        assert_eq!(spark_sql_type(&dictionary(Utf8)), "STRING");
        // Two dictionaries are unwrapped too, so the function sees the values' type.
        assert_eq!(
            tightest_common_type(&dictionary(Float64), &dictionary(Float64), false),
            Some(Float64)
        );
        // So are dictionaries inside two equal nested types.
        assert_eq!(
            tightest_common_type(
                &list(dictionary(Float64)),
                &list(dictionary(Float64)),
                false
            ),
            Some(list(Float64))
        );
        assert_eq!(
            tightest_common_type(
                &field(dictionary(Float64)),
                &field(dictionary(Float64)),
                false
            ),
            Some(field(Float64))
        );
    }

    #[test]
    fn spark_names_for_intervals_times_and_struct_fields() {
        use arrow::datatypes::TimeUnit;
        assert_eq!(
            spark_sql_type(&Interval(IntervalUnit::YearMonth)),
            "INTERVAL YEAR TO MONTH"
        );
        assert_eq!(
            spark_sql_type(&Duration(TimeUnit::Microsecond)),
            "INTERVAL DAY TO SECOND"
        );
        assert_eq!(spark_sql_type(&Time64(TimeUnit::Nanosecond)), "TIME(6)");
        let fields = Struct(Fields::from(vec![
            Field::new("a_1", Int32, true),
            Field::new("a b", Int32, true),
            Field::new("1a", Int32, true),
            Field::new("a`b", Int32, false),
        ]));
        assert_eq!(
            spark_sql_type(&fields),
            "STRUCT<a_1: INT, `a b`: INT, `1a`: INT, `a``b`: INT NOT NULL>"
        );
    }

    #[test]
    fn maps_and_calendar_intervals_are_not_orderable() {
        let interval = Interval(IntervalUnit::MonthDayNano);
        assert!(!is_orderable(&map(Int32, Int32)));
        assert!(!is_orderable(&interval));
        assert!(!is_orderable(&list(interval.clone())));
        assert!(is_orderable(&list(Int32)));
        assert_eq!(spark_sql_type(&list(interval)), "ARRAY<INTERVAL>");
    }

    fn timestamp() -> DataType {
        Timestamp(arrow::datatypes::TimeUnit::Microsecond, None)
    }

    #[test]
    fn strings_promote_to_the_other_type_unless_it_is_boolean_or_binary() {
        let widen = |l: &DataType, r: &DataType| {
            find_wider_common_type(&[l.clone(), r.clone()], false)
        };
        assert_eq!(widen(&Int32, &Utf8), Some(Utf8));
        assert_eq!(widen(&Utf8, &Float64), Some(Utf8));
        assert_eq!(widen(&Date32, &Utf8View), Some(Utf8View));
        assert_eq!(widen(&Boolean, &Utf8), None);
        assert_eq!(widen(&Utf8, &Binary), None);
        assert_eq!(widen(&Utf8, &list(Utf8)), None);
    }

    #[test]
    fn ansi_promotes_a_string_to_the_other_type() {
        let widen = |l: &DataType, r: &DataType| {
            find_wider_common_type(&[l.clone(), r.clone()], true)
        };
        assert_eq!(widen(&Int32, &Utf8), Some(Int64));
        assert_eq!(widen(&Utf8, &Int8), Some(Int64));
        assert_eq!(widen(&Float32, &Utf8), Some(Float64));
        assert_eq!(widen(&Decimal128(10, 2), &Utf8), Some(Float64));
        assert_eq!(widen(&Boolean, &Utf8), Some(Boolean));
        assert_eq!(widen(&Utf8, &Binary), Some(Binary));
        assert_eq!(widen(&Date32, &Utf8), Some(Date32));
        assert_eq!(widen(&Utf8, &timestamp()), Some(timestamp()));
        assert_eq!(widen(&Utf8, &Interval(IntervalUnit::YearMonth)), None);
        assert_eq!(widen(&Utf8, &Interval(IntervalUnit::MonthDayNano)), None);
        assert_eq!(widen(&Utf8, &list(Int32)), None);
    }

    #[test]
    fn strings_are_widened_before_other_types_unless_ansi() {
        let types = [timestamp(), Int32, Utf8];
        let mut reversed = types.clone();
        reversed.reverse();
        for types in [&types, &reversed] {
            assert_eq!(find_wider_common_type(types, false), Some(Utf8));
        }
        // ANSI casts the string to each type in turn, so the order matters.
        assert_eq!(find_wider_common_type(&types, true), None);
        assert_eq!(
            find_wider_common_type(&[Int32, Utf8, Float64], true),
            Some(Float64)
        );
    }

    #[test]
    fn nested_types_promote_strings_by_element() {
        let types = [list(Int32), list(Utf8)];
        assert_eq!(find_wider_common_type(&types, false), Some(list(Utf8)));
        assert_eq!(find_wider_common_type(&types, true), Some(list(Int64)));
        let types = [map(Int32, Int32), map(Int32, Utf8)];
        assert_eq!(
            find_wider_common_type(&types, false),
            Some(map(Int32, Utf8))
        );
        // A map key cannot become NULL, so a string key does not promote in ANSI mode.
        let types = [map(Int32, Int32), map(Utf8, Int32)];
        assert_eq!(
            find_wider_common_type(&types, false),
            Some(map(Utf8, Int32))
        );
        assert_eq!(find_wider_common_type(&types, true), None);
    }

    #[test]
    fn dictionaries_are_their_value_type() {
        let dictionary = Dictionary(Box::new(Int8), Box::new(Utf8));
        assert_eq!(
            find_wider_common_type(&[dictionary.clone(), Int32], false),
            Some(Utf8)
        );
        assert_eq!(
            find_wider_common_type(&[Int32, dictionary], true),
            Some(Int64)
        );
        let decimal = Dictionary(Box::new(Int8), Box::new(Decimal128(2, 1)));
        assert_eq!(
            find_wider_common_type(&[Int32, decimal], false),
            Some(Decimal128(11, 1))
        );
    }

    #[test]
    fn the_wider_common_type_of_no_types_or_only_nulls_is_null() {
        assert_eq!(find_wider_common_type(&[], false), Some(Null));
        assert_eq!(find_wider_common_type(&[Null, Null], true), Some(Null));
        assert_eq!(find_wider_common_type(&[Null, Int32], true), Some(Int32));
    }

    #[test]
    fn the_wider_type_without_string_promotion_keeps_strings_apart() {
        let widen =
            |types: &[DataType]| find_wider_type_without_string_promotion(types, false);
        assert_eq!(widen(&[Int32, Utf8]), None);
        assert_eq!(widen(&[Int32, Decimal128(2, 1)]), Some(Decimal128(11, 1)));
        assert_eq!(widen(&[Int32, Int64, Float32]), Some(Float32));
        assert_eq!(widen(&[]), Some(Null));
    }

    #[test]
    fn merging_leaves_the_other_arguments_alone() {
        let merged = merge_arg_types(
            "f",
            &[Boolean, Int32, Float64, Null],
            1..4,
            false,
            DiffTypesList::Bracketed,
        )
        .unwrap();
        assert_eq!(merged, vec![Boolean, Float64, Float64, Float64]);
        let merged =
            merge_arg_types("f", &[], 0..0, false, DiffTypesList::Alternatives).unwrap();
        assert!(merged.is_empty());
    }

    #[test]
    fn merging_without_a_common_type_is_spark_s_data_diff_types_error() {
        let arg_types = [Boolean, Int32, list(Int32)];
        let error =
            merge_arg_types("if", &arg_types, 1..3, false, DiffTypesList::Bracketed)
                .unwrap_err()
                .to_string();
        assert!(
            error.contains(
                "[DATATYPE_MISMATCH.DATA_DIFF_TYPES] Input to `if` should all be the same \
                 type, but it's [\"INT\", \"ARRAY<INT>\"]. SQLSTATE: 42K09"
            ),
            "{error}"
        );
        let error = merge_arg_types(
            "array",
            &arg_types[1..],
            0..2,
            true,
            DiffTypesList::Alternatives,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(
                "Input to `array` should all be the same type, but it's \
                 (\"INT\" or \"ARRAY<INT>\"). SQLSTATE: 42K09"
            ),
            "{error}"
        );
        assert!(
            merge_arg_types("f", &arg_types, 2..4, false, DiffTypesList::Bracketed)
                .is_err()
        );
    }

    fn non_null_list(item: DataType) -> DataType {
        List(Arc::new(Field::new("item", item, false)))
    }

    fn non_null_map(key: DataType, value: DataType) -> DataType {
        let entries = Struct(Fields::from(vec![
            Field::new("key", key, false),
            Field::new("value", value, false),
        ]));
        Map(Arc::new(Field::new("entries", entries, false)), false)
    }

    fn record(fields: &[(&str, DataType, bool)]) -> DataType {
        Struct(Fields::from(
            fields
                .iter()
                .map(|(name, t, nullable)| Field::new(*name, t.clone(), *nullable))
                .collect::<Vec<_>>(),
        ))
    }

    fn widen_two(left: DataType, right: DataType, ansi_mode: bool) -> Option<DataType> {
        find_wider_common_type(&[left, right], ansi_mode)
    }

    #[test]
    fn a_string_cast_to_another_type_makes_the_widened_items_nullable() {
        // Only ANSI casts a string to a number, and that cast can return NULL.
        assert_eq!(
            widen_two(non_null_list(Utf8), non_null_list(Int32), true),
            Some(list(Int64))
        );
        // Without ANSI the number becomes a string, which cannot return NULL, so the
        // widened items stay non-nullable.
        assert_eq!(
            widen_two(non_null_list(Utf8), non_null_list(Int32), false),
            Some(non_null_list(Utf8))
        );
        assert_eq!(
            widen_two(non_null_list(Int32), non_null_list(Int64), true),
            Some(non_null_list(Int64))
        );
        // Only the side that is cast matters, whichever side it is.
        assert_eq!(
            widen_two(non_null_list(Int32), non_null_list(Utf8), true),
            Some(list(Int64))
        );
    }

    #[test]
    fn a_string_cast_to_another_type_makes_the_widened_map_values_nullable() {
        assert_eq!(
            widen_two(non_null_map(Int32, Utf8), non_null_map(Int32, Int32), true),
            Some(map(Int32, Int64))
        );
        assert_eq!(
            widen_two(non_null_map(Int32, Utf8), non_null_map(Int32, Int32), false),
            Some(non_null_map(Int32, Utf8))
        );
    }

    #[test]
    fn structs_widen_their_fields_and_their_nullability() {
        let strings = record(&[("a", Utf8, false), ("b", Int32, false)]);
        let numbers = record(&[("a", Int32, false), ("b", Int32, false)]);
        assert_eq!(
            widen_two(strings.clone(), numbers.clone(), false),
            Some(record(&[("a", Utf8, false), ("b", Int32, false)]))
        );
        // The cast of the string field can return NULL, the other field cannot.
        assert_eq!(
            widen_two(strings, numbers, true),
            Some(record(&[("a", Int64, true), ("b", Int32, false)]))
        );
        // A field that is nullable on either side stays nullable.
        assert_eq!(
            widen_two(
                record(&[("a", Int32, true)]),
                record(&[("a", Int64, false)]),
                false
            ),
            Some(record(&[("a", Int64, true)]))
        );
    }

    #[test]
    fn structs_with_other_field_names_or_counts_have_no_common_type() {
        let a = record(&[("a", Int32, true)]);
        for ansi_mode in [false, true] {
            assert_eq!(
                widen_two(a.clone(), record(&[("b", Int32, true)]), ansi_mode),
                None
            );
            assert_eq!(
                widen_two(
                    a.clone(),
                    record(&[("a", Int32, true), ("b", Int32, true)]),
                    ansi_mode
                ),
                None
            );
            // The fields are matched by position, so the order matters too.
            assert_eq!(
                widen_two(
                    record(&[("a", Int32, true), ("b", Utf8, true)]),
                    record(&[("b", Utf8, true), ("a", Int32, true)]),
                    ansi_mode
                ),
                None
            );
        }
    }
}
