// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark's common type for a `DECIMAL` mixed with a `FLOAT` or `DOUBLE`.
//!
//! Spark widens both to `DOUBLE`. DataFusion's coercion picks a `DECIMAL`
//! instead (`Decimal128(30, 15)` for a `DOUBLE`), which turns NaN, infinity
//! and large doubles into errors and rounds small ones, so that
//! `CAST(1e-20 AS DOUBLE) > 0.0` is false. Since Spark types `1.5` as a
//! `DECIMAL`, this comes up whenever a decimal literal meets a double. The
//! planner applies Spark's rule by casting the `DECIMAL` operands to
//! `DOUBLE` before DataFusion's coercion runs. See apache/datafusion#27185.

use std::sync::Arc;

use arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::{DFSchema, Result};
use datafusion_expr::expr::{Alias, Placeholder};
use datafusion_expr::type_coercion::binary::comparison_coercion;
use datafusion_expr::{Expr, ExprSchemable, LogicalPlan, LogicalPlanBuilder, cast};

/// The operand types, unwrapped from dictionaries, if they need Spark's
/// decimal and float widening: all are numeric or null, and there is at
/// least one `DECIMAL` and one `FLOAT` or `DOUBLE`.
fn needs_widening<'a>(types: impl IntoIterator<Item = &'a DataType>) -> bool {
    let (mut decimal, mut float) = (false, false);
    for t in types {
        let t = value_type(t);
        if !t.is_numeric() && *t != DataType::Null {
            return false;
        }
        decimal |= t.is_decimal();
        float |= t.is_floating();
    }
    decimal && float
}

pub(crate) fn value_type(t: &DataType) -> &DataType {
    match t {
        DataType::Dictionary(_, value) => value_type(value),
        DataType::RunEndEncoded(_, values) => value_type(values.data_type()),
        t => t,
    }
}

/// The types that values of `types` are cast to before DataFusion's coercion
/// finds their common type: each `DECIMAL` that meets a `FLOAT` or `DOUBLE`
/// becomes a `DOUBLE`, also inside arrays, maps and structs. `None` if nothing
/// changes.
fn widened_types(types: &[&DataType]) -> Option<Vec<DataType>> {
    if needs_widening(types.iter().copied()) {
        let widen = |t: &&DataType| match value_type(t).is_decimal() {
            true => DataType::Float64,
            false => (*t).clone(),
        };
        return Some(types.iter().map(widen).collect());
    }
    // The fields of nested types, by position.
    let mut width = None;
    let mut children: Vec<Option<Vec<&FieldRef>>> = vec![];
    for t in types {
        let fields: Vec<&FieldRef> = match t {
            DataType::Null => {
                children.push(None);
                continue;
            }
            DataType::List(item) => vec![item],
            DataType::Map(entries, _) => vec![entries],
            DataType::Struct(fields) => fields.iter().collect(),
            _ => return None,
        };
        let first = types.iter().find(|t| !t.is_null())?;
        if std::mem::discriminant(*first) != std::mem::discriminant(*t)
            || *width.get_or_insert(fields.len()) != fields.len()
        {
            return None;
        }
        children.push(Some(fields));
    }
    let mut widened: Vec<Vec<FieldRef>> = children
        .iter()
        .map(|fields| fields.iter().flatten().map(|f| Arc::clone(f)).collect())
        .collect();
    let mut changed = false;
    for position in 0..width? {
        let column: Vec<&DataType> = children
            .iter()
            .map(|fields| {
                fields
                    .as_ref()
                    .map_or(&DataType::Null, |f| f[position].data_type())
            })
            .collect();
        let Some(column) = widened_types(&column) else {
            continue;
        };
        changed = true;
        for (fields, t) in widened.iter_mut().zip(column) {
            if let Some(field) = fields.get_mut(position) {
                *field = Arc::new(field.as_ref().clone().with_data_type(t));
            }
        }
    }
    changed.then(|| {
        types
            .iter()
            .zip(widened)
            .map(|(t, mut fields)| match t {
                DataType::List(_) => DataType::List(fields.remove(0)),
                DataType::Map(_, sorted) => DataType::Map(fields.remove(0), *sorted),
                DataType::Struct(_) => DataType::Struct(fields.into()),
                t => (*t).clone(),
            })
            .collect()
    })
}

/// Casts `exprs` to their [`widened_types`]. Expressions whose type cannot be
/// computed yet are left for DataFusion's coercion.
pub(crate) fn widen_decimal_float(exprs: Vec<Expr>, schema: &DFSchema) -> Vec<Expr> {
    let Ok(types) = exprs
        .iter()
        .map(|e| e.get_type(schema))
        .collect::<Result<Vec<_>>>()
    else {
        return exprs;
    };
    let Some(widened) = widened_types(&types.iter().collect::<Vec<_>>()) else {
        return exprs;
    };
    exprs
        .into_iter()
        .zip(types.iter().zip(widened))
        .map(|(expr, (from, to))| cast_if_changed(expr, from, to))
        .collect()
}

fn cast_if_changed(expr: Expr, from: &DataType, to: DataType) -> Expr {
    if *from == to { expr } else { cast(expr, to) }
}

/// Casts each column of `rows`, the fields of the rows in a row `IN`, to one
/// type. All rows have the same width.
pub(crate) fn unify_rows(rows: Vec<Vec<Expr>>, schema: &DFSchema) -> Vec<Vec<Expr>> {
    let mut rows = widen_values(rows, schema);
    let width = rows.first().map_or(0, Vec::len);
    for column in 0..width {
        // The type of a parameter is not known yet.
        let types: Vec<Option<DataType>> = rows
            .iter()
            .map(|row| row[column].get_type(schema).ok())
            .collect();
        let mut known = types.iter().flatten().cloned();
        let Some(first) = known.next() else {
            continue;
        };
        let Some(common) = known.try_fold(first, |a, b| {
            if a == b {
                Some(a)
            } else {
                comparison_coercion(&a, &b)
            }
        }) else {
            // DataFusion reports the mismatch.
            continue;
        };
        for (row, t) in rows.iter_mut().zip(types) {
            let expr = std::mem::take(&mut row[column]);
            row[column] = match (expr, t) {
                (Expr::Placeholder(p), None) => {
                    let field = Field::new("", common.clone(), true);
                    Expr::Placeholder(Placeholder::new_with_field(
                        p.id,
                        Some(Arc::new(field)),
                    ))
                }
                (expr, Some(t)) => cast_if_changed(expr, &t, common.clone()),
                (expr, None) => expr,
            };
        }
    }
    rows
}

/// Applies [`widen_decimal_float`] to `exprs[from..]`, leaving the leading
/// arguments, such as the condition of `if`, as they are.
fn widen_decimal_float_from(
    mut exprs: Vec<Expr>,
    from: usize,
    schema: &DFSchema,
) -> Vec<Expr> {
    if exprs.len() <= from + 1 {
        return exprs;
    }
    let tail = exprs.split_off(from);
    exprs.extend(widen_decimal_float(tail, schema));
    exprs
}

/// Applies Spark's widening to the arguments of the functions that give some
/// of their arguments one common type.
pub(crate) fn widen_function_arguments(
    function: &str,
    args: Vec<Expr>,
    schema: &DFSchema,
) -> Vec<Expr> {
    if matches!(function, "map" | "make_map") {
        return widen_map_arguments(args, schema);
    }
    match common_type_arguments(function) {
        Some(from) => widen_decimal_float_from(args, from, schema),
        None => args,
    }
}

/// Widens the keys and the values of `map(k1, v1, k2, v2, ...)` separately.
fn widen_map_arguments(args: Vec<Expr>, schema: &DFSchema) -> Vec<Expr> {
    if args.len() < 4 || !args.len().is_multiple_of(2) {
        // DataFusion reports an odd number of arguments.
        return args;
    }
    let (mut keys, mut values) = (vec![], vec![]);
    for (i, arg) in args.into_iter().enumerate() {
        if i % 2 == 0 {
            keys.push(arg);
        } else {
            values.push(arg);
        }
    }
    widen_decimal_float(keys, schema)
        .into_iter()
        .zip(widen_decimal_float(values, schema))
        .flat_map(|(key, value)| [key, value])
        .collect()
}

/// The argument position from which a function's arguments share Spark's
/// common type, for the functions that widen their arguments to one type.
fn common_type_arguments(function: &str) -> Option<usize> {
    match function {
        "coalesce" | "nvl" | "ifnull" | "nullif" | "greatest" | "least" | "array" => {
            Some(0)
        }
        // The first argument is a condition or the value being tested.
        "if" | "nvl2" => Some(1),
        _ => None,
    }
}

/// Widens each column of `VALUES` rows on its own.
pub(crate) fn widen_values(
    mut rows: Vec<Vec<Expr>>,
    schema: &DFSchema,
) -> Vec<Vec<Expr>> {
    let width = rows.first().map_or(0, Vec::len);
    for column in 0..width {
        let cells: Vec<Expr> = rows.iter().map(|row| row[column].clone()).collect();
        let widened = widen_decimal_float(cells, schema);
        for (row, cell) in rows.iter_mut().zip(widened) {
            row[column] = cell;
        }
    }
    rows
}

/// Casts the columns of `left` and `right` to their [`widened_types`], before
/// a set operation combines them.
pub(crate) fn widen_set_operation_inputs(
    left: LogicalPlan,
    right: LogicalPlan,
) -> Result<(LogicalPlan, LogicalPlan)> {
    let left_fields = left.schema().fields().clone();
    let right_fields = right.schema().fields().clone();
    if left_fields.len() != right_fields.len() {
        // DataFusion reports the mismatch.
        return Ok((left, right));
    }
    let (left_types, right_types): (Vec<_>, Vec<_>) = left_fields
        .iter()
        .zip(right_fields.iter())
        .map(|(l, r)| widen_pair(l.data_type(), r.data_type()))
        .unzip();
    Ok((
        cast_columns(left, left_types)?,
        cast_columns(right, right_types)?,
    ))
}

/// The [`widened_types`] of two types.
pub(crate) fn widen_pair(left: &DataType, right: &DataType) -> (DataType, DataType) {
    widened_types(&[left, right])
        .and_then(|types| <[DataType; 2]>::try_from(types).ok())
        .map_or_else(|| (left.clone(), right.clone()), |[l, r]| (l, r))
}

/// Applies the widening to `expr IN (subquery)`, where `subquery` has one
/// column.
pub(crate) fn widen_in_subquery(
    expr: Expr,
    subquery: Arc<LogicalPlan>,
    schema: &DFSchema,
) -> Result<(Expr, Arc<LogicalPlan>)> {
    let Ok(from) = expr.get_type(schema) else {
        return Ok((expr, subquery));
    };
    let (to, column) = widen_pair(&from, subquery.schema().field(0).data_type());
    let subquery = cast_columns(Arc::unwrap_or_clone(subquery), vec![column])?;
    Ok((cast_if_changed(expr, &from, to), Arc::new(subquery)))
}

/// Projects `plan` with its columns cast to `types`, keeping their names.
fn cast_columns(plan: LogicalPlan, types: Vec<DataType>) -> Result<LogicalPlan> {
    let schema = Arc::clone(plan.schema());
    if schema
        .fields()
        .iter()
        .zip(&types)
        .all(|(f, t)| f.data_type() == t)
    {
        return Ok(plan);
    }
    let projection: Vec<Expr> = schema
        .iter()
        .zip(types)
        .map(|((qualifier, field), t)| {
            let column = Expr::Column((qualifier, field).into());
            if *field.data_type() == t {
                column
            } else {
                Expr::Alias(Alias::new(
                    cast(column, t),
                    qualifier.cloned(),
                    field.name(),
                ))
            }
        })
        .collect();
    LogicalPlanBuilder::from(plan).project(projection)?.build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_expr::lit;

    #[test]
    fn widens_only_decimal_mixed_with_float() {
        let schema = DFSchema::empty();
        let decimal = lit(datafusion_common::ScalarValue::Decimal128(Some(15), 2, 1));
        let widened = widen_decimal_float(vec![lit(1.0f64), decimal.clone()], &schema);
        assert_eq!(widened[1].get_type(&schema).unwrap(), DataType::Float64);

        // DECIMAL with an integer keeps DataFusion's coercion.
        let kept = widen_decimal_float(vec![lit(1i32), decimal.clone()], &schema);
        assert_eq!(kept[1], decimal);

        // Non-numeric operands are left alone.
        let kept =
            widen_decimal_float(vec![lit("a"), lit(1.0f64), decimal.clone()], &schema);
        assert_eq!(kept[2], decimal);
    }
}
