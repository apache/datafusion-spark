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

use arrow::datatypes::DataType;
use datafusion_common::{DFSchema, Result};
use datafusion_expr::expr::Alias;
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

fn value_type(t: &DataType) -> &DataType {
    match t {
        DataType::Dictionary(_, value) => value_type(value),
        DataType::RunEndEncoded(_, values) => value_type(values.data_type()),
        t => t,
    }
}

/// Casts the `DECIMAL` expressions among `exprs` to `DOUBLE` if `exprs` mix
/// `DECIMAL` with `FLOAT` or `DOUBLE`. Expressions whose type cannot be
/// computed yet are left for DataFusion's coercion.
pub(crate) fn widen_decimal_float(exprs: Vec<Expr>, schema: &DFSchema) -> Vec<Expr> {
    let Ok(types) = exprs
        .iter()
        .map(|e| e.get_type(schema))
        .collect::<Result<Vec<_>>>()
    else {
        return exprs;
    };
    if !needs_widening(&types) {
        return exprs;
    }
    exprs
        .into_iter()
        .zip(&types)
        .map(|(expr, t)| {
            if value_type(t).is_decimal() {
                cast(expr, DataType::Float64)
            } else {
                expr
            }
        })
        .collect()
}

/// Applies [`widen_decimal_float`] to `exprs[from..]`, leaving the leading
/// arguments, such as the condition of `if`, as they are.
pub(crate) fn widen_decimal_float_from(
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

/// The argument position from which a function's arguments share Spark's
/// common type, for the functions that widen their arguments to one type.
pub(crate) fn common_type_arguments(function: &str) -> Option<usize> {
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

/// Casts the columns of `left` and `right` that pair a `DECIMAL` with a
/// `FLOAT` or `DOUBLE` to `DOUBLE`, before a set operation combines them.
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
    let widen: Vec<bool> = left_fields
        .iter()
        .zip(right_fields.iter())
        .map(|(l, r)| needs_widening([l.data_type(), r.data_type()]))
        .collect();
    if !widen.contains(&true) {
        return Ok((left, right));
    }
    Ok((cast_columns(left, &widen)?, cast_columns(right, &widen)?))
}

/// Projects `plan` with the `DECIMAL` columns marked in `widen` cast to
/// `DOUBLE`, keeping their names.
fn cast_columns(plan: LogicalPlan, widen: &[bool]) -> Result<LogicalPlan> {
    let schema = Arc::clone(plan.schema());
    if !schema
        .fields()
        .iter()
        .zip(widen)
        .any(|(f, w)| *w && value_type(f.data_type()).is_decimal())
    {
        return Ok(plan);
    }
    let projection: Vec<Expr> = schema
        .iter()
        .zip(widen)
        .map(|((qualifier, field), w)| {
            let column = Expr::Column((qualifier, field).into());
            if *w && value_type(field.data_type()).is_decimal() {
                Expr::Alias(Alias::new(
                    cast(column, DataType::Float64),
                    qualifier.cloned(),
                    field.name(),
                ))
            } else {
                column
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
