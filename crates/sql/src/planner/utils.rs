// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Helpers for resolving names and rewriting expressions. `rebase_expr`,
//! `resolve_columns` and `check_columns_satisfy_exprs` are adapted from
//! DataFusion's SQL planner (`datafusion/sql/src/utils.rs`).

use arrow::datatypes::FieldRef;
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_common::{Column, DFSchema, Result, TableReference, plan_err};
use datafusion_expr::expr::{Alias, GroupingSet};
use datafusion_expr::utils::{expr_as_column_expr, find_column_exprs};
use datafusion_expr::{Expr, LogicalPlan};

/// The result of looking up a column by name.
pub(crate) enum Lookup<'s> {
    Found(Option<&'s TableReference>, &'s FieldRef),
    /// Several columns have the name, in different relations.
    Ambiguous(Vec<String>),
    NotFound,
}

/// True if the qualifier of a field matches the qualifier `parts` as
/// written, compared case-insensitively. `parts` may name only the table, or
/// the schema and table, or all three parts.
pub(crate) fn qualifier_matches(
    qualifier: Option<&TableReference>,
    parts: &[String],
) -> bool {
    let Some(qualifier) = qualifier else {
        return false;
    };
    let eq = |a: Option<&str>, b: &str| a.is_some_and(|a| a.eq_ignore_ascii_case(b));
    match parts {
        [table] => qualifier.table().eq_ignore_ascii_case(table),
        [schema, table] => {
            qualifier.table().eq_ignore_ascii_case(table)
                && eq(qualifier.schema(), schema)
        }
        [catalog, schema, table] => {
            qualifier.table().eq_ignore_ascii_case(table)
                && eq(qualifier.schema(), schema)
                && eq(qualifier.catalog(), catalog)
        }
        _ => false,
    }
}

/// Finds the column `name`, optionally qualified by `qualifier`, comparing
/// names case-insensitively as Spark does. An exact-case match wins over
/// other matches.
pub(crate) fn lookup_column<'s>(
    schema: &'s DFSchema,
    qualifier: Option<&[String]>,
    name: &str,
) -> Lookup<'s> {
    let matches: Vec<(Option<&TableReference>, &FieldRef)> = schema
        .iter()
        .filter(|(q, f)| {
            f.name().eq_ignore_ascii_case(name)
                && qualifier.is_none_or(|parts| qualifier_matches(*q, parts))
        })
        .collect();
    let exact: Vec<_> = matches
        .iter()
        .filter(|(_, f)| f.name() == name)
        .copied()
        .collect();
    let candidates = if exact.is_empty() { matches } else { exact };
    match candidates.as_slice() {
        [] => Lookup::NotFound,
        [(q, f)] => Lookup::Found(*q, f),
        many => Lookup::Ambiguous(
            many.iter()
                .map(|(q, f)| match q {
                    Some(q) => format!("{q}.{}", f.name()),
                    None => f.name().to_string(),
                })
                .collect(),
        ),
    }
}

/// A column expression for a field found in a schema.
pub(crate) fn column_expr(qualifier: Option<&TableReference>, field: &FieldRef) -> Expr {
    Expr::Column(Column::from((qualifier, field)))
}

/// Fully qualifies the columns in `expr` using the schema of `plan`.
pub(crate) fn resolve_columns(expr: &Expr, plan: &LogicalPlan) -> Result<Expr> {
    expr.clone()
        .transform_up(|nested| match nested {
            Expr::Column(col) => {
                let (qualifier, field) =
                    plan.schema().qualified_field_from_column(&col)?;
                Ok(Transformed::yes(Expr::Column(Column::from((
                    qualifier, field,
                )))))
            }
            _ => Ok(Transformed::no(nested)),
        })
        .data()
}

/// Replaces each occurrence of any of `base_exprs` in `expr` with a column
/// reference to the output of `plan` that computes it.
pub(crate) fn rebase_expr(
    expr: &Expr,
    base_exprs: &[Expr],
    plan: &LogicalPlan,
) -> Result<Expr> {
    expr.clone()
        .transform_down(|nested| {
            if base_exprs.contains(&nested) {
                Ok(Transformed::yes(expr_as_column_expr(&nested, plan)?))
            } else {
                Ok(Transformed::no(nested))
            }
        })
        .data()
}

/// Checks that every column in `exprs` is one of `columns`, which are the
/// outputs of an aggregate. `clause` names the clause for the error.
pub(crate) fn check_columns_satisfy_exprs(
    columns: &[Expr],
    exprs: &[Expr],
    clause: &str,
) -> Result<()> {
    let check = |e: &Expr| {
        if columns.contains(e) {
            Ok(())
        } else {
            plan_err!(
                "Column {e} in {clause} must be in GROUP BY or in an aggregate function"
            )
        }
    };
    for e in &find_column_exprs(exprs) {
        match e {
            Expr::GroupingSet(GroupingSet::Rollup(exprs))
            | Expr::GroupingSet(GroupingSet::Cube(exprs)) => {
                exprs.iter().try_for_each(check)?;
            }
            Expr::GroupingSet(GroupingSet::GroupingSets(lists)) => {
                lists.iter().flatten().try_for_each(check)?;
            }
            _ => check(e)?,
        }
    }
    Ok(())
}

/// `expr` without a top-level alias.
pub(crate) fn unalias(expr: &Expr) -> &Expr {
    match expr {
        Expr::Alias(Alias { expr, .. }) => expr,
        _ => expr,
    }
}

/// A reference to the output column that the select-list item `expr`
/// produces.
pub(crate) fn output_column(expr: &Expr) -> Expr {
    match expr {
        Expr::Column(_) => expr.clone(),
        Expr::Alias(Alias { name, relation, .. }) => {
            Expr::Column(Column::new(relation.clone(), name.clone()))
        }
        _ => Expr::Column(Column::from_name(expr.schema_name().to_string())),
    }
}
