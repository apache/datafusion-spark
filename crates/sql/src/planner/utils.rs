// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Helpers for resolving names and rewriting expressions. `rebase_expr`,
//! `resolve_columns` and `check_columns_satisfy_exprs` are adapted from
//! DataFusion's SQL planner (`datafusion/sql/src/utils.rs`).

use arrow::datatypes::FieldRef;
use datafusion_common::tree_node::{
    Transformed, TransformedResult, TreeNode, TreeNodeRecursion,
};
use datafusion_common::{Column, DFSchema, Result, TableReference, plan_err};
use datafusion_expr::expr::{Alias, GroupingSet};
use datafusion_expr::utils::{expr_as_column_expr, find_column_exprs};
use datafusion_expr::{Expr, LogicalPlan};

use super::using::{is_internal, visible_fields};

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
    let Some(qualifier) = qualifier.filter(|q| !is_internal(q)) else {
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
/// names case-insensitively as Spark does. Without a qualifier, the key
/// columns of a `USING` join are one column.
pub(crate) fn lookup_column<'s>(
    schema: &'s DFSchema,
    qualifier: Option<&[String]>,
    name: &str,
) -> Lookup<'s> {
    let mut candidates = match qualifier {
        None => visible_fields(schema),
        Some(parts) => schema
            .iter()
            .filter(|(q, _)| qualifier_matches(*q, parts))
            .collect(),
    };
    candidates.retain(|(_, f)| f.name().eq_ignore_ascii_case(name));
    match candidates.as_slice() {
        [] => Lookup::NotFound,
        [(q, f)] => Lookup::Found(*q, f),
        many => Lookup::Ambiguous(
            many.iter()
                .map(|(q, f)| match q {
                    Some(q) if !is_internal(q) => format!("{q}.{}", f.name()),
                    _ => f.name().to_string(),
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

/// The relation of the aliases that [`select_item_ref`] makes.
const SELECT_OUTPUT: &str = "__select_output";

/// The select-list item at `index`, marked so that [`resolve_select_output`]
/// can tell it from an equal expression over the input.
pub(crate) fn select_item_ref(select_exprs: &[Expr], index: usize) -> Expr {
    match &select_exprs[index] {
        column @ Expr::Column(_) => column.clone(),
        item => unalias(item)
            .clone()
            .alias_qualified(Some(SELECT_OUTPUT), index.to_string()),
    }
}

/// The item that the unqualified `name` refers to in the output of a
/// `SELECT`, as a [`select_item_ref`].
pub(crate) fn select_output(select_exprs: &[Expr], name: &str) -> Result<Option<Expr>> {
    let mut found: Option<(usize, Column)> = None;
    for (i, item) in select_exprs.iter().enumerate() {
        let Expr::Column(column) = output_column(item) else {
            continue;
        };
        if !column.name.eq_ignore_ascii_case(name) {
            continue;
        }
        let is_key = |c: &Column| c.relation.as_ref().is_some_and(is_internal);
        match &found {
            None => found = Some((i, column)),
            // The same column twice, or the visible key of a `USING` join next
            // to the key of one side.
            Some((_, first)) if *first == column || is_key(first) => {}
            Some(_) if is_key(&column) => found = Some((i, column)),
            Some((_, first)) => {
                return plan_err!(
                    "Reference `{name}` is ambiguous, could be: {first}, {column}"
                );
            }
        }
    }
    Ok(found.map(|(i, _)| select_item_ref(select_exprs, i)))
}

/// Replaces what the `SELECT` computes in `expr`, an expression over its
/// input, with references to its output.
pub(crate) fn resolve_select_output(expr: Expr, select_exprs: &[Expr]) -> Result<Expr> {
    expr.transform_down(|nested| {
        let index: Option<usize> = match &nested {
            Expr::Alias(Alias { relation, name, .. })
                if relation
                    .as_ref()
                    .is_some_and(|r| r.table() == SELECT_OUTPUT) =>
            {
                name.parse().ok()
            }
            // Functions may need their literal arguments to stay literals.
            Expr::Literal(..) => None,
            _ => select_exprs
                .iter()
                .position(|e| unalias(e) == &nested || e == &nested),
        };
        Ok(match index {
            Some(i) => Transformed::new(
                output_column(&select_exprs[i]),
                true,
                TreeNodeRecursion::Jump,
            ),
            None => Transformed::no(nested),
        })
    })
    .data()
}
