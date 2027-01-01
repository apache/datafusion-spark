// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The key columns of `USING` and `NATURAL` joins.
//!
//! `l JOIN r USING (k)` has one visible `k`, and `l.k` and `r.k` can still be
//! named. Which side the visible key comes from depends on the join: the left
//! one, the right one for a right join, and whichever is not null for a full
//! join. DataFusion's own `USING` joins always take the left one.
//!
//! The planner projects the visible key as a column of its own, next to the
//! columns it stands for. Its qualifier has the table name [`KEY_TABLE`], and
//! a schema name that lists the relations whose `k` it hides. A schema is
//! thus enough to resolve names, and a `k` from any other relation makes the
//! name ambiguous, as in Spark. Its catalog name is the relation whose key it
//! is, which `t.*` needs to put the key among the columns of `t`.

use arrow::datatypes::FieldRef;
use datafusion_common::{DFSchema, Result, TableReference};
use datafusion_expr::expr::Alias;
use datafusion_expr::{Expr, LogicalPlan, LogicalPlanBuilder};

use super::utils::column_expr;

/// The table name in the qualifier of a visible key.
const KEY_TABLE: &str = "__using";
/// The table name in the qualifier of a visible key that a `SELECT` has
/// returned, which is an ordinary column from then on.
const SELECTED_KEY_TABLE: &str = "__using_key";

pub(crate) type QualifiedField<'s> = (Option<&'s TableReference>, &'s FieldRef);

/// The relations that the key with this qualifier hides, as
/// `;"a";"b"."c";`, if it is a visible key.
fn hidden_relations(qualifier: Option<&TableReference>) -> Option<&str> {
    qualifier
        .filter(|q| q.table() == KEY_TABLE && is_internal(q))
        .and_then(|q| q.schema())
}

/// True for the qualifiers this module makes up, which a query cannot name.
pub(crate) fn is_internal(qualifier: &TableReference) -> bool {
    matches!(qualifier.table(), KEY_TABLE | SELECTED_KEY_TABLE)
        && qualifier.schema().is_some_and(|s| s.starts_with(';'))
}

/// Which input of a `USING` join a visible key is the key of.
#[derive(Clone, Copy)]
pub(crate) enum KeySide {
    Left,
    Right,
    /// A full join has a key of its own that belongs to neither side.
    Neither,
}

/// The relation a column with this qualifier stands for, in quotes.
fn key_source(qualifier: Option<&TableReference>) -> String {
    match qualifier {
        Some(q) if is_internal(q) => q.catalog().unwrap_or_default().to_string(),
        Some(q) => quoted(q),
        None => String::new(),
    }
}

/// The qualifier of the visible key for the key columns of both sides.
pub(crate) fn key_qualifier(
    left: Option<&TableReference>,
    right: Option<&TableReference>,
    side: KeySide,
) -> TableReference {
    let mut relations = String::from(";");
    for side in [left, right] {
        match hidden_relations(side) {
            // The key of an earlier join stands for all of its relations.
            Some(hidden) => {
                relations.push_str(hidden.strip_prefix(';').unwrap_or(hidden))
            }
            None => {
                if let Some(qualifier) = side {
                    relations.push_str(&quoted(qualifier));
                    relations.push(';');
                }
            }
        }
    }
    let source = match side {
        KeySide::Left => key_source(left),
        KeySide::Right => key_source(right),
        KeySide::Neither => String::new(),
    };
    TableReference::full(source, relations, KEY_TABLE)
}

/// The fields of `t.*`, where `matches` accepts the qualifier of `t`. As in
/// Spark, `t` keeps its key columns. The ones that are not the visible key
/// come first, and a visible key that is the key of `t` stands for it.
pub(crate) fn relation_fields<'s>(
    schema: &'s DFSchema,
    matches: impl Fn(Option<&'s TableReference>) -> bool,
) -> Vec<QualifiedField<'s>> {
    let mut fields = vec![];
    let mut sources = vec![];
    for (key_qualifier, key) in schema.iter() {
        let Some(hidden) = hidden_relations(key_qualifier) else {
            continue;
        };
        let source = key_source(key_qualifier);
        for (qualifier, field) in schema.iter() {
            let Some(relation) = qualifier.filter(|q| {
                !is_internal(q)
                    && matches(qualifier)
                    && field.name().eq_ignore_ascii_case(key.name())
            }) else {
                continue;
            };
            let relation = quoted(relation);
            if relation == source {
                sources.push((key_qualifier, key));
            } else if hidden.contains(&format!(";{relation};")) {
                fields.push((qualifier, field));
            }
        }
    }
    fields.extend(
        visible_fields(schema)
            .into_iter()
            .filter(|field| matches(field.0) || sources.contains(field)),
    );
    fields
}

/// The parts of a name, each in quotes, so that no name can be mistaken for
/// part of another.
fn quoted(qualifier: &TableReference) -> String {
    [
        qualifier.catalog(),
        qualifier.schema(),
        Some(qualifier.table()),
    ]
    .into_iter()
    .flatten()
    .map(|part| format!("\"{}\"", part.replace('"', "\"\"")))
    .collect::<Vec<_>>()
    .join(".")
}

/// The fields that `*` and an unqualified name refer to: all but the key
/// columns that a visible key stands for.
pub(crate) fn visible_fields(schema: &DFSchema) -> Vec<QualifiedField<'_>> {
    let keys: Vec<(&str, &FieldRef)> = schema
        .iter()
        .filter_map(|(q, f)| hidden_relations(q).map(|hidden| (hidden, f)))
        .collect();
    schema
        .iter()
        .filter(|(q, f)| {
            let Some(qualifier) = q.filter(|_| !keys.is_empty()) else {
                return true;
            };
            let entry = format!(";{};", quoted(qualifier));
            !keys.iter().any(|(hidden, key)| {
                key.name().eq_ignore_ascii_case(f.name()) && hidden.contains(&entry)
            })
        })
        .collect()
}

/// `plan` with only its visible columns, for where the relations of a join
/// go out of scope.
pub(crate) fn project_visible(plan: LogicalPlan) -> Result<LogicalPlan> {
    let visible = visible_fields(plan.schema());
    if visible.len() == plan.schema().fields().len() {
        return Ok(plan);
    }
    let columns: Vec<Expr> = visible
        .into_iter()
        .map(|(q, f)| column_expr(q, f))
        .collect();
    LogicalPlanBuilder::from(plan).project(columns)?.build()
}

/// `plan`, the result of a `SELECT`, with its visible keys as ordinary
/// columns: `SELECT k, l.k` has two columns named `k`.
pub(crate) fn end_key_scope(plan: LogicalPlan) -> Result<LogicalPlan> {
    let schema = plan.schema();
    if !schema.iter().any(|(q, _)| hidden_relations(q).is_some()) {
        return Ok(plan);
    }
    let columns: Vec<Expr> = schema
        .iter()
        .map(|(q, f)| match hidden_relations(q) {
            Some(hidden) => Expr::Alias(Alias::new(
                column_expr(q, f),
                Some(TableReference::partial(hidden, SELECTED_KEY_TABLE)),
                f.name(),
            )),
            None => column_expr(q, f),
        })
        .collect();
    LogicalPlanBuilder::from(plan).project(columns)?.build()
}
