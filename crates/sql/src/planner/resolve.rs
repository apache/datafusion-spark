// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Finds the tables a statement reads or writes, so that a caller can fetch
//! them (which may be async) before planning.

use std::collections::HashSet;
use std::sync::Arc;

use datafusion_common::TableReference;

use super::{PlannerExtension, normalize_name, table_reference};
use crate::ast::*;

/// The tables a statement refers to, excluding names of common table
/// expressions in scope, in the order first seen. Tables inside
/// [`ExtensionNode`]s are not found; see [`resolve_table_references_with`].
pub fn resolve_table_references(statement: &Statement) -> Vec<TableReference> {
    resolve_table_references_with(statement, &[])
}

/// Like [`resolve_table_references`], asking `extensions` for the tables
/// inside [`ExtensionNode`]s.
pub fn resolve_table_references_with(
    statement: &Statement,
    extensions: &[Arc<dyn PlannerExtension>],
) -> Vec<TableReference> {
    let mut visitor = Visitor {
        extensions,
        tables: vec![],
        seen: HashSet::new(),
        ctes: vec![],
    };
    visitor.statement(statement);
    visitor.tables
}

struct Visitor<'e> {
    extensions: &'e [Arc<dyn PlannerExtension>],
    tables: Vec<TableReference>,
    seen: HashSet<TableReference>,
    /// CTE names in scope, innermost last.
    ctes: Vec<String>,
}

impl Visitor<'_> {
    fn extension(&mut self, node: &ExtensionNode) {
        for extension in self.extensions {
            for table in extension.table_references(node) {
                if self.seen.insert(table.clone()) {
                    self.tables.push(table);
                }
            }
        }
    }

    fn add(&mut self, name: &ObjectName) {
        if let [single] = name.0.as_slice() {
            let normalized = normalize_name(single);
            if self
                .ctes
                .iter()
                .any(|cte| cte == &normalized || cte.eq_ignore_ascii_case(&single.value))
            {
                return;
            }
        }
        if let Ok(table) = table_reference(name)
            && self.seen.insert(table.clone())
        {
            self.tables.push(table);
        }
    }

    fn statement(&mut self, statement: &Statement) {
        match statement {
            Statement::Query(query) => self.query(query),
            Statement::Explain { statement, .. } => self.statement(statement),
            Statement::CreateTable(table) => {
                if let Some(like) = &table.like {
                    self.add(like);
                }
                if let Some(query) = &table.query {
                    self.query(query);
                }
            }
            Statement::CreateView(view) => {
                // The planner checks that a temporary view does not replace a
                // table, so it needs to know the table that has its name.
                if view.or_replace && view.kind == ViewKind::Temporary {
                    self.add(&view.name);
                }
                self.query(&view.query)
            }
            Statement::Insert(insert) => {
                self.add(&insert.table);
                self.query(&insert.source);
            }
            Statement::DescribeTable { name, .. } => self.add(name),
            Statement::DescribeQuery { query } => self.query(query),
            Statement::ShowColumns { table, .. } => self.add(table),
            Statement::CacheTable { name, query, .. } => match query {
                Some(query) => self.query(query),
                None => self.add(name),
            },
            Statement::Truncate { name, .. }
            | Statement::RefreshTable { name }
            | Statement::UncacheTable { name, .. } => self.add(name),
            Statement::Extension(node) => self.extension(node),
            _ => {}
        }
    }

    fn query(&mut self, query: &Query) {
        let scope = self.ctes.len();
        if let Some(with) = &query.with {
            for cte in &with.ctes {
                // A CTE can see the ones defined before it.
                self.query(&cte.query);
                self.ctes.push(normalize_name(&cte.name));
            }
        }
        self.set_expr(&query.body);
        for item in &query.order_by {
            self.expr(&item.expr);
        }
        for expr in &query.distribute_by {
            self.expr(expr);
        }
        if let Some(Limit::Expr(limit)) = &query.limit {
            self.expr(limit);
        }
        for operator in &query.pipe_operators {
            self.pipe_operator(operator);
        }
        self.ctes.truncate(scope);
    }

    fn pipe_operator(&mut self, operator: &PipeOperator) {
        match operator {
            PipeOperator::Select(items) | PipeOperator::Extend(items) => {
                self.select_items(items)
            }
            PipeOperator::Set(assignments) => {
                for (_, value) in assignments {
                    self.expr(value);
                }
            }
            PipeOperator::Where(expr) => self.expr(expr),
            PipeOperator::OrderBy(items) => {
                for item in items {
                    self.expr(&item.expr);
                }
            }
            PipeOperator::Aggregate {
                aggregates,
                group_by,
            } => {
                self.select_items(aggregates);
                self.select_items(group_by);
            }
            PipeOperator::Join(join) => self.join(join),
            PipeOperator::SetOperation { query, .. } => self.query(query),
            PipeOperator::Drop(_) | PipeOperator::As(_) | PipeOperator::Limit { .. } => {}
        }
    }

    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn set_expr(&mut self, body: &SetExpr) {
        match body {
            SetExpr::Select(select) => self.select(select),
            SetExpr::Query(query) => self.query(query),
            SetExpr::SetOperation { left, right, .. } => {
                self.set_expr(left);
                self.set_expr(right);
            }
            SetExpr::Values(values) => self.values(values),
            SetExpr::Table(name) => self.add(name),
            SetExpr::Extension(node) => self.extension(node),
        }
    }

    fn values(&mut self, values: &Values) {
        for expr in values.rows.iter().flatten() {
            self.expr(expr);
        }
    }

    fn select(&mut self, select: &Select) {
        for table in &select.from {
            self.table_with_joins(table);
        }
        for view in &select.lateral_views {
            self.expr(&view.function);
        }
        self.select_items(&select.projection);
        for expr in select
            .selection
            .iter()
            .chain(select.having.iter())
            .chain(select.qualify.iter())
        {
            self.expr(expr);
        }
        if let Some(GroupBy::Items { items, .. }) = &select.group_by {
            for item in items {
                self.group_by_item(item);
            }
        }
    }

    fn group_by_item(&mut self, item: &GroupByItem) {
        match item {
            GroupByItem::Expr(expr) => self.expr(expr),
            GroupByItem::Rollup(sets) | GroupByItem::Cube(sets) => {
                for expr in sets.iter().flatten() {
                    self.expr(expr);
                }
            }
            GroupByItem::GroupingSets(elements) => {
                for element in elements {
                    match element {
                        GroupingSetsElement::Set(set) => {
                            set.iter().for_each(|e| self.expr(e))
                        }
                        GroupingSetsElement::Nested(item) => self.group_by_item(item),
                    }
                }
            }
        }
    }

    fn select_items(&mut self, items: &[SelectItem]) {
        for item in items {
            match item {
                SelectItem::Expr { expr, .. } | SelectItem::MultiAlias { expr, .. } => {
                    self.expr(expr)
                }
                SelectItem::Wildcard(_) => {}
            }
        }
    }

    fn table_with_joins(&mut self, table: &TableWithJoins) {
        self.table_factor(&table.relation);
        for join in &table.joins {
            self.join(join);
        }
    }

    fn join(&mut self, join: &Join) {
        self.table_factor(&join.relation);
        if let JoinConstraint::On(expr) = &join.constraint {
            self.expr(expr);
        }
    }

    fn table_factor(&mut self, factor: &TableFactor) {
        match factor {
            TableFactor::Table { name, .. } => self.add(name),
            TableFactor::Derived { subquery, .. } => self.query(subquery),
            TableFactor::Function { args, .. } => self.function_args(args),
            TableFactor::Values(values) => self.values(values),
            TableFactor::NestedJoin { table, .. } => self.table_with_joins(table),
            TableFactor::Pivot(pivot) => self.table_factor(&pivot.table),
            TableFactor::Unpivot(unpivot) => self.table_factor(&unpivot.table),
            TableFactor::Extension(node) => self.extension(node),
        }
    }

    fn function_args(&mut self, args: &[FunctionArg]) {
        for arg in args {
            match arg {
                FunctionArg::Unnamed(expr) | FunctionArg::Named { value: expr, .. } => {
                    self.expr(expr)
                }
                FunctionArg::Wildcard(_) => {}
            }
        }
    }

    /// Visits the subqueries in an expression.
    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Exists(query) | Expr::Subquery(query) => self.query(query),
            Expr::InSubquery { expr, subquery, .. } => {
                self.expr(expr);
                self.query(subquery);
            }
            Expr::Unary { expr, .. }
            | Expr::Nested(expr)
            | Expr::Is { expr, .. }
            | Expr::Cast { expr, .. }
            | Expr::Field { expr, .. }
            | Expr::Extract { expr, .. }
            | Expr::Collate { expr, .. }
            | Expr::SemiStructuredExtract { expr, .. }
            | Expr::Lambda { body: expr, .. } => self.expr(expr),
            Expr::Binary { left, right, .. }
            | Expr::IsDistinctFrom { left, right, .. } => {
                self.expr(left);
                self.expr(right);
            }
            Expr::Row(items) => items.iter().for_each(|(e, _)| self.expr(e)),
            Expr::Struct(items) => self.select_items(items),
            Expr::Between {
                expr, low, high, ..
            } => {
                self.expr(expr);
                self.expr(low);
                self.expr(high);
            }
            Expr::InList { expr, list, .. } => {
                self.expr(expr);
                list.iter().for_each(|e| self.expr(e));
            }
            Expr::Like { expr, pattern, .. } => {
                self.expr(expr);
                match pattern {
                    LikePattern::One(p) => self.expr(p),
                    LikePattern::Quantified { patterns, .. } => {
                        patterns.iter().for_each(|p| self.expr(p))
                    }
                }
            }
            Expr::RLike { expr, pattern, .. } => {
                self.expr(expr);
                self.expr(pattern);
            }
            Expr::Case {
                operand,
                conditions,
                else_result,
            } => {
                operand.iter().for_each(|e| self.expr(e));
                for (when, then) in conditions {
                    self.expr(when);
                    self.expr(then);
                }
                else_result.iter().for_each(|e| self.expr(e));
            }
            Expr::Function(function) => {
                self.function_args(&function.args);
                if let Some(filter) = &function.filter {
                    self.expr(filter);
                }
            }
            Expr::Subscript { expr, index } => {
                self.expr(expr);
                self.expr(index);
            }
            Expr::Trim { chars, expr, .. } => {
                chars.iter().for_each(|e| self.expr(e));
                self.expr(expr);
            }
            Expr::Substring { expr, start, len } => {
                self.expr(expr);
                self.expr(start);
                len.iter().for_each(|e| self.expr(e));
            }
            Expr::Position { needle, haystack } => {
                self.expr(needle);
                self.expr(haystack);
            }
            Expr::Overlay {
                expr,
                replace,
                start,
                len,
            } => {
                self.expr(expr);
                self.expr(replace);
                self.expr(start);
                len.iter().for_each(|e| self.expr(e));
            }
            Expr::Identifier(_)
            | Expr::CompoundIdentifier(_)
            | Expr::Literal(_)
            | Expr::TypedLiteral { .. }
            | Expr::Interval(_)
            | Expr::Parameter(_) => {}
            Expr::Extension(node) => self.extension(node),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_statement;

    fn tables(sql: &str) -> Vec<String> {
        resolve_table_references(&parse_statement(sql).unwrap())
            .iter()
            .map(|t| t.to_string())
            .collect()
    }

    #[test]
    fn finds_tables_but_not_ctes() {
        assert_eq!(
            tables(
                "WITH c AS (SELECT * FROM a) SELECT * FROM c JOIN db.B ON c.x = (SELECT max(y) FROM d) \
                 WHERE EXISTS (SELECT 1 FROM a)"
            ),
            vec!["a", "db.b", "d"]
        );
        assert_eq!(tables("INSERT INTO t SELECT * FROM `S`"), vec!["t", "S"]);
        assert_eq!(tables("SELECT * FROM c"), vec!["c"]);
    }
}
