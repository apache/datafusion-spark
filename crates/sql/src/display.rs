// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Prints the AST back as SQL.
//!
//! The output parses back to an equal tree. Operands are parenthesized where
//! the tree's shape requires it, so trees built in code (without
//! [`Expr::Nested`]) also print correctly.

use std::fmt::{self, Display, Formatter, Write};

use crate::ast::*;
use crate::parser::prec;

/// Writes `items` separated by `", "`.
struct Comma<'a, T>(&'a [T]);

impl<T: Display> Display for Comma<'_, T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        for (i, item) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            item.fmt(f)?;
        }
        Ok(())
    }
}

fn comma<T>(items: &[T]) -> Comma<'_, T> {
    Comma(items)
}

/// Writes `value` as a single-quoted Spark string literal.
pub fn write_string(f: &mut impl Write, value: &str) -> fmt::Result {
    f.write_char('\'')?;
    for c in value.chars() {
        match c {
            '\'' => f.write_str("\\'")?,
            '\\' => f.write_str("\\\\")?,
            '\n' => f.write_str("\\n")?,
            '\r' => f.write_str("\\r")?,
            '\t' => f.write_str("\\t")?,
            c => f.write_char(c)?,
        }
    }
    f.write_char('\'')
}

struct Str<'a>(&'a str);

impl Display for Str<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write_string(f, self.0)
    }
}

impl Display for Ident {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if self.quoted {
            write!(f, "`{}`", self.value.replace('`', "``"))
        } else {
            f.write_str(&self.value)
        }
    }
}

impl Display for ObjectName {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        for (i, part) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_char('.')?;
            }
            part.fmt(f)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Statements
// ---------------------------------------------------------------------------

impl Display for Statement {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Statement::Query(query) => query.fmt(f),
            Statement::Explain { mode, statement } => {
                f.write_str("EXPLAIN ")?;
                match mode {
                    ExplainMode::Simple => {}
                    ExplainMode::Logical => f.write_str("LOGICAL ")?,
                    ExplainMode::Extended => f.write_str("EXTENDED ")?,
                    ExplainMode::Codegen => f.write_str("CODEGEN ")?,
                    ExplainMode::Cost => f.write_str("COST ")?,
                    ExplainMode::Formatted => f.write_str("FORMATTED ")?,
                }
                statement.fmt(f)
            }
            Statement::SetConfig { key, value } => {
                f.write_str("SET")?;
                if let Some(key) = key {
                    write!(f, " {key}")?;
                }
                if let Some(value) = value {
                    write!(f, " = {value}")?;
                }
                Ok(())
            }
            Statement::ResetConfig { key } => {
                f.write_str("RESET")?;
                if let Some(key) = key {
                    write!(f, " {key}")?;
                }
                Ok(())
            }
            Statement::Use { name } => write!(f, "USE {name}"),
            Statement::CreateTable(table) => table.fmt(f),
            Statement::CreateView(view) => view.fmt(f),
            Statement::CreateSchema {
                if_not_exists,
                name,
                comment,
                location,
                properties,
            } => {
                f.write_str("CREATE SCHEMA ")?;
                if *if_not_exists {
                    f.write_str("IF NOT EXISTS ")?;
                }
                name.fmt(f)?;
                if let Some(comment) = comment {
                    write!(f, " COMMENT {}", Str(comment))?;
                }
                if let Some(location) = location {
                    write!(f, " LOCATION {}", Str(location))?;
                }
                if !properties.is_empty() {
                    write!(f, " WITH DBPROPERTIES ({})", comma(properties))?;
                }
                Ok(())
            }
            Statement::Insert(insert) => insert.fmt(f),
            Statement::Drop {
                object_type,
                temporary,
                if_exists,
                name,
                purge_or_cascade,
            } => {
                f.write_str("DROP ")?;
                if *temporary {
                    f.write_str("TEMPORARY ")?;
                }
                f.write_str(match object_type {
                    ObjectType::Table => "TABLE ",
                    ObjectType::View => "VIEW ",
                    ObjectType::Schema => "SCHEMA ",
                    ObjectType::Function => "FUNCTION ",
                })?;
                if *if_exists {
                    f.write_str("IF EXISTS ")?;
                }
                name.fmt(f)?;
                if *purge_or_cascade {
                    f.write_str(match object_type {
                        ObjectType::Schema => " CASCADE",
                        _ => " PURGE",
                    })?;
                }
                Ok(())
            }
            Statement::Truncate { name, partition } => {
                write!(f, "TRUNCATE TABLE {name}")?;
                write_partition(f, partition)
            }
            Statement::DescribeTable {
                extended,
                name,
                partition,
                column,
            } => {
                f.write_str("DESCRIBE TABLE ")?;
                if *extended {
                    f.write_str("EXTENDED ")?;
                }
                name.fmt(f)?;
                write_partition(f, partition)?;
                if let Some(column) = column {
                    write!(f, " {column}")?;
                }
                Ok(())
            }
            Statement::DescribeQuery { query } => write!(f, "DESCRIBE QUERY {query}"),
            Statement::ShowTables {
                views,
                schema,
                pattern,
            } => {
                f.write_str(if *views { "SHOW VIEWS" } else { "SHOW TABLES" })?;
                if let Some(schema) = schema {
                    write!(f, " IN {schema}")?;
                }
                if let Some(pattern) = pattern {
                    write!(f, " LIKE {}", Str(pattern))?;
                }
                Ok(())
            }
            Statement::ShowSchemas { pattern } => {
                f.write_str("SHOW SCHEMAS")?;
                if let Some(pattern) = pattern {
                    write!(f, " LIKE {}", Str(pattern))?;
                }
                Ok(())
            }
            Statement::ShowFunctions { pattern } => {
                f.write_str("SHOW FUNCTIONS")?;
                if let Some(pattern) = pattern {
                    write!(f, " LIKE {}", Str(pattern))?;
                }
                Ok(())
            }
            Statement::ShowColumns { table, schema } => {
                write!(f, "SHOW COLUMNS IN {table}")?;
                if let Some(schema) = schema {
                    write!(f, " IN {schema}")?;
                }
                Ok(())
            }
            Statement::CacheTable {
                lazy,
                name,
                options,
                query,
            } => {
                f.write_str("CACHE ")?;
                if *lazy {
                    f.write_str("LAZY ")?;
                }
                write!(f, "TABLE {name}")?;
                if !options.is_empty() {
                    write!(f, " OPTIONS ({})", comma(options))?;
                }
                if let Some(query) = query {
                    write!(f, " AS {query}")?;
                }
                Ok(())
            }
            Statement::UncacheTable { if_exists, name } => {
                f.write_str("UNCACHE TABLE ")?;
                if *if_exists {
                    f.write_str("IF EXISTS ")?;
                }
                name.fmt(f)
            }
            Statement::ClearCache => f.write_str("CLEAR CACHE"),
            Statement::RefreshTable { name } => write!(f, "REFRESH TABLE {name}"),
            Statement::Extension(node) => node.fmt(f),
        }
    }
}

fn write_partition(f: &mut Formatter<'_>, partition: &[PartitionSpec]) -> fmt::Result {
    if partition.is_empty() {
        return Ok(());
    }
    write!(f, " PARTITION ({})", comma(partition))
}

impl Display for PartitionSpec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.column.fmt(f)?;
        if let Some(value) = &self.value {
            write!(f, " = {value}")?;
        }
        Ok(())
    }
}

impl Display for Property {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write_string(f, &self.key)?;
        if let Some(value) = &self.value {
            write!(f, " = {value}")?;
        }
        Ok(())
    }
}

impl Display for CreateTable {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("CREATE ")?;
        if self.or_replace {
            f.write_str("OR REPLACE ")?;
        }
        if self.external {
            f.write_str("EXTERNAL ")?;
        }
        f.write_str("TABLE ")?;
        if self.if_not_exists {
            f.write_str("IF NOT EXISTS ")?;
        }
        self.name.fmt(f)?;
        if let Some(like) = &self.like {
            write!(f, " LIKE {like}")?;
        }
        if !self.columns.is_empty() {
            write!(f, " ({})", comma(&self.columns))?;
        }
        if let Some(using) = &self.using {
            write!(f, " USING {using}")?;
        }
        if !self.options.is_empty() {
            write!(f, " OPTIONS ({})", comma(&self.options))?;
        }
        if !self.partitioned_by.is_empty() {
            write!(f, " PARTITIONED BY ({})", comma(&self.partitioned_by))?;
        }
        if let Some(location) = &self.location {
            write!(f, " LOCATION {}", Str(location))?;
        }
        if let Some(comment) = &self.comment {
            write!(f, " COMMENT {}", Str(comment))?;
        }
        if !self.properties.is_empty() {
            write!(f, " TBLPROPERTIES ({})", comma(&self.properties))?;
        }
        if let Some(query) = &self.query {
            write!(f, " AS {query}")?;
        }
        Ok(())
    }
}

impl Display for ColumnDef {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.name.fmt(f)?;
        if let Some(data_type) = &self.data_type {
            write!(f, " {data_type}")?;
        }
        if self.not_null {
            f.write_str(" NOT NULL")?;
        }
        if let Some(default) = &self.default {
            write!(f, " DEFAULT {default}")?;
        }
        if let Some(comment) = &self.comment {
            write!(f, " COMMENT {}", Str(comment))?;
        }
        Ok(())
    }
}

impl Display for CreateView {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("CREATE ")?;
        if self.or_replace {
            f.write_str("OR REPLACE ")?;
        }
        match self.kind {
            ViewKind::Persistent => {}
            ViewKind::Temporary => f.write_str("TEMPORARY ")?,
            ViewKind::GlobalTemporary => f.write_str("GLOBAL TEMPORARY ")?,
        }
        f.write_str("VIEW ")?;
        if self.if_not_exists {
            f.write_str("IF NOT EXISTS ")?;
        }
        self.name.fmt(f)?;
        if !self.columns.is_empty() {
            f.write_str(" (")?;
            for (i, (name, comment)) in self.columns.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                name.fmt(f)?;
                if let Some(comment) = comment {
                    write!(f, " COMMENT {}", Str(comment))?;
                }
            }
            f.write_char(')')?;
        }
        if let Some(comment) = &self.comment {
            write!(f, " COMMENT {}", Str(comment))?;
        }
        if !self.properties.is_empty() {
            write!(f, " TBLPROPERTIES ({})", comma(&self.properties))?;
        }
        write!(f, " AS {}", self.query)
    }
}

impl Display for Insert {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(if self.overwrite {
            "INSERT OVERWRITE TABLE "
        } else {
            "INSERT INTO "
        })?;
        self.table.fmt(f)?;
        write_partition(f, &self.partition)?;
        if self.if_not_exists {
            f.write_str(" IF NOT EXISTS")?;
        }
        if !self.columns.is_empty() {
            write!(f, " ({})", comma(&self.columns))?;
        }
        if self.by_name {
            f.write_str(" BY NAME")?;
        }
        write!(f, " {}", self.source)
    }
}

// ---------------------------------------------------------------------------
// Queries
// ---------------------------------------------------------------------------

impl Display for Query {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if let Some(with) = &self.with {
            f.write_str("WITH ")?;
            if with.recursive {
                f.write_str("RECURSIVE ")?;
            }
            write!(f, "{} ", comma(&with.ctes))?;
        }
        self.body.fmt(f)?;
        if !self.order_by.is_empty() && self.sort_kind == SortKind::OrderBy {
            write!(f, " ORDER BY {}", comma(&self.order_by))?;
        }
        if !self.distribute_by.is_empty() {
            let clause = if self.cluster_by {
                "CLUSTER BY"
            } else {
                "DISTRIBUTE BY"
            };
            write!(f, " {clause} {}", comma(&self.distribute_by))?;
        }
        if !self.order_by.is_empty() && self.sort_kind == SortKind::SortBy {
            write!(f, " SORT BY {}", comma(&self.order_by))?;
        }
        if !self.windows.is_empty() {
            write!(f, " WINDOW {}", comma(&self.windows))?;
        }
        match &self.limit {
            Some(Limit::All) => f.write_str(" LIMIT ALL")?,
            Some(Limit::Expr(expr)) => write!(f, " LIMIT {expr}")?,
            None => {}
        }
        if let Some(offset) = &self.offset {
            write!(f, " OFFSET {offset}")?;
        }
        for operator in &self.pipe_operators {
            write!(f, " |> {operator}")?;
        }
        Ok(())
    }
}

impl Display for Cte {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.name.fmt(f)?;
        if !self.columns.is_empty() {
            write!(f, "({})", comma(&self.columns))?;
        }
        write!(f, " AS ({})", self.query)
    }
}

impl Display for NamedWindow {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{} AS {}", self.name, self.spec)
    }
}

fn set_op_bp(op: SetOperator) -> u8 {
    match op {
        SetOperator::Intersect => 2,
        _ => 1,
    }
}

impl Display for SetExpr {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            SetExpr::Select(select) => select.fmt(f),
            SetExpr::Query(query) => write!(f, "({query})"),
            SetExpr::SetOperation {
                op,
                quantifier,
                left,
                right,
            } => {
                let bp = set_op_bp(*op);
                let operand = |f: &mut Formatter<'_>, e: &SetExpr, right: bool| match e {
                    SetExpr::SetOperation { op: inner, .. }
                        if set_op_bp(*inner) < bp
                            || (right && set_op_bp(*inner) == bp) =>
                    {
                        write!(f, "({e})")
                    }
                    _ => e.fmt(f),
                };
                operand(f, left, false)?;
                f.write_str(match op {
                    SetOperator::Union => " UNION",
                    SetOperator::Except => " EXCEPT",
                    SetOperator::Intersect => " INTERSECT",
                })?;
                match quantifier {
                    SetQuantifier::None => {}
                    SetQuantifier::All => f.write_str(" ALL")?,
                    SetQuantifier::Distinct => f.write_str(" DISTINCT")?,
                }
                f.write_char(' ')?;
                operand(f, right, true)
            }
            SetExpr::Values(values) => values.fmt(f),
            SetExpr::Table(name) => write!(f, "TABLE {name}"),
            SetExpr::Extension(node) => node.fmt(f),
        }
    }
}

impl Display for Values {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("VALUES ")?;
        for (i, row) in self.rows.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "({})", comma(row))?;
        }
        write_alias(f, &self.alias)
    }
}

fn write_alias(f: &mut Formatter<'_>, alias: &Option<TableAlias>) -> fmt::Result {
    if let Some(alias) = alias {
        write!(f, " {alias}")?;
    }
    Ok(())
}

impl Display for TableAlias {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("AS ")?;
        if let Some(name) = &self.name {
            name.fmt(f)?;
        }
        if !self.columns.is_empty() || self.name.is_none() {
            write!(f, "({})", comma(&self.columns))?;
        }
        Ok(())
    }
}

impl Display for Select {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if self.from_first {
            write!(f, "FROM {}", comma(&self.from))?;
            if !self.projection.is_empty() {
                f.write_char(' ')?;
            }
        }
        if !self.projection.is_empty() || !self.from_first {
            f.write_str("SELECT ")?;
            if !self.hints.is_empty() {
                write!(f, "/*+ {} */ ", comma(&self.hints))?;
            }
            if self.distinct {
                f.write_str("DISTINCT ")?;
            }
            comma(&self.projection).fmt(f)?;
        }
        if !self.from_first && !self.from.is_empty() {
            write!(f, " FROM {}", comma(&self.from))?;
        }
        for view in &self.lateral_views {
            write!(f, " {view}")?;
        }
        if let Some(selection) = &self.selection {
            write!(f, " WHERE {selection}")?;
        }
        if let Some(group_by) = &self.group_by {
            write!(f, " GROUP BY {group_by}")?;
        }
        if let Some(having) = &self.having {
            write!(f, " HAVING {having}")?;
        }
        if !self.windows.is_empty() {
            write!(f, " WINDOW {}", comma(&self.windows))?;
        }
        if let Some(qualify) = &self.qualify {
            write!(f, " QUALIFY {qualify}")?;
        }
        Ok(())
    }
}

impl Display for Hint {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.name.fmt(f)?;
        if !self.args.is_empty() {
            write!(f, "({})", comma(&self.args))?;
        }
        Ok(())
    }
}

impl Display for SelectItem {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            SelectItem::Expr { expr, alias } => {
                expr.fmt(f)?;
                if let Some(alias) = alias {
                    write!(f, " AS {alias}")?;
                }
                Ok(())
            }
            SelectItem::MultiAlias { expr, aliases } => {
                write!(f, "{expr} AS ({})", comma(aliases))
            }
            SelectItem::Wildcard(wildcard) => wildcard.fmt(f),
        }
    }
}

impl Display for Wildcard {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if let Some(qualifier) = &self.qualifier {
            write!(f, "{qualifier}.")?;
        }
        f.write_char('*')?;
        if !self.except.is_empty() {
            write!(f, " EXCEPT ({})", comma(&self.except))?;
        }
        Ok(())
    }
}

impl Display for LateralView {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("LATERAL VIEW ")?;
        if self.outer {
            f.write_str("OUTER ")?;
        }
        self.function.fmt(f)?;
        if let Some(alias) = &self.table_alias {
            write!(f, " {alias}")?;
        }
        if !self.column_aliases.is_empty() {
            write!(f, " AS {}", comma(&self.column_aliases))?;
        }
        Ok(())
    }
}

impl Display for GroupBy {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            GroupBy::All => f.write_str("ALL"),
            GroupBy::Items { items, modifier } => {
                comma(items).fmt(f)?;
                match modifier {
                    Some(GroupByModifier::Rollup) => f.write_str(" WITH ROLLUP"),
                    Some(GroupByModifier::Cube) => f.write_str(" WITH CUBE"),
                    None => Ok(()),
                }
            }
        }
    }
}

struct GroupingSet<'a>(&'a [Expr]);

impl Display for GroupingSet<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "({})", comma(self.0))
    }
}

impl Display for GroupByItem {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        // A set of one expression prints bare, unless the parentheses are
        // needed to keep it from reading as a set.
        let sets = |f: &mut Formatter<'_>, name: &str, sets: &[Vec<Expr>]| {
            write!(f, "{name} (")?;
            for (i, set) in sets.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                match set.as_slice() {
                    [expr] if !matches!(expr, Expr::Nested(_) | Expr::Row(_)) => {
                        expr.fmt(f)?
                    }
                    _ => GroupingSet(set).fmt(f)?,
                }
            }
            f.write_char(')')
        };
        match self {
            GroupByItem::Expr(expr) => expr.fmt(f),
            GroupByItem::Rollup(s) => sets(f, "ROLLUP", s),
            GroupByItem::Cube(s) => sets(f, "CUBE", s),
            GroupByItem::GroupingSets(elements) => {
                write!(f, "GROUPING SETS ({})", comma(elements))
            }
        }
    }
}

impl Display for GroupingSetsElement {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            GroupingSetsElement::Set(set) => GroupingSet(set).fmt(f),
            GroupingSetsElement::Nested(item) => item.fmt(f),
        }
    }
}

impl Display for TableWithJoins {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.relation.fmt(f)?;
        for join in &self.joins {
            write!(f, " {join}")?;
        }
        Ok(())
    }
}

impl Display for Join {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if self.constraint == JoinConstraint::Natural {
            f.write_str("NATURAL ")?;
        }
        f.write_str(match self.kind {
            JoinKind::Inner => "JOIN ",
            JoinKind::LeftOuter => "LEFT JOIN ",
            JoinKind::RightOuter => "RIGHT JOIN ",
            JoinKind::FullOuter => "FULL JOIN ",
            JoinKind::Cross => "CROSS JOIN ",
            JoinKind::LeftSemi => "LEFT SEMI JOIN ",
            JoinKind::LeftAnti => "LEFT ANTI JOIN ",
        })?;
        self.relation.fmt(f)?;
        match &self.constraint {
            JoinConstraint::None | JoinConstraint::Natural => Ok(()),
            JoinConstraint::On(expr) => write!(f, " ON {expr}"),
            JoinConstraint::Using(columns) => write!(f, " USING ({})", comma(columns)),
        }
    }
}

impl Display for TableFactor {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            TableFactor::Table {
                name,
                time_travel,
                sample,
                alias,
            } => {
                name.fmt(f)?;
                match time_travel {
                    Some(TimeTravel::Version(v)) => write!(f, " VERSION AS OF {v}")?,
                    Some(TimeTravel::Timestamp(t)) => write!(f, " TIMESTAMP AS OF {t}")?,
                    None => {}
                }
                if let Some(sample) = sample {
                    write!(f, " {sample}")?;
                }
                write_alias(f, alias)
            }
            TableFactor::Derived {
                lateral,
                subquery,
                alias,
            } => {
                if *lateral {
                    f.write_str("LATERAL ")?;
                }
                write!(f, "({subquery})")?;
                write_alias(f, alias)
            }
            TableFactor::Function {
                lateral,
                name,
                args,
                alias,
            } => {
                if *lateral {
                    f.write_str("LATERAL ")?;
                }
                write!(f, "{name}({})", comma(args))?;
                write_alias(f, alias)
            }
            TableFactor::Values(values) => values.fmt(f),
            TableFactor::NestedJoin { table, alias } => {
                write!(f, "({table})")?;
                write_alias(f, alias)
            }
            TableFactor::Pivot(pivot) => pivot.fmt(f),
            TableFactor::Unpivot(unpivot) => unpivot.fmt(f),
            TableFactor::Extension(node) => node.fmt(f),
        }
    }
}

impl Display for TableSample {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            TableSample::Percent(amount) => write!(f, "TABLESAMPLE ({amount} PERCENT)"),
            TableSample::Rows(amount) => write!(f, "TABLESAMPLE ({amount} ROWS)"),
            TableSample::Bucket {
                numerator,
                denominator,
            } => write!(f, "TABLESAMPLE (BUCKET {numerator} OUT OF {denominator})"),
        }
    }
}

struct Aliased<'a>(&'a (Expr, Option<Ident>));

impl Display for Aliased<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.0.0.fmt(f)?;
        if let Some(alias) = &self.0.1 {
            write!(f, " AS {alias}")?;
        }
        Ok(())
    }
}

fn names_list(f: &mut Formatter<'_>, names: &[ObjectName]) -> fmt::Result {
    if names.len() == 1 {
        names[0].fmt(f)
    } else {
        write!(f, "({})", comma(names))
    }
}

impl Display for Pivot {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let aggregates: Vec<_> = self.aggregates.iter().map(Aliased).collect();
        let values: Vec<_> = self.values.iter().map(Aliased).collect();
        write!(f, "{} PIVOT ({} FOR ", self.table, comma(&aggregates))?;
        names_list(f, &self.columns)?;
        write!(f, " IN ({}))", comma(&values))?;
        write_alias(f, &self.alias)
    }
}

impl Display for Unpivot {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{} UNPIVOT ", self.table)?;
        match self.include_nulls {
            Some(true) => f.write_str("INCLUDE NULLS ")?,
            Some(false) => f.write_str("EXCLUDE NULLS ")?,
            None => {}
        }
        f.write_char('(')?;
        if self.value_columns.len() == 1 {
            self.value_columns[0].fmt(f)?;
        } else {
            write!(f, "({})", comma(&self.value_columns))?;
        }
        write!(f, " FOR {} IN (", self.name_column)?;
        for (i, (names, alias)) in self.columns.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            names_list(f, names)?;
            if let Some(alias) = alias {
                write!(f, " AS {alias}")?;
            }
        }
        f.write_str("))")?;
        write_alias(f, &self.alias)
    }
}

impl Display for PipeOperator {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            PipeOperator::Select(items) => write!(f, "SELECT {}", comma(items)),
            PipeOperator::Extend(items) => write!(f, "EXTEND {}", comma(items)),
            PipeOperator::Set(assignments) => {
                f.write_str("SET ")?;
                for (i, (column, value)) in assignments.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{column} = {value}")?;
                }
                Ok(())
            }
            PipeOperator::Drop(columns) => write!(f, "DROP {}", comma(columns)),
            PipeOperator::As(alias) => write!(f, "AS {alias}"),
            PipeOperator::Where(expr) => write!(f, "WHERE {expr}"),
            PipeOperator::Limit { limit, offset } => {
                let mut space = "";
                match limit {
                    Some(Limit::All) => {
                        f.write_str("LIMIT ALL")?;
                        space = " ";
                    }
                    Some(Limit::Expr(expr)) => {
                        write!(f, "LIMIT {expr}")?;
                        space = " ";
                    }
                    None => {}
                }
                if let Some(offset) = offset {
                    write!(f, "{space}OFFSET {offset}")?;
                }
                Ok(())
            }
            PipeOperator::OrderBy(items) => write!(f, "ORDER BY {}", comma(items)),
            PipeOperator::Aggregate {
                aggregates,
                group_by,
            } => {
                f.write_str("AGGREGATE")?;
                if !aggregates.is_empty() {
                    write!(f, " {}", comma(aggregates))?;
                }
                if !group_by.is_empty() {
                    write!(f, " GROUP BY {}", comma(group_by))?;
                }
                Ok(())
            }
            PipeOperator::Join(join) => join.fmt(f),
            PipeOperator::SetOperation {
                op,
                quantifier,
                query,
            } => {
                f.write_str(match op {
                    SetOperator::Union => "UNION",
                    SetOperator::Except => "EXCEPT",
                    SetOperator::Intersect => "INTERSECT",
                })?;
                match quantifier {
                    SetQuantifier::None => {}
                    SetQuantifier::All => f.write_str(" ALL")?,
                    SetQuantifier::Distinct => f.write_str(" DISTINCT")?,
                }
                match &query.body {
                    SetExpr::Table(name) if query.is_bare() => write!(f, " TABLE {name}"),
                    _ => write!(f, " ({query})"),
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

fn binary_bp(op: BinaryOp) -> u8 {
    use BinaryOp::*;
    match op {
        Or => prec::OR,
        And => prec::AND,
        Eq | NotEq | Lt | LtEq | Gt | GtEq | NullSafeEq => prec::COMPARE,
        BitwiseOr => prec::BIT_OR,
        BitwiseXor => prec::BIT_XOR,
        BitwiseAnd => prec::BIT_AND,
        ShiftLeft | ShiftRight | ShiftRightUnsigned => prec::SHIFT,
        Plus | Minus | StringConcat => prec::ADD,
        Multiply | Divide | IntegerDivide | Modulo => prec::MUL,
    }
}

/// The binding power of the operator at the top of `expr`; atoms bind most
/// tightly.
fn expr_bp(expr: &Expr) -> u8 {
    match expr {
        Expr::Binary { op, .. } => binary_bp(*op),
        Expr::Unary {
            op: UnaryOp::Not, ..
        } => prec::NOT,
        Expr::Unary { .. } => prec::UNARY,
        Expr::Is { .. }
        | Expr::IsDistinctFrom { .. }
        | Expr::Between { .. }
        | Expr::InList { .. }
        | Expr::InSubquery { .. }
        | Expr::Like { .. }
        | Expr::RLike { .. } => prec::PREDICATE,
        Expr::Lambda { .. } => 0,
        _ => u8::MAX,
    }
}

/// Writes `expr`, parenthesized unless it binds more tightly than `min_bp`.
struct Operand<'a>(&'a Expr, u8);

impl Display for Operand<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if expr_bp(self.0) <= self.1 {
            write!(f, "({})", self.0)
        } else {
            self.0.fmt(f)
        }
    }
}

impl Display for Expr {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Expr::Identifier(ident) => ident.fmt(f),
            Expr::CompoundIdentifier(parts) => {
                for (i, part) in parts.iter().enumerate() {
                    if i > 0 {
                        f.write_char('.')?;
                    }
                    part.fmt(f)?;
                }
                Ok(())
            }
            Expr::Literal(literal) => literal.fmt(f),
            Expr::TypedLiteral { data_type, value } => {
                write!(f, "{data_type} {}", Str(value))
            }
            Expr::Interval(interval) => interval.fmt(f),
            Expr::Parameter(Parameter::Positional(_)) => f.write_char('?'),
            Expr::Parameter(Parameter::Named(name)) => write!(f, ":{name}"),
            Expr::Unary { op, expr } => {
                let bp = expr_bp(self);
                match op {
                    UnaryOp::Not => write!(f, "NOT {}", Operand(expr, bp - 1)),
                    UnaryOp::Minus | UnaryOp::Plus | UnaryOp::BitwiseNot => {
                        f.write_str(match op {
                            UnaryOp::Minus => "-",
                            UnaryOp::Plus => "+",
                            _ => "~",
                        })?;
                        // `- -1`, not `--1`, which starts a comment.
                        if matches!(**expr, Expr::Unary { .. }) {
                            f.write_char(' ')?;
                        }
                        Operand(expr, bp - 1).fmt(f)
                    }
                }
            }
            Expr::Binary { left, op, right } => {
                let bp = binary_bp(*op);
                write!(
                    f,
                    "{} {} {}",
                    Operand(left, bp - 1),
                    op.as_str(),
                    Operand(right, bp)
                )
            }
            Expr::Nested(expr) => write!(f, "({expr})"),
            Expr::Row(items) => {
                let items: Vec<_> = items.iter().map(Aliased).collect();
                write!(f, "({})", comma(&items))
            }
            Expr::Struct(items) => write!(f, "STRUCT({})", comma(items)),
            Expr::Is {
                expr,
                negated,
                test,
            } => {
                write!(f, "{} IS ", Operand(expr, prec::PREDICATE - 1))?;
                if *negated {
                    f.write_str("NOT ")?;
                }
                f.write_str(match test {
                    IsTest::Null => "NULL",
                    IsTest::True => "TRUE",
                    IsTest::False => "FALSE",
                    IsTest::Unknown => "UNKNOWN",
                })
            }
            Expr::IsDistinctFrom {
                left,
                right,
                negated,
            } => write!(
                f,
                "{} IS {}DISTINCT FROM {}",
                Operand(left, prec::PREDICATE - 1),
                if *negated { "NOT " } else { "" },
                Operand(right, prec::PREDICATE)
            ),
            Expr::Between {
                expr,
                negated,
                low,
                high,
            } => write!(
                f,
                "{} {}BETWEEN {} AND {}",
                Operand(expr, prec::PREDICATE - 1),
                not(*negated),
                Operand(low, prec::PREDICATE),
                Operand(high, prec::PREDICATE)
            ),
            Expr::InList {
                expr,
                list,
                negated,
            } => write!(
                f,
                "{} {}IN ({})",
                Operand(expr, prec::PREDICATE - 1),
                not(*negated),
                comma(list)
            ),
            Expr::InSubquery {
                expr,
                subquery,
                negated,
            } => write!(
                f,
                "{} {}IN ({subquery})",
                Operand(expr, prec::PREDICATE - 1),
                not(*negated)
            ),
            Expr::Like {
                expr,
                negated,
                case_insensitive,
                pattern,
                escape,
            } => {
                write!(
                    f,
                    "{} {}{} ",
                    Operand(expr, prec::PREDICATE - 1),
                    not(*negated),
                    if *case_insensitive { "ILIKE" } else { "LIKE" }
                )?;
                match pattern {
                    LikePattern::One(pattern) => {
                        Operand(pattern, prec::PREDICATE).fmt(f)?
                    }
                    LikePattern::Quantified {
                        quantifier,
                        patterns,
                    } => {
                        let q = match quantifier {
                            LikeQuantifier::Any => "ANY",
                            LikeQuantifier::Some => "SOME",
                            LikeQuantifier::All => "ALL",
                        };
                        write!(f, "{q} ({})", comma(patterns))?;
                    }
                }
                if let Some(escape) = escape {
                    write!(f, " ESCAPE {}", Str(escape))?;
                }
                Ok(())
            }
            Expr::RLike {
                expr,
                negated,
                pattern,
            } => write!(
                f,
                "{} {}RLIKE {}",
                Operand(expr, prec::PREDICATE - 1),
                not(*negated),
                Operand(pattern, prec::PREDICATE)
            ),
            Expr::Case {
                operand,
                conditions,
                else_result,
            } => {
                f.write_str("CASE")?;
                if let Some(operand) = operand {
                    write!(f, " {operand}")?;
                }
                for (when, then) in conditions {
                    write!(f, " WHEN {when} THEN {then}")?;
                }
                if let Some(else_result) = else_result {
                    write!(f, " ELSE {else_result}")?;
                }
                f.write_str(" END")
            }
            Expr::Cast {
                kind,
                expr,
                data_type,
            } => match kind {
                CastKind::Cast => write!(f, "CAST({expr} AS {data_type})"),
                CastKind::TryCast => write!(f, "TRY_CAST({expr} AS {data_type})"),
                CastKind::DoubleColon => {
                    write!(f, "{}::{data_type}", Operand(expr, prec::POSTFIX - 1))
                }
            },
            Expr::Function(function) => function.fmt(f),
            Expr::Lambda { params, body } => {
                if params.len() == 1 {
                    write!(f, "{} -> {body}", params[0])
                } else {
                    write!(f, "({}) -> {body}", comma(params))
                }
            }
            Expr::Exists(query) => write!(f, "EXISTS ({query})"),
            Expr::Subquery(query) => write!(f, "({query})"),
            Expr::Subscript { expr, index } => {
                write!(f, "{}[{index}]", Operand(expr, prec::POSTFIX - 1))
            }
            Expr::Field { expr, field } => {
                write!(f, "{}.{field}", Operand(expr, prec::POSTFIX - 1))
            }
            Expr::Extract { field, expr } => write!(f, "EXTRACT({field} FROM {expr})"),
            Expr::Trim { side, chars, expr } => {
                f.write_str("TRIM(")?;
                match side {
                    Some(TrimSide::Both) => f.write_str("BOTH ")?,
                    Some(TrimSide::Leading) => f.write_str("LEADING ")?,
                    Some(TrimSide::Trailing) => f.write_str("TRAILING ")?,
                    None => {}
                }
                if let Some(chars) = chars {
                    write!(f, "{chars} ")?;
                }
                write!(f, "FROM {expr})")
            }
            Expr::Substring { expr, start, len } => {
                write!(f, "SUBSTRING({expr} FROM {start}")?;
                if let Some(len) = len {
                    write!(f, " FOR {len}")?;
                }
                f.write_char(')')
            }
            Expr::Position { needle, haystack } => write!(
                f,
                "POSITION({} IN {haystack})",
                Operand(needle, prec::PREDICATE)
            ),
            Expr::Overlay {
                expr,
                replace,
                start,
                len,
            } => {
                write!(f, "OVERLAY({expr} PLACING {replace} FROM {start}")?;
                if let Some(len) = len {
                    write!(f, " FOR {len}")?;
                }
                f.write_char(')')
            }
            Expr::Collate { expr, collation } => {
                write!(
                    f,
                    "{} COLLATE {collation}",
                    Operand(expr, prec::POSTFIX - 1)
                )
            }
            Expr::SemiStructuredExtract { expr, path } => {
                write!(f, "{}:{path}", Operand(expr, prec::POSTFIX - 1))
            }
            Expr::Extension(node) => node.fmt(f),
        }
    }
}

fn not(negated: bool) -> &'static str {
    if negated { "NOT " } else { "" }
}

impl Display for Literal {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Literal::Null => f.write_str("NULL"),
            Literal::Boolean(true) => f.write_str("TRUE"),
            Literal::Boolean(false) => f.write_str("FALSE"),
            Literal::Number(digits, suffix) => {
                f.write_str(digits)?;
                if let Some(suffix) = suffix {
                    f.write_str(suffix.as_str())?;
                }
                Ok(())
            }
            Literal::String(value) => write_string(f, value),
            Literal::HexString(hex) => write!(f, "X'{hex}'"),
        }
    }
}

impl Display for Interval {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Interval::String(value) => write!(f, "INTERVAL {}", Str(value)),
            Interval::Units(units) => {
                f.write_str("INTERVAL")?;
                for (value, unit) in units {
                    write!(f, " {value} {}", unit.as_str())?;
                }
                Ok(())
            }
            Interval::Range { value, from, to } => {
                write!(f, "INTERVAL {value} {} TO {}", from.as_str(), to.as_str())
            }
        }
    }
}

impl Display for Function {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}(", self.name)?;
        if self.distinct {
            f.write_str("DISTINCT ")?;
        }
        comma(&self.args).fmt(f)?;
        f.write_char(')')?;
        if !self.within_group.is_empty() {
            write!(f, " WITHIN GROUP (ORDER BY {})", comma(&self.within_group))?;
        }
        if let Some(filter) = &self.filter {
            write!(f, " FILTER (WHERE {filter})")?;
        }
        match self.ignore_nulls {
            Some(true) => f.write_str(" IGNORE NULLS")?,
            Some(false) => f.write_str(" RESPECT NULLS")?,
            None => {}
        }
        match &self.over {
            Some(WindowRef::Named(name)) => write!(f, " OVER {name}"),
            Some(WindowRef::Spec(spec)) => write!(f, " OVER {spec}"),
            None => Ok(()),
        }
    }
}

impl Display for FunctionArg {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            FunctionArg::Unnamed(expr) => expr.fmt(f),
            FunctionArg::Named { name, value } => write!(f, "{name} => {value}"),
            FunctionArg::Wildcard(None) => f.write_char('*'),
            FunctionArg::Wildcard(Some(qualifier)) => write!(f, "{qualifier}.*"),
        }
    }
}

impl Display for WindowSpec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_char('(')?;
        let mut space = "";
        if let Some(name) = &self.name {
            name.fmt(f)?;
            space = " ";
        }
        if !self.partition_by.is_empty() {
            write!(f, "{space}PARTITION BY {}", comma(&self.partition_by))?;
            space = " ";
        }
        if !self.order_by.is_empty() {
            write!(f, "{space}ORDER BY {}", comma(&self.order_by))?;
            space = " ";
        }
        if let Some(frame) = &self.frame {
            write!(f, "{space}{frame}")?;
        }
        f.write_char(')')
    }
}

impl Display for WindowFrame {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self.units {
            FrameUnits::Rows => "ROWS ",
            FrameUnits::Range => "RANGE ",
        })?;
        match &self.end {
            Some(end) => write!(f, "BETWEEN {} AND {end}", self.start),
            None => self.start.fmt(f),
        }
    }
}

impl Display for FrameBound {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            FrameBound::UnboundedPreceding => f.write_str("UNBOUNDED PRECEDING"),
            FrameBound::Preceding(expr) => {
                write!(f, "{} PRECEDING", Operand(expr, prec::PREDICATE))
            }
            FrameBound::CurrentRow => f.write_str("CURRENT ROW"),
            FrameBound::Following(expr) => {
                write!(f, "{} FOLLOWING", Operand(expr, prec::PREDICATE))
            }
            FrameBound::UnboundedFollowing => f.write_str("UNBOUNDED FOLLOWING"),
        }
    }
}

impl Display for OrderByExpr {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        self.expr.fmt(f)?;
        match self.asc {
            Some(true) => f.write_str(" ASC")?,
            Some(false) => f.write_str(" DESC")?,
            None => {}
        }
        match self.nulls_first {
            Some(true) => f.write_str(" NULLS FIRST"),
            Some(false) => f.write_str(" NULLS LAST"),
            None => Ok(()),
        }
    }
}

impl Display for DataType {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            DataType::Boolean => f.write_str("BOOLEAN"),
            DataType::TinyInt => f.write_str("TINYINT"),
            DataType::SmallInt => f.write_str("SMALLINT"),
            DataType::Int => f.write_str("INT"),
            DataType::BigInt => f.write_str("BIGINT"),
            DataType::Float => f.write_str("FLOAT"),
            DataType::Double => f.write_str("DOUBLE"),
            DataType::Decimal { precision, scale } => {
                f.write_str("DECIMAL")?;
                match (precision, scale) {
                    (Some(p), Some(s)) => write!(f, "({p}, {s})"),
                    (Some(p), None) => write!(f, "({p})"),
                    _ => Ok(()),
                }
            }
            DataType::String { collation } => {
                f.write_str("STRING")?;
                if let Some(collation) = collation {
                    write!(f, " COLLATE {collation}")?;
                }
                Ok(())
            }
            DataType::Char(len) => write!(f, "CHAR({len})"),
            DataType::Varchar(len) => write!(f, "VARCHAR({len})"),
            DataType::Binary => f.write_str("BINARY"),
            DataType::Date => f.write_str("DATE"),
            DataType::Timestamp => f.write_str("TIMESTAMP"),
            DataType::TimestampNtz => f.write_str("TIMESTAMP_NTZ"),
            DataType::TimestampLtz => f.write_str("TIMESTAMP_LTZ"),
            DataType::Time(None) => f.write_str("TIME"),
            DataType::Time(Some(precision)) => write!(f, "TIME({precision})"),
            DataType::CalendarInterval => f.write_str("INTERVAL"),
            DataType::Interval { from, to } => {
                write!(f, "INTERVAL {}", from.as_str())?;
                if let Some(to) = to {
                    write!(f, " TO {}", to.as_str())?;
                }
                Ok(())
            }
            DataType::Array(element) => write!(f, "ARRAY<{element}>"),
            DataType::Map(key, value) => write!(f, "MAP<{key}, {value}>"),
            DataType::Struct(fields) => write!(f, "STRUCT<{}>", comma(fields)),
            DataType::Variant => f.write_str("VARIANT"),
            DataType::Void => f.write_str("VOID"),
        }
    }
}

impl Display for StructField {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.name, self.data_type)?;
        if self.not_null {
            f.write_str(" NOT NULL")?;
        }
        if let Some(comment) = &self.comment {
            write!(f, " COMMENT {}", Str(comment))?;
        }
        Ok(())
    }
}
