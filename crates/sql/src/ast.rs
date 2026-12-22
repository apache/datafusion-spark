// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The abstract syntax tree for Spark SQL.
//!
//! The tree models one dialect, Spark SQL, so there are no dialect flags or
//! dialect-specific variants. Syntax that a downstream crate adds through a
//! [`ParserExtension`](crate::parser::ParserExtension) is held in the
//! `Extension` variants as an [`ExtensionNode`].
//!
//! Every node implements [`Display`](std::fmt::Display), producing SQL that
//! parses back to an equal tree. The output is normalized (keywords in upper
//! case, redundant syntax dropped), so it is not always the text that was
//! parsed.

use std::any::Any;
use std::fmt;

/// A byte range in the SQL text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

impl Span {
    pub fn new(start: u32, end: u32) -> Self {
        Self { start, end }
    }

    /// The smallest span covering both `self` and `other`.
    pub fn union(self, other: Span) -> Span {
        Span {
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        }
    }
}

/// An identifier, such as a column, table or function name.
///
/// Spark identifiers are case-insensitive whether or not they are quoted, so
/// the planner compares them with [`Ident::normalized`] by default.
#[derive(Debug, Clone)]
pub struct Ident {
    /// The name, with quotes removed and escapes resolved.
    pub value: String,
    /// True if the name was written in backticks.
    pub quoted: bool,
    /// Where the identifier appears in the SQL text. Not compared by `==`.
    pub span: Span,
}

impl Ident {
    pub fn new(value: impl Into<String>) -> Self {
        Self {
            value: value.into(),
            quoted: false,
            span: Span::default(),
        }
    }

    pub fn quoted(value: impl Into<String>) -> Self {
        Self {
            value: value.into(),
            quoted: true,
            span: Span::default(),
        }
    }

    /// The name in lower case, the form Spark compares by default.
    pub fn normalized(&self) -> String {
        self.value.to_lowercase()
    }
}

impl PartialEq for Ident {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value && self.quoted == other.quoted
    }
}

/// A possibly qualified name such as `catalog.schema.table`.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectName(pub Vec<Ident>);

impl ObjectName {
    /// The last part of the name.
    pub fn base(&self) -> &Ident {
        self.0.last().expect("an object name has at least one part")
    }
}

impl From<Vec<Ident>> for ObjectName {
    fn from(parts: Vec<Ident>) -> Self {
        Self(parts)
    }
}

// ---------------------------------------------------------------------------
// Extension nodes
// ---------------------------------------------------------------------------

/// A node of syntax added by a [`ParserExtension`](crate::parser::ParserExtension).
///
/// Any type that is `Debug + Display + Clone + PartialEq + Send + Sync` is an
/// `AstNode`, so an extension only needs to derive those traits. `Display`
/// must print SQL that the extension can parse back.
pub trait AstNode: fmt::Debug + fmt::Display + Send + Sync + 'static {
    fn as_any(&self) -> &dyn Any;
    fn clone_node(&self) -> Box<dyn AstNode>;
    fn eq_node(&self, other: &dyn AstNode) -> bool;
}

impl<T> AstNode for T
where
    T: fmt::Debug + fmt::Display + Clone + PartialEq + Send + Sync + 'static,
{
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_node(&self) -> Box<dyn AstNode> {
        Box::new(self.clone())
    }

    fn eq_node(&self, other: &dyn AstNode) -> bool {
        other.as_any().downcast_ref::<T>() == Some(self)
    }
}

/// An owned, type-erased [`AstNode`], used by the `Extension` variants.
#[derive(Debug)]
pub struct ExtensionNode(pub Box<dyn AstNode>);

impl ExtensionNode {
    pub fn new(node: impl AstNode) -> Self {
        Self(Box::new(node))
    }

    /// The node as `T`, if it is one.
    pub fn downcast_ref<T: 'static>(&self) -> Option<&T> {
        self.0.as_any().downcast_ref::<T>()
    }
}

impl Clone for ExtensionNode {
    fn clone(&self) -> Self {
        Self(self.0.clone_node())
    }
}

impl PartialEq for ExtensionNode {
    fn eq(&self, other: &Self) -> bool {
        self.0.eq_node(other.0.as_ref())
    }
}

impl fmt::Display for ExtensionNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

// ---------------------------------------------------------------------------
// Statements
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Statement {
    Query(Box<Query>),
    /// `EXPLAIN [mode] statement`
    Explain {
        mode: ExplainMode,
        statement: Box<Statement>,
    },
    /// `SET`, `SET key`, `SET key = value`. The key and value are kept as
    /// the text that was written, as Spark does.
    SetConfig {
        key: Option<String>,
        value: Option<String>,
    },
    /// `RESET [key]`
    ResetConfig {
        key: Option<String>,
    },
    /// `USE [NAMESPACE | DATABASE | SCHEMA] name`
    Use {
        name: ObjectName,
    },
    CreateTable(Box<CreateTable>),
    CreateView(Box<CreateView>),
    /// `CREATE (DATABASE | SCHEMA | NAMESPACE) [IF NOT EXISTS] name ...`
    CreateSchema {
        if_not_exists: bool,
        name: ObjectName,
        comment: Option<String>,
        location: Option<String>,
        properties: Vec<Property>,
    },
    Insert(Box<Insert>),
    /// `DROP (TABLE | VIEW | DATABASE | SCHEMA | NAMESPACE | FUNCTION) ...`
    Drop {
        object_type: ObjectType,
        temporary: bool,
        if_exists: bool,
        name: ObjectName,
        /// `PURGE` for tables, `CASCADE` for schemas.
        purge_or_cascade: bool,
    },
    /// `TRUNCATE TABLE name [PARTITION (...)]`
    Truncate {
        name: ObjectName,
        partition: Vec<PartitionSpec>,
    },
    /// `DESCRIBE [TABLE] [EXTENDED | FORMATTED] name [column]`
    DescribeTable {
        extended: bool,
        name: ObjectName,
        partition: Vec<PartitionSpec>,
        column: Option<ObjectName>,
    },
    /// `DESCRIBE [QUERY] query`
    DescribeQuery {
        query: Box<Query>,
    },
    /// `SHOW TABLES [(FROM | IN) schema] [[LIKE] 'pattern']` and
    /// `SHOW VIEWS ...`
    ShowTables {
        views: bool,
        schema: Option<ObjectName>,
        pattern: Option<String>,
    },
    /// `SHOW (DATABASES | SCHEMAS | NAMESPACES) [[LIKE] 'pattern']`
    ShowSchemas {
        pattern: Option<String>,
    },
    /// `SHOW [USER | SYSTEM | ALL] FUNCTIONS [[LIKE] pattern]`
    ShowFunctions {
        pattern: Option<String>,
    },
    /// `SHOW COLUMNS (FROM | IN) table [(FROM | IN) schema]`
    ShowColumns {
        table: ObjectName,
        schema: Option<ObjectName>,
    },
    /// `CACHE [LAZY] TABLE name [OPTIONS (...)] [[AS] query]`
    CacheTable {
        lazy: bool,
        name: ObjectName,
        options: Vec<Property>,
        query: Option<Box<Query>>,
    },
    /// `UNCACHE TABLE [IF EXISTS] name`
    UncacheTable {
        if_exists: bool,
        name: ObjectName,
    },
    /// `CLEAR CACHE`
    ClearCache,
    /// `REFRESH TABLE name`
    RefreshTable {
        name: ObjectName,
    },
    Extension(ExtensionNode),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExplainMode {
    /// No mode: the physical plan.
    Simple,
    Logical,
    Extended,
    Codegen,
    Cost,
    Formatted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectType {
    Table,
    View,
    Schema,
    Function,
}

/// `key = value`, as in `OPTIONS` and `TBLPROPERTIES`. The value is
/// missing in `UNSET TBLPROPERTIES` and in Spark's `key` shorthand.
#[derive(Debug, Clone, PartialEq)]
pub struct Property {
    /// A dotted name, or a string literal key, as written.
    pub key: String,
    pub value: Option<Expr>,
}

/// `column = value` or just `column` in a `PARTITION (...)` spec.
#[derive(Debug, Clone, PartialEq)]
pub struct PartitionSpec {
    pub column: Ident,
    pub value: Option<Expr>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CreateTable {
    pub or_replace: bool,
    pub external: bool,
    pub if_not_exists: bool,
    pub name: ObjectName,
    pub columns: Vec<ColumnDef>,
    /// The data source after `USING`.
    pub using: Option<Ident>,
    pub options: Vec<Property>,
    /// `PARTITIONED BY (...)`: names, or column definitions.
    pub partitioned_by: Vec<ColumnDef>,
    pub location: Option<String>,
    pub comment: Option<String>,
    pub properties: Vec<Property>,
    /// `AS query`
    pub query: Option<Box<Query>>,
    /// `LIKE source`
    pub like: Option<ObjectName>,
}

/// A column in `CREATE TABLE`. In `PARTITIONED BY (a, b)` the type is
/// missing.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnDef {
    pub name: Ident,
    pub data_type: Option<DataType>,
    pub not_null: bool,
    pub default: Option<Expr>,
    pub comment: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewKind {
    Persistent,
    /// `TEMPORARY`
    Temporary,
    /// `GLOBAL TEMPORARY`
    GlobalTemporary,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CreateView {
    pub or_replace: bool,
    pub kind: ViewKind,
    pub if_not_exists: bool,
    pub name: ObjectName,
    /// Column names, each with an optional comment.
    pub columns: Vec<(Ident, Option<String>)>,
    pub comment: Option<String>,
    pub properties: Vec<Property>,
    pub query: Box<Query>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Insert {
    /// `INSERT OVERWRITE` rather than `INSERT INTO`.
    pub overwrite: bool,
    pub table: ObjectName,
    pub partition: Vec<PartitionSpec>,
    pub if_not_exists: bool,
    pub columns: Vec<Ident>,
    /// `BY NAME`
    pub by_name: bool,
    pub source: Box<Query>,
}

// ---------------------------------------------------------------------------
// Queries
// ---------------------------------------------------------------------------

/// A query with its `WITH` clause and query-level clauses.
#[derive(Debug, Clone, PartialEq)]
pub struct Query {
    pub with: Option<With>,
    pub body: SetExpr,
    /// `ORDER BY` (or `SORT BY`, see [`Query::sort_kind`]).
    pub order_by: Vec<OrderByExpr>,
    pub sort_kind: SortKind,
    /// `CLUSTER BY`, or `DISTRIBUTE BY`, expressions.
    pub distribute_by: Vec<Expr>,
    pub cluster_by: bool,
    /// `WINDOW` definitions written after the query body.
    pub windows: Vec<NamedWindow>,
    pub limit: Option<Limit>,
    pub offset: Option<Expr>,
    /// `|> ...` pipe operators applied after everything else.
    pub pipe_operators: Vec<PipeOperator>,
}

impl Query {
    /// A query with no clauses beyond `body`.
    pub fn new(body: SetExpr) -> Self {
        Self {
            with: None,
            body,
            order_by: vec![],
            sort_kind: SortKind::OrderBy,
            distribute_by: vec![],
            cluster_by: false,
            windows: vec![],
            limit: None,
            offset: None,
            pipe_operators: vec![],
        }
    }

    /// True if the query is only its body.
    pub fn is_bare(&self) -> bool {
        self.with.is_none()
            && self.order_by.is_empty()
            && self.distribute_by.is_empty()
            && !self.cluster_by
            && self.windows.is_empty()
            && self.limit.is_none()
            && self.offset.is_none()
            && self.pipe_operators.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortKind {
    /// `ORDER BY`: a total order.
    OrderBy,
    /// `SORT BY`: an order within each partition.
    SortBy,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Limit {
    All,
    Expr(Expr),
}

#[derive(Debug, Clone, PartialEq)]
pub struct With {
    pub recursive: bool,
    pub ctes: Vec<Cte>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Cte {
    pub name: Ident,
    pub columns: Vec<Ident>,
    pub query: Box<Query>,
}

/// The body of a query, before query-level clauses.
#[derive(Debug, Clone, PartialEq)]
pub enum SetExpr {
    Select(Box<Select>),
    /// A parenthesized query.
    Query(Box<Query>),
    SetOperation {
        op: SetOperator,
        quantifier: SetQuantifier,
        left: Box<SetExpr>,
        right: Box<SetExpr>,
    },
    /// `VALUES ...` used as a query.
    Values(Values),
    /// `TABLE name`
    Table(ObjectName),
    /// `FROM t INSERT INTO ...` and other syntax from an extension.
    Extension(ExtensionNode),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetOperator {
    Union,
    /// `EXCEPT` or `MINUS`
    Except,
    Intersect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetQuantifier {
    /// No quantifier, which means `DISTINCT`.
    None,
    All,
    Distinct,
}

/// An inline table: `VALUES (1, 'a'), (2, 'b') [AS t(a, b)]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Values {
    /// Each row. `VALUES 1, 2` has two rows of one column.
    pub rows: Vec<Vec<Expr>>,
    pub alias: Option<TableAlias>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Select {
    pub distinct: bool,
    /// Hints such as `/*+ BROADCAST(t) */`, in the order written.
    pub hints: Vec<Hint>,
    pub projection: Vec<SelectItem>,
    pub from: Vec<TableWithJoins>,
    pub lateral_views: Vec<LateralView>,
    pub selection: Option<Expr>,
    pub group_by: Option<GroupBy>,
    pub having: Option<Expr>,
    /// `WINDOW w AS (...)` definitions.
    pub windows: Vec<NamedWindow>,
    /// `QUALIFY`, which filters on window functions.
    pub qualify: Option<Expr>,
    /// True if the query was written `FROM t SELECT ...`.
    pub from_first: bool,
}

impl Select {
    pub fn new(projection: Vec<SelectItem>) -> Self {
        Self {
            distinct: false,
            hints: vec![],
            projection,
            from: vec![],
            lateral_views: vec![],
            selection: None,
            group_by: None,
            having: None,
            windows: vec![],
            qualify: None,
            from_first: false,
        }
    }
}

/// A hint such as `BROADCAST(t)` from `/*+ ... */`.
#[derive(Debug, Clone, PartialEq)]
pub struct Hint {
    pub name: Ident,
    pub args: Vec<Expr>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SelectItem {
    /// An expression, optionally with an alias.
    Expr { expr: Expr, alias: Option<Ident> },
    /// A generator with several output names: `explode(m) AS (k, v)`.
    MultiAlias { expr: Expr, aliases: Vec<Ident> },
    /// `*` or `t.*`, optionally with `EXCEPT (columns)`.
    Wildcard(Wildcard),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Wildcard {
    pub qualifier: Option<ObjectName>,
    /// Columns after `EXCEPT`, which may be nested fields like `s.f1`.
    pub except: Vec<ObjectName>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NamedWindow {
    pub name: Ident,
    pub spec: WindowSpec,
}

/// `LATERAL VIEW [OUTER] generator(args) [table_alias] AS col, ...`
#[derive(Debug, Clone, PartialEq)]
pub struct LateralView {
    pub outer: bool,
    pub function: Expr,
    pub table_alias: Option<Ident>,
    pub column_aliases: Vec<Ident>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GroupBy {
    /// `GROUP BY ALL`
    All,
    /// A list of grouping items, optionally followed by `WITH ROLLUP` or
    /// `WITH CUBE`.
    Items {
        items: Vec<GroupByItem>,
        modifier: Option<GroupByModifier>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupByModifier {
    Rollup,
    Cube,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GroupByItem {
    Expr(Expr),
    /// `ROLLUP (a, (b, c))`
    Rollup(Vec<Vec<Expr>>),
    /// `CUBE (a, (b, c))`
    Cube(Vec<Vec<Expr>>),
    /// `GROUPING SETS ((a), (a, b), ())`. Elements can themselves be
    /// `ROLLUP`, `CUBE` or `GROUPING SETS`.
    GroupingSets(Vec<GroupingSetsElement>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum GroupingSetsElement {
    Set(Vec<Expr>),
    Nested(GroupByItem),
}

#[derive(Debug, Clone, PartialEq)]
pub struct TableWithJoins {
    pub relation: TableFactor,
    pub joins: Vec<Join>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Join {
    pub relation: TableFactor,
    pub kind: JoinKind,
    pub constraint: JoinConstraint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinKind {
    Inner,
    LeftOuter,
    RightOuter,
    FullOuter,
    Cross,
    LeftSemi,
    LeftAnti,
}

#[derive(Debug, Clone, PartialEq)]
pub enum JoinConstraint {
    None,
    On(Expr),
    Using(Vec<Ident>),
    /// `NATURAL [kind] JOIN`
    Natural,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TableAlias {
    /// Missing in `AS (a, b)`, which only renames columns.
    pub name: Option<Ident>,
    pub columns: Vec<Ident>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TableFactor {
    Table {
        name: ObjectName,
        /// `VERSION AS OF` or `TIMESTAMP AS OF`.
        time_travel: Option<TimeTravel>,
        sample: Option<TableSample>,
        alias: Option<TableAlias>,
    },
    /// `[LATERAL] (query) [alias]`
    Derived {
        lateral: bool,
        subquery: Box<Query>,
        alias: Option<TableAlias>,
    },
    /// A table-valued function such as `range(10)`.
    Function {
        lateral: bool,
        name: ObjectName,
        args: Vec<FunctionArg>,
        alias: Option<TableAlias>,
    },
    /// `VALUES ...` in a `FROM` clause.
    Values(Values),
    /// Parenthesized joins: `(a JOIN b ON ...) [alias]`.
    NestedJoin {
        table: Box<TableWithJoins>,
        alias: Option<TableAlias>,
    },
    Pivot(Box<Pivot>),
    Unpivot(Box<Unpivot>),
    Extension(ExtensionNode),
}

#[derive(Debug, Clone, PartialEq)]
pub enum TimeTravel {
    Version(Expr),
    Timestamp(Expr),
}

/// `TABLESAMPLE (...)`
#[derive(Debug, Clone, PartialEq)]
pub enum TableSample {
    /// `TABLESAMPLE (n PERCENT)`
    Percent(Expr),
    /// `TABLESAMPLE (n ROWS)`
    Rows(Expr),
    /// `TABLESAMPLE (BUCKET x OUT OF y)`
    Bucket { numerator: u64, denominator: u64 },
}

/// `table PIVOT (aggregates FOR columns IN (values)) [alias]`
#[derive(Debug, Clone, PartialEq)]
pub struct Pivot {
    pub table: TableFactor,
    pub aggregates: Vec<(Expr, Option<Ident>)>,
    /// One column, or several written in parentheses.
    pub columns: Vec<ObjectName>,
    pub values: Vec<(Expr, Option<Ident>)>,
    pub alias: Option<TableAlias>,
}

/// `table UNPIVOT [INCLUDE NULLS | EXCLUDE NULLS] (value FOR name IN (...))`
#[derive(Debug, Clone, PartialEq)]
pub struct Unpivot {
    pub table: TableFactor,
    /// `None` when neither `INCLUDE NULLS` nor `EXCLUDE NULLS` is written.
    pub include_nulls: Option<bool>,
    /// The value column, or several in parentheses.
    pub value_columns: Vec<Ident>,
    pub name_column: Ident,
    /// Each source: one column or a parenthesized list, and an alias.
    pub columns: Vec<(Vec<ObjectName>, Option<Ident>)>,
    pub alias: Option<TableAlias>,
}

/// A pipe operator: `query |> WHERE x > 1`.
#[derive(Debug, Clone, PartialEq)]
pub enum PipeOperator {
    Select(Vec<SelectItem>),
    Extend(Vec<SelectItem>),
    Set(Vec<(Ident, Expr)>),
    Drop(Vec<Ident>),
    As(Ident),
    Where(Expr),
    Limit {
        limit: Option<Limit>,
        offset: Option<Expr>,
    },
    OrderBy(Vec<OrderByExpr>),
    Aggregate {
        aggregates: Vec<SelectItem>,
        group_by: Vec<SelectItem>,
    },
    Join(Join),
    SetOperation {
        op: SetOperator,
        quantifier: SetQuantifier,
        query: Box<Query>,
    },
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Identifier(Ident),
    /// `a.b.c`. Whether this is `table.column`, `column.field` or something
    /// else is decided by the planner.
    CompoundIdentifier(Vec<Ident>),
    Literal(Literal),
    /// `DATE '2020-01-01'`, `TIMESTAMP '...'`, `TIMESTAMP_NTZ '...'`,
    /// `TIMESTAMP_LTZ '...'`, `TIME '...'`.
    TypedLiteral {
        data_type: DataType,
        value: String,
    },
    Interval(Interval),
    /// A positional (`?`) or named (`:name`) parameter.
    Parameter(Parameter),
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        left: Box<Expr>,
        op: BinaryOp,
        right: Box<Expr>,
    },
    /// A parenthesized expression. Kept so the tree prints back as written.
    Nested(Box<Expr>),
    /// `(a, b)` or `(1 AS x, 2 AS y)`: a struct with one field per item.
    Row(Vec<(Expr, Option<Ident>)>),
    /// `STRUCT(a, b AS x, t.*)`
    Struct(Vec<SelectItem>),
    /// `expr IS [NOT] (NULL | TRUE | FALSE | UNKNOWN)`
    Is {
        expr: Box<Expr>,
        negated: bool,
        test: IsTest,
    },
    /// `left IS [NOT] DISTINCT FROM right`
    IsDistinctFrom {
        left: Box<Expr>,
        right: Box<Expr>,
        negated: bool,
    },
    Between {
        expr: Box<Expr>,
        negated: bool,
        low: Box<Expr>,
        high: Box<Expr>,
    },
    InList {
        expr: Box<Expr>,
        list: Vec<Expr>,
        negated: bool,
    },
    InSubquery {
        expr: Box<Expr>,
        subquery: Box<Query>,
        negated: bool,
    },
    /// `LIKE` and `ILIKE`, optionally with `ANY`, `SOME` or `ALL`.
    Like {
        expr: Box<Expr>,
        negated: bool,
        case_insensitive: bool,
        pattern: LikePattern,
        escape: Option<String>,
    },
    /// `RLIKE` or `REGEXP`
    RLike {
        expr: Box<Expr>,
        negated: bool,
        pattern: Box<Expr>,
    },
    Case {
        operand: Option<Box<Expr>>,
        conditions: Vec<(Expr, Expr)>,
        else_result: Option<Box<Expr>>,
    },
    /// `CAST(expr AS type)`, `TRY_CAST(...)` or `expr::type`.
    Cast {
        kind: CastKind,
        expr: Box<Expr>,
        data_type: DataType,
    },
    Function(Box<Function>),
    /// `x -> body` or `(x, y) -> body`
    Lambda {
        params: Vec<Ident>,
        body: Box<Expr>,
    },
    Exists(Box<Query>),
    /// A scalar subquery.
    Subquery(Box<Query>),
    /// `expr[index]`: an array element (from 0) or a map value.
    Subscript {
        expr: Box<Expr>,
        index: Box<Expr>,
    },
    /// `expr.field` where `expr` is not a plain name, such as `f(x).a`.
    Field {
        expr: Box<Expr>,
        field: Ident,
    },
    /// `EXTRACT(field FROM expr)`
    Extract {
        field: Ident,
        expr: Box<Expr>,
    },
    /// `TRIM([BOTH | LEADING | TRAILING] [chars] FROM expr)`
    Trim {
        side: Option<TrimSide>,
        chars: Option<Box<Expr>>,
        expr: Box<Expr>,
    },
    /// `SUBSTRING(expr FROM start [FOR len])`
    Substring {
        expr: Box<Expr>,
        start: Box<Expr>,
        len: Option<Box<Expr>>,
    },
    /// `POSITION(needle IN haystack)`
    Position {
        needle: Box<Expr>,
        haystack: Box<Expr>,
    },
    /// `OVERLAY(expr PLACING replace FROM start [FOR len])`
    Overlay {
        expr: Box<Expr>,
        replace: Box<Expr>,
        start: Box<Expr>,
        len: Option<Box<Expr>>,
    },
    /// `expr COLLATE name`
    Collate {
        expr: Box<Expr>,
        collation: Ident,
    },
    /// `expr:path`, extracting a field from a `VARIANT` (or JSON string),
    /// such as `v:a.b[0]`. The path is kept as written.
    SemiStructuredExtract {
        expr: Box<Expr>,
        path: String,
    },
    Extension(ExtensionNode),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    Null,
    Boolean(bool),
    /// A number as written, without its type suffix.
    Number(String, Option<NumberSuffix>),
    /// A string with escapes resolved. Adjacent literals are joined.
    String(String),
    /// `X'0AFF'`: the hex digits.
    HexString(String),
}

/// The suffix that sets the type of a numeric literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumberSuffix {
    /// `Y`: TINYINT
    TinyInt,
    /// `S`: SMALLINT
    SmallInt,
    /// `L`: BIGINT
    BigInt,
    /// `F`: FLOAT
    Float,
    /// `D`: DOUBLE
    Double,
    /// `BD`: DECIMAL
    Decimal,
}

impl NumberSuffix {
    pub fn as_str(&self) -> &'static str {
        match self {
            NumberSuffix::TinyInt => "Y",
            NumberSuffix::SmallInt => "S",
            NumberSuffix::BigInt => "L",
            NumberSuffix::Float => "F",
            NumberSuffix::Double => "D",
            NumberSuffix::Decimal => "BD",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Parameter {
    /// `?`, numbered from 0 in the order written.
    Positional(usize),
    /// `:name`
    Named(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Interval {
    /// `INTERVAL '2 seconds'`: the units are inside the string.
    String(String),
    /// `INTERVAL 1 YEAR 2 MONTHS` or `INTERVAL '1' DAY`.
    Units(Vec<(Expr, IntervalUnit)>),
    /// `INTERVAL '1-2' YEAR TO MONTH`
    Range {
        value: Box<Expr>,
        from: IntervalUnit,
        to: IntervalUnit,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum IntervalUnit {
    Year,
    Month,
    Week,
    Day,
    Hour,
    Minute,
    Second,
    Millisecond,
    Microsecond,
}

impl IntervalUnit {
    pub fn as_str(&self) -> &'static str {
        match self {
            IntervalUnit::Year => "YEAR",
            IntervalUnit::Month => "MONTH",
            IntervalUnit::Week => "WEEK",
            IntervalUnit::Day => "DAY",
            IntervalUnit::Hour => "HOUR",
            IntervalUnit::Minute => "MINUTE",
            IntervalUnit::Second => "SECOND",
            IntervalUnit::Millisecond => "MILLISECOND",
            IntervalUnit::Microsecond => "MICROSECOND",
        }
    }

    /// The unit named `word`, which may be plural, in any case.
    pub fn from_word(word: &str) -> Option<Self> {
        let upper = word.to_ascii_uppercase();
        let singular = upper.strip_suffix('S').unwrap_or(&upper);
        Some(match singular {
            "YEAR" => IntervalUnit::Year,
            "MONTH" => IntervalUnit::Month,
            "WEEK" => IntervalUnit::Week,
            "DAY" => IntervalUnit::Day,
            "HOUR" => IntervalUnit::Hour,
            "MINUTE" => IntervalUnit::Minute,
            "SECOND" => IntervalUnit::Second,
            "MILLISECOND" => IntervalUnit::Millisecond,
            "MICROSECOND" => IntervalUnit::Microsecond,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// `-`
    Minus,
    /// `+`
    Plus,
    /// `NOT` or `!`
    Not,
    /// `~`
    BitwiseNot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Plus,
    Minus,
    Multiply,
    Divide,
    /// `DIV`: integral division.
    IntegerDivide,
    /// `%` or `MOD`
    Modulo,
    /// `||`
    StringConcat,
    /// `=` or `==`
    Eq,
    /// `<>` or `!=`
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    /// `<=>`
    NullSafeEq,
    And,
    Or,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    /// `<<`
    ShiftLeft,
    /// `>>`
    ShiftRight,
    /// `>>>`
    ShiftRightUnsigned,
}

impl BinaryOp {
    pub fn as_str(&self) -> &'static str {
        match self {
            BinaryOp::Plus => "+",
            BinaryOp::Minus => "-",
            BinaryOp::Multiply => "*",
            BinaryOp::Divide => "/",
            BinaryOp::IntegerDivide => "DIV",
            BinaryOp::Modulo => "%",
            BinaryOp::StringConcat => "||",
            BinaryOp::Eq => "=",
            BinaryOp::NotEq => "<>",
            BinaryOp::Lt => "<",
            BinaryOp::LtEq => "<=",
            BinaryOp::Gt => ">",
            BinaryOp::GtEq => ">=",
            BinaryOp::NullSafeEq => "<=>",
            BinaryOp::And => "AND",
            BinaryOp::Or => "OR",
            BinaryOp::BitwiseAnd => "&",
            BinaryOp::BitwiseOr => "|",
            BinaryOp::BitwiseXor => "^",
            BinaryOp::ShiftLeft => "<<",
            BinaryOp::ShiftRight => ">>",
            BinaryOp::ShiftRightUnsigned => ">>>",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsTest {
    Null,
    True,
    False,
    Unknown,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LikePattern {
    One(Box<Expr>),
    /// `LIKE ANY ('a%', 'b%')` and the like.
    Quantified {
        quantifier: LikeQuantifier,
        patterns: Vec<Expr>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LikeQuantifier {
    Any,
    Some,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CastKind {
    Cast,
    TryCast,
    /// `expr::type`
    DoubleColon,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrimSide {
    Both,
    Leading,
    Trailing,
}

/// A function call, which may be an aggregate or window function.
#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub name: ObjectName,
    pub args: Vec<FunctionArg>,
    /// `f(DISTINCT x)`
    pub distinct: bool,
    /// `IGNORE NULLS` (true) or `RESPECT NULLS` (false), inside or after
    /// the parentheses.
    pub ignore_nulls: Option<bool>,
    /// `WITHIN GROUP (ORDER BY ...)`
    pub within_group: Vec<OrderByExpr>,
    /// `FILTER (WHERE ...)`
    pub filter: Option<Box<Expr>>,
    pub over: Option<WindowRef>,
}

impl Function {
    /// A call with positional arguments and no modifiers.
    pub fn new(name: impl Into<String>, args: Vec<Expr>) -> Self {
        Self {
            name: ObjectName(vec![Ident::new(name)]),
            args: args.into_iter().map(FunctionArg::Unnamed).collect(),
            distinct: false,
            ignore_nulls: None,
            within_group: vec![],
            filter: None,
            over: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum FunctionArg {
    Unnamed(Expr),
    /// `name => value`
    Named {
        name: Ident,
        value: Expr,
    },
    /// `*` or `t.*`, as in `count(*)` or `struct(t.*)`.
    Wildcard(Option<ObjectName>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum WindowRef {
    /// `OVER w`
    Named(Ident),
    /// `OVER (...)`
    Spec(WindowSpec),
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct WindowSpec {
    /// `OVER (w)`: a reference to a named window. Spark allows nothing else
    /// inside the parentheses in that case.
    pub name: Option<Ident>,
    pub partition_by: Vec<Expr>,
    pub order_by: Vec<OrderByExpr>,
    pub frame: Option<WindowFrame>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WindowFrame {
    pub units: FrameUnits,
    pub start: FrameBound,
    /// Missing when the frame is a single bound, as in `ROWS 2 PRECEDING`.
    pub end: Option<FrameBound>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameUnits {
    Rows,
    Range,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FrameBound {
    UnboundedPreceding,
    Preceding(Box<Expr>),
    CurrentRow,
    Following(Box<Expr>),
    UnboundedFollowing,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrderByExpr {
    pub expr: Expr,
    /// `Some(true)` for `ASC`, `Some(false)` for `DESC`.
    pub asc: Option<bool>,
    /// `Some(true)` for `NULLS FIRST`, `Some(false)` for `NULLS LAST`.
    pub nulls_first: Option<bool>,
}

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum DataType {
    Boolean,
    /// `TINYINT` or `BYTE`
    TinyInt,
    /// `SMALLINT` or `SHORT`
    SmallInt,
    /// `INT` or `INTEGER`
    Int,
    /// `BIGINT` or `LONG`
    BigInt,
    /// `FLOAT` or `REAL`
    Float,
    Double,
    /// `DECIMAL`, `DEC` or `NUMERIC`, with optional precision and scale.
    Decimal {
        precision: Option<u8>,
        scale: Option<i8>,
    },
    /// `STRING`, optionally with a collation.
    String {
        collation: Option<Ident>,
    },
    Char(u32),
    Varchar(u32),
    Binary,
    Date,
    /// `TIMESTAMP`: with the session time zone.
    Timestamp,
    TimestampNtz,
    TimestampLtz,
    /// `TIME [(precision)]`
    Time(Option<u8>),
    /// `INTERVAL` without units: Spark's legacy calendar interval.
    CalendarInterval,
    /// `INTERVAL YEAR [TO MONTH]`, `INTERVAL DAY TO SECOND`, ...
    Interval {
        from: IntervalUnit,
        to: Option<IntervalUnit>,
    },
    Array(Box<DataType>),
    Map(Box<DataType>, Box<DataType>),
    Struct(Vec<StructField>),
    Variant,
    /// `VOID` or `NULL`
    Void,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StructField {
    pub name: Ident,
    pub data_type: DataType,
    pub not_null: bool,
    pub comment: Option<String>,
}
