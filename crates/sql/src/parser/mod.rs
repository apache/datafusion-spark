// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! A hand-written recursive descent parser for Spark SQL, with a Pratt
//! parser for expressions.
//!
//! The grammar follows Spark's `SqlBaseParser.g4`. Grammar rules are public
//! methods on [`Parser`], so a [`ParserExtension`] can build on them: an
//! extension is asked first at a handful of hook points (statements, prefix
//! and infix expressions, table factors, tokens) and falls back to the core
//! grammar by returning `None`.
//!
//! ```
//! use datafusion_spark_sql::parser::parse_sql;
//!
//! let statements = parse_sql("SELECT a, count(*) FROM t GROUP BY a").unwrap();
//! assert_eq!(
//!     statements[0].to_string(),
//!     "SELECT a, count(*) FROM t GROUP BY a"
//! );
//! ```

mod expr;
mod query;
mod statement;
mod types;

use std::fmt;
use std::sync::Arc;

use crate::ast::{Expr, Ident, ObjectName, Query, Span, Statement, TableFactor};
use crate::lexer::{self, LexResult, Lexeme, Token, TokenKind};

pub use expr::prec;

/// The default limit on how deeply expressions and queries may nest.
pub const DEFAULT_MAX_DEPTH: usize = 128;

/// The default limit on the height of a parsed tree.
///
/// A chain of operators such as `a OR b OR ...` parses in a loop, so it
/// never reaches [`DEFAULT_MAX_DEPTH`], but it builds a tree whose `Drop`,
/// `Clone`, `PartialEq` and `Display` recurse once per operator. Deep enough
/// trees overflow the stack and abort the process, so parsing fails first.
/// 1,000 is safe on a 2 MiB stack in a release build.
pub const DEFAULT_MAX_TREE_HEIGHT: usize = 1_000;

/// An error from the lexer or the parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
    /// The 1-based line and column of `span.start`, when known.
    pub location: Option<(u32, u32)>,
}

impl ParseError {
    pub fn new(message: impl Into<String>, span: Span) -> Self {
        Self {
            message: message.into(),
            span,
            location: None,
        }
    }

    /// Fills in [`ParseError::location`] from the SQL text that was parsed.
    pub fn with_location(mut self, sql: &str) -> Self {
        let offset = (self.span.start as usize).min(sql.len());
        let before = &sql[..offset];
        let line = before.matches('\n').count() + 1;
        let column = before.len() - before.rfind('\n').map_or(0, |n| n + 1) + 1;
        self.location = Some((line as u32, column as u32));
        self
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.location {
            Some((line, column)) => {
                write!(f, "{} at line {line}, column {column}", self.message)
            }
            None => write!(f, "{} at byte {}", self.message, self.span.start),
        }
    }
}

impl std::error::Error for ParseError {}

pub type PResult<T> = Result<T, ParseError>;

/// Adds syntax to the Spark SQL parser.
///
/// Each method is a hook that the parser calls before the core grammar
/// rule. Returning `None` (or `Ok(None)`) falls back to the next extension
/// and then to the core rule. When a parsing hook returns `Ok(None)`, the
/// parser rewinds to where the hook started, so a hook may look ahead by
/// consuming tokens.
///
/// A hook builds core AST nodes by calling the public rules on [`Parser`],
/// such as [`Parser::parse_expr`] and [`Parser::parse_query`], and returns
/// its own syntax as an [`ExtensionNode`](crate::ast::ExtensionNode) inside
/// an `Extension` variant. The planner hands extension nodes to a
/// [`PlannerExtension`](crate::planner::PlannerExtension).
///
/// ```
/// use datafusion_spark_sql::ast::{ExtensionNode, Ident, Statement};
/// use datafusion_spark_sql::parser::{PResult, Parser, ParserExtension, parse_sql_with};
/// use std::fmt;
/// use std::sync::Arc;
///
/// /// `VACUUM table`
/// #[derive(Debug, Clone, PartialEq)]
/// struct Vacuum(Ident);
///
/// impl fmt::Display for Vacuum {
///     fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
///         write!(f, "VACUUM {}", self.0)
///     }
/// }
///
/// #[derive(Debug)]
/// struct VacuumExtension;
///
/// impl ParserExtension for VacuumExtension {
///     fn parse_statement(&self, p: &mut Parser<'_>) -> PResult<Option<Statement>> {
///         if !p.eat_keyword("VACUUM") {
///             return Ok(None);
///         }
///         let table = p.parse_ident()?;
///         Ok(Some(Statement::Extension(ExtensionNode::new(Vacuum(table)))))
///     }
/// }
///
/// let extensions: Vec<Arc<dyn ParserExtension>> = vec![Arc::new(VacuumExtension)];
/// let statements = parse_sql_with("VACUUM events", &extensions).unwrap();
/// assert_eq!(statements[0].to_string(), "VACUUM events");
/// ```
pub trait ParserExtension: fmt::Debug + Send + Sync {
    /// Reads a token at the start of `rest`, which is never empty and never
    /// starts with whitespace or a comment. Use this to add operators.
    fn lex_token(&self, _rest: &str) -> Option<LexResult> {
        None
    }

    /// Parses a statement.
    fn parse_statement(&self, _parser: &mut Parser<'_>) -> PResult<Option<Statement>> {
        Ok(None)
    }

    /// Parses an expression that starts at the current token, such as a
    /// literal, a keyword expression or a prefix operator.
    fn parse_prefix(&self, _parser: &mut Parser<'_>) -> PResult<Option<Expr>> {
        Ok(None)
    }

    /// The binding power of the infix or postfix operator at the current
    /// token, if this extension parses it. See [`prec`] for the core
    /// operators' binding powers. Must not consume tokens.
    fn infix_precedence(&self, _parser: &Parser<'_>) -> Option<u8> {
        None
    }

    /// Parses the operator for which [`ParserExtension::infix_precedence`]
    /// returned `Some(precedence)`, with `left` as its left operand.
    fn parse_infix(
        &self,
        parser: &mut Parser<'_>,
        _left: Expr,
        _precedence: u8,
    ) -> PResult<Expr> {
        Err(parser.error("extension returned an infix precedence but cannot parse it"))
    }

    /// Parses a relation in a `FROM` clause.
    fn parse_table_factor(
        &self,
        _parser: &mut Parser<'_>,
    ) -> PResult<Option<TableFactor>> {
        Ok(None)
    }
}

/// Parses SQL text containing statements separated by semicolons.
pub fn parse_sql(sql: &str) -> PResult<Vec<Statement>> {
    parse_sql_with(sql, &[])
}

/// Like [`parse_sql`], with extensions consulted in order before the core
/// grammar.
pub fn parse_sql_with(
    sql: &str,
    extensions: &[Arc<dyn ParserExtension>],
) -> PResult<Vec<Statement>> {
    let run = || {
        let mut parser = Parser::new_with(sql, extensions)?;
        parser.parse_statements()
    };
    run().map_err(|e| e.with_location(sql))
}

/// Parses exactly one statement, with an optional trailing semicolon.
pub fn parse_statement(sql: &str) -> PResult<Statement> {
    let run = || {
        let mut parser = Parser::new(sql)?;
        let statement = parser.parse_statement()?;
        parser.eat_op(";");
        parser.expect_eof()?;
        Ok(statement)
    };
    run().map_err(|e: ParseError| e.with_location(sql))
}

/// Parses a single expression.
pub fn parse_expr(sql: &str) -> PResult<Expr> {
    let run = || {
        let mut parser = Parser::new(sql)?;
        let expr = parser.parse_expr()?;
        parser.expect_eof()?;
        Ok(expr)
    };
    run().map_err(|e: ParseError| e.with_location(sql))
}

/// Parses a single query.
pub fn parse_query(sql: &str) -> PResult<Query> {
    let run = || {
        let mut parser = Parser::new(sql)?;
        let query = parser.parse_query()?;
        parser.eat_op(";");
        parser.expect_eof()?;
        Ok(query)
    };
    run().map_err(|e: ParseError| e.with_location(sql))
}

/// The token cursor, and the grammar as methods.
pub struct Parser<'a> {
    source: &'a str,
    tokens: Vec<Token<'a>>,
    pos: usize,
    pub(crate) depth: usize,
    pub(crate) max_depth: usize,
    /// The height of the tallest tree built so far at the current nesting
    /// level. See [`Parser::nested`].
    pub(crate) height: usize,
    pub(crate) max_tree_height: usize,
    extensions: Vec<Arc<dyn ParserExtension>>,
    /// The positions of the tokens read as `?` parameters, so that
    /// rewinding also takes back their numbers.
    positional_parameters: Vec<usize>,
}

impl<'a> Parser<'a> {
    pub fn new(sql: &'a str) -> PResult<Self> {
        Self::new_with(sql, &[])
    }

    pub fn new_with(
        sql: &'a str,
        extensions: &[Arc<dyn ParserExtension>],
    ) -> PResult<Self> {
        Ok(Self {
            source: sql,
            tokens: lexer::tokenize_with(sql, extensions)?,
            pos: 0,
            depth: 0,
            max_depth: DEFAULT_MAX_DEPTH,
            height: 0,
            max_tree_height: DEFAULT_MAX_TREE_HEIGHT,
            extensions: extensions.to_vec(),
            positional_parameters: vec![],
        })
    }

    /// Sets how deeply expressions and queries may nest before parsing
    /// fails. Each level uses stack, so only raise this on a larger stack.
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Sets the tallest tree the parser will build; see
    /// [`DEFAULT_MAX_TREE_HEIGHT`]. Only raise this where every thread that
    /// drops, clones, compares, prints or plans the tree has a larger stack.
    pub fn with_max_tree_height(mut self, max_tree_height: usize) -> Self {
        self.max_tree_height = max_tree_height;
        self
    }

    /// Records a tree of `height`, failing if that is too tall.
    pub(crate) fn built(&mut self, height: usize) -> PResult<()> {
        if height > self.max_tree_height {
            return Err(self.error("SQL is nested too deeply"));
        }
        self.height = self.height.max(height);
        Ok(())
    }

    /// The SQL text being parsed.
    pub fn source(&self) -> &'a str {
        self.source
    }

    /// Parses statements separated by semicolons, up to the end of input.
    pub fn parse_statements(&mut self) -> PResult<Vec<Statement>> {
        let mut statements = vec![];
        loop {
            while self.eat_op(";") {}
            if self.at_eof() {
                return Ok(statements);
            }
            statements.push(self.parse_statement()?);
            if !self.at_op(";") && !self.at_eof() {
                return Err(self.expected("end of statement"));
            }
        }
    }

    // -----------------------------------------------------------------------
    // Extension hooks
    // -----------------------------------------------------------------------

    /// Runs `hook` for each extension until one returns `Some`, rewinding
    /// after each `None`.
    pub(crate) fn try_extensions<T>(
        &mut self,
        hook: impl Fn(&dyn ParserExtension, &mut Self) -> PResult<Option<T>>,
    ) -> PResult<Option<T>> {
        if self.extensions.is_empty() {
            return Ok(None);
        }
        for i in 0..self.extensions.len() {
            let extension = Arc::clone(&self.extensions[i]);
            let start = self.pos;
            if let Some(result) = hook(extension.as_ref(), self)? {
                return Ok(Some(result));
            }
            self.rewind(start);
        }
        Ok(None)
    }

    // -----------------------------------------------------------------------
    // Token cursor
    // -----------------------------------------------------------------------

    pub fn peek(&self) -> Token<'a> {
        self.tokens[self.pos]
    }

    /// The token `n` places after the current one, or the final `Eof`.
    pub fn peek_nth(&self, n: usize) -> Token<'a> {
        self.tokens[(self.pos + n).min(self.tokens.len() - 1)]
    }

    /// Consumes and returns the current token. Never moves past `Eof`.
    pub fn advance(&mut self) -> Token<'a> {
        let token = self.peek();
        if token.kind != TokenKind::Eof {
            self.pos += 1;
        }
        token
    }

    /// The current position, for [`Parser::rewind`].
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Moves back to a position from [`Parser::position`].
    pub fn rewind(&mut self, position: usize) {
        self.pos = position;
        while self
            .positional_parameters
            .last()
            .is_some_and(|parameter| *parameter >= position)
        {
            self.positional_parameters.pop();
        }
    }

    /// The end of the most recently consumed token.
    pub fn prev_end(&self) -> u32 {
        if self.pos == 0 {
            0
        } else {
            self.tokens[self.pos - 1].span.end
        }
    }

    pub fn at_eof(&self) -> bool {
        self.peek().kind == TokenKind::Eof
    }

    pub fn expect_eof(&self) -> PResult<()> {
        if self.at_eof() {
            Ok(())
        } else {
            Err(self.expected("end of input"))
        }
    }

    pub fn at_keyword(&self, word: &str) -> bool {
        self.peek().is_word(word)
    }

    /// True if the next tokens are the unquoted words `words`.
    pub fn at_keywords(&self, words: &[&str]) -> bool {
        words
            .iter()
            .enumerate()
            .all(|(i, word)| self.peek_nth(i).is_word(word))
    }

    pub fn at_any_keyword(&self, words: &[&str]) -> bool {
        words.iter().any(|word| self.at_keyword(word))
    }

    pub fn eat_keyword(&mut self, word: &str) -> bool {
        if self.at_keyword(word) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    /// Consumes `words` if all of them come next.
    pub fn eat_keywords(&mut self, words: &[&str]) -> bool {
        if self.at_keywords(words) {
            self.pos += words.len();
            true
        } else {
            false
        }
    }

    pub fn expect_keyword(&mut self, word: &str) -> PResult<()> {
        if self.eat_keyword(word) {
            Ok(())
        } else {
            Err(self.expected(word))
        }
    }

    pub fn expect_keywords(&mut self, words: &[&str]) -> PResult<()> {
        for word in words {
            self.expect_keyword(word)?;
        }
        Ok(())
    }

    pub fn at_op(&self, op: &str) -> bool {
        self.peek().is_op(op)
    }

    pub fn eat_op(&mut self, op: &str) -> bool {
        if self.at_op(op) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    pub fn expect_op(&mut self, op: &str) -> PResult<()> {
        if self.eat_op(op) {
            Ok(())
        } else {
            Err(self.expected(&format!("'{op}'")))
        }
    }

    /// True if the token `n` places ahead starts where the previous one
    /// ends, as the second `>` of `>>` does.
    pub fn is_adjacent(&self, n: usize) -> bool {
        n > 0 && self.peek_nth(n).span.start == self.peek_nth(n - 1).span.end
    }

    // -----------------------------------------------------------------------
    // Errors
    // -----------------------------------------------------------------------

    /// An error at the current token.
    pub fn error(&self, message: impl Into<String>) -> ParseError {
        ParseError::new(message, self.peek().span)
    }

    /// An error saying `what` was expected at the current token.
    pub fn expected(&self, what: &str) -> ParseError {
        let token = self.peek();
        let found = match token.kind {
            TokenKind::Eof => "end of input".to_string(),
            _ => format!("'{}'", token.text),
        };
        self.error(format!("Expected {what}, found {found}"))
    }

    /// Runs `rule` one nesting level deeper, failing if that is too deep.
    ///
    /// This also measures the tree that `rule` builds, as one level on top
    /// of the tallest tree parsed inside it.
    pub fn nested<T>(
        &mut self,
        rule: impl FnOnce(&mut Self) -> PResult<T>,
    ) -> PResult<T> {
        if self.depth >= self.max_depth {
            return Err(self.error("SQL is nested too deeply"));
        }
        self.depth += 1;
        let siblings = std::mem::take(&mut self.height);
        let result = rule(self);
        let height = std::mem::replace(&mut self.height, siblings);
        self.depth -= 1;
        let result = result?;
        self.built(height + 1)?;
        Ok(result)
    }

    // -----------------------------------------------------------------------
    // Shared small rules
    // -----------------------------------------------------------------------

    /// Parses `item` repeatedly, separated by commas.
    pub fn parse_comma_separated<T>(
        &mut self,
        mut item: impl FnMut(&mut Self) -> PResult<T>,
    ) -> PResult<Vec<T>> {
        let mut items = vec![item(self)?];
        while self.eat_op(",") {
            items.push(item(self)?);
        }
        Ok(items)
    }

    /// Parses `( item, ... )`.
    pub fn parse_parenthesized<T>(
        &mut self,
        item: impl FnMut(&mut Self) -> PResult<T>,
    ) -> PResult<Vec<T>> {
        self.expect_op("(")?;
        let items = self.parse_comma_separated(item)?;
        self.expect_op(")")?;
        Ok(items)
    }

    /// Parses an identifier: a word or a backtick-quoted name.
    pub fn parse_ident(&mut self) -> PResult<Ident> {
        let token = self.peek();
        match token.kind {
            TokenKind::Word => {
                self.pos += 1;
                Ok(Ident {
                    value: token.text.to_string(),
                    quoted: false,
                    span: token.span,
                })
            }
            TokenKind::QuotedIdent => {
                self.pos += 1;
                Ok(Ident {
                    value: lexer::quoted_ident_value(token.text),
                    quoted: true,
                    span: token.span,
                })
            }
            _ => Err(self.expected("an identifier")),
        }
    }

    /// Parses an identifier unless it is a word reserved at this point.
    pub fn parse_non_reserved_ident(&mut self) -> PResult<Ident> {
        if self.peek().kind == TokenKind::Word && is_reserved(self.peek().text) {
            return Err(self.expected("an identifier"));
        }
        self.parse_ident()
    }

    /// Parses a dotted name such as `catalog.schema.table`.
    pub fn parse_object_name(&mut self) -> PResult<ObjectName> {
        let mut parts = vec![self.parse_ident()?];
        while self.at_op(".") && self.peek_nth(1).is_name() {
            self.pos += 1;
            parts.push(self.parse_ident()?);
        }
        Ok(ObjectName(parts))
    }

    /// Parses exactly one string literal, without joining the ones after it.
    /// Spark takes a property key this way, so `OPTIONS ('path' '/tmp/x')` is
    /// the key `path` with a value, not the key `path/tmp/x`.
    pub fn parse_single_string(&mut self) -> PResult<String> {
        if self.peek().kind != TokenKind::String {
            return Err(self.expected("a string literal"));
        }
        Ok(lexer::string_value(self.advance().text))
    }

    /// Parses a string literal, joining adjacent ones.
    pub fn parse_string(&mut self) -> PResult<String> {
        if self.peek().kind != TokenKind::String {
            return Err(self.expected("a string literal"));
        }
        let mut value = lexer::string_value(self.advance().text);
        while self.peek().kind == TokenKind::String {
            // `'it''s'` is one string with a quote in it, unless it is raw.
            // With a space between them, `'a' 'b'` is two strings.
            let quote = self.tokens[self.pos - 1].text.chars().next();
            if self.peek().span.start == self.prev_end()
                && let Some(quote @ ('\'' | '"')) = quote
                && self.peek().text.starts_with(quote)
            {
                value.push(quote);
            }
            value.push_str(&lexer::string_value(self.advance().text));
        }
        Ok(value)
    }

    /// Parses an unsigned integer literal.
    pub fn parse_u64(&mut self) -> PResult<u64> {
        let token = self.peek();
        if token.kind == TokenKind::Number
            && let Ok(value) = token.text.parse::<u64>()
        {
            self.pos += 1;
            return Ok(value);
        }
        Err(self.expected("an integer"))
    }

    /// Reads the current token as a `?` parameter and returns its index.
    pub(crate) fn next_positional_parameter(&mut self) -> usize {
        self.positional_parameters.push(self.pos);
        self.advance();
        self.positional_parameters.len() - 1
    }
}

/// Lexes a token as the core does; for extensions that wrap the core lexer.
pub fn lex_core(rest: &str) -> LexResult {
    lexer::lex_core(rest)
}

/// A lexeme for an operator of `len` bytes, for [`ParserExtension::lex_token`].
pub fn op_lexeme(len: usize) -> Option<LexResult> {
    Some(Ok(Lexeme {
        kind: TokenKind::Op,
        len,
    }))
}

/// Words that cannot be used as an identifier where an identifier is
/// optional, such as an alias without `AS`. Spark's default (non-ANSI) mode
/// reserves few words, but these end a clause and so cannot be aliases.
pub fn is_reserved(word: &str) -> bool {
    const RESERVED: &[&str] = &[
        "ALL",
        "AND",
        "ANTI",
        "AS",
        "BETWEEN",
        "BY",
        "CASE",
        "CLUSTER",
        "CROSS",
        "DISTRIBUTE",
        "ELSE",
        "END",
        "EXCEPT",
        "FETCH",
        "FOR",
        "FROM",
        "FULL",
        "GROUP",
        "HAVING",
        "IN",
        "INNER",
        "INSERT",
        "INTERSECT",
        "INTO",
        "IS",
        "JOIN",
        "LATERAL",
        "LEFT",
        "LIKE",
        "ILIKE",
        "LIMIT",
        "MINUS",
        "NATURAL",
        "NOT",
        "OFFSET",
        "ON",
        "OR",
        "ORDER",
        "PIVOT",
        "QUALIFY",
        "RIGHT",
        "RLIKE",
        "REGEXP",
        "SELECT",
        "SEMI",
        "SORT",
        "TABLESAMPLE",
        "THEN",
        "UNION",
        "UNPIVOT",
        "USING",
        "WHEN",
        "WHERE",
        "WINDOW",
        "WITH",
    ];
    RESERVED.iter().any(|r| r.eq_ignore_ascii_case(word))
}
