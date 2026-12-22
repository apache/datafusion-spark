// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Queries, following Spark's `query`, `queryTerm`, `querySpecification`,
//! `relation` and `queryOrganization` rules.

use super::{PResult, ParseError, Parser, is_reserved};
use crate::ast::{
    Cte, Expr, GroupBy, GroupByItem, GroupByModifier, GroupingSetsElement, Hint, Ident,
    Join, JoinConstraint, JoinKind, LateralView, Limit, NamedWindow, PipeOperator, Pivot,
    Query, Select, SelectItem, SetExpr, SetOperator, SetQuantifier, SortKind, TableAlias,
    TableFactor, TableSample, TableWithJoins, TimeTravel, Unpivot, Values, Wildcard,
    With,
};
use crate::lexer::TokenKind;

impl Parser<'_> {
    /// Parses a query: `[WITH ...] body [ORDER BY ...] [LIMIT ...] [|> ...]`.
    pub fn parse_query(&mut self) -> PResult<Query> {
        self.nested(Parser::parse_query_inner)
    }

    fn parse_query_inner(&mut self) -> PResult<Query> {
        let with = if self.at_keyword("WITH") {
            Some(self.parse_with()?)
        } else {
            None
        };
        let body = self.parse_set_expr(0)?;
        let mut query = Query::new(body);
        query.with = with;
        self.parse_query_organization(&mut query)?;
        while self.eat_op("|>") {
            let operator = self.parse_pipe_operator()?;
            query.pipe_operators.push(operator);
        }
        Ok(query)
    }

    fn parse_with(&mut self) -> PResult<With> {
        self.expect_keyword("WITH")?;
        let recursive = self.eat_keyword("RECURSIVE");
        let ctes = self.parse_comma_separated(Parser::parse_cte)?;
        Ok(With { recursive, ctes })
    }

    /// Parses `name [(columns)] AS (query)`.
    pub fn parse_cte(&mut self) -> PResult<Cte> {
        let name = self.parse_ident()?;
        let columns = if self.at_op("(") {
            self.parse_parenthesized(Parser::parse_ident)?
        } else {
            vec![]
        };
        self.eat_keyword("AS");
        self.expect_op("(")?;
        let query = self.parse_query()?;
        self.expect_op(")")?;
        Ok(Cte {
            name,
            columns,
            query: Box::new(query),
        })
    }

    /// Parses `ORDER BY`, `CLUSTER BY`, `DISTRIBUTE BY`, `SORT BY`, `WINDOW`,
    /// `LIMIT` and `OFFSET`, in that order.
    fn parse_query_organization(&mut self, query: &mut Query) -> PResult<()> {
        if self.eat_keywords(&["ORDER", "BY"]) {
            query.order_by = self.parse_comma_separated(Parser::parse_order_by_expr)?;
        }
        if self.eat_keywords(&["CLUSTER", "BY"]) {
            query.distribute_by = self.parse_comma_separated(Parser::parse_expr)?;
            query.cluster_by = true;
        } else if self.eat_keywords(&["DISTRIBUTE", "BY"]) {
            query.distribute_by = self.parse_comma_separated(Parser::parse_expr)?;
        }
        if self.at_keywords(&["SORT", "BY"]) {
            if !query.order_by.is_empty() {
                return Err(self.error("ORDER BY and SORT BY cannot be used together"));
            }
            self.advance();
            self.advance();
            query.order_by = self.parse_comma_separated(Parser::parse_order_by_expr)?;
            query.sort_kind = SortKind::SortBy;
        }
        if self.at_keyword("WINDOW") {
            query.windows = self.parse_window_clause()?;
        }
        if self.eat_keyword("LIMIT") {
            query.limit = Some(self.parse_limit()?);
        }
        if self.eat_keyword("OFFSET") {
            query.offset = Some(self.parse_expr()?);
        }
        Ok(())
    }

    fn parse_limit(&mut self) -> PResult<Limit> {
        if self.eat_keyword("ALL") {
            Ok(Limit::All)
        } else {
            Ok(Limit::Expr(self.parse_expr()?))
        }
    }

    fn parse_window_clause(&mut self) -> PResult<Vec<NamedWindow>> {
        self.expect_keyword("WINDOW")?;
        self.parse_comma_separated(|p| {
            let name = p.parse_ident()?;
            p.expect_keyword("AS")?;
            let spec = p.parse_window_spec()?;
            Ok(NamedWindow { name, spec })
        })
    }

    /// Parses query terms joined by set operators. `INTERSECT` binds more
    /// tightly than `UNION` and `EXCEPT`.
    pub fn parse_set_expr(&mut self, min_bp: u8) -> PResult<SetExpr> {
        let mut left = self.parse_query_primary()?;
        loop {
            let (op, bp) = if self.at_keyword("UNION") {
                (SetOperator::Union, 1)
            } else if self.at_keyword("EXCEPT") || self.at_keyword("MINUS") {
                (SetOperator::Except, 1)
            } else if self.at_keyword("INTERSECT") {
                (SetOperator::Intersect, 2)
            } else {
                break;
            };
            if bp <= min_bp {
                break;
            }
            self.advance();
            let quantifier = self.parse_set_quantifier();
            let right = self.parse_set_expr(bp)?;
            self.built(self.height + 1)?;
            left = SetExpr::SetOperation {
                op,
                quantifier,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_set_quantifier(&mut self) -> SetQuantifier {
        if self.eat_keyword("ALL") {
            SetQuantifier::All
        } else if self.eat_keyword("DISTINCT") {
            SetQuantifier::Distinct
        } else {
            SetQuantifier::None
        }
    }

    fn parse_query_primary(&mut self) -> PResult<SetExpr> {
        if self.at_keyword("SELECT") {
            return Ok(SetExpr::Select(Box::new(self.parse_select()?)));
        }
        if self.at_keyword("FROM") {
            return Ok(SetExpr::Select(Box::new(self.parse_from_first_select()?)));
        }
        if self.at_keyword("VALUES") {
            return Ok(SetExpr::Values(self.parse_values()?));
        }
        if self.at_keyword("TABLE") && self.peek_nth(1).is_name() {
            self.advance();
            return Ok(SetExpr::Table(self.parse_object_name()?));
        }
        if self.eat_op("(") {
            let query = self.parse_query()?;
            self.expect_op(")")?;
            return Ok(SetExpr::Query(Box::new(query)));
        }
        Err(self.expected("SELECT, VALUES, FROM, TABLE or '('"))
    }

    /// Parses `VALUES row, ... [alias]`. A row is a parenthesized list or a
    /// single expression.
    pub fn parse_values(&mut self) -> PResult<Values> {
        self.expect_keyword("VALUES")?;
        let rows = self.parse_comma_separated(|p| {
            Ok(match p.parse_expr()? {
                Expr::Row(items) if items.iter().all(|(_, alias)| alias.is_none()) => {
                    items.into_iter().map(|(expr, _)| expr).collect()
                }
                Expr::Nested(expr) => vec![*expr],
                expr => vec![expr],
            })
        })?;
        let alias = self.parse_table_alias()?;
        Ok(Values { rows, alias })
    }

    /// Parses `SELECT ...` up to the query organization clauses.
    pub fn parse_select(&mut self) -> PResult<Select> {
        self.expect_keyword("SELECT")?;
        let mut select = Select::new(vec![]);
        while self.peek().kind == TokenKind::Hint {
            let hint = self.advance();
            // A hint is parsed by a parser of its own, which has to stay
            // within what is left of this one's limits, or nesting hints
            // inside subqueries would reset them.
            let depth = self.max_depth.saturating_sub(self.depth);
            let tree_height = self.max_tree_height.saturating_sub(self.height);
            let (hints, height) =
                parse_hints(hint.text, hint.span.start, depth, tree_height)?;
            self.built(height + 1)?;
            select.hints.extend(hints);
        }
        select.distinct = self.parse_select_quantifier();
        select.projection = self.parse_projection()?;
        if self.eat_keyword("FROM") {
            select.from = self.parse_from_list()?;
        }
        self.parse_select_tail(&mut select)?;
        Ok(select)
    }

    /// Parses `FROM relations [SELECT ...]`, as Spark allows.
    fn parse_from_first_select(&mut self) -> PResult<Select> {
        self.expect_keyword("FROM")?;
        let from = self.parse_from_list()?;
        let mut select = if self.at_keyword("SELECT") {
            self.parse_select()?
        } else {
            let mut select = Select::new(vec![]);
            self.parse_select_tail(&mut select)?;
            select
        };
        if !select.from.is_empty() {
            return Err(self.error("A FROM-first query cannot have a second FROM clause"));
        }
        select.from = from;
        select.from_first = true;
        Ok(select)
    }

    /// `ALL` or `DISTINCT` after `SELECT`, unless it is a column named
    /// `all` or `distinct`.
    fn parse_select_quantifier(&mut self) -> bool {
        let next = self.peek_nth(1);
        let ends_item =
            next.is_op(",") || next.is_word("FROM") || next.kind == TokenKind::Eof;
        if self.at_keyword("DISTINCT") && !ends_item {
            self.advance();
            return true;
        }
        if self.at_keyword("ALL") && !ends_item {
            self.advance();
        }
        false
    }

    /// Parses `[LATERAL VIEW ...] [WHERE] [GROUP BY] [HAVING] [WINDOW]
    /// [QUALIFY]`.
    fn parse_select_tail(&mut self, select: &mut Select) -> PResult<()> {
        while self.at_keywords(&["LATERAL", "VIEW"]) {
            select.lateral_views.push(self.parse_lateral_view()?);
        }
        if self.eat_keyword("WHERE") {
            select.selection = Some(self.parse_expr()?);
        }
        if self.eat_keywords(&["GROUP", "BY"]) {
            select.group_by = Some(self.parse_group_by()?);
        }
        if self.eat_keyword("HAVING") {
            select.having = Some(self.parse_expr()?);
        }
        if self.at_keyword("WINDOW") {
            select.windows = self.parse_window_clause()?;
        }
        if self.eat_keyword("QUALIFY") {
            select.qualify = Some(self.parse_expr()?);
        }
        Ok(())
    }

    pub fn parse_projection(&mut self) -> PResult<Vec<SelectItem>> {
        self.parse_comma_separated(Parser::parse_select_item)
    }

    /// Parses a select item: `*`, `t.*`, either with `EXCEPT (...)`, or an
    /// expression with an optional alias.
    pub fn parse_select_item(&mut self) -> PResult<SelectItem> {
        let qualifier = if self.eat_op("*") {
            Some(None)
        } else {
            self.parse_qualified_wildcard()?.map(Some)
        };
        if let Some(qualifier) = qualifier {
            let except = if self.at_keyword("EXCEPT")
                && self.peek_nth(1).is_op("(")
                && !self.at_query_start_at(1)
            {
                self.advance();
                self.parse_parenthesized(Parser::parse_object_name)?
            } else {
                vec![]
            };
            return Ok(SelectItem::Wildcard(Wildcard { qualifier, except }));
        }
        let expr = self.parse_expr()?;
        if self.eat_keyword("AS") {
            if self.at_op("(") {
                let aliases = self.parse_parenthesized(Parser::parse_ident)?;
                return Ok(SelectItem::MultiAlias { expr, aliases });
            }
            let alias = self.parse_ident()?;
            return Ok(SelectItem::Expr {
                expr,
                alias: Some(alias),
            });
        }
        let alias = self.parse_optional_alias()?;
        Ok(SelectItem::Expr { expr, alias })
    }

    /// An alias written without `AS`: an identifier that is not reserved.
    fn parse_optional_alias(&mut self) -> PResult<Option<Ident>> {
        let token = self.peek();
        let usable = match token.kind {
            TokenKind::QuotedIdent => true,
            TokenKind::Word => !is_reserved(token.text),
            _ => false,
        };
        if usable {
            Ok(Some(self.parse_ident()?))
        } else {
            Ok(None)
        }
    }

    /// Parses `LATERAL VIEW [OUTER] f(args) table [AS] col, ...`.
    fn parse_lateral_view(&mut self) -> PResult<LateralView> {
        self.expect_keywords(&["LATERAL", "VIEW"])?;
        let outer = self.eat_keyword("OUTER");
        let name = self.parse_object_name()?;
        let function = self.parse_function_call(name)?;
        let table_alias = if self.at_keyword("AS") {
            None
        } else {
            self.parse_optional_alias()?
        };
        let mut column_aliases = vec![];
        if self.eat_keyword("AS") {
            column_aliases = self.parse_comma_separated(Parser::parse_ident)?;
        } else if self.peek().is_name() && !is_reserved(self.peek().text) {
            column_aliases =
                self.parse_comma_separated(Parser::parse_non_reserved_ident)?;
        }
        Ok(LateralView {
            outer,
            function,
            table_alias,
            column_aliases,
        })
    }

    fn parse_group_by(&mut self) -> PResult<GroupBy> {
        if self.at_keyword("ALL") && self.at_clause_end(1) {
            self.advance();
            return Ok(GroupBy::All);
        }
        let mut items = self.parse_comma_separated(Parser::parse_group_by_item)?;
        if self.at_keywords(&["GROUPING", "SETS"]) {
            // The legacy `GROUP BY a, b GROUPING SETS (...)`: the sets alone
            // decide the grouping.
            items = vec![self.parse_group_by_item()?];
        }
        let modifier = if self.eat_keywords(&["WITH", "ROLLUP"]) {
            Some(GroupByModifier::Rollup)
        } else if self.eat_keywords(&["WITH", "CUBE"]) {
            Some(GroupByModifier::Cube)
        } else {
            None
        };
        Ok(GroupBy::Items { items, modifier })
    }

    /// True if the token `n` ahead ends a clause.
    fn at_clause_end(&self, n: usize) -> bool {
        let token = self.peek_nth(n);
        match token.kind {
            TokenKind::Eof => true,
            TokenKind::Op => matches!(token.text, ";" | ")" | "|>"),
            TokenKind::Word => is_reserved(token.text),
            _ => false,
        }
    }

    pub fn parse_group_by_item(&mut self) -> PResult<GroupByItem> {
        if self.at_keyword("ROLLUP") && self.peek_nth(1).is_op("(") {
            self.advance();
            let sets = self.parse_parenthesized(Parser::parse_grouping_set)?;
            return Ok(GroupByItem::Rollup(sets));
        }
        if self.at_keyword("CUBE") && self.peek_nth(1).is_op("(") {
            self.advance();
            let sets = self.parse_parenthesized(Parser::parse_grouping_set)?;
            return Ok(GroupByItem::Cube(sets));
        }
        if self.at_keywords(&["GROUPING", "SETS"]) {
            self.advance();
            self.advance();
            let elements = self.parse_parenthesized(|p| {
                if p.at_any_keyword(&["ROLLUP", "CUBE"]) && p.peek_nth(1).is_op("(")
                    || p.at_keywords(&["GROUPING", "SETS"])
                {
                    Ok(GroupingSetsElement::Nested(
                        p.nested(Parser::parse_group_by_item)?,
                    ))
                } else {
                    Ok(GroupingSetsElement::Set(p.parse_grouping_set()?))
                }
            })?;
            return Ok(GroupByItem::GroupingSets(elements));
        }
        Ok(GroupByItem::Expr(self.parse_expr()?))
    }

    /// Parses `(a, b)`, `()` or `a` as a set of grouping expressions.
    fn parse_grouping_set(&mut self) -> PResult<Vec<Expr>> {
        if !self.eat_op("(") {
            return Ok(vec![self.parse_expr()?]);
        }
        if self.eat_op(")") {
            return Ok(vec![]);
        }
        let first = self.parse_parenthesized_items()?;
        if !self.at_op(",") && !self.at_op(")") {
            // An expression that starts with a parenthesis, like
            // `(a + b) * 2`. Parsing it again from the start would double the
            // work at each level of nested queries.
            return Ok(vec![self.parse_operators(first, 0)?]);
        }
        Ok(match first {
            Expr::Nested(expr) => vec![*expr],
            Expr::Row(items) if items.iter().all(|(_, alias)| alias.is_none()) => {
                items.into_iter().map(|(expr, _)| expr).collect()
            }
            row => vec![row],
        })
    }

    /// Parses relations separated by commas.
    pub fn parse_from_list(&mut self) -> PResult<Vec<TableWithJoins>> {
        self.parse_comma_separated(Parser::parse_table_with_joins)
    }

    /// Parses a relation followed by joins.
    pub fn parse_table_with_joins(&mut self) -> PResult<TableWithJoins> {
        let relation = self.parse_table_factor()?;
        let mut joins = vec![];
        while let Some(join) = self.parse_join()? {
            joins.push(join);
        }
        Ok(TableWithJoins { relation, joins })
    }

    fn parse_join(&mut self) -> PResult<Option<Join>> {
        let natural = self.eat_keyword("NATURAL");
        let kind = if self.eat_keyword("JOIN") || self.eat_keywords(&["INNER", "JOIN"]) {
            Some(JoinKind::Inner)
        } else if self.eat_keywords(&["CROSS", "JOIN"]) {
            Some(JoinKind::Cross)
        } else if self.eat_keyword("LEFT") {
            let kind = if self.eat_keyword("SEMI") {
                JoinKind::LeftSemi
            } else if self.eat_keyword("ANTI") {
                JoinKind::LeftAnti
            } else {
                self.eat_keyword("OUTER");
                JoinKind::LeftOuter
            };
            self.expect_keyword("JOIN")?;
            Some(kind)
        } else if self.eat_keyword("RIGHT") {
            self.eat_keyword("OUTER");
            self.expect_keyword("JOIN")?;
            Some(JoinKind::RightOuter)
        } else if self.eat_keyword("FULL") {
            self.eat_keyword("OUTER");
            self.expect_keyword("JOIN")?;
            Some(JoinKind::FullOuter)
        } else if self.eat_keywords(&["SEMI", "JOIN"]) {
            Some(JoinKind::LeftSemi)
        } else if self.eat_keywords(&["ANTI", "JOIN"]) {
            Some(JoinKind::LeftAnti)
        } else {
            None
        };
        let Some(kind) = kind else {
            if natural {
                return Err(self.expected("JOIN"));
            }
            return Ok(None);
        };
        let relation = self.parse_table_factor()?;
        let constraint = if natural {
            JoinConstraint::Natural
        } else if self.eat_keyword("ON") {
            JoinConstraint::On(self.parse_expr()?)
        } else if self.eat_keyword("USING") {
            JoinConstraint::Using(self.parse_parenthesized(Parser::parse_ident)?)
        } else {
            JoinConstraint::None
        };
        Ok(Some(Join {
            relation,
            kind,
            constraint,
        }))
    }

    /// Parses a relation in a `FROM` clause, with any `PIVOT` or `UNPIVOT`.
    pub fn parse_table_factor(&mut self) -> PResult<TableFactor> {
        self.nested(|p| {
            let mut factor = match p.try_extensions(|ext, p| ext.parse_table_factor(p))? {
                Some(factor) => factor,
                None => p.parse_core_table_factor()?,
            };
            loop {
                factor = if p.at_keyword("PIVOT") && p.peek_nth(1).is_op("(") {
                    TableFactor::Pivot(Box::new(p.parse_pivot(factor)?))
                } else if p.at_keyword("UNPIVOT") {
                    TableFactor::Unpivot(Box::new(p.parse_unpivot(factor)?))
                } else {
                    return Ok(factor);
                };
                p.built(p.height + 1)?;
            }
        })
    }

    fn parse_core_table_factor(&mut self) -> PResult<TableFactor> {
        let lateral = self.eat_keyword("LATERAL");
        if self.at_op("(") {
            if self.at_query_start_at(1) {
                self.advance();
                let subquery = self.parse_query()?;
                self.expect_op(")")?;
                let alias = self.parse_table_alias()?;
                return Ok(TableFactor::Derived {
                    lateral,
                    subquery: Box::new(subquery),
                    alias,
                });
            }
            if lateral {
                return Err(self.expected("a subquery after LATERAL"));
            }
            self.advance();
            let table = self.parse_table_with_joins()?;
            self.expect_op(")")?;
            let alias = self.parse_table_alias()?;
            return Ok(TableFactor::NestedJoin {
                table: Box::new(table),
                alias,
            });
        }
        if !lateral && self.at_keyword("VALUES") {
            return Ok(TableFactor::Values(self.parse_values()?));
        }
        let name = self.parse_object_name()?;
        if self.at_op("(") {
            self.advance();
            let args = if self.at_op(")") {
                vec![]
            } else {
                self.parse_comma_separated(Parser::parse_function_arg)?
            };
            self.expect_op(")")?;
            let alias = self.parse_table_alias()?;
            return Ok(TableFactor::Function {
                lateral,
                name,
                args,
                alias,
            });
        }
        if lateral {
            return Err(self.expected("a subquery or function after LATERAL"));
        }
        let time_travel = self.parse_time_travel()?;
        let sample = self.parse_table_sample()?;
        let alias = self.parse_table_alias()?;
        Ok(TableFactor::Table {
            name,
            time_travel,
            sample,
            alias,
        })
    }

    fn parse_time_travel(&mut self) -> PResult<Option<TimeTravel>> {
        let start = self.position();
        self.eat_keyword("FOR");
        if (self.at_keyword("VERSION") || self.at_keyword("SYSTEM_VERSION"))
            && self.peek_nth(1).is_word("AS")
            && self.peek_nth(2).is_word("OF")
        {
            self.advance();
            self.advance();
            self.advance();
            let version = self.parse_expr()?;
            return Ok(Some(TimeTravel::Version(version)));
        }
        if (self.at_keyword("TIMESTAMP") || self.at_keyword("SYSTEM_TIME"))
            && self.peek_nth(1).is_word("AS")
            && self.peek_nth(2).is_word("OF")
        {
            self.advance();
            self.advance();
            self.advance();
            let timestamp = self.parse_expr()?;
            return Ok(Some(TimeTravel::Timestamp(timestamp)));
        }
        self.rewind(start);
        Ok(None)
    }

    fn parse_table_sample(&mut self) -> PResult<Option<TableSample>> {
        if !self.eat_keyword("TABLESAMPLE") {
            return Ok(None);
        }
        self.expect_op("(")?;
        let sample = if self.eat_keyword("BUCKET") {
            let numerator = self.parse_u64()?;
            self.expect_keywords(&["OUT", "OF"])?;
            let denominator = self.parse_u64()?;
            TableSample::Bucket {
                numerator,
                denominator,
            }
        } else {
            let amount = self.parse_expr_bp(super::prec::PREDICATE)?;
            if self.eat_keyword("PERCENT") {
                TableSample::Percent(amount)
            } else if self.eat_keyword("ROWS") {
                TableSample::Rows(amount)
            } else {
                return Err(self.expected("PERCENT or ROWS"));
            }
        };
        self.expect_op(")")?;
        Ok(Some(sample))
    }

    /// Parses `[AS] name [(columns)]` or `AS (columns)`, if present.
    pub fn parse_table_alias(&mut self) -> PResult<Option<TableAlias>> {
        let explicit = self.eat_keyword("AS");
        if explicit && self.at_op("(") {
            let columns = self.parse_parenthesized(Parser::parse_ident)?;
            return Ok(Some(TableAlias {
                name: None,
                columns,
            }));
        }
        let name = if explicit {
            self.parse_ident()?
        } else {
            match self.parse_optional_alias()? {
                Some(name) => name,
                None => return Ok(None),
            }
        };
        let columns = if self.at_op("(") {
            self.parse_parenthesized(Parser::parse_ident)?
        } else {
            vec![]
        };
        Ok(Some(TableAlias {
            name: Some(name),
            columns,
        }))
    }

    fn parse_pivot(&mut self, table: TableFactor) -> PResult<Pivot> {
        self.expect_keyword("PIVOT")?;
        self.expect_op("(")?;
        let aggregates = self.parse_comma_separated(Parser::parse_expr_with_alias)?;
        self.expect_keyword("FOR")?;
        let columns = if self.at_op("(") {
            self.parse_parenthesized(Parser::parse_object_name)?
        } else {
            vec![self.parse_object_name()?]
        };
        self.expect_keyword("IN")?;
        let values = self.parse_parenthesized(Parser::parse_expr_with_alias)?;
        self.expect_op(")")?;
        let alias = self.parse_table_alias()?;
        Ok(Pivot {
            table,
            aggregates,
            columns,
            values,
            alias,
        })
    }

    fn parse_unpivot(&mut self, table: TableFactor) -> PResult<Unpivot> {
        self.expect_keyword("UNPIVOT")?;
        let include_nulls = if self.eat_keywords(&["INCLUDE", "NULLS"]) {
            Some(true)
        } else if self.eat_keywords(&["EXCLUDE", "NULLS"]) {
            Some(false)
        } else {
            None
        };
        self.expect_op("(")?;
        let value_columns = if self.at_op("(") {
            self.parse_parenthesized(Parser::parse_ident)?
        } else {
            vec![self.parse_ident()?]
        };
        self.expect_keyword("FOR")?;
        let name_column = self.parse_ident()?;
        self.expect_keyword("IN")?;
        let columns = self.parse_parenthesized(|p| {
            let names = if p.at_op("(") {
                p.parse_parenthesized(Parser::parse_object_name)?
            } else {
                vec![p.parse_object_name()?]
            };
            let alias = if p.eat_keyword("AS") {
                Some(p.parse_ident()?)
            } else {
                p.parse_optional_alias()?
            };
            Ok((names, alias))
        })?;
        self.expect_op(")")?;
        let alias = self.parse_table_alias()?;
        Ok(Unpivot {
            table,
            include_nulls,
            value_columns,
            name_column,
            columns,
            alias,
        })
    }

    /// Parses `expr [[AS] alias]`.
    pub fn parse_expr_with_alias(&mut self) -> PResult<(Expr, Option<Ident>)> {
        let expr = self.parse_expr()?;
        let alias = if self.eat_keyword("AS") {
            Some(self.parse_ident()?)
        } else {
            self.parse_optional_alias()?
        };
        Ok((expr, alias))
    }

    /// Parses the operator after `|>`.
    fn parse_pipe_operator(&mut self) -> PResult<PipeOperator> {
        if self.eat_keyword("SELECT") {
            return Ok(PipeOperator::Select(self.parse_projection()?));
        }
        if self.eat_keyword("EXTEND") {
            return Ok(PipeOperator::Extend(self.parse_projection()?));
        }
        if self.eat_keyword("SET") {
            let assignments = self.parse_comma_separated(|p| {
                let column = p.parse_ident()?;
                p.expect_op("=")?;
                Ok((column, p.parse_expr()?))
            })?;
            return Ok(PipeOperator::Set(assignments));
        }
        if self.eat_keyword("DROP") {
            return Ok(PipeOperator::Drop(
                self.parse_comma_separated(Parser::parse_ident)?,
            ));
        }
        if self.eat_keyword("AS") {
            return Ok(PipeOperator::As(self.parse_ident()?));
        }
        if self.eat_keyword("WHERE") {
            return Ok(PipeOperator::Where(self.parse_expr()?));
        }
        if self.at_keyword("LIMIT") || self.at_keyword("OFFSET") {
            let limit = if self.eat_keyword("LIMIT") {
                Some(self.parse_limit()?)
            } else {
                None
            };
            let offset = if self.eat_keyword("OFFSET") {
                Some(self.parse_expr()?)
            } else {
                None
            };
            return Ok(PipeOperator::Limit { limit, offset });
        }
        if self.eat_keywords(&["ORDER", "BY"]) {
            return Ok(PipeOperator::OrderBy(
                self.parse_comma_separated(Parser::parse_order_by_expr)?,
            ));
        }
        if self.eat_keyword("AGGREGATE") {
            let aggregates = if self.at_keywords(&["GROUP", "BY"]) {
                vec![]
            } else {
                self.parse_projection()?
            };
            let group_by = if self.eat_keywords(&["GROUP", "BY"]) {
                self.parse_projection()?
            } else {
                vec![]
            };
            return Ok(PipeOperator::Aggregate {
                aggregates,
                group_by,
            });
        }
        for (word, op) in [
            ("UNION", SetOperator::Union),
            ("EXCEPT", SetOperator::Except),
            ("MINUS", SetOperator::Except),
            ("INTERSECT", SetOperator::Intersect),
        ] {
            if self.eat_keyword(word) {
                let quantifier = self.parse_set_quantifier();
                let query = self.parse_query_after_pipe_set_op()?;
                return Ok(PipeOperator::SetOperation {
                    op,
                    quantifier,
                    query: Box::new(query),
                });
            }
        }
        if let Some(join) = self.parse_join()? {
            return Ok(PipeOperator::Join(join));
        }
        Err(self.expected("a pipe operator"))
    }

    /// The right side of `|> UNION ...`: a parenthesized query or `TABLE t`.
    fn parse_query_after_pipe_set_op(&mut self) -> PResult<Query> {
        let body = self.parse_query_primary()?;
        Ok(match body {
            SetExpr::Query(query) => *query,
            body => Query::new(body),
        })
    }
}

/// Parses the hints in a `/*+ ... */` token whose text starts at `offset`.
/// The hints are parsed within `max_depth` and `max_tree_height`, and the
/// height of the tallest tree in them is returned along with them.
fn parse_hints(
    text: &str,
    offset: u32,
    max_depth: usize,
    max_tree_height: usize,
) -> PResult<(Vec<Hint>, usize)> {
    let inner = &text[3..text.len() - 2];
    let shift = |mut e: ParseError| {
        e.span.start += offset + 3;
        e.span.end += offset + 3;
        e
    };
    let mut parser = Parser::new(inner)
        .map_err(shift)?
        .with_max_depth(max_depth)
        .with_max_tree_height(max_tree_height);
    let mut hints = vec![];
    while !parser.at_eof() {
        let name = parser.parse_ident().map_err(shift)?;
        let args = if parser.at_op("(") {
            parser
                .parse_parenthesized(Parser::parse_expr)
                .map_err(shift)?
        } else {
            vec![]
        };
        hints.push(Hint { name, args });
        parser.eat_op(",");
    }
    Ok((hints, parser.height))
}
