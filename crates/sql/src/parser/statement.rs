// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Statements other than queries.

use super::{PResult, Parser};
use crate::ast::{
    ColumnDef, CreateTable, CreateView, ExplainMode, Expr, Insert, Literal, ObjectType,
    PartitionSpec, Property, Statement, ViewKind,
};
use crate::lexer::TokenKind;

impl Parser<'_> {
    /// Parses one statement.
    pub fn parse_statement(&mut self) -> PResult<Statement> {
        if let Some(statement) = self.try_extensions(|ext, p| ext.parse_statement(p))? {
            return Ok(statement);
        }
        if self.at_query_start() {
            return Ok(Statement::Query(Box::new(self.parse_query()?)));
        }
        let token = self.peek();
        if token.kind != TokenKind::Word {
            return Err(self.expected("a statement"));
        }
        match token.text.to_ascii_uppercase().as_str() {
            "EXPLAIN" => self.parse_explain(),
            "SET" => self.parse_set(),
            "RESET" => {
                self.advance();
                let key = self.rest_of_statement_text();
                Ok(Statement::ResetConfig { key })
            }
            "USE" => {
                self.advance();
                let _ = self.eat_keyword("NAMESPACE")
                    || self.eat_keyword("DATABASE")
                    || self.eat_keyword("SCHEMA");
                Ok(Statement::Use {
                    name: self.parse_object_name()?,
                })
            }
            "CREATE" => self.parse_create(),
            "INSERT" => self.parse_insert(),
            "DROP" => self.parse_drop(),
            "TRUNCATE" => {
                self.advance();
                self.expect_keyword("TABLE")?;
                let name = self.parse_object_name()?;
                let partition = self.parse_optional_partition_spec()?;
                Ok(Statement::Truncate { name, partition })
            }
            "DESC" | "DESCRIBE" => self.parse_describe(),
            "SHOW" => self.parse_show(),
            "CACHE" => {
                self.advance();
                let lazy = self.eat_keyword("LAZY");
                self.expect_keyword("TABLE")?;
                let name = self.parse_object_name()?;
                let options = if self.eat_keyword("OPTIONS") {
                    self.parse_properties()?
                } else {
                    vec![]
                };
                let has_as = self.eat_keyword("AS");
                let query = if has_as || self.at_query_start() {
                    Some(Box::new(self.parse_query()?))
                } else {
                    None
                };
                Ok(Statement::CacheTable {
                    lazy,
                    name,
                    options,
                    query,
                })
            }
            "UNCACHE" => {
                self.advance();
                self.expect_keyword("TABLE")?;
                let if_exists = self.eat_keywords(&["IF", "EXISTS"]);
                Ok(Statement::UncacheTable {
                    if_exists,
                    name: self.parse_object_name()?,
                })
            }
            "CLEAR" => {
                self.advance();
                self.expect_keyword("CACHE")?;
                Ok(Statement::ClearCache)
            }
            "REFRESH" => {
                self.advance();
                self.expect_keyword("TABLE")?;
                Ok(Statement::RefreshTable {
                    name: self.parse_object_name()?,
                })
            }
            _ => Err(self.expected("a statement")),
        }
    }

    fn parse_explain(&mut self) -> PResult<Statement> {
        self.expect_keyword("EXPLAIN")?;
        let mode = if self.eat_keyword("LOGICAL") {
            ExplainMode::Logical
        } else if self.eat_keyword("EXTENDED") {
            ExplainMode::Extended
        } else if self.eat_keyword("CODEGEN") {
            ExplainMode::Codegen
        } else if self.eat_keyword("COST") {
            ExplainMode::Cost
        } else if self.eat_keyword("FORMATTED") {
            ExplainMode::Formatted
        } else {
            ExplainMode::Simple
        };
        let statement = self.nested(Parser::parse_statement)?;
        Ok(Statement::Explain {
            mode,
            statement: Box::new(statement),
        })
    }

    /// The source text from the current token to the end of the statement,
    /// consuming those tokens. `None` if the statement ends here.
    fn rest_of_statement_text(&mut self) -> Option<String> {
        let start = self.peek().span.start as usize;
        let mut end = start;
        while !self.at_eof() && !self.at_op(";") {
            end = self.advance().span.end as usize;
        }
        let text = self.source()[start..end].trim();
        (!text.is_empty()).then(|| text.to_string())
    }

    /// Parses `SET`, which takes the rest of the statement as text, as
    /// Spark does: `SET`, `SET key`, `SET key = value`.
    fn parse_set(&mut self) -> PResult<Statement> {
        self.expect_keyword("SET")?;
        if self.at_keyword("VAR") || self.at_keyword("VARIABLE") {
            return Err(self.error("Session variables are not supported yet"));
        }
        if self.eat_keywords(&["TIME", "ZONE"]) {
            let value = if self.peek().kind == TokenKind::String {
                self.parse_string()?
            } else {
                return Err(self.expected("a time zone string"));
            };
            return Ok(Statement::SetConfig {
                key: Some("spark.sql.session.timeZone".to_string()),
                value: Some(value),
            });
        }
        let start = self.peek().span.start as usize;
        let mut key_end = None;
        let mut end = start;
        while !self.at_eof() && !self.at_op(";") {
            let token = self.advance();
            if key_end.is_none() && token.is_op("=") {
                key_end = Some((token.span.start as usize, token.span.end as usize));
            }
            end = token.span.end as usize;
        }
        let source = self.source();
        let text = |from: usize, to: usize| {
            let text = source[from..to].trim();
            (!text.is_empty()).then(|| text.to_string())
        };
        Ok(match key_end {
            Some((eq_start, eq_end)) => Statement::SetConfig {
                key: text(start, eq_start),
                value: Some(text(eq_end, end).unwrap_or_default()),
            },
            None => Statement::SetConfig {
                key: text(start, end),
                value: None,
            },
        })
    }

    fn parse_create(&mut self) -> PResult<Statement> {
        self.expect_keyword("CREATE")?;
        let or_replace = self.eat_keywords(&["OR", "REPLACE"]);
        let kind = if self.eat_keywords(&["GLOBAL", "TEMPORARY"]) {
            Some(ViewKind::GlobalTemporary)
        } else if self.eat_keyword("TEMPORARY") || self.eat_keyword("TEMP") {
            Some(ViewKind::Temporary)
        } else {
            None
        };
        if self.eat_keyword("VIEW") {
            return self
                .parse_create_view(or_replace, kind.unwrap_or(ViewKind::Persistent));
        }
        if kind.is_some() {
            if self.at_keyword("FUNCTION") {
                return Err(self.error("CREATE FUNCTION is not supported yet"));
            }
            return Err(self.expected("VIEW"));
        }
        let external = self.eat_keyword("EXTERNAL");
        if self.eat_keyword("TABLE") {
            return self.parse_create_table(or_replace, external);
        }
        if external {
            return Err(self.expected("TABLE"));
        }
        if self.eat_keyword("DATABASE")
            || self.eat_keyword("SCHEMA")
            || self.eat_keyword("NAMESPACE")
        {
            let if_not_exists = self.eat_keywords(&["IF", "NOT", "EXISTS"]);
            let name = self.parse_object_name()?;
            let (mut comment, mut location, mut properties) = (None, None, vec![]);
            loop {
                if self.eat_keyword("COMMENT") {
                    comment = Some(self.parse_string()?);
                } else if self.eat_keyword("LOCATION") {
                    location = Some(self.parse_string()?);
                } else if self.eat_keywords(&["WITH", "DBPROPERTIES"])
                    || self.eat_keywords(&["WITH", "PROPERTIES"])
                {
                    properties = self.parse_properties()?;
                } else {
                    break;
                }
            }
            return Ok(Statement::CreateSchema {
                if_not_exists,
                name,
                comment,
                location,
                properties,
            });
        }
        if self.at_keyword("FUNCTION") {
            return Err(self.error("CREATE FUNCTION is not supported yet"));
        }
        Err(self.expected("TABLE, VIEW or SCHEMA"))
    }

    fn parse_create_view(
        &mut self,
        or_replace: bool,
        kind: ViewKind,
    ) -> PResult<Statement> {
        let if_not_exists = self.eat_keywords(&["IF", "NOT", "EXISTS"]);
        let name = self.parse_object_name()?;
        let columns = if self.at_op("(") {
            self.parse_parenthesized(|p| {
                let name = p.parse_ident()?;
                let comment = if p.eat_keyword("COMMENT") {
                    Some(p.parse_string()?)
                } else {
                    None
                };
                Ok((name, comment))
            })?
        } else {
            vec![]
        };
        let (mut comment, mut properties) = (None, vec![]);
        loop {
            if self.eat_keyword("COMMENT") {
                comment = Some(self.parse_string()?);
            } else if self.eat_keyword("TBLPROPERTIES") {
                properties = self.parse_properties()?;
            } else {
                break;
            }
        }
        self.expect_keyword("AS")?;
        let query = self.parse_query()?;
        Ok(Statement::CreateView(Box::new(CreateView {
            or_replace,
            kind,
            if_not_exists,
            name,
            columns,
            comment,
            properties,
            query: Box::new(query),
        })))
    }

    fn parse_create_table(
        &mut self,
        or_replace: bool,
        external: bool,
    ) -> PResult<Statement> {
        let if_not_exists = self.eat_keywords(&["IF", "NOT", "EXISTS"]);
        let name = self.parse_object_name()?;
        let mut table = CreateTable {
            or_replace,
            external,
            if_not_exists,
            name,
            columns: vec![],
            using: None,
            options: vec![],
            partitioned_by: vec![],
            location: None,
            comment: None,
            properties: vec![],
            query: None,
            like: None,
        };
        if self.eat_keyword("LIKE") {
            table.like = Some(self.parse_object_name()?);
        }
        if self.at_op("(") && !self.at_query_start_at(1) {
            table.columns = self.parse_parenthesized(|p| p.parse_column_def(true))?;
        }
        loop {
            if self.eat_keyword("USING") {
                table.using = Some(self.parse_ident()?);
            } else if self.eat_keyword("OPTIONS") {
                table.options = self.parse_properties()?;
            } else if self.eat_keywords(&["PARTITIONED", "BY"]) {
                table.partitioned_by =
                    self.parse_parenthesized(|p| p.parse_column_def(false))?;
            } else if self.eat_keyword("LOCATION") {
                table.location = Some(self.parse_string()?);
            } else if self.eat_keyword("COMMENT") {
                table.comment = Some(self.parse_string()?);
            } else if self.eat_keyword("TBLPROPERTIES") {
                table.properties = self.parse_properties()?;
            } else if self.at_keywords(&["CLUSTERED", "BY"])
                || self.at_keywords(&["STORED", "AS"])
                || self.at_keywords(&["ROW", "FORMAT"])
            {
                return Err(self.error(format!(
                    "{} is not supported yet",
                    self.peek().text.to_ascii_uppercase()
                )));
            } else {
                break;
            }
        }
        if self.eat_keyword("AS") || self.at_query_start() {
            table.query = Some(Box::new(self.parse_query()?));
        }
        Ok(Statement::CreateTable(Box::new(table)))
    }

    /// Parses a column definition. When `type_required` is false, as in
    /// `PARTITIONED BY (a, b)`, the type may be left out.
    pub fn parse_column_def(&mut self, type_required: bool) -> PResult<ColumnDef> {
        let name = self.parse_ident()?;
        let ends = self.at_op(",") || self.at_op(")");
        let data_type = if !type_required && ends {
            None
        } else {
            Some(self.parse_data_type()?)
        };
        let mut column = ColumnDef {
            name,
            data_type,
            not_null: false,
            default: None,
            comment: None,
        };
        loop {
            if self.eat_keywords(&["NOT", "NULL"]) {
                column.not_null = true;
            } else if self.eat_keyword("DEFAULT") {
                column.default = Some(self.parse_expr()?);
            } else if self.eat_keyword("COMMENT") {
                column.comment = Some(self.parse_string()?);
            } else {
                return Ok(column);
            }
        }
    }

    /// Parses `(key [=] value, ...)` as in `OPTIONS` and `TBLPROPERTIES`.
    pub fn parse_properties(&mut self) -> PResult<Vec<Property>> {
        self.parse_parenthesized(|p| {
            let key = if p.peek().kind == TokenKind::String {
                p.parse_single_string()?
            } else {
                let name = p.parse_object_name()?;
                name.0
                    .iter()
                    .map(|part| part.value.as_str())
                    .collect::<Vec<_>>()
                    .join(".")
            };
            let has_eq = p.eat_op("=");
            let value = if has_eq || !(p.at_op(",") || p.at_op(")")) {
                Some(p.parse_property_value()?)
            } else {
                None
            };
            Ok(Property { key, value })
        })
    }

    fn parse_property_value(&mut self) -> PResult<Expr> {
        let expr = self.parse_expr_bp(super::prec::COMPARE)?;
        match &expr {
            Expr::Literal(_) => Ok(expr),
            Expr::Unary { expr: inner, .. }
                if matches!(**inner, Expr::Literal(Literal::Number(..))) =>
            {
                Ok(expr)
            }
            // Spark also accepts bare words such as `true` or a format name.
            Expr::Identifier(ident) => {
                Ok(Expr::Literal(Literal::String(ident.value.clone())))
            }
            _ => Err(self.error("Expected a literal property value")),
        }
    }

    fn parse_optional_partition_spec(&mut self) -> PResult<Vec<PartitionSpec>> {
        if !self.eat_keyword("PARTITION") {
            return Ok(vec![]);
        }
        self.parse_parenthesized(|p| {
            let column = p.parse_ident()?;
            let value = if p.eat_op("=") {
                Some(p.parse_expr()?)
            } else {
                None
            };
            Ok(PartitionSpec { column, value })
        })
    }

    fn parse_insert(&mut self) -> PResult<Statement> {
        self.expect_keyword("INSERT")?;
        let overwrite = if self.eat_keyword("OVERWRITE") {
            if self.at_keyword("DIRECTORY") || self.at_keywords(&["LOCAL", "DIRECTORY"]) {
                return Err(self.error("INSERT OVERWRITE DIRECTORY is not supported yet"));
            }
            true
        } else {
            self.expect_keyword("INTO")?;
            false
        };
        self.eat_keyword("TABLE");
        let table = self.parse_object_name()?;
        let partition = self.parse_optional_partition_spec()?;
        let if_not_exists = self.eat_keywords(&["IF", "NOT", "EXISTS"]);
        let columns = if self.at_op("(") && !self.at_query_start_at(1) {
            self.parse_parenthesized(Parser::parse_ident)?
        } else {
            vec![]
        };
        let by_name = self.eat_keywords(&["BY", "NAME"]);
        let source = self.parse_query()?;
        Ok(Statement::Insert(Box::new(Insert {
            overwrite,
            table,
            partition,
            if_not_exists,
            columns,
            by_name,
            source: Box::new(source),
        })))
    }

    fn parse_drop(&mut self) -> PResult<Statement> {
        self.expect_keyword("DROP")?;
        // Spark only has `DROP TEMPORARY FUNCTION`. A temporary view is
        // dropped with a plain `DROP VIEW`.
        let temporary = self.eat_keyword("TEMPORARY");
        if temporary && !self.at_keyword("FUNCTION") {
            return Err(self.expected("FUNCTION"));
        }
        let object_type = if self.eat_keyword("TABLE") {
            ObjectType::Table
        } else if self.eat_keyword("VIEW") {
            ObjectType::View
        } else if self.eat_keyword("DATABASE")
            || self.eat_keyword("SCHEMA")
            || self.eat_keyword("NAMESPACE")
        {
            ObjectType::Schema
        } else if self.eat_keyword("FUNCTION") {
            ObjectType::Function
        } else {
            return Err(self.expected("TABLE, VIEW, SCHEMA or FUNCTION"));
        };
        let if_exists = self.eat_keywords(&["IF", "EXISTS"]);
        let name = self.parse_object_name()?;
        let purge_or_cascade = match object_type {
            ObjectType::Table => self.eat_keyword("PURGE"),
            ObjectType::Schema => {
                if self.eat_keyword("CASCADE") {
                    true
                } else {
                    self.eat_keyword("RESTRICT");
                    false
                }
            }
            _ => false,
        };
        Ok(Statement::Drop {
            object_type,
            temporary,
            if_exists,
            name,
            purge_or_cascade,
        })
    }

    fn parse_describe(&mut self) -> PResult<Statement> {
        self.advance();
        if self.eat_keyword("QUERY")
            || (self.at_query_start() && !self.at_keyword("TABLE"))
        {
            return Ok(Statement::DescribeQuery {
                query: Box::new(self.parse_query()?),
            });
        }
        if self.at_any_keyword(&[
            "FUNCTION",
            "DATABASE",
            "SCHEMA",
            "NAMESPACE",
            "CATALOG",
        ]) {
            return Err(self.error(format!(
                "DESCRIBE {} is not supported yet",
                self.peek().text.to_ascii_uppercase()
            )));
        }
        self.eat_keyword("TABLE");
        let extended = self.eat_keyword("EXTENDED") || self.eat_keyword("FORMATTED");
        let name = self.parse_object_name()?;
        let partition = self.parse_optional_partition_spec()?;
        let column = if self.peek().is_name() {
            Some(self.parse_object_name()?)
        } else {
            None
        };
        Ok(Statement::DescribeTable {
            extended,
            name,
            partition,
            column,
        })
    }

    fn parse_show(&mut self) -> PResult<Statement> {
        self.expect_keyword("SHOW")?;
        if self.eat_keyword("TABLES") || self.eat_keyword("VIEWS") {
            let views = self.tokens[self.position() - 1].is_word("VIEWS");
            let schema = if self.eat_keyword("FROM") || self.eat_keyword("IN") {
                Some(self.parse_object_name()?)
            } else {
                None
            };
            let pattern = self.parse_show_pattern()?;
            return Ok(Statement::ShowTables {
                views,
                schema,
                pattern,
            });
        }
        if self.eat_keyword("DATABASES")
            || self.eat_keyword("SCHEMAS")
            || self.eat_keyword("NAMESPACES")
        {
            let pattern = self.parse_show_pattern()?;
            return Ok(Statement::ShowSchemas { pattern });
        }
        let _ = self.eat_keyword("USER")
            || self.eat_keyword("SYSTEM")
            || self.eat_keyword("ALL");
        if self.eat_keyword("FUNCTIONS") {
            let pattern = self.parse_show_pattern()?;
            return Ok(Statement::ShowFunctions { pattern });
        }
        if self.eat_keyword("COLUMNS") {
            if !(self.eat_keyword("FROM") || self.eat_keyword("IN")) {
                return Err(self.expected("FROM or IN"));
            }
            let table = self.parse_object_name()?;
            let schema = if self.eat_keyword("FROM") || self.eat_keyword("IN") {
                Some(self.parse_object_name()?)
            } else {
                None
            };
            return Ok(Statement::ShowColumns { table, schema });
        }
        Err(self.expected("TABLES, VIEWS, DATABASES, FUNCTIONS or COLUMNS"))
    }

    fn parse_show_pattern(&mut self) -> PResult<Option<String>> {
        self.eat_keyword("LIKE");
        if self.peek().kind == TokenKind::String {
            Ok(Some(self.parse_string()?))
        } else {
            Ok(None)
        }
    }
}
