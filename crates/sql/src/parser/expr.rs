// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Expressions: a Pratt parser whose binding powers follow the order of the
//! alternatives in Spark's `booleanExpression`, `predicate` and
//! `valueExpression` rules.

use super::{PResult, Parser, is_reserved};
use crate::ast::{
    BinaryOp, CastKind, DataType, Expr, FrameBound, FrameUnits, Function, FunctionArg,
    Ident, Interval, IntervalUnit, IsTest, LikePattern, LikeQuantifier, Literal,
    NumberSuffix, ObjectName, OrderByExpr, Parameter, TrimSide, UnaryOp, WindowFrame,
    WindowRef, WindowSpec,
};
use crate::lexer::TokenKind;

/// Binding powers of the core operators, lowest first. An operator with a
/// higher binding power binds more tightly.
pub mod prec {
    pub const OR: u8 = 10;
    pub const AND: u8 = 20;
    /// Prefix `NOT` and `!`.
    pub const NOT: u8 = 30;
    /// `IS`, `BETWEEN`, `IN`, `LIKE`, `ILIKE`, `RLIKE`.
    pub const PREDICATE: u8 = 40;
    pub const COMPARE: u8 = 50;
    pub const BIT_OR: u8 = 60;
    pub const BIT_XOR: u8 = 70;
    pub const BIT_AND: u8 = 80;
    pub const SHIFT: u8 = 90;
    /// `+`, `-` and `||`.
    pub const ADD: u8 = 100;
    /// `*`, `/`, `%` and `DIV`.
    pub const MUL: u8 = 110;
    /// Prefix `-`, `+` and `~`.
    pub const UNARY: u8 = 120;
    /// `[index]`, `.field`, `::type` and `COLLATE`.
    pub const POSTFIX: u8 = 130;
}

/// What to do at an infix or postfix operator.
enum Infix {
    /// A binary operator written as `tokens` tokens.
    Binary(BinaryOp, usize),
    /// `IS`, or a predicate after `NOT` or `!`, or a predicate.
    Predicate,
    Subscript,
    Field,
    DoubleColon,
    Collate,
    /// `:path`
    SemiStructuredExtract,
    /// An extension's operator, by index.
    Extension(usize),
}

impl Parser<'_> {
    /// Parses an expression.
    pub fn parse_expr(&mut self) -> PResult<Expr> {
        self.parse_expr_bp(0)
    }

    /// Parses an expression containing only operators that bind more
    /// tightly than `min_bp`.
    pub fn parse_expr_bp(&mut self, min_bp: u8) -> PResult<Expr> {
        self.nested(|p| {
            let left = p.parse_prefix()?;
            p.parse_operators(left, min_bp)
        })
    }

    /// Parses the operators that follow `left`, the expression just parsed,
    /// and bind more tightly than `min_bp`.
    pub(super) fn parse_operators(
        &mut self,
        mut left: Expr,
        min_bp: u8,
    ) -> PResult<Expr> {
        while let Some((bp, infix)) = self.infix_rule() {
            if bp <= min_bp {
                break;
            }
            left = self.parse_infix(infix, left, bp)?;
            self.built(self.height + 1)?;
        }
        Ok(left)
    }

    fn infix_rule(&self) -> Option<(u8, Infix)> {
        for (i, extension) in self.extensions.iter().enumerate() {
            if let Some(bp) = extension.infix_precedence(self) {
                return Some((bp, Infix::Extension(i)));
            }
        }
        let token = self.peek();
        let binary = |op, bp| Some((bp, Infix::Binary(op, 1)));
        match token.kind {
            TokenKind::Op => match token.text {
                "+" => binary(BinaryOp::Plus, prec::ADD),
                "-" => binary(BinaryOp::Minus, prec::ADD),
                "||" => binary(BinaryOp::StringConcat, prec::ADD),
                "*" => binary(BinaryOp::Multiply, prec::MUL),
                "/" => binary(BinaryOp::Divide, prec::MUL),
                "%" => binary(BinaryOp::Modulo, prec::MUL),
                "=" | "==" => binary(BinaryOp::Eq, prec::COMPARE),
                "<>" | "!=" => binary(BinaryOp::NotEq, prec::COMPARE),
                "<" => binary(BinaryOp::Lt, prec::COMPARE),
                "<=" => binary(BinaryOp::LtEq, prec::COMPARE),
                ">=" => binary(BinaryOp::GtEq, prec::COMPARE),
                "<=>" => binary(BinaryOp::NullSafeEq, prec::COMPARE),
                "&" => binary(BinaryOp::BitwiseAnd, prec::BIT_AND),
                "^" => binary(BinaryOp::BitwiseXor, prec::BIT_XOR),
                "|" => binary(BinaryOp::BitwiseOr, prec::BIT_OR),
                "<<" => binary(BinaryOp::ShiftLeft, prec::SHIFT),
                ">" => {
                    if self.peek_nth(1).is_op(">") && self.is_adjacent(1) {
                        if self.peek_nth(2).is_op(">") && self.is_adjacent(2) {
                            Some((
                                prec::SHIFT,
                                Infix::Binary(BinaryOp::ShiftRightUnsigned, 3),
                            ))
                        } else {
                            Some((prec::SHIFT, Infix::Binary(BinaryOp::ShiftRight, 2)))
                        }
                    } else {
                        binary(BinaryOp::Gt, prec::COMPARE)
                    }
                }
                "!" if self.at_negated_predicate(1) => {
                    Some((prec::PREDICATE, Infix::Predicate))
                }
                "[" => Some((prec::POSTFIX, Infix::Subscript)),
                "." if self.peek_nth(1).is_name() => Some((prec::POSTFIX, Infix::Field)),
                "::" => Some((prec::POSTFIX, Infix::DoubleColon)),
                ":" if self.peek_nth(1).is_name() || self.peek_nth(1).is_op("[") => {
                    Some((prec::POSTFIX, Infix::SemiStructuredExtract))
                }
                _ => None,
            },
            TokenKind::Word => {
                let word = token.text;
                if word.eq_ignore_ascii_case("AND") {
                    binary(BinaryOp::And, prec::AND)
                } else if word.eq_ignore_ascii_case("OR") {
                    binary(BinaryOp::Or, prec::OR)
                } else if word.eq_ignore_ascii_case("DIV") {
                    binary(BinaryOp::IntegerDivide, prec::MUL)
                } else if word.eq_ignore_ascii_case("COLLATE") {
                    Some((prec::POSTFIX, Infix::Collate))
                } else if ["IS", "BETWEEN", "IN", "LIKE", "ILIKE", "RLIKE", "REGEXP"]
                    .iter()
                    .any(|w| word.eq_ignore_ascii_case(w))
                    || (word.eq_ignore_ascii_case("NOT") && self.at_negated_predicate(1))
                {
                    Some((prec::PREDICATE, Infix::Predicate))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// True if the token `n` ahead starts a predicate that can follow `NOT`.
    fn at_negated_predicate(&self, n: usize) -> bool {
        let token = self.peek_nth(n);
        ["BETWEEN", "IN", "LIKE", "ILIKE", "RLIKE", "REGEXP"]
            .iter()
            .any(|w| token.is_word(w))
    }

    fn parse_infix(&mut self, infix: Infix, left: Expr, bp: u8) -> PResult<Expr> {
        match infix {
            Infix::Binary(op, tokens) => {
                for _ in 0..tokens {
                    self.advance();
                }
                let right = self.parse_expr_bp(bp)?;
                Ok(Expr::Binary {
                    left: Box::new(left),
                    op,
                    right: Box::new(right),
                })
            }
            Infix::Predicate => self.parse_predicate(left),
            Infix::Subscript => {
                self.expect_op("[")?;
                let index = self.parse_expr()?;
                self.expect_op("]")?;
                Ok(Expr::Subscript {
                    expr: Box::new(left),
                    index: Box::new(index),
                })
            }
            Infix::Field => {
                self.expect_op(".")?;
                let field = self.parse_ident()?;
                Ok(match left {
                    Expr::Identifier(first) => {
                        Expr::CompoundIdentifier(vec![first, field])
                    }
                    Expr::CompoundIdentifier(mut parts) => {
                        parts.push(field);
                        Expr::CompoundIdentifier(parts)
                    }
                    other => Expr::Field {
                        expr: Box::new(other),
                        field,
                    },
                })
            }
            Infix::DoubleColon => {
                self.expect_op("::")?;
                let data_type = self.parse_data_type()?;
                Ok(Expr::Cast {
                    kind: CastKind::DoubleColon,
                    expr: Box::new(left),
                    data_type,
                })
            }
            Infix::Collate => {
                self.expect_keyword("COLLATE")?;
                let collation = self.parse_collation_name()?;
                Ok(Expr::Collate {
                    expr: Box::new(left),
                    collation,
                })
            }
            Infix::SemiStructuredExtract => {
                self.expect_op(":")?;
                let path = self.parse_semi_structured_path()?;
                Ok(Expr::SemiStructuredExtract {
                    expr: Box::new(left),
                    path,
                })
            }
            Infix::Extension(i) => {
                let extension = std::sync::Arc::clone(&self.extensions[i]);
                extension.parse_infix(self, left, bp)
            }
        }
    }

    /// Parses the path after `:`, such as `a.b[0]['c']`, returning its text.
    fn parse_semi_structured_path(&mut self) -> PResult<String> {
        let start = self.peek().span.start as usize;
        if self.peek().is_name() {
            self.advance();
        } else {
            self.parse_path_subscript()?;
        }
        loop {
            if self.at_op(".") && self.peek_nth(1).is_name() && self.is_adjacent(1) {
                self.advance();
                self.advance();
            } else if self.at_op("[") {
                self.parse_path_subscript()?;
            } else {
                break;
            }
        }
        let end = self.prev_end() as usize;
        Ok(self.source()[start..end].to_string())
    }

    fn parse_path_subscript(&mut self) -> PResult<()> {
        self.expect_op("[")?;
        self.parse_expr()?;
        self.expect_op("]")
    }

    /// Parses a collation name, which may be dotted as in
    /// `system.builtin.UTF8_LCASE`.
    pub fn parse_collation_name(&mut self) -> PResult<Ident> {
        let first = self.parse_ident()?;
        if !self.at_op(".") {
            return Ok(first);
        }
        let mut name = first.value;
        let mut span = first.span;
        while self.eat_op(".") {
            let part = self.parse_ident()?;
            name.push('.');
            name.push_str(&part.value);
            span = span.union(part.span);
        }
        Ok(Ident {
            value: name,
            quoted: false,
            span,
        })
    }

    /// Parses `[NOT] BETWEEN`, `[NOT] IN`, `[NOT] LIKE` and friends, and
    /// `IS ...`, with `left` as the operand.
    fn parse_predicate(&mut self, left: Expr) -> PResult<Expr> {
        let left = Box::new(left);
        if self.eat_keyword("IS") {
            let negated = self.eat_keyword("NOT") || self.eat_op("!");
            if self.eat_keywords(&["DISTINCT", "FROM"]) {
                let right = self.parse_expr_bp(prec::PREDICATE)?;
                return Ok(Expr::IsDistinctFrom {
                    left,
                    right: Box::new(right),
                    negated,
                });
            }
            let test = if self.eat_keyword("NULL") {
                IsTest::Null
            } else if self.eat_keyword("TRUE") {
                IsTest::True
            } else if self.eat_keyword("FALSE") {
                IsTest::False
            } else if self.eat_keyword("UNKNOWN") {
                IsTest::Unknown
            } else {
                return Err(self.expected("NULL, TRUE, FALSE, UNKNOWN or DISTINCT FROM"));
            };
            return Ok(Expr::Is {
                expr: left,
                negated,
                test,
            });
        }

        let negated = self.eat_keyword("NOT") || self.eat_op("!");
        if self.eat_keyword("BETWEEN") {
            let low = self.parse_expr_bp(prec::PREDICATE)?;
            self.expect_keyword("AND")?;
            let high = self.parse_expr_bp(prec::PREDICATE)?;
            return Ok(Expr::Between {
                expr: left,
                negated,
                low: Box::new(low),
                high: Box::new(high),
            });
        }
        if self.eat_keyword("IN") {
            self.expect_op("(")?;
            if self.at_query_start() {
                let subquery = self.parse_query()?;
                self.expect_op(")")?;
                return Ok(Expr::InSubquery {
                    expr: left,
                    subquery: Box::new(subquery),
                    negated,
                });
            }
            let list = if self.at_op(")") {
                vec![]
            } else {
                self.parse_comma_separated(Parser::parse_expr)?
            };
            self.expect_op(")")?;
            return Ok(Expr::InList {
                expr: left,
                list,
                negated,
            });
        }
        if self.eat_keyword("RLIKE") || self.eat_keyword("REGEXP") {
            let pattern = self.parse_expr_bp(prec::PREDICATE)?;
            return Ok(Expr::RLike {
                expr: left,
                negated,
                pattern: Box::new(pattern),
            });
        }
        let case_insensitive = if self.eat_keyword("LIKE") {
            false
        } else if self.eat_keyword("ILIKE") {
            true
        } else {
            return Err(self.expected("BETWEEN, IN, LIKE, ILIKE or RLIKE"));
        };
        let quantifier = if self.eat_keyword("ANY") {
            Some(LikeQuantifier::Any)
        } else if self.eat_keyword("SOME") {
            Some(LikeQuantifier::Some)
        } else if self.eat_keyword("ALL") {
            Some(LikeQuantifier::All)
        } else {
            None
        };
        let pattern = match quantifier {
            Some(quantifier) => {
                self.expect_op("(")?;
                let patterns = if self.at_op(")") {
                    vec![]
                } else {
                    self.parse_comma_separated(Parser::parse_expr)?
                };
                self.expect_op(")")?;
                LikePattern::Quantified {
                    quantifier,
                    patterns,
                }
            }
            None => LikePattern::One(Box::new(self.parse_expr_bp(prec::PREDICATE)?)),
        };
        let escape = if self.eat_keyword("ESCAPE") {
            Some(self.parse_string()?)
        } else {
            None
        };
        Ok(Expr::Like {
            expr: left,
            negated,
            case_insensitive,
            pattern,
            escape,
        })
    }

    /// Parses an expression that starts at the current token.
    pub fn parse_prefix(&mut self) -> PResult<Expr> {
        if let Some(expr) = self.try_extensions(|ext, p| ext.parse_prefix(p))? {
            return Ok(expr);
        }
        let token = self.peek();
        match token.kind {
            TokenKind::Number => {
                self.advance();
                Ok(Expr::Literal(number_literal(token.text)))
            }
            TokenKind::String => Ok(Expr::Literal(Literal::String(self.parse_string()?))),
            TokenKind::HexString => {
                self.advance();
                Ok(Expr::Literal(Literal::HexString(
                    token.text[2..token.text.len() - 1].to_string(),
                )))
            }
            TokenKind::Placeholder => {
                let index = self.next_positional_parameter();
                Ok(Expr::Parameter(Parameter::Positional(index)))
            }
            TokenKind::QuotedIdent => {
                if self.at_lambda() {
                    return self.parse_lambda();
                }
                self.parse_name_expr()
            }
            TokenKind::Word => self.parse_word_prefix(),
            TokenKind::Op => match token.text {
                "(" => {
                    if self.at_lambda() {
                        return self.parse_lambda();
                    }
                    self.parse_parenthesized_expr()
                }
                "-" | "+" | "~" => {
                    self.advance();
                    let op = match token.text {
                        "-" => UnaryOp::Minus,
                        "+" => UnaryOp::Plus,
                        _ => UnaryOp::BitwiseNot,
                    };
                    let expr = self.parse_expr_bp(prec::UNARY)?;
                    Ok(Expr::Unary {
                        op,
                        expr: Box::new(expr),
                    })
                }
                "!" => {
                    self.advance();
                    let expr = self.parse_expr_bp(prec::NOT)?;
                    Ok(Expr::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(expr),
                    })
                }
                ":" if self.peek_nth(1).kind == TokenKind::Word
                    && self.is_adjacent(1) =>
                {
                    self.advance();
                    let name = self.advance().text.to_string();
                    Ok(Expr::Parameter(Parameter::Named(name)))
                }
                _ => Err(self.expected("an expression")),
            },
            TokenKind::Hint | TokenKind::Eof => Err(self.expected("an expression")),
        }
    }

    fn parse_word_prefix(&mut self) -> PResult<Expr> {
        let token = self.peek();
        let next = self.peek_nth(1);
        let word = token.text.to_ascii_uppercase();
        match word.as_str() {
            "NULL" => {
                self.advance();
                return Ok(Expr::Literal(Literal::Null));
            }
            "TRUE" | "FALSE" => {
                self.advance();
                return Ok(Expr::Literal(Literal::Boolean(word == "TRUE")));
            }
            "NOT" => {
                self.advance();
                let expr = self.parse_expr_bp(prec::NOT)?;
                return Ok(Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(expr),
                });
            }
            "CASE" => return self.parse_case(),
            "CAST" | "TRY_CAST" if next.is_op("(") => return self.parse_cast(),
            "EXISTS" if next.is_op("(") && self.at_query_start_at(2) => {
                self.advance();
                self.expect_op("(")?;
                let query = self.parse_query()?;
                self.expect_op(")")?;
                return Ok(Expr::Exists(Box::new(query)));
            }
            "INTERVAL"
                if matches!(next.kind, TokenKind::String | TokenKind::Number)
                    || next.is_op("-")
                    || next.is_op("+") =>
            {
                self.advance();
                return self.parse_interval();
            }
            "DATE" | "TIMESTAMP" | "TIMESTAMP_NTZ" | "TIMESTAMP_LTZ" | "TIME"
                if next.kind == TokenKind::String =>
            {
                self.advance();
                let value = self.parse_string()?;
                let data_type = match word.as_str() {
                    "DATE" => DataType::Date,
                    "TIMESTAMP" => DataType::Timestamp,
                    "TIMESTAMP_NTZ" => DataType::TimestampNtz,
                    "TIME" => DataType::Time(None),
                    _ => DataType::TimestampLtz,
                };
                return Ok(Expr::TypedLiteral { data_type, value });
            }
            "X" if next.kind == TokenKind::String => {
                self.advance();
                let value = self.parse_string()?;
                return Ok(Expr::Literal(Literal::HexString(value)));
            }
            "STRUCT" if next.is_op("(") => {
                self.advance();
                self.expect_op("(")?;
                let items = if self.at_op(")") {
                    vec![]
                } else {
                    self.parse_comma_separated(Parser::parse_select_item)?
                };
                self.expect_op(")")?;
                return Ok(Expr::Struct(items));
            }
            "EXTRACT" if next.is_op("(") => {
                let start = self.position();
                self.advance();
                self.advance();
                if self.peek().is_name() && self.peek_nth(1).is_word("FROM") {
                    let field = self.parse_ident()?;
                    self.expect_keyword("FROM")?;
                    let expr = self.parse_expr()?;
                    self.expect_op(")")?;
                    return Ok(Expr::Extract {
                        field,
                        expr: Box::new(expr),
                    });
                }
                self.rewind(start);
            }
            "TRIM" | "SUBSTRING" | "SUBSTR" | "POSITION" | "OVERLAY"
                if next.is_op("(") =>
            {
                return self.parse_special_call(&word);
            }
            _ => {}
        }
        if self.at_lambda() {
            return self.parse_lambda();
        }
        self.parse_name_expr()
    }

    /// Parses a call to a function that also has a keyword syntax, such as
    /// `trim(BOTH 'x' FROM s)` or `position('a' IN s)`.
    ///
    /// The syntax is only known after the first argument. An ordinary call
    /// keeps that argument: parsing it again would double the work at each
    /// level of nested calls.
    fn parse_special_call(&mut self, function: &str) -> PResult<Expr> {
        let name = ObjectName(vec![self.parse_ident()?]);
        if self.peek_nth(1).is_op(")")
            || self.peek_nth(1).is_word("DISTINCT")
            || self.peek_nth(1).is_word("ALL")
        {
            return self.parse_function_call(name);
        }
        self.expect_op("(")?;

        if function == "TRIM" {
            let side = if self.eat_keyword("BOTH") {
                Some(TrimSide::Both)
            } else if self.eat_keyword("LEADING") {
                Some(TrimSide::Leading)
            } else if self.eat_keyword("TRAILING") {
                Some(TrimSide::Trailing)
            } else {
                None
            };
            if side.is_some() {
                let chars = if self.at_keyword("FROM") {
                    None
                } else {
                    Some(Box::new(self.parse_expr()?))
                };
                return self.parse_trim_from(side, chars);
            }
        }

        let first = if function == "POSITION" {
            // `IN` is part of the syntax, not a predicate.
            let start = self.position();
            if self.at_op("*")
                || self.peek_nth(1).is_op("=>")
                || self.parse_qualified_wildcard()?.is_some()
            {
                self.rewind(start);
                self.parse_function_arg()?
            } else {
                let needle = self.parse_expr_bp(prec::PREDICATE)?;
                if self.eat_keyword("IN") {
                    let haystack = self.parse_expr()?;
                    self.expect_op(")")?;
                    return Ok(Expr::Position {
                        needle: Box::new(needle),
                        haystack: Box::new(haystack),
                    });
                }
                FunctionArg::Unnamed(self.parse_operators(needle, 0)?)
            }
        } else {
            self.parse_function_arg()?
        };
        let first = match first {
            FunctionArg::Unnamed(expr) => expr,
            other => return self.parse_call_after_first(name, other),
        };
        match function {
            "TRIM" if self.at_keyword("FROM") => {
                self.parse_trim_from(None, Some(Box::new(first)))
            }
            "SUBSTRING" | "SUBSTR" if self.eat_keyword("FROM") => {
                let start = self.parse_expr()?;
                let len = self.parse_for_length()?;
                self.expect_op(")")?;
                Ok(Expr::Substring {
                    expr: Box::new(first),
                    start: Box::new(start),
                    len,
                })
            }
            "OVERLAY" if self.eat_keyword("PLACING") => {
                let replace = self.parse_expr()?;
                self.expect_keyword("FROM")?;
                let start = self.parse_expr()?;
                let len = self.parse_for_length()?;
                self.expect_op(")")?;
                Ok(Expr::Overlay {
                    expr: Box::new(first),
                    replace: Box::new(replace),
                    start: Box::new(start),
                    len,
                })
            }
            _ => self.parse_call_after_first(name, FunctionArg::Unnamed(first)),
        }
    }

    /// Parses `FROM expr)`, the end of `TRIM`.
    fn parse_trim_from(
        &mut self,
        side: Option<TrimSide>,
        chars: Option<Box<Expr>>,
    ) -> PResult<Expr> {
        self.expect_keyword("FROM")?;
        let expr = self.parse_expr()?;
        self.expect_op(")")?;
        Ok(Expr::Trim {
            side,
            chars,
            expr: Box::new(expr),
        })
    }

    /// Parses `[FOR length]`.
    fn parse_for_length(&mut self) -> PResult<Option<Box<Expr>>> {
        if self.eat_keyword("FOR") {
            Ok(Some(Box::new(self.parse_expr()?)))
        } else {
            Ok(None)
        }
    }

    /// Parses a name, a dotted name, or a function call.
    fn parse_name_expr(&mut self) -> PResult<Expr> {
        let mut parts = vec![self.parse_ident()?];
        while self.at_op(".") && self.peek_nth(1).is_name() {
            self.advance();
            parts.push(self.parse_ident()?);
        }
        if self.at_op("(") {
            return self.parse_function_call(ObjectName(parts));
        }
        Ok(if parts.len() == 1 {
            Expr::Identifier(parts.pop().unwrap())
        } else {
            Expr::CompoundIdentifier(parts)
        })
    }

    /// Parses a call to `name`, starting at the `(`.
    pub fn parse_function_call(&mut self, name: ObjectName) -> PResult<Expr> {
        self.expect_op("(")?;
        let distinct = if self.eat_keyword("DISTINCT") {
            true
        } else {
            // `count(ALL x)` is `count(x)`, but `f(all)` names a column.
            if self.at_keyword("ALL")
                && !self.peek_nth(1).is_op(")")
                && !self.peek_nth(1).is_op(",")
            {
                self.advance();
            }
            false
        };
        let args = if self.at_op(")") {
            vec![]
        } else {
            self.parse_comma_separated(Parser::parse_function_arg)?
        };
        self.parse_call_after_args(name, distinct, args)
    }

    /// Parses the rest of a call to `name` whose first argument is parsed.
    fn parse_call_after_first(
        &mut self,
        name: ObjectName,
        first: FunctionArg,
    ) -> PResult<Expr> {
        let mut args = vec![first];
        while self.eat_op(",") {
            args.push(self.parse_function_arg()?);
        }
        self.parse_call_after_args(name, false, args)
    }

    /// Parses the rest of a call to `name`, after its arguments.
    fn parse_call_after_args(
        &mut self,
        name: ObjectName,
        distinct: bool,
        args: Vec<FunctionArg>,
    ) -> PResult<Expr> {
        let mut ignore_nulls = if args.is_empty() {
            None
        } else {
            self.parse_null_treatment()
        };
        self.expect_op(")")?;

        let within_group = if self.eat_keywords(&["WITHIN", "GROUP"]) {
            self.expect_op("(")?;
            self.expect_keywords(&["ORDER", "BY"])?;
            let items = self.parse_comma_separated(Parser::parse_order_by_expr)?;
            self.expect_op(")")?;
            items
        } else {
            vec![]
        };
        let filter = if self.at_keyword("FILTER") && self.peek_nth(1).is_op("(") {
            self.advance();
            self.advance();
            self.expect_keyword("WHERE")?;
            let filter = self.parse_expr()?;
            self.expect_op(")")?;
            Some(Box::new(filter))
        } else {
            None
        };
        if ignore_nulls.is_none() {
            ignore_nulls = self.parse_null_treatment();
        }
        let over = if self.eat_keyword("OVER") {
            Some(self.parse_window_ref()?)
        } else {
            None
        };
        Ok(Expr::Function(Box::new(Function {
            name,
            args,
            distinct,
            ignore_nulls,
            within_group,
            filter,
            over,
        })))
    }

    /// `IGNORE NULLS` or `RESPECT NULLS`.
    fn parse_null_treatment(&mut self) -> Option<bool> {
        if self.eat_keywords(&["IGNORE", "NULLS"]) {
            Some(true)
        } else if self.eat_keywords(&["RESPECT", "NULLS"]) {
            Some(false)
        } else {
            None
        }
    }

    /// Parses a function argument: an expression, `name => value`, `*` or
    /// `t.*`.
    pub fn parse_function_arg(&mut self) -> PResult<FunctionArg> {
        if self.eat_op("*") {
            return Ok(FunctionArg::Wildcard(None));
        }
        if let Some(qualifier) = self.parse_qualified_wildcard()? {
            return Ok(FunctionArg::Wildcard(Some(qualifier)));
        }
        if self.peek().is_name() && self.peek_nth(1).is_op("=>") {
            let name = self.parse_ident()?;
            self.advance();
            let value = self.parse_expr()?;
            return Ok(FunctionArg::Named { name, value });
        }
        Ok(FunctionArg::Unnamed(self.parse_expr()?))
    }

    /// Parses `name.*`, returning the qualifier, if that is what is here.
    pub fn parse_qualified_wildcard(&mut self) -> PResult<Option<ObjectName>> {
        let mut n = 0;
        while self.peek_nth(n).is_name() && self.peek_nth(n + 1).is_op(".") {
            if self.peek_nth(n + 2).is_op("*") {
                let qualifier = self.parse_object_name()?;
                self.expect_op(".")?;
                self.expect_op("*")?;
                return Ok(Some(qualifier));
            }
            n += 2;
        }
        Ok(None)
    }

    /// Parses `OVER name` or `OVER (spec)`, after `OVER`.
    pub fn parse_window_ref(&mut self) -> PResult<WindowRef> {
        if self.at_op("(") {
            Ok(WindowRef::Spec(self.parse_window_spec()?))
        } else {
            Ok(WindowRef::Named(self.parse_ident()?))
        }
    }

    /// Parses `( ... )` defining a window.
    pub fn parse_window_spec(&mut self) -> PResult<WindowSpec> {
        self.expect_op("(")?;
        let mut spec = WindowSpec::default();
        if self.peek().is_name()
            && self.peek_nth(1).is_op(")")
            && !is_reserved(self.peek().text)
        {
            spec.name = Some(self.parse_ident()?);
            self.expect_op(")")?;
            return Ok(spec);
        }
        if self.eat_keywords(&["PARTITION", "BY"])
            || self.eat_keywords(&["DISTRIBUTE", "BY"])
            || self.eat_keywords(&["CLUSTER", "BY"])
        {
            spec.partition_by = self.parse_comma_separated(Parser::parse_expr)?;
        }
        if self.eat_keywords(&["ORDER", "BY"]) || self.eat_keywords(&["SORT", "BY"]) {
            spec.order_by = self.parse_comma_separated(Parser::parse_order_by_expr)?;
        }
        let units = if self.eat_keyword("ROWS") {
            Some(FrameUnits::Rows)
        } else if self.eat_keyword("RANGE") {
            Some(FrameUnits::Range)
        } else {
            None
        };
        if let Some(units) = units {
            let (start, end) = if self.eat_keyword("BETWEEN") {
                let start = self.parse_frame_bound()?;
                self.expect_keyword("AND")?;
                (start, Some(self.parse_frame_bound()?))
            } else {
                (self.parse_frame_bound()?, None)
            };
            spec.frame = Some(WindowFrame { units, start, end });
        }
        self.expect_op(")")?;
        Ok(spec)
    }

    fn parse_frame_bound(&mut self) -> PResult<FrameBound> {
        if self.eat_keywords(&["UNBOUNDED", "PRECEDING"]) {
            return Ok(FrameBound::UnboundedPreceding);
        }
        if self.eat_keywords(&["UNBOUNDED", "FOLLOWING"]) {
            return Ok(FrameBound::UnboundedFollowing);
        }
        if self.eat_keywords(&["CURRENT", "ROW"]) {
            return Ok(FrameBound::CurrentRow);
        }
        let expr = Box::new(self.parse_expr_bp(prec::PREDICATE)?);
        if self.eat_keyword("PRECEDING") {
            Ok(FrameBound::Preceding(expr))
        } else if self.eat_keyword("FOLLOWING") {
            Ok(FrameBound::Following(expr))
        } else {
            Err(self.expected("PRECEDING or FOLLOWING"))
        }
    }

    /// Parses `expr [ASC | DESC] [NULLS FIRST | NULLS LAST]`.
    pub fn parse_order_by_expr(&mut self) -> PResult<OrderByExpr> {
        let expr = self.parse_expr()?;
        let asc = if self.eat_keyword("ASC") {
            Some(true)
        } else if self.eat_keyword("DESC") {
            Some(false)
        } else {
            None
        };
        let nulls_first = if self.eat_keywords(&["NULLS", "FIRST"]) {
            Some(true)
        } else if self.eat_keywords(&["NULLS", "LAST"]) {
            Some(false)
        } else {
            None
        };
        Ok(OrderByExpr {
            expr,
            asc,
            nulls_first,
        })
    }

    fn parse_case(&mut self) -> PResult<Expr> {
        self.expect_keyword("CASE")?;
        let operand = if self.at_keyword("WHEN") {
            None
        } else {
            Some(Box::new(self.parse_expr()?))
        };
        let mut conditions = vec![];
        while self.eat_keyword("WHEN") {
            let condition = self.parse_expr()?;
            self.expect_keyword("THEN")?;
            conditions.push((condition, self.parse_expr()?));
        }
        if conditions.is_empty() {
            return Err(self.expected("WHEN"));
        }
        let else_result = if self.eat_keyword("ELSE") {
            Some(Box::new(self.parse_expr()?))
        } else {
            None
        };
        self.expect_keyword("END")?;
        Ok(Expr::Case {
            operand,
            conditions,
            else_result,
        })
    }

    fn parse_cast(&mut self) -> PResult<Expr> {
        let kind = if self.eat_keyword("CAST") {
            CastKind::Cast
        } else {
            self.expect_keyword("TRY_CAST")?;
            CastKind::TryCast
        };
        self.expect_op("(")?;
        let expr = self.parse_expr()?;
        self.expect_keyword("AS")?;
        let data_type = self.parse_data_type()?;
        self.expect_op(")")?;
        Ok(Expr::Cast {
            kind,
            expr: Box::new(expr),
            data_type,
        })
    }

    /// Parses what follows `INTERVAL`.
    fn parse_interval(&mut self) -> PResult<Expr> {
        let value = self.parse_interval_value()?;
        let Some(unit) = self.parse_interval_unit() else {
            // `INTERVAL '2 seconds'`: the units are in the string.
            return match value {
                Expr::Literal(Literal::String(s)) => {
                    Ok(Expr::Interval(Interval::String(s)))
                }
                _ => Err(self.expected("an interval unit")),
            };
        };
        if self.eat_keyword("TO") {
            let to = self
                .parse_interval_unit()
                .ok_or_else(|| self.expected("an interval unit"))?;
            return Ok(Expr::Interval(Interval::Range {
                value: Box::new(value),
                from: unit,
                to,
            }));
        }
        let mut units = vec![(value, unit)];
        while matches!(self.peek().kind, TokenKind::String | TokenKind::Number)
            || ((self.at_op("-") || self.at_op("+"))
                && self.peek_nth(1).kind == TokenKind::Number)
        {
            let value = self.parse_interval_value()?;
            let unit = self
                .parse_interval_unit()
                .ok_or_else(|| self.expected("an interval unit"))?;
            units.push((value, unit));
        }
        Ok(Expr::Interval(Interval::Units(units)))
    }

    /// An interval value: an optionally signed number, or a string.
    fn parse_interval_value(&mut self) -> PResult<Expr> {
        let op = if self.eat_op("-") {
            Some(UnaryOp::Minus)
        } else if self.eat_op("+") {
            Some(UnaryOp::Plus)
        } else {
            None
        };
        let token = self.peek();
        let value = match token.kind {
            TokenKind::Number => {
                self.advance();
                Expr::Literal(number_literal(token.text))
            }
            TokenKind::String => Expr::Literal(Literal::String(self.parse_string()?)),
            _ => return Err(self.expected("an interval value")),
        };
        Ok(match op {
            Some(op) => Expr::Unary {
                op,
                expr: Box::new(value),
            },
            None => value,
        })
    }

    /// Consumes an interval unit such as `DAY` or `DAYS`, if one is next.
    pub fn parse_interval_unit(&mut self) -> Option<IntervalUnit> {
        let token = self.peek();
        if token.kind != TokenKind::Word {
            return None;
        }
        let unit = IntervalUnit::from_word(token.text)?;
        self.advance();
        Some(unit)
    }

    /// True at `x ->`, `` `x` -> `` or `(x, y) ->`.
    fn at_lambda(&self) -> bool {
        if self.peek().is_name() {
            return self.peek_nth(1).is_op("->");
        }
        if !self.at_op("(") {
            return false;
        }
        let mut n = 1;
        if self.peek_nth(1).is_op(")") {
            return self.peek_nth(2).is_op("->");
        }
        loop {
            if !self.peek_nth(n).is_name() {
                return false;
            }
            let separator = self.peek_nth(n + 1);
            if separator.is_op(")") {
                return self.peek_nth(n + 2).is_op("->");
            }
            if !separator.is_op(",") {
                return false;
            }
            n += 2;
        }
    }

    fn parse_lambda(&mut self) -> PResult<Expr> {
        let params = if self.eat_op("(") {
            let params = if self.at_op(")") {
                vec![]
            } else {
                self.parse_comma_separated(Parser::parse_ident)?
            };
            self.expect_op(")")?;
            params
        } else {
            vec![self.parse_ident()?]
        };
        self.expect_op("->")?;
        let body = self.parse_expr()?;
        Ok(Expr::Lambda {
            params,
            body: Box::new(body),
        })
    }

    /// Parses `(...)`: a subquery, a parenthesized expression, or a row.
    fn parse_parenthesized_expr(&mut self) -> PResult<Expr> {
        self.expect_op("(")?;
        if self.at_query_start() {
            let query = self.parse_query()?;
            self.expect_op(")")?;
            return Ok(Expr::Subquery(Box::new(query)));
        }
        self.parse_parenthesized_items()
    }

    /// Parses `a)` or `a, b AS c)`, the rest of a parenthesized expression or
    /// a row.
    pub(super) fn parse_parenthesized_items(&mut self) -> PResult<Expr> {
        let first = self.parse_expr()?;
        let first_alias = self.parse_row_alias()?;
        if first_alias.is_none() && self.eat_op(")") {
            return Ok(Expr::Nested(Box::new(first)));
        }
        let mut items = vec![(first, first_alias)];
        while self.eat_op(",") {
            let expr = self.parse_expr()?;
            let alias = self.parse_row_alias()?;
            items.push((expr, alias));
        }
        self.expect_op(")")?;
        Ok(Expr::Row(items))
    }

    fn parse_row_alias(&mut self) -> PResult<Option<Ident>> {
        if self.eat_keyword("AS") {
            return Ok(Some(self.parse_ident()?));
        }
        Ok(None)
    }

    /// True if a query starts at the current token.
    pub fn at_query_start(&self) -> bool {
        self.at_query_start_at(0)
    }

    /// True if a query starts `n` tokens ahead: `SELECT`, `WITH`, `VALUES`,
    /// `FROM`, `TABLE`, or `(` followed by one of those.
    pub fn at_query_start_at(&self, n: usize) -> bool {
        let mut n = n;
        while self.peek_nth(n).is_op("(") {
            n += 1;
        }
        let token = self.peek_nth(n);
        if token.is_word("TABLE") {
            return self.peek_nth(n + 1).is_name();
        }
        ["SELECT", "WITH", "VALUES", "FROM"]
            .iter()
            .any(|w| token.is_word(w))
    }
}

/// Builds a numeric literal from a number token, splitting off its suffix.
pub fn number_literal(text: &str) -> Literal {
    let upper = text.as_bytes();
    let (digits, suffix) =
        if text.len() > 2 && upper[text.len() - 2..].eq_ignore_ascii_case(b"BD") {
            (&text[..text.len() - 2], Some(NumberSuffix::Decimal))
        } else {
            match upper[text.len() - 1].to_ascii_uppercase() {
                b'Y' => (&text[..text.len() - 1], Some(NumberSuffix::TinyInt)),
                b'S' => (&text[..text.len() - 1], Some(NumberSuffix::SmallInt)),
                b'L' => (&text[..text.len() - 1], Some(NumberSuffix::BigInt)),
                b'F' => (&text[..text.len() - 1], Some(NumberSuffix::Float)),
                b'D' => (&text[..text.len() - 1], Some(NumberSuffix::Double)),
                _ => (text, None),
            }
        };
    Literal::Number(digits.to_string(), suffix)
}
