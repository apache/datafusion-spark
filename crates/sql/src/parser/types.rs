// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Data types, following Spark's `dataType` rule.

use super::{PResult, Parser};
use crate::ast::{DataType, IntervalUnit, StructField};
use crate::lexer::TokenKind;

impl Parser<'_> {
    /// Parses a data type such as `INT`, `DECIMAL(10, 2)` or
    /// `STRUCT<a: INT, b: ARRAY<STRING>>`.
    pub fn parse_data_type(&mut self) -> PResult<DataType> {
        self.nested(Parser::parse_data_type_inner)
    }

    fn parse_data_type_inner(&mut self) -> PResult<DataType> {
        let token = self.peek();
        if token.kind != TokenKind::Word {
            return Err(self.expected("a data type"));
        }
        self.advance();
        let name = token.text.to_ascii_uppercase();
        Ok(match name.as_str() {
            "BOOLEAN" => DataType::Boolean,
            "TINYINT" | "BYTE" => DataType::TinyInt,
            "SMALLINT" | "SHORT" => DataType::SmallInt,
            "INT" | "INTEGER" => DataType::Int,
            "BIGINT" | "LONG" => DataType::BigInt,
            "FLOAT" | "REAL" => DataType::Float,
            "DOUBLE" => {
                self.eat_keyword("PRECISION");
                DataType::Double
            }
            "DECIMAL" | "DEC" | "NUMERIC" => {
                let (mut precision, mut scale) = (None, None);
                if self.eat_op("(") {
                    precision = Some(self.parse_type_size::<u8>("precision")?);
                    if self.eat_op(",") {
                        scale = Some(self.parse_scale()?);
                    }
                    self.expect_op(")")?;
                }
                DataType::Decimal { precision, scale }
            }
            "STRING" => {
                let collation = if self.eat_keyword("COLLATE") {
                    Some(self.parse_collation_name()?)
                } else {
                    None
                };
                DataType::String { collation }
            }
            "CHAR" | "CHARACTER" | "VARCHAR" => {
                self.expect_op("(")?;
                let len = self.parse_type_size::<u32>("length")?;
                self.expect_op(")")?;
                if name == "VARCHAR" {
                    DataType::Varchar(len)
                } else {
                    DataType::Char(len)
                }
            }
            "BINARY" => DataType::Binary,
            "DATE" => DataType::Date,
            "TIMESTAMP" => DataType::Timestamp,
            "TIMESTAMP_NTZ" => DataType::TimestampNtz,
            "TIMESTAMP_LTZ" => DataType::TimestampLtz,
            "TIME" => {
                let precision = if self.eat_op("(") {
                    let precision = self.parse_type_size::<u8>("precision")?;
                    self.expect_op(")")?;
                    Some(precision)
                } else {
                    None
                };
                DataType::Time(precision)
            }
            "VARIANT" => DataType::Variant,
            "VOID" | "NULL" => DataType::Void,
            "INTERVAL" => {
                let Some(from) = self.parse_interval_unit() else {
                    return Ok(DataType::CalendarInterval);
                };
                let to = if self.eat_keyword("TO") {
                    Some(
                        self.parse_interval_unit()
                            .ok_or_else(|| self.expected("an interval unit"))?,
                    )
                } else {
                    None
                };
                check_interval_type(self, from, to)?;
                DataType::Interval { from, to }
            }
            "ARRAY" => {
                self.expect_op("<")?;
                let element = self.parse_data_type()?;
                self.expect_op(">")?;
                DataType::Array(Box::new(element))
            }
            "MAP" => {
                self.expect_op("<")?;
                let key = self.parse_data_type()?;
                self.expect_op(",")?;
                let value = self.parse_data_type()?;
                self.expect_op(">")?;
                DataType::Map(Box::new(key), Box::new(value))
            }
            "STRUCT" => {
                if self.eat_op("<>") {
                    return Ok(DataType::Struct(vec![]));
                }
                self.expect_op("<")?;
                if self.eat_op(">") {
                    return Ok(DataType::Struct(vec![]));
                }
                let fields = self.parse_comma_separated(Parser::parse_struct_field)?;
                self.expect_op(">")?;
                DataType::Struct(fields)
            }
            _ => {
                return Err(super::ParseError::new(
                    format!("Unsupported data type '{}'", token.text),
                    token.span,
                ));
            }
        })
    }

    /// Parses `name [:] type [NOT NULL] [COMMENT 'text']` in a struct type.
    pub fn parse_struct_field(&mut self) -> PResult<StructField> {
        let name = self.parse_ident()?;
        self.eat_op(":");
        let data_type = self.parse_data_type()?;
        let not_null = self.eat_keywords(&["NOT", "NULL"]);
        let comment = if self.eat_keyword("COMMENT") {
            Some(self.parse_string()?)
        } else {
            None
        };
        Ok(StructField {
            name,
            data_type,
            not_null,
            comment,
        })
    }

    fn parse_type_size<T: std::str::FromStr>(&mut self, what: &str) -> PResult<T> {
        let token = self.peek();
        if token.kind == TokenKind::Number
            && let Ok(value) = token.text.parse::<T>()
        {
            self.advance();
            return Ok(value);
        }
        Err(self.expected(&format!("a {what}")))
    }

    fn parse_scale(&mut self) -> PResult<i8> {
        let negative = self.eat_op("-");
        let scale = self.parse_type_size::<i8>("scale")?;
        Ok(if negative { -scale } else { scale })
    }
}

/// Spark has two families of interval types: year-month (`YEAR`, `MONTH`)
/// and day-time (`DAY` to `SECOND`). A range must stay within one family and
/// go from a larger unit to a smaller one.
fn check_interval_type(
    parser: &Parser<'_>,
    from: IntervalUnit,
    to: Option<IntervalUnit>,
) -> PResult<()> {
    use IntervalUnit::*;
    let year_month = |u| matches!(u, Year | Month);
    let day_time = |u| matches!(u, Day | Hour | Minute | Second);
    let valid = match to {
        None => year_month(from) || day_time(from),
        Some(to) => {
            from < to
                && ((year_month(from) && year_month(to))
                    || (day_time(from) && day_time(to)))
        }
    };
    if valid {
        Ok(())
    } else {
        Err(parser.error("Invalid interval type"))
    }
}
