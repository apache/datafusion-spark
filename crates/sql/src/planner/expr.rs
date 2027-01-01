// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Expressions.

use std::cell::OnceCell;
use std::sync::Arc;

use arrow::datatypes::{DataType, FieldRef, IntervalMonthDayNano, TimeUnit};
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::{
    Column, DFSchema, Result, ScalarValue, Spans, internal_datafusion_err, internal_err,
    not_impl_err, plan_datafusion_err, plan_err,
};
use datafusion_expr::arguments::{ArgumentName, resolve_function_arguments};
use datafusion_expr::expr::{
    AggregateFunction, Exists, HigherOrderFunction, InList, InSubquery, Lambda,
    LambdaVariable, Like, NullTreatment, Placeholder, ScalarFunction, WindowFunction,
    WindowFunctionParams,
};
use datafusion_expr::planner::{
    ContextProvider, PlannerResult, RawAggregateExpr, RawBinaryExpr, RawScalarExpr,
    RawWindowExpr,
};
use datafusion_expr::sqlparser::ast::BinaryOperator;
use datafusion_expr::type_coercion::binary::BinaryTypeCoercer;
use datafusion_expr::type_coercion::functions::value_fields_with_higher_order_udf;
use datafusion_expr::utils::COUNT_STAR_EXPANSION;
use datafusion_expr::{
    Between, BinaryExpr, Case, Expr, ExprSchemable, LambdaParametersProgress, Operator,
    SortExpr, Subquery, ValueOrLambda, WindowFrame, WindowFrameBound, WindowFrameUnits,
    WindowFunctionDefinition, cast, lit, try_cast,
};

use super::coercion::{
    unify_rows, value_type, widen_decimal_float, widen_function_arguments,
    widen_in_subquery, widen_pair,
};
use super::using::{QualifiedField, is_internal, relation_fields, visible_fields};
use super::utils::{
    Lookup, column_expr, lookup_column, qualifier_matches, select_output,
};
use super::{PlannerContext, SparkSqlPlanner, literal};
use crate::ast::{
    self, BinaryOp, CastKind, FrameBound, FunctionArg, Ident, IsTest, LikePattern,
    LikeQuantifier, Literal, TrimSide, UnaryOp, WindowRef,
};

/// The largest value that `LIKE ANY` or `LIKE ALL` with several patterns
/// copies into each pattern.
const MAX_LIKE_VALUE_NODES: usize = 256;

/// Functions Spark lets you call without parentheses. A column of the same
/// name takes precedence, as in Spark.
const NILADIC_FUNCTIONS: &[(&str, &str)] = &[
    ("current_date", "current_date"),
    ("current_timestamp", "current_timestamp"),
    ("current_user", "current_user"),
    ("user", "current_user"),
    ("session_user", "current_user"),
];

/// The type that Spark's function of this name casts to: `int(x)` is
/// `CAST(x AS INT)`. Only these types have one.
fn cast_function_type(name: &str) -> Option<ast::DataType> {
    use ast::DataType::*;
    Some(match name {
        "boolean" => Boolean,
        "tinyint" => TinyInt,
        "smallint" => SmallInt,
        "int" => Int,
        "bigint" => BigInt,
        "float" => Float,
        "double" => Double,
        "decimal" => Decimal {
            precision: None,
            scale: None,
        },
        "date" => Date,
        "time" => Time(None),
        "timestamp" => Timestamp,
        "binary" => Binary,
        "string" => String { collation: None },
        _ => return None,
    })
}

/// The argument and type of a call such as `int(x)`.
pub(crate) fn as_cast(function: &ast::Function) -> Option<(&ast::Expr, ast::DataType)> {
    let [name] = function.name.0.as_slice() else {
        return None;
    };
    let data_type = cast_function_type(&name.value.to_lowercase())?;
    match function.args.as_slice() {
        [FunctionArg::Unnamed(arg)] if !matches!(arg, ast::Expr::Lambda { .. }) => {
            Some((arg, data_type))
        }
        _ => None,
    }
}

impl<S: ContextProvider> SparkSqlPlanner<'_, S> {
    /// Plans an expression against `schema`.
    pub(crate) fn plan_expr(
        &self,
        expr: &ast::Expr,
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        let expr = self.plan_expr_inner(expr, schema, ctx)?;
        let (expr, _) = expr.infer_placeholder_types(schema)?;
        Ok(expr)
    }

    #[cfg_attr(feature = "recursive_protection", recursive::recursive)]
    fn plan_expr_inner(
        &self,
        expr: &ast::Expr,
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        match expr {
            ast::Expr::Identifier(ident) => self.plan_identifier(ident, schema, ctx),
            ast::Expr::CompoundIdentifier(parts) => {
                self.plan_compound_identifier(parts, schema, ctx)
            }
            ast::Expr::Literal(literal) => self.plan_literal(literal, false),
            ast::Expr::TypedLiteral { data_type, value } => {
                let data_type = self.convert_data_type(data_type)?;
                Ok(cast(lit(value.clone()), data_type))
            }
            ast::Expr::Interval(interval) => Ok(lit(literal::interval(interval)?)),
            ast::Expr::Parameter(parameter) => {
                let id = match parameter {
                    ast::Parameter::Positional(index) => format!("${}", index + 1),
                    ast::Parameter::Named(name) => format!("${name}"),
                };
                Ok(Expr::Placeholder(Placeholder::new_with_field(id, None)))
            }
            ast::Expr::Unary { op, expr } => self.plan_unary(*op, expr, schema, ctx),
            ast::Expr::Binary { .. } => self.plan_binary_chain(expr, schema, ctx),
            ast::Expr::Nested(expr) => self.plan_expr_inner(expr, schema, ctx),
            ast::Expr::Row(items) => {
                let fields = items
                    .iter()
                    .enumerate()
                    .map(|(i, (expr, alias))| {
                        let name = struct_field_name(expr, alias.as_ref(), i);
                        Ok((name, self.plan_expr_inner(expr, schema, ctx)?))
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.named_struct(fields)
            }
            ast::Expr::Struct(items) => self.plan_struct(items, schema, ctx),
            ast::Expr::Is {
                expr,
                negated,
                test,
            } => {
                let expr = Box::new(self.plan_expr_inner(expr, schema, ctx)?);
                Ok(match (test, negated) {
                    (IsTest::Null, false) => Expr::IsNull(expr),
                    (IsTest::Null, true) => Expr::IsNotNull(expr),
                    (IsTest::True, false) => Expr::IsTrue(expr),
                    (IsTest::True, true) => Expr::IsNotTrue(expr),
                    (IsTest::False, false) => Expr::IsFalse(expr),
                    (IsTest::False, true) => Expr::IsNotFalse(expr),
                    (IsTest::Unknown, false) => Expr::IsUnknown(expr),
                    (IsTest::Unknown, true) => Expr::IsNotUnknown(expr),
                })
            }
            ast::Expr::IsDistinctFrom {
                left,
                right,
                negated,
            } => {
                let op = if *negated {
                    Operator::IsNotDistinctFrom
                } else {
                    Operator::IsDistinctFrom
                };
                let [left, right] =
                    self.plan_compared([&**left, &**right], schema, ctx)?;
                Ok(widened_binary(left, op, right, schema))
            }
            ast::Expr::Between {
                expr,
                negated,
                low,
                high,
            } => {
                let operands =
                    self.plan_compared([&**expr, &**low, &**high], schema, ctx)?;
                let [expr, low, high]: [Expr; 3] =
                    widen_decimal_float(operands.to_vec(), schema)
                        .try_into()
                        .expect("three operands");
                Ok(Expr::Between(Between::new(
                    Box::new(expr),
                    *negated,
                    Box::new(low),
                    Box::new(high),
                )))
            }
            ast::Expr::InList {
                expr,
                list,
                negated,
            } => self.plan_in_list(expr, list, *negated, schema, ctx),
            ast::Expr::InSubquery {
                expr,
                subquery,
                negated,
            } => {
                if matches!(**expr, ast::Expr::Row(_)) {
                    return not_impl_err!(
                        "A row value with IN (subquery) is not supported"
                    );
                }
                let expr = self.plan_expr_inner(expr, schema, ctx)?;
                let mut subquery = self.plan_subquery(subquery, schema, ctx)?;
                if subquery.subquery.schema().fields().len() != 1 {
                    return plan_err!("The IN subquery must return exactly one column");
                }
                let (expr, plan) =
                    widen_in_subquery(expr, Arc::clone(&subquery.subquery), schema)?;
                subquery.subquery = plan;
                Ok(Expr::InSubquery(InSubquery::new(
                    Box::new(expr),
                    subquery,
                    *negated,
                )))
            }
            ast::Expr::Like {
                expr,
                negated,
                case_insensitive,
                pattern,
                escape,
            } => self.plan_like(
                expr,
                *negated,
                *case_insensitive,
                pattern,
                escape.as_deref(),
                schema,
                ctx,
            ),
            ast::Expr::RLike {
                expr,
                negated,
                pattern,
            } => {
                let args = vec![
                    self.plan_expr_inner(expr, schema, ctx)?,
                    self.plan_expr_inner(pattern, schema, ctx)?,
                ];
                let matched = self
                    .call_first_function(&["rlike", "regexp_like"], args)
                    .ok_or_else(|| {
                    plan_datafusion_err!("RLIKE requires a regexp_like function")
                })?;
                Ok(if *negated {
                    Expr::Not(Box::new(matched))
                } else {
                    matched
                })
            }
            ast::Expr::Case {
                operand,
                conditions,
                else_result,
            } => {
                let operand = operand
                    .as_ref()
                    .map(|e| self.plan_comparand(e, schema, ctx).map(Box::new))
                    .transpose()?;
                let when_then = conditions
                    .iter()
                    .map(|(when, then)| {
                        Ok((
                            Box::new(self.plan_comparand(when, schema, ctx)?),
                            Box::new(self.plan_expr_inner(then, schema, ctx)?),
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let else_result = else_result
                    .as_ref()
                    .map(|e| self.plan_expr_inner(e, schema, ctx).map(Box::new))
                    .transpose()?;
                let (operand, when_then, else_result) =
                    widen_case(operand, when_then, else_result, schema);
                Ok(Expr::Case(Case::new(operand, when_then, else_result)))
            }
            ast::Expr::Cast {
                kind,
                expr,
                data_type,
            } => {
                let expr = self.plan_expr_inner(expr, schema, ctx)?;
                let data_type = self.convert_data_type(data_type)?;
                Ok(match kind {
                    CastKind::Cast | CastKind::DoubleColon => cast(expr, data_type),
                    CastKind::TryCast => try_cast(expr, data_type),
                })
            }
            ast::Expr::Function(function) => self.plan_function(function, schema, ctx),
            ast::Expr::Lambda { .. } => {
                plan_err!(
                    "A lambda function can only be an argument of a higher-order function"
                )
            }
            ast::Expr::Exists(query) => Ok(Expr::Exists(Exists {
                subquery: self.plan_subquery(query, schema, ctx)?,
                negated: false,
            })),
            ast::Expr::Subquery(query) => {
                let subquery = self.plan_subquery(query, schema, ctx)?;
                if subquery.subquery.schema().fields().len() != 1 {
                    return plan_err!("A scalar subquery must return exactly one column");
                }
                Ok(Expr::ScalarSubquery(subquery))
            }
            ast::Expr::Subscript { expr, index } => {
                let base = self.plan_expr_inner(expr, schema, ctx)?;
                let index = self.plan_expr_inner(index, schema, ctx)?;
                self.plan_subscript(base, index, schema)
            }
            ast::Expr::Field { expr, field } => {
                let base = self.plan_expr_inner(expr, schema, ctx)?;
                self.field_access(base, &field.value, schema)
            }
            ast::Expr::Extract { field, expr } => {
                let args = vec![
                    lit(field.value.to_lowercase()),
                    self.plan_expr_inner(expr, schema, ctx)?,
                ];
                self.plan_special_form(
                    "EXTRACT",
                    args,
                    |p, a| p.plan_extract(a),
                    &["date_part"],
                )
            }
            ast::Expr::Substring { expr, start, len } => {
                let mut args = vec![
                    self.plan_expr_inner(expr, schema, ctx)?,
                    self.plan_expr_inner(start, schema, ctx)?,
                ];
                if let Some(len) = len {
                    args.push(self.plan_expr_inner(len, schema, ctx)?);
                }
                self.plan_special_form(
                    "SUBSTRING",
                    args,
                    |p, a| p.plan_substring(a),
                    &["substring", "substr"],
                )
            }
            ast::Expr::Position { needle, haystack } => {
                let haystack = self.plan_expr_inner(haystack, schema, ctx)?;
                let needle = self.plan_expr_inner(needle, schema, ctx)?;
                self.plan_special_form(
                    "POSITION",
                    vec![haystack, needle],
                    |p, a| p.plan_position(a),
                    &["strpos"],
                )
            }
            ast::Expr::Overlay {
                expr,
                replace,
                start,
                len,
            } => {
                let mut args = vec![
                    self.plan_expr_inner(expr, schema, ctx)?,
                    self.plan_expr_inner(replace, schema, ctx)?,
                    self.plan_expr_inner(start, schema, ctx)?,
                ];
                if let Some(len) = len {
                    args.push(self.plan_expr_inner(len, schema, ctx)?);
                }
                self.plan_special_form(
                    "OVERLAY",
                    args,
                    |p, a| p.plan_overlay(a),
                    &["overlay"],
                )
            }
            ast::Expr::Trim { side, chars, expr } => {
                let mut args = vec![self.plan_expr_inner(expr, schema, ctx)?];
                if let Some(chars) = chars {
                    args.push(self.plan_expr_inner(chars, schema, ctx)?);
                }
                let name = match side {
                    None | Some(TrimSide::Both) => "btrim",
                    Some(TrimSide::Leading) => "ltrim",
                    Some(TrimSide::Trailing) => "rtrim",
                };
                self.call_function(name, args).ok_or_else(|| {
                    plan_datafusion_err!("TRIM requires the {name} function")
                })
            }
            ast::Expr::Collate { .. } => not_impl_err!("COLLATE is not supported"),
            ast::Expr::SemiStructuredExtract { expr, path } => {
                let base = self.plan_expr_inner(expr, schema, ctx)?;
                let path = if path.starts_with('[') {
                    format!("${path}")
                } else {
                    format!("$.{path}")
                };
                self.call_function("variant_get", vec![base, lit(path)])
                    .ok_or_else(|| {
                        plan_datafusion_err!(
                            "The `expr:path` operator requires a variant_get function, which is not registered"
                        )
                    })
            }
            ast::Expr::Extension(node) => {
                let planned = self.with_extension_context(ctx, |ext, p| {
                    ext.plan_expr(node, schema, p)
                })?;
                planned.ok_or_else(|| {
                    plan_datafusion_err!(
                        "No planner extension can plan the expression {node}"
                    )
                })
            }
        }
    }

    pub(crate) fn plan_literal(&self, literal: &Literal, negative: bool) -> Result<Expr> {
        Ok(lit(match literal {
            Literal::Null => ScalarValue::Null,
            Literal::Boolean(b) => ScalarValue::Boolean(Some(*b)),
            Literal::Number(digits, suffix) => {
                literal::number(digits, *suffix, negative)?
            }
            Literal::String(s) => ScalarValue::Utf8(Some(s.clone())),
            Literal::HexString(hex) => literal::hex_string(hex)?,
        }))
    }

    fn plan_unary(
        &self,
        op: UnaryOp,
        expr: &ast::Expr,
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        match op {
            UnaryOp::Minus => {
                if let ast::Expr::Literal(literal @ Literal::Number(..)) = expr {
                    return self.plan_literal(literal, true);
                }
                if let ast::Expr::Interval(interval) = expr {
                    return Ok(lit(literal::negate_interval(literal::interval(
                        interval,
                    )?)?));
                }
                let arg = self.plan_expr_inner(expr, schema, ctx)?;
                // Spark's function checks for overflow in ANSI mode.
                if arg.get_type(schema).is_ok_and(|t| t.is_numeric())
                    && let Some(negative) =
                        self.call_function("negative", vec![arg.clone()])
                {
                    return Ok(negative);
                }
                Ok(Expr::Negative(Box::new(arg)))
            }
            UnaryOp::Plus => self.plan_expr_inner(expr, schema, ctx),
            UnaryOp::Not => Ok(Expr::Not(Box::new(
                self.plan_expr_inner(expr, schema, ctx)?,
            ))),
            UnaryOp::BitwiseNot => {
                let arg = self.plan_expr_inner(expr, schema, ctx)?;
                self.call_function("bitwise_not", vec![arg]).ok_or_else(|| {
                    plan_datafusion_err!("`~` requires the bitwise_not function")
                })
            }
        }
    }

    /// Plans a chain of operators such as `a + b + c` from its first operand
    /// up, carrying the type of each result to the next operator. Computing a
    /// type walks the whole operand, which would be quadratic.
    fn plan_binary_chain(
        &self,
        expr: &ast::Expr,
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        let mut operations = vec![];
        let mut first = expr;
        while let ast::Expr::Binary { left, op, right } = first {
            operations.push((*op, right.as_ref()));
            first = left;
        }
        let mut operations = operations.into_iter().rev();
        let Some((op, second)) = operations.next() else {
            return internal_err!("{expr} is not a binary expression");
        };
        let [left, right] = self.plan_compared([first, second], schema, ctx)?;
        let mut left = Operand::new(left, first);
        left = self.plan_binary(left, op, Operand::new(right, second), schema)?;
        for (op, right) in operations {
            let right = Operand::new(self.plan_expr_inner(right, schema, ctx)?, right);
            left = self.plan_binary(left, op, right, schema)?;
        }
        Ok(left.expr)
    }

    /// Plans an operand of a comparison. Spark compares structs by position,
    /// but DataFusion matches their fields by name if both have the same names,
    /// so a row such as `(b, a)` does not use the names of its columns here.
    fn plan_comparand(
        &self,
        operand: &ast::Expr,
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        match as_row(operand) {
            Some(row) => {
                let values = self.plan_row_fields(row, schema, ctx)?;
                self.positional_struct(values)
            }
            None => self.plan_expr_inner(operand, schema, ctx),
        }
    }

    /// Applies [`Self::plan_comparand`] to each operand.
    fn plan_compared<const N: usize>(
        &self,
        operands: [&ast::Expr; N],
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<[Expr; N]> {
        let planned = operands
            .into_iter()
            .map(|operand| self.plan_comparand(operand, schema, ctx))
            .collect::<Result<Vec<_>>>()?;
        <[Expr; N]>::try_from(planned)
            .map_err(|_| internal_datafusion_err!("wrong number of operands"))
    }

    fn plan_binary(
        &self,
        left: Operand,
        op: BinaryOp,
        right: Operand,
        schema: &DFSchema,
    ) -> Result<Operand> {
        let (left, right) = match self.plan_arithmetic(left, op, right, schema)? {
            PlannerResult::Planned(expr) => return Ok(Operand::from(expr)),
            PlannerResult::Original(operands) => operands,
        };
        let integral = |operand: &Operand| {
            operand.data_type(schema).is_some_and(DataType::is_integer)
        };
        let operator = match op {
            BinaryOp::Plus => Operator::Plus,
            BinaryOp::Minus => Operator::Minus,
            BinaryOp::Multiply => Operator::Multiply,
            BinaryOp::Divide => {
                // Spark's `/` on integers is fractional division.
                if integral(&left) && integral(&right) {
                    return Ok(Operand::from(binary(
                        cast(left.expr, DataType::Float64),
                        Operator::Divide,
                        cast(right.expr, DataType::Float64),
                    )));
                }
                Operator::Divide
            }
            BinaryOp::IntegerDivide => {
                if integral(&left) && integral(&right) {
                    return Ok(Operand::from(binary(
                        cast(left.expr, DataType::Int64),
                        Operator::Divide,
                        cast(right.expr, DataType::Int64),
                    )));
                }
                return Ok(Operand::from(cast(
                    binary(left.expr, Operator::Divide, right.expr),
                    DataType::Int64,
                )));
            }
            BinaryOp::Modulo => Operator::Modulo,
            BinaryOp::StringConcat => {
                let (left, right) = (left.expr, right.expr);
                return Ok(Operand::from(
                    self.call_function("concat", vec![left.clone(), right.clone()])
                        .unwrap_or_else(|| binary(left, Operator::StringConcat, right)),
                ));
            }
            BinaryOp::Eq => Operator::Eq,
            BinaryOp::NotEq => Operator::NotEq,
            BinaryOp::Lt => Operator::Lt,
            BinaryOp::LtEq => Operator::LtEq,
            BinaryOp::Gt => Operator::Gt,
            BinaryOp::GtEq => Operator::GtEq,
            BinaryOp::NullSafeEq => Operator::IsNotDistinctFrom,
            BinaryOp::And => Operator::And,
            BinaryOp::Or => Operator::Or,
            BinaryOp::BitwiseAnd => Operator::BitwiseAnd,
            BinaryOp::BitwiseOr => Operator::BitwiseOr,
            BinaryOp::BitwiseXor => Operator::BitwiseXor,
            BinaryOp::ShiftLeft | BinaryOp::ShiftRight | BinaryOp::ShiftRightUnsigned => {
                let (name, fallback) = match op {
                    BinaryOp::ShiftLeft => {
                        ("shiftleft", Some(Operator::BitwiseShiftLeft))
                    }
                    BinaryOp::ShiftRight => {
                        ("shiftright", Some(Operator::BitwiseShiftRight))
                    }
                    _ => ("shiftrightunsigned", None),
                };
                let (left, right) = (left.expr, right.expr);
                if let Some(expr) =
                    self.call_function(name, vec![left.clone(), right.clone()])
                {
                    return Ok(Operand::from(expr));
                }
                return match fallback {
                    Some(operator) => Ok(Operand::from(binary(left, operator, right))),
                    None => plan_err!("`>>>` requires the shiftrightunsigned function"),
                };
            }
        };
        // The operands of arithmetic are widened already.
        let (left, right) = match op {
            BinaryOp::Eq
            | BinaryOp::NotEq
            | BinaryOp::Lt
            | BinaryOp::LtEq
            | BinaryOp::Gt
            | BinaryOp::GtEq
            | BinaryOp::NullSafeEq => widen_operands(left, right, schema),
            _ => (left, right),
        };
        Ok(Operand::binary(left, operator, right, schema))
    }

    /// Offers arithmetic to the session's `ExprPlanner`s, as DataFusion's SQL
    /// planner does, so that they can plan it with Spark's functions.
    fn plan_arithmetic(
        &self,
        left: Operand,
        op: BinaryOp,
        right: Operand,
        schema: &DFSchema,
    ) -> Result<PlannerResult<(Operand, Operand)>> {
        let op = match op {
            BinaryOp::Plus => BinaryOperator::Plus,
            BinaryOp::Minus => BinaryOperator::Minus,
            BinaryOp::Multiply => BinaryOperator::Multiply,
            BinaryOp::Divide => BinaryOperator::Divide,
            BinaryOp::Modulo => BinaryOperator::Modulo,
            _ => return Ok(PlannerResult::Original((left, right))),
        };
        // The planners need the types, which a parameter may not have yet.
        if left.data_type(schema).is_none() || right.data_type(schema).is_none() {
            return Ok(PlannerResult::Original((left, right)));
        }
        let (left, right) = widen_operands(left, right, schema);
        let (left, right) = match self.plan_datetime(left, &op, right, schema)? {
            PlannerResult::Planned(operand) => {
                return Ok(PlannerResult::Planned(operand));
            }
            PlannerResult::Original(operands) => operands,
        };
        let types = (left.data_type, right.data_type);
        let mut raw = RawBinaryExpr {
            op,
            left: left.expr,
            right: right.expr,
        };
        for planner in self.context.get_expr_planners() {
            match planner.plan_binary_op(raw, schema)? {
                PlannerResult::Planned(expr) => {
                    return Ok(PlannerResult::Planned(expr));
                }
                PlannerResult::Original(original) => raw = original,
            }
        }
        let operand = |expr, data_type| Operand {
            expr,
            data_type,
            is_day_interval: None,
        };
        Ok(PlannerResult::Original((
            operand(raw.left, types.0),
            operand(raw.right, types.1),
        )))
    }

    /// Plans the additions and subtractions of dates, timestamps and day-time
    /// intervals where DataFusion's result differs from Spark's.
    fn plan_datetime(
        &self,
        left: Operand,
        op: &BinaryOperator,
        right: Operand,
        schema: &DFSchema,
    ) -> Result<PlannerResult<(Operand, Operand)>> {
        use DataType::{Date32, Duration, Timestamp};
        let operator = match op {
            BinaryOperator::Plus => Operator::Plus,
            BinaryOperator::Minus => Operator::Minus,
            _ => return Ok(PlannerResult::Original((left, right))),
        };
        let types = (left.data_type(schema), right.data_type(schema));
        let (datetime, interval) = match types {
            (Some(Date32), Some(Date32)) if operator == Operator::Minus => {
                // An interval in Spark, and a number of days in DataFusion.
                let timestamp = |e| cast(e, Timestamp(TimeUnit::Microsecond, None));
                return Ok(PlannerResult::Planned(binary(
                    timestamp(left.expr),
                    operator,
                    timestamp(right.expr),
                )));
            }
            (Some(Date32 | Timestamp(_, Some(_))), Some(Duration(_))) => (left, right),
            (Some(Duration(_)), Some(Date32 | Timestamp(_, Some(_))))
                if operator == Operator::Plus =>
            {
                (right, left)
            }
            _ => return Ok(PlannerResult::Original((left, right))),
        };
        let literal = match &interval.expr {
            Expr::Literal(ScalarValue::DurationMicrosecond(Some(micros)), _) => {
                Some(*micros)
            }
            _ => None,
        };
        let mut start = datetime.expr.clone();
        let mut time_zone = self.session_time_zone();
        match (
            datetime.data_type(schema),
            interval.is_day_interval,
            literal,
        ) {
            (Some(Timestamp(_, Some(tz))), ..) => time_zone = Arc::clone(tz),
            (_, Some(true), Some(micros)) => {
                let days = i32::try_from(micros / literal::MICROS_PER_DAY as i64)
                    .map_err(|_| plan_datafusion_err!("Interval is out of range"))?;
                return Ok(PlannerResult::Planned(binary(
                    datetime.expr,
                    operator,
                    lit(days),
                )));
            }
            (_, Some(false), Some(_)) => {
                let timestamp =
                    Timestamp(TimeUnit::Microsecond, Some(Arc::clone(&time_zone)));
                start = cast(start, timestamp);
            }
            _ => {
                return not_impl_err!(
                    "Adding a day-time interval that is not a literal to a DATE is not supported"
                );
            }
        }
        // Spark adds whole days in local time, which are not all 24 hours long.
        let interval = match literal {
            Some(micros) => {
                let day = literal::MICROS_PER_DAY as i64;
                let days = i32::try_from(micros / day)
                    .map_err(|_| plan_datafusion_err!("Interval is out of range"))?;
                lit(ScalarValue::IntervalMonthDayNano(Some(
                    IntervalMonthDayNano::new(0, days, micros % day * 1_000),
                )))
            }
            None if has_fixed_offset(&time_zone) => interval.expr,
            None => {
                return not_impl_err!(
                    "Adding a day-time interval that is not a literal to a TIMESTAMP is not supported in the time zone {time_zone}"
                );
            }
        };
        Ok(PlannerResult::Planned(binary(start, operator, interval)))
    }

    fn plan_in_list(
        &self,
        expr: &ast::Expr,
        list: &[ast::Expr],
        negated: bool,
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        // `(a, b) IN ((1, 2), (3, 4))` compares structs. A struct is not null
        // even where a field is, and null fields are equal. Each field has one
        // type across all the rows.
        if let Some(left) = as_row(expr) {
            let mut rows = vec![self.plan_row_fields(left, schema, ctx)?];
            for item in list {
                let Some(right) = as_row(item) else {
                    return plan_err!("IN list items must be rows like the value {expr}");
                };
                if right.len() != left.len() {
                    return plan_err!(
                        "IN list row {item} has a different number of fields than {expr}"
                    );
                }
                rows.push(self.plan_row_fields(right, schema, ctx)?);
            }
            // The names of the fields do not matter.
            let mut structs = unify_rows(rows, schema)
                .into_iter()
                .map(|row| self.positional_struct(row))
                .collect::<Result<Vec<_>>>()?;
            let list = structs.split_off(1);
            let expr = structs.pop().expect("the tested row");
            return Ok(Expr::InList(InList::new(Box::new(expr), list, negated)));
        }
        let mut operands = vec![self.plan_expr_inner(expr, schema, ctx)?];
        for e in list {
            operands.push(self.plan_expr_inner(e, schema, ctx)?);
        }
        let mut operands = widen_decimal_float(operands, schema);
        let list = operands.split_off(1);
        let expr = operands.pop().expect("the tested value");
        Ok(Expr::InList(InList::new(Box::new(expr), list, negated)))
    }

    fn plan_row_fields(
        &self,
        row: &[(ast::Expr, Option<Ident>)],
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Vec<Expr>> {
        row.iter()
            .map(|(e, _)| self.plan_expr_inner(e, schema, ctx))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_like(
        &self,
        expr: &ast::Expr,
        negated: bool,
        case_insensitive: bool,
        pattern: &LikePattern,
        escape: Option<&str>,
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        let escape_char = match escape {
            None => None,
            Some(s) if s.chars().count() == 1 => s.chars().next(),
            Some(s) => {
                return plan_err!("The ESCAPE string must be one character, found '{s}'");
            }
        };
        let value = self.plan_expr_inner(expr, schema, ctx)?;
        let like = |pattern: Expr, negated: bool| {
            Expr::Like(Like::new(
                negated,
                Box::new(value.clone()),
                Box::new(pattern),
                escape_char,
                case_insensitive,
            ))
        };
        match pattern {
            LikePattern::One(pattern) => {
                Ok(like(self.plan_expr_inner(pattern, schema, ctx)?, negated))
            }
            LikePattern::Quantified {
                quantifier,
                patterns,
            } => {
                if patterns.is_empty() {
                    return plan_err!("LIKE ANY, SOME and ALL need at least one pattern");
                }
                if patterns.len() > 1 {
                    // Each pattern gets its own copy of the value, which must
                    // then give the same result in all of them, and which
                    // must not grow the tree beyond what the parser allows.
                    if value.is_volatile() {
                        return not_impl_err!(
                            "LIKE {quantifier:?} with several patterns on a non-deterministic value is not supported"
                        );
                    }
                    let mut size = 0;
                    value.apply(|_| {
                        size += 1;
                        Ok(TreeNodeRecursion::Continue)
                    })?;
                    if size > MAX_LIKE_VALUE_NODES {
                        return not_impl_err!(
                            "LIKE {quantifier:?} with several patterns on a value with more than {MAX_LIKE_VALUE_NODES} nodes is not supported"
                        );
                    }
                }
                let likes = patterns
                    .iter()
                    .map(|p| Ok(like(self.plan_expr_inner(p, schema, ctx)?, negated)))
                    .collect::<Result<Vec<_>>>()?;
                Ok(match quantifier {
                    LikeQuantifier::Any | LikeQuantifier::Some => {
                        likes.into_iter().reduce(Expr::or).unwrap()
                    }
                    LikeQuantifier::All => likes.into_iter().reduce(Expr::and).unwrap(),
                })
            }
        }
    }

    fn plan_struct(
        &self,
        items: &[ast::SelectItem],
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        let mut fields = vec![];
        for item in items {
            match item {
                ast::SelectItem::Expr { expr, alias } => {
                    let planned = self.plan_expr_inner(expr, schema, ctx)?;
                    let name = struct_field_name(expr, alias.as_ref(), fields.len());
                    fields.push((name, planned));
                }
                ast::SelectItem::Wildcard(wildcard) => {
                    if !wildcard.except.is_empty() {
                        return not_impl_err!("EXCEPT in STRUCT(*) is not supported");
                    }
                    for (q, f) in
                        self.wildcard_fields(wildcard.qualifier.as_ref(), schema)?
                    {
                        fields.push((f.name().clone(), column_expr(q, f)));
                    }
                }
                ast::SelectItem::MultiAlias { .. } => {
                    return plan_err!("A STRUCT field cannot have several aliases");
                }
            }
        }
        self.named_struct(fields)
    }

    /// The fields that `*` or `t.*` expand to in `schema`.
    pub(crate) fn wildcard_fields<'s>(
        &self,
        qualifier: Option<&ast::ObjectName>,
        schema: &'s DFSchema,
    ) -> Result<Vec<QualifiedField<'s>>> {
        let Some(qualifier) = qualifier else {
            return Ok(visible_fields(schema));
        };
        let parts: Vec<String> = qualifier.0.iter().map(|p| p.value.clone()).collect();
        let fields = relation_fields(schema, |q| qualifier_matches(q, &parts));
        if fields.is_empty() {
            return plan_err!(
                "Cannot expand {qualifier}.*: no relation named {qualifier}"
            );
        }
        Ok(fields)
    }

    /// A struct whose fields are named `col1`, `col2`, ...
    fn positional_struct(&self, values: Vec<Expr>) -> Result<Expr> {
        let fields = values.into_iter().enumerate();
        self.named_struct(fields.map(|(i, e)| (format!("col{}", i + 1), e)).collect())
    }

    fn named_struct(&self, fields: Vec<(String, Expr)>) -> Result<Expr> {
        let args = fields
            .into_iter()
            .flat_map(|(name, value)| [lit(name), value])
            .collect();
        self.call_function("named_struct", args).ok_or_else(|| {
            plan_datafusion_err!("Struct values require the named_struct function")
        })
    }

    fn plan_subquery(
        &self,
        query: &ast::Query,
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Subquery> {
        let mut sub_ctx = ctx.for_subquery(Arc::new(schema.clone()));
        let plan = self.plan_query(query, &mut sub_ctx)?;
        let outer_ref_columns = plan.all_out_ref_exprs();
        Ok(Subquery {
            subquery: Arc::new(plan),
            outer_ref_columns,
            spans: Spans::new(),
        })
    }

    fn plan_subscript(&self, base: Expr, index: Expr, schema: &DFSchema) -> Result<Expr> {
        match base.get_type(schema)? {
            DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(..) => {
                let index_type = index.get_type(schema)?;
                if !index_type.is_integer() && !index_type.is_null() {
                    return plan_err!(
                        "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The index of an array must be an integer, not {index_type}"
                    );
                }
                // Spark indexes arrays from 0, DataFusion's array_element from 1.
                let index = match index {
                    Expr::Literal(ScalarValue::Int32(Some(i)), _) => {
                        lit(i64::from(i) + 1)
                    }
                    Expr::Literal(ScalarValue::Int64(Some(i)), _) => lit(i + 1),
                    other => {
                        binary(cast(other, DataType::Int64), Operator::Plus, lit(1i64))
                    }
                };
                self.call_function("array_element", vec![base, index])
                    .ok_or_else(|| {
                        plan_datafusion_err!("Array subscripts require array_element")
                    })
            }
            DataType::Map(..) => self
                .call_function("get_field", vec![base, index])
                .ok_or_else(|| plan_datafusion_err!("Map subscripts require get_field")),
            DataType::Struct(_) => match index {
                Expr::Literal(ScalarValue::Utf8(Some(name)), _) => {
                    self.field_access(base, &name, schema)
                }
                _ => plan_err!("A struct subscript must be a string literal field name"),
            },
            other => plan_err!("Cannot subscript a value of type {other}"),
        }
    }

    /// `base.name`, where `base` is a struct (fields are matched
    /// case-insensitively) or a map.
    pub(crate) fn field_access(
        &self,
        base: Expr,
        name: &str,
        schema: &DFSchema,
    ) -> Result<Expr> {
        let key = match base.get_type(schema)? {
            DataType::Struct(fields) => {
                let field = fields
                    .iter()
                    .find(|f| f.name() == name)
                    .or_else(|| {
                        fields.iter().find(|f| f.name().eq_ignore_ascii_case(name))
                    })
                    .ok_or_else(|| {
                        plan_datafusion_err!(
                            "No field named {name} in struct {base}; fields are: {}",
                            fields
                                .iter()
                                .map(|f| f.name().as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    })?;
                field.name().clone()
            }
            DataType::Map(..) => name.to_string(),
            other => {
                return plan_err!(
                    "Cannot access field {name} of {base}, which is {other}"
                );
            }
        };
        self.call_function("get_field", vec![base, lit(key)])
            .ok_or_else(|| {
                plan_datafusion_err!("Field access requires the get_field function")
            })
    }

    /// Calls `name` if it is a registered scalar function.
    pub(crate) fn call_function(&self, name: &str, args: Vec<Expr>) -> Option<Expr> {
        self.context
            .get_function_meta(name)
            .map(|func| Expr::ScalarFunction(ScalarFunction::new_udf(func, args)))
    }

    fn call_first_function(&self, names: &[&str], args: Vec<Expr>) -> Option<Expr> {
        names
            .iter()
            .find_map(|name| self.call_function(name, args.clone()))
    }

    /// Plans syntax that DataFusion's [`ExprPlanner`]s may handle, such as
    /// `EXTRACT`, falling back to calling one of `functions`.
    ///
    /// [`ExprPlanner`]: datafusion_expr::planner::ExprPlanner
    fn plan_special_form(
        &self,
        what: &str,
        mut args: Vec<Expr>,
        plan: impl Fn(
            &dyn datafusion_expr::planner::ExprPlanner,
            Vec<Expr>,
        ) -> Result<PlannerResult<Vec<Expr>>>,
        functions: &[&str],
    ) -> Result<Expr> {
        for planner in self.context.get_expr_planners() {
            match plan(planner.as_ref(), args)? {
                PlannerResult::Planned(expr) => return Ok(expr),
                PlannerResult::Original(original) => args = original,
            }
        }
        self.call_first_function(functions, args).ok_or_else(|| {
            plan_datafusion_err!("{what} requires one of the functions {functions:?}")
        })
    }

    // -----------------------------------------------------------------------
    // Identifiers
    // -----------------------------------------------------------------------

    fn plan_identifier(
        &self,
        ident: &Ident,
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        let name = ident.value.as_str();
        if let Some(field) = ctx.lambda_params.get(&name.to_lowercase()) {
            return Ok(Expr::LambdaVariable(LambdaVariable::new(
                name.to_lowercase(),
                Some(Arc::clone(field)),
            )));
        }
        if let Some(selected) = select_output(&ctx.select_output, name)? {
            return Ok(selected);
        }
        match lookup_column(schema, None, name) {
            Lookup::Found(q, f) => return Ok(column_expr(q, f)),
            Lookup::Ambiguous(candidates) => return ambiguous(name, &candidates),
            Lookup::NotFound => {}
        }
        if let Some(expr) = ctx.aliases.get(&name.to_lowercase()) {
            return Ok(expr.clone());
        }
        for outer in ctx.outer_schemas.iter().rev() {
            match lookup_column(outer, None, name) {
                Lookup::Found(q, f) => {
                    return Ok(Expr::OuterReferenceColumn(
                        Arc::clone(f),
                        Column::from((q, f)),
                    ));
                }
                Lookup::Ambiguous(candidates) => return ambiguous(name, &candidates),
                Lookup::NotFound => {}
            }
        }
        if !ident.quoted {
            let lower = name.to_lowercase();
            if let Some((_, function)) =
                NILADIC_FUNCTIONS.iter().find(|(n, _)| *n == lower)
                && let Some(expr) = self.call_function(function, vec![])
            {
                return Ok(expr);
            }
        }
        plan_err!(
            "Cannot resolve column `{name}`. Available columns: {}",
            available_columns(schema)
        )
    }

    fn plan_compound_identifier(
        &self,
        parts: &[Ident],
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        let names: Vec<String> = parts.iter().map(|p| p.value.clone()).collect();
        if let Some(field) = ctx.lambda_params.get(&names[0].to_lowercase()) {
            let base = Expr::LambdaVariable(LambdaVariable::new(
                names[0].to_lowercase(),
                Some(Arc::clone(field)),
            ));
            return self.nested_fields(base, &names[1..], schema);
        }
        // A field of a selected struct comes before a column of the input, but
        // not before a selected column of that name.
        let is_selected_column = ctx.select_output.iter().any(|e| {
            matches!(e, Expr::Column(c) if c.name.eq_ignore_ascii_case(&names[names.len() - 1])
                && qualifier_matches(c.relation.as_ref(), &names[..names.len() - 1]))
        });
        if !is_selected_column
            && let Some(base) = select_output(&ctx.select_output, &names[0])?
            && let Ok(field) = self.nested_fields(base, &names[1..], schema)
        {
            return Ok(field);
        }
        if let Some(expr) = self.resolve_compound(&names, schema, schema, false)? {
            return Ok(expr);
        }
        for outer in ctx.outer_schemas.iter().rev() {
            if let Some(expr) = self.resolve_compound(&names, outer, schema, true)? {
                return Ok(expr);
            }
        }
        plan_err!(
            "Cannot resolve column `{}`. Available columns: {}",
            names.join("."),
            available_columns(schema)
        )
    }

    /// Resolves `a.b.c...` in `search`: the longest prefix that is a
    /// qualified column, then fields of that column. `schema` is the schema
    /// field accesses are typed against.
    fn resolve_compound(
        &self,
        names: &[String],
        search: &DFSchema,
        schema: &DFSchema,
        outer: bool,
    ) -> Result<Option<Expr>> {
        let max_qualifier = (names.len() - 1).min(3);
        for qualifier_len in (0..=max_qualifier).rev() {
            let qualifier = &names[..qualifier_len];
            let column = &names[qualifier_len];
            let qualifier = (!qualifier.is_empty()).then_some(qualifier);
            let base = match lookup_column(search, qualifier, column) {
                Lookup::Found(q, f) if outer => {
                    Expr::OuterReferenceColumn(Arc::clone(f), Column::from((q, f)))
                }
                Lookup::Found(q, f) => column_expr(q, f),
                Lookup::Ambiguous(candidates) => {
                    return ambiguous(&names.join("."), &candidates);
                }
                Lookup::NotFound => continue,
            };
            let nested = &names[qualifier_len + 1..];
            if outer && !nested.is_empty() {
                return not_impl_err!(
                    "Fields of a correlated column such as `{}` are not supported",
                    names.join(".")
                );
            }
            return self.nested_fields(base, nested, schema).map(Some);
        }
        Ok(None)
    }

    fn nested_fields(
        &self,
        mut base: Expr,
        names: &[String],
        schema: &DFSchema,
    ) -> Result<Expr> {
        for name in names {
            base = self.field_access(base, name, schema)?;
        }
        Ok(base)
    }

    // -----------------------------------------------------------------------
    // Functions
    // -----------------------------------------------------------------------

    fn plan_function(
        &self,
        function: &ast::Function,
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        if function.name.0.len() > 1 {
            return not_impl_err!(
                "Qualified function names such as {} are not supported",
                function.name
            );
        }
        let name = function.name.0[0].value.to_lowercase();
        let null_treatment = function.ignore_nulls.map(|ignore| {
            if ignore {
                NullTreatment::IgnoreNulls
            } else {
                NullTreatment::RespectNulls
            }
        });

        // The arguments of aggregate and window functions come from the input of
        // the `SELECT`, also in its `ORDER BY`.
        let mut input_ctx;
        let ctx = if !ctx.select_output.is_empty()
            && (function.over.is_some()
                || self.context.get_aggregate_meta(&name).is_some())
        {
            input_ctx = ctx.clone();
            input_ctx.select_output.clear();
            &mut input_ctx
        } else {
            ctx
        };

        if let Some(over) = &function.over {
            return self.plan_window_function(
                &name,
                function,
                over,
                null_treatment,
                schema,
                ctx,
            );
        }

        if cast_function_type(&name).is_some() {
            let Some((arg, data_type)) = as_cast(function) else {
                return plan_err!(
                    "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION] The `{name}` requires 1 parameters but the actual number is {}.",
                    function.args.len()
                );
            };
            if function.distinct
                || function.filter.is_some()
                || !function.within_group.is_empty()
                || null_treatment.is_some()
            {
                return plan_err!(
                    "DISTINCT, FILTER, WITHIN GROUP and IGNORE NULLS are not supported for {name}"
                );
            }
            let arg = self.plan_expr_inner(arg, schema, ctx)?;
            let data_type = self.convert_data_type(&data_type)?;
            // Spark counts seconds since the epoch, and Arrow's cast counts
            // microseconds.
            if let Ok(from) = arg.get_type(schema)
                && ((is_number(&from) && is_timestamp(&data_type))
                    || (is_timestamp(&from) && is_number(&data_type)))
            {
                return not_impl_err!("{name} of {from} is not supported");
            }
            return Ok(cast(arg, data_type));
        }

        // datafusion-spark's `stack` is for `FROM`. Here it would return one
        // array, where Spark returns rows.
        if name == "stack" {
            return not_impl_err!(
                "Generators such as {name} are not supported in an expression"
            );
        }

        if name == "make_map" || name == "map" {
            let (args, _) =
                self.plan_function_args(&name, &function.args, schema, ctx)?;
            let mut args = widen_function_arguments(&name, args, schema);
            for planner in self.context.get_expr_planners() {
                match planner.plan_make_map(args)? {
                    PlannerResult::Planned(expr) => return Ok(expr),
                    PlannerResult::Original(original) => args = original,
                }
            }
        }

        if let Some(func) = self.context.get_function_meta(&name) {
            if function.distinct
                || function.filter.is_some()
                || !function.within_group.is_empty()
            {
                return plan_err!(
                    "{name} is not an aggregate function, so it cannot have DISTINCT, FILTER or WITHIN GROUP"
                );
            }
            let (args, arg_names) =
                self.plan_function_args(&name, &function.args, schema, ctx)?;
            let args = resolve_names(
                &name,
                func.signature().parameter_names.as_deref(),
                args,
                arg_names,
            )?;
            let args = widen_function_arguments(&name, args, schema);
            let mut raw = RawScalarExpr { func, args };
            for planner in self.context.get_expr_planners() {
                match planner.plan_scalar(raw, schema)? {
                    PlannerResult::Planned(expr) => return Ok(expr),
                    PlannerResult::Original(original) => raw = original,
                }
            }
            return Ok(Expr::ScalarFunction(ScalarFunction::new_udf(
                raw.func, raw.args,
            )));
        }

        if let Some(func) = self.context.get_higher_order_meta(&name) {
            return self.plan_higher_order_function(func, &function.args, schema, ctx);
        }

        if let Some(func) = self.context.get_aggregate_meta(&name) {
            if null_treatment.is_some() && !func.supports_null_handling_clause() {
                return plan_err!(
                    "IGNORE NULLS and RESPECT NULLS are not allowed for {name}"
                );
            }
            let (mut args, mut arg_names) = if is_count_star(&name, function) {
                (vec![lit(COUNT_STAR_EXPANSION)], vec![None])
            } else {
                self.plan_function_args(&name, &function.args, schema, ctx)?
            };
            let order_by = if function.within_group.is_empty() {
                vec![]
            } else {
                if !func.supports_within_group_clause() {
                    return plan_err!("WITHIN GROUP is not supported for {name}");
                }
                let sorts = self.plan_sort_exprs(&function.within_group, schema, ctx)?;
                if sorts.len() != 1 {
                    return plan_err!(
                        "WITHIN GROUP must have exactly one ORDER BY expression"
                    );
                }
                args.insert(0, sorts[0].expr.clone());
                arg_names.insert(0, None);
                sorts
            };
            let args = resolve_names(
                &name,
                func.signature().parameter_names.as_deref(),
                args,
                arg_names,
            )?;
            let filter = function
                .filter
                .as_ref()
                .map(|f| self.plan_expr_inner(f, schema, ctx).map(Box::new))
                .transpose()?;
            let mut raw = RawAggregateExpr {
                func,
                args,
                distinct: function.distinct,
                filter,
                order_by,
                null_treatment,
            };
            for planner in self.context.get_expr_planners() {
                match planner.plan_aggregate(raw)? {
                    PlannerResult::Planned(expr) => return Ok(expr),
                    PlannerResult::Original(original) => raw = original,
                }
            }
            return Ok(Expr::AggregateFunction(AggregateFunction::new_udf(
                raw.func,
                raw.args,
                raw.distinct,
                raw.filter,
                raw.order_by,
                raw.null_treatment,
            )));
        }

        if self.context.get_window_meta(&name).is_some() {
            return plan_err!("Window function {name} requires an OVER clause");
        }
        plan_err!("Unknown function `{name}`")
    }

    /// Plans function arguments. `*` expands to the columns of `schema`.
    fn plan_function_args(
        &self,
        name: &str,
        args: &[FunctionArg],
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<(Vec<Expr>, Vec<Option<ArgumentName>>)> {
        let mut exprs = vec![];
        let mut names = vec![];
        for arg in args {
            match arg {
                FunctionArg::Unnamed(ast::Expr::Lambda { .. }) => {
                    return plan_err!(
                        "{name} is not a higher-order function, so it cannot take a lambda"
                    );
                }
                FunctionArg::Unnamed(expr) => {
                    exprs.push(self.plan_expr_inner(expr, schema, ctx)?);
                    names.push(None);
                }
                FunctionArg::Named {
                    name: arg_name,
                    value,
                } => {
                    exprs.push(self.plan_expr_inner(value, schema, ctx)?);
                    names.push(Some(ArgumentName {
                        value: arg_name.value.clone(),
                        is_quoted: arg_name.quoted,
                    }));
                }
                FunctionArg::Wildcard(qualifier) => {
                    for (q, f) in self.wildcard_fields(qualifier.as_ref(), schema)? {
                        exprs.push(column_expr(q, f));
                        names.push(None);
                    }
                }
            }
        }
        Ok((exprs, names))
    }

    fn plan_window_function(
        &self,
        name: &str,
        function: &ast::Function,
        over: &WindowRef,
        null_treatment: Option<NullTreatment>,
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        if ctx.in_window_spec {
            return plan_err!(
                "A window function cannot be used in the PARTITION BY or ORDER BY of a window"
            );
        }
        let spec = self.resolve_window(over, ctx)?;
        ctx.in_window_spec = true;
        let planned: Result<_> = (|| {
            let partition_by = spec
                .partition_by
                .iter()
                .filter(|e| !matches!(e, ast::Expr::Literal(_)))
                .map(|e| self.plan_expr_inner(e, schema, ctx))
                .collect::<Result<Vec<_>>>()?;
            let order_by = self.plan_sort_exprs(&spec.order_by, schema, ctx)?;
            Ok((partition_by, order_by))
        })();
        ctx.in_window_spec = false;
        let (partition_by, mut order_by) = planned?;
        let window_frame = match &spec.frame {
            Some(frame) => {
                let frame = self.plan_window_frame(frame)?;
                frame.regularize_order_bys(&mut order_by)?;
                frame
            }
            None => WindowFrame::new((!order_by.is_empty()).then_some(false)),
        };

        let udaf = self.context.get_aggregate_meta(name);
        let func_def = match udaf {
            Some(udaf)
                if !matches!(udaf.name(), "first_value" | "last_value" | "nth_value") =>
            {
                WindowFunctionDefinition::AggregateUDF(udaf)
            }
            _ => match self.context.get_window_meta(name) {
                Some(udwf) => WindowFunctionDefinition::WindowUDF(udwf),
                None => return plan_err!("There is no window function named `{name}`"),
            },
        };
        let (args, arg_names) = if is_count_star(name, function) {
            (vec![lit(COUNT_STAR_EXPANSION)], vec![None])
        } else {
            self.plan_function_args(name, &function.args, schema, ctx)?
        };
        let param_names = match &func_def {
            WindowFunctionDefinition::AggregateUDF(f) => {
                f.signature().parameter_names.clone()
            }
            WindowFunctionDefinition::WindowUDF(f) => {
                f.signature().parameter_names.clone()
            }
        };
        let args = resolve_names(name, param_names.as_deref(), args, arg_names)?;
        let filter = function
            .filter
            .as_ref()
            .map(|f| self.plan_expr_inner(f, schema, ctx).map(Box::new))
            .transpose()?;
        let mut raw = RawWindowExpr {
            func_def,
            args,
            partition_by,
            order_by,
            window_frame,
            filter,
            null_treatment,
            distinct: function.distinct,
        };
        for planner in self.context.get_expr_planners() {
            match planner.plan_window(raw)? {
                PlannerResult::Planned(expr) => return Ok(expr),
                PlannerResult::Original(original) => raw = original,
            }
        }
        Ok(Expr::WindowFunction(Box::new(WindowFunction {
            fun: raw.func_def,
            params: WindowFunctionParams {
                args: raw.args,
                partition_by: raw.partition_by,
                order_by: raw.order_by,
                window_frame: raw.window_frame,
                filter: raw.filter,
                null_treatment: raw.null_treatment,
                distinct: raw.distinct,
            },
        })))
    }

    /// The window an `OVER` clause refers to, with named windows replaced
    /// by their definitions.
    fn resolve_window(
        &self,
        over: &WindowRef,
        ctx: &PlannerContext,
    ) -> Result<ast::WindowSpec> {
        let mut spec = match over {
            WindowRef::Named(name) => self.named_window(name, ctx)?,
            WindowRef::Spec(spec) => spec.clone(),
        };
        // `OVER (w)`, or `WINDOW w2 AS (w1)`, up to a few levels deep.
        for _ in 0..8 {
            let Some(name) = spec.name.take() else {
                return Ok(spec);
            };
            let base = self.named_window(&name, ctx)?;
            if !spec.partition_by.is_empty()
                || !spec.order_by.is_empty()
                || spec.frame.is_some()
            {
                return not_impl_err!(
                    "Refining a named window inside OVER (...) is not supported"
                );
            }
            spec = base;
        }
        plan_err!("Named windows refer to each other too deeply")
    }

    fn named_window(
        &self,
        name: &Ident,
        ctx: &PlannerContext,
    ) -> Result<ast::WindowSpec> {
        ctx.windows
            .get(&name.value.to_lowercase())
            .cloned()
            .ok_or_else(|| plan_datafusion_err!("Window {} is not defined", name.value))
    }

    fn plan_window_frame(&self, frame: &ast::WindowFrame) -> Result<WindowFrame> {
        let units = match frame.units {
            ast::FrameUnits::Rows => WindowFrameUnits::Rows,
            ast::FrameUnits::Range => WindowFrameUnits::Range,
        };
        let start = self.plan_frame_bound(&frame.start, frame.units)?;
        let end = match &frame.end {
            Some(end) => self.plan_frame_bound(end, frame.units)?,
            None => WindowFrameBound::CurrentRow,
        };
        Ok(WindowFrame::new_bounds(units, start, end))
    }

    fn plan_frame_bound(
        &self,
        bound: &FrameBound,
        units: ast::FrameUnits,
    ) -> Result<WindowFrameBound> {
        let offset = |expr: &ast::Expr| -> Result<ScalarValue> {
            match (units, expr) {
                (ast::FrameUnits::Rows, ast::Expr::Literal(Literal::Number(n, None))) => {
                    n.parse::<u64>()
                        .map(|n| ScalarValue::UInt64(Some(n)))
                        .map_err(|_| {
                            plan_datafusion_err!(
                                "ROWS frame offsets must be non-negative integers"
                            )
                        })
                }
                (ast::FrameUnits::Rows, _) => {
                    plan_err!(
                        "ROWS frame offsets must be non-negative integers, found {expr}"
                    )
                }
                // DataFusion coerces a string offset to the ORDER BY type.
                (ast::FrameUnits::Range, ast::Expr::Literal(Literal::Number(n, _))) => {
                    Ok(ScalarValue::Utf8(Some(n.clone())))
                }
                (ast::FrameUnits::Range, ast::Expr::Interval(interval)) => {
                    literal::as_month_day_nano(literal::interval(interval)?)
                }
                (ast::FrameUnits::Range, _) => {
                    plan_err!(
                        "RANGE frame offsets must be numbers or intervals, found {expr}"
                    )
                }
            }
        };
        Ok(match bound {
            FrameBound::UnboundedPreceding => {
                WindowFrameBound::Preceding(ScalarValue::UInt64(None))
            }
            FrameBound::Preceding(expr) => WindowFrameBound::Preceding(offset(expr)?),
            FrameBound::CurrentRow => WindowFrameBound::CurrentRow,
            FrameBound::Following(expr) => WindowFrameBound::Following(offset(expr)?),
            FrameBound::UnboundedFollowing => {
                WindowFrameBound::Following(ScalarValue::UInt64(None))
            }
        })
    }

    /// Plans `ORDER BY` items with Spark's default null ordering: nulls
    /// first when ascending, last when descending.
    pub(crate) fn plan_sort_exprs(
        &self,
        items: &[ast::OrderByExpr],
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Vec<SortExpr>> {
        items
            .iter()
            .map(|item| {
                let expr = self.plan_expr_inner(&item.expr, schema, ctx)?;
                Ok(sort_expr(expr, item))
            })
            .collect()
    }

    fn plan_higher_order_function(
        &self,
        func: Arc<datafusion_expr::HigherOrderUDF>,
        args: &[FunctionArg],
        schema: &DFSchema,
        ctx: &mut PlannerContext,
    ) -> Result<Expr> {
        enum Arg<'a> {
            Value(Expr),
            Lambda(&'a [Ident], &'a ast::Expr),
        }
        let mut planned = vec![];
        for arg in args {
            planned.push(match arg {
                FunctionArg::Unnamed(ast::Expr::Lambda { params, body }) => {
                    let mut names: Vec<String> =
                        params.iter().map(|p| p.value.to_lowercase()).collect();
                    names.sort();
                    names.dedup();
                    if names.len() != params.len() {
                        return plan_err!("Lambda parameter names must be unique");
                    }
                    Arg::Lambda(params, body)
                }
                FunctionArg::Unnamed(expr) => {
                    Arg::Value(self.plan_expr_inner(expr, schema, ctx)?)
                }
                _ => {
                    return plan_err!("{} takes positional arguments only", func.name());
                }
            });
        }
        let current = planned
            .iter()
            .map(|a| match a {
                Arg::Value(e) => Ok(ValueOrLambda::Value(e.to_field(schema)?.1)),
                Arg::Lambda(..) => Ok(ValueOrLambda::Lambda(())),
            })
            .collect::<Result<Vec<_>>>()?;
        let mut fields: Vec<ValueOrLambda<FieldRef, Option<FieldRef>>> =
            value_fields_with_higher_order_udf(&current, func.as_ref())?
                .into_iter()
                .map(|f| match f {
                    ValueOrLambda::Value(v) => ValueOrLambda::Value(v),
                    ValueOrLambda::Lambda(()) => ValueOrLambda::Lambda(None),
                })
                .collect();
        let lambda_count = planned
            .iter()
            .filter(|a| matches!(a, Arg::Lambda(..)))
            .count();
        let limit = func.signature().lambda_parameters_max_iterations;
        let mut step = 0;
        let args = loop {
            match func.lambda_parameters(step, &fields)? {
                LambdaParametersProgress::Partial(params) => {
                    if params.len() != lambda_count {
                        return internal_err!(
                            "{} returned the wrong number of lambdas",
                            func.name()
                        );
                    }
                    let mut params = params.into_iter();
                    for (arg, field) in planned.iter().zip(fields.iter_mut()) {
                        if let (Arg::Lambda(names, body), ValueOrLambda::Lambda(field)) =
                            (arg, field)
                        {
                            let next = params.next().ok_or_else(|| {
                                internal_datafusion_err!("missing lambda parameters")
                            })?;
                            if let Some(next) = next {
                                let lambda =
                                    self.plan_lambda(names, body, next, schema, ctx)?;
                                *field = Some(lambda.body.to_field(schema)?.1);
                            }
                        }
                    }
                }
                LambdaParametersProgress::Complete(params) => {
                    if params.len() != lambda_count {
                        return internal_err!(
                            "{} returned the wrong number of lambdas",
                            func.name()
                        );
                    }
                    let mut params = params.into_iter();
                    break planned
                        .into_iter()
                        .map(|arg| match arg {
                            Arg::Value(e) => Ok(e),
                            Arg::Lambda(names, body) => {
                                let next = params.next().ok_or_else(|| {
                                    internal_datafusion_err!("missing lambda parameters")
                                })?;
                                Ok(Expr::Lambda(
                                    self.plan_lambda(names, body, next, schema, ctx)?,
                                ))
                            }
                        })
                        .collect::<Result<Vec<_>>>()?;
                }
            }
            step += 1;
            if step > limit {
                return plan_err!(
                    "{} did not resolve its lambda parameters",
                    func.name()
                );
            }
        };
        Ok(Expr::HigherOrderFunction(HigherOrderFunction::new(
            func, args,
        )))
    }

    fn plan_lambda(
        &self,
        params: &[Ident],
        body: &ast::Expr,
        fields: Vec<FieldRef>,
        schema: &DFSchema,
        ctx: &PlannerContext,
    ) -> Result<Lambda> {
        if params.len() > fields.len() {
            return plan_err!(
                "The lambda has {} parameters, but the function passes {}",
                params.len(),
                fields.len()
            );
        }
        let names: Vec<String> = params.iter().map(|p| p.value.to_lowercase()).collect();
        let mut lambda_ctx = ctx.clone();
        for (name, field) in names.iter().zip(fields) {
            let field = Arc::new(field.as_ref().clone().with_name(name.as_str()));
            lambda_ctx.lambda_params.insert(name.clone(), field);
        }
        let body = self.plan_expr_inner(body, schema, &mut lambda_ctx)?;
        Ok(Lambda::new(names, body))
    }
}

pub(crate) fn sort_expr(expr: Expr, item: &ast::OrderByExpr) -> SortExpr {
    let asc = item.asc.unwrap_or(true);
    let nulls_first = item.nulls_first.unwrap_or(asc);
    SortExpr::new(expr, asc, nulls_first)
}

type WhenThen = Vec<(Box<Expr>, Box<Expr>)>;

/// Applies Spark's decimal and float widening to the two groups of a `CASE`
/// that share a type: the operand with the `WHEN` values, and the results.
fn widen_case(
    operand: Option<Box<Expr>>,
    when_then: WhenThen,
    else_result: Option<Box<Expr>>,
    schema: &DFSchema,
) -> (Option<Box<Expr>>, WhenThen, Option<Box<Expr>>) {
    let (whens, thens): (Vec<Expr>, Vec<Expr>) =
        when_then.into_iter().map(|(w, t)| (*w, *t)).unzip();
    let (operand, whens) = match operand {
        Some(operand) => {
            let mut values = vec![*operand];
            values.extend(whens);
            let mut values = widen_decimal_float(values, schema);
            let whens = values.split_off(1);
            (values.pop().map(Box::new), whens)
        }
        None => (None, whens),
    };
    let has_else = else_result.is_some();
    let mut results = thens;
    results.extend(else_result.map(|e| *e));
    let mut results = widen_decimal_float(results, schema);
    let else_result = if has_else {
        results.pop().map(Box::new)
    } else {
        None
    };
    let when_then = whens
        .into_iter()
        .zip(results)
        .map(|(w, t)| (Box::new(w), Box::new(t)))
        .collect();
    (operand, when_then, else_result)
}

/// The fields of a row such as `(1, 2)`, which may be in more parentheses.
fn as_row(expr: &ast::Expr) -> Option<&[(ast::Expr, Option<Ident>)]> {
    match expr {
        ast::Expr::Row(fields) => Some(fields),
        ast::Expr::Nested(inner) => as_row(inner),
        _ => None,
    }
}

/// The name of a field of `(a, b)` or `struct(a, b)`, as Spark's
/// `CreateStruct` picks it: the alias, the last part of a name as written, or
/// `colN`.
fn struct_field_name(expr: &ast::Expr, alias: Option<&Ident>, position: usize) -> String {
    fn own_name(expr: &ast::Expr) -> Option<&str> {
        match expr {
            ast::Expr::Identifier(name) | ast::Expr::Field { field: name, .. } => {
                Some(&name.value)
            }
            ast::Expr::CompoundIdentifier(parts) => parts.last().map(|p| &*p.value),
            ast::Expr::Subscript { index, .. } => match index.as_ref() {
                ast::Expr::Literal(Literal::String(key)) => Some(key),
                _ => None,
            },
            ast::Expr::Nested(expr) => own_name(expr),
            _ => None,
        }
    }
    alias
        .map(|alias| &*alias.value)
        .or_else(|| own_name(expr))
        .map_or_else(|| format!("col{}", position + 1), str::to_string)
}

/// An operand of a binary operator.
struct Operand {
    expr: Expr,
    /// The type, once something has asked for it.
    data_type: OnceCell<Option<DataType>>,
    /// See [`literal::is_day_interval`].
    is_day_interval: Option<bool>,
}

impl From<Expr> for Operand {
    fn from(expr: Expr) -> Self {
        Self {
            expr,
            data_type: OnceCell::new(),
            is_day_interval: None,
        }
    }
}

impl Operand {
    fn new(expr: Expr, source: &ast::Expr) -> Self {
        Self {
            is_day_interval: literal::is_day_interval(source),
            ..Self::from(expr)
        }
    }

    /// `left op right`, with the type that [`ExprSchemable::get_type`] gives it.
    fn binary(left: Self, op: Operator, right: Self, schema: &DFSchema) -> Self {
        let data_type = left
            .data_type(schema)
            .zip(right.data_type(schema))
            .and_then(|(left, right)| {
                BinaryTypeCoercer::new(left, &op, right)
                    .get_result_type()
                    .ok()
            });
        Self {
            data_type: OnceCell::from(data_type),
            ..Self::from(binary(left.expr, op, right.expr))
        }
    }

    /// The type, or `None` if it cannot be computed yet.
    fn data_type(&self, schema: &DFSchema) -> Option<&DataType> {
        self.data_type
            .get_or_init(|| self.expr.get_type(schema).ok())
            .as_ref()
    }

    fn cast_to(self, to: DataType, schema: &DFSchema) -> Self {
        if self.data_type(schema) == Some(&to) {
            return self;
        }
        Self {
            expr: cast(self.expr, to.clone()),
            data_type: OnceCell::from(Some(to)),
            is_day_interval: None,
        }
    }
}

/// Casts two operands as [`widen_decimal_float`] does.
fn widen_operands(
    left: Operand,
    right: Operand,
    schema: &DFSchema,
) -> (Operand, Operand) {
    let Some((left_type, right_type)) = left
        .data_type(schema)
        .zip(right.data_type(schema))
        .map(|(l, r)| widen_pair(l, r))
    else {
        return (left, right);
    };
    (
        left.cast_to(left_type, schema),
        right.cast_to(right_type, schema),
    )
}

/// Whether every day in `time_zone` is 24 hours long.
fn has_fixed_offset(time_zone: &str) -> bool {
    time_zone.starts_with(['+', '-'])
        || ["UTC", "GMT", "Z", "Etc/UTC"]
            .iter()
            .any(|utc| time_zone.eq_ignore_ascii_case(utc))
}

fn binary(left: Expr, op: Operator, right: Expr) -> Expr {
    Expr::BinaryExpr(BinaryExpr::new(Box::new(left), op, Box::new(right)))
}

fn is_number(t: &DataType) -> bool {
    value_type(t).is_numeric()
}

fn is_timestamp(t: &DataType) -> bool {
    matches!(value_type(t), DataType::Timestamp(..))
}

/// True for `count(*)`, which counts rows. `count(DISTINCT *)` is different:
/// it counts distinct values of all the columns.
fn is_count_star(name: &str, function: &ast::Function) -> bool {
    name == "count"
        && !function.distinct
        && matches!(function.args.as_slice(), [FunctionArg::Wildcard(None)])
}

fn ambiguous<T>(name: &str, candidates: &[String]) -> Result<T> {
    plan_err!(
        "Reference `{name}` is ambiguous, could be: {}",
        candidates.join(", ")
    )
}

/// A binary expression whose operands have Spark's common type for a
/// `DECIMAL` and a `FLOAT` or `DOUBLE`.
pub(crate) fn widened_binary(
    left: Expr,
    op: Operator,
    right: Expr,
    schema: &DFSchema,
) -> Expr {
    let [left, right]: [Expr; 2] = widen_decimal_float(vec![left, right], schema)
        .try_into()
        .expect("two operands");
    binary(left, op, right)
}

fn resolve_names(
    name: &str,
    param_names: Option<&[String]>,
    args: Vec<Expr>,
    arg_names: Vec<Option<ArgumentName>>,
) -> Result<Vec<Expr>> {
    if arg_names.iter().all(Option::is_none) {
        return Ok(args);
    }
    match param_names {
        Some(params) => resolve_function_arguments(params, args, arg_names),
        None => plan_err!("{name} does not support named arguments"),
    }
}

fn available_columns(schema: &DFSchema) -> String {
    let names: Vec<String> = visible_fields(schema)
        .into_iter()
        .map(|(q, f)| match q {
            Some(q) if !is_internal(q) => format!("{q}.{}", f.name()),
            _ => f.name().clone(),
        })
        .collect();
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(", ")
    }
}
