// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::function::datetime::date_part::SparkDatePart;
#[cfg(feature = "sql")]
use arrow::datatypes::FieldRef;
#[cfg(feature = "sql")]
use datafusion_common::{Column, ExprSchema};
use datafusion_common::{DFSchema, Result};
use datafusion_expr::Expr;
use datafusion_expr::expr::ScalarFunction;
use datafusion_expr::planner::{ExprPlanner, PlannerResult, RawScalarExpr};
#[cfg(feature = "sql")]
use datafusion_expr::{
    ExprSchemable, planner::RawBinaryExpr, sqlparser::ast::BinaryOperator,
};

/// A schema that resolves a column found on both sides of a join to the first one.
///
/// Operators are planned before DataFusion qualifies the column of a `USING` or
/// `NATURAL` join, which also takes the first one. Any other ambiguous column is
/// still rejected when DataFusion qualifies it.
#[cfg(feature = "sql")]
#[derive(Debug)]
struct JoinColumnSchema<'a>(&'a DFSchema);

#[cfg(feature = "sql")]
impl ExprSchema for JoinColumnSchema<'_> {
    fn field_from_column(&self, col: &Column) -> Result<&FieldRef> {
        self.0.field_from_column(col).or_else(|error| {
            if col.relation.is_some() {
                return Err(error);
            }
            self.0
                .qualified_fields_with_unqualified_name(&col.name)
                .first()
                .map(|(_, field)| *field)
                .ok_or(error)
        })
    }
}

/// An [`ExprPlanner`] that plans SQL syntax using Apache Spark semantics.
///
/// Currently this maps:
///
/// * `struct(expr, ...)` to a Spark struct with one-based or column field names
/// * `EXTRACT(field FROM expr)` to the Spark `date_part` function
/// * `SUBSTRING(expr FROM start FOR len)` to the Spark `substring` function
///
/// It is registered automatically by
/// `SessionStateBuilderSpark::with_spark_features` (requires the `core`
/// feature), or you can register it yourself with
/// `SessionContext::register_expr_planner`.
#[derive(Default, Debug)]
pub struct SparkFunctionPlanner;

impl ExprPlanner for SparkFunctionPlanner {
    fn plan_scalar(
        &self,
        expr: RawScalarExpr,
        _schema: &DFSchema,
    ) -> Result<PlannerResult<RawScalarExpr>> {
        if let Some(date_part) = expr.func.inner().downcast_ref::<SparkDatePart>() {
            // Validate while casts and column aliases are still available.
            date_part.validate_literal_field(&expr.args)?;
        }
        Ok(PlannerResult::Original(expr))
    }

    #[cfg(feature = "sql")]
    fn plan_binary_op(
        &self,
        expr: RawBinaryExpr,
        schema: &DFSchema,
    ) -> Result<PlannerResult<RawBinaryExpr>> {
        if expr.op != BinaryOperator::Divide {
            return Ok(PlannerResult::Original(expr));
        }

        let schema = JoinColumnSchema(schema);
        let left_type = expr.left.get_type(&schema)?;
        let right_type = expr.right.get_type(&schema)?;

        // Spark keeps DECIMAL arithmetic for DECIMAL / DECIMAL and for DECIMAL
        // divided by an integral type, and coerces both operands to DOUBLE as
        // soon as a floating point type is involved:
        //
        //   CAST(1 AS DECIMAL(10,2)) / 2                 -> DECIMAL
        //   CAST(1 AS DECIMAL(10,2)) / 2.0               -> DECIMAL
        //   CAST(1 AS DECIMAL(10,2)) / CAST(2 AS DOUBLE) -> DOUBLE
        //
        // DataFusion's `/` derives the same precision and scale for the DECIMAL
        // cases, but it does not agree with Spark everywhere (for example on a
        // DECIMAL division by zero in non-ANSI mode, where Spark returns NULL);
        // those differences are tracked separately.
        //
        // Operands that do not look numeric here also keep the `/` operator. That
        // includes a `NULL` literal and string operands (`1 / NULL`, `'4' / 2`),
        // which Spark casts to DOUBLE; handling those needs a wider coercion
        // change than this planner can make.
        let keeps_decimal_division = (left_type.is_decimal() && right_type.is_decimal())
            || (left_type.is_decimal() && right_type.is_integer())
            || (left_type.is_integer() && right_type.is_decimal());

        if !left_type.is_numeric() || !right_type.is_numeric() || keeps_decimal_division {
            return Ok(PlannerResult::Original(expr));
        }

        Ok(PlannerResult::Planned(Expr::ScalarFunction(
            ScalarFunction::new_udf(
                crate::function::math::spark_divide(),
                vec![expr.left, expr.right],
            ),
        )))
    }

    fn plan_struct_literal(
        &self,
        args: Vec<Expr>,
        is_named_struct: bool,
    ) -> Result<PlannerResult<Vec<Expr>>> {
        if is_named_struct {
            // DataFusion has already interleaved field names and values here.
            // Generated cN names are indistinguishable from explicit cN aliases,
            // so mixed explicit/implicit names need an upstream planner API change.
            // Preserve explicit names, including ones that look like generated names.
            return Ok(PlannerResult::Planned(
                datafusion_functions::core::named_struct().call(args),
            ));
        }
        Ok(PlannerResult::Planned(
            crate::function::r#struct::expr_fn::r#struct(args),
        ))
    }

    fn plan_extract(&self, args: Vec<Expr>) -> Result<PlannerResult<Vec<Expr>>> {
        SparkDatePart::new().validate_literal_field(&args)?;
        Ok(PlannerResult::Planned(Expr::ScalarFunction(
            ScalarFunction::new_udf(crate::function::datetime::date_part(), args),
        )))
    }

    fn plan_substring(&self, args: Vec<Expr>) -> Result<PlannerResult<Vec<Expr>>> {
        Ok(PlannerResult::Planned(Expr::ScalarFunction(
            ScalarFunction::new_udf(crate::function::string::substring(), args),
        )))
    }
}
