// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! `select` and `withColumn`.

use datafusion::common::{Column, DFSchema};
use datafusion::error::Result;
use datafusion::logical_expr::{Expr, LogicalPlan};
use datafusion::prelude::DataFrame;

use super::plan::{Planner, not_impl, plan_err};
use super::proto::Expression;
use super::proto::expression::{self as pe, ExprType};

impl Planner {
    /// A table-valued function: only `range`.
    pub(super) async fn table_function(
        &mut self,
        f: &super::proto::UnresolvedTableValuedFunction,
    ) -> Result<LogicalPlan> {
        let name = f.function_name.to_ascii_lowercase();
        if name != "range" {
            return not_impl(format!("table function {name}"));
        }
        let mut bounds = vec![];
        for a in &f.arguments {
            let value = match &a.expr_type {
                Some(ExprType::Literal(l)) => match l.literal_type {
                    Some(pe::literal::LiteralType::Integer(v)) => i64::from(v),
                    Some(pe::literal::LiteralType::Long(v)) => v,
                    _ => return plan_err("range takes integer literals"),
                },
                _ => return plan_err("range takes integer literals"),
            };
            bounds.push(value);
        }
        let (start, end, step) = match bounds.as_slice() {
            [end] => (0, *end, 1),
            [start, end] => (*start, *end, 1),
            [start, end, step, ..] => (*start, *end, *step),
            [] => return plan_err("range takes one to four arguments"),
        };
        self.range(start, end, step)
    }

    /// The expressions `e` adds to a select list: the columns of `*`, or `e` itself.
    pub(super) fn select_items(
        &self,
        e: &Expression,
        schema: &DFSchema,
    ) -> Result<Vec<Expr>> {
        if let Some(ExprType::UnresolvedStar(star)) = &e.expr_type {
            let qualifier = match star.unparsed_target.as_deref() {
                None => None,
                Some(target) => Some(
                    self.qualifier(target.strip_suffix(".*").unwrap_or(target), schema)?,
                ),
            };
            return Ok(schema
                .iter()
                .filter(|(q, _)| {
                    qualifier.is_none() || q.as_ref() == qualifier.as_ref().as_ref()
                })
                .map(|(q, f)| Expr::Column(Column::new(q.cloned(), f.name())))
                .collect());
        }
        Ok(vec![self.named_expr(e, schema)?])
    }

    /// Projects `exprs` from `input`, planning aggregates as DataFusion's `DataFrame::select`
    /// plans them.
    pub(super) fn select(
        &self,
        input: LogicalPlan,
        exprs: Vec<Expr>,
    ) -> Result<LogicalPlan> {
        Ok(DataFrame::new(self.state.clone(), input)
            .select(exprs)?
            .into_unoptimized_plan())
    }
}
