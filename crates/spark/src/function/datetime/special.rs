// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark's SpecialDatetimeValues rule runs before the optimizer can inline
//! columns. Only a foldable string such as concat('ep', 'och') can be special.

use std::sync::Arc;

use arrow::datatypes::TimestampMicrosecondType;
use arrow::temporal_conversions::MICROSECONDS_IN_DAY;
use chrono::Utc;
use datafusion::optimizer::simplify_expressions::ExprSimplifier;
use datafusion_common::config::ConfigOptions;
use datafusion_common::tree_node::TreeNode;
use datafusion_common::{DFSchema, Result};
use datafusion_expr::simplify::SimplifyContext;
use datafusion_expr::{Expr, ExprSchemable};

use datafusion_functions::core::nullif::NullIfFunc;

use super::timezone::TimeZoneRules;

pub(crate) enum SpecialDateTime {
    Epoch,
    Now,
    Day(i32),
}

impl SpecialDateTime {
    /// Leave ordinary casts, their ANSI errors and NULL handling to the kernel.
    pub(crate) fn from_expr(
        arg: &Expr,
        schema: &DFSchema,
        config: &ConfigOptions,
    ) -> Option<Self> {
        let folded;
        let value = match arg {
            Expr::Literal(value, _) => value,
            Expr::Column(_) => return None,
            _ => {
                if !arg.get_type(schema).ok()?.is_string() {
                    return None;
                }
                // Spark 4 rewrites NULLIF with a shared expression reference.
                // It is still non-foldable when SpecialDatetimeValues runs,
                // even when nested inside another constant expression.
                let non_foldable = arg
                    .exists(|expr| {
                        Ok(match expr {
                            Expr::Column(_)
                            | Expr::OuterReferenceColumn(..)
                            | Expr::ScalarSubquery(_) => true,
                            Expr::ScalarFunction(f)
                                if f.func.inner().is::<NullIfFunc>() =>
                            {
                                true
                            }
                            _ => expr.is_volatile_node(),
                        })
                    })
                    .ok()?;
                if non_foldable {
                    return None;
                }
                let context = SimplifyContext::builder()
                    .with_config_options(Arc::new(config.clone()))
                    .build();
                let simplifier = ExprSimplifier::new(context);
                let coerced = simplifier.coerce(arg.clone(), schema).ok()?;
                folded = simplifier.simplify(coerced).ok()?;
                folded.as_literal()?
            }
        };
        let text = value.try_as_str()??.trim_matches(|c: char| c <= ' ');
        let n = text.bytes().take_while(u8::is_ascii_alphabetic).count();
        let (name, suffix) = text.split_at(n);
        let special = match name.to_ascii_lowercase().as_str() {
            "epoch" => Self::Epoch,
            "now" if suffix.is_empty() => Self::Now,
            "yesterday" => Self::Day(-1),
            "today" => Self::Day(0),
            "tomorrow" => Self::Day(1),
            _ => return None,
        };
        // Spark validates the optional zone but computes the value in the session zone.
        if !suffix.is_empty() {
            TimeZoneRules::parse(suffix.trim_start_matches([' ', '\t'])).ok()?;
        }
        Some(special)
    }

    pub(crate) fn date(self, zone: TimeZoneRules) -> Result<i32> {
        let days = match self {
            Self::Epoch => return Ok(0),
            Self::Now => 0,
            Self::Day(days) => days,
        };
        let now = zone.adjust_to_local_time::<TimestampMicrosecondType>(
            Utc::now().timestamp_micros(),
        )?;
        Ok(now.div_euclid(MICROSECONDS_IN_DAY) as i32 + days)
    }
}
