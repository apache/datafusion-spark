// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark data types to Arrow data types, following Spark's own Arrow
//! conversion (`ArrowUtils.toArrowType`).

use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Fields, IntervalUnit, TimeUnit};
use datafusion_common::{Result, not_impl_err, plan_err};
use datafusion_expr::planner::ContextProvider;

use super::SparkSqlPlanner;
use crate::ast;

/// Spark's default `DECIMAL` precision and scale.
const DEFAULT_DECIMAL: (u8, i8) = (10, 0);

impl<S: ContextProvider> SparkSqlPlanner<'_, S> {
    pub(crate) fn convert_data_type(
        &self,
        data_type: &ast::DataType,
    ) -> Result<DataType> {
        Ok(match data_type {
            ast::DataType::Boolean => DataType::Boolean,
            ast::DataType::TinyInt => DataType::Int8,
            ast::DataType::SmallInt => DataType::Int16,
            ast::DataType::Int => DataType::Int32,
            ast::DataType::BigInt => DataType::Int64,
            ast::DataType::Float => DataType::Float32,
            ast::DataType::Double => DataType::Float64,
            ast::DataType::Decimal { precision, scale } => {
                let precision = precision.unwrap_or(DEFAULT_DECIMAL.0);
                let scale = scale.unwrap_or(DEFAULT_DECIMAL.1);
                if precision == 0 || precision > 38 {
                    return plan_err!(
                        "DECIMAL precision {precision} is out of range: it must be between 1 and 38"
                    );
                }
                if scale < 0 || scale as u8 > precision {
                    return plan_err!(
                        "DECIMAL scale {scale} is out of range for precision {precision}"
                    );
                }
                DataType::Decimal128(precision, scale)
            }
            ast::DataType::String {
                collation: Some(collation),
            } => {
                if collation.value.eq_ignore_ascii_case("UTF8_BINARY") {
                    DataType::Utf8
                } else {
                    return not_impl_err!(
                        "Collation {} is not supported",
                        collation.value
                    );
                }
            }
            ast::DataType::String { collation: None }
            | ast::DataType::Char(_)
            | ast::DataType::Varchar(_) => DataType::Utf8,
            ast::DataType::Binary => DataType::Binary,
            ast::DataType::Date => DataType::Date32,
            ast::DataType::Timestamp | ast::DataType::TimestampLtz => {
                DataType::Timestamp(TimeUnit::Microsecond, Some(self.session_time_zone()))
            }
            ast::DataType::TimestampNtz => {
                DataType::Timestamp(TimeUnit::Microsecond, None)
            }
            ast::DataType::Time(_) => DataType::Time64(TimeUnit::Microsecond),
            ast::DataType::CalendarInterval => {
                DataType::Interval(IntervalUnit::MonthDayNano)
            }
            ast::DataType::Interval { from, to } => {
                use ast::IntervalUnit::*;
                let unit = to.unwrap_or(*from);
                match (from, unit) {
                    (Year | Month, Year | Month) => {
                        DataType::Interval(IntervalUnit::YearMonth)
                    }
                    _ => DataType::Duration(TimeUnit::Microsecond),
                }
            }
            ast::DataType::Array(element) => DataType::List(Arc::new(
                Field::new_list_field(self.convert_data_type(element)?, true),
            )),
            ast::DataType::Map(key, value) => {
                let entries = Field::new(
                    "entries",
                    DataType::Struct(Fields::from(vec![
                        Field::new("key", self.convert_data_type(key)?, false),
                        Field::new("value", self.convert_data_type(value)?, true),
                    ])),
                    false,
                );
                DataType::Map(Arc::new(entries), false)
            }
            ast::DataType::Struct(fields) => DataType::Struct(
                fields
                    .iter()
                    .map(|f| {
                        Ok(Field::new(
                            f.name.value.clone(),
                            self.convert_data_type(&f.data_type)?,
                            !f.not_null,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?
                    .into(),
            ),
            ast::DataType::Void => DataType::Null,
            ast::DataType::Variant => {
                return not_impl_err!("The VARIANT type is not supported");
            }
        })
    }

    /// The session time zone for `TIMESTAMP`. The functions in
    /// `datafusion-spark` also use UTC when it is not set.
    pub(crate) fn session_time_zone(&self) -> Arc<str> {
        self.context
            .options()
            .execution
            .time_zone
            .as_ref()
            .map_or("UTC", |tz| tz.as_str())
            .into()
    }
}
