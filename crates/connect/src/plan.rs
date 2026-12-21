// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Turns the relations of Spark Connect into DataFusion logical plans.

use std::io::Cursor;
use std::sync::Arc;

use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::compute::cast as arrow_cast;
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::ipc::reader::StreamReader;
use datafusion::common::{DFSchema, ScalarValue};
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::SessionState;
use datafusion::logical_expr::{
    EmptyRelation, Expr, LogicalPlan, LogicalPlanBuilder, lit,
};
use datafusion::prelude::SessionContext;

use super::ddl::parse_schema;
use super::proto::expression::{self as pe, ExprType};
use super::proto::relation::RelType;
use super::proto::{self, Expression, Relation};
use super::types::arrow_type;
use datafusion_spark_sql::session::SparkSql;

pub struct Planner {
    pub(super) ctx: SessionContext,
    pub(super) state: SessionState,
}

pub(super) fn not_impl<T>(what: impl Into<String>) -> Result<T> {
    Err(DataFusionError::NotImplemented(format!(
        "Spark Connect: {} is not supported",
        what.into()
    )))
}

pub(super) fn plan_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(DataFusionError::Plan(msg.into()))
}

impl Planner {
    pub fn new(ctx: &SessionContext) -> Self {
        Self {
            ctx: ctx.clone(),
            state: ctx.state(),
        }
    }

    pub async fn relation(&mut self, rel: &Relation) -> Result<LogicalPlan> {
        let Some(rel_type) = &rel.rel_type else {
            return plan_err("relation without a type");
        };
        match rel_type {
            RelType::Sql(sql) => plan_sql(&self.state, sql).await,
            RelType::Read(read) => {
                if read.is_streaming {
                    return not_impl("streaming reads");
                }
                let plan = match &read.read_type {
                    Some(proto::read::ReadType::NamedTable(t)) => self
                        .ctx
                        .table(t.unparsed_identifier.as_str())
                        .await?
                        .into_unoptimized_plan(),
                    Some(proto::read::ReadType::DataSource(_)) => {
                        return not_impl("reading files");
                    }
                    None => return plan_err("read without a source"),
                };
                Ok(plan)
            }
            RelType::LocalRelation(local) => self.local_relation(local),
            other => not_impl(format!("relation {}", variant_name(other))),
        }
    }

    /// The relation's schema, given as DDL or JSON, names the columns and sets their types: the
    /// client sends the data with Arrow types of its own choosing.
    fn local_relation(&self, local: &proto::LocalRelation) -> Result<LogicalPlan> {
        let schema = match local.schema.as_deref().filter(|s| !s.is_empty()) {
            Some(s) => Some(Arc::new(struct_schema(&parse_schema(s)?)?)),
            None => None,
        };
        let (data_schema, batches) = match &local.data {
            Some(data) => {
                let reader = StreamReader::try_new(Cursor::new(data.as_slice()), None)?;
                let data_schema = reader.schema();
                let batches = reader.collect::<std::result::Result<Vec<_>, _>>()?;
                (data_schema, batches)
            }
            None => match &schema {
                Some(s) => (Arc::clone(s), vec![]),
                None => return plan_err("a local relation without data or schema"),
            },
        };
        let target = match schema {
            Some(s) if s.fields().len() == data_schema.fields().len() => s,
            _ => data_schema,
        };
        let batches = batches
            .iter()
            .map(|b| {
                let columns = b
                    .columns()
                    .iter()
                    .zip(target.fields())
                    .map(|(c, f)| Ok(arrow_cast(c, f.data_type())?))
                    .collect::<Result<Vec<_>>>()?;
                Ok(RecordBatch::try_new(Arc::clone(&target), columns)?)
            })
            .collect::<Result<Vec<_>>>()?;
        batches_plan(target, &batches)
    }
}

/// The rows of `batches` as `VALUES`, which a remote session, such as one on Ballista, can send to
/// its scheduler, where it cannot send an in-memory table.
pub(super) fn batches_plan(
    schema: SchemaRef,
    batches: &[RecordBatch],
) -> Result<LogicalPlan> {
    let df_schema = Arc::new(DFSchema::try_from(Arc::clone(&schema))?);
    let mut rows: Vec<Vec<Expr>> = vec![];
    for batch in batches {
        for row in 0..batch.num_rows() {
            rows.push(
                batch
                    .columns()
                    .iter()
                    .map(|c| Ok(lit(ScalarValue::try_from_array(c, row)?)))
                    .collect::<Result<_>>()?,
            );
        }
    }
    if rows.is_empty() || schema.fields().is_empty() {
        return Ok(LogicalPlan::EmptyRelation(EmptyRelation {
            produce_one_row: false,
            schema: df_schema,
        }));
    }
    let values = LogicalPlanBuilder::values_with_schema(rows, &df_schema)?.build()?;
    // `VALUES` takes only the types from the schema, and names its columns `column1`, `column2`.
    let names: Vec<Expr> = values
        .schema()
        .columns()
        .into_iter()
        .zip(schema.fields())
        .map(|(c, f)| Expr::Column(c).alias(f.name()))
        .collect();
    LogicalPlanBuilder::from(values).project(names)?.build()
}

/// Plans the SQL of `sql`, with the values of its parameters: `?` takes them in order, and `:name`
/// by name.
#[allow(deprecated)]
pub(super) async fn plan_sql(
    state: &SessionState,
    sql: &proto::Sql,
) -> Result<LogicalPlan> {
    let value = |e: &Expression| match &e.expr_type {
        Some(ExprType::Literal(l)) => literal(l),
        _ => not_impl("SQL parameters that are not literals"),
    };
    let mut named: Vec<(String, ScalarValue)> = sql
        .args
        .iter()
        .map(|(k, l)| Ok((k.clone(), literal(l)?)))
        .collect::<Result<_>>()?;
    for (k, e) in &sql.named_arguments {
        named.push((k.clone(), value(e)?));
    }
    let mut positional: Vec<ScalarValue> =
        sql.pos_args.iter().map(literal).collect::<Result<_>>()?;
    for e in &sql.pos_arguments {
        positional.push(value(e)?);
    }
    let plan = SparkSql::new()
        .create_logical_plan(state, &sql.query)
        .await?;
    match (named.is_empty(), positional.is_empty()) {
        (true, true) => Ok(plan),
        (false, true) => plan.with_param_values(named),
        (true, false) => plan.with_param_values(positional),
        (false, false) => {
            plan_err("a query cannot have both named and positional parameters")
        }
    }
}

/// The schema of rows of Spark type `t`: its fields for a struct, else one column named `value`.
pub(super) fn struct_schema(t: &proto::DataType) -> Result<Schema> {
    use proto::data_type::Kind;
    match &t.kind {
        Some(Kind::Struct(s)) => Ok(Schema::new(
            s.fields
                .iter()
                .map(|f| {
                    Ok(Field::new(
                        &f.name,
                        arrow_type(
                            f.data_type.as_ref().unwrap_or(&proto::DataType::default()),
                        )?,
                        f.nullable,
                    ))
                })
                .collect::<Result<Vec<_>>>()?,
        )),
        _ => Ok(Schema::new(vec![Field::new("value", arrow_type(t)?, true)])),
    }
}

fn literal(l: &pe::Literal) -> Result<ScalarValue> {
    use pe::literal::LiteralType as L;
    let Some(t) = &l.literal_type else {
        return plan_err("literal without a type");
    };
    Ok(match t {
        L::Null(t) => ScalarValue::try_from(&arrow_type(t)?)?,
        L::Binary(b) => ScalarValue::Binary(Some(b.clone())),
        L::Boolean(b) => ScalarValue::Boolean(Some(*b)),
        L::Byte(v) => ScalarValue::Int8(Some(*v as i8)),
        L::Short(v) => ScalarValue::Int16(Some(*v as i16)),
        L::Integer(v) => ScalarValue::Int32(Some(*v)),
        L::Long(v) => ScalarValue::Int64(Some(*v)),
        L::Float(v) => ScalarValue::Float32(Some(*v)),
        L::Double(v) => ScalarValue::Float64(Some(*v)),
        L::String(s) => ScalarValue::Utf8(Some(s.clone())),
        L::Date(d) => ScalarValue::Date32(Some(*d)),
        L::Timestamp(t) => {
            ScalarValue::TimestampMicrosecond(Some(*t), Some("UTC".into()))
        }
        L::TimestampNtz(t) => ScalarValue::TimestampMicrosecond(Some(*t), None),
        L::DayTimeInterval(v) => ScalarValue::DurationMicrosecond(Some(*v)),
        L::YearMonthInterval(v) => ScalarValue::IntervalYearMonth(Some(*v)),
        L::Decimal(d) => {
            let digits = d.value.trim_start_matches('-');
            let scale = d.scale.unwrap_or_else(|| {
                digits.split_once('.').map_or(0, |(_, f)| f.len() as i32)
            });
            let precision = d.precision.unwrap_or_else(|| {
                (digits.chars().filter(|c| c.is_ascii_digit()).count() as i32)
                    .max(scale + 1)
            });
            ScalarValue::Utf8(Some(d.value.clone()))
                .cast_to(&DataType::Decimal128(precision as u8, scale as i8))?
        }
        L::Array(a) => {
            let values = a.elements.iter().map(literal).collect::<Result<Vec<_>>>()?;
            let element_type = values
                .first()
                .map(|v| v.data_type())
                .unwrap_or(DataType::Null);
            ScalarValue::List(ScalarValue::new_list(&values, &element_type, true))
        }
        other => return not_impl(format!("literal {other:?}")),
    })
}

/// The name of the enum variant `x`, such as `Sample` of `RelType::Sample(..)`.
pub(super) fn variant_name(x: &impl std::fmt::Debug) -> String {
    let debug = format!("{x:?}");
    debug.split('(').next().unwrap_or("").to_string()
}
