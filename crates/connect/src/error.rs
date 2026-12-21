// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Errors in the form Spark Connect clients turn into Spark's exception classes: a
//! `google.rpc.ErrorInfo` whose `classes` name the JVM exception and its superclasses.

use std::collections::HashMap;

use datafusion::arrow::error::ArrowError;
use datafusion::error::DataFusionError;
use datafusion_spark_sql::parser::ParseError;
use prost::Message;
use tonic::{Code, Status};

#[derive(Clone, PartialEq, Message)]
struct RpcStatus {
    #[prost(int32, tag = "1")]
    code: i32,
    #[prost(string, tag = "2")]
    message: String,
    #[prost(message, repeated, tag = "3")]
    details: Vec<prost_types::Any>,
}

#[derive(Clone, PartialEq, Message)]
struct ErrorInfo {
    #[prost(string, tag = "1")]
    reason: String,
    #[prost(string, tag = "2")]
    domain: String,
    #[prost(map = "string, string", tag = "3")]
    metadata: HashMap<String, String>,
}

pub fn spark_status(
    classes: &[&str],
    error_class: Option<&str>,
    message: String,
) -> Status {
    let mut metadata = HashMap::new();
    metadata.insert(
        "classes".to_string(),
        format!(
            "[{}]",
            classes
                .iter()
                .map(|c| format!("\"{c}\""))
                .collect::<Vec<_>>()
                .join(",")
        ),
    );
    if let Some(error_class) = error_class {
        metadata.insert("errorClass".to_string(), error_class.to_string());
    }
    let info = ErrorInfo {
        reason: classes.first().copied().unwrap_or_default().to_string(),
        domain: "org.apache.spark".to_string(),
        metadata,
    };
    let code = Code::Internal;
    let status = RpcStatus {
        code: code as i32,
        message: message.clone(),
        details: vec![prost_types::Any {
            type_url: "type.googleapis.com/google.rpc.ErrorInfo".to_string(),
            value: info.encode_to_vec(),
        }],
    };
    Status::with_details(code, message, status.encode_to_vec().into())
}

const ARITHMETIC: &[&str] = &[
    "org.apache.spark.SparkArithmeticException",
    "java.lang.ArithmeticException",
];

/// Spark's error for a table, database or function that does not exist.
pub(super) fn not_found(kind: &str, name: &str) -> DataFusionError {
    let class = if kind == "table" {
        "TABLE_OR_VIEW_NOT_FOUND"
    } else if kind == "database" {
        "SCHEMA_NOT_FOUND"
    } else {
        "UNRESOLVED_ROUTINE"
    };
    DataFusionError::Plan(format!("[{class}] The {kind} `{name}` cannot be found."))
}

const PARSE: &[&str] = &[
    "org.apache.spark.sql.catalyst.parser.ParseException",
    "org.apache.spark.sql.AnalysisException",
];

pub fn to_status(e: DataFusionError) -> Status {
    let message = e.to_string();
    let (classes, error_class): (&[&str], _) = match e.find_root() {
        // Scala's `require`, which Spark's planner uses to check arguments.
        _ if message.contains("requirement failed:") => (
            &[
                "java.lang.IllegalArgumentException",
                "java.lang.RuntimeException",
            ],
            None,
        ),
        // A remote session, such as one on Ballista, may send an executor's error to the
        // client as text.
        _ if message.contains("ArrowError(DivideByZero)")
            || message.contains("ArrowError(ArithmeticOverflow(") =>
        {
            (ARITHMETIC, None)
        }
        DataFusionError::External(e) if e.downcast_ref::<ParseError>().is_some() => {
            (PARSE, None)
        }
        DataFusionError::SQL(..) => (PARSE, None),
        DataFusionError::Plan(_)
        | DataFusionError::SchemaError(..)
        | DataFusionError::NotImplemented(_) => {
            (&["org.apache.spark.sql.AnalysisException"], None)
        }
        DataFusionError::ArrowError(ae, _)
            if matches!(
                ae.as_ref(),
                ArrowError::DivideByZero | ArrowError::ArithmeticOverflow(_)
            ) =>
        {
            (ARITHMETIC, None)
        }
        _ => (&["org.apache.spark.SparkException"], None),
    };
    spark_status(classes, error_class, message)
}
