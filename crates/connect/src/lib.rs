// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! A [Spark Connect] server for [Apache DataFusion], so that PySpark and the
//! other Spark Connect clients can run their queries on DataFusion, with the
//! Spark functions of [`datafusion_spark`] and the Spark SQL planner of
//! [`datafusion_spark_sql`].
//!
//! ```no_run
//! use datafusion_spark_connect::SparkConnectServer;
//!
//! # #[tokio::main]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! tonic::transport::Server::builder()
//!     .add_service(SparkConnectServer::new().into_service())
//!     .serve("0.0.0.0:15002".parse()?)
//!     .await?;
//! # Ok(())
//! # }
//! ```
//!
//! Each Spark Connect session gets its own [`SessionContext`], from
//! [`spark_session_state`] by default, or from the function given to
//! [`SparkConnectServer::with_session_factory`].
//!
//! [Spark Connect]: https://spark.apache.org/docs/latest/spark-connect-overview.html
//! [Apache DataFusion]: https://datafusion.apache.org
//! [`SessionContext`]: datafusion::prelude::SessionContext

mod catalog;
mod config;
mod ddl;
mod error;
mod generate;
mod plan;
mod select;
mod service;
mod show;
mod stat;
mod subquery;
mod types;
mod write;

/// The Spark Connect protocol, generated from the `.proto` files of Spark.
#[allow(clippy::all, missing_docs, rustdoc::all, unused_qualifications)]
pub mod proto {
    tonic::include_proto!("spark.connect");
}

pub use service::{SessionFactory, SparkConnectServer};

use datafusion::execution::{SessionState, SessionStateBuilder};
use datafusion::prelude::SessionConfig;
use datafusion_spark::{SessionStateBuilderSpark, SparkOptions};

/// A session config with Spark's defaults: the catalog and database names
/// `spark_catalog` and `default`, ANSI mode, the session time zone `UTC`,
/// and the `spark.*` options of [`datafusion_spark`].
pub fn spark_session_config() -> SessionConfig {
    let mut config = SessionConfig::new()
        .with_option_extension(SparkOptions::default())
        // Without a session time zone, `TIMESTAMP` would be planned as
        // `TIMESTAMP_NTZ`.
        .set_str("datafusion.execution.time_zone", "UTC");
    let options = config.options_mut();
    options.catalog.default_catalog = "spark_catalog".to_string();
    options.catalog.default_schema = "default".to_string();
    options.execution.enable_ansi_mode = true;
    config
}

/// A session state with DataFusion's default features and the Spark
/// functions and planners of [`datafusion_spark`]. `config` should come from
/// [`spark_session_config`], possibly with settings changed.
pub fn spark_session_state(config: SessionConfig) -> SessionState {
    SessionStateBuilder::new()
        .with_config(config)
        .with_default_features()
        .with_spark_features()
        .build()
}
