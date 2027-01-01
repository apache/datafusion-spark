// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! A [Spark Connect] server for [Apache DataFusion]. For now this crate has only the Spark Connect
//! protocol, generated from the `.proto` files of Spark 4.2.0.
//!
//! [Spark Connect]: https://spark.apache.org/docs/latest/spark-connect-overview.html
//! [Apache DataFusion]: https://datafusion.apache.org

/// The Spark Connect protocol, generated from the `.proto` files of Spark.
#[allow(clippy::all, missing_docs, rustdoc::all, unused_qualifications)]
pub mod proto {
    tonic::include_proto!("spark.connect");
}
