// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! A Spark Connect server on DataFusion in this process.
//!
//! ```shell
//! cargo run --release -p datafusion-spark-connect --example server -- 127.0.0.1:15002
//! ```
//!
//! Then connect from PySpark with
//! `SparkSession.builder.remote("sc://localhost:15002").getOrCreate()`.

use std::net::SocketAddr;

use datafusion_spark_connect::SparkConnectServer;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 15002 is Spark's default port for Spark Connect.
    let addr: SocketAddr = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "127.0.0.1:15002".to_string())
        .parse()?;
    println!("Spark Connect on {addr}");
    tonic::transport::Server::builder()
        .add_service(SparkConnectServer::new().into_service())
        .serve_with_shutdown(addr, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
