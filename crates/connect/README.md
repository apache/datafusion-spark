<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# datafusion-spark-connect

A [Spark Connect] server for [Apache DataFusion], so that PySpark and the other Spark Connect
clients can run queries on DataFusion. For now the crate has only the Spark Connect protocol.

## The protocol

`proto/spark/connect` has the `.proto` files of Spark 4.2.0, from
[`sql/connect/common/src/main/protobuf/spark/connect`][protos], unchanged.
`example_plugins.proto` is left out because it is only for Spark's tests. `build.rs` parses
them with [`protox`], so building the crate doesn't need `protoc`, and compiles them with
`tonic-prost-build` into the `proto` module.

To move to a newer Spark, copy the files of that release over these and rebuild.

[Spark Connect]: https://spark.apache.org/docs/latest/spark-connect-overview.html
[Apache DataFusion]: https://datafusion.apache.org
[`protox`]: https://github.com/andrewhickman/protox
[protos]: https://github.com/apache/spark/tree/v4.2.0/sql/connect/common/src/main/protobuf/spark/connect
