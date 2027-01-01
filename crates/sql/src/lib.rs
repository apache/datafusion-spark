// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(clippy::clone_on_ref_ptr)]

//! A Spark SQL parser and logical planner for [Apache DataFusion].
//!
//! This crate parses [Spark SQL] into its own AST ([`ast`]) and plans that
//! AST into a DataFusion [`LogicalPlan`](datafusion_expr::LogicalPlan)
//! following Spark's semantics. It does not use `sqlparser-rs` or
//! DataFusion's SQL planner, so Spark syntax and semantics can be supported
//! without changes to either.
//!
//! * [`lexer`] and [`parser`]: a hand-written parser for one dialect, Spark
//!   SQL, with [`ParserExtension`](parser::ParserExtension) hooks for adding
//!   syntax.
//! * [`ast`]: the syntax tree. Every node prints back as SQL.
//! * [`planner`]: plans the AST against a
//!   [`ContextProvider`](datafusion_expr::planner::ContextProvider).
//!
//! [Apache DataFusion]: https://datafusion.apache.org/
//! [Spark SQL]: https://spark.apache.org/docs/latest/sql-ref.html

pub mod ast;
mod display;
pub mod lexer;
pub mod parser;
pub mod planner;
#[cfg(feature = "core")]
pub mod session;

pub use display::write_string;
