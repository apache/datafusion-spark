// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![doc(
    html_logo_url = "https://raw.githubusercontent.com/apache/datafusion/19fe44cf2f30cbdd63d4a4f52c74055163c6cc38/docs/logos/standalone_logo/logo_original.svg",
    html_favicon_url = "https://raw.githubusercontent.com/apache/datafusion/19fe44cf2f30cbdd63d4a4f52c74055163c6cc38/docs/logos/standalone_logo/logo_original.svg"
)]
#![cfg_attr(docsrs, feature(doc_cfg))]
// Make cheap clones clear: https://github.com/apache/datafusion/issues/11143
#![deny(clippy::clone_on_ref_ptr)]
#![cfg_attr(test, allow(clippy::needless_pass_by_value))]

//! [Apache Spark]-compatible expressions for [Apache DataFusion].
//!
//! DataFusion's built-in functions follow PostgreSQL / DuckDB conventions. When
//! the same function name exists in Apache Spark, the behavior often differs:
//! NULL handling, integer overflow, string indexing (1-based, negative
//! indices), rounding modes, date/time handling, error behavior in ANSI and
//! non-ANSI mode, and so on. This crate provides implementations of Spark
//! functions that follow Spark's semantics, so that engines built on DataFusion
//! (for example [Apache DataFusion Comet]) and applications migrating SQL from
//! Spark get the results Spark would produce.
//!
//! The crate depends only on the DataFusion building blocks (`datafusion-expr`,
//! `datafusion-common`, ...), not on the full `datafusion` crate, unless the
//! optional `core` feature is enabled.
//!
//! # Getting started
//!
//! ```toml
//! [dependencies]
//! datafusion = "X"
//! # `core` enables `SessionStateBuilderSpark`, the easiest way to turn Spark mode on
//! datafusion-spark = { version = "X", features = ["core"] }
//! ```
//!
//! # Available Function Packages
//!
//! Functions are grouped into packages by category (for example [`function::string`],
//! [`function::datetime`], [`function::math`], [`function::hash`]). See
//! [`function`] for the available packages. Each package provides:
//!
//! * a `functions()` method returning all of its UDFs for registration
//! * an `expr_fn` module with helpers to build [`Expr`]s from Rust
//! * one accessor per function (for example `function::hash::sha2()`) returning the UDF
//!
//! Not every Spark function is implemented yet; coverage is growing. The
//! [`datafusion-spark` epic] tracks progress. The [function reference] lists
//! the documented functions with their descriptions, arguments and examples.
//!
//! # Semantics and caveats
//!
//! * **Registration overrides built-ins.** Spark functions are registered under
//!   their Spark names. If DataFusion already has a function with that name,
//!   the Spark one replaces it for the session. Register Spark functions after
//!   DataFusion's defaults, and only when you want Spark behavior.
//! * **Input types.** Only types available in Spark are supported (no unsigned
//!   integers, `Float16`, `Decimal64`, ...).
//! * **ANSI mode.** Functions whose Spark behavior depends on ANSI mode read
//!   `datafusion.execution.enable_ansi_mode` from the session configuration.
//! * **Type inference.** DataFusion and Spark do not infer literal types in the
//!   same way, so add explicit casts (`CAST(1 AS INT)`) when exact types matter.
//! * **SQL dialect.** Registering Spark functions does not change the SQL
//!   parser. Spark-only syntax such as `CAST(1 AS LONG)` needs the Spark
//!   dialect (`datafusion.sql_parser.dialect = 'Spark'`); the default generic
//!   dialect rejects `LONG`. Queries that use only standard syntax work with
//!   either dialect. See [`SessionStateBuilderSpark::with_spark_features`] for
//!   an example that sets both.
//!
//! [Apache Spark]: https://spark.apache.org/
//! [Apache DataFusion]: https://datafusion.apache.org/
//! [Apache DataFusion Comet]: https://datafusion.apache.org/comet/
//! [`datafusion-spark` epic]: https://github.com/apache/datafusion/issues/15914
//! [function reference]: https://github.com/apache/datafusion-spark/blob/main/docs/functions/README.md
//!
//! # Example: using all function packages
//!
//! You can register all the functions in all packages using the [`register_all`]
//! function as shown below. Note that this replaces any built-in DataFusion
//! functions with the same names; see [Semantics and caveats](#semantics-and-caveats).
//!
//! ```
//! # use datafusion_expr::registry::FunctionRegistry;
//! # use datafusion_expr::{ScalarUDF, AggregateUDF, WindowUDF, HigherOrderUDF};
//! # use datafusion_expr::planner::ExprPlanner;
//! # use datafusion_common::Result;
//! # use std::collections::HashSet;
//! # use std::sync::Arc;
//! # // Note: We can't use a real SessionContext here because the
//! # // `datafusion_spark` crate has no dependence on the DataFusion crate
//! # // thus use a dummy SessionContext that has enough of the implementation
//! # struct SessionContext {}
//! # impl FunctionRegistry for SessionContext {
//! #    fn register_udf(&mut self, _udf: Arc<ScalarUDF>) -> Result<Option<Arc<ScalarUDF>>> { Ok (None) }
//! #    fn udfs(&self) -> HashSet<String> { unimplemented!() }
//! #    fn higher_order_function_names(&self) -> HashSet<String> { unimplemented!() }
//! #    fn udafs(&self) -> HashSet<String> { unimplemented!() }
//! #    fn udwfs(&self) -> HashSet<String> { unimplemented!() }
//! #    fn udf(&self, _name: &str) -> Result<Arc<ScalarUDF>> { unimplemented!() }
//! #    fn higher_order_function(&self, name: &str) -> Result<Arc<HigherOrderUDF>> { unimplemented!() }
//! #    fn udaf(&self, name: &str) -> Result<Arc<AggregateUDF>> {unimplemented!() }
//! #    fn udwf(&self, name: &str) -> Result<Arc<WindowUDF>> { unimplemented!() }
//! #    fn expr_planners(&self) -> Vec<Arc<dyn ExprPlanner>> { unimplemented!() }
//! # }
//! # impl SessionContext {
//! #   fn new() -> Self { SessionContext {} }
//! #   async fn sql(&mut self, _query: &str) -> Result<()> { Ok(()) }
//! #  }
//! #
//! # async fn stub() -> Result<()> {
//! // Create a new session context
//! let mut ctx = SessionContext::new();
//! // Register all Spark functions with the context
//! datafusion_spark::register_all(&mut ctx)?;
//! // Run a query using the `sha2` function which is now available and has Spark semantics
//! let df = ctx.sql("SELECT sha2('The input String', 256)").await?;
//! # Ok(())
//! # }
//! ```
//!
//! # Example: calling a specific function in Rust
//!
//! Each package also exports an `expr_fn` submodule that create [`Expr`]s for
//! invoking functions via rust using a fluent style. For example, to invoke the
//! `sha2` function, you can use the following code:
//!
//! ```rust
//! # use datafusion_expr::{col, lit};
//! use datafusion_spark::expr_fn::sha2;
//! // Create the expression `sha2(my_data, 256)`
//! let expr = sha2(col("my_data"), lit(256));
//! ```
//!
//! # Example: using the Spark expression planner
//!
//! The [`planner::SparkFunctionPlanner`] provides Spark-compatible expression
//! planning, such as mapping SQL `EXTRACT` expressions to Spark's `date_part`
//! function and SQL `/` to Spark's `DOUBLE` division. To use it, register it
//! with your session context:
//!
//! ```ignore
//! use std::sync::Arc;
//! use datafusion::prelude::SessionContext;
//! use datafusion_spark::planner::SparkFunctionPlanner;
//!
//! let mut ctx = SessionContext::new();
//! // Register the Spark expression planner
//! ctx.register_expr_planner(Arc::new(SparkFunctionPlanner))?;
//! // Now EXTRACT expressions will use Spark semantics
//! let df = ctx.sql("SELECT EXTRACT(YEAR FROM timestamp_col) FROM my_table").await?;
//! ```
//!
//! Spark divides a non-`DECIMAL` pair as `DOUBLE`, so `SELECT 1 / 2` returns
//! `0.5` rather than `0`, and a zero divisor returns `NULL` rather than raising
//! unless ANSI mode is enabled. Planning `/` happens while parsing SQL, so it
//! needs the `sql` feature, and an expression built with the `DataFrame` API
//! (`col("a") / col("b")`) still uses DataFusion's `/` operator.
//!
//! [`Expr`]: datafusion_expr::Expr
//!
//! # Example: enabling Apache Spark features with SessionStateBuilder
//!
//! The recommended way to enable Apache Spark compatibility is to use the
//! `SessionStateBuilderSpark` extension trait. This registers all
//! Apache Spark functions (scalar, aggregate, window, and table) as well as the Apache Spark
//! expression planner.
//!
//! Enable the `core` feature in your `Cargo.toml` as shown in
//! [Getting started](#getting-started), then use the extension trait - see
//! [`SessionStateBuilderSpark::with_spark_features`] for an example.

/// Spark configuration extensions and map-key deduplication policy.
pub mod config;
mod error;
mod eval_mode;
pub mod function;
pub mod planner;

pub use config::{MapKeyDedupPolicy, SparkOptions};
pub use error::SparkError;
pub use eval_mode::EvalMode;
pub use function::datetime::timezone::SparkTimeZone;

#[cfg(feature = "core")]
mod session_state;

#[cfg(feature = "core")]
pub use session_state::SessionStateBuilderSpark;

use datafusion_common::{DataFusionError, Result};
use datafusion_expr::registry::FunctionRegistry;
use datafusion_expr::{AggregateUDF, HigherOrderUDF, ScalarUDF, WindowUDF};
use datafusion_session::TableFunction;
use log::debug;
use std::sync::Arc;

/// Fluent-style API for creating `Expr`s
#[expect(unused_imports)]
pub mod expr_fn {
    pub use super::function::aggregate::expr_fn::*;
    pub use super::function::array::expr_fn::*;
    pub use super::function::bitmap::expr_fn::*;
    pub use super::function::bitwise::expr_fn::*;
    pub use super::function::collection::expr_fn::*;
    pub use super::function::conditional::expr_fn::*;
    pub use super::function::conversion::expr_fn::*;
    pub use super::function::csv::expr_fn::*;
    pub use super::function::datetime::expr_fn::*;
    pub use super::function::generator::expr_fn::*;
    pub use super::function::hash::expr_fn::*;
    pub use super::function::json::expr_fn::*;
    pub use super::function::lambda::expr_fn::*;
    pub use super::function::map::expr_fn::*;
    pub use super::function::math::expr_fn::*;
    pub use super::function::misc::expr_fn::*;
    pub use super::function::predicate::expr_fn::*;
    pub use super::function::string::expr_fn::*;
    pub use super::function::r#struct::expr_fn::*;
    pub use super::function::table::expr_fn::*;
    pub use super::function::url::expr_fn::*;
    pub use super::function::variant::expr_fn::*;
    pub use super::function::window::expr_fn::*;
    pub use super::function::xml::expr_fn::*;
}

/// Returns all default scalar functions
pub fn all_default_scalar_functions() -> Vec<Arc<ScalarUDF>> {
    function::array::functions()
        .into_iter()
        .chain(function::bitmap::functions())
        .chain(function::bitwise::functions())
        .chain(function::collection::functions())
        .chain(function::conditional::functions())
        .chain(function::conversion::functions())
        .chain(function::csv::functions())
        .chain(function::datetime::functions())
        .chain(function::generator::functions())
        .chain(function::hash::functions())
        .chain(function::json::functions())
        .chain(function::lambda::functions())
        .chain(function::map::functions())
        .chain(function::math::functions())
        .chain(function::misc::functions())
        .chain(function::predicate::functions())
        .chain(function::string::functions())
        .chain(function::r#struct::functions())
        .chain(function::url::functions())
        .chain(function::variant::functions())
        .chain(function::xml::functions())
        .collect::<Vec<_>>()
}

/// Returns all default higher-order functions, which take lambda functions as arguments
pub fn all_default_higher_order_functions() -> Vec<Arc<HigherOrderUDF>> {
    function::lambda::higher_order_functions()
}

/// Returns all default aggregate functions
pub fn all_default_aggregate_functions() -> Vec<Arc<AggregateUDF>> {
    function::aggregate::functions()
}

/// Returns all default window functions
pub fn all_default_window_functions() -> Vec<Arc<WindowUDF>> {
    function::window::functions()
}

/// Returns all default table functions
pub fn all_default_table_functions() -> Vec<Arc<TableFunction>> {
    function::table::functions()
}

/// Registers all enabled packages with a [`FunctionRegistry`], overriding any existing
/// functions if there is a name clash.
///
/// Higher-order functions are left out if the registry does not support them, which is the
/// default for [`FunctionRegistry::register_higher_order_function`].
pub fn register_all(registry: &mut dyn FunctionRegistry) -> Result<()> {
    let scalar_functions: Vec<Arc<ScalarUDF>> = all_default_scalar_functions();
    scalar_functions.into_iter().try_for_each(|udf| {
        let existing_udf = registry.register_udf(udf)?;
        if let Some(existing_udf) = existing_udf {
            debug!("Overwrite existing UDF: {}", existing_udf.name());
        }
        Ok(()) as Result<()>
    })?;

    for function in all_default_higher_order_functions() {
        match registry.register_higher_order_function(function) {
            Ok(Some(existing)) => {
                debug!("Overwrite existing higher-order UDF: {}", existing.name());
            }
            Ok(None) => {}
            Err(DataFusionError::NotImplemented(message)) => {
                debug!("Skip higher-order functions: {message}");
                break;
            }
            Err(e) => return Err(e),
        }
    }

    let aggregate_functions: Vec<Arc<AggregateUDF>> = all_default_aggregate_functions();
    aggregate_functions.into_iter().try_for_each(|udf| {
        let existing_udaf = registry.register_udaf(udf)?;
        if let Some(existing_udaf) = existing_udaf {
            debug!("Overwrite existing UDAF: {}", existing_udaf.name());
        }
        Ok(()) as Result<()>
    })?;

    let window_functions: Vec<Arc<WindowUDF>> = all_default_window_functions();
    window_functions.into_iter().try_for_each(|udf| {
        let existing_udwf = registry.register_udwf(udf)?;
        if let Some(existing_udwf) = existing_udwf {
            debug!("Overwrite existing UDWF: {}", existing_udwf.name());
        }
        Ok(()) as Result<()>
    })?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_expr::planner::ExprPlanner;
    use datafusion_expr::registry::MemoryFunctionRegistry;
    use std::collections::HashSet;

    #[test]
    fn register_all_registers_higher_order_functions() -> Result<()> {
        let mut registry = MemoryFunctionRegistry::new();
        register_all(&mut registry)?;
        for function in all_default_higher_order_functions() {
            registry.higher_order_function(function.name())?;
        }
        Ok(())
    }

    /// A registry that does not implement `register_higher_order_function`
    struct NoHigherOrderFunctions(MemoryFunctionRegistry);

    impl FunctionRegistry for NoHigherOrderFunctions {
        fn udfs(&self) -> HashSet<String> {
            self.0.udfs()
        }
        fn higher_order_function_names(&self) -> HashSet<String> {
            HashSet::new()
        }
        fn udafs(&self) -> HashSet<String> {
            self.0.udafs()
        }
        fn udwfs(&self) -> HashSet<String> {
            self.0.udwfs()
        }
        fn udf(&self, name: &str) -> Result<Arc<ScalarUDF>> {
            self.0.udf(name)
        }
        fn higher_order_function(&self, name: &str) -> Result<Arc<HigherOrderUDF>> {
            self.0.higher_order_function(name)
        }
        fn udaf(&self, name: &str) -> Result<Arc<AggregateUDF>> {
            self.0.udaf(name)
        }
        fn udwf(&self, name: &str) -> Result<Arc<WindowUDF>> {
            self.0.udwf(name)
        }
        fn register_udf(
            &mut self,
            udf: Arc<ScalarUDF>,
        ) -> Result<Option<Arc<ScalarUDF>>> {
            self.0.register_udf(udf)
        }
        fn register_udaf(
            &mut self,
            udaf: Arc<AggregateUDF>,
        ) -> Result<Option<Arc<AggregateUDF>>> {
            self.0.register_udaf(udaf)
        }
        fn register_udwf(
            &mut self,
            udwf: Arc<WindowUDF>,
        ) -> Result<Option<Arc<WindowUDF>>> {
            self.0.register_udwf(udwf)
        }
        fn expr_planners(&self) -> Vec<Arc<dyn ExprPlanner>> {
            self.0.expr_planners()
        }
    }

    #[test]
    fn register_all_allows_registries_without_higher_order_functions() -> Result<()> {
        let mut registry = NoHigherOrderFunctions(MemoryFunctionRegistry::new());
        register_all(&mut registry)?;
        registry.udf("sha2")?;
        registry.udaf("collect_list")?;
        Ok(())
    }
}
