// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark higher-order (lambda) functions, such as `filter`.

pub mod filter;

use datafusion_expr::{HigherOrderUDF, ScalarUDF};
use std::sync::{Arc, LazyLock};

/// Returns the [`HigherOrderUDF`] for `filter`, the same instance on every call.
pub fn filter() -> Arc<HigherOrderUDF> {
    static INSTANCE: LazyLock<Arc<HigherOrderUDF>> = LazyLock::new(|| {
        Arc::new(HigherOrderUDF::new_from_impl(filter::SparkFilter::new()))
    });
    Arc::clone(&INSTANCE)
}

pub mod expr_fn {
    use datafusion_expr::Expr;
    use datafusion_expr::expr::HigherOrderFunction;

    /// Returns the elements of the array for which the lambda function returns true.
    pub fn filter(array: Expr, lambda: Expr) -> Expr {
        Expr::HigherOrderFunction(HigherOrderFunction::new(
            super::filter(),
            vec![array, lambda],
        ))
    }
}

/// Lambda functions are not scalar functions. See [`higher_order_functions`].
pub fn functions() -> Vec<Arc<ScalarUDF>> {
    vec![]
}

/// Returns all the functions of this package.
pub fn higher_order_functions() -> Vec<Arc<HigherOrderUDF>> {
    vec![filter()]
}
