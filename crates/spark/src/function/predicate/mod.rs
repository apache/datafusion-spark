// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark predicate functions.

pub mod at_least_n_non_nulls;
pub mod isnan;

use datafusion_expr::ScalarUDF;
use datafusion_functions::make_udf_function;
use std::sync::Arc;

make_udf_function!(isnan::SparkIsNaN, isnan);

pub mod expr_fn {
    use datafusion_functions::export_functions;

    export_functions!((
        isnan,
        "Returns true if expr is NaN, and false otherwise. NULL returns false.",
        arg1
    ));
}

pub fn functions() -> Vec<Arc<ScalarUDF>> {
    vec![isnan()]
}
