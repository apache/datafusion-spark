// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark predicate functions.

use datafusion_expr::ScalarUDF;
use datafusion_functions::make_udf_function;
use std::sync::Arc;

pub mod at_least_n_non_nulls;
pub mod rlike;

make_udf_function!(rlike::SparkRLike, rlike, rlike::SparkRLike::rlike);
make_udf_function!(rlike::SparkRLike, regexp, rlike::SparkRLike::regexp);
make_udf_function!(
    rlike::SparkRLike,
    regexp_like,
    rlike::SparkRLike::regexp_like
);

pub mod expr_fn {
    use datafusion_functions::export_functions;

    export_functions!((
        rlike,
        "Returns true if the Java regular expression `regexp` matches anywhere in `str`.",
        str regexp
    ));
    export_functions!((
        regexp,
        "Returns true if the Java regular expression `regexp` matches anywhere in `str`.",
        str regexp
    ));
    export_functions!((
        regexp_like,
        "Returns true if the Java regular expression `regexp` matches anywhere in `str`.",
        str regexp
    ));
}

pub fn functions() -> Vec<Arc<ScalarUDF>> {
    vec![rlike(), regexp(), regexp_like()]
}
