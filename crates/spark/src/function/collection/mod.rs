// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark collection functions, such as `element_at` and `size`.

pub mod element_at;
pub mod size;

use datafusion_expr::ScalarUDF;
use datafusion_functions::make_udf_function;
use std::sync::Arc;

make_udf_function!(element_at::SparkElementAt, element_at);
make_udf_function!(element_at::SparkTryElementAt, try_element_at);
make_udf_function!(size::SparkSize, size);

pub mod expr_fn {
    use datafusion_functions::export_functions;

    export_functions!((
        element_at,
        "Returns the array element at the 1-based index, or the map value for the key (Spark semantics).",
        array index
    ));
    export_functions!((
        try_element_at,
        "Like `element_at`, but returns NULL for an array index out of bounds in ANSI mode too.",
        array index
    ));
    export_functions!((size, "Return the size of an array or map.", arg));
}

pub fn functions() -> Vec<Arc<ScalarUDF>> {
    vec![element_at(), try_element_at(), size()]
}
