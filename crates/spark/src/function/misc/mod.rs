// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark miscellaneous functions, such as `equal_null`.

use datafusion_expr::ScalarUDF;
use datafusion_functions::make_udf_function;
use std::sync::Arc;

mod assert_true;
mod equal_null;
mod raise_error;

make_udf_function!(assert_true::SparkAssertTrue, assert_true);
make_udf_function!(equal_null::SparkEqualNull, equal_null);
make_udf_function!(raise_error::SparkRaiseError, raise_error);

pub mod expr_fn {
    use datafusion_functions::export_functions;

    export_functions!((
        assert_true,
        "Returns NULL when expr is true and raises an error otherwise, including when expr is NULL.",
        expr message
    ));

    export_functions!((
        equal_null,
        "Returns true if arg1 equals arg2, or if both are NULL; false otherwise",
        arg1 arg2
    ));

    export_functions!((
        raise_error,
        "Raises a runtime error with expr as the message.",
        expr
    ));
}

pub fn functions() -> Vec<Arc<ScalarUDF>> {
    vec![assert_true(), equal_null(), raise_error()]
}
