// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark JSON functions, such as `get_json_object`, `json_array_length` and `json_tuple`.

pub mod get_json_object;
mod jackson;
pub mod json_array_length;
pub mod json_tuple;
pub mod to_json;

use datafusion_expr::ScalarUDF;
use datafusion_functions::make_udf_function;
use std::sync::Arc;

make_udf_function!(get_json_object::GetJsonObject, get_json_object);
make_udf_function!(json_array_length::JsonArrayLength, json_array_length);
make_udf_function!(json_tuple::JsonTuple, json_tuple);
make_udf_function!(to_json::SparkToJson, to_json);

pub mod expr_fn {
    use datafusion_functions::export_functions;

    export_functions!((
        get_json_object,
        "Returns the value at a path in a JSON string, as a string, or NULL if there is none.",
        json path
    ));
    export_functions!((
        json_array_length,
        "Returns the number of elements in the outermost JSON array, or NULL if the input is not a valid JSON array.",
        arg1
    ));
    export_functions!((
        json_tuple,
        "Extracts top-level fields from a JSON string and returns them as a struct.",
        args,
    ));
    export_functions!((
        to_json,
        "Serializes a struct, map or array value to a JSON string, following Spark's `to_json`; NULL struct fields are omitted and a NULL input produces NULL.",
        input
    ));
}

pub fn functions() -> Vec<Arc<ScalarUDF>> {
    vec![
        get_json_object(),
        json_array_length(),
        json_tuple(),
        to_json(),
    ]
}
