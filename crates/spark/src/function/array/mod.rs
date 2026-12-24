// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark array functions, such as `array`, `array_contains`, `array_max`, `array_remove`, `array_repeat`, `shuffle`, `slice` and `sort_array`.

pub mod array_contains;
pub mod array_extrema;
pub mod array_insert;
pub mod array_position;
pub mod array_remove;
pub mod repeat;
pub mod shuffle;
pub mod slice;
pub mod sort_array;
pub mod spark_array;

use datafusion_expr::ScalarUDF;
use datafusion_functions::make_udf_function;
use std::sync::Arc;

make_udf_function!(array_contains::SparkArrayContains, spark_array_contains);
make_udf_function!(array_insert::SparkArrayInsert, array_insert);
make_udf_function!(array_position::SparkArrayPosition, array_position);
make_udf_function!(array_extrema::SparkArrayMax, array_max);
make_udf_function!(array_extrema::SparkArrayMin, array_min);
make_udf_function!(array_remove::SparkArrayRemove, array_remove);
make_udf_function!(spark_array::SparkArray, array);
make_udf_function!(shuffle::SparkShuffle, shuffle);
make_udf_function!(repeat::SparkArrayRepeat, array_repeat);
make_udf_function!(slice::SparkSlice, slice);
make_udf_function!(sort_array::SparkSortArray, sort_array);

pub mod expr_fn {
    use datafusion_functions::export_functions;

    export_functions!((
        spark_array_contains,
        "Returns true if the array contains the element (Spark semantics).",
        array element
    ));
    export_functions!((
        array_insert,
        "Places an item into the array at the given 1-based index (negative counts from the end).",
        array pos item
    ));
    export_functions!((
        array_position,
        "Returns the 1-based position of the element in the array, or 0 if not found (Spark semantics).",
        array element
    ));
    export_functions!((
        array_max,
        "Returns the maximum non-NULL element of the array (Spark semantics).",
        array
    ));
    export_functions!((
        array_min,
        "Returns the minimum non-NULL element of the array (Spark semantics).",
        array
    ));
    export_functions!((
        array_remove,
        "Removes all elements equal to the element from the array (Spark semantics).",
        array element
    ));
    export_functions!((array, "Returns an array with the given elements.", args));
    export_functions!((
        shuffle,
        "Returns a random permutation of the given array.",
        args
    ));
    export_functions!((
        array_repeat,
        "returns an array containing element count times.",
        element count
    ));
    export_functions!((
        slice,
        "Returns a slice of the array from the start index with the given length.",
        array start length
    ));
    export_functions!((
        sort_array,
        "Sorts the array in ascending order, or in descending order if the second argument is false (Spark semantics).",
        args,
    ));
}

pub fn functions() -> Vec<Arc<ScalarUDF>> {
    vec![
        spark_array_contains(),
        array_insert(),
        array_position(),
        array_max(),
        array_min(),
        array_remove(),
        array(),
        shuffle(),
        array_repeat(),
        slice(),
        sort_array(),
    ]
}
