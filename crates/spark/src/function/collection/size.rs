// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::array::{Array, ArrayRef, AsArray, Int32Array};
use arrow::compute::kernels::length::length as arrow_length;
use arrow::datatypes::{DataType, Field, FieldRef, Int32Type};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, plan_err};
use datafusion_expr::{
    ArrayFunctionArgument, ArrayFunctionSignature, ColumnarValue, Documentation,
    ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
    TypeSignature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;
use std::sync::Arc;

use crate::SparkOptions;

/// Spark-compatible `size` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#size>
#[user_doc(
    doc_section(label = "Array Functions"),
    description = "Returns the number of elements in an array, or the number of entries in a map, as an INT. \
        NULL elements are counted. DataFusion has no built-in `size`. \
        A NULL input returns -1 only when `spark.legacy_size_of_null` is true (the default) \
        and `datafusion.execution.enable_ansi_mode` is false. Otherwise it returns NULL.",
    syntax_example = "size(expr)",
    sql_example = r#"```sql
> SELECT size(array(1, NULL, 3));
3
> SELECT size(map(array('a', 'b'), array(1, 2)));
2
> SELECT size(CAST(NULL AS ARRAY<INT>));
-1
```"#,
    argument(name = "expr", description = "Array or map expression.")
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkSize {
    signature: Signature,
    legacy_size_of_null: bool,
}

impl Default for SparkSize {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkSize {
    pub fn new() -> Self {
        Self {
            legacy_size_of_null: true,
            signature: Signature::one_of(
                vec![
                    // Array Type
                    TypeSignature::ArraySignature(ArrayFunctionSignature::Array {
                        arguments: vec![ArrayFunctionArgument::Array],
                        array_coercion: None,
                    }),
                    // Map Type
                    TypeSignature::ArraySignature(ArrayFunctionSignature::MapArray),
                ],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for SparkSize {
    fn name(&self) -> &str {
        "size"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int32)
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let legacy_size_of_null = !config.execution.enable_ansi_mode
            && config
                .extensions
                .get::<SparkOptions>()
                .is_none_or(|options| options.legacy_size_of_null);
        (legacy_size_of_null != self.legacy_size_of_null).then(|| {
            ScalarUDF::from(Self {
                signature: self.signature.clone(),
                legacy_size_of_null,
            })
        })
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let nullable = !self.legacy_size_of_null && args.arg_fields[0].is_nullable();
        Ok(Arc::new(Field::new(self.name(), DataType::Int32, nullable)))
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(
            |arrays| spark_size_inner(&arrays[0], self.legacy_size_of_null),
            vec![],
        )(&args.args)
    }
}

fn spark_size_inner(array: &ArrayRef, legacy_size_of_null: bool) -> Result<ArrayRef> {
    let lengths: ArrayRef = match array.data_type() {
        DataType::List(_) | DataType::FixedSizeList(_, _) | DataType::Map(_, _) => {
            arrow_length(array)?
        }
        DataType::LargeList(_) => {
            // Arrow's length kernel returns Int64 for LargeList. Spark size returns INT.
            let lengths = array
                .as_list::<i64>()
                .offsets()
                .lengths()
                .map(|len| len as i32)
                .collect::<Vec<_>>();
            Arc::new(Int32Array::new(lengths.into(), array.nulls().cloned()))
        }
        DataType::Null => Arc::new(Int32Array::new_null(array.len())),
        dt => return plan_err!("size function does not support type: {}", dt),
    };

    if legacy_size_of_null && lengths.null_count() > 0 {
        let sizes = lengths
            .as_primitive::<Int32Type>()
            .iter()
            .map(|len| len.unwrap_or(-1));
        return Ok(Arc::new(Int32Array::from_iter_values(sizes)));
    }
    Ok(lengths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_nullability_follows_the_input_only_outside_legacy_mode() -> Result<()> {
        let size = SparkSize::new();
        let mut config = ConfigOptions::default();
        config.execution.enable_ansi_mode = true;
        let ansi = size.with_updated_config(&config).unwrap();

        for nullable in [false, true] {
            let array = DataType::new_list(DataType::Int32, true);
            let fields = [Arc::new(Field::new("a", array, nullable))];
            let args = || ReturnFieldArgs {
                arg_fields: &fields,
                scalar_arguments: &[None],
            };
            assert!(!size.return_field_from_args(args())?.is_nullable());
            assert_eq!(ansi.return_field_from_args(args())?.is_nullable(), nullable);
        }
        Ok(())
    }
}
