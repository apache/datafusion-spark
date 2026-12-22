// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use arrow::array::{Array, ArrayRef, AsArray, BooleanArray};
use arrow::datatypes::{DataType, Field, FieldRef, Float32Type, Float64Type};
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, ScalarValue, internal_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility,
};
use datafusion_macros::user_doc;
use std::sync::Arc;

/// Spark-compatible `isnan` expression.
///
/// Spark's `IsNaN` is a predicate that is never NULL: `isnan(NULL)` is `false`.
/// DataFusion's own `isnan` returns NULL for a NULL input.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#isnan>
#[user_doc(
    doc_section(label = "Predicate Functions"),
    description = "Returns `true` if `expr` is NaN, and `false` otherwise. Unlike DataFusion's \
        own `isnan`, a NULL input returns `false`, not NULL. The argument is a DOUBLE or a \
        FLOAT; other numeric arguments are cast to DOUBLE.",
    syntax_example = "isnan(expr)",
    sql_example = r#"```sql
> SELECT isnan(CAST('NaN' AS DOUBLE));
true
> SELECT isnan(1.5);
false
> SELECT isnan(NULL);
false
```"#,
    argument(
        name = "expr",
        description = "Floating-point expression. NULL returns `false`."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkIsNaN {
    input_types: SparkInputTypes,
}

impl Default for SparkIsNaN {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkIsNaN {
    pub fn new() -> Self {
        Self {
            // `TypeCollection(DoubleType, FloatType)`
            input_types: SparkInputTypes::new(
                vec![SparkInputType::OneOf(vec![
                    SparkInputType::Double,
                    SparkInputType::Float,
                ])],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for SparkIsNaN {
    fn name(&self) -> &str {
        "isnan"
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.input_types.coerce(self.name(), arg_types)
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let input_types = self.input_types.with_config(config)?;
        Some(ScalarUDF::from(Self { input_types }))
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    /// `IsNaN` overrides `nullable` to `false`.
    fn return_field_from_args(&self, _args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(Arc::new(Field::new(self.name(), DataType::Boolean, false)))
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [arg] = take_function_args(self.name(), args.args)?;

        match arg {
            ColumnarValue::Scalar(ScalarValue::Float64(value)) => {
                Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(
                    value.is_some_and(f64::is_nan),
                ))))
            }
            ColumnarValue::Scalar(ScalarValue::Float32(value)) => {
                Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(
                    value.is_some_and(f32::is_nan),
                ))))
            }
            ColumnarValue::Array(array) => {
                let result: BooleanArray = match array.data_type() {
                    DataType::Float64 => array
                        .as_primitive::<Float64Type>()
                        .iter()
                        .map(|v| Some(v.is_some_and(f64::is_nan)))
                        .collect(),
                    DataType::Float32 => array
                        .as_primitive::<Float32Type>()
                        .iter()
                        .map(|v| Some(v.is_some_and(f32::is_nan)))
                        .collect(),
                    other => {
                        return internal_err!(
                            "Unexpected argument type for isnan after coercion: {other}"
                        );
                    }
                };
                Ok(ColumnarValue::Array(Arc::new(result) as ArrayRef))
            }
            other => internal_err!(
                "Unexpected argument type for isnan after coercion: {}",
                other.data_type()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Float32Array, Float64Array};

    fn run(array: ArrayRef) -> BooleanArray {
        let args = ScalarFunctionArgs {
            args: vec![ColumnarValue::Array(array)],
            arg_fields: vec![],
            number_rows: 0,
            return_field: Arc::new(Field::new("r", DataType::Boolean, false)),
            config_options: Arc::new(ConfigOptions::default()),
        };
        let ColumnarValue::Array(result) =
            SparkIsNaN::new().invoke_with_args(args).unwrap()
        else {
            unreachable!()
        };
        result.as_boolean().clone()
    }

    #[test]
    fn null_is_not_nan() {
        let result = run(Arc::new(Float64Array::from(vec![
            Some(f64::NAN),
            Some(1.0),
            Some(f64::INFINITY),
            None,
        ])));
        assert_eq!(result.null_count(), 0);
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            vec![Some(true), Some(false), Some(false), Some(false)]
        );

        let result = run(Arc::new(Float32Array::from(vec![
            Some(f32::NAN),
            Some(-0.0),
            None,
        ])));
        assert_eq!(result.null_count(), 0);
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            vec![Some(true), Some(false), Some(false)]
        );
    }
}
