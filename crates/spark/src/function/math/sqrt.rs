// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::nullability::{SparkNullability, spark_nullability};
use arrow::array::{ArrayRef, AsArray};
use arrow::datatypes::{DataType, Float64Type};
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, ScalarValue, internal_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_macros::user_doc;
use std::sync::Arc;

/// Spark's `Sqrt` is a null-intolerant `UnaryMathExpression`, which is always nullable.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant_always_nullable();

/// Spark-compatible `sqrt` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#sqrt>
#[user_doc(
    doc_section(label = "Math Functions"),
    description = "Returns the square root of `expr` as a DOUBLE, as `java.lang.Math.sqrt` \
        does: a negative value returns NaN, not an error, and `-0.0` returns `-0.0`. \
        Numeric arguments are cast to DOUBLE. Returns NULL if the input is NULL.",
    syntax_example = "sqrt(expr)",
    sql_example = r#"```sql
> SELECT sqrt(4);
2.0
> SELECT sqrt(-1);
NaN
```"#,
    argument(
        name = "expr",
        description = "Numeric expression, cast to DOUBLE. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkSqrt {
    input_types: SparkInputTypes,
}

impl Default for SparkSqrt {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkSqrt {
    pub fn new() -> Self {
        Self {
            input_types: SparkInputTypes::new(
                vec![SparkInputType::Double],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for SparkSqrt {
    fn name(&self) -> &str {
        "sqrt"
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
        Ok(DataType::Float64)
    }

    spark_nullability!(NULLABILITY, return_type);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [arg] = take_function_args(self.name(), args.args)?;

        match arg {
            ColumnarValue::Scalar(ScalarValue::Float64(value)) => Ok(
                ColumnarValue::Scalar(ScalarValue::Float64(value.map(f64::sqrt))),
            ),
            ColumnarValue::Array(array) => Ok(ColumnarValue::Array(Arc::new(
                array
                    .as_primitive::<Float64Type>()
                    .unary::<_, Float64Type>(f64::sqrt),
            )
                as ArrayRef)),
            other => internal_err!(
                "Unexpected argument type for sqrt after coercion: {}",
                other.data_type()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Array, Float64Array};

    fn run(values: Vec<Option<f64>>) -> Float64Array {
        let args = ScalarFunctionArgs {
            args: vec![ColumnarValue::Array(Arc::new(Float64Array::from(values)))],
            arg_fields: vec![],
            number_rows: 0,
            return_field: Arc::new(arrow::datatypes::Field::new(
                "r",
                DataType::Float64,
                true,
            )),
            config_options: Arc::new(ConfigOptions::default()),
        };
        let ColumnarValue::Array(result) =
            SparkSqrt::new().invoke_with_args(args).unwrap()
        else {
            unreachable!()
        };
        result.as_primitive::<Float64Type>().clone()
    }

    #[test]
    fn negative_is_nan_and_negative_zero_is_kept() {
        let result = run(vec![
            Some(4.0),
            Some(-1.0),
            Some(0.0),
            Some(-0.0),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            None,
        ]);
        assert_eq!(result.value(0), 2.0);
        assert!(result.value(1).is_nan());
        assert_eq!(result.value(2).to_bits(), 0.0_f64.to_bits());
        assert_eq!(result.value(3).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(result.value(4), f64::INFINITY);
        assert!(result.value(5).is_nan());
        assert!(result.is_null(6));
    }
}
