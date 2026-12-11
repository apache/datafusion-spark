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

/// Spark's `Signum` is a null-intolerant `UnaryMathExpression`, which is always nullable.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant_always_nullable();

/// Spark-compatible `signum` expression, also available as `sign`.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#signum>
#[user_doc(
    doc_section(label = "Math Functions"),
    description = "Returns the sign of `expr` as a DOUBLE: `-1.0` if it is negative, `1.0` if it \
        is positive, and `expr` itself if it is zero, so `-0.0` stays `-0.0`. DataFusion's own \
        `signum` returns `0.0` for both zeros. Returns NaN if `expr` is NaN. Numeric arguments \
        are cast to DOUBLE, so a FLOAT argument returns a DOUBLE, where DataFusion's `signum` \
        returns a FLOAT. Returns NULL if the input is NULL. Interval arguments, which Spark \
        accepts, are not supported yet: https://github.com/apache/datafusion-spark/issues/471",
    syntax_example = "signum(expr)",
    sql_example = r#"```sql
> SELECT signum(40);
1.0
> SELECT signum(-2.5);
-1.0
```"#,
    argument(
        name = "expr",
        description = "Numeric expression, cast to DOUBLE. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkSignum {
    input_types: SparkInputTypes,
    aliases: Vec<String>,
}

impl Default for SparkSignum {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkSignum {
    pub fn new() -> Self {
        Self {
            input_types: SparkInputTypes::new(
                vec![SparkInputType::Double],
                Volatility::Immutable,
            ),
            aliases: vec!["sign".to_string()],
        }
    }
}

impl ScalarUDFImpl for SparkSignum {
    fn name(&self) -> &str {
        "signum"
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.input_types.coerce(self.name(), arg_types)
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let input_types = self.input_types.with_config(config)?;
        Some(ScalarUDF::from(Self {
            input_types,
            aliases: self.aliases.clone(),
        }))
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
                ColumnarValue::Scalar(ScalarValue::Float64(value.map(spark_signum))),
            ),
            ColumnarValue::Array(array) => Ok(ColumnarValue::Array(Arc::new(
                array
                    .as_primitive::<Float64Type>()
                    .unary::<_, Float64Type>(spark_signum),
            )
                as ArrayRef)),
            other => internal_err!(
                "Unexpected argument type for signum after coercion: {}",
                other.data_type()
            ),
        }
    }
}

/// Java's `Math.signum`. `f64::signum` returns `1.0` and `-1.0` for the two zeros,
/// so a zero is returned as it is. NaN is not equal to zero, and `f64::signum`
/// returns NaN for it.
#[inline]
fn spark_signum(value: f64) -> f64 {
    if value == 0.0 { value } else { value.signum() }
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
            SparkSignum::new().invoke_with_args(args).unwrap()
        else {
            unreachable!()
        };
        result.as_primitive::<Float64Type>().clone()
    }

    #[test]
    fn keeps_the_sign_of_zero() {
        let result = run(vec![
            Some(5.5),
            Some(-5.5),
            Some(0.0),
            Some(-0.0),
            Some(f64::NAN),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            None,
        ]);
        assert_eq!(result.value(0), 1.0);
        assert_eq!(result.value(1), -1.0);
        // `0.0 == -0.0`, so the zeros are compared by their bits.
        assert_eq!(result.value(2).to_bits(), 0.0_f64.to_bits());
        assert_eq!(result.value(3).to_bits(), (-0.0_f64).to_bits());
        assert!(result.value(4).is_nan());
        assert_eq!(result.value(5), 1.0);
        assert_eq!(result.value(6), -1.0);
        assert!(result.is_null(7));
    }
}
