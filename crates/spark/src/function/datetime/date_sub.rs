// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::compute;
use arrow::datatypes::{DataType, Date32Type, FieldRef};
use datafusion_common::cast::{
    as_date32_array, as_int8_array, as_int16_array, as_int32_array,
};
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, internal_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

use super::date_add::{coerce_date_and_days, date_and_days_input_types};
use crate::function::implicit_cast::SparkInputTypes;
use crate::function::nullability::{SparkNullability, spark_nullability};

/// Spark's `DateSub` is a null-intolerant `BinaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `date_sub` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#date_sub>
#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = "Returns the date that is `num_days` days before `start_date`. \
        A negative `num_days` moves the date forwards. DataFusion has no built-in `date_sub`. \
        Returns NULL if either input is NULL. \
        The arithmetic wraps around on overflow instead of returning an error. \
        `num_days` is an INT, SMALLINT or TINYINT, or a STRING that is cast to INT. A BIGINT is cast to INT too, \
        because integer literals are BIGINT in DataFusion, where Spark rejects it. Other types are an error, as in Spark. \
        A TIMESTAMP `start_date` is cast to DATE in the session time zone (`datafusion.execution.time_zone`, UTC when unset), and a STRING is cast to DATE.",
    syntax_example = "date_sub(start_date, num_days)",
    sql_example = r#"```sql
> SELECT date_sub(DATE '2016-07-30', 1);
2016-07-29
> SELECT date_sub(DATE '2016-07-30', -5);
2016-08-04
> SELECT date_sub(NULL::DATE, 1);
NULL
```"#,
    argument(
        name = "start_date",
        description = "DATE expression, or a TIMESTAMP or STRING that is cast to DATE. NULL returns NULL."
    ),
    argument(
        name = "num_days",
        description = "INT, SMALLINT or TINYINT number of days to subtract. Negative values add days. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkDateSub {
    input_types: SparkInputTypes,
}

impl Default for SparkDateSub {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkDateSub {
    pub fn new() -> Self {
        Self {
            input_types: date_and_days_input_types(),
        }
    }
}

impl ScalarUDFImpl for SparkDateSub {
    fn name(&self) -> &str {
        "date_sub"
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        coerce_date_and_days(&self.input_types, self.name(), arg_types)
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let input_types = self.input_types.with_config(config)?;
        Some(ScalarUDF::from(Self { input_types }))
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(NULLABILITY.return_field(self.name(), DataType::Date32, args.arg_fields))
    }

    spark_nullability!(NULLABILITY);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let args = self
            .input_types
            .cast_args(args.args, &args.config_options)?;
        make_scalar_function(spark_date_sub, vec![])(&args)
    }
}

fn spark_date_sub(args: &[ArrayRef]) -> Result<ArrayRef> {
    let [date_arg, days_arg] = args else {
        return internal_err!(
            "Spark `date_sub` function requires 2 arguments, got {}",
            args.len()
        );
    };
    let date_array = as_date32_array(date_arg)?;
    let result = match days_arg.data_type() {
        DataType::Int8 => {
            let days_array = as_int8_array(days_arg)?;
            compute::binary::<_, _, _, Date32Type>(
                date_array,
                days_array,
                |date, days| date.wrapping_sub(days as i32),
            )?
        }
        DataType::Int16 => {
            let days_array = as_int16_array(days_arg)?;
            compute::binary::<_, _, _, Date32Type>(
                date_array,
                days_array,
                |date, days| date.wrapping_sub(days as i32),
            )?
        }
        DataType::Int32 => {
            let days_array = as_int32_array(days_arg)?;
            compute::binary::<_, _, _, Date32Type>(
                date_array,
                days_array,
                |date, days| date.wrapping_sub(days),
            )?
        }
        _ => {
            return internal_err!(
                "Spark `date_sub` function: argument must be int8, int16, int32, got {:?}",
                days_arg.data_type()
            );
        }
    };
    Ok(Arc::new(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Field;

    #[test]
    fn test_date_sub_nullability_non_nullable_args() {
        let udf = SparkDateSub::new();
        let date_field = Arc::new(Field::new("d", DataType::Date32, false));
        let days_field = Arc::new(Field::new("n", DataType::Int32, false));

        let result = udf
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[date_field, days_field],
                scalar_arguments: &[None, None],
            })
            .unwrap();

        assert!(!result.is_nullable());
        assert_eq!(result.data_type(), &DataType::Date32);
    }

    #[test]
    fn test_date_sub_nullability_nullable_arg() {
        let udf = SparkDateSub::new();
        let date_field = Arc::new(Field::new("d", DataType::Date32, false));
        let nullable_days_field = Arc::new(Field::new("n", DataType::Int32, true));

        let result = udf
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[date_field, nullable_days_field],
                scalar_arguments: &[None, None],
            })
            .unwrap();

        assert!(result.is_nullable());
        assert_eq!(result.data_type(), &DataType::Date32);
    }
}
