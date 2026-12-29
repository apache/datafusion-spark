// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use arrow::array::{Array, ArrayRef, AsArray, NullArray};
use arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{
    DataFusionError, Result, ScalarValue, exec_datafusion_err, internal_err,
};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Volatility,
};
use datafusion_macros::user_doc;

/// The error `raise_error` (and `assert_true`, which lowers to it) raises, in
/// Spark 4.0+ form: the `USER_RAISED_EXCEPTION` error class (SQLSTATE `P0001`)
/// with the message as its `errorMessage` parameter.
pub(crate) fn user_raised_exception_error(message: &str) -> DataFusionError {
    exec_datafusion_err!("[USER_RAISED_EXCEPTION] {message} SQLSTATE: P0001")
}

/// Spark-compatible `raise_error` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#raise_error>
#[user_doc(
    doc_section(label = "Other Functions"),
    description = "Raises a runtime error with `expr` as the message, every time it is evaluated. \
        The error is `[USER_RAISED_EXCEPTION] <expr> SQLSTATE: P0001` (Spark 4.0+ form; in Spark 3.4/3.5 \
        it is a bare `java.lang.RuntimeException`). The argument is implicitly cast to STRING, so \
        `raise_error(1)` raises with message `1`, and a NULL argument raises with message `null`. \
        The return type is VOID (`Null`), so it can sit in a `CASE` branch alongside any other type. \
        It is volatile and never foldable, so it only fires for rows that actually evaluate it: it does not \
        raise during planning or constant folding, and it does not raise for zero input rows. \
        The legacy flag `spark.sql.legacy.raiseErrorWithoutErrorClass` is not supported: the error-class form \
        is always used. DataFusion has no built-in `raise_error`.",
    syntax_example = "raise_error(expr)",
    sql_example = r#"```sql
> SELECT raise_error('custom error message');
-- error: [USER_RAISED_EXCEPTION] custom error message SQLSTATE: P0001
> SELECT raise_error(NULL);
-- error: [USER_RAISED_EXCEPTION] null SQLSTATE: P0001
> SELECT raise_error(1);
-- error: [USER_RAISED_EXCEPTION] 1 SQLSTATE: P0001
```"#,
    argument(
        name = "expr",
        description = "The error message, implicitly cast to STRING. NULL raises with message `null`."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkRaiseError {
    input_types: SparkInputTypes,
}

impl Default for SparkRaiseError {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkRaiseError {
    pub fn new() -> Self {
        Self {
            // Spark's `RaiseError.inputTypes`: `ImplicitCastInputTypes` with
            // `StringType`, so the analyzer casts other atomic inputs to STRING.
            // Volatile, so the constant folder never evaluates it at plan time.
            input_types: SparkInputTypes::new(
                vec![SparkInputType::String],
                Volatility::Volatile,
            ),
        }
    }
}

impl ScalarUDFImpl for SparkRaiseError {
    fn name(&self) -> &str {
        "raise_error"
    }

    fn signature(&self) -> &datafusion_expr::Signature {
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
        Ok(DataType::Null)
    }

    fn return_field_from_args(
        &self,
        _args: datafusion_expr::ReturnFieldArgs,
    ) -> Result<FieldRef> {
        // `RaiseError` is nullable, and it is NOT null-intolerant in the
        // `NullPropagation` sense: `raise_error(NULL)` raises with message
        // `null` instead of returning NULL, so the nullability `simplify`
        // must not replace it with a NULL literal.
        Ok(Arc::new(Field::new(self.name(), DataType::Null, true)))
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [arg] = take_function_args(self.name(), args.args)?;
        match &arg {
            ColumnarValue::Scalar(scalar) => {
                Err(user_raised_exception_error(&scalar_message(scalar)?))
            }
            ColumnarValue::Array(array) => {
                if array.is_empty() {
                    // Zero input rows: no error, like Spark.
                    return Ok(ColumnarValue::Array(Arc::new(NullArray::new(0))));
                }
                // Spark raises for the first row that evaluates the expression.
                Err(user_raised_exception_error(&array_message(array, 0)?))
            }
        }
    }
}

/// The message of a scalar argument: the string itself, or `null` for NULL
/// (Spark 4.x formats the parameter as the string `null`).
fn scalar_message(scalar: &ScalarValue) -> Result<String> {
    match scalar {
        ScalarValue::Utf8(value)
        | ScalarValue::LargeUtf8(value)
        | ScalarValue::Utf8View(value) => {
            Ok(value.clone().unwrap_or_else(|| "null".to_string()))
        }
        other => internal_err!("raise_error expects a string argument, got {other:?}"),
    }
}

/// The message of one row of an array argument: the string itself, or `null`
/// for a NULL row.
fn array_message(array: &ArrayRef, row: usize) -> Result<String> {
    if array.is_null(row) {
        return Ok("null".to_string());
    }
    // The argument was coerced to a string type, so it is one of the three
    // string layouts (a dictionary is unwrapped to its values by coercion).
    match array.data_type() {
        DataType::Utf8 => Ok(array.as_string::<i32>().value(row).to_string()),
        DataType::LargeUtf8 => Ok(array.as_string::<i64>().value(row).to_string()),
        DataType::Utf8View => Ok(array.as_string_view().value(row).to_string()),
        other => internal_err!("raise_error expects a string argument, got {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::StringArray;
    use datafusion_common::config::ConfigOptions;

    fn invoke(args: Vec<ColumnarValue>, number_rows: usize) -> Result<ColumnarValue> {
        let arg_fields = args
            .iter()
            .map(|arg| Field::new("a", arg.data_type(), true).into())
            .collect::<Vec<_>>();
        let func_args = ScalarFunctionArgs {
            args,
            arg_fields,
            number_rows,
            return_field: Field::new("f", DataType::Null, true).into(),
            config_options: Arc::new(ConfigOptions::default()),
        };
        SparkRaiseError::new().invoke_with_args(func_args)
    }

    fn error_message(result: Result<ColumnarValue>) -> String {
        match result {
            Ok(value) => panic!("expected an error, got {value:?}"),
            Err(err) => err.to_string(),
        }
    }

    #[test]
    fn test_return_type_is_null_and_nullable() -> Result<()> {
        let func = SparkRaiseError::new();
        assert_eq!(func.return_type(&[DataType::Utf8])?, DataType::Null);
        let field = func.return_field_from_args(datafusion_expr::ReturnFieldArgs {
            arg_fields: &[Arc::new(Field::new("a", DataType::Utf8, true))],
            scalar_arguments: &[None],
        })?;
        assert_eq!(field.data_type(), &DataType::Null);
        assert!(field.is_nullable(), "raise_error is nullable");
        Ok(())
    }

    #[test]
    fn test_scalar_message_errors() {
        let message = error_message(invoke(
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                "custom error message".to_string(),
            )))],
            1,
        ));
        assert!(
            message
                .contains("[USER_RAISED_EXCEPTION] custom error message SQLSTATE: P0001"),
            "unexpected error message: {message}"
        );
    }

    #[test]
    fn test_null_message_is_the_string_null() {
        let message = error_message(invoke(
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(None))],
            1,
        ));
        assert!(
            message.contains("[USER_RAISED_EXCEPTION] null SQLSTATE: P0001"),
            "unexpected error message: {message}"
        );
    }

    #[test]
    fn test_empty_input_is_ok() -> Result<()> {
        let result = invoke(
            vec![ColumnarValue::Array(Arc::new(StringArray::from(Vec::<
                Option<&str>,
            >::new(
            ))))],
            0,
        )?;
        match result {
            ColumnarValue::Array(array) => {
                assert_eq!(array.len(), 0);
                assert_eq!(array.data_type(), &DataType::Null);
            }
            other => panic!("expected an array, got {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn test_array_raises_with_first_row_message() {
        let message = error_message(invoke(
            vec![ColumnarValue::Array(Arc::new(StringArray::from(vec![
                Some("too big: 8"),
                Some("too big: 9"),
            ])))],
            2,
        ));
        assert!(
            message.contains("[USER_RAISED_EXCEPTION] too big: 8 SQLSTATE: P0001"),
            "unexpected error message: {message}"
        );
    }

    #[test]
    fn test_array_first_row_null_raises_with_null() {
        let message = error_message(invoke(
            vec![ColumnarValue::Array(Arc::new(StringArray::from(vec![
                None,
                Some("too big: 9"),
            ])))],
            2,
        ));
        assert!(
            message.contains("[USER_RAISED_EXCEPTION] null SQLSTATE: P0001"),
            "unexpected error message: {message}"
        );
    }

    #[test]
    fn test_empty_string_message() {
        let message = error_message(invoke(
            vec![ColumnarValue::Scalar(ScalarValue::Utf8(
                Some(String::new()),
            ))],
            1,
        ));
        assert!(
            message.contains("[USER_RAISED_EXCEPTION]  SQLSTATE: P0001"),
            "unexpected error message: {message}"
        );
    }
}
