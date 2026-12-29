// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::misc::raise_error::{SparkRaiseError, user_raised_exception_error};
use arrow::array::{Array, AsArray, NullArray};
use arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::cast::as_boolean_array;
use datafusion_common::config::ConfigOptions;
use datafusion_common::{Result, ScalarValue, internal_err, plan_err};
use datafusion_expr::expr::ScalarFunction;
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::{
    ColumnarValue, Documentation, Expr, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility, lit, when,
};
use datafusion_macros::user_doc;

/// Spark-compatible `assert_true` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#assert_true>
#[user_doc(
    doc_section(label = "Other Functions"),
    description = "Returns NULL when `expr` is true and raises an error otherwise, including when `expr` is NULL. \
        It is a `RuntimeReplaceable` that Spark rewrites to `If(expr, NULL, raise_error(message))`, and this \
        implementation does the same rewrite in `simplify`, so the two-argument form and the default message \
        both go through `raise_error`. When `message` is omitted the default is `'<expr>' is not true!`, where \
        `<expr>` is the condition as Spark 4.1+ renders it with `toPrettySQL`: binary conditions are parenthesised \
        (`'(0 < 1)' is not true!`) and literals are not (`'false' is not true!`, `'NULL' is not true!`). A cast \
        condition renders as DataFusion writes it (`'CAST(0 AS Boolean)' is not true!`), where Spark 4.1+ writes `'0'`; \
        the two-argument form with the message supplied by the caller is the primary API for an exact message. \
        The error is `[USER_RAISED_EXCEPTION] <message> SQLSTATE: P0001` (Spark 4.0+ form). The result type is \
        VOID (`Null`). It is volatile and never foldable, so it does not fail at plan time and does not fire for \
        rows an enclosing conditional does not evaluate. DataFusion has no built-in `assert_true`.",
    syntax_example = "assert_true(expr[, message])",
    sql_example = r#"```sql
> SELECT assert_true(0 < 1);
NULL
> SELECT assert_true(false);
-- error: [USER_RAISED_EXCEPTION] 'false' is not true! SQLSTATE: P0001
> SELECT assert_true(false, 'custom error message');
-- error: [USER_RAISED_EXCEPTION] custom error message SQLSTATE: P0001
> SELECT assert_true(null);
-- error: [USER_RAISED_EXCEPTION] 'NULL' is not true! SQLSTATE: P0001
```"#,
    argument(
        name = "expr",
        description = "BOOLEAN expression. True returns NULL; false or NULL raises an error."
    ),
    argument(
        name = "message",
        description = "Optional error message, implicitly cast to STRING. NULL raises with message `null`. \
            Defaults to `'<expr>' is not true!`."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkAssertTrue {
    signature: Signature,
    input_types_1: SparkInputTypes,
    input_types_2: SparkInputTypes,
}

impl Default for SparkAssertTrue {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkAssertTrue {
    pub fn new() -> Self {
        Self {
            // `user_defined`: the actual coercion is done by `coerce_types`
            // below, which reports Spark's `DATATYPE_MISMATCH` errors. With
            // `Exact` signatures DataFusion coerces against the signature
            // itself and never calls `coerce_types`, so a wrong-typed argument
            // fails with DataFusion's generic coercion error instead.
            signature: Signature::user_defined(Volatility::Volatile),
            // `assert_true(expr)`: the condition is BOOLEAN.
            input_types_1: SparkInputTypes::new(
                vec![SparkInputType::Boolean],
                Volatility::Volatile,
            ),
            // `assert_true(expr, message)`: the message is implicitly cast to
            // STRING by `raise_error`.
            input_types_2: SparkInputTypes::new(
                vec![SparkInputType::Boolean, SparkInputType::String],
                Volatility::Volatile,
            ),
        }
    }
}

impl ScalarUDFImpl for SparkAssertTrue {
    fn name(&self) -> &str {
        "assert_true"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        match arg_types.len() {
            1 => self.input_types_1.coerce(self.name(), arg_types),
            2 => self.input_types_2.coerce(self.name(), arg_types),
            n => plan_err!(
                "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION] The `assert_true` requires 1 to 2 parameters but \
                 the actual number is {n}. Please, refer to \
                 'https://spark.apache.org/docs/latest/sql-ref-functions.html' for a fix. \
                 SQLSTATE: 42605"
            ),
        }
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let input_types_1 = self.input_types_1.with_config(config)?;
        let input_types_2 = self.input_types_2.with_config(config)?;
        Some(ScalarUDF::from(Self {
            signature: self.signature.clone(),
            input_types_1,
            input_types_2,
        }))
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Null)
    }

    fn return_field_from_args(
        &self,
        _args: datafusion_expr::ReturnFieldArgs,
    ) -> Result<FieldRef> {
        Ok(Arc::new(Field::new(self.name(), DataType::Null, true)))
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        // The eager path, used only when a plan reaches here directly (for
        // example a physical execution that bypasses the logical optimizer, as
        // with Comet). Normal planning rewrites the call in `simplify` below,
        // so this is a fallback with the same semantics. The default message
        // here is value-based — `'false' is not true!` or `'NULL' is not true!` —
        // because the expression text is not available at execution time; the
        // `simplify` rewrite is the path that renders the expression.
        let Some(cond) = args.args.first() else {
            return internal_err!("assert_true expects 1 or 2 arguments");
        };
        let message = args.args.get(1);
        match cond {
            ColumnarValue::Scalar(scalar) => {
                let passes = matches!(scalar, ScalarValue::Boolean(Some(true)));
                if passes {
                    return Ok(ColumnarValue::Scalar(ScalarValue::Null));
                }
                let default = match scalar {
                    ScalarValue::Boolean(None) | ScalarValue::Null => {
                        "'NULL' is not true!"
                    }
                    _ => "'false' is not true!",
                };
                Err(user_raised_exception_error(&message_text(
                    message, None, default,
                )?))
            }
            ColumnarValue::Array(array) => {
                let cond_array = as_boolean_array(array)?;
                for row in 0..cond_array.len() {
                    if cond_array.is_null(row) || !cond_array.value(row) {
                        let default = if cond_array.is_null(row) {
                            "'NULL' is not true!"
                        } else {
                            "'false' is not true!"
                        };
                        return Err(user_raised_exception_error(&message_text(
                            message,
                            Some(row),
                            default,
                        )?));
                    }
                }
                Ok(ColumnarValue::Array(Arc::new(NullArray::new(
                    cond_array.len(),
                ))))
            }
        }
    }

    fn simplify(
        &self,
        args: Vec<Expr>,
        _info: &SimplifyContext,
    ) -> Result<ExprSimplifyResult> {
        // Spark's lowering: `assert_true(expr[, message])` becomes
        // `If(expr, NULL, raise_error(message))`. The condition is referenced
        // only once, so a volatile condition is still evaluated exactly once,
        // and the `CASE` is lazy: `raise_error` only fires for rows where the
        // condition is false or NULL. `raise_error` is volatile, so the
        // rewritten expression is never constant-folded at plan time.
        let (cond, message) = match args.as_slice() {
            [cond] => (cond.clone(), default_message(cond)),
            [cond, message] => (cond.clone(), message.clone()),
            _ => {
                return plan_err!(
                    "[WRONG_NUM_ARGS.WITHOUT_SUGGESTION] The `assert_true` requires 1 to 2 parameters but \
                     the actual number is {}. Please, refer to \
                     'https://spark.apache.org/docs/latest/sql-ref-functions.html' for a fix. \
                     SQLSTATE: 42605",
                    args.len()
                );
            }
        };
        let raise = Expr::ScalarFunction(ScalarFunction::new_udf(
            Arc::new(ScalarUDF::from(SparkRaiseError::new())),
            vec![message],
        ));
        let case_expr = when(cond, lit(ScalarValue::Null)).otherwise(raise)?;
        Ok(ExprSimplifyResult::Simplified(case_expr))
    }
}

/// The default message `'<cond>' is not true!`, with the condition rendered as
/// Spark 4.1+ `toPrettySQL` renders it: binary conditions (and `NOT`) are
/// parenthesised, literals and other expressions are not.
fn default_message(cond: &Expr) -> Expr {
    let rendered = match cond {
        Expr::BinaryExpr(_) | Expr::Not(_) => format!("({cond})"),
        // Render a literal from its value (`false`, `NULL`): `Expr`'s display
        // writes `Boolean(false)` for a boolean literal.
        Expr::Literal(scalar, _) => format!("{scalar}"),
        _ => format!("{cond}"),
    };
    Expr::Literal(
        ScalarValue::new_utf8(format!("'{rendered}' is not true!")),
        None,
    )
}

/// The message to raise with: the caller's message for the failing row, or the
/// default when no message was supplied. A NULL message raises with `null`
/// (Spark 4.x formats the parameter as the string `null`).
fn message_text(
    message: Option<&ColumnarValue>,
    row: Option<usize>,
    default: &str,
) -> Result<String> {
    let Some(message) = message else {
        return Ok(default.to_string());
    };
    match message {
        ColumnarValue::Scalar(scalar) => match scalar {
            ScalarValue::Utf8(value)
            | ScalarValue::LargeUtf8(value)
            | ScalarValue::Utf8View(value) => {
                Ok(value.clone().unwrap_or_else(|| "null".to_string()))
            }
            other => internal_err!("assert_true expects a string message, got {other:?}"),
        },
        ColumnarValue::Array(array) => {
            let row = row.unwrap_or(0);
            if array.is_null(row) {
                return Ok("null".to_string());
            }
            match array.data_type() {
                DataType::Utf8 => Ok(array.as_string::<i32>().value(row).to_string()),
                DataType::LargeUtf8 => {
                    Ok(array.as_string::<i64>().value(row).to_string())
                }
                DataType::Utf8View => Ok(array.as_string_view().value(row).to_string()),
                other => {
                    internal_err!("assert_true expects a string message, got {other}")
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, BooleanArray, StringArray};
    use datafusion_common::config::ConfigOptions;
    use datafusion_common::{DFSchema, ScalarValue};
    use datafusion_expr::{col, lit};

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
        SparkAssertTrue::new().invoke_with_args(func_args)
    }

    fn error_message(result: Result<ColumnarValue>) -> String {
        match result {
            Ok(value) => panic!("expected an error, got {value:?}"),
            Err(err) => err.to_string(),
        }
    }

    fn simplify_context() -> SimplifyContext {
        let schema = DFSchema::try_from(arrow::datatypes::Schema::new(vec![
            Field::new("a", DataType::Boolean, true),
            Field::new("b", DataType::Boolean, true),
        ]))
        .unwrap();
        SimplifyContext::builder()
            .with_schema(Arc::new(schema))
            .build()
    }

    #[test]
    fn test_return_type_is_null_and_nullable() -> Result<()> {
        let func = SparkAssertTrue::new();
        assert_eq!(func.return_type(&[DataType::Boolean])?, DataType::Null);
        let field = func.return_field_from_args(datafusion_expr::ReturnFieldArgs {
            arg_fields: &[Arc::new(Field::new("a", DataType::Boolean, true))],
            scalar_arguments: &[None],
        })?;
        assert_eq!(field.data_type(), &DataType::Null);
        assert!(field.is_nullable(), "assert_true is nullable");
        Ok(())
    }

    #[test]
    fn test_simplify_rewrites_to_if_with_raise_error() -> Result<()> {
        // One argument: the default message is built from the condition.
        let result =
            SparkAssertTrue::new().simplify(vec![lit(false)], &simplify_context())?;
        let ExprSimplifyResult::Simplified(expr) = result else {
            panic!("expected a rewrite");
        };
        let rendered = format!("{expr}");
        assert!(
            rendered.contains("raise_error"),
            "expected a raise_error call, got: {rendered}"
        );
        // The message literal is `'false' is not true!`; how its inner quotes
        // are escaped in the display is not pinned here, only its content.
        assert!(
            rendered.contains("false") && rendered.contains("is not true!"),
            "expected the default message, got: {rendered}"
        );

        // A binary condition is parenthesised, like Spark's `toPrettySQL`.
        let result = SparkAssertTrue::new()
            .simplify(vec![col("a").lt_eq(col("b"))], &simplify_context())?;
        let ExprSimplifyResult::Simplified(expr) = result else {
            panic!("expected a rewrite");
        };
        let rendered = format!("{expr}");
        assert!(
            rendered.contains("(a <= b)") && rendered.contains("is not true!"),
            "expected a parenthesised default message, got: {rendered}"
        );

        // Two arguments: the caller's message is used as-is.
        let result = SparkAssertTrue::new().simplify(
            vec![lit(false), lit("custom error message")],
            &simplify_context(),
        )?;
        let ExprSimplifyResult::Simplified(expr) = result else {
            panic!("expected a rewrite");
        };
        let rendered = format!("{expr}");
        assert!(
            rendered.contains("custom error message"),
            "expected the caller's message, got: {rendered}"
        );
        assert!(
            !rendered.contains("is not true!"),
            "expected no default message, got: {rendered}"
        );
        Ok(())
    }

    #[test]
    fn test_scalar_true_returns_null() -> Result<()> {
        let result = invoke(
            vec![ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))],
            1,
        )?;
        assert!(matches!(result, ColumnarValue::Scalar(ScalarValue::Null)));
        Ok(())
    }

    #[test]
    fn test_scalar_false_raises_with_default_message() {
        let message = error_message(invoke(
            vec![ColumnarValue::Scalar(ScalarValue::Boolean(Some(false)))],
            1,
        ));
        assert!(
            message
                .contains("[USER_RAISED_EXCEPTION] 'false' is not true! SQLSTATE: P0001"),
            "unexpected error message: {message}"
        );
    }

    #[test]
    fn test_scalar_null_raises_with_null_message() {
        let message = error_message(invoke(
            vec![ColumnarValue::Scalar(ScalarValue::Boolean(None))],
            1,
        ));
        assert!(
            message
                .contains("[USER_RAISED_EXCEPTION] 'NULL' is not true! SQLSTATE: P0001"),
            "unexpected error message: {message}"
        );
    }

    #[test]
    fn test_scalar_false_with_custom_message() {
        let message = error_message(invoke(
            vec![
                ColumnarValue::Scalar(ScalarValue::Boolean(Some(false))),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some(
                    "custom error message".to_string(),
                ))),
            ],
            1,
        ));
        assert!(
            message
                .contains("[USER_RAISED_EXCEPTION] custom error message SQLSTATE: P0001"),
            "unexpected error message: {message}"
        );
    }

    #[test]
    fn test_scalar_false_with_null_message() {
        let message = error_message(invoke(
            vec![
                ColumnarValue::Scalar(ScalarValue::Boolean(Some(false))),
                ColumnarValue::Scalar(ScalarValue::Utf8(None)),
            ],
            1,
        ));
        assert!(
            message.contains("[USER_RAISED_EXCEPTION] null SQLSTATE: P0001"),
            "unexpected error message: {message}"
        );
    }

    #[test]
    fn test_array_raises_on_first_failing_row() {
        let cond = Arc::new(BooleanArray::from(vec![
            Some(true),
            Some(false),
            Some(true),
        ])) as ArrayRef;
        let msg = Arc::new(StringArray::from(vec![
            Some("ok"),
            Some("row 2 failed"),
            Some("ok"),
        ])) as ArrayRef;
        let message = error_message(invoke(
            vec![ColumnarValue::Array(cond), ColumnarValue::Array(msg)],
            3,
        ));
        assert!(
            message.contains("[USER_RAISED_EXCEPTION] row 2 failed SQLSTATE: P0001"),
            "unexpected error message: {message}"
        );
    }

    #[test]
    fn test_array_all_true_returns_nulls() -> Result<()> {
        let cond = Arc::new(BooleanArray::from(vec![Some(true), Some(true)])) as ArrayRef;
        let result = invoke(vec![ColumnarValue::Array(cond)], 2)?;
        match result {
            ColumnarValue::Array(array) => {
                assert_eq!(array.len(), 2);
                assert_eq!(array.data_type(), &DataType::Null);
                // `NullArray` carries no validity bitmap (`nulls()` is `None`),
                // so `is_null` reports false even though every value is
                // logically null; check the logical nulls instead.
                assert_eq!(array.logical_null_count(), 2);
            }
            other => panic!("expected an array, got {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn test_array_null_condition_raises() {
        let cond = Arc::new(BooleanArray::from(vec![Some(true), None])) as ArrayRef;
        let message = error_message(invoke(vec![ColumnarValue::Array(cond)], 2));
        assert!(
            message
                .contains("[USER_RAISED_EXCEPTION] 'NULL' is not true! SQLSTATE: P0001"),
            "unexpected error message: {message}"
        );
    }
}
