// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::function::nullability::SparkNullability;
use arrow::compute::kernels::numeric::sub_wrapping;
use arrow::datatypes::{DataType, FieldRef};
use datafusion_common::types::{NativeType, logical_date, logical_string};
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, internal_err};
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::{
    Coercion, ColumnarValue, Documentation, Expr, ExprSchemable, Operator,
    ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, TypeSignatureClass,
    Volatility, binary_expr,
};
use datafusion_macros::user_doc;
use datafusion_physical_expr_common::datum::apply;

/// Spark's `DateDiff` is a null-intolerant `BinaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `date_diff` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#date_diff>
#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = "Returns the number of days from `start_date` to `end_date`, as an INT. \
        The result is negative when `end_date` is before `start_date`. \
        DataFusion has no built-in `date_diff`. \
        Strings and timestamps are cast to DATE first, so the time of day is ignored. \
        Returns NULL if either input is NULL.",
    syntax_example = "date_diff(end_date, start_date)",
    alternative_syntax = "datediff(end_date, start_date)",
    sql_example = r#"```sql
> SELECT date_diff(DATE '2009-07-31', DATE '2009-07-30');
1
> SELECT date_diff('2009-07-30', '2009-07-31');
-1
> SELECT date_diff(TIMESTAMP '2009-07-31 23:45:01', TIMESTAMP '2009-07-30 12:34:56');
1
```"#,
    argument(
        name = "end_date",
        description = "DATE, TIMESTAMP or string expression. NULL returns NULL."
    ),
    argument(
        name = "start_date",
        description = "DATE, TIMESTAMP or string expression. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkDateDiff {
    signature: Signature,
    aliases: Vec<String>,
}

impl Default for SparkDateDiff {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkDateDiff {
    pub fn new() -> Self {
        Self {
            signature: Signature::coercible(
                vec![
                    Coercion::new_implicit(
                        TypeSignatureClass::Native(logical_date()),
                        vec![
                            TypeSignatureClass::Native(logical_string()),
                            TypeSignatureClass::Timestamp,
                        ],
                        NativeType::Date,
                    ),
                    Coercion::new_implicit(
                        TypeSignatureClass::Native(logical_date()),
                        vec![
                            TypeSignatureClass::Native(logical_string()),
                            TypeSignatureClass::Timestamp,
                        ],
                        NativeType::Date,
                    ),
                ],
                Volatility::Immutable,
            ),
            aliases: vec!["datediff".to_string()],
        }
    }
}

impl ScalarUDFImpl for SparkDateDiff {
    fn name(&self) -> &str {
        "date_diff"
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(NULLABILITY.return_field(self.name(), DataType::Int32, args.arg_fields))
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        // Same as the simplified form: the day counts subtracted as INT. Like Spark's
        // Java int, the subtraction wraps on overflow
        let [end, start] = take_function_args(self.name(), args.args)?;
        let days = |date: ColumnarValue| -> Result<ColumnarValue> {
            date.cast_to(&DataType::Date32, None)?
                .cast_to(&DataType::Int32, None)
        };
        apply(&days(end)?, &days(start)?, sub_wrapping)
    }

    fn simplify(
        &self,
        args: Vec<Expr>,
        info: &SimplifyContext,
    ) -> Result<ExprSimplifyResult> {
        // CAST(CAST(end AS DATE) AS INT) - CAST(CAST(start AS DATE) AS INT), where
        // INT minus INT wraps on overflow like Spark
        let [end, start] = take_function_args(self.name(), args)?;
        let days = |date: Expr| -> Result<Expr> {
            date.cast_to(&DataType::Date32, info.schema())?
                .cast_to(&DataType::Int32, info.schema())
        };
        Ok(ExprSimplifyResult::Simplified(binary_expr(
            days(end)?,
            Operator::Minus,
            days(start)?,
        )))
    }
}
