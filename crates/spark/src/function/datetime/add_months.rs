// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::ops::Add;

use crate::function::nullability::SparkNullability;
use arrow::compute::kernels::numeric::add;
use arrow::datatypes::{DataType, FieldRef, IntervalUnit};
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, internal_err};
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::{
    ColumnarValue, Documentation, Expr, ExprSchemable, ReturnFieldArgs,
    ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_macros::user_doc;
use datafusion_physical_expr_common::datum::apply;

/// Spark's `AddMonths` is a null-intolerant `BinaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `add_months` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#add_months>
#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = "Returns the date that is `num_months` months after `start_date`. \
        A negative `num_months` moves the date backwards. DataFusion has no built-in `add_months`. \
        If the day of the month does not exist in the result month, the last day of that month is returned \
        (so subtracting 5 months from 2016-07-30 gives 2016-02-29). \
        Returns NULL if either input is NULL. A result outside the supported date range returns an error. \
        `num_months` must be an INT. Integer literals are BIGINT in DataFusion, so cast them (for example `1::INT`; see [#97](https://github.com/apache/datafusion-spark/issues/97)). \
        `start_date` must be a DATE; strings are not implicitly cast as they are in Spark ([#41](https://github.com/apache/datafusion-spark/issues/41)).",
    syntax_example = "add_months(start_date, num_months)",
    sql_example = r#"```sql
> SELECT add_months(DATE '2016-07-30', 1::INT);
2016-08-30
> SELECT add_months(DATE '2016-07-30', -5::INT);
2016-02-29
> SELECT add_months(DATE '2016-07-30', NULL::INT);
NULL
```"#,
    argument(
        name = "start_date",
        description = "DATE expression. NULL returns NULL."
    ),
    argument(
        name = "num_months",
        description = "INT number of months to add. Negative values subtract months. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkAddMonths {
    signature: Signature,
}

impl Default for SparkAddMonths {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkAddMonths {
    pub fn new() -> Self {
        Self {
            signature: Signature::exact(
                vec![DataType::Date32, DataType::Int32],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for SparkAddMonths {
    fn name(&self) -> &str {
        "add_months"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(NULLABILITY.return_field(self.name(), DataType::Date32, args.arg_fields))
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn simplify(
        &self,
        args: Vec<Expr>,
        info: &SimplifyContext,
    ) -> Result<ExprSimplifyResult> {
        let [date_arg, months_arg] = take_function_args("add_months", args)?;
        let interval = months_arg
            .cast_to(&DataType::Interval(IntervalUnit::YearMonth), info.schema())?;
        Ok(ExprSimplifyResult::Simplified(date_arg.add(interval)))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        // Same as the simplified form: start_date + CAST(num_months AS INTERVAL)
        let [date_arg, months_arg] = take_function_args("add_months", args.args)?;
        let interval =
            months_arg.cast_to(&DataType::Interval(IntervalUnit::YearMonth), None)?;
        apply(&date_arg, &interval, add)
    }
}
