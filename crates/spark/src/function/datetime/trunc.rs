// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::{str::FromStr, sync::Arc};

use arrow::array::AsArray;
use arrow::compute::DatePart;
use arrow::datatypes::{DataType, Date32Type, Field, FieldRef};
use chrono::{Datelike, Days};
use datafusion_common::types::{NativeType, logical_date, logical_string};
use datafusion_common::utils::take_function_args;
use datafusion_common::{
    Result, ScalarValue, exec_datafusion_err, exec_err, internal_err,
};
use datafusion_expr::{
    Coercion, ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs,
    ScalarUDFImpl, Signature, TypeSignatureClass, Volatility,
};
use datafusion_macros::user_doc;

/// Spark-compatible `trunc` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#trunc>
#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = "Returns `date` truncated to the unit given by `fmt`, as a date. \
        Unlike DataFusion's `date_trunc`, it takes the date first and the unit second, only accepts dates \
        (a string is cast to a date), and also accepts Spark's unit aliases `yyyy` and `yy` for year and `mon` and `mm` for month. \
        Returns NULL if `date` is NULL. `fmt` must be a constant string: a NULL or unsupported `fmt` is an error, \
        where Spark returns NULL.",
    syntax_example = "trunc(date, fmt)",
    sql_example = r#"```sql
> SELECT trunc('2009-02-12'::date, 'YEAR');
2009-01-01
> SELECT trunc('2009-02-12'::date, 'MM');
2009-02-01
> SELECT trunc('2009-02-12'::date, 'WEEK');
2009-02-09
```"#,
    argument(
        name = "date",
        description = "Date expression to truncate. A string is cast to a date. NULL returns NULL."
    ),
    argument(
        name = "fmt",
        description = "Constant string unit, case-insensitive: `year` (`yyyy`, `yy`), `quarter`, `month` (`mon`, `mm`), `week` (truncates to Monday) or `day`, or another spelling of these that DataFusion accepts (such as `months`)."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkTrunc {
    signature: Signature,
}

impl Default for SparkTrunc {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkTrunc {
    pub fn new() -> Self {
        Self {
            signature: Signature::coercible(
                vec![
                    Coercion::new_implicit(
                        TypeSignatureClass::Native(logical_date()),
                        vec![TypeSignatureClass::Native(logical_string())],
                        NativeType::Date,
                    ),
                    Coercion::new_exact(TypeSignatureClass::Native(logical_string())),
                ],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for SparkTrunc {
    fn name(&self) -> &str {
        "trunc"
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let nullable = args.arg_fields.iter().any(|f| f.is_nullable());

        Ok(Arc::new(Field::new(
            self.name(),
            args.arg_fields[0].data_type().clone(),
            nullable,
        )))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [dt, fmt] = take_function_args(self.name(), args.args)?;
        let part = match &fmt {
            ColumnarValue::Scalar(fmt) => check_fmt(fmt)?,
            ColumnarValue::Array(_) => return exec_err!("{FMT_NOT_SCALAR}"),
        };

        // Like Spark's DateTimeUtils.truncDate, work on the day number directly
        let result = match dt.cast_to(&DataType::Date32, None)? {
            ColumnarValue::Scalar(ScalarValue::Date32(days)) => ColumnarValue::Scalar(
                ScalarValue::Date32(days.map(|d| trunc_days(d, part)).transpose()?),
            ),
            ColumnarValue::Array(array) => ColumnarValue::Array(Arc::new(
                array
                    .as_primitive::<Date32Type>()
                    .try_unary::<_, Date32Type, _>(|d| trunc_days(d, part))?,
            )),
            other => {
                return internal_err!("Unsupported date argument {other:?} for `trunc`");
            }
        };
        result.cast_to(args.return_field.data_type(), None)
    }
}

const FMT_NOT_SCALAR: &str = "Second argument of `TRUNC` must be non-null scalar Utf8";

/// Checks the `fmt` argument and returns the date part to truncate to.
fn check_fmt(fmt: &ScalarValue) -> Result<DatePart> {
    let Some(Some(fmt)) = fmt.try_as_str() else {
        return exec_err!("{FMT_NOT_SCALAR}");
    };
    let fmt = fmt.to_lowercase();

    // Map Spark-specific fmt aliases to datafusion ones
    let fmt = match fmt.as_str() {
        "yy" | "yyyy" => "year",
        "mm" | "mon" => "month",
        other => other,
    };

    // Accept shared DatePart aliases for the date parts supported by TRUNC.
    match DatePart::from_str(fmt) {
        Ok(
            part @ (DatePart::Year
            | DatePart::Month
            | DatePart::Day
            | DatePart::Week
            | DatePart::Quarter),
        ) => Ok(part),
        _ => exec_err!(
            "The format argument of `TRUNC` must represent a year, month, day, week, or quarter."
        ),
    }
}

/// Truncates a Date32 day number to the first day of the year, quarter, month or
/// week (Monday), as Spark's `DateTimeUtils.truncDate` does.
fn trunc_days(days: i32, part: DatePart) -> Result<i32> {
    let date = Date32Type::to_naive_date_opt(days);
    let truncated = date.and_then(|date| match part {
        DatePart::Year => date.with_ordinal(1),
        DatePart::Quarter => date.with_day(1)?.with_month0(date.month0() / 3 * 3),
        DatePart::Month => date.with_day(1),
        DatePart::Week => {
            date.checked_sub_days(Days::new(date.weekday().num_days_from_monday().into()))
        }
        // Day, the only other part check_fmt accepts
        _ => Some(date),
    });
    truncated
        .map(Date32Type::from_naive_date)
        .ok_or_else(|| exec_datafusion_err!("`trunc` cannot truncate day number {days}"))
}
