// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use crate::function::nullability::{SparkNullability, spark_nullability};
use arrow::array::{Array, ArrayRef, AsArray, IntervalYearMonthBuilder, PrimitiveArray};
use arrow::datatypes::DataType;
use arrow::datatypes::DataType::Interval;
use arrow::datatypes::IntervalUnit::YearMonth;
use datafusion_common::types::{NativeType, logical_int32};
use datafusion_common::{
    DataFusionError, Result, ScalarValue, exec_err, plan_datafusion_err,
};
use datafusion_expr::{
    Coercion, ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    TypeSignature, TypeSignatureClass, Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

const INTERVAL_ARITHMETIC_OVERFLOW_ERROR: &str = "[INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION] Integer overflow while operating with intervals. Try devising appropriate values for the interval parameters. SQLSTATE: 22015";

/// Spark's `MakeYMInterval` is a null-intolerant `BinaryExpression`. It only
/// returns NULL when an argument is NULL: an overflow raises an error, unlike
/// `make_interval` and `make_dt_interval`, which return NULL on overflow.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `make_ym_interval` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#make_ym_interval>
#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = "Returns a year-month interval built from years and months. DataFusion has no built-in equivalent. \
        Both arguments are optional from the right and default to 0, so `make_ym_interval()` is a zero interval. \
        The result is an `Interval(YearMonth)`, a 32-bit count of months: years are multiplied by 12 first and months \
        are added after, so `make_ym_interval(-1, 1)` is -11 months. Returns NULL if any argument is NULL. \
        Overflow raises an `INTERVAL_ARITHMETIC_OVERFLOW` error, unlike `make_interval` and `make_dt_interval`, which return NULL on overflow. \
        DOUBLE, DECIMAL and STRING arguments are not implicitly cast to INT yet, unlike in Spark; they fail to plan until `SparkInputTypes::optional` lands (see #421).",
    syntax_example = "make_ym_interval([years[, months]])",
    sql_example = r#"```sql
> SELECT make_ym_interval(-1, 1);
-1 years 1 mons
> SELECT make_ym_interval(1, 2);
1 years 2 mons
> SELECT make_ym_interval(2);
2 years 0 mons
> SELECT make_ym_interval();
0 years 0 mons
> SELECT make_ym_interval(178956971, 0);
-- error: [INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION] Integer overflow while operating with intervals. Try devising appropriate values for the interval parameters. SQLSTATE: 22015
```"#,
    argument(
        name = "years",
        description = "Integer number of years, cast to INT. NULL returns NULL."
    ),
    argument(
        name = "months",
        description = "Integer number of months, cast to INT. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkMakeYmInterval {
    signature: Signature,
}

impl Default for SparkMakeYmInterval {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkMakeYmInterval {
    pub fn new() -> Self {
        let int32 = Coercion::new_implicit(
            TypeSignatureClass::Native(logical_int32()),
            vec![TypeSignatureClass::Integer],
            NativeType::Int32,
        );

        let variants = vec![
            TypeSignature::Nullary,
            // (years)
            TypeSignature::Coercible(vec![int32.clone()]),
            // (years, months)
            TypeSignature::Coercible(vec![int32.clone(), int32.clone()]),
        ];

        Self {
            signature: Signature::one_of(variants, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for SparkMakeYmInterval {
    fn name(&self) -> &str {
        "make_ym_interval"
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(Interval(YearMonth))
    }

    spark_nullability!(NULLABILITY, return_type);

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        if args.args.is_empty() {
            return Ok(ColumnarValue::Scalar(ScalarValue::IntervalYearMonth(Some(
                0,
            ))));
        }
        if args.args.len() > 2 {
            return Err(DataFusionError::Execution(format!(
                "make_ym_interval expects between 0 and 2 arguments, got {}",
                args.args.len()
            )));
        }
        make_scalar_function(make_ym_interval_kernel, vec![])(&args.args)
    }
}

fn make_ym_interval_kernel(args: &[ArrayRef]) -> Result<ArrayRef, DataFusionError> {
    use arrow::datatypes::Int32Type;

    let n_rows = args[0].len();

    let years = args[0]
        .as_primitive_opt::<Int32Type>()
        .ok_or_else(|| plan_datafusion_err!("make_ym_interval arg[0] must be Int32"))?;
    let months: Option<&PrimitiveArray<Int32Type>> = args
        .get(1)
        .map(|a| {
            a.as_primitive_opt::<Int32Type>().ok_or_else(|| {
                plan_datafusion_err!("make_ym_interval arg[1] must be Int32")
            })
        })
        .transpose()?;

    let mut builder = IntervalYearMonthBuilder::with_capacity(n_rows);

    for i in 0..n_rows {
        // if one column is NULL → result NULL
        if years.is_null(i) || months.as_ref().is_some_and(|a| a.is_null(i)) {
            builder.append_null();
            continue;
        }

        // default value 0
        let y = years.value(i);
        let m = months.as_ref().map_or(0, |a| a.value(i));

        match make_ym_interval_months(y, m) {
            Some(v) => builder.append_value(v),
            None => return exec_err!("{INTERVAL_ARITHMETIC_OVERFLOW_ERROR}"),
        }
    }

    Ok(Arc::new(builder.finish()))
}

/// Years are multiplied by 12 first and months are added after, matching
/// Spark's `IntervalUtils.makeYearMonthInterval`, which uses
/// `Math.multiplyExact` then `Math.addExact`: an intermediate overflow errors
/// even if the other component would cancel it out.
fn make_ym_interval_months(years: i32, months: i32) -> Option<i32> {
    years.checked_mul(12)?.checked_add(months)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Field;
    use datafusion_expr::ReturnFieldArgs;

    #[test]
    fn return_field_follows_arg_nullability() -> Result<()> {
        let func = SparkMakeYmInterval::new();
        assert_eq!(func.return_type(&[])?, Interval(YearMonth));

        let nullable = vec![
            Arc::new(Field::new("years", DataType::Int32, true)),
            Arc::new(Field::new("months", DataType::Int32, false)),
        ];
        let out = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &nullable,
            scalar_arguments: &[None, None],
        })?;
        assert_eq!(out.data_type(), &Interval(YearMonth));
        assert!(out.is_nullable(), "nullable when an argument is");

        let not_nullable = vec![
            Arc::new(Field::new("years", DataType::Int32, false)),
            Arc::new(Field::new("months", DataType::Int32, false)),
        ];
        let out = func.return_field_from_args(ReturnFieldArgs {
            arg_fields: &not_nullable,
            scalar_arguments: &[None, None],
        })?;
        assert_eq!(out.data_type(), &Interval(YearMonth));
        assert!(!out.is_nullable(), "not nullable when no argument is");
        Ok(())
    }

    #[test]
    fn no_more_than_2_params() -> Result<()> {
        let udf = SparkMakeYmInterval::new();

        let args = vec![
            ColumnarValue::Scalar(ScalarValue::Int32(Some(1))),
            ColumnarValue::Scalar(ScalarValue::Int32(Some(2))),
            ColumnarValue::Scalar(ScalarValue::Int32(Some(3))),
        ];

        let arg_fields = args
            .iter()
            .map(|arg| Field::new("a", arg.data_type(), true).into())
            .collect::<Vec<_>>();

        let func_args = ScalarFunctionArgs {
            args,
            arg_fields,
            number_rows: 1,
            return_field: Field::new("f", Interval(YearMonth), true).into(),
            config_options: Arc::new(Default::default()),
        };

        let res = udf.invoke_with_args(func_args);

        assert!(
            matches!(res, Err(DataFusionError::Execution(_))),
            "make_ym_interval should return execution error for more than 2 arguments"
        );

        Ok(())
    }
}
