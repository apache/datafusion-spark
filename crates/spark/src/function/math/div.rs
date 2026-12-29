// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, Int64Array, PrimitiveArray};
use arrow::buffer::{BooleanBuffer, NullBuffer, ScalarBuffer};
use arrow::datatypes::{
    ArrowNativeTypeOp, ArrowPrimitiveType, DataType, DurationMicrosecondType, Int64Type,
    IntervalUnit, IntervalYearMonthType, TimeUnit,
};
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, exec_err, internal_err, not_impl_err, plan_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

use crate::EvalMode;
use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::nullability::{SparkNullability, spark_nullability};
use crate::function::type_coercion::{ansi_string_promotion, spark_sql_type};

/// Spark's `DivModLike` is null-intolerant and always nullable, because a zero divisor returns
/// NULL when ANSI mode is off.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant_always_nullable();

/// Spark's `QueryExecutionErrors.divideByZeroError`.
const DIVIDE_BY_ZERO_ERROR: &str = r#"[DIVIDE_BY_ZERO] Division by zero. Use `try_divide` to tolerate divisor being 0 and return NULL instead. If necessary set "spark.sql.ansi.enabled" to "false" to bypass this error. SQLSTATE: 22012"#;

/// Spark's `QueryExecutionErrors.overflowInIntegralDivideError`.
const INTEGRAL_DIVIDE_OVERFLOW_ERROR: &str = r#"[ARITHMETIC_OVERFLOW] Overflow in integral divide. Use 'try_divide' to tolerate overflow and return NULL instead. If necessary set "spark.sql.ansi.enabled" to "false" to bypass this error. SQLSTATE: 22003"#;

/// DECIMAL operands follow in a separate change.
const DECIMAL_NOT_SUPPORTED: &str = "div with a DECIMAL operand is not supported yet";

const YEAR_MONTH: DataType = DataType::Interval(IntervalUnit::YearMonth);
const DAY_TIME: DataType = DataType::Duration(TimeUnit::Microsecond);

/// Spark-compatible `div` expression (`IntegralDivide`).
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#div>
#[user_doc(
    doc_section(label = "Math Functions"),
    description = "Divides `expr1` by `expr2`, truncating toward zero, and returns a BIGINT. \
        Integral operands are cast to BIGINT. With ANSI mode on, a string next to an integral \
        operand is cast to BIGINT. Both operands can also be year-month or day-time intervals of \
        the same kind. A zero divisor returns NULL, or a DIVIDE_BY_ZERO error when ANSI mode is \
        enabled. With ANSI mode on, `Long.MinValue div -1` raises ARITHMETIC_OVERFLOW instead of \
        wrapping. DECIMAL operands are not supported yet. Returns NULL if either operand is NULL.",
    syntax_example = "div(expr1, expr2)",
    sql_example = r#"```sql
> SELECT div(7, 2), div(-7, 2);
3 -3
```"#,
    argument(
        name = "expr1",
        description = "Dividend: an integral or interval expression."
    ),
    argument(
        name = "expr2",
        description = "Divisor: an integral expression, or an interval of the same kind as `expr1`."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkDiv {
    /// Two `Any` arguments: this checks the argument count and tracks ANSI mode. Spark coerces
    /// the operands of a binary operator with its own rules, which `coerce_types` follows.
    input_types: SparkInputTypes,
}

impl Default for SparkDiv {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkDiv {
    pub fn new() -> Self {
        let input_types = SparkInputTypes::new(
            vec![SparkInputType::Any, SparkInputType::Any],
            Volatility::Immutable,
        );
        Self { input_types }
    }
}

impl ScalarUDFImpl for SparkDiv {
    fn name(&self) -> &str {
        "div"
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let arg_types = self.input_types.coerce(self.name(), arg_types)?;
        let ansi_mode = self.input_types.ansi_mode();
        let [left, right] = take_function_args(self.name(), &arg_types)?;
        Ok(operand_types(left, right, ansi_mode)?.to_vec())
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let input_types = self.input_types.with_config(config)?;
        Some(ScalarUDF::from(Self { input_types }))
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int64)
    }

    spark_nullability!(NULLABILITY, return_type);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        // The mode `coerce_types` used, so that coercion and execution agree.
        let eval_mode = EvalMode::from_ansi_enabled(self.input_types.ansi_mode());
        make_scalar_function(|args: &[ArrayRef]| div_arrays(args, eval_mode), vec![])(
            &args.args,
        )
    }
}

/// How Spark's type coercion sees one operand of `div`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operand {
    Null,
    Integral,
    Decimal,
    YearMonth,
    DayTime,
    String,
    Float,
    Other,
}

impl Operand {
    fn of(data_type: &DataType) -> Self {
        match data_type {
            DataType::Null => Self::Null,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => {
                Self::Integral
            }
            DataType::Decimal32(..)
            | DataType::Decimal64(..)
            | DataType::Decimal128(..) => Self::Decimal,
            DataType::Interval(IntervalUnit::YearMonth) => Self::YearMonth,
            DataType::Duration(TimeUnit::Microsecond) => Self::DayTime,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Self::String,
            DataType::Float32 | DataType::Float64 => Self::Float,
            _ => Self::Other,
        }
    }
}

/// The operand types Spark divides, following `IntegralDivide.inputType` and its type coercion:
/// `IntegralDivision` casts integral operands to BIGINT, and with ANSI mode on
/// `AnsiStringPromotionTypeCoercion` casts a string next to an integral operand to BIGINT.
fn operand_types(
    left: &DataType,
    right: &DataType,
    ansi_mode: bool,
) -> Result<[DataType; 2]> {
    use Operand::*;
    let types = match (Operand::of(left), Operand::of(right)) {
        (Null | Integral, Null | Integral) => Some([DataType::Int64, DataType::Int64]),
        // With ANSI mode on, a string next to an integral operand is promoted to BIGINT.
        (String, Integral) | (Integral, String)
            if ansi_mode
                && ansi_string_promotion(left, right) == Some(DataType::Int64) =>
        {
            Some([DataType::Int64, DataType::Int64])
        }
        // Spark divides these as DECIMALs.
        (Decimal, Decimal | Null | Integral) | (Null | Integral, Decimal) => {
            return not_impl_err!("{DECIMAL_NOT_SUPPORTED}");
        }
        (YearMonth, YearMonth | Null) | (Null, YearMonth) => {
            Some([YEAR_MONTH, YEAR_MONTH])
        }
        (DayTime, DayTime | Null) | (Null, DayTime) => Some([DAY_TIME, DAY_TIME]),
        _ => None,
    };
    match types {
        Some(types) => Ok(types),
        None => mismatch_err(left, right, ansi_mode),
    }
}

/// Spark's `DATATYPE_MISMATCH` error for operands that `div` does not accept. Spark reports the
/// types after the coercion rules that ran before it rejected them.
fn mismatch_err<T>(left: &DataType, right: &DataType, ansi_mode: bool) -> Result<T> {
    use Operand::*;
    let (l, r) = (Operand::of(left), Operand::of(right));
    // With ANSI mode on, `AnsiStringPromotionTypeCoercion` casts a string and the other operand
    // to one type, so Spark reports that type for both.
    let promoted = ansi_mode
        .then(|| ansi_string_promotion(left, right))
        .flatten();
    // The type Spark reports for `operand` when its coercion changed it next to `other`.
    let coerced = |operand: Operand, other: Operand| match (operand, other) {
        (Null, String) if ansi_mode => Some("STRING"),
        (Null, _) => Some("VOID"),
        (Integral, _) => Some("BIGINT"),
        // With ANSI mode off, `PromoteStrings` casts a string to DOUBLE next to anything but an
        // interval.
        (String, YearMonth | DayTime) => None,
        (String, _) if !ansi_mode => Some("DOUBLE"),
        // `DecimalPrecision` casts a DECIMAL next to a floating-point number, or a string that
        // became DOUBLE, to DOUBLE. The floating-point operand keeps its type.
        (Decimal, Float | String) => Some("DOUBLE"),
        _ => None,
    };
    let sql_type =
        |operand: Operand, data_type: &DataType, other: Operand| match &promoted {
            Some(promoted) => spark_sql_type(promoted),
            None => coerced(operand, other)
                .map_or_else(|| spark_sql_type(data_type), str::to_string),
        };
    let (left, right) = (sql_type(l, left, r), sql_type(r, right, l));
    if left == right {
        plan_err!(
            "[DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE] Cannot resolve \"div\" due to data type \
             mismatch: the binary operator requires the input type (\"BIGINT\" or \"DECIMAL\" \
             or \"INTERVAL YEAR TO MONTH\" or \"INTERVAL DAY TO SECOND\"), not \"{left}\". \
             SQLSTATE: 42K09"
        )
    } else {
        plan_err!(
            "[DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES] Cannot resolve \"div\" due to data type \
             mismatch: the left and right operands of the binary operator have incompatible \
             types (\"{left}\" and \"{right}\"). SQLSTATE: 42K09"
        )
    }
}

fn div_arrays(args: &[ArrayRef], eval_mode: EvalMode) -> Result<ArrayRef> {
    let [left, right] = take_function_args("div", args)?;
    match (left.data_type(), right.data_type()) {
        (DataType::Int64, DataType::Int64) => divide_integers(
            left.as_primitive::<Int64Type>(),
            right.as_primitive::<Int64Type>(),
            eval_mode,
            true,
        ),
        // Spark divides interval values as INT months or BIGINT microseconds. It only checks
        // `Long.MinValue div -1` for BIGINT operands, so these wrap in both modes.
        (
            DataType::Interval(IntervalUnit::YearMonth),
            DataType::Interval(IntervalUnit::YearMonth),
        ) => divide_integers(
            left.as_primitive::<IntervalYearMonthType>(),
            right.as_primitive::<IntervalYearMonthType>(),
            eval_mode,
            false,
        ),
        (
            DataType::Duration(TimeUnit::Microsecond),
            DataType::Duration(TimeUnit::Microsecond),
        ) => divide_integers(
            left.as_primitive::<DurationMicrosecondType>(),
            right.as_primitive::<DurationMicrosecondType>(),
            eval_mode,
            false,
        ),
        (DataType::Decimal128(..), _) | (_, DataType::Decimal128(..)) => {
            not_impl_err!("{DECIMAL_NOT_SUPPORTED}")
        }
        (left, right) => internal_err!("`div` received {left} and {right}"),
    }
}

/// Divides integral values as Java does: truncating toward zero, and wrapping
/// `MIN div -1` unless `check_overflow` is set and ANSI mode is on.
fn divide_integers<T>(
    left: &PrimitiveArray<T>,
    right: &PrimitiveArray<T>,
    eval_mode: EvalMode,
    check_overflow: bool,
) -> Result<ArrayRef>
where
    T: ArrowPrimitiveType,
    T::Native: Into<i64>,
{
    let (dividends, divisors) = (left.values(), right.values());
    let len = dividends.len();
    let nulls = NullBuffer::union(left.nulls(), right.nulls());
    let nulls = if eval_mode == EvalMode::Ansi {
        // `MIN div -1` is the only integral division that overflows. Non-short-circuit
        // operators keep this loop branch free.
        let (minus_one, min) =
            (T::Native::ONE.neg_wrapping(), T::Native::MIN_TOTAL_ORDER);
        let raises = BooleanBuffer::collect_bool(len, |i| {
            let (dividend, divisor) = (dividends[i], divisors[i]);
            divisor.is_zero()
                | (check_overflow & (divisor == minus_one) & (dividend == min))
        });
        let raises = match &nulls {
            Some(nulls) => &raises & nulls.inner(),
            None => raises,
        };
        // Raise the error of the first row that fails, as Spark evaluates rows in order.
        if let Some(row) = raises.set_indices().next() {
            return if divisors[row].is_zero() {
                exec_err!("{DIVIDE_BY_ZERO_ERROR}")
            } else {
                exec_err!("{INTEGRAL_DIVIDE_OVERFLOW_ERROR}")
            };
        }
        // Any zero divisor left is in a NULL row.
        nulls
    } else {
        let divisor_is_nonzero =
            BooleanBuffer::collect_bool(len, |i| !divisors[i].is_zero());
        NullBuffer::union(nulls.as_ref(), Some(&NullBuffer::new(divisor_is_nonzero)))
    };
    let values: ScalarBuffer<i64> = dividends
        .iter()
        .zip(divisors.iter())
        .map(|(&dividend, &divisor)| {
            if divisor.is_zero() {
                0
            } else {
                dividend.div_wrapping(divisor).into()
            }
        })
        .collect();
    Ok(Arc::new(Int64Array::new(values, nulls)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{DurationMicrosecondArray, IntervalYearMonthArray};
    use arrow::datatypes::Field;
    use datafusion_common::ScalarValue;

    fn run(left: ArrayRef, right: ArrayRef, ansi: bool) -> Result<Int64Array> {
        Ok(
            div_arrays(&[left, right], EvalMode::from_ansi_enabled(ansi))?
                .as_primitive::<Int64Type>()
                .clone(),
        )
    }

    fn longs(values: Vec<Option<i64>>) -> ArrayRef {
        Arc::new(Int64Array::from(values))
    }

    #[test]
    fn divides_longs_like_java() -> Result<()> {
        let result = run(
            longs(vec![
                Some(7),
                Some(-7),
                Some(i64::MIN),
                Some(5),
                None,
                Some(1),
            ]),
            longs(vec![Some(2), Some(2), Some(-1), Some(0), Some(1), None]),
            false,
        )?;
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            vec![Some(3), Some(-3), Some(i64::MIN), None, None, None]
        );
        Ok(())
    }

    #[test]
    fn ansi_mode_raises_the_first_error_in_row_order() {
        let err = |left, right| {
            run(longs(left), longs(right), true)
                .unwrap_err()
                .to_string()
        };
        assert!(
            err(vec![Some(1), Some(i64::MIN)], vec![Some(0), Some(-1)])
                .contains("[DIVIDE_BY_ZERO]")
        );
        assert!(
            err(vec![Some(i64::MIN), Some(1)], vec![Some(-1), Some(0)])
                .contains("Overflow in integral divide")
        );
    }

    #[test]
    fn ansi_mode_ignores_rows_with_a_null_operand() -> Result<()> {
        let result = run(
            longs(vec![None, Some(4)]),
            longs(vec![Some(0), Some(2)]),
            true,
        )?;
        assert_eq!(result.iter().collect::<Vec<_>>(), vec![None, Some(2)]);
        Ok(())
    }

    #[test]
    fn year_month_intervals_wrap_as_int() -> Result<()> {
        let months = |values: Vec<i32>| -> ArrayRef {
            Arc::new(IntervalYearMonthArray::from(values))
        };
        let result = run(months(vec![13, i32::MIN]), months(vec![-1, -1]), true)?;
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            vec![Some(-13), Some(i64::from(i32::MIN))]
        );
        Ok(())
    }

    #[test]
    fn day_time_intervals_wrap_in_ansi_mode() -> Result<()> {
        let micros = |values: Vec<i64>| -> ArrayRef {
            Arc::new(DurationMicrosecondArray::from(values))
        };
        let result = run(micros(vec![i64::MIN, 7]), micros(vec![-1, 2]), true)?;
        assert_eq!(
            result.iter().collect::<Vec<_>>(),
            vec![Some(i64::MIN), Some(3)]
        );
        Ok(())
    }

    #[test]
    fn mismatch_errors_report_the_types_after_spark_coercion() {
        let err = |left: DataType, right: DataType, ansi: bool| {
            operand_types(&left, &right, ansi).unwrap_err().to_string()
        };
        let wrong_type = |ty: &str| {
            format!(
                "BINARY_OP_WRONG_TYPE] Cannot resolve \"div\" due to data type mismatch: the binary operator requires the input type (\"BIGINT\" or \"DECIMAL\" or \"INTERVAL YEAR TO MONTH\" or \"INTERVAL DAY TO SECOND\"), not \"{ty}\""
            )
        };
        let diff_types = |l: &str, r: &str| format!("types (\"{l}\" and \"{r}\")");
        let cases = [
            (
                DataType::Utf8,
                DataType::Int32,
                false,
                diff_types("DOUBLE", "BIGINT"),
            ),
            (DataType::Utf8, DataType::Utf8, false, wrong_type("DOUBLE")),
            (DataType::Utf8, DataType::Utf8, true, wrong_type("STRING")),
            (DataType::Null, DataType::Utf8, true, wrong_type("STRING")),
            (
                DataType::Null,
                DataType::Utf8,
                false,
                diff_types("VOID", "DOUBLE"),
            ),
            (
                DataType::Decimal128(2, 0),
                DataType::Float64,
                false,
                wrong_type("DOUBLE"),
            ),
            (
                DataType::Decimal128(2, 0),
                DataType::Utf8,
                true,
                wrong_type("DOUBLE"),
            ),
            (
                DataType::Float64,
                DataType::Null,
                false,
                diff_types("DOUBLE", "VOID"),
            ),
            (
                DataType::Int8,
                DataType::Float64,
                true,
                diff_types("BIGINT", "DOUBLE"),
            ),
            (
                YEAR_MONTH,
                DataType::Utf8,
                false,
                diff_types("INTERVAL YEAR TO MONTH", "STRING"),
            ),
            // `DecimalPrecision` widens the DECIMAL to DOUBLE but keeps a FLOAT.
            (
                DataType::Decimal128(5, 2),
                DataType::Float32,
                false,
                diff_types("DOUBLE", "FLOAT"),
            ),
            (
                DataType::Float32,
                DataType::Decimal128(5, 2),
                true,
                diff_types("FLOAT", "DOUBLE"),
            ),
            // With ANSI mode on, a string and the other operand become one promoted type.
            (
                DataType::Utf8,
                DataType::Float64,
                true,
                wrong_type("DOUBLE"),
            ),
            (
                DataType::Float32,
                DataType::Utf8,
                true,
                wrong_type("DOUBLE"),
            ),
            (
                DataType::Utf8,
                DataType::Boolean,
                true,
                wrong_type("BOOLEAN"),
            ),
            (DataType::Date32, DataType::Utf8, true, wrong_type("DATE")),
            (DataType::Utf8, DataType::Binary, true, wrong_type("BINARY")),
        ];
        for (left, right, ansi, expected) in cases {
            let actual = err(left.clone(), right.clone(), ansi);
            assert!(
                actual.contains(&expected),
                "{left} div {right} (ansi={ansi}): {actual}"
            );
        }
    }

    #[test]
    fn ansi_mode_comes_from_the_updated_config() {
        // `with_updated_config` sets the mode that coercion uses, and execution follows it
        // rather than the `ConfigOptions` it is invoked with.
        let mut ansi = ConfigOptions::default();
        ansi.execution.enable_ansi_mode = true;
        let udf = SparkDiv::new()
            .with_updated_config(&ansi)
            .expect("ANSI mode changed");
        let field = Arc::new(Field::new("a", DataType::Int64, true));
        let args = ScalarFunctionArgs {
            args: vec![
                ColumnarValue::Scalar(ScalarValue::Int64(Some(5))),
                ColumnarValue::Scalar(ScalarValue::Int64(Some(0))),
            ],
            arg_fields: vec![Arc::clone(&field), Arc::clone(&field)],
            number_rows: 1,
            return_field: field,
            config_options: Arc::new(ConfigOptions::default()),
        };
        let err = udf.invoke_with_args(args).unwrap_err().to_string();
        assert!(err.contains("[DIVIDE_BY_ZERO]"), "{err}");
    }

    #[test]
    fn decimal_operands_are_not_supported_yet() {
        let decimal = DataType::Decimal128(5, 2);
        let pairs = [
            (decimal.clone(), decimal.clone()),
            (decimal.clone(), DataType::Int32),
            (DataType::Int64, decimal.clone()),
            (decimal.clone(), DataType::Null),
            (DataType::Null, decimal.clone()),
        ];
        for ((left, right), ansi) in
            pairs.iter().flat_map(|pair| [(pair, false), (pair, true)])
        {
            let err = operand_types(left, right, ansi).unwrap_err().to_string();
            assert!(
                err.contains(DECIMAL_NOT_SUPPORTED),
                "{left} div {right}: {err}"
            );
        }
    }
}
