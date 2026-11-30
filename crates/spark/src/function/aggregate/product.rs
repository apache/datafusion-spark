// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use arrow::array::{ArrayRef, AsArray};
use arrow::datatypes::{DataType, Field, FieldRef, Float64Type};
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion_expr::utils::format_state_name;
use datafusion_expr::{
    Accumulator, AggregateUDFImpl, Documentation, GroupsAccumulator, Signature,
    Volatility,
};
use datafusion_functions_aggregate_common::aggregate::groups_accumulator::prim_op::PrimitiveGroupsAccumulator;
use datafusion_macros::user_doc;
use std::collections::VecDeque;
use std::mem::size_of_val;

/// Spark-compatible `product` aggregate expression.
///
/// Spark registers `product` as an internal function, so it is only reachable through the DataFrame API, such as
/// PySpark's `pyspark.sql.functions.product`, and engines that run Spark plans.
///
/// <https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.functions.product.html>
#[user_doc(
    doc_section(label = "General Functions"),
    description = "Returns the product of the non-NULL values as a DOUBLE, or NULL if there are none. \
        Spark only exposes `product` through the DataFrame API, such as PySpark's `functions.product`. \
        Numeric and string input is cast to DOUBLE first, as Spark's implicit casts do, so large integer products do not wrap. \
        The multiplication follows IEEE 754 and can return Infinity, -0.0 or NaN; it never fails, even in ANSI mode.",
    syntax_example = "product(expr)",
    sql_example = r#"```sql
> SELECT product(x) FROM VALUES (2), (3), (NULL), (-1) AS tab(x);
-6.0
> SELECT product(x) FROM VALUES (CAST(NULL AS INT)) AS tab(x);
NULL
```"#,
    argument(
        name = "expr",
        description = "Expression to multiply, cast to DOUBLE. NULL values are skipped."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkProduct {
    input_types: SparkInputTypes,
}

impl Default for SparkProduct {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkProduct {
    pub fn new() -> Self {
        Self {
            input_types: SparkInputTypes::new(
                vec![SparkInputType::Double],
                Volatility::Immutable,
            ),
        }
    }
}

impl AggregateUDFImpl for SparkProduct {
    fn name(&self) -> &str {
        "product"
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Float64)
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.input_types.coerce(self.name(), arg_types)
    }

    fn accumulator(&self, _acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        Ok(Box::new(ProductAccumulator::default()))
    }

    fn create_sliding_accumulator(
        &self,
        _args: AccumulatorArgs,
    ) -> Result<Box<dyn Accumulator>> {
        Ok(Box::new(SlidingProductAccumulator::default()))
    }

    fn groups_accumulator_supported(&self, _args: AccumulatorArgs) -> bool {
        true
    }

    fn create_groups_accumulator(
        &self,
        _args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        Ok(Box::new(
            PrimitiveGroupsAccumulator::<Float64Type, _>::new(
                &DataType::Float64,
                |product, value| *product *= value,
            )
            .with_starting_value(1.0),
        ))
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        Ok(vec![
            Field::new(
                format_state_name(args.name, "product"),
                DataType::Float64,
                true,
            )
            .into(),
        ])
    }

    fn default_value(&self, _data_type: &DataType) -> Result<ScalarValue> {
        Ok(ScalarValue::Float64(None))
    }
}

/// Multiplies the non-NULL values in the order they arrive, starting from the first one as Spark does.
#[derive(Debug, Default)]
struct ProductAccumulator {
    product: Option<f64>,
}

impl ProductAccumulator {
    fn multiply(&mut self, values: &ArrayRef) {
        for value in values.as_primitive::<Float64Type>().iter().flatten() {
            self.product = Some(self.product.unwrap_or(1.0) * value);
        }
    }
}

impl Accumulator for ProductAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        self.multiply(&values[0]);
        Ok(())
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        self.multiply(&states[0]);
        Ok(())
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![ScalarValue::Float64(self.product)])
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Float64(self.product))
    }

    fn size(&self) -> usize {
        size_of_val(self)
    }
}

/// Keeps the non-NULL values in a sliding window frame and multiplies them on demand.
///
/// Dividing a removed value back out cannot undo an overflow to infinity or a zero, and accumulates rounding error,
/// so the product is recomputed from the frame in order, which is also how Spark evaluates a sliding frame.
#[derive(Debug, Default)]
struct SlidingProductAccumulator {
    values: VecDeque<f64>,
}

impl Accumulator for SlidingProductAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        self.values
            .extend(values[0].as_primitive::<Float64Type>().iter().flatten());
        Ok(())
    }

    fn retract_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        for _ in values[0].as_primitive::<Float64Type>().iter().flatten() {
            self.values.pop_front();
        }
        Ok(())
    }

    fn supports_retract_batch(&self) -> bool {
        true
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        self.update_batch(states)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![self.evaluate()?])
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Float64(
            self.values
                .iter()
                .copied()
                .reduce(|product, value| product * value),
        ))
    }

    fn size(&self) -> usize {
        size_of_val(self) + self.values.capacity() * size_of::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Float64Array;
    use std::sync::Arc;

    fn f64s(values: Vec<Option<f64>>) -> ArrayRef {
        Arc::new(Float64Array::from(values))
    }

    fn product(values: Vec<Option<f64>>) -> Option<f64> {
        let mut acc = ProductAccumulator::default();
        acc.update_batch(&[f64s(values)]).unwrap();
        match acc.evaluate().unwrap() {
            ScalarValue::Float64(product) => product,
            other => panic!("expected a DOUBLE, got {other:?}"),
        }
    }

    #[test]
    fn skips_nulls_and_is_null_without_values() {
        assert_eq!(
            product(vec![Some(2.0), None, Some(3.0), Some(-1.0)]),
            Some(-6.0)
        );
        assert_eq!(product(vec![None, None]), None);
        assert_eq!(product(vec![]), None);
    }

    #[test]
    fn overflows_to_infinity_with_the_sign_of_the_product() {
        assert_eq!(product(vec![Some(1e308), Some(10.0)]), Some(f64::INFINITY));
        assert_eq!(
            product(vec![Some(1e308), Some(-10.0)]),
            Some(f64::NEG_INFINITY)
        );
        assert_eq!(
            product(vec![Some(-1e308), Some(-10.0)]),
            Some(f64::INFINITY)
        );
    }

    #[test]
    fn underflows_to_zero_with_the_sign_of_the_product() {
        let positive = product(vec![Some(1e-300), Some(1e-300)]).unwrap();
        assert!(positive == 0.0 && positive.is_sign_positive());
        let negative = product(vec![Some(-1e-300), Some(1e-300)]).unwrap();
        assert!(negative == 0.0 && negative.is_sign_negative());
    }

    #[test]
    fn infinity_and_nan_follow_ieee_754() {
        assert_eq!(
            product(vec![Some(f64::INFINITY), Some(-1.0)]),
            Some(f64::NEG_INFINITY)
        );
        assert!(
            product(vec![Some(f64::INFINITY), Some(0.0)])
                .unwrap()
                .is_nan()
        );
        assert!(product(vec![Some(f64::NAN), Some(2.0)]).unwrap().is_nan());
    }

    #[test]
    fn merges_partial_products_and_skips_empty_ones() {
        let mut acc = ProductAccumulator::default();
        acc.update_batch(&[f64s(vec![Some(4.0)])]).unwrap();
        acc.merge_batch(&[f64s(vec![Some(2.5), None, Some(-2.0)])])
            .unwrap();
        assert_eq!(acc.evaluate().unwrap(), ScalarValue::Float64(Some(-20.0)));

        let mut overflow = ProductAccumulator::default();
        overflow.update_batch(&[f64s(vec![Some(1e308)])]).unwrap();
        overflow.merge_batch(&[f64s(vec![Some(-10.0)])]).unwrap();
        assert_eq!(
            overflow.evaluate().unwrap(),
            ScalarValue::Float64(Some(f64::NEG_INFINITY))
        );
    }

    #[test]
    fn sliding_recomputes_the_frame_after_retracting() {
        let mut acc = SlidingProductAccumulator::default();
        acc.update_batch(&[f64s(vec![Some(1e308), None, Some(1e308)])])
            .unwrap();
        assert_eq!(
            acc.evaluate().unwrap(),
            ScalarValue::Float64(Some(f64::INFINITY))
        );
        acc.retract_batch(&[f64s(vec![Some(1e308), None])]).unwrap();
        assert_eq!(acc.evaluate().unwrap(), ScalarValue::Float64(Some(1e308)));
        acc.update_batch(&[f64s(vec![Some(0.0)])]).unwrap();
        assert_eq!(acc.evaluate().unwrap(), ScalarValue::Float64(Some(0.0)));
        acc.retract_batch(&[f64s(vec![Some(1e308), Some(0.0)])])
            .unwrap();
        assert_eq!(acc.evaluate().unwrap(), ScalarValue::Float64(None));
    }
}
