// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::array::{
    Array, ArrayRef, ArrowNativeTypeOp, ArrowNumericType, BooleanArray, Int64Array,
    PrimitiveArray,
    builder::PrimitiveBuilder,
    cast::AsArray,
    types::{Float64Type, Int64Type},
};
use arrow::compute::sum;
use arrow::datatypes::{DECIMAL128_MAX_PRECISION, DataType, Field, FieldRef};
use datafusion_common::{Result, ScalarValue, not_impl_err, plan_err};
use datafusion_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion_expr::utils::{AggregateOrderSensitivity, format_state_name};
use datafusion_expr::{
    Accumulator, AggregateUDFImpl, Documentation, EmitTo, GroupsAccumulator,
    ReversedUDAF, Signature, Volatility,
};
use datafusion_functions_aggregate_common::aggregate::groups_accumulator::nulls::{
    filtered_null_mask, set_nulls,
};
use datafusion_macros::user_doc;
use std::sync::Arc;

use super::avg_decimal::{
    DecimalAvgAccumulator, DecimalAvgGroupsAccumulator, result_type, sum_type,
};
use crate::eval_mode::EvalMode;

// TODO: see if can deduplicate with DF version
//       https://github.com/apache/datafusion/issues/17964

/// Spark-compatible `avg` aggregate expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#avg>
#[user_doc(
    doc_section(label = "General Functions"),
    description = "Returns the average of the non-NULL values, or NULL if there are none. \
        DECIMAL(p, s) input returns DECIMAL(min(p + 4, 38), min(s + 4, 38)), rounded half up, \
        and the sum is held in DECIMAL(min(p + 10, 38), s). A sum or average that does not fit \
        returns NULL, or raises an error when the function is built with `EvalMode::Ansi`, \
        because an aggregate cannot read `datafusion.execution.enable_ansi_mode`. \
        Any other numeric input is cast to DOUBLE first and returns a DOUBLE.",
    syntax_example = "avg(expr)",
    sql_example = r#"```sql
> SELECT avg(a) FROM (VALUES (40), (23), (17), (40), (NULL)) AS t(a);
30
```"#,
    argument(
        name = "expr",
        description = "Numeric expression to average. NULL values are skipped."
    )
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SparkAvg {
    signature: Signature,
    eval_mode: EvalMode,
}

impl Default for SparkAvg {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkAvg {
    /// Implement AVG aggregate function, with Spark's behavior when
    /// `spark.sql.ansi.enabled` is `false`.
    pub fn new() -> Self {
        Self::with_eval_mode(EvalMode::default())
    }

    /// Implement AVG aggregate function with the given [`EvalMode`].
    ///
    /// An aggregate function cannot read `datafusion.execution.enable_ansi_mode`,
    /// so a session that wants Spark's ANSI behavior registers this instead of
    /// the function from [`functions`](super::functions). The mode only affects
    /// DECIMAL input, where [`EvalMode::Ansi`] raises an error instead of
    /// returning NULL when the sum or the average overflows. [`EvalMode::Try`]
    /// returns NULL like [`EvalMode::Legacy`].
    pub fn with_eval_mode(eval_mode: EvalMode) -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
            eval_mode,
        }
    }
}

impl AggregateUDFImpl for SparkAvg {
    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        match arg_types {
            [DataType::Decimal128(precision, scale)] => {
                Ok(result_type(*precision, *scale))
            }
            _ => Ok(DataType::Float64),
        }
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [arg_type] = arg_types else {
            return plan_err!("avg expects 1 argument, got {}", arg_types.len());
        };
        Ok(vec![coerce_type(arg_type)?])
    }

    fn accumulator(&self, acc_args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        if acc_args.is_distinct {
            return not_impl_err!("DistinctAvgAccumulator");
        }

        let data_type = acc_args.exprs[0].data_type(acc_args.schema)?;

        // instantiate specialized accumulator based for the type
        match (&data_type, &acc_args.return_type()) {
            (DataType::Float64, DataType::Float64) => {
                Ok(Box::<AvgAccumulator>::default())
            }
            (DataType::Decimal128(precision, scale), DataType::Decimal128(..)) => {
                Ok(Box::new(DecimalAvgAccumulator::new(
                    *precision,
                    *scale,
                    self.eval_mode,
                )))
            }
            (dt, return_type) => {
                not_impl_err!("AvgAccumulator for ({dt} --> {return_type})")
            }
        }
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        let sum_type = match args.input_fields[0].data_type() {
            DataType::Decimal128(precision, scale) => sum_type(*precision, *scale),
            other => other.clone(),
        };
        Ok(vec![
            Arc::new(Field::new(
                format_state_name(self.name(), "sum"),
                sum_type,
                true,
            )),
            Arc::new(Field::new(
                format_state_name(self.name(), "count"),
                DataType::Int64,
                true,
            )),
        ])
    }

    fn name(&self) -> &str {
        "avg"
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn reverse_expr(&self) -> ReversedUDAF {
        ReversedUDAF::Identical
    }

    fn order_sensitivity(&self) -> AggregateOrderSensitivity {
        AggregateOrderSensitivity::Insensitive
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        !args.is_distinct
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        let data_type = args.exprs[0].data_type(args.schema)?;

        // instantiate specialized accumulator based for the type
        match (&data_type, args.return_type()) {
            (DataType::Float64, DataType::Float64) => {
                Ok(Box::new(AvgGroupsAccumulator::<Float64Type, _>::new(
                    args.return_field.data_type(),
                    |sum: f64, count: i64| Ok(sum / count as f64),
                )))
            }
            (DataType::Decimal128(precision, scale), DataType::Decimal128(..)) => {
                Ok(Box::new(DecimalAvgGroupsAccumulator::new(
                    *precision,
                    *scale,
                    self.eval_mode,
                )))
            }
            (dt, return_type) => {
                not_impl_err!("AvgGroupsAccumulator for ({dt} --> {return_type})")
            }
        }
    }

    fn default_value(&self, data_type: &DataType) -> Result<ScalarValue> {
        ScalarValue::try_from(data_type)
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }
}

/// The type that `avg` casts an argument of type `arg_type` to. DECIMAL stays
/// DECIMAL and everything else numeric becomes DOUBLE.
fn coerce_type(arg_type: &DataType) -> Result<DataType> {
    match arg_type {
        DataType::Decimal32(precision, scale)
        | DataType::Decimal64(precision, scale)
        | DataType::Decimal128(precision, scale)
        | DataType::Decimal256(precision, scale) => {
            if *precision > DECIMAL128_MAX_PRECISION || *scale < 0 {
                return plan_err!(
                    "avg does not support {arg_type}, Spark's DECIMAL has a precision of at most {DECIMAL128_MAX_PRECISION} and no negative scale"
                );
            }
            Ok(DataType::Decimal128(*precision, *scale))
        }
        DataType::Null
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float16
        | DataType::Float32
        | DataType::Float64 => Ok(DataType::Float64),
        DataType::Dictionary(_, value_type) => coerce_type(value_type),
        _ => plan_err!("avg does not support {arg_type}"),
    }
}

/// An accumulator to compute the average
#[derive(Debug, Default)]
pub struct AvgAccumulator {
    sum: Option<f64>,
    count: i64,
}

impl Accumulator for AvgAccumulator {
    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![
            ScalarValue::Float64(self.sum),
            ScalarValue::from(self.count),
        ])
    }

    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let values = values[0].as_primitive::<Float64Type>();
        self.count += (values.len() - values.null_count()) as i64;
        let v = self.sum.get_or_insert(0.);
        if let Some(x) = sum(values) {
            *v += x;
        }
        Ok(())
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        // counts are summed
        self.count += sum(states[1].as_primitive::<Int64Type>()).unwrap_or_default();

        // sums are summed
        if let Some(x) = sum(states[0].as_primitive::<Float64Type>()) {
            let v = self.sum.get_or_insert(0.);
            *v += x;
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        if self.count == 0 {
            // If all input are nulls, count will be 0 and we will get null after the division.
            // This is consistent with Spark Average implementation.
            Ok(ScalarValue::Float64(None))
        } else {
            Ok(ScalarValue::Float64(
                self.sum.map(|f| f / self.count as f64),
            ))
        }
    }

    fn size(&self) -> usize {
        size_of_val(self)
    }
}

/// An accumulator to compute the average of `[PrimitiveArray<T>]`.
/// Stores values as native types, and does overflow checking
///
/// F: Function that calculates the average value from a sum of
/// T::Native and a total count
#[derive(Debug)]
struct AvgGroupsAccumulator<T, F>
where
    T: ArrowNumericType + Send,
    F: Fn(T::Native, i64) -> Result<T::Native> + Send + 'static,
{
    /// The type of the returned average
    return_data_type: DataType,

    /// Count per group (use i64 to make Int64Array)
    counts: Vec<i64>,

    /// Sums per group, stored as the native type
    sums: Vec<T::Native>,

    /// Function that computes the final average (value / count)
    avg_fn: F,
}

impl<T, F> AvgGroupsAccumulator<T, F>
where
    T: ArrowNumericType + Send,
    F: Fn(T::Native, i64) -> Result<T::Native> + Send + 'static,
{
    pub fn new(return_data_type: &DataType, avg_fn: F) -> Self {
        Self {
            return_data_type: return_data_type.clone(),
            counts: vec![],
            sums: vec![],
            avg_fn,
        }
    }
}

impl<T, F> GroupsAccumulator for AvgGroupsAccumulator<T, F>
where
    T: ArrowNumericType + Send,
    F: Fn(T::Native, i64) -> Result<T::Native> + Send + 'static,
{
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        _opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        assert_eq!(values.len(), 1, "single argument to update_batch");
        let values = values[0].as_primitive::<T>();
        let data = values.values();

        // increment counts, update sums
        self.counts.resize(total_num_groups, 0);
        self.sums.resize(total_num_groups, T::default_value());

        let iter = group_indices.iter().zip(data.iter());
        if values.null_count() == 0 {
            for (&group_index, &value) in iter {
                let sum = &mut self.sums[group_index];
                *sum = (*sum).add_wrapping(value);
                self.counts[group_index] += 1;
            }
        } else {
            for (idx, (&group_index, &value)) in iter.enumerate() {
                if values.is_null(idx) {
                    continue;
                }
                let sum = &mut self.sums[group_index];
                *sum = (*sum).add_wrapping(value);

                self.counts[group_index] += 1;
            }
        }

        Ok(())
    }

    fn merge_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        total_num_groups: usize,
    ) -> Result<()> {
        assert_eq!(values.len(), 2, "two arguments to merge_batch");
        // first batch is partial sums, second is counts
        let partial_sums = values[0].as_primitive::<T>();
        let partial_counts = values[1].as_primitive::<Int64Type>();

        self.counts.resize(total_num_groups, 0);
        self.sums.resize(total_num_groups, T::default_value());

        for (idx, &group_index) in group_indices.iter().enumerate() {
            // Skip null state entries emitted by convert_to_state for
            // filtered / null input rows.
            if partial_counts.is_null(idx) || partial_sums.is_null(idx) {
                continue;
            }
            self.counts[group_index] += partial_counts.value(idx);
            let sum = &mut self.sums[group_index];
            *sum = sum.add_wrapping(partial_sums.value(idx));
        }

        Ok(())
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let counts = emit_to.take_needed(&mut self.counts);
        let sums = emit_to.take_needed(&mut self.sums);
        let mut builder = PrimitiveBuilder::<T>::with_capacity(sums.len());
        let iter = sums.into_iter().zip(counts);

        for (sum, count) in iter {
            if count != 0 {
                builder.append_value((self.avg_fn)(sum, count)?)
            } else {
                builder.append_null();
            }
        }
        let array: PrimitiveArray<T> = builder.finish();

        Ok(Arc::new(array))
    }

    // return arrays for sums and counts
    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let counts = emit_to.take_needed(&mut self.counts);
        let counts = Int64Array::new(counts.into(), None);

        let sums = emit_to.take_needed(&mut self.sums);
        let sums = PrimitiveArray::<T>::new(sums.into(), None)
            .with_data_type(self.return_data_type.clone());

        Ok(vec![
            Arc::new(sums) as ArrayRef,
            Arc::new(counts) as ArrayRef,
        ])
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let sums = values[0]
            .as_primitive::<T>()
            .clone()
            .with_data_type(self.return_data_type.clone());
        let counts = Int64Array::from_value(1, sums.len());

        let nulls = filtered_null_mask(opt_filter, &sums);
        let counts = set_nulls(counts, nulls.clone());
        let sums = set_nulls(sums, nulls);

        // [sum, count] - must match state() and merge_batch()
        Ok(vec![
            Arc::new(sums) as ArrayRef,
            Arc::new(counts) as ArrayRef,
        ])
    }
    fn size(&self) -> usize {
        self.counts.capacity() * size_of::<i64>() + self.sums.capacity() * size_of::<T>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Float64Array;

    fn make_acc() -> AvgGroupsAccumulator<Float64Type, impl Fn(f64, i64) -> Result<f64>> {
        AvgGroupsAccumulator::<Float64Type, _>::new(&DataType::Float64, |sum, count| {
            Ok(sum / count as f64)
        })
    }
    #[test]
    fn convert_to_state_basic() {
        let acc = make_acc();
        let values: Vec<ArrayRef> =
            vec![Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0]))];
        let state = acc.convert_to_state(&values, None).unwrap();

        assert_eq!(state.len(), 2);
        let sums = state[0].as_primitive::<Float64Type>();
        let counts = state[1].as_primitive::<Int64Type>();

        assert_eq!(sums.values().as_ref(), &[1.0, 2.0, 3.0]);
        assert_eq!(counts.values().as_ref(), &[1, 1, 1]);
        assert_eq!(sums.null_count(), 0);
        assert_eq!(counts.null_count(), 0);
    }

    #[test]
    fn convert_to_state_with_nulls() {
        let acc = make_acc();
        let values: Vec<ArrayRef> = vec![Arc::new(Float64Array::from(vec![
            Some(1.0),
            None,
            Some(3.0),
        ]))];
        let state = acc.convert_to_state(&values, None).unwrap();

        let sums = state[0].as_primitive::<Float64Type>();
        let counts = state[1].as_primitive::<Int64Type>();

        assert!(!sums.is_null(0));
        assert!(sums.is_null(1));
        assert!(!sums.is_null(2));

        assert_eq!(counts.value(0), 1);
        assert!(counts.is_null(1));
        assert_eq!(counts.value(2), 1);
    }

    #[test]
    fn convert_to_state_with_filter() {
        let acc = make_acc();
        let values: Vec<ArrayRef> =
            vec![Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0]))];
        let filter = BooleanArray::from(vec![true, false, true]);
        let state = acc.convert_to_state(&values, Some(&filter)).unwrap();

        let sums = state[0].as_primitive::<Float64Type>();
        let counts = state[1].as_primitive::<Int64Type>();

        assert!(!sums.is_null(0));
        assert!(sums.is_null(1));
        assert!(!sums.is_null(2));

        assert_eq!(counts.value(0), 1);
        assert!(counts.is_null(1));
        assert_eq!(counts.value(2), 1);
    }

    #[test]
    fn convert_to_state_roundtrips_through_merge() {
        let mut acc = make_acc();
        let input: Vec<ArrayRef> =
            vec![Arc::new(Float64Array::from(vec![10.0, 20.0, 30.0]))];
        let state = acc.convert_to_state(&input, None).unwrap();

        // feed the converted state back through merge_batch
        acc.merge_batch(
            &state,
            &[0, 0, 0],
            1, // single group
        )
        .unwrap();

        let result = acc.evaluate(EmitTo::All).unwrap();
        let result = result.as_primitive::<Float64Type>();
        assert_eq!(result.value(0), 20.0); // (10+20+30)/3
    }

    #[test]
    fn convert_to_state_null_merge_matches_direct() {
        // avg([1.0, NULL, 3.0]) must be 2.0 after a convert_to_state → merge_batch
        // round-trip. Before the merge-path null fix this leaked the backing
        // buffer value at the null slot and produced the wrong average.
        let mut acc = make_acc();
        let input: Vec<ArrayRef> = vec![Arc::new(Float64Array::from(vec![
            Some(1.0),
            None,
            Some(3.0),
        ]))];
        let state = acc.convert_to_state(&input, None).unwrap();
        acc.merge_batch(&state, &[0, 0, 0], 1).unwrap();

        let result = acc.evaluate(EmitTo::All).unwrap();
        let result = result.as_primitive::<Float64Type>();
        assert_eq!(result.value(0), 2.0);
    }
}
