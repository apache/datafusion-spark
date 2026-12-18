// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The DECIMAL path of Spark's `avg`.
//!
//! Spark sums a `DECIMAL(p, s)` column in a `DECIMAL(min(p + 10, 38), s)`
//! buffer, then divides by the count and rounds half up to
//! `DECIMAL(min(p + 4, 38), min(s + 4, 38))`. A sum that no longer fits the
//! buffer, or an average that does not fit the result type, is NULL, or an
//! error in ANSI mode.
//!
//! The buffer is an unscaled `i128` plus a count. A group whose sum overflowed
//! is stored as a NULL sum with a non-NULL count, which is how it travels
//! through `state` and `merge_batch`. `convert_to_state` only produces NULL
//! sums together with NULL counts, so the two cannot be confused.

use crate::error::SparkError;
use crate::eval_mode::EvalMode;
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Decimal128Array, Int64Array, PrimitiveArray,
};
use arrow::datatypes::{
    DECIMAL128_MAX_PRECISION, DataType, Decimal128Type, DecimalType, Int64Type, i256,
};
use datafusion_common::{Result, ScalarValue};
use datafusion_expr::{Accumulator, EmitTo, GroupsAccumulator};
use datafusion_functions_aggregate_common::aggregate::groups_accumulator::nulls::{
    filtered_null_mask, set_nulls,
};
use std::mem::size_of;
use std::sync::Arc;

/// The type of the sum buffer for `DECIMAL(precision, scale)` input.
pub(super) fn sum_type(precision: u8, scale: i8) -> DataType {
    DataType::Decimal128(DECIMAL128_MAX_PRECISION.min(precision + 10), scale)
}

/// The result type of `avg` for `DECIMAL(precision, scale)` input.
pub(super) fn result_type(precision: u8, scale: i8) -> DataType {
    DataType::Decimal128(
        DECIMAL128_MAX_PRECISION.min(precision + 4),
        // A scale is at most the precision, so this cannot be negative.
        DECIMAL128_MAX_PRECISION.min((scale + 4) as u8) as i8,
    )
}

/// The arithmetic shared by the row and group accumulators.
#[derive(Debug, Clone)]
struct DecimalAvg {
    eval_mode: EvalMode,
    sum_precision: u8,
    sum_scale: i8,
    result_precision: u8,
    result_scale: i8,
    /// `10^(result_scale - sum_scale)`, which the sum is scaled by before the
    /// division. It is at most `10^4`.
    scale_up: i256,
}

impl DecimalAvg {
    fn new(precision: u8, scale: i8, eval_mode: EvalMode) -> Self {
        let DataType::Decimal128(sum_precision, sum_scale) = sum_type(precision, scale)
        else {
            unreachable!()
        };
        let DataType::Decimal128(result_precision, result_scale) =
            result_type(precision, scale)
        else {
            unreachable!()
        };
        Self {
            eval_mode,
            sum_precision,
            sum_scale,
            result_precision,
            result_scale,
            scale_up: i256::from_i128(10)
                .checked_pow((result_scale - sum_scale) as u32)
                .expect("10^4 fits in an i256"),
        }
    }

    /// Adds `value` to `sum`, or returns `None` if the result does not fit the
    /// sum buffer, which Spark stores as NULL.
    #[inline]
    fn add(&self, sum: i128, value: i128) -> Option<i128> {
        sum.checked_add(value).filter(|sum| {
            Decimal128Type::is_valid_decimal_precision(*sum, self.sum_precision)
        })
    }

    /// The average for a group with `count` non-NULL values, which is at least
    /// one. `sum` is `None` if the sum overflowed. The result is `None` where
    /// Spark returns NULL, and an error where Spark raises one.
    fn evaluate(&self, sum: Option<i128>, count: i64) -> Result<Option<i128>> {
        let Some(sum) = sum else {
            return match self.eval_mode {
                EvalMode::Ansi => Err(SparkError::ArithmeticOverflow {
                    message: "Overflow in sum of decimals".to_string(),
                    suggested_func: "try_avg".to_string(),
                }
                .into()),
                _ => Ok(None),
            };
        };
        let numerator = i256::from_i128(sum)
            .checked_mul(self.scale_up)
            .expect("a 38 digit sum scaled by 10^4 fits in an i256");
        let divisor = i256::from_i128(count.into());
        let (quotient, remainder) = numerator
            .checked_div_rem(divisor)
            .expect("the count is positive");
        // Spark divides at scale 39 and rounds half up, then rounds half up
        // again to the result scale. Rounding once gives the same result unless
        // the exact quotient is within 10^-39 of a tie, which needs a scale
        // above 15.
        // The remainder is smaller than the count, so it fits in an i128 and
        // doubling it cannot overflow. Spark rounds half away from zero.
        let round_up = remainder
            .to_i128()
            .expect("smaller than the count")
            .unsigned_abs()
            * 2
            >= count.unsigned_abs() as u128;
        let quotient = if !round_up {
            quotient
        } else if sum < 0 {
            quotient.wrapping_sub(i256::ONE)
        } else {
            quotient.wrapping_add(i256::ONE)
        };
        match quotient.to_i128().filter(|q| {
            Decimal128Type::is_valid_decimal_precision(*q, self.result_precision)
        }) {
            Some(avg) => Ok(Some(avg)),
            None if self.eval_mode == EvalMode::Ansi => {
                Err(SparkError::NumericValueOutOfRange {
                    value: Decimal128Type::format_decimal(
                        // The quotient only fails to fit an i128 when the
                        // value is far outside the result type, so clamping
                        // keeps the message readable.
                        quotient.to_i128().unwrap_or(if sum < 0 {
                            i128::MIN
                        } else {
                            i128::MAX
                        }),
                        self.result_precision,
                        self.result_scale,
                    ),
                    precision: self.result_precision,
                    scale: self.result_scale,
                }
                .into())
            }
            None => Ok(None),
        }
    }

    fn sum_array(
        &self,
        sums: Vec<i128>,
        nulls: Option<arrow::buffer::NullBuffer>,
    ) -> Decimal128Array {
        PrimitiveArray::<Decimal128Type>::new(sums.into(), nulls)
            .with_precision_and_scale(self.sum_precision, self.sum_scale)
            .expect("the sum precision and scale are valid")
    }

    fn finish(&self, averages: Vec<Option<i128>>) -> Result<ArrayRef> {
        Ok(Arc::new(
            Decimal128Array::from(averages)
                .with_precision_and_scale(self.result_precision, self.result_scale)?,
        ))
    }
}

/// Accumulator for the average of a single group of `DECIMAL` values.
#[derive(Debug)]
pub(super) struct DecimalAvgAccumulator {
    avg: DecimalAvg,
    /// `None` once the sum has overflowed.
    sum: Option<i128>,
    count: i64,
}

impl DecimalAvgAccumulator {
    pub(super) fn new(precision: u8, scale: i8, eval_mode: EvalMode) -> Self {
        Self {
            avg: DecimalAvg::new(precision, scale, eval_mode),
            sum: Some(0),
            count: 0,
        }
    }

    fn add(&mut self, value: i128) {
        self.sum = self.sum.and_then(|sum| self.avg.add(sum, value));
    }
}

impl Accumulator for DecimalAvgAccumulator {
    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![
            ScalarValue::Decimal128(self.sum, self.avg.sum_precision, self.avg.sum_scale),
            ScalarValue::from(self.count),
        ])
    }

    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let values = values[0].as_primitive::<Decimal128Type>();
        self.count += (values.len() - values.null_count()) as i64;
        for value in values.iter().flatten() {
            self.add(value);
        }
        Ok(())
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let sums = states[0].as_primitive::<Decimal128Type>();
        let counts = states[1].as_primitive::<Int64Type>();
        for (sum, count) in sums.iter().zip(counts.iter()) {
            let Some(count) = count else { continue };
            self.count += count;
            match sum {
                Some(sum) => self.add(sum),
                None => self.sum = None,
            }
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        let average = if self.count == 0 {
            None
        } else {
            self.avg.evaluate(self.sum, self.count)?
        };
        Ok(ScalarValue::Decimal128(
            average,
            self.avg.result_precision,
            self.avg.result_scale,
        ))
    }

    fn size(&self) -> usize {
        size_of::<Self>()
    }
}

/// Groups accumulator for the average of `DECIMAL` values.
#[derive(Debug)]
pub(super) struct DecimalAvgGroupsAccumulator {
    avg: DecimalAvg,
    counts: Vec<i64>,
    sums: Vec<i128>,
    /// Whether the sum of a group overflowed. Its entry in `sums` is
    /// meaningless.
    overflowed: Vec<bool>,
}

impl DecimalAvgGroupsAccumulator {
    pub(super) fn new(precision: u8, scale: i8, eval_mode: EvalMode) -> Self {
        Self {
            avg: DecimalAvg::new(precision, scale, eval_mode),
            counts: vec![],
            sums: vec![],
            overflowed: vec![],
        }
    }

    fn resize(&mut self, total_num_groups: usize) {
        self.counts.resize(total_num_groups, 0);
        self.sums.resize(total_num_groups, 0);
        self.overflowed.resize(total_num_groups, false);
    }

    fn add(&mut self, group: usize, value: i128) {
        if self.overflowed[group] {
            return;
        }
        match self.avg.add(self.sums[group], value) {
            Some(sum) => self.sums[group] = sum,
            None => self.overflowed[group] = true,
        }
    }
}

impl GroupsAccumulator for DecimalAvgGroupsAccumulator {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        group_indices: &[usize],
        opt_filter: Option<&BooleanArray>,
        total_num_groups: usize,
    ) -> Result<()> {
        assert_eq!(values.len(), 1, "single argument to update_batch");
        let values = values[0].as_primitive::<Decimal128Type>();
        self.resize(total_num_groups);
        for (idx, &group) in group_indices.iter().enumerate() {
            if values.is_null(idx)
                || opt_filter.is_some_and(|f| !f.is_valid(idx) || !f.value(idx))
            {
                continue;
            }
            self.counts[group] += 1;
            self.add(group, values.value(idx));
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
        let sums = values[0].as_primitive::<Decimal128Type>();
        let counts = values[1].as_primitive::<Int64Type>();
        self.resize(total_num_groups);
        for (idx, &group) in group_indices.iter().enumerate() {
            // `convert_to_state` emits a NULL count for a filtered or NULL row.
            if counts.is_null(idx) {
                continue;
            }
            self.counts[group] += counts.value(idx);
            if sums.is_null(idx) {
                self.overflowed[group] = true;
            } else {
                self.add(group, sums.value(idx));
            }
        }
        Ok(())
    }

    fn evaluate(&mut self, emit_to: EmitTo) -> Result<ArrayRef> {
        let counts = emit_to.take_needed(&mut self.counts);
        let sums = emit_to.take_needed(&mut self.sums);
        let overflowed = emit_to.take_needed(&mut self.overflowed);
        let averages = counts
            .iter()
            .zip(sums)
            .zip(overflowed)
            .map(|((&count, sum), overflowed)| {
                if count == 0 {
                    Ok(None)
                } else {
                    self.avg.evaluate((!overflowed).then_some(sum), count)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        self.avg.finish(averages)
    }

    fn state(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        let counts = emit_to.take_needed(&mut self.counts);
        let sums = emit_to.take_needed(&mut self.sums);
        let overflowed = emit_to.take_needed(&mut self.overflowed);
        let nulls = overflowed
            .iter()
            .any(|overflowed| *overflowed)
            .then(|| overflowed.iter().map(|overflowed| !overflowed).collect());
        Ok(vec![
            Arc::new(self.avg.sum_array(sums, nulls)) as ArrayRef,
            Arc::new(Int64Array::new(counts.into(), None)) as ArrayRef,
        ])
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        opt_filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let sums = values[0]
            .as_primitive::<Decimal128Type>()
            .clone()
            .with_precision_and_scale(self.avg.sum_precision, self.avg.sum_scale)?;
        let counts = Int64Array::from_value(1, sums.len());

        let nulls = filtered_null_mask(opt_filter, &sums);
        let counts = set_nulls(counts, nulls.clone());
        let sums = set_nulls(sums, nulls);
        Ok(vec![
            Arc::new(sums) as ArrayRef,
            Arc::new(counts) as ArrayRef,
        ])
    }

    fn size(&self) -> usize {
        self.counts.capacity() * size_of::<i64>()
            + self.sums.capacity() * size_of::<i128>()
            + self.overflowed.capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX_38: i128 = 10_i128.pow(38) - 1;

    fn decimals(precision: u8, scale: i8, values: Vec<Option<i128>>) -> ArrayRef {
        Arc::new(
            Decimal128Array::from(values)
                .with_precision_and_scale(precision, scale)
                .unwrap(),
        )
    }

    fn average(
        precision: u8,
        scale: i8,
        eval_mode: EvalMode,
        values: Vec<Option<i128>>,
    ) -> Result<ScalarValue> {
        let mut acc = DecimalAvgAccumulator::new(precision, scale, eval_mode);
        acc.update_batch(&[decimals(precision, scale, values)])?;
        acc.evaluate()
    }

    fn dec(value: Option<i128>, precision: u8, scale: i8) -> ScalarValue {
        ScalarValue::Decimal128(value, precision, scale)
    }

    #[test]
    fn types() {
        assert_eq!(result_type(10, 2), DataType::Decimal128(14, 6));
        assert_eq!(sum_type(10, 2), DataType::Decimal128(20, 2));
        assert_eq!(result_type(38, 10), DataType::Decimal128(38, 14));
        assert_eq!(sum_type(38, 10), DataType::Decimal128(38, 10));
        assert_eq!(result_type(38, 38), DataType::Decimal128(38, 38));
        assert_eq!(result_type(1, 0), DataType::Decimal128(5, 4));
    }

    /// The average of `value` followed by `zeros` zeros, as `DECIMAL(10, 0)`
    /// input, which has the result type `DECIMAL(14, 4)`.
    fn average_of_one(value: i128, zeros: usize) -> Option<i128> {
        let mut values = vec![Some(value)];
        values.extend(vec![Some(0); zeros]);
        match average(10, 0, EvalMode::Legacy, values).unwrap() {
            ScalarValue::Decimal128(average, 14, 4) => average,
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn rounds_half_away_from_zero() {
        // 1 / 3 = 0.3333 and 2 / 3 = 0.6667.
        assert_eq!(average_of_one(1, 2), Some(3333));
        assert_eq!(average_of_one(2, 2), Some(6667));
        assert_eq!(average_of_one(-1, 2), Some(-3333));
        assert_eq!(average_of_one(-2, 2), Some(-6667));
        // 1 / 16 = 0.0625 needs no rounding.
        assert_eq!(average_of_one(1, 15), Some(625));
        // 1 / 32 = 0.03125 is a tie at scale 4 and rounds away from zero.
        assert_eq!(average_of_one(1, 31), Some(313));
        assert_eq!(average_of_one(-1, 31), Some(-313));
    }

    #[test]
    fn empty_and_all_null_are_null() {
        for values in [vec![], vec![None, None]] {
            assert_eq!(
                average(10, 2, EvalMode::Ansi, values).unwrap(),
                dec(None, 14, 6)
            );
        }
    }

    #[test]
    fn sum_overflow() {
        let values = vec![Some(MAX_38), Some(MAX_38)];
        for eval_mode in [EvalMode::Legacy, EvalMode::Try] {
            assert_eq!(
                average(38, 0, eval_mode, values.clone()).unwrap(),
                dec(None, 38, 4)
            );
        }
        let error = average(38, 0, EvalMode::Ansi, values).unwrap_err();
        assert!(matches!(
            SparkError::find(&error),
            Some(SparkError::ArithmeticOverflow { suggested_func, .. }) if suggested_func == "try_avg"
        ));
    }

    #[test]
    fn sum_overflow_is_sticky() {
        // The sum overflows on the second row and a negative value brings it
        // back in range, but Spark's buffer already became NULL.
        let values = vec![Some(MAX_38), Some(1), Some(-MAX_38)];
        assert_eq!(
            average(38, 0, EvalMode::Legacy, values).unwrap(),
            dec(None, 38, 4)
        );
    }

    #[test]
    fn sum_buffer_is_ten_digits_wider_than_input() {
        // DECIMAL(5, 0) sums into DECIMAL(15, 0).
        let mut acc = DecimalAvgAccumulator::new(5, 0, EvalMode::Legacy);
        acc.sum = Some(10_i128.pow(15) - 2);
        acc.count = 1;
        acc.update_batch(&[decimals(5, 0, vec![Some(1)])]).unwrap();
        assert!(acc.sum.is_some());
        acc.update_batch(&[decimals(5, 0, vec![Some(1)])]).unwrap();
        assert_eq!(acc.sum, None);
        assert_eq!(acc.evaluate().unwrap(), dec(None, 9, 4));
    }

    #[test]
    fn average_overflow() {
        // The sum fits DECIMAL(38, 0) but 10^37 does not fit DECIMAL(38, 4).
        let values = vec![Some(10_i128.pow(37))];
        assert_eq!(
            average(38, 0, EvalMode::Legacy, values.clone()).unwrap(),
            dec(None, 38, 4)
        );
        let error = average(38, 0, EvalMode::Ansi, values).unwrap_err();
        assert!(matches!(
            SparkError::find(&error),
            Some(SparkError::NumericValueOutOfRange {
                precision: 38,
                scale: 4,
                ..
            })
        ));
        // The largest value that fits.
        assert_eq!(
            average(38, 0, EvalMode::Ansi, vec![Some(10_i128.pow(34) - 1)]).unwrap(),
            dec(Some((10_i128.pow(34) - 1) * 10_000), 38, 4)
        );
    }

    #[test]
    fn state_round_trips_through_merge() {
        let mut first = DecimalAvgAccumulator::new(10, 2, EvalMode::Legacy);
        first
            .update_batch(&[decimals(10, 2, vec![Some(100), None, Some(200)])])
            .unwrap();
        let mut second = DecimalAvgAccumulator::new(10, 2, EvalMode::Legacy);
        second
            .update_batch(&[decimals(10, 2, vec![Some(200)])])
            .unwrap();

        let mut merged = DecimalAvgAccumulator::new(10, 2, EvalMode::Legacy);
        for acc in [&mut first, &mut second] {
            let state = acc.state().unwrap();
            let arrays = state
                .iter()
                .map(|s| s.to_array().unwrap())
                .collect::<Vec<_>>();
            merged.merge_batch(&arrays).unwrap();
        }
        // (1.00 + 2.00 + 2.00) / 3 = 1.666667
        assert_eq!(merged.evaluate().unwrap(), dec(Some(1_666_667), 14, 6));
    }

    #[test]
    fn overflow_survives_state_and_merge() {
        let mut overflowed = DecimalAvgAccumulator::new(38, 0, EvalMode::Legacy);
        overflowed
            .update_batch(&[decimals(38, 0, vec![Some(MAX_38), Some(MAX_38)])])
            .unwrap();
        let state = overflowed.state().unwrap();
        assert_eq!(state[0], dec(None, 38, 0));
        assert_eq!(state[1], ScalarValue::Int64(Some(2)));

        let mut merged = DecimalAvgAccumulator::new(38, 0, EvalMode::Legacy);
        merged
            .update_batch(&[decimals(38, 0, vec![Some(1)])])
            .unwrap();
        let arrays = state
            .iter()
            .map(|s| s.to_array().unwrap())
            .collect::<Vec<_>>();
        merged.merge_batch(&arrays).unwrap();
        assert_eq!(merged.evaluate().unwrap(), dec(None, 38, 4));
    }

    fn groups(eval_mode: EvalMode) -> DecimalAvgGroupsAccumulator {
        DecimalAvgGroupsAccumulator::new(10, 2, eval_mode)
    }

    fn evaluated(acc: &mut DecimalAvgGroupsAccumulator) -> Vec<Option<i128>> {
        let result = acc.evaluate(EmitTo::All).unwrap();
        let result = result.as_primitive::<Decimal128Type>();
        assert_eq!(result.data_type(), &DataType::Decimal128(14, 6));
        result.iter().collect()
    }

    #[test]
    fn groups_update_with_nulls_and_filter() {
        let mut acc = groups(EvalMode::Legacy);
        let values = decimals(
            10,
            2,
            vec![Some(100), Some(200), Some(200), None, Some(900), Some(500)],
        );
        let filter = BooleanArray::from(vec![true, true, true, true, false, true]);
        // Group 2 only has a NULL and a filtered row.
        acc.update_batch(&[values], &[0, 0, 0, 2, 2, 1], Some(&filter), 3)
            .unwrap();
        assert_eq!(
            evaluated(&mut acc),
            vec![Some(1_666_667), Some(5_000_000), None]
        );
    }

    #[test]
    fn groups_evaluate_in_batches() {
        let mut acc = groups(EvalMode::Legacy);
        let values = decimals(10, 2, vec![Some(100), Some(300), Some(500)]);
        acc.update_batch(&[values], &[0, 1, 2], None, 3).unwrap();
        let first = acc.evaluate(EmitTo::First(2)).unwrap();
        assert_eq!(
            first
                .as_primitive::<Decimal128Type>()
                .iter()
                .collect::<Vec<_>>(),
            vec![Some(1_000_000), Some(3_000_000)]
        );
        assert_eq!(evaluated(&mut acc), vec![Some(5_000_000)]);
    }

    #[test]
    fn groups_overflow_per_group() {
        let mut acc = DecimalAvgGroupsAccumulator::new(38, 0, EvalMode::Legacy);
        let values = decimals(38, 0, vec![Some(MAX_38), Some(MAX_38), Some(4)]);
        acc.update_batch(&[values], &[0, 0, 1], None, 2).unwrap();
        let state = acc.state(EmitTo::All).unwrap();
        let sums = state[0].as_primitive::<Decimal128Type>();
        assert!(sums.is_null(0));
        assert_eq!(sums.value(1), 4);
        assert_eq!(
            state[1].as_primitive::<Int64Type>().values().as_ref(),
            &[2, 1]
        );

        let mut merged = DecimalAvgGroupsAccumulator::new(38, 0, EvalMode::Legacy);
        merged.merge_batch(&state, &[0, 1], 2).unwrap();
        let result = merged.evaluate(EmitTo::All).unwrap();
        let result = result.as_primitive::<Decimal128Type>();
        assert!(result.is_null(0));
        assert_eq!(result.value(1), 40_000);
    }

    #[test]
    fn groups_overflow_errors_in_ansi_mode() {
        let mut acc = DecimalAvgGroupsAccumulator::new(38, 0, EvalMode::Ansi);
        let values = decimals(38, 0, vec![Some(MAX_38), Some(MAX_38)]);
        acc.update_batch(&[values], &[0, 0], None, 1).unwrap();
        let error = acc.evaluate(EmitTo::All).unwrap_err();
        assert!(matches!(
            SparkError::find(&error),
            Some(SparkError::ArithmeticOverflow { .. })
        ));
    }

    #[test]
    fn convert_to_state_matches_merge() {
        let acc = groups(EvalMode::Legacy);
        let values = decimals(10, 2, vec![Some(100), None, Some(300), Some(900)]);
        let filter = BooleanArray::from(vec![true, true, true, false]);
        let state = acc.convert_to_state(&[values], Some(&filter)).unwrap();

        let sums = state[0].as_primitive::<Decimal128Type>();
        let counts = state[1].as_primitive::<Int64Type>();
        assert_eq!(sums.data_type(), &DataType::Decimal128(20, 2));
        assert_eq!(
            sums.iter().collect::<Vec<_>>(),
            [Some(100), None, Some(300), None]
        );
        assert_eq!(
            counts.iter().collect::<Vec<_>>(),
            [Some(1), None, Some(1), None]
        );

        let mut merged = groups(EvalMode::Legacy);
        merged.merge_batch(&state, &[0, 0, 0, 0], 1).unwrap();
        assert_eq!(evaluated(&mut merged), vec![Some(2_000_000)]);
    }
}
