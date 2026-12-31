// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::function::float_normalize::normalize_floats;
use crate::function::functions_nested_utils::list_element_field;
use crate::function::nullability::{SparkNullability, spark_nullability};
use crate::function::type_coercion::{
    ArrayNullMode, coerce_array_and_element, force_nullable, wider_type,
};
use arrow::array::{
    Array, AsArray, BooleanArray, BooleanBufferBuilder, GenericListArray, OffsetSizeTrait,
};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::datatypes::{DataType, Field, FieldRef};
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, exec_err};
use datafusion_expr::ReturnFieldArgs;
use datafusion_expr::{
    ColumnarValue, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_functions_nested::array_has::array_has_udf;
use std::sync::Arc;

/// Spark's `ArrayContains` is a null-intolerant `BinaryExpression`. It is also nullable
/// when the array can hold NULL elements.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `array_contains` function.
///
/// Calls DataFusion's `array_has` and then applies Spark's null semantics:
/// - If the result from `array_has` is `true`, return `true`.
/// - If the result is `false` and the input array row contains any null elements,
///   return `null` (because the element might have been the null).
/// - If the result is `false` and the input array row has no null elements,
///   return `false`.
///
/// Spark compares floating point elements with `-0.0 == 0.0` and `NaN == NaN`,
/// while `array_has` compares them by their bits. Both arguments are therefore
/// normalized first, at any depth of list and struct elements.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkArrayContains {
    signature: Signature,
    ansi_mode: bool,
}

impl Default for SparkArrayContains {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkArrayContains {
    pub fn new() -> Self {
        Self::new_with_ansi_mode(false)
    }

    fn new_with_ansi_mode(enable_ansi_mode: bool) -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
            ansi_mode: enable_ansi_mode,
        }
    }
}

impl ScalarUDFImpl for SparkArrayContains {
    fn name(&self) -> &str {
        "array_contains"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        let contains_null = list_element_field(args.arg_fields[0].data_type())
            .is_none_or(|field| field.is_nullable());
        let nullable = NULLABILITY.nullable(args.arg_fields) || contains_null;
        Ok(Arc::new(Field::new(
            self.name(),
            DataType::Boolean,
            nullable,
        )))
    }

    spark_nullability!(NULLABILITY);

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        Some(ScalarUDF::from(Self::new_with_ansi_mode(
            config.execution.enable_ansi_mode,
        )))
    }
    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [array, element] = take_function_args(self.name(), arg_types)?;
        // Spark's `ArrayContains.inputTypes` always calls the non-ANSI
        // `findWiderTypeWithoutStringPromotionForTwo` (so INT and FLOAT compare as FLOAT
        // even with ANSI mode on), while ANSI mode relaxes the struct field type check.
        let mut coerced = coerce_array_and_element(
            self.name(),
            array,
            element,
            |lhs, rhs| wider_type(lhs, rhs, false),
            self.ansi_mode,
            ArrayNullMode::RejectAnyNull,
        )?;
        // `coerce_array_and_element` marks the coerced element field nullable (matching
        // `array_position` and `array_remove`). Preserve non-nullability here when neither
        // the input elements nor Spark's cast rule can introduce NULLs, so
        // `return_field_from_args` matches `#389` and Spark's `ArrayContains.nullable`.
        if let Some(orig_elem) = list_element_field(array)
            && !orig_elem.is_nullable()
        {
            coerced[0] = match coerced[0].clone() {
                DataType::List(field)
                    if !force_nullable(orig_elem.data_type(), field.data_type()) =>
                {
                    DataType::List(Arc::new(field.as_ref().clone().with_nullable(false)))
                }
                DataType::LargeList(field)
                    if !force_nullable(orig_elem.data_type(), field.data_type()) =>
                {
                    DataType::LargeList(Arc::new(
                        field.as_ref().clone().with_nullable(false),
                    ))
                }
                other => other,
            };
        }
        Ok(coerced)
    }
    fn invoke_with_args(&self, mut args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        for arg in &mut args.args {
            *arg = normalize_floats(arg)?;
        }
        let haystack = args.args[0].clone();
        let array_has_result = array_has_udf().invoke_with_args(args)?;

        let result_array = array_has_result.to_array(1)?;
        let patched = apply_spark_null_semantics(result_array.as_boolean(), &haystack)?;
        Ok(ColumnarValue::Array(Arc::new(patched)))
    }
}

/// For each row where `array_has` returned `false`, set the output to null
/// if that row's input array contains any null elements.
fn apply_spark_null_semantics(
    result: &BooleanArray,
    haystack_arg: &ColumnarValue,
) -> Result<BooleanArray> {
    // happy path
    if haystack_arg.data_type() == DataType::Null || !result.has_false() {
        return Ok(result.clone());
    }

    let haystack = haystack_arg.to_array_of_size(result.len())?;

    let row_has_nulls = compute_row_has_nulls(&haystack)?;

    // A row keeps its validity when result is true OR the row has no nulls.
    let keep_mask = result.values() | &!&row_has_nulls;
    let new_validity = match result.nulls() {
        Some(n) => n.inner() & &keep_mask,
        None => keep_mask,
    };

    Ok(BooleanArray::new(
        result.values().clone(),
        Some(NullBuffer::new(new_validity)),
    ))
}

/// Returns a per-row bitmap where bit i is set if row i's list contains any null element.
fn compute_row_has_nulls(haystack: &dyn Array) -> Result<BooleanBuffer> {
    match haystack.data_type() {
        DataType::List(_) => generic_list_row_has_nulls(haystack.as_list::<i32>()),
        DataType::LargeList(_) => generic_list_row_has_nulls(haystack.as_list::<i64>()),
        DataType::FixedSizeList(_, _) => {
            let list = haystack.as_fixed_size_list();
            let buf = match list.values().nulls() {
                Some(nulls) => {
                    let validity = nulls.inner();
                    let vl = list.value_length() as usize;
                    let mut builder = BooleanBufferBuilder::new(list.len());
                    for i in 0..list.len() {
                        builder.append(validity.slice(i * vl, vl).count_set_bits() < vl);
                    }
                    builder.finish()
                }
                None => BooleanBuffer::new_unset(list.len()),
            };
            Ok(mask_with_list_nulls(buf, list.nulls()))
        }
        dt => exec_err!("compute_row_has_nulls: unsupported data type {dt}"),
    }
}

/// Computes per-row null presence for `List` and `LargeList` arrays.
fn generic_list_row_has_nulls<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
) -> Result<BooleanBuffer> {
    let buf = match list.values().nulls() {
        Some(nulls) => {
            let validity = nulls.inner();
            let offsets = list.offsets();
            let mut builder = BooleanBufferBuilder::new(list.len());
            for i in 0..list.len() {
                let s = offsets[i].as_usize();
                let len = offsets[i + 1].as_usize() - s;
                builder.append(validity.slice(s, len).count_set_bits() < len);
            }
            builder.finish()
        }
        None => BooleanBuffer::new_unset(list.len()),
    };
    Ok(mask_with_list_nulls(buf, list.nulls()))
}

/// Rows where the list itself is null should not be marked as "has nulls".
fn mask_with_list_nulls(
    buf: BooleanBuffer,
    list_nulls: Option<&NullBuffer>,
) -> BooleanBuffer {
    match list_nulls {
        Some(n) => &buf & n.inner(),
        None => buf,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{FixedSizeListArray, Float64Array};
    use arrow::datatypes::Fields;
    use datafusion_common::ScalarValue;

    fn return_field_nullable(array_nullable: bool, element_nullable: bool) -> bool {
        let element = Arc::new(Field::new("item", DataType::Int64, element_nullable));
        let arg_fields = [
            Arc::new(Field::new("a", DataType::List(element), array_nullable)),
            Arc::new(Field::new("v", DataType::Int64, false)),
        ];
        SparkArrayContains::new()
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &arg_fields,
                scalar_arguments: &[None, None],
            })
            .unwrap()
            .is_nullable()
    }

    #[test]
    fn return_field_is_nullable_when_the_array_can_hold_nulls() {
        assert!(!return_field_nullable(false, false));
        assert!(return_field_nullable(true, false));
        assert!(return_field_nullable(false, true));
    }

    #[test]
    fn zero_width_fixed_size_list_keeps_its_row() {
        // One valid row of a zero-width list, without a null buffer to infer the length from.
        let field = Arc::new(Field::new("item", DataType::Float64, true));
        let haystack = FixedSizeListArray::try_new_with_length(
            Arc::clone(&field),
            0,
            Arc::new(Float64Array::from(Vec::<f64>::new())),
            None,
            1,
        )
        .unwrap();
        assert_eq!(haystack.len(), 1);

        let result = SparkArrayContains::new()
            .invoke_with_args(ScalarFunctionArgs {
                args: vec![
                    ColumnarValue::Array(Arc::new(haystack)),
                    ColumnarValue::Scalar(ScalarValue::Float64(Some(1.0))),
                ],
                arg_fields: vec![],
                number_rows: 1,
                return_field: Arc::new(Field::new("result", DataType::Boolean, true)),
                config_options: Default::default(),
            })
            .unwrap()
            .to_array(1)
            .unwrap();
        assert_eq!(result.as_boolean(), &BooleanArray::from(vec![Some(false)]));
    }

    #[test]
    fn test_coerce_types_untyped_null_array() {
        let udf = SparkArrayContains::new();
        let err = udf
            .coerce_types(&[DataType::Null, DataType::Int32])
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("[DATATYPE_MISMATCH.NULL_TYPE] Null typed values cannot be used as arguments of `array_contains`. SQLSTATE: 42K09")
        );
    }

    #[test]
    fn test_coerce_types_untyped_null_element() {
        let udf = SparkArrayContains::new();
        let err = udf
            .coerce_types(&[
                DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
                DataType::Null,
            ])
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("[DATATYPE_MISMATCH.NULL_TYPE] Null typed values cannot be used as arguments of `array_contains`. SQLSTATE: 42K09")
        );
    }

    #[test]
    fn test_coerce_types_both_untyped_null() {
        let udf = SparkArrayContains::new();
        let err = udf
            .coerce_types(&[DataType::Null, DataType::Null])
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("[DATATYPE_MISMATCH.NULL_TYPE] Null typed values cannot be used as arguments of `array_contains`. SQLSTATE: 42K09")
        );
    }

    #[test]
    fn test_coerce_types_same_type() {
        let udf = SparkArrayContains::new();
        let array_type =
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
        let coerced = udf
            .coerce_types(&[array_type.clone(), DataType::Int32])
            .unwrap();
        assert_eq!(coerced, vec![array_type, DataType::Int32]);
    }

    #[test]
    fn test_coerce_types_decimal_widening() {
        let udf = SparkArrayContains::new();
        let array_type =
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
        let coerced = udf
            .coerce_types(&[array_type, DataType::Decimal128(2, 1)])
            .unwrap();
        let expected_common = DataType::Decimal128(11, 1);
        let expected_array =
            DataType::List(Arc::new(Field::new("item", expected_common.clone(), true)));
        assert_eq!(coerced, vec![expected_array, expected_common]);
    }

    #[test]
    fn test_coerce_types_nested_decimal_widening() {
        let udf = SparkArrayContains::new();
        let inner_array =
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true)));
        let outer_array = DataType::List(Arc::new(Field::new("item", inner_array, true)));
        let search_element = DataType::List(Arc::new(Field::new(
            "item",
            DataType::Decimal128(2, 1),
            true,
        )));
        let coerced = udf.coerce_types(&[outer_array, search_element]).unwrap();
        let expected_inner = DataType::List(Arc::new(Field::new(
            "item",
            DataType::Decimal128(21, 1),
            true,
        )));
        let expected_outer =
            DataType::List(Arc::new(Field::new("item", expected_inner.clone(), true)));
        assert_eq!(coerced, vec![expected_outer, expected_inner]);
    }

    #[test]
    fn test_coerce_types_widening() {
        let udf = SparkArrayContains::new();
        let array_type =
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
        let expected_array_type =
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true)));
        let coerced = udf.coerce_types(&[array_type, DataType::Int64]).unwrap();
        assert_eq!(coerced, vec![expected_array_type, DataType::Int64]);
    }

    #[test]
    fn test_coerce_types_type_mismatch() {
        let udf = SparkArrayContains::new();
        let array_type =
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
        let err = udf.coerce_types(&[array_type, DataType::Utf8]).unwrap_err();
        assert!(
            err.to_string()
                .contains("[DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES]")
        );
    }

    #[test]
    fn test_coerce_types_unexpected_input_type() {
        let udf = SparkArrayContains::new();
        let err = udf
            .coerce_types(&[DataType::Int32, DataType::Int32])
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE]")
        );
    }

    #[test]
    fn test_coerce_types_invalid_ordering_type() {
        let udf = SparkArrayContains::new();
        let map_entries = DataType::Struct(Fields::from(vec![
            Field::new("key", DataType::Int32, false),
            Field::new("value", DataType::Int32, true),
        ]));
        let map_type =
            DataType::Map(Arc::new(Field::new("entries", map_entries, false)), false);
        let array_type =
            DataType::List(Arc::new(Field::new("item", map_type.clone(), true)));
        let err = udf.coerce_types(&[array_type, map_type]).unwrap_err();
        assert!(
            err.to_string()
                .contains("[DATATYPE_MISMATCH.INVALID_ORDERING_TYPE]")
        );
    }

    #[test]
    fn test_coerce_types_null_element_list_widening() {
        let udf = SparkArrayContains::new();
        let null_array_type =
            DataType::List(Arc::new(Field::new("item", DataType::Null, true)));
        let expected_array_type =
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
        let coerced = udf
            .coerce_types(&[null_array_type, DataType::Int32])
            .unwrap();
        assert_eq!(coerced, vec![expected_array_type, DataType::Int32]);
    }

    #[test]
    fn test_coerce_types_struct_field_widening_legacy_vs_ansi() {
        let struct_type = |dt: DataType| {
            DataType::Struct(Fields::from(vec![Field::new("a", dt, true)]))
        };
        let array_type = DataType::List(Arc::new(Field::new(
            "item",
            struct_type(DataType::Int32),
            true,
        )));

        let legacy_udf = SparkArrayContains::new();
        let err = legacy_udf
            .coerce_types(&[array_type.clone(), struct_type(DataType::Int64)])
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("[DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES]"),
            "{err}"
        );

        let mut config = ConfigOptions::default();
        config.execution.enable_ansi_mode = true;
        let ansi_udf = legacy_udf.with_updated_config(&config).unwrap();

        let expected_struct = struct_type(DataType::Int64);
        let expected_array =
            DataType::List(Arc::new(Field::new("item", expected_struct.clone(), true)));
        assert_eq!(
            ansi_udf
                .coerce_types(&[array_type.clone(), struct_type(DataType::Int64)])
                .unwrap(),
            vec![expected_array, expected_struct]
        );

        let expected_dec_struct = struct_type(DataType::Decimal128(11, 1));
        let expected_dec_array = DataType::List(Arc::new(Field::new(
            "item",
            expected_dec_struct.clone(),
            true,
        )));
        assert_eq!(
            ansi_udf
                .coerce_types(&[array_type, struct_type(DataType::Decimal128(2, 1))])
                .unwrap(),
            vec![expected_dec_array, expected_dec_struct]
        );
    }

    #[test]
    fn test_coerce_types_int_float_widens_to_float_in_ansi_mode() {
        let mut config = ConfigOptions::default();
        config.execution.enable_ansi_mode = true;
        let ansi_udf = SparkArrayContains::new()
            .with_updated_config(&config)
            .unwrap();

        // Spark's ArrayContains always uses non-ANSI findWiderTypeWithoutStringPromotionForTwo,
        // so INT and FLOAT widen to FLOAT even when ANSI mode is enabled.
        let int_list =
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
        let float_list =
            DataType::List(Arc::new(Field::new("item", DataType::Float32, true)));
        let expected_float_list = float_list.clone();

        assert_eq!(
            ansi_udf
                .coerce_types(&[int_list, DataType::Float32])
                .unwrap(),
            vec![expected_float_list.clone(), DataType::Float32]
        );
        assert_eq!(
            ansi_udf
                .coerce_types(&[float_list, DataType::Int32])
                .unwrap(),
            vec![expected_float_list, DataType::Float32]
        );
    }

    #[test]
    fn test_coerce_types_preserves_element_nullability_for_return_field() {
        let udf = SparkArrayContains::new();
        let return_nullable = |array_dt: DataType,
                               array_nullable: bool,
                               elem_dt: DataType,
                               elem_nullable: bool| {
            let coerced = udf.coerce_types(&[array_dt, elem_dt]).unwrap();
            let arg_fields = [
                Arc::new(Field::new("a", coerced[0].clone(), array_nullable)),
                Arc::new(Field::new("v", coerced[1].clone(), elem_nullable)),
            ];
            udf.return_field_from_args(ReturnFieldArgs {
                arg_fields: &arg_fields,
                scalar_arguments: &[None, None],
            })
            .unwrap()
            .is_nullable()
        };

        let non_null_int_list =
            DataType::List(Arc::new(Field::new("item", DataType::Int32, false)));
        let nullable_int_list =
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
        let non_null_int_large_list =
            DataType::LargeList(Arc::new(Field::new("item", DataType::Int32, false)));
        let non_null_int_fsl = DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Int32, false)),
            2,
        );
        let non_null_date_list =
            DataType::List(Arc::new(Field::new("item", DataType::Date32, false)));
        let ts_ntz = DataType::Timestamp(arrow::datatypes::TimeUnit::Microsecond, None);

        // Non-nullable array, elements, and search element stay non-nullable (same type,
        // widened, LargeList, FixedSizeList).
        assert!(!return_nullable(
            non_null_int_list.clone(),
            false,
            DataType::Int32,
            false
        ));
        assert!(!return_nullable(
            non_null_int_list.clone(),
            false,
            DataType::Int64,
            false
        ));
        assert!(!return_nullable(
            non_null_int_large_list,
            false,
            DataType::Int32,
            false
        ));
        assert!(!return_nullable(
            non_null_int_fsl,
            false,
            DataType::Int32,
            false
        ));

        // Nullable array elements, nullable search element, nullable array column, or a
        // cast that Spark marks forceNullable (DATE -> TIMESTAMP_NTZ) produce nullable output.
        assert!(return_nullable(
            nullable_int_list,
            false,
            DataType::Int32,
            false
        ));
        assert!(return_nullable(
            non_null_int_list.clone(),
            false,
            DataType::Int32,
            true
        ));
        assert!(return_nullable(
            non_null_int_list,
            true,
            DataType::Int32,
            false
        ));
        assert!(return_nullable(non_null_date_list, false, ts_ntz, false));
    }

    #[test]
    fn test_coerce_types_wrong_arity() {
        let udf = SparkArrayContains::new();
        assert!(udf.coerce_types(&[DataType::Int32]).is_err());
        assert!(
            udf.coerce_types(&[DataType::Int32, DataType::Int32, DataType::Int32])
                .is_err()
        );
    }
}
