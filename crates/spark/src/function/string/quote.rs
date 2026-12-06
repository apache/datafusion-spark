// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::array::{ArrayRef, GenericStringBuilder, OffsetSizeTrait};
use arrow::datatypes::{DataType, TimeUnit};
use datafusion_common::cast::{as_generic_string_array, as_string_view_array};
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::{offset_span_len, take_function_args};
use datafusion_common::{Result, exec_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

use crate::function::conversion::cast::{SparkCastOptions, spark_cast};
use crate::{EvalMode, SparkTimeZone};

use std::fmt::Write;
use std::sync::Arc;

/// Spark-compatible `quote` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#quote>
#[user_doc(
    doc_section(label = "String Functions"),
    description = "Returns `str` wrapped in single quotes, with each single quote inside it escaped with a backslash. \
        No other characters are escaped. DataFusion has no built-in equivalent. \
        Values of other types are cast to a string first. A timestamp is written as \
        `yyyy-MM-dd HH:mm:ss[.fraction]` in the session time zone (`datafusion.execution.time_zone`, \
        UTC when unset), with trailing zeros of the fraction dropped; a timestamp without a time zone \
        is written as it is. Millisecond and nanosecond timestamps are cast to microseconds first, \
        and nanosecond inputs drop digits below a microsecond. NULL returns NULL.",
    syntax_example = "quote(str)",
    sql_example = r#"```sql
> SELECT quote('Spark');
'Spark'
> SELECT quote('it''s');
'it\'s'
> SELECT quote(CAST('2024-01-15T12:30:45.120' AS TIMESTAMP));
'2024-01-15 12:30:45.12'
> SELECT quote(NULL);
NULL
```"#,
    argument(
        name = "str",
        description = "Expression to quote. Non-string values are cast to a string; timestamps use Spark's space-separated format in the session time zone. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkQuote {
    signature: Signature,
}

impl Default for SparkQuote {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkQuote {
    pub fn new() -> Self {
        Self {
            // Timestamp formatting depends on `datafusion.execution.time_zone`.
            signature: Signature::user_defined(Volatility::Stable),
        }
    }
}

impl ScalarUDFImpl for SparkQuote {
    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn name(&self) -> &str {
        "quote"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [mut arg] = take_function_args(self.name(), arg_types)?;
        while let DataType::Dictionary(_, value) = arg {
            arg = value;
        }
        let target = match arg {
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => arg.clone(),
            // Kept as a timestamp, so that `invoke_with_args` casts it with
            // Spark's CAST rather than Arrow's. Spark's timestamps are
            // microseconds, the only unit `spark_cast` takes.
            DataType::Timestamp(_, tz) => {
                DataType::Timestamp(TimeUnit::Microsecond, tz.clone())
            }
            _ => DataType::Utf8,
        };
        Ok(vec![target])
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        match &arg_types[0] {
            DataType::LargeUtf8 => Ok(DataType::LargeUtf8),
            _ => Ok(DataType::Utf8),
        }
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [arg] = take_function_args(self.name(), args.args)?;
        let arg = match arg.data_type() {
            DataType::Timestamp(_, _) => {
                cast_timestamp_to_string(arg, &args.config_options)?
            }
            _ => arg,
        };
        make_scalar_function(spark_quote_inner, vec![])(&[arg])
    }
}

/// Spark's `Quote` takes a STRING, so the analyzer casts a timestamp with Spark's
/// CAST, which writes `yyyy-MM-dd HH:mm:ss[.fraction]` and drops trailing zeros
/// of the fraction. A TIMESTAMP is written in the session time zone
/// (`datafusion.execution.time_zone`, UTC when unset), as `spark_cast` does.
fn cast_timestamp_to_string(
    arg: ColumnarValue,
    config: &ConfigOptions,
) -> Result<ColumnarValue> {
    let timezone = config
        .execution
        .time_zone
        .as_ref()
        .map_or("UTC", |tz| tz.as_str());
    let options = SparkCastOptions::new(EvalMode::from_config(config));
    let options = match SparkTimeZone::parse(timezone) {
        Ok(timezone) => options.with_timezone(timezone),
        Err(e) => options.without_timezone_because(e.to_string()),
    };
    spark_cast(arg, &DataType::Utf8, &options)
}

fn spark_quote_inner(arg: &[ArrayRef]) -> Result<ArrayRef> {
    let [array] = take_function_args("quote", arg)?;
    match &array.data_type() {
        DataType::Utf8 => quote_array::<i32>(array),
        DataType::LargeUtf8 => quote_array::<i64>(array),
        DataType::Utf8View => quote_view(array),
        other => {
            exec_err!("unsupported data type {other:?} for function `quote`")
        }
    }
}

fn quote_array<T: OffsetSizeTrait>(array: &ArrayRef) -> Result<ArrayRef> {
    let str_array = as_generic_string_array::<T>(array)?;
    let data_len = offset_span_len(str_array.offsets());
    Ok(quote_impl::<T, _>(str_array.iter(), data_len))
}

fn quote_view(str_view: &ArrayRef) -> Result<ArrayRef> {
    let str_array = as_string_view_array(str_view)?;
    // `total_bytes_len` walks the (sliced) views and counts inlined values,
    // unlike the buffer capacities reported by `get_buffer_memory_size`.
    Ok(quote_impl::<i32, _>(
        str_array.iter(),
        str_array.total_bytes_len(),
    ))
}

const QUOTE_CHAR: char = '\'';
/// A literal quote in the input is emitted as this two-character escape.
const ESCAPED_QUOTE: &str = "\\'";

/// Quotes every value, writing directly into the output buffer.
///
/// `data_capacity` is a hint for the total input byte length; the output adds two
/// surrounding quotes per row plus one byte per escaped quote.
fn quote_impl<'a, O: OffsetSizeTrait, I: Iterator<Item = Option<&'a str>>>(
    input: I,
    data_capacity: usize,
) -> ArrayRef {
    let len = input.size_hint().0;
    let mut builder =
        GenericStringBuilder::<O>::with_capacity(len, data_capacity + 2 * len);
    for value in input {
        match value {
            Some(value) => append_quoted(&mut builder, value),
            None => builder.append_null(),
        }
    }
    Arc::new(builder.finish())
}

/// Appends `s` wrapped in single quotes, with any embedded quote backslash-escaped.
///
/// Writes straight into the builder's buffer — finalized by the trailing
/// `append_value("")` — so no intermediate `String` is allocated per row, and
/// copies the runs between quotes rather than one character at a time.
fn append_quoted<O: OffsetSizeTrait>(builder: &mut GenericStringBuilder<O>, s: &str) {
    // `write_str` on a `GenericStringBuilder` is infallible.
    let mut runs = s.split(QUOTE_CHAR);
    builder.write_char(QUOTE_CHAR).unwrap();
    // `split` always yields at least one run.
    builder.write_str(runs.next().unwrap_or_default()).unwrap();
    for run in runs {
        builder.write_str(ESCAPED_QUOTE).unwrap();
        builder.write_str(run).unwrap();
    }
    builder.write_char(QUOTE_CHAR).unwrap();
    builder.append_value("");
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{LargeStringArray, StringArray, StringViewArray};

    fn quote(array: ArrayRef) -> ArrayRef {
        spark_quote_inner(&[array]).unwrap()
    }

    fn as_strings(array: &ArrayRef) -> Vec<Option<&str>> {
        as_generic_string_array::<i32>(array)
            .unwrap()
            .iter()
            .collect()
    }

    #[test]
    fn quote_preserves_the_offset_width() {
        let utf8 = quote(Arc::new(StringArray::from(vec!["it's"])) as ArrayRef);
        assert_eq!(utf8.data_type(), &DataType::Utf8);
        assert_eq!(as_strings(&utf8), vec![Some("'it\\'s'")]);

        let large = quote(Arc::new(LargeStringArray::from(vec!["it's"])) as ArrayRef);
        assert_eq!(large.data_type(), &DataType::LargeUtf8);
        let large = as_generic_string_array::<i64>(&large).unwrap();
        assert_eq!(large.value(0), "'it\\'s'");

        // A view input has no offsets to preserve, so it narrows to `Utf8`.
        let view = quote(Arc::new(StringViewArray::from(vec!["it's"])) as ArrayRef);
        assert_eq!(view.data_type(), &DataType::Utf8);
        assert_eq!(as_strings(&view), vec![Some("'it\\'s'")]);
    }

    /// Slicing keeps the whole value buffer, so the capacity hint has to be
    /// measured through the offsets rather than through `value_data()`.
    #[test]
    fn quote_sliced_array() {
        let array = Arc::new(StringArray::from(vec![
            Some("a very long leading value that inflates value_data"),
            Some("it's"),
            None,
            Some(""),
        ])) as ArrayRef;

        let result = quote(array.slice(1, 3));
        assert_eq!(
            as_strings(&result),
            vec![Some("'it\\'s'"), None, Some("''")]
        );
    }

    #[test]
    fn quote_sliced_view_array() {
        let array = Arc::new(StringViewArray::from(vec![
            // Longer than 12 bytes, so this one lives in a data buffer.
            Some("a very long leading value that inflates value_data"),
            Some("it's"),
            None,
        ])) as ArrayRef;

        let result = quote(array.slice(1, 2));
        assert_eq!(as_strings(&result), vec![Some("'it\\'s'"), None]);
    }

    #[test]
    fn quote_empty_array() {
        let empty = quote(Arc::new(StringArray::from(Vec::<&str>::new())) as ArrayRef);
        assert_eq!(empty.len(), 0);

        let empty_view =
            quote(Arc::new(StringViewArray::from(Vec::<&str>::new())) as ArrayRef);
        assert_eq!(empty_view.len(), 0);
    }

    #[test]
    fn quote_is_stable_for_session_time_zone() {
        let udf = SparkQuote::new();
        assert_eq!(udf.signature().volatility, Volatility::Stable);
    }

    #[test]
    fn quote_coerces_dictionary_inputs_by_value_type() {
        let udf = SparkQuote::new();
        let dict = |value: DataType| {
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(value))
        };

        // Dictionary-encoded timestamps stay timestamps in microseconds so
        // `invoke_with_args` formats them with `spark_cast` rather than Arrow.
        let zoned_ts = DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
        assert_eq!(
            udf.coerce_types(&[dict(zoned_ts.clone())]).unwrap(),
            vec![zoned_ts]
        );
        let nested_ns = DataType::Dictionary(
            Box::new(DataType::Int8),
            Box::new(dict(DataType::Timestamp(TimeUnit::Nanosecond, None))),
        );
        assert_eq!(
            udf.coerce_types(&[nested_ns]).unwrap(),
            vec![DataType::Timestamp(TimeUnit::Microsecond, None)]
        );

        // Dictionary-encoded strings preserve their string layout (e.g. LargeUtf8
        // keeps 64-bit offsets).
        for string_type in [DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View] {
            assert_eq!(
                udf.coerce_types(&[dict(string_type.clone())]).unwrap(),
                vec![string_type]
            );
        }
    }

    #[test]
    fn quote_unsupported_session_timezone_only_affects_zoned_timestamps() {
        use arrow::datatypes::Field;
        use datafusion_common::ScalarValue;

        // DataFusion accepts IANA aliases that Spark/JDK rejects (such as `ROC`),
        // so an unsupported session time zone must not break TIMESTAMP_NTZ while
        // still failing on a zoned TIMESTAMP.
        let mut config = ConfigOptions::default();
        config.execution.time_zone = Some("ROC".parse().unwrap());
        let config = Arc::new(config);
        let udf = SparkQuote::new();

        let invoke = |scalar: ScalarValue| {
            let arg_field = Arc::new(Field::new("ts", scalar.data_type(), true));
            udf.invoke_with_args(ScalarFunctionArgs {
                args: vec![ColumnarValue::Scalar(scalar)],
                arg_fields: vec![arg_field],
                number_rows: 1,
                return_field: Arc::new(Field::new("quote", DataType::Utf8, true)),
                config_options: Arc::clone(&config),
            })
        };

        // 2024-01-15 12:30:45.120000 local time (TIMESTAMP_NTZ)
        let ntz = ScalarValue::TimestampMicrosecond(Some(1_705_321_845_120_000), None);
        let ColumnarValue::Scalar(result) = invoke(ntz).unwrap() else {
            panic!("expected a scalar result");
        };
        assert_eq!(
            result,
            ScalarValue::Utf8(Some("'2024-01-15 12:30:45.12'".to_string()))
        );

        let zoned = ScalarValue::TimestampMicrosecond(Some(0), Some("UTC".into()));
        let error = invoke(zoned).unwrap_err().to_string();
        assert!(error.contains("requires a session time zone"), "{error}");
        assert!(error.contains("Unknown timezone 'ROC'"), "{error}");
    }
}
