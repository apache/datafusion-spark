// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::compute::DatePart;
use arrow::datatypes::{DataType, FieldRef};
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, internal_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl,
    Signature,
};
use datafusion_macros::user_doc;

use super::date_part_name::{date_part_name, date_signature};
use crate::function::nullability::{SparkNullability, spark_nullability};

const DAY_NAMES: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

/// `day` is 0 for Monday through 6 for Sunday.
fn day_number_to_name(day: i32) -> Option<&'static str> {
    DAY_NAMES.get(day as usize).copied()
}

/// Spark's `DayName` is a null-intolerant `UnaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `dayname` expression (Spark 4.0+).
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#dayname>
#[user_doc(
    doc_section(label = "Time and Date Functions"),
    description = "Returns the three-letter abbreviated English day name (`Mon` to `Sun`) of a date. \
        DataFusion has no built-in `dayname`. \
        Strings are implicitly cast to DATE. A malformed string is an error, even with ANSI mode off \
        where Spark returns NULL. \
        Timestamps are cast to DATE first, so the time of day is ignored. A timestamp with a time zone \
        is converted in its own time zone, not the session time zone that Spark uses. \
        Returns NULL if the input is NULL.",
    syntax_example = "dayname(date)",
    sql_example = r#"```sql
> SELECT dayname('2008-02-20'::DATE);
Wed
> SELECT dayname('2008-02-20');
Wed
> SELECT dayname(arrow_cast('2024-05-20 23:59:59', 'Timestamp(Microsecond, None)'));
Mon
> SELECT dayname(NULL::DATE);
NULL
```"#,
    argument(
        name = "date",
        description = "DATE, TIMESTAMP or string expression. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkDayName {
    signature: Signature,
}

impl Default for SparkDayName {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkDayName {
    pub fn new() -> Self {
        Self {
            signature: date_signature(),
        }
    }
}

impl ScalarUDFImpl for SparkDayName {
    fn name(&self) -> &str {
        "dayname"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(NULLABILITY.return_field(self.name(), DataType::Utf8, args.arg_fields))
    }

    spark_nullability!(NULLABILITY);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [arg] = take_function_args(self.name(), args.args)?;
        date_part_name(arg, DatePart::DayOfWeekMonday0, day_number_to_name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion_common::ScalarValue;

    #[test]
    fn dayname_covers_the_full_date32_range() -> Result<()> {
        // Spark uses LocalDate.ofEpochDay, even outside chrono's date range.
        for (days, expected) in [(i32::MIN, "Tue"), (i32::MAX, "Fri")] {
            let date = ScalarValue::Date32(Some(days));
            let day_name =
                |arg| date_part_name(arg, DatePart::DayOfWeekMonday0, day_number_to_name);
            let array = day_name(ColumnarValue::Array(date.to_array_of_size(1)?))?
                .into_array(1)?;
            let scalar = day_name(ColumnarValue::Scalar(date))?.into_array(1)?;
            let expected =
                ScalarValue::Utf8(Some(expected.to_owned())).to_array_of_size(1)?;
            assert_eq!(scalar.as_ref(), expected.as_ref());
            assert_eq!(array.as_ref(), expected.as_ref());
        }
        Ok(())
    }
}
