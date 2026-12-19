// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow::temporal_conversions::MICROSECONDS;

#[derive(Clone, Copy)]
pub(super) enum TimestampUnit {
    Fixed(i64),
    Days(i32),
    Months(i32),
}

impl TimestampUnit {
    pub(super) fn parse(function: &str, unit: &str) -> Option<Self> {
        Some(match unit.to_uppercase().as_str() {
            "MICROSECOND" => Self::Fixed(1),
            "MILLISECOND" => Self::Fixed(1_000),
            "SECOND" => Self::Fixed(MICROSECONDS),
            "MINUTE" => Self::Fixed(60 * MICROSECONDS),
            "HOUR" => Self::Fixed(3_600 * MICROSECONDS),
            "DAY" => Self::Days(1),
            "DAYOFYEAR" if function == "timestampadd" => Self::Days(1),
            "WEEK" => Self::Days(7),
            "MONTH" => Self::Months(1),
            "QUARTER" => Self::Months(3),
            "YEAR" => Self::Months(12),
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::TimestampUnit;

    #[test]
    fn units_use_unicode_uppercase() {
        // Spark's DataFrame API accepts a unit string without SQL tokenization.
        assert!(matches!(
            TimestampUnit::parse("timestampadd", "mınute"),
            Some(TimestampUnit::Fixed(60_000_000))
        ));
        assert!(matches!(
            TimestampUnit::parse("timestampdiff", "ſecond"),
            Some(TimestampUnit::Fixed(1_000_000))
        ));
    }
}
