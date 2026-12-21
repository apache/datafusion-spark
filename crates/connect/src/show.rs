// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark's `Dataset.showString`, which `DataFrame.show` prints.

use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::datatypes::DataType;
use datafusion::arrow::util::display::{ArrayFormatter, FormatOptions};
use datafusion::error::Result;

const TIMESTAMP_FORMAT: &str = "%Y-%m-%d %H:%M:%S%.f";

/// `batches` hold up to `num_rows + 1` rows: the extra row says whether to print the footer.
pub fn show_string(
    batches: &[RecordBatch],
    names: &[String],
    num_rows: usize,
    truncate: usize,
    vertical: bool,
) -> Result<String> {
    // Spark prints timestamps in the session time zone, without the zone, and with the fraction
    // of a second only to its last digit that is not zero.
    let options = FormatOptions::default()
        .with_null("NULL")
        .with_timestamp_format(Some(TIMESTAMP_FORMAT))
        .with_timestamp_tz_format(Some(TIMESTAMP_FORMAT));
    let mut rows: Vec<Vec<String>> = vec![];
    for batch in batches {
        let formatters = batch
            .columns()
            .iter()
            .map(|c| ArrayFormatter::try_new(c.as_ref(), &options))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let timestamps: Vec<bool> = batch
            .columns()
            .iter()
            .map(|c| matches!(c.data_type(), DataType::Timestamp(..)))
            .collect();
        for row in 0..batch.num_rows() {
            rows.push(
                formatters
                    .iter()
                    .zip(&timestamps)
                    .map(|(f, &timestamp)| {
                        let mut cell = f.value(row).to_string();
                        if timestamp && cell.contains('.') {
                            cell = cell.trim_end_matches('0').to_string();
                        }
                        truncate_cell(cell, truncate)
                    })
                    .collect(),
            );
        }
    }
    let has_more = rows.len() > num_rows;
    rows.truncate(num_rows);
    let header: Vec<String> = names
        .iter()
        .map(|n| truncate_cell(n.clone(), truncate))
        .collect();

    let mut out = String::new();
    if vertical {
        vertical_table(&mut out, &header, &rows);
    } else {
        horizontal_table(&mut out, &header, &rows, truncate > 0);
    }
    if has_more {
        let unit = if num_rows == 1 { "row" } else { "rows" };
        out.push_str(&format!("only showing top {num_rows} {unit}\n"));
    }
    Ok(out)
}

fn truncate_cell(cell: String, truncate: usize) -> String {
    let len = width(&cell);
    if truncate == 0 || len <= truncate {
        cell
    } else if truncate < 4 {
        cell.chars().take(truncate).collect()
    } else {
        let mut s: String = cell.chars().take(truncate - 3).collect();
        s.push_str("...");
        s
    }
}

fn width(s: &str) -> usize {
    s.chars().count()
}

fn pad(cell: &str, w: usize, left: bool) -> String {
    let fill = " ".repeat(w.saturating_sub(width(cell)));
    if left {
        format!("{fill}{cell}")
    } else {
        format!("{cell}{fill}")
    }
}

fn horizontal_table(
    out: &mut String,
    header: &[String],
    rows: &[Vec<String>],
    pad_left: bool,
) {
    let mut widths: Vec<usize> = header.iter().map(|h| width(h).max(3)).collect();
    for row in rows {
        for (w, cell) in widths.iter_mut().zip(row) {
            *w = (*w).max(width(cell));
        }
    }
    let sep: String = widths.iter().fold(String::from("+"), |mut s, w| {
        s.push_str(&"-".repeat(*w));
        s.push('+');
        s
    });
    let line = |cells: &[String]| {
        let mut s = String::from("|");
        for (cell, w) in cells.iter().zip(&widths) {
            s.push_str(&pad(cell, *w, pad_left));
            s.push('|');
        }
        s
    };
    out.push_str(&sep);
    out.push('\n');
    out.push_str(&line(header));
    out.push('\n');
    out.push_str(&sep);
    out.push('\n');
    for row in rows {
        out.push_str(&line(row));
        out.push('\n');
    }
    out.push_str(&sep);
    out.push('\n');
}

fn vertical_table(out: &mut String, header: &[String], rows: &[Vec<String>]) {
    let name_width = header.iter().map(|h| width(h)).max().unwrap_or(0);
    let value_width = rows.iter().flatten().map(|c| width(c)).max().unwrap_or(0);
    if rows.is_empty() {
        out.push_str("(0 rows)\n");
        return;
    }
    for (i, row) in rows.iter().enumerate() {
        let title = format!("-RECORD {i}");
        let dashes = (name_width + value_width + 3).saturating_sub(width(&title));
        out.push_str(&title);
        out.push_str(&"-".repeat(dashes));
        out.push('\n');
        for (name, cell) in header.iter().zip(row) {
            out.push_str(&format!(
                " {} | {}\n",
                pad(name, name_width, false),
                pad(cell, value_width, false)
            ));
        }
    }
}
