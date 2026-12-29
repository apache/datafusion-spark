// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::json::jackson::{Generator, Malformed, Parser, Token};
use crate::function::nullability::{SparkNullability, spark_nullability};
use arrow::array::{Array, ArrayRef, AsArray, StringArray, StringBuilder};
use arrow::datatypes::DataType;
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, ScalarValue, exec_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_macros::user_doc;
use std::sync::Arc;

const NULLABILITY: SparkNullability = SparkNullability::null_intolerant_always_nullable();

/// Spark-compatible `get_json_object` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#get_json_object>
#[user_doc(
    doc_section(label = "JSON Functions"),
    description = "Returns the value at a path in a JSON string, as a string. A JSON string is \
        returned without quotes, unless the path has a wildcard, and any other value as JSON \
        text without whitespace, with floating point numbers printed as Spark prints a DOUBLE. \
        The path starts with `$`, followed by any number of `.name` or `['name']` for a field \
        of an object, `[n]` for an element of an array, counted from 0, and `[*]` for all the \
        elements of an array. A path with one `[*]` that matches one value returns that value, \
        and otherwise an array of the matches. `[*][*]` flattens nested arrays. `.*` is accepted \
        but matches nothing. Returns NULL if either argument is NULL, the path is not valid or \
        matches nothing, the value of a field is null, or the JSON is malformed. Like Spark, \
        accepts strings in single quotes and unescaped control characters in strings, ignores \
        anything after the outermost value, and rejects JSON nested deeper than 1000 levels and \
        numbers of more than 1000 digits, or 1001 for some floating point numbers. An array index that does not fit in a BIGINT is an \
        error. Known difference from Spark: in long JSON, Spark can \
        accept other floating point numbers of 1001 digits too, depending on where they are.",
    syntax_example = "get_json_object(json_txt, path)",
    sql_example = r#"```sql
> SELECT get_json_object('{"a":"b"}', '$.a');
b
> SELECT get_json_object('[{"a":"b"},{"a":"c"}]', '$[0].a');
b
> SELECT get_json_object('[{"a":"b"},{"a":"c"}]', '$[*].a');
["b","c"]
```"#,
    argument(name = "json_txt", description = "String expression containing JSON."),
    argument(name = "path", description = "String expression containing the path.")
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct GetJsonObject {
    input_types: SparkInputTypes,
}

impl Default for GetJsonObject {
    fn default() -> Self {
        Self::new()
    }
}

impl GetJsonObject {
    pub fn new() -> Self {
        Self {
            input_types: SparkInputTypes::check_only(
                vec![SparkInputType::String, SparkInputType::String],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for GetJsonObject {
    fn name(&self) -> &str {
        "get_json_object"
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        self.input_types.coerce(self.name(), arg_types)
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Utf8)
    }

    spark_nullability!(NULLABILITY, return_type);

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [json, path] = take_function_args(self.name(), &args.args)?;
        let ColumnarValue::Scalar(path) = path else {
            let json = json.to_array(args.number_rows)?;
            let path = path.to_array(args.number_rows)?;
            let mut paths = strings(&path)?;
            return Ok(ColumnarValue::Array(get_json_objects(&json, |json| {
                let path = paths.next().flatten();
                match (json, path) {
                    (Some(json), Some(path)) => {
                        Ok(Path::parse(path)?.and_then(|p| p.get(json)))
                    }
                    _ => Ok(None),
                }
            })?));
        };

        let path = path.to_array()?;
        let path = strings(&path)?.next().flatten();
        // Spark does not parse the path until there is JSON to apply it to, so an index that is
        // out of range is only an error then.
        let mut parsed: Option<Option<Path>> = None;
        let get = |json: Option<&str>| {
            let (Some(json), Some(path)) = (json, path) else {
                return Ok(None);
            };
            let path = match &mut parsed {
                Some(path) => path,
                None => parsed.insert(Path::parse(path)?),
            };
            Ok(path.as_ref().and_then(|p| p.get(json)))
        };
        match json {
            ColumnarValue::Array(json) => {
                Ok(ColumnarValue::Array(get_json_objects(json, get)?))
            }
            ColumnarValue::Scalar(json) => {
                let result = get_json_objects(&json.to_array()?, get)?;
                Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                    &result, 0,
                )?))
            }
        }
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

fn get_json_objects(
    json: &ArrayRef,
    mut get: impl FnMut(Option<&str>) -> Result<Option<String>>,
) -> Result<ArrayRef> {
    let mut result = StringBuilder::with_capacity(json.len(), 0);
    for json in strings(json)? {
        result.append_option(get(json)?);
    }
    Ok(Arc::new(result.finish()) as Arc<StringArray>)
}

fn strings(array: &ArrayRef) -> Result<Box<dyn Iterator<Item = Option<&str>> + '_>> {
    Ok(match array.data_type() {
        DataType::Utf8 => Box::new(array.as_string::<i32>().iter()),
        DataType::LargeUtf8 => Box::new(array.as_string::<i64>().iter()),
        DataType::Utf8View => Box::new(array.as_string_view().iter()),
        DataType::Null => Box::new(std::iter::repeat_n(None, array.len())),
        other => return exec_err!("get_json_object expects a string, got {other}"),
    })
}

/// One step of a path.
#[derive(Debug, Clone, PartialEq)]
enum Step {
    /// `.name` or `['name']`
    Field(String),
    /// `.*` or `['*']`, which Spark parses but never matches.
    AnyField,
    /// `[n]`
    Element(i64),
    /// `[*]`
    AnyElement,
}

/// How a value is written, as Spark's `WriteStyle`.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Style {
    /// Strings have no quotes.
    Raw,
    /// Strings have quotes.
    Quoted,
    /// The elements of an array are written in place of the array.
    Flatten,
}

#[derive(Debug, Clone, PartialEq)]
struct Path(Vec<Step>);

/// What `\s` matches in Java.
fn skip_whitespace(text: &str) -> &str {
    text.trim_start_matches([' ', '\t', '\n', '\u{b}', '\u{c}', '\r'])
}

impl Path {
    /// Parses a path as Spark's `JsonPathParser` does, and returns `None` if it is not valid.
    ///
    /// That is a Scala `RegexParsers`, which skips whitespace before a string or a regular
    /// expression, but not before a character. So `$[ 0]` is valid and `$[0 ]` is not.
    fn parse(path: &str) -> Result<Option<Self>> {
        let Some(mut rest) = path.strip_prefix('$') else {
            return Ok(None);
        };
        let mut steps = vec![];
        loop {
            let trimmed = skip_whitespace(rest);
            if trimmed.is_empty() {
                return Ok(Some(Self(steps)));
            }
            if let Some(tail) = trimmed
                .strip_prefix(".*")
                .or_else(|| trimmed.strip_prefix("['*']"))
            {
                steps.push(Step::AnyField);
                rest = tail;
            } else if let Some(tail) = rest.strip_prefix('.') {
                let tail = skip_whitespace(tail);
                let (name, tail) =
                    tail.split_at(tail.find(['.', '[']).unwrap_or(tail.len()));
                if name.is_empty() {
                    return Ok(None);
                }
                steps.push(Step::Field(name.to_string()));
                rest = tail;
            } else if let Some(tail) = trimmed.strip_prefix("['") {
                let tail = skip_whitespace(tail);
                match tail.split_once('\'') {
                    Some((name, tail)) if !name.is_empty() && tail.starts_with(']') => {
                        steps.push(Step::Field(name.to_string()));
                        rest = &tail[1..];
                    }
                    _ => return Ok(None),
                }
            } else if let Some(tail) = rest.strip_prefix("[*]") {
                steps.push(Step::AnyElement);
                rest = tail;
            } else if let Some(tail) = rest.strip_prefix('[') {
                let tail = skip_whitespace(tail);
                let digits = tail
                    .find(|c: char| !c.is_ascii_digit())
                    .unwrap_or(tail.len());
                let (index, tail) = tail.split_at(digits);
                if index.is_empty() {
                    return Ok(None);
                }
                // Spark converts the index before it reads on.
                let Ok(index) = index.parse() else {
                    return exec_err!(
                        "The index {index} in the path '{path}' of get_json_object is out of range \
                         for a BIGINT"
                    );
                };
                let Some(tail) = tail.strip_prefix(']') else {
                    return Ok(None);
                };
                steps.push(Step::Element(index));
                rest = tail;
            } else {
                return Ok(None);
            }
        }
    }

    /// The value at this path, or `None` if there is none or the JSON is malformed.
    fn get(&self, json: &str) -> Option<String> {
        let mut parser = Parser::new(json);
        let mut generator = Generator::utf8();
        parser.next().ok()?;
        evaluate(&mut parser, &mut generator, Style::Raw, &self.0)
            .ok()?
            .then(|| generator.finish())
    }
}

/// Writes the values at `path`, from the parser's current token, and returns whether there were
/// any. This is Spark's `GetJsonObjectEvaluator.evaluatePath`, case by case, because its results
/// depend on details such as an array that is written although nothing in it matched.
fn evaluate(
    p: &mut Parser,
    g: &mut Generator,
    style: Style,
    path: &[Step],
) -> Result<bool, Malformed> {
    let Some((step, rest)) = path.split_first() else {
        return match p.token() {
            Some(Token::String(text)) if style == Style::Raw => {
                g.write_raw(&text.decode()?);
                Ok(true)
            }
            Some(Token::StartArray) if style == Style::Flatten => {
                let mut found = false;
                while p.next()? != Token::EndArray {
                    found |= evaluate(p, g, style, path)?;
                }
                Ok(found)
            }
            _ => {
                g.copy(p)?;
                Ok(true)
            }
        };
    };
    match (p.token(), step) {
        (Some(Token::StartObject), Step::Field(name)) => {
            let mut found = false;
            while p.next()? != Token::EndObject {
                match p.token() {
                    // The first field of this name that has a match is the one that counts.
                    Some(Token::Field(field)) if !found && field.is(name) => {
                        found = p.next()? != Token::Null && evaluate(p, g, style, rest)?;
                    }
                    _ => p.skip_children()?,
                }
            }
            Ok(found)
        }
        (Some(Token::StartArray), Step::AnyElement) => {
            if let Some((Step::AnyElement, rest)) = rest.split_first() {
                // Hive's `[*][*]` does not keep the structure.
                return write_elements(p, g, Style::Flatten, rest).map(|n| n > 0);
            }
            let style = match style {
                Style::Raw => Style::Quoted,
                Style::Flatten => Style::Flatten,
                Style::Quoted => {
                    return write_elements(p, g, Style::Quoted, rest).map(|n| n > 0);
                }
            };
            // As in Hive, a single match has no array around it.
            let mut elements = Generator::text();
            let found = write_elements(p, &mut elements, style, rest)?;
            let elements = elements.finish();
            match found {
                0 => {}
                1 => g.write_raw_value(&elements[1..elements.len() - 1]),
                _ => g.write_raw_value(&elements),
            }
            Ok(found > 0)
        }
        (Some(Token::StartArray), Step::Element(index)) => {
            let style = match rest.first() {
                Some(Step::AnyElement) => Style::Quoted,
                _ => style,
            };
            let mut found = false;
            let mut position = 0;
            while p.next()? != Token::EndArray {
                if position == *index {
                    found = evaluate(p, g, style, rest)?;
                } else {
                    p.skip_children()?;
                }
                position += 1;
            }
            Ok(found)
        }
        _ => {
            p.skip_children()?;
            Ok(false)
        }
    }
}

/// Writes an array of the values at `path` in each element of the current array, and returns how
/// many elements had any.
fn write_elements(
    p: &mut Parser,
    g: &mut Generator,
    style: Style,
    path: &[Step],
) -> Result<usize, Malformed> {
    let mut found = 0;
    g.start_array();
    while p.next()? != Token::EndArray {
        found += usize::from(evaluate(p, g, style, path)?);
    }
    g.end_array();
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn get(json: &str, path: &str) -> Result<Option<String>> {
        Ok(Path::parse(path)?.and_then(|path| path.get(json)))
    }

    /// The answers of Spark 4.2.0: the JSON, the path and the result. These are here and not in
    /// `get_json_object.slt` because many have a backslash or a control character, and the
    /// PySpark runner cannot check a literal with a backslash.
    #[rustfmt::skip]
    const SPARK: &[(&str, &str, Option<&str>)] = &[
        (r#"{"a":-0}"#, "$.a", Some("0")),
        (r#"{"a":-0.0}"#, "$.a", Some("-0.0")),
        (r#"{"a":1.50}"#, "$.a", Some("1.5")),
        (r#"{"a":1e10}"#, "$.a", Some("1.0E10")),
        (r#"{"a":0.0001}"#, "$.a", Some("1.0E-4")),
        (r#"{"a":1e999}"#, "$.a", Some(r#""Infinity""#)),
        (r#"{"a":-1e999}"#, "$", Some(r#"{"a":"-Infinity"}"#)),
        (r#"{"a":123456789012345678901234567890}"#, "$.a", Some("123456789012345678901234567890")),
        (r#"{"a":1E5}"#, "$", Some(r#"{"a":100000.0}"#)),
        ("1 x", "$", Some("1")),
        ("1x", "$", None),
        ("1,", "$", None),
        (r#""a"x"#, "$", Some("a")),
        ("truex", "$", None),
        ("true x", "$", Some("true")),
        ("true,", "$", Some("true")),
        ("null", "$", Some("null")),
        ("", "$", None),
        ("  ", "$", None),
        ("[null]", "$[0]", Some("null")),
        (r#"{"a":null}"#, "$.a", None),
        (r#"{"a":null}"#, "$", Some(r#"{"a":null}"#)),
        (r#"{"a":1} garbage"#, "$.a", Some("1")),
        (r#"{"a":1,"b":}"#, "$.a", None),
        (r#"{"a":1 x"#, "$.a", None),
        (r#"{"a":1,}"#, "$.a", None),
        ("[1,]", "$[0]", None),
        (r#"{"a":01}"#, "$.a", None),
        (r#"{"a":1.}"#, "$.a", None),
        (r#"{"a":.5}"#, "$.a", None),
        (r#"{"a":NaN}"#, "$.a", None),
        ("{a:1}", "$.a", None),
        (r#"{'a':'it\'s'}"#, "$.a", Some("it's")),
        ("{'a':'b'}", "$", Some(r#"{"a":"b"}"#)),
        ("{\"a\":\"t\tb\"}", "$.a", Some("t\tb")),
        ("{\"a\":\"t\tb\"}", "$", Some(r#"{"a":"t\tb"}"#)),
        ("{\"a\":\"\u{1}\u{1f}\u{7f}/é😀\"}", "$", Some("{\"a\":\"\\u0001\\u001F\u{7f}/é\\uD83D\\uDE00\"}")),
        (r#"{"a":"\u00e9\ud83d\ude00\/\n"}"#, "$.a", Some("é😀/\n")),
        (r#"{"a":"\u00e9\ud83d\ude00\/\n\"\\"}"#, "$", Some(r#"{"a":"é\uD83D\uDE00/\n\"\\"}"#)),
        (r#"{"a":"\ud800"}"#, "$.a", None),
        (r#"{"a":"\udc00"}"#, "$.a", None),
        (r#"{"a":"\ud800x"}"#, "$.a", None),
        (r#"{"a":"\ud800"}"#, "$", Some(r#"{"a":"\uD800"}"#)),
        (r#"{"a":["\ud800"]}"#, "$.a[*]", None),
        (r#"{"a":"\ud800","b":1}"#, "$.b", Some("1")),
        (r#"{"\u0061":1}"#, "$.a", Some("1")),
        (r#"{"a":"\q"}"#, "$.a", None),
        (r#"{"a":"\q","b":1}"#, "$.b", None),
        (r#"{"a":1,"a":2}"#, "$.a", Some("1")),
        (r#"{"a":null,"a":2}"#, "$.a", Some("2")),
        (r#"{"a":[],"a":[[1]]}"#, "$.a[*][*]", Some("[] [1]")),
        (r#"{"a":[[]],"a":[[1]]}"#, "$.a[0][*]", Some("[] [1]")),
        (r#"{"a":[],"a":"x"}"#, "$.a", Some("[]")),
        ("[[1,2],[3]]", "$[*]", Some("[[1,2],[3]]")),
        ("[[1,2],[3]]", "$[*][*]", Some("[1,2,3]")),
        ("[[1,2],[3]]", "$[*][0]", Some("[1,3]")),
        ("[[1],[2]]", "$[0][*]", Some("[1]")),
        ("[[[1,2]],[[3]]]", "$[*][*][*]", Some("[1,2,3]")),
        ("[[[1,[2]]],[[3]]]", "$[*][*]", Some("[1,2,3]")),
        ("[[[[1,2]]],[[[3]]]]", "$[*][*][*][*]", Some("[[1,2],[3]]")),
        (r#"["a"]"#, "$[*]", Some(r#""a""#)),
        (r#"["a","b"]"#, "$[*]", Some(r#"["a","b"]"#)),
        ("[]", "$[*]", None),
        (r#"[{"a":"x"}]"#, "$[*].a", Some(r#""x""#)),
        (r#"[{"a":["x"]}]"#, "$[*].a", Some(r#"["x"]"#)),
        (r#"[{"a":["x","y"]},{"a":["z"]}]"#, "$[*].a[*]", Some(r#"[["x","y"],["z"]]"#)),
        (r#"[{"a":["x","y"]},{"a":["z"]}]"#, "$[*].a[0]", Some(r#"["x","z"]"#)),
        (r#"[{"a":[]}]"#, "$[*].a[*]", None),
        (r#"[{"b":1}]"#, "$[*].a", None),
        (r#"{"a":{"b":1}}"#, "$.*", None),
        (r#"{"a":{"b":1}}"#, "$['*']", None),
        (r#"{"*":1}"#, "$[' *']", Some("1")),
        (r#"{"*":1}"#, "$.*", None),
        (r#"{"a":{"b":1}}"#, "$.a.*", None),
        ("[1]", "$.*", None),
        ("[1,2]", "$[ 0]", Some("1")),
        ("[1,2]", "$[0 ]", None),
        ("[1,2]", "$ [0]", None),
        ("[1,2]", "$[0] ", Some("1")),
        ("[1,2]", " $[0]", None),
        ("[1,2]", "$[ *]", None),
        ("[1,2]", "$[* ]", None),
        (r#"{"a":1}"#, "$. a", Some("1")),
        (r#"{"a":1}"#, "$ .a", None),
        (r#"{"a":1}"#, "$.a ", None),
        (r#"{"a ":1}"#, "$.a ", Some("1")),
        (r#"{"a":1}"#, "$ ['a']", Some("1")),
        (r#"{"a":1}"#, "$['a' ]", None),
        (r#"{"a":1}"#, "$[ 'a']", None),
        (r#"{"a":1}"#, "$['a ']", None),
        (r#"{"a":1}"#, "$['  a']", Some("1")),
        (r#"{"a":1}"#, "$['a']", Some("1")),
        (r#"{"a":1}"#, "$['']", None),
        (r#"{"a":1}"#, "$['a", None),
        (r#"{"a?":1}"#, "$['a?']", Some("1")),
        (r#"{"a":1}"#, "$a", None),
        (r#"{"a":1}"#, "", None),
        (r#"{"a":1}"#, "$.", None),
        (r#"{"a":1}"#, "$..a", None),
        ("[1]", "$[-1]", None),
        ("[1]", "$[9223372036854775807]", None),
        ("[1]", "$[]", None),
        ("[1]", "[0]", None),
        (r#"{"a*":1}"#, "$.a*", Some("1")),
        (r#"{"a":1}"#, "$.*a", None),
        (r#"{"a.b":1}"#, "$['a.b']", Some("1")),
        (r#"{"a":{"b":2}}"#, "$.a['b']", Some("2")),
        (r#"{"a]":1}"#, "$.a]", Some("1")),
        (r#"{"a":{"b":2}}"#, "$", Some(r#"{"a":{"b":2}}"#)),
        (r#"{"a":[1,{"b":2}]}"#, "$.a[1].b", Some("2")),
        (r#"{"a":1}"#, "$.a.b", None),
        (r#"{"a":1}"#, "$[0]", None),
        ("[1]", "$.a", None),
        (r#"{"a":{"b":[1, 2.50, {"c" : null}],"d":{}}, "e":[]}"#, "$.a", Some(r#"{"b":[1,2.5,{"c":null}],"d":{}}"#)),
        (r#"{"a":1}/*c*/"#, "$.a", Some("1")),
        (r#"{/*c*/"a":1}"#, "$.a", None),
        (r#"{"a":"x","b":{"a":"y"}}"#, "$.b.a", Some("y")),
        (r#"{"b":{"a":"y"},"a":"x"}"#, "$.a", Some("x")),
        ("\u{feff}{\"a\":1}", "$.a", None),
        (r#"{"a":tru}"#, "$.a", None),
        (r#"{"a":[1}"#, "$.a", None),
        (r#"{"a":"x"#, "$.a", None),
        (r#"["😀"]"#, "$[*]", Some(r#""😀""#)),
        (r#"["😀","a"]"#, "$[*]", Some(r#"["😀","a"]"#)),
        (r#"[["😀"]]"#, "$[*][*]", Some(r#"["\uD83D\uDE00"]"#)),
        (r#"[["😀"]]"#, "$[0][*]", Some(r#"["\uD83D\uDE00"]"#)),
        (r#"["😀"]"#, "$[0]", Some("😀")),
        (r#"["😀"]"#, "$", Some(r#"["\uD83D\uDE00"]"#)),
        (r#"{"😀":{"é":"😀"}}"#, "$.😀", Some(r#"{"é":"\uD83D\uDE00"}"#)),
        (r#"{"😀":1}"#, "$", Some(r#"{"\uD83D\uDE00":1}"#)),
        (r#"[{"😀":1}]"#, "$[*]", Some(r#"{"😀":1}"#)),
        (r#"{"\ud83d\ude00":1}"#, "$.😀", Some("1")),
        (r#"{"\ud800":1}"#, "$", Some(r#"{"\uD800":1}"#)),
        (r#"[["\ud800"]]"#, "$[0][*]", Some(r#"["\uD800"]"#)),
        (r#"[["\ud800"],1]"#, "$[*][0]", None),
        (r#"["\ud83d","\ude00"]"#, "$", Some(r#"["\uD83D","\uDE00"]"#)),
        (r#"[[["a"]]]"#, "$[*][*][*]", Some(r#"["a"]"#)),
        (r#"[[["a"],["b"]],[["c"]]]"#, "$[*][*][*]", Some(r#"[["a","b"],"c"]"#)),
        (r#"[{"a":[[1],[2]]}]"#, "$[*].a[*][*]", Some("[1,2]")),
        (r#"[[{"a":[1,2]}]]"#, "$[*][*].a", None),
        (r#"[[{"a":"x"}]]"#, "$[0][0].a", Some("x")),
        (r#"[["x"]]"#, "$[0][0]", Some("x")),
        (r#"[["x"]]"#, "$[*][0]", Some(r#""x""#)),
        (r#"{"a":[[]],"a":"x"}"#, "$.a[0][*]", None),
        ("[[],[1]]", "$[*][*]", Some("[1]")),
        ("[[[]]]", "$[*][*]", None),
        (r#"[{"a":1},{"a":null},{"b":2}]"#, "$[*].a", Some("1")),
        ("[null,1]", "$[*]", Some("[null,1]")),
        ("1e400", "$", Some(r#""Infinity""#)),
        ("1e-400", "$", Some("0.0")),
        ("4.9e-324", "$", Some("4.9E-324")),
        ("2.0e-3", "$", Some("0.002")),
        ("123456789.125", "$", Some("1.23456789125E8")),
        ("9007199254740993.0", "$", Some("9.007199254740992E15")),
        (r#"{"a":"\u00zz"}"#, "$.a", None),
        ("-", "$", None),
        ("[-]", "$", None),
        (r#"{"a" : 1 , "b" : [ 1 , 2 ] }"#, "$", Some(r#"{"a":1,"b":[1,2]}"#)),
        (r#"{"a":1}"#, "$\n", Some(r#"{"a":1}"#)),
        ("{\"a\nb\":1}", "$.a\nb", Some("1")),
        (r#""\u001f\u007f""#, "$", Some("\u{1f}\u{7f}")),
        (r#"["\u001f\b\f\r\u2028"]"#, "$", Some("[\"\\u001F\\b\\f\\r\u{2028}\"]")),
        (r#"['"']"#, "$", Some(r#"["\""]"#)),
        (r#"{"a":1]"#, "$.a", None),
        ("[1}", "$[0]", None),
        ("[1 2]", "$[0]", None),
        (r#"{"a" 1}"#, "$.a", None),
        ("{1:2}", "$", None),
        (r#"{'a"b':1}"#, "$", Some(r#"{"a\"b":1}"#)),
        ("truE", "$", None),
        ("[true1]", "$", None),
        ("true:", "$", Some("true")),
        ("true]", "$", Some("true")),
        (r#""a"#, "$", None),
    ];

    #[test]
    fn same_results_as_spark() {
        for (json, path, expected) in SPARK {
            let result = get(json, path).unwrap();
            assert_eq!(result.as_deref(), *expected, "{path} of {json}");
        }
    }

    #[test]
    fn limits_of_jackson() {
        let nested = |depth| "[".repeat(depth) + &"]".repeat(depth);
        assert_eq!(get(&nested(1000), "$").unwrap(), Some(nested(1000)));
        assert_eq!(get(&nested(1001), "$").unwrap(), None);

        // These apply to the parts of the JSON that the path does not select too.
        let first = |json: String| get(&json, "$[0]").unwrap();
        let (at_limit, above) = ("1".repeat(1000), "1".repeat(1001));
        assert_eq!(first(format!("[0,{at_limit}]")).as_deref(), Some("0"));
        assert_eq!(first(format!("[0,{above}]")), None);
        assert_eq!(
            first(format!("[0,1.{}]", &at_limit[1..])).as_deref(),
            Some("0")
        );
        assert_eq!(first(format!("[0,1.{at_limit}]")), None);
        // Jackson accepts 1001 digits in a number that starts with 0 and has either a fraction
        // or an exponent, and in one that ends the input.
        for number in [
            format!("0.{at_limit}"),
            format!("-0.{at_limit}"),
            format!("0e{at_limit}"),
        ] {
            assert_eq!(first(format!("[0,{number}]")).as_deref(), Some("0"));
            assert_eq!(first(format!("[0,{number}1]")), None);
        }
        assert_eq!(first(format!("[0,0.1e{}]", &at_limit[1..])), None);
        assert!(get(&format!("1.{at_limit}"), "$").unwrap().is_some());
        assert_eq!(get(&format!("1.{at_limit} "), "$").unwrap(), None);

        let name = |length| format!(r#"{{"{}":1,"a":2}}"#, "k".repeat(length));
        assert_eq!(get(&name(50_000), "$.a").unwrap().as_deref(), Some("2"));
        assert_eq!(get(&name(50_001), "$.a").unwrap(), None);
    }

    #[test]
    fn string_layouts_and_paths_in_a_column() -> Result<()> {
        let json = StringArray::from(vec![
            Some("unused"),
            Some(r#"{"a":1}"#),
            None,
            Some(r#"{"b":"x"}"#),
            Some("{"),
        ]);
        let paths = StringArray::from(vec!["$", "$.a", "$.a", "$.b", "$.b"]);
        let invoke = |json: ColumnarValue, path: ColumnarValue| {
            let field = |v: &ColumnarValue| {
                Arc::new(arrow::datatypes::Field::new("", v.data_type(), true))
            };
            GetJsonObject::new().invoke_with_args(ScalarFunctionArgs {
                arg_fields: vec![field(&json), field(&path)],
                args: vec![json, path],
                number_rows: 4,
                return_field: Arc::new(arrow::datatypes::Field::new(
                    "",
                    DataType::Utf8,
                    true,
                )),
                config_options: Default::default(),
            })
        };
        for layout in [DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View] {
            let json = arrow::compute::cast(&json, &layout)?.slice(1, 4);
            let paths = arrow::compute::cast(&paths, &layout)?.slice(1, 4);
            let result = invoke(
                ColumnarValue::Array(Arc::clone(&json)),
                ColumnarValue::Array(paths),
            )?;
            assert_eq!(
                result.into_array(4)?.as_string::<i32>(),
                &StringArray::from(vec![Some("1"), None, Some("x"), None])
            );
            let path = ColumnarValue::Scalar(ScalarValue::from("$.b"));
            let result = invoke(ColumnarValue::Array(json), path)?;
            assert_eq!(
                result.into_array(4)?.as_string::<i32>(),
                &StringArray::from(vec![None, None, Some("x"), None])
            );
        }
        Ok(())
    }
}
