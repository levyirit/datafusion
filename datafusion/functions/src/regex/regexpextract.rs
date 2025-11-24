// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use arrow::array::{
    Array, ArrayRef, AsArray, Datum, Int64Array, PrimitiveArray, StringArrayType,
    StringBuilder,
};
use arrow::datatypes::{DataType, Int64Type};
use arrow::datatypes::{
    DataType::Int64, DataType::LargeUtf8, DataType::Utf8, DataType::Utf8View,
};
use arrow::error::ArrowError;
use datafusion_common::{exec_err, internal_err, Result, ScalarValue};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarUDFImpl, Signature, TypeSignature::Exact,
    Volatility,
};
use datafusion_macros::user_doc;
use itertools::izip;
use regex::Regex;
use std::collections::HashMap;
use std::sync::Arc;

use crate::regex::compile_and_cache_regex;

#[user_doc(
    doc_section(label = "Regular Expression Functions"),
    description = "Returns the substring matched by the specified occurrence of a POSIX regular expression in a string",
    syntax_example = "regexp_extract(str, regexp[, subexpr[, N[, flags]]])",
    sql_example = r#"```sql
> SELECT regexp_extract('abc123xyz456', '([0-9]+)', 1, 2);
+-------------------------------------------------------------------------------+
| regexp_extract(Utf8("abc123xyz456"),Utf8("([0-9]+)"),Int64(1),Int64(2))       |
+-------------------------------------------------------------------------------+
| 456                                                                           |
+-------------------------------------------------------------------------------+
```"#,
    standard_argument(name = "str", prefix = "String"),
    standard_argument(name = "regexp", prefix = "Regular"),
     argument(
        name = "subexpr",
        description = "Specifies which capture group (subexpression) to return. 0 returns the entire match, 1 the first capturing group, 2 the second, and so on. This argument is mandatory."
    ),
    argument(
        name = "N",
        description = "- **N**: Optional The N-th occurrence of pattern to use Defaults to 1 (first match). Can be a constant, column, or function."
    ),
    argument(
        name = "flags",
        description = r#"Optional regular expression flags that control the behavior of the regular expression. The following flags are supported:
  - **i**: case-insensitive: letters match both upper and lower case
  - **m**: multi-line mode: ^ and $ match begin/end of line
  - **s**: allow . to match \n
  - **R**: enables CRLF mode: when multi-line mode is enabled, \r\n is used
  - **U**: swap the meaning of x* and x*?"#
    ),
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RegexpExtractFunc {
    signature: Signature,
}

impl Default for RegexpExtractFunc {
    fn default() -> Self {
        Self::new()
    }
}

impl RegexpExtractFunc {
    pub fn new() -> Self {
        Self {
            signature: Signature::one_of(
                vec![
                    // 3 args: str, regexp, subexpr (Int64)
                    Exact(vec![Utf8View, Utf8View, Int64]),
                    Exact(vec![LargeUtf8, LargeUtf8, Int64]),
                    Exact(vec![Utf8, Utf8, Int64]),

                    // 4 args: str, regexp, subexpr, N
                    Exact(vec![Utf8View, Utf8View, Int64, Int64]),
                    Exact(vec![LargeUtf8, LargeUtf8, Int64, Int64]),
                    Exact(vec![Utf8, Utf8, Int64, Int64]),

                    // 5 args: str, regexp, subexpr, N, flags
                    Exact(vec![Utf8View, Utf8View, Int64, Int64, Utf8View]),
                    Exact(vec![LargeUtf8, LargeUtf8, Int64, Int64, LargeUtf8]),
                    Exact(vec![Utf8, Utf8, Int64, Int64, Utf8]),
                ],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for RegexpExtractFunc {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn name(&self) -> &str {
        "regexp_extract"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(Utf8)
    }

    fn invoke_with_args(
        &self,
        args: datafusion_expr::ScalarFunctionArgs,
    ) -> Result<ColumnarValue> {
        let args = &args.args;

        let len = args
            .iter()
            .fold(Option::<usize>::None, |acc, arg| match arg {
                ColumnarValue::Scalar(_) => acc,
                ColumnarValue::Array(a) => Some(a.len()),
            });

        let is_scalar = len.is_none();
        let inferred_length = len.unwrap_or(1);
        let args = args
            .iter()
            .map(|arg| arg.to_array(inferred_length))
            .collect::<Result<Vec<_>>>()?;

        let result = regexp_extract_func(&args);
        if is_scalar {
            // If all inputs are scalar, keeps output as scalar
            let result = result.and_then(|arr| ScalarValue::try_from_array(&arr, 0));
            result.map(ColumnarValue::Scalar)
        } else {
            result.map(ColumnarValue::Array)
        }
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

pub fn regexp_extract_func(args: &[ArrayRef]) -> Result<ArrayRef> {
    let args_len = args.len();
    // subexpr at least 3, at most 5
    if !(3..=5).contains(&args_len) {
        return exec_err!(
            "regexp_extract was called with {args_len} arguments. \
             Expected: regexp_extract(str, regexp, subexpr [, N [, flags]])"
        );
    }

    let values = &args[0];
    match values.data_type() {
        Utf8 | LargeUtf8 | Utf8View => (),
        other => {
            return internal_err!(
                "Unsupported data type {other:?} for function regexp_extract"
            );
        }
    }

    let regex_array = &args[1];
    let subexpr_array = &args[2];
    let nth_array = if args_len > 3 { Some(&args[3]) } else { None };
    let flags_array = if args_len > 4 { Some(&args[4]) } else { None };

    regexp_extract(
        values,
        regex_array,
        Some(subexpr_array as &dyn Datum),
        nth_array.map(|a| a as &dyn Datum),
        flags_array.map(|a| a as &dyn Datum),
    )
    .map_err(|e| e.into())
}


/// `arrow-rs` style implementation of the `regexp_extract` function.
/// This function `regexp_extract` is responsible for returning the substring
/// matched by a POSIX regular expression for each input string. It supports
/// selecting a specific capture group (subexpression), the N-th occurrence of
/// the pattern, and optional flags that control the behavior of the regular
/// expression engine.
///
/// The function accepts a variable number of arguments:
/// - `values`: The array of strings to search within.
/// - `regex_array`: The array (or scalar) of regular expression patterns to search for.
/// - `subexpr_array`: The array (or scalar) of subexpression indices indicating
///   which capture group to extract (0 returns the entire match; 1, 2, ... return
///   the corresponding parenthesized groups from the regular expression).
/// - `nth_array` (optional): The array (or scalar) of N-th occurrence indices,
///   specifying which occurrence of the pattern to extract. Defaults logically
///   to 1 when not provided.
/// - `flags_array` (optional): The array (or scalar) of flags to modify the
///   search behavior (e.g., case insensitivity, multi-line mode).
///
/// The function handles different combinations of scalar and array inputs for
/// the regex patterns, subexpression indices, N-th occurrence indices, and flags.
/// It uses a cache to store compiled regular expressions for efficiency.
///
/// # Errors
/// Returns an error if the input arrays have mismatched lengths or if the
/// regular expression fails to compile.
pub fn regexp_extract(
    values: &dyn Array,
    regex_array: &dyn Datum,
    subexpr_array: Option<&dyn Datum>,
    nth_array: Option<&dyn Datum>,
    flags_array: Option<&dyn Datum>,
) -> Result<ArrayRef, ArrowError> {
    let (regex_array, _) = regex_array.get();
    let subexpr_array = subexpr_array.map(|subexpr| {
        let (subexpr, _) = subexpr.get();
        subexpr
    });
    let nth_array = nth_array.map(|nth| {
        let (nth, _) = nth.get();
        nth
    });
    let flags_array = flags_array.map(|flags| {
        let (flags, _) = flags.get();
        flags
    });

    match (values.data_type(), regex_array.data_type(), flags_array) {
        (Utf8, Utf8, None) => regexp_extract_inner(
            values.as_string::<i32>(),
            regex_array.as_string::<i32>(),
            subexpr_array.map(|s| s.as_primitive::<Int64Type>()),
            nth_array.map(|n| n.as_primitive::<Int64Type>()),
            None::<_>,
        ),
        (Utf8, Utf8, Some(flags_array)) if *flags_array.data_type() == Utf8 => {
            regexp_extract_inner(
                values.as_string::<i32>(),
                regex_array.as_string::<i32>(),
                subexpr_array.map(|s| s.as_primitive::<Int64Type>()),
                nth_array.map(|n| n.as_primitive::<Int64Type>()),
                Some(flags_array.as_string::<i32>()),
            )
        }
        (LargeUtf8, LargeUtf8, None) => regexp_extract_inner(
            values.as_string::<i64>(),
            regex_array.as_string::<i64>(),
            subexpr_array.map(|s| s.as_primitive::<Int64Type>()),
            nth_array.map(|n| n.as_primitive::<Int64Type>()),
            None::<_>,
        ),
        (LargeUtf8, LargeUtf8, Some(flags_array))
            if *flags_array.data_type() == LargeUtf8 =>
        {
            regexp_extract_inner(
                values.as_string::<i64>(),
                regex_array.as_string::<i64>(),
                subexpr_array.map(|s| s.as_primitive::<Int64Type>()),
                nth_array.map(|n| n.as_primitive::<Int64Type>()),
                Some(flags_array.as_string::<i64>()),
            )
        }
        (Utf8View, Utf8View, None) => regexp_extract_inner(
            values.as_string_view(),
            regex_array.as_string_view(),
            subexpr_array.map(|s| s.as_primitive::<Int64Type>()),
            nth_array.map(|n| n.as_primitive::<Int64Type>()),
            None::<_>,
        ),
        (Utf8View, Utf8View, Some(flags_array))
            if *flags_array.data_type() == Utf8View =>
        {
            regexp_extract_inner(
                values.as_string_view(),
                regex_array.as_string_view(),
                subexpr_array.map(|s| s.as_primitive::<Int64Type>()),
                nth_array.map(|n| n.as_primitive::<Int64Type>()),
                Some(flags_array.as_string_view()),
            )
        }
        _ => Err(ArrowError::ComputeError(
            "regexp_extract() expected the input arrays to be of type Utf8, LargeUtf8, or Utf8View \
             and the data types of the values, regex_array, and flags_array to match"
                .to_string(),
        )),
    }
}


#[allow(clippy::too_many_arguments)]
#[expect(clippy::needless_pass_by_value)]
pub fn regexp_extract_inner<'a, S>(
    values: S,
    regex_array: S,
    subexp_array: Option<&Int64Array>,
    nth_array: Option<&Int64Array>,
    flags_array: Option<S>,
) -> Result<ArrayRef, ArrowError>
where
    S: StringArrayType<'a>,
{
    let len = values.len();

    // subexpr is mandatory
    let subexp_array = subexp_array.ok_or_else(|| {
        ArrowError::ComputeError(
            "regexp_extract() requires subexpr (group index) as third argument".to_string(),
        )
    })?;
    let subexp_input: Vec<i64> = (0..subexp_array.len())
        .map(|i| subexp_array.value(i))
        .collect();

    let default_nth_array = PrimitiveArray::<Int64Type>::from(vec![1; len]);
    let nth_array = nth_array.unwrap_or(&default_nth_array);
    let nth_input: Vec<i64> = (0..nth_array.len())
        .map(|i| nth_array.value(i))
        .collect();

    let flags_input: Vec<Option<&str>> = match flags_array {
        Some(flags) => flags.iter().collect(),
        None => vec![None; len],
    };

    let mut regex_cache = HashMap::new();
    let mut builder = StringBuilder::new();

    for (value, regex, nth, flags, subexp) in izip!(
        values.iter(),
        regex_array.iter(),
        nth_input.iter(),
        flags_input.iter(),
        subexp_input.iter()
    ) {
        match regex {
            None => builder.append_null(),
            Some("") => builder.append_value(""),
            Some(pattern) => {
                let substr_opt = get_substring(
                    value,
                    pattern,
                    *nth,
                    *subexp,
                    *flags,
                    &mut regex_cache,
                )?;

                match substr_opt {
                    None => builder.append_null(),
                    Some(s) => builder.append_value(&s),
                }
            }
        }
    }

    Ok(Arc::new(builder.finish()) as ArrayRef)
}

fn get_substring<'strings, 'cache>(
    value: Option<&str>,
    pattern: &'strings str,
    n: i64,
    subexpr: i64,
    flags: Option<&'strings str>,
    regex_cache: &'cache mut HashMap<(&'strings str, Option<&'strings str>), Regex>,
) -> Result<Option<String>, ArrowError>
where
    'strings: 'cache,
{
    let value = match value {
        None => return Ok(None),
        Some(v) => v,
    };

    if n < 1 {
        return Err(ArrowError::ComputeError(
            "regexp_extract() requires N to be >= 1".to_string(),
        ));
    }

    if subexpr < 0 {
        return Err(ArrowError::ComputeError(
            "regexp_extract() requires subexpr (group index) to be >= 0".to_string(),
        ));
    }

    let re: &Regex = compile_and_cache_regex(pattern, flags, regex_cache)?;

    // Spark-style logic:
    // - If there is no match → return "" (not NULL)
    // - Group 0 = the entire match
    // - Group > 0 = the corresponding capture group
    let caps_opt = re.captures_iter(value).nth((n - 1) as usize);

    let caps = match caps_opt {
        None => return Ok(Some(String::new())), // אין match → ""
        Some(c) => c,
    };

    let idx = subexpr as usize;
    let m = caps.get(idx);

    match m {
        Some(m) => Ok(Some(m.as_str().to_string())),
        None => Ok(Some(String::new())), // Non-existent group → ""
    }
}

#[cfg(test)]
mod tests {
    use super::regexp_extract_func;
    use super::RegexpExtractFunc;
    use std::sync::Arc;
    use arrow::array::{Array, Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field};
    use datafusion_common::{Result, ScalarValue};
    use datafusion_common::config::ConfigOptions;
    use datafusion_expr::{ColumnarValue, ScalarFunctionArgs, ScalarUDFImpl};

    // ------------------------------------------------------------------
    // Helper: Invoke the UDF via ScalarUDFImpl using ScalarValue inputs.
    // This ensures we also test the scalar/broadcast execution path,
    // not only the low-level ArrayRef function.
    // ------------------------------------------------------------------
    fn regexp_extract_scalar(
        s: ScalarValue,
        pat: ScalarValue,
        idx: ScalarValue,
    ) -> Result<ColumnarValue> {
        let args_values = vec![
            ColumnarValue::Scalar(s),
            ColumnarValue::Scalar(pat),
            ColumnarValue::Scalar(idx),
        ];

        let arg_fields: Vec<Arc<Field>> = vec![
            Arc::new(Field::new("str", DataType::Utf8, true)),
            Arc::new(Field::new("pattern", DataType::Utf8, true)),
            Arc::new(Field::new("idx", DataType::Int64, true)),
        ];

        RegexpExtractFunc::new().invoke_with_args(ScalarFunctionArgs {
            args: args_values,
            arg_fields,
            number_rows: 1,
            return_field: Arc::new(Field::new("f", DataType::Utf8, true)),
            config_options: Arc::new(ConfigOptions::default()),
        })
    }

    // ------------------------------------------------------------------
    // Test 1:
    // Basic extraction on scalar inputs.
    // Validates group 0, 1, 2 behavior.
    // ------------------------------------------------------------------
    #[test]
    fn test_regexp_extract_basic_extraction_scalar() {
        let s = ScalarValue::Utf8(Some("100-200".to_string()));
        let p = ScalarValue::Utf8(Some("(\\d+)-(\\d+)".to_string()));

        // Group 1 → "100"
        let r1 = regexp_extract_scalar(s.clone(), p.clone(), ScalarValue::Int64(Some(1)))
            .unwrap();
        match r1 {
            ColumnarValue::Scalar(ScalarValue::Utf8(v)) => {
                assert_eq!(v.as_deref(), Some("100"));
            }
            _ => panic!("Unexpected output type for group 1"),
        }

        // Group 2 → "200"
        let r2 = regexp_extract_scalar(s.clone(), p.clone(), ScalarValue::Int64(Some(2)))
            .unwrap();
        match r2 {
            ColumnarValue::Scalar(ScalarValue::Utf8(v)) => {
                assert_eq!(v.as_deref(), Some("200"));
            }
            _ => panic!("Unexpected output type for group 2"),
        }

        // Group 0 → "100-200"
        let r0 = regexp_extract_scalar(s, p, ScalarValue::Int64(Some(0))).unwrap();
        match r0 {
            ColumnarValue::Scalar(ScalarValue::Utf8(v)) => {
                assert_eq!(v.as_deref(), Some("100-200"));
            }
            _ => panic!("Unexpected output type for group 0"),
        }
    }

    // ------------------------------------------------------------------
    // Test 2:
    // No-match behavior on scalar inputs.
    // "foo" does not match "(\\d+)" → "" (not NULL).
    // ------------------------------------------------------------------
    #[test]
    fn test_regexp_extract_no_match_returns_empty_scalar() {
        let s = ScalarValue::Utf8(Some("foo".to_string()));
        let p = ScalarValue::Utf8(Some("(\\d+)".to_string()));

        let r = regexp_extract_scalar(s, p, ScalarValue::Int64(Some(1))).unwrap();
        match r {
            ColumnarValue::Scalar(ScalarValue::Utf8(v)) => {
                assert_eq!(v.as_deref(), Some("")); // no match → ""
            }
            _ => panic!("Unexpected output type for no-match scalar"),
        }
    }

    // ------------------------------------------------------------------
    // Test 3:
    // Optional capture group: (a+)(b)?(c), "aaaac".
    // Group 2 is (b)? which does not appear → "".
    // ------------------------------------------------------------------
    #[test]
    fn test_regexp_extract_optional_group_not_captured_scalar() {
        let s = ScalarValue::Utf8(Some("aaaac".to_string()));
        let p = ScalarValue::Utf8(Some("(a+)(b)?(c)".to_string()));

        let r = regexp_extract_scalar(s, p, ScalarValue::Int64(Some(2))).unwrap();
        match r {
            ColumnarValue::Scalar(ScalarValue::Utf8(v)) => {
                assert_eq!(v.as_deref(), Some("")); // optional group missing → ""
            }
            _ => panic!("Unexpected output type for optional group scalar"),
        }
    }

    // ------------------------------------------------------------------
    // Test 4:
    // Null propagation on scalar inputs.
    // If the string is NULL → result is NULL.
    // ------------------------------------------------------------------
    #[test]
    fn test_regexp_extract_null_string_scalar_returns_null() {
        let s = ScalarValue::Utf8(None);
        let p = ScalarValue::Utf8(Some("(\\d+)".to_string()));
        let idx = ScalarValue::Int64(Some(1));

        let r = regexp_extract_scalar(s, p, idx).unwrap();
        match r {
            ColumnarValue::Scalar(ScalarValue::Utf8(v)) => {
                assert!(v.is_none());
            }
            _ => panic!("Unexpected output type for null string scalar"),
        }
    }

    // ------------------------------------------------------------------
    // Test 5:
    // Array test:
    //  "100-200" with "(\\d+)-(\\d+)" → "100"
    //  "foo"     with "(\\d+)"        → "".
    // ------------------------------------------------------------------
    #[test]
    fn test_regexp_extract_array_multiple_values() {
        let strs = StringArray::from(vec!["100-200", "foo"]);
        let patterns = StringArray::from(vec![r"(\d+)-(\d+)", r"(\d+)"]);
        let idxs = Int64Array::from(vec![1, 1]);

        let result =
            regexp_extract_func(&[Arc::new(strs), Arc::new(patterns), Arc::new(idxs)])
                .unwrap();

        let arr = result
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("Expected StringArray");

        assert_eq!(arr.value(0), "100");
        assert_eq!(arr.value(1), ""); // no match → ""
    }

    // ------------------------------------------------------------------
    // Test 6:
    // Array with NULLs:
    //  row 0: "100-200" → "100"
    //  row 1: NULL string → NULL result.
    // ------------------------------------------------------------------
    #[test]
    fn test_regexp_extract_array_with_nulls() {
        let strs = StringArray::from(vec![Some("100-200"), None]);
        let patterns = StringArray::from(vec![Some(r"(\d+)-(\d+)"), Some(r"(\d+)")]);
        let idxs = Int64Array::from(vec![1, 1]);

        let result =
            regexp_extract_func(&[Arc::new(strs), Arc::new(patterns), Arc::new(idxs)])
                .unwrap();

        let arr = result
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("Expected StringArray");

        assert_eq!(arr.value(0), "100");
        assert!(arr.is_null(1)); // due to NULL string in row 1
    }

    // ------------------------------------------------------------------
    // Test 7:
    // Group index out-of-range:
    // "(a)(b)" has groups 0,1,2; requesting 3 → "".
    // ------------------------------------------------------------------
    #[test]
    fn test_regexp_extract_group_index_out_of_range_array() {
        let strs = StringArray::from(vec!["abc"]);
        let patterns = StringArray::from(vec!["(a)(b)"]);
        let idxs = Int64Array::from(vec![3]); // group 3 does not exist

        let result =
            regexp_extract_func(&[Arc::new(strs), Arc::new(patterns), Arc::new(idxs)])
                .unwrap();

        let arr = result
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("Expected StringArray");

        assert_eq!(arr.value(0), ""); // group out-of-range → ""
    }

    // ------------------------------------------------------------------
    // Test 8:
    // Negative group index should produce an error.
    // ------------------------------------------------------------------
    #[test]
    fn test_regexp_extract_negative_idx_errors_array() {
        let strs = StringArray::from(vec!["100-200"]);
        let patterns = StringArray::from(vec!["(\\d+)-(\\d+)"]);
        let idxs = Int64Array::from(vec![-1]);

        let result =
            regexp_extract_func(&[Arc::new(strs), Arc::new(patterns), Arc::new(idxs)]);

        assert!(result.is_err());
    }

    // ------------------------------------------------------------------
    // Test 9:
    // Invalid regex pattern should return an error
    // (e.g. missing closing parenthesis).
    // ------------------------------------------------------------------
    #[test]
    fn test_regexp_extract_invalid_pattern_errors() {
        let strs = StringArray::from(vec!["123"]);
        let patterns = StringArray::from(vec!["(\\d+"]); // invalid regex
        let idxs = Int64Array::from(vec![1]);

        let result =
            regexp_extract_func(&[Arc::new(strs), Arc::new(patterns), Arc::new(idxs)]);

        assert!(result.is_err());
    }

    // ------------------------------------------------------------------
    // Test 10:
    // Unicode scalar:
    // "שלום123עולם" with "(\\d+)" → "123".
    // ------------------------------------------------------------------
    #[test]
    fn test_regexp_extract_unicode_scalar() {
        let s = ScalarValue::Utf8(Some("שלום123עולם".to_string()));
        let p = ScalarValue::Utf8(Some("(\\d+)".to_string()));

        let r = regexp_extract_scalar(s, p, ScalarValue::Int64(Some(1))).unwrap();
        match r {
            ColumnarValue::Scalar(ScalarValue::Utf8(v)) => {
                assert_eq!(v.as_deref(), Some("123"));
            }
            _ => panic!("Unexpected output type for unicode scalar"),
        }
    }

    // ------------------------------------------------------------------
    // Test 11:
    // Broadcast behavior:
    //   strings: array of 2 rows
    //   pattern: scalar
    //   idx    : scalar
    // Pattern and idx must be applied to both rows.
    // ------------------------------------------------------------------
    #[test]
    fn test_regexp_extract_broadcast_pattern_and_idx() {
        let strs = StringArray::from(vec!["100-200", "300-400"]);
        let strs_cv = ColumnarValue::Array(Arc::new(strs));

        let pat_cv =
            ColumnarValue::Scalar(ScalarValue::Utf8(Some("(\\d+)-(\\d+)".to_string())));
        let idx_cv = ColumnarValue::Scalar(ScalarValue::Int64(Some(2)));

        let args_values = vec![strs_cv, pat_cv, idx_cv];

        let arg_fields: Vec<Arc<Field>> = vec![
            Arc::new(Field::new("str", DataType::Utf8, true)),
            Arc::new(Field::new("pattern", DataType::Utf8, true)),
            Arc::new(Field::new("idx", DataType::Int64, true)),
        ];

        let result = RegexpExtractFunc::new()
            .invoke_with_args(ScalarFunctionArgs {
                args: args_values,
                arg_fields,
                number_rows: 2,
                return_field: Arc::new(Field::new("f", DataType::Utf8, true)),
                config_options: Arc::new(ConfigOptions::default()),
            })
            .unwrap();

        match result {
            ColumnarValue::Array(arr) => {
                let arr = arr
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .expect("Expected StringArray");
                assert_eq!(arr.value(0), "200");
                assert_eq!(arr.value(1), "400");
            }
            _ => panic!("Expected array result for broadcast test"),
        }
    }

    // ------------------------------------------------------------------
    // Test 12:
    // Spark-style no-match:
    // "AAAA" with "(a+)(b)?(c)" → "".
    // ------------------------------------------------------------------
    #[test]
    fn test_regexp_extract_pattern_not_matching_returns_empty() {
        let strs = StringArray::from(vec!["AAAA"]);
        let patterns = StringArray::from(vec!["(a+)(b)?(c)"]);
        let idxs = Int64Array::from(vec![1]);

        let result =
            regexp_extract_func(&[Arc::new(strs), Arc::new(patterns), Arc::new(idxs)])
                .unwrap();

        let arr = result
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("Expected StringArray");

        assert_eq!(arr.value(0), ""); // no match → ""
    }
}

