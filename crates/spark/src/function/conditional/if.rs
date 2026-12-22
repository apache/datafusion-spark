// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use arrow::datatypes::DataType;
use datafusion_common::config::ConfigOptions;
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, internal_err, plan_err};
use datafusion_expr::expr::ScalarFunction;
use datafusion_expr::simplify::SimplifyContext;
use datafusion_expr::{
    ColumnarValue, Documentation, Expr, ExprSchemable, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility, simplify::ExprSimplifyResult, when,
};
use datafusion_macros::user_doc;

use crate::function::type_coercion::{DiffTypesList, merge_arg_types};

/// Spark-compatible `if` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#if>
#[user_doc(
    doc_section(label = "Conditional Functions"),
    description = "Returns `expr1` if `cond` is true, and `expr2` otherwise. A NULL condition counts as false. \
        It is rewritten to `CASE WHEN cond THEN expr1 ELSE expr2 END`, so an error such as division by zero \
        in the branch that isn't taken is not raised. \
        `expr1` and `expr2` are coerced to a common type (`if(true, 10, 20.5)` returns a DOUBLE). \
        When one of them is a string, it is cast to the type of the other with \
        `datafusion.execution.enable_ansi_mode` on (`if(true, 1, '2')` returns a BIGINT), \
        and the other is cast to a string with it off. With it off, mixing a BOOLEAN or BINARY \
        with a string is an error, as is any other pair with no common type. \
        It is an error if `cond` is not a boolean or NULL. DataFusion has no built-in `if`.",
    syntax_example = "if(cond, expr1, expr2)",
    sql_example = r#"```sql
> SELECT if(1 < 2, 'a', 'b');
a
> SELECT if(NULL, 'yes', 'no');
no
> SELECT if(true, 1 / 1, 1 / 0);
1
```"#,
    argument(
        name = "cond",
        description = "Boolean expression. NULL is treated as false."
    ),
    argument(
        name = "expr1",
        description = "Expression returned when `cond` is true."
    ),
    argument(
        name = "expr2",
        description = "Expression returned when `cond` is false or NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkIf {
    signature: Signature,
    /// Whether to coerce the branches as Spark's `AnsiTypeCoercion` does, rather than
    /// `TypeCoercion`.
    ansi_mode: bool,
}

impl Default for SparkIf {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkIf {
    pub fn new() -> Self {
        Self::new_with_ansi_mode(false)
    }

    /// Creates an `if` that coerces its branches as Spark does with
    /// `datafusion.execution.enable_ansi_mode` set to `ansi_mode`.
    fn new_with_ansi_mode(ansi_mode: bool) -> Self {
        Self {
            signature: Signature::user_defined(Volatility::Immutable),
            ansi_mode,
        }
    }

    /// The types the arguments have after Spark's coercion: a BOOLEAN condition and two
    /// branches of their common type.
    fn common_arg_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        if arg_types.len() != 3 {
            return plan_err!(
                "Function 'if' expects 3 arguments but received {}",
                arg_types.len()
            );
        }

        if arg_types[0] != DataType::Boolean && arg_types[0] != DataType::Null {
            return plan_err!(
                "For function 'if' {} is not a boolean or null",
                arg_types[0]
            );
        }

        // Spark's `IfTypeCoercion` casts both branches to their `findWiderTypeForTwo`.
        let mut target_types = merge_arg_types(
            self.name(),
            arg_types,
            1..3,
            self.ansi_mode,
            DiffTypesList::Bracketed,
        )?;
        target_types[0] = DataType::Boolean;
        Ok(target_types)
    }

    /// Casts a branch to the common type of the branches in `simplify`.
    ///
    /// With ANSI mode on, a string branch is cast here rather than by the analyzer. The
    /// simplifier folds the analyzer's `CAST` of a string literal at planning time, and fails
    /// the whole query if the string cannot be cast, even when no row takes the branch.
    fn cast_branch(
        branch: Expr,
        target: &DataType,
        info: &SimplifyContext,
    ) -> Result<Expr> {
        if info.get_data_type(&branch)? == *target {
            return Ok(branch);
        }
        if let Expr::Literal(value, _) = &branch
            && value.cast_to(target).is_err()
        {
            return Ok(Expr::ScalarFunction(ScalarFunction::new_udf(
                Arc::new(ScalarUDF::from(DeferredCast::new(target.clone()))),
                vec![branch],
            )));
        }
        branch.cast_to(target, info.schema())
    }
}

/// A `CAST` that the simplifier does not fold. For a literal it cannot cast, the simplifier
/// raises the error of a `CAST` at planning time, but leaves the error of any other expression
/// for execution. A `CASE` then raises it only for a row that takes the branch, as Spark's `If`
/// does.
///
/// This is a workaround for DataFusion's `ConstEvaluator` raising the error of a failing
/// `CAST(literal)` at planning time even when a `CASE` would never evaluate the branch, see
/// <https://github.com/apache/datafusion/issues/28421>. Remove it once that is fixed.
///
/// It is internal and not registered with the Spark functions, so it appears in the plan as
/// `deferred_cast(..)`. A consumer that serializes plans by function name, such as
/// `datafusion-proto`, cannot decode a plan that contains it, and it is not a Spark function a
/// user can call.
#[derive(Debug, PartialEq, Eq, Hash)]
struct DeferredCast {
    signature: Signature,
    target: DataType,
}

impl DeferredCast {
    fn new(target: DataType) -> Self {
        Self {
            signature: Signature::any(1, Volatility::Immutable),
            target,
        }
    }
}

impl ScalarUDFImpl for DeferredCast {
    fn name(&self) -> &str {
        "deferred_cast"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(self.target.clone())
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [value] = take_function_args(self.name(), args.args)?;
        value.cast_to(&self.target, None)
    }
}

impl ScalarUDFImpl for SparkIf {
    fn name(&self) -> &str {
        "if"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let mut target_types = self.common_arg_types(arg_types)?;
        // `simplify` casts a string branch that is promoted to another type, see
        // `cast_branch`.
        for (target, arg_type) in target_types.iter_mut().zip(arg_types).skip(1) {
            if self.ansi_mode && arg_type.is_string() && !target.is_string() {
                *target = arg_type.clone();
            }
        }
        Ok(target_types)
    }

    fn with_updated_config(&self, config: &ConfigOptions) -> Option<ScalarUDF> {
        let ansi_mode = config.execution.enable_ansi_mode;
        (ansi_mode != self.ansi_mode)
            .then(|| ScalarUDF::from(Self::new_with_ansi_mode(ansi_mode)))
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        Ok(self.common_arg_types(arg_types)?.swap_remove(1))
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        internal_err!("if should have been simplified to case")
    }

    fn simplify(
        &self,
        args: Vec<Expr>,
        info: &SimplifyContext,
    ) -> Result<ExprSimplifyResult> {
        let arg_types = args
            .iter()
            .map(|arg| info.get_data_type(arg))
            .collect::<Result<Vec<_>>>()?;
        let branch_type = self.common_arg_types(&arg_types)?.swap_remove(1);

        let condition = args[0].clone();
        let then_expr = Self::cast_branch(args[1].clone(), &branch_type, info)?;
        let else_expr = Self::cast_branch(args[2].clone(), &branch_type, info)?;

        // Convert IF(condition, then_expr, else_expr) to
        // CASE WHEN condition THEN then_expr ELSE else_expr END
        let case_expr = when(condition, then_expr).otherwise(else_expr)?;

        Ok(ExprSimplifyResult::Simplified(case_expr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use DataType::*;

    #[test]
    fn ansi_leaves_a_promoted_string_for_simplify_to_cast() {
        let arg_types = [Boolean, Int32, Utf8];
        let ansi = SparkIf::new_with_ansi_mode(true);
        assert_eq!(
            ansi.coerce_types(&arg_types).unwrap(),
            vec![Boolean, Int64, Utf8]
        );
        assert_eq!(ansi.return_type(&[Boolean, Int64, Utf8]).unwrap(), Int64);

        // Without ANSI mode the number becomes a string, which needs no cast of a string.
        let default = SparkIf::new();
        assert_eq!(
            default.coerce_types(&arg_types).unwrap(),
            vec![Boolean, Utf8, Utf8]
        );
    }
}
