// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Spark math functions, such as `abs`, `ceil`, `floor`, `round`, `pmod`, `hex` and `width_bucket`.

pub mod abs;
pub mod atan2;
pub mod bin;
pub mod bround;
pub mod ceil;
pub mod divide;
pub mod expm1;
pub mod factorial;
mod fdlibm;
#[cfg(test)]
mod fdlibm_tests;
pub mod floor;
pub mod greatest_least;
pub mod hex;
pub mod hypot;
pub mod log;
pub mod log1p;
pub mod modulus;
pub mod negative;
pub mod positive;
pub mod pow;
pub mod rint;
pub mod round;
pub mod trigonometry;
pub mod unhex;
pub mod width_bucket;

use datafusion_expr::ScalarUDF;
use datafusion_functions::make_udf_function;
use std::sync::Arc;

make_udf_function!(abs::SparkAbs, abs);
make_udf_function!(atan2::SparkAtan2, atan2);
make_udf_function!(ceil::SparkCeil, ceil);
make_udf_function!(expm1::SparkExpm1, expm1);
make_udf_function!(factorial::SparkFactorial, factorial);
make_udf_function!(floor::SparkFloor, floor);
make_udf_function!(greatest_least::SparkGreatest, greatest);
make_udf_function!(greatest_least::SparkLeast, least);
make_udf_function!(hex::SparkHex, hex);
make_udf_function!(hypot::SparkHypot, hypot);
make_udf_function!(log::SparkLn, ln);
make_udf_function!(log::SparkLog, log);
make_udf_function!(log::SparkLog10, log10);
make_udf_function!(log::SparkLog2, log2);
make_udf_function!(modulus::SparkMod, modulus);
make_udf_function!(modulus::SparkPmod, pmod);
make_udf_function!(positive::SparkPositive, positive);
make_udf_function!(pow::SparkPow, pow);
make_udf_function!(rint::SparkRint, rint);
make_udf_function!(round::SparkRound, round);
make_udf_function!(unhex::SparkUnhex, unhex);
make_udf_function!(width_bucket::SparkWidthBucket, width_bucket);
make_udf_function!(trigonometry::SparkCsc, csc);
make_udf_function!(trigonometry::SparkSec, sec);
make_udf_function!(negative::SparkNegative, negative);
make_udf_function!(bin::SparkBin, bin);
make_udf_function!(bround::SparkBRound, bround);
make_udf_function!(divide::SparkDivide, spark_divide);
make_udf_function!(log1p::SparkLog1p, log1p);

pub mod expr_fn {
    use datafusion_functions::export_functions;

    export_functions!((abs, "Returns abs(expr)", arg1));
    export_functions!((atan2, "Returns the angle in radians between the positive x-axis and the point (exprX, exprY).", arg1 arg2));
    export_functions!((ceil, "Returns the ceiling of expr.", arg1));
    export_functions!((expm1, "Returns exp(expr) - 1 as a Float64.", arg1));
    export_functions!((
        factorial,
        "Returns the factorial of expr. expr is [0..20]. Otherwise, null.",
        arg1
    ));
    export_functions!((floor, "Returns floor of expr.", arg1));
    export_functions!((
        greatest,
        "Returns the greatest value of all arguments, skipping nulls.",
        args,
    ));
    export_functions!((
        least,
        "Returns the least value of all arguments, skipping nulls.",
        args,
    ));
    export_functions!((hex, "Computes hex value of the given column.", arg1));
    export_functions!((hypot, "Returns sqrt(a^2 + b^2) without intermediate overflow or underflow.", arg1 arg2));
    export_functions!((
        ln,
        "Returns the natural logarithm of expr, or NULL if expr <= 0.",
        arg1
    ));
    export_functions!((
        log,
        "Returns the logarithm of expr in the given base (default e), or NULL if either argument <= 0.",
        args
    ));
    export_functions!((
        log10,
        "Returns the base 10 logarithm of expr, or NULL if expr <= 0.",
        arg1
    ));
    export_functions!((
        log2,
        "Returns the base 2 logarithm of expr, or NULL if expr <= 0.",
        arg1
    ));
    export_functions!((modulus, "Returns the remainder of division of the first argument by the second argument.", arg1 arg2));
    export_functions!((pmod, "Returns the positive remainder of division of the first argument by the second argument.", arg1 arg2));
    export_functions!((
        pow,
        "Returns base raised to the power of exponent. Returns Infinity for pow(0, negative).",
        arg1 arg2
    ));
    export_functions!((
        rint,
        "Returns the double value that is closest in value to the argument and is equal to a mathematical integer.",
        arg1
    ));
    export_functions!((
        round,
        "Rounds the value of expr to scale decimal places using HALF_UP rounding mode.",
        arg1 arg2
    ));
    export_functions!((unhex, "Converts hexadecimal string to binary.", arg1));
    export_functions!((width_bucket, "Returns the bucket number into which the value of this expression would fall after being evaluated.", arg1 arg2 arg3 arg4));
    export_functions!((csc, "Returns the cosecant of expr.", arg1));
    export_functions!((sec, "Returns the secant of expr.", arg1));
    export_functions!((
        negative,
        "Returns the negation of expr (unary minus).",
        arg1
    ));
    export_functions!((positive, "Returns expr unchanged (unary plus).", arg1));
    export_functions!((
        bin,
        "Returns the string representation of the long value represented in binary.",
        arg1
    ));
    export_functions!((
        bround,
        "Rounds the value of expr to scale decimal places using HALF_EVEN rounding mode.",
        arg1 arg2
    ));
    export_functions!((
        log1p,
        "Returns the natural logarithm of 1 plus the given value, computed accurately for values near zero. Returns NULL when the input is less than or equal to -1.",
        arg1
    ));
}

pub fn functions() -> Vec<Arc<ScalarUDF>> {
    vec![
        abs(),
        atan2(),
        ceil(),
        expm1(),
        factorial(),
        floor(),
        greatest(),
        least(),
        hex(),
        hypot(),
        ln(),
        log(),
        log10(),
        log2(),
        modulus(),
        pmod(),
        pow(),
        rint(),
        round(),
        unhex(),
        width_bucket(),
        csc(),
        sec(),
        negative(),
        positive(),
        bin(),
        bround(),
        spark_divide(),
        log1p(),
    ]
}
