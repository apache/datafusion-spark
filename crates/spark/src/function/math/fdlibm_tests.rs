// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Tests for the fdlibm translation in `fdlibm.rs`. They are in their own file
//! because that file is third-party code and carries Sun's notice instead of
//! the ASF header.

use super::fdlibm::{log, log1p, log10};

/// Inputs with the raw bits of `StrictMath.log`, `log10` and `log1p` on
/// JDK 17. The first two are inputs where Rust's `f64::ln` is 1 ulp off.
const STRICT_MATH: &[(f64, i64, i64, i64)] = &[
    (
        0.670311110015402,
        -4622494417381967792,
        -4627944964877657846,
        4602796001956754528,
    ),
    (
        0.801786884658205,
        -4626244807238519389,
        -4631794334810663820,
        4603478468290144808,
    ),
    (
        81.0,
        4616633728321258251,
        4611273871592510973,
        4616647543217364325,
    ),
    (
        3.0,
        4607626529066517258,
        4602266672337769981,
        4608922133940812271,
    ),
    (
        1000.0,
        4619463459452485536,
        4613937818241073152,
        4619464584789817444,
    ),
    (
        2.0,
        4604418534313441775,
        4599094494223104511,
        4607626529066517258,
    ),
    (4.9e-324, -4573612656913714749, -4578976757573532812, 1),
    (
        f64::MAX,
        4649454530587146735,
        4644130490496809471,
        4649454530587146735,
    ),
    (
        0.5658035575800715,
        -4620067142282017771,
        -4625292858330671666,
        4601749260853035305,
    ),
    (
        806916.0,
        4623846286214522504,
        4618336515890487656,
        4623846286912178276,
    ),
    (
        0.4111496273080162,
        -4617191235959499470,
        -4622746857327404785,
        4599875863624971816,
    ),
    (
        1e-20,
        -4591694018691028389,
        -4597049319638433792,
        4307583784117748259,
    ),
    (
        1e-300,
        -4574084695234936907,
        -4579386764849840128,
        118622047889322841,
    ),
];

#[test]
fn matches_strict_math() {
    for &(x, ln, lg10, ln1p) in STRICT_MATH {
        assert_eq!(log(x).to_bits() as i64, ln, "log({x})");
        assert_eq!(log10(x).to_bits() as i64, lg10, "log10({x})");
        assert_eq!(log1p(x).to_bits() as i64, ln1p, "log1p({x})");
    }
}

/// `log2` divides by `std::f64::consts::LN_2` instead of `log(2.0)`.
#[test]
fn log_of_two_is_ln_2() {
    assert_eq!(log(2.0), std::f64::consts::LN_2);
}

#[test]
fn log1p_negative_inputs() {
    assert_eq!(log1p(-0.5), -std::f64::consts::LN_2);
    assert_eq!(log1p(-1e-10), -1.00000000005e-10);
}

#[test]
fn special_values() {
    for f in [log, log10] {
        assert_eq!(f(0.0), f64::NEG_INFINITY);
        assert_eq!(f(-0.0), f64::NEG_INFINITY);
        assert!(f(-1.0).is_nan());
        assert!(f(f64::NAN).is_nan());
        assert_eq!(f(f64::INFINITY), f64::INFINITY);
        assert_eq!(f(1.0), 0.0);
    }
    assert_eq!(log1p(-1.0), f64::NEG_INFINITY);
    assert!(log1p(-2.0).is_nan());
    assert!(log1p(f64::NAN).is_nan());
    assert_eq!(log1p(f64::INFINITY), f64::INFINITY);
    assert_eq!(log1p(0.0), 0.0);
    assert_eq!(log1p(-0.0).to_bits(), (-0.0f64).to_bits());
}
