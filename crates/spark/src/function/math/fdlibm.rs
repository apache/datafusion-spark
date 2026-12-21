// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunSoft, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================

// Adapted from fdlibm 5.3 s_log1p.c (https://netlib.org/fdlibm/s_log1p.c).
// Keep the order of operations: even regrouping the final sum can change
// the last bit compared with Java's StrictMath.log1p.

const LN2_HI: f64 = f64::from_bits(0x3fe62e42_fee00000);
const LN2_LO: f64 = f64::from_bits(0x3dea39ef_35793c76);
const LP1: f64 = f64::from_bits(0x3fe55555_55555593);
const LP2: f64 = f64::from_bits(0x3fd99999_9997fa04);
const LP3: f64 = f64::from_bits(0x3fd24924_94229359);
const LP4: f64 = f64::from_bits(0x3fcc71c5_1d8e78af);
const LP5: f64 = f64::from_bits(0x3fc74664_96cb03de);
const LP6: f64 = f64::from_bits(0x3fc39a09_d078c69f);
const LP7: f64 = f64::from_bits(0x3fc2f112_df3e5244);

/// The caller maps x <= -1 to SQL NULL.
pub(super) fn log1p(x: f64) -> f64 {
    if !x.is_finite() {
        return x + x;
    }
    let high = (x.to_bits() >> 32) as u32;
    let abs_high = high & 0x7fff_ffff;
    if abs_high < 0x3e20_0000 {
        // Below 2^-54 the result rounds to x, including negative zero.
        return if abs_high < 0x3c90_0000 {
            x
        } else {
            x - x * x * 0.5
        };
    }

    // Reduce 1 + x to 2^k * (1 + f), retaining the low bits lost to addition.
    // Near zero, f = x exactly. These high-word cutoffs come from fdlibm.
    let (k, f, correction, small) =
        if high < 0x3fda_827a || (0x8000_0000..=0xbfd2_bec3).contains(&high) {
            (0, x, 0.0, false)
        } else {
            let large = x >= 9_007_199_254_740_992.0; // 2^53
            let u = if large { x } else { 1.0 + x };
            let bits = u.to_bits();
            let exponent = (bits >> 52) as i32 - 1023;
            let correction = if large {
                0.0
            } else if exponent > 0 {
                (1.0 - (u - x)) / u
            } else {
                (x - (u - 1.0)) / u
            };
            let mantissa = bits & 0x000f_ffff_ffff_ffff;
            let top = (mantissa >> 32) as u32;
            if top < 0x6a09e {
                let f = f64::from_bits(mantissa | 0x3ff0_0000_0000_0000) - 1.0;
                (exponent, f, correction, top == 0)
            } else {
                let f = f64::from_bits(mantissa | 0x3fe0_0000_0000_0000) - 1.0;
                (exponent + 1, f, correction, (0x0010_0000 - top) >> 2 == 0)
            }
        };

    let half_square = 0.5 * f * f;
    let dk = f64::from(k);
    let low = dk * LN2_LO + correction;
    if small {
        if f == 0.0 {
            return dk * LN2_HI + low;
        }
        let r = half_square * (1.0 - (2.0 / 3.0) * f);
        return if k == 0 {
            f - r
        } else {
            dk * LN2_HI - ((r - low) - f)
        };
    }

    let s = f / (2.0 + f);
    let z = s * s;
    let r =
        z * (LP1 + z * (LP2 + z * (LP3 + z * (LP4 + z * (LP5 + z * (LP6 + z * LP7))))));
    if k == 0 {
        f - (half_square - s * (half_square + r))
    } else {
        dk * LN2_HI - ((half_square - (s * (half_square + r) + low)) - f)
    }
}
