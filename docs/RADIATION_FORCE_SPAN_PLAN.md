# Radiation factor error bounds

This is the error derivation for the double-double and exact paths of the
frozen-rate radiation factor in
[`src/particles/radiation_reaction.jl`](../src/particles/radiation_reaction.jl)
(`_radiation_scaled_factor` and `_radiation_exact_factor`). The model, its
tiers and the 8-ulp native budget are described in that file's header and in
the `apply_radiation_reaction!` docstring. This page only records why the wider
paths meet the normwise budget.

The factor is

```text
F = 1/sqrt(1 + r(exp(2α) − 1)),   α = K dt γ χ²,   r = 1 − |v|²/c² = 1/γ²
```

It is a hand derivation tied to the literal operation order, not a
machine-checked theorem, and the numerical tests do not sweep all binary64
inputs.

## Why the wide paths exist

The scaled path rescales all force components together. A small component's
square can underflow to zero, yet after amplification by `K·dt·γ` that lost
part can still be a finite optical depth. So the double-double result is used
only when its field-scale error, propagated through `K·dt·γ`, is certified
small. Otherwise the invariant is rebuilt exactly from the stored operands. No
force component is clipped, `K·dt` is never clamped, and no BigFloat or global
MPFR precision is used for Float64 particles.

## Conservative arithmetic inventory

Assumptions: round-to-nearest binary64, gradual underflow, FMA, and normalized
double-double pairs (built by `TwoProduct` and the normalized operations in
[`src/utils/error_free_arithmetic.jl`](../src/utils/error_free_arithmetic.jl);
arbitrary two-word inputs are not covered). Let `u = 2^-53` and
`δ = 2^-1075`. The addition is the normalized `AccurateDWPlusDW` algorithm
(Boldo, Jeannerod, Melquiond and Muller,
[Acta Numerica 2023](https://doi.org/10.1017/S0962492922000101), Algorithms
11/13). The nested-FMA product uses a different order than the survey, so its
bound is derived separately.

Block bounds (absolute, for high-word magnitude bounds `A`, `B`):

| Operation | Bound used |
| --- | --- |
| DD + DD, DD + scalar | `4u²(A+B)` plus small underflow losses |
| DD × DD | `8u²AB + 8δ` |
| DD × scalar | `4u²AB + 4δ` |
| reciprocal of normalized `ĉ²` in `[1,4)` (three-quotient `_dd_div`) | `24u²` relative |

Underflowed products add absolute `δ` terms. Nothing overflows inside the
bounded invariant.

Magnitude box for the scaled invariant (from the source's scaling):

| Quantity | Bound |
| --- | --- |
| each `ṽ` | < 2 |
| each `Ẽ` | < 1 |
| each `B̃` | < 1/2 |
| each `w = Ẽ + ṽ×B̃` | < 3 |
| `D = ṽ·Ẽ` | < 6 |
| `V2 = ṽ·ṽ` | [1, 12) |
| each `n = V2·w − D·ṽ` | < 48 |
| `χ²V⁴ = Σn² + r·D²·V2` | < 7344 |

Error coefficients in units of `u²`:

| Quantity | Coefficient |
| --- | ---: |
| `r` | 256 |
| each `w` | 64 |
| `D` | 64 |
| `V2` | 128 |
| each `n` | 2048 |
| sum of three `n²` | < 691204 |
| `r·D²·V2` | < 134799 |
| `χ²V⁴` | < 855379 |

For example `V2·w` contributes at most `12·64 + 3·128 + 8·36 + 1 = 1441` and
`D·ṽ` at most `2·64 + 4·12 + 1 = 177`; their subtraction adds `4·(36+12)`,
keeping `n` below 2048. The three squares give
`3·(96·2048 + 8·2304 + 1) + 4·(4608 + 6912) < 691204`.

The normalized `χ²` is at most `|w|² < 27`. The `V2²` denominator has an error
coefficient below 4226 and is at least one. With the final division and
normalization, the invariant error stays below `2^21 u² = 2^-85`, inside the
`2^-80` envelope the source assumes.

The source accepts the DD invariant only when `gain_exponent <= 24`. Allowing
a factor two for the rounded `r` binade, the optical-depth error is below
`2^-85 · 2^25 = 2^-60`, inside the `2^-56` budget. Larger gains go to the exact
path.

## The gap denominator needs its own bound

The invariant budget does not cover replacing the Lorentz gap `r` by its DD
value. On the coarse branch (`N > 2^-40 c²`, so the true `r` is above about
`2^-41`) the error is absolute `O(u²)` and fits the 256`u²` bound above.

With `κ` fixed, `α = κ/sqrt(r)`, `L = log(1/r)/2` and `t = r·exp(2α)`:

```text
dF/dlog(r) = −F³ (t(1 − α) − r)/2,   |dF/dlog(r)| <= 2 + log(1/r)/4
```

(split `α` at `L + 2`: below it `F³t <= 1`, above it `F³t <= exp(L − α)`).
At `r = 2^-41` the gap error contributes under about `6.4e-17` to `F`, below
one normwise ulp.

Below the switch the gap is summed exactly as a nonoverlapping expansion of at
most eight terms, smallest first; a `128u²` relative budget covers summation,
reciprocal and multiplication. For `r >= 2^-800` (the source's
`r[1] >= 0x1p-800` check) lost square tails contribute below about `2^-273`
relatively, and the factor sensitivity is below 150. Smaller gaps go to the
exact path.

## Exact factor and exponential/logarithmic branches

- `c²`, `K·dt`, the force and `χ²` are rebuilt as exact rationals from the
  stored operands. For a subluminal velocity `χ² >= 0`.
- Endpoints use exact `α²`: `α < 2^-60` returns 1 (`|dF/dα| <= 1`);
  `α >= 4096` returns 0, since `r > 2^-4196` for binary64 operands and even
  `floatmax · F` underflows.
- The exact square-root residual divided by `2α` gives the second word of `α`.
- If `2α <= 708`, `expm1` is used directly. A subnormal loss in the two-word
  `r` can be amplified by `exp(708)`, but the absolute factor error stays
  below about `2^-54.5`. Only an absolute (not relative) bound holds here.
- Otherwise `r` is normalized before its logarithm, so ratios below the
  Float64 range survive. A two-word `log 2` carries the exponent; libm only
  sees a mantissa in `[1, 2)`. Its accuracy is an inherited assumption.
- Argument below `−60 log 2`: return 1 (error under `2^-61`). Above
  `50 log 2`: `F < 2^-25` and dropping `log1p(q)` with `q <= 2^-50` changes
  `F` by under `2^-76` (the source comment quotes the looser `2^-75`). In
  between, `r` is tiny, so `exp(argument) − r_h` has no dangerous cancellation.

All integers and rationals are local to the call; the exact converters touch
MPFR only in their separate `T === BigFloat` branches.

## Limits

The certificate holds under the stated normalized-DD and IEEE assumptions. It
is not a formal (Coq/Gappa) proof, the libm bounds are assumed, and the
numerical sweep is not exhaustive. Tests:
[`test/test_radiation_arithmetic.jl`](../test/test_radiation_arithmetic.jl)
and [`test/test_radiation_inputs.jl`](../test/test_radiation_inputs.jl).
