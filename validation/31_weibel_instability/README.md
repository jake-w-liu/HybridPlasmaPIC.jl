# Case 31 — Weibel (current-filamentation) instability

Run on the full electromagnetic PIC model (`EMPIC`), which has kinetic electrons
and an immobile neutralizing ion background. Two counter-streaming electron beams
`±u₀ x̂` carry a velocity-space anisotropy. The unstable wavevector `k ∥ ŷ` is
perpendicular to the streaming, so the out-of-plane field `B_z(y)` grows from
shot noise and saturates as the beams isotropize.

## Why full PIC, not hybrid

The firehose and EMIC cases (29, 30) use the hybrid engine. The Weibel mode
cannot. In the quasineutral massless-electron hybrid model, `B = 0` is an exact
fixed point: with uniform density the electric field is the curl-free `∇pₑ`
term, so `−∇×E = 0`. Only bulk ion moments couple to the field, and the beams'
drifts cancel in them. The instability needs kinetic electrons.

## Threshold (analytic)

With `A = (u₀/vth)²`, an infinite domain is filamentation-unstable for any
`A > 0` (Weibel 1959, Fried 1959). The periodic box admits only `k ≥ k_min = 2π/L_y`,
so the criterion used is

    unstable ⇔ A > A_c = (c·k_min/ω_pe)²,   ω_pe = √n₀ = 1

which gives `A_c = 0.25` for `c = 3`, `L_y = 12π`.

## What is tested

`weibel_growth(; u0, vth, N, L, nppc, c, dt, nsteps, seed)` returns `wBz_max`,
the peak `½∫B_z² dV`.

| Run | `u0`, `vth` | `A` | Gate |
|---|---|---|---|
| streaming | 0.6, 0.1 | 36 | `wBz_max ≥ 0.02` |
| control | 0, 0.1 | 0 | `wBz_max ≤ 0.005` |

The case also checks that `unstable_theory` is true only for the streaming run,
and that the streaming/control energy ratio is at least 100. Configuration:
`N=(8,96)`, `L=(4π,12π)`, `nppc=50`, `c=3`, `dt=0.05`, 600 steps, `seed=1`.
`weibel_growth` rejects a `dt` that breaks the 2-D EM leapfrog limit
`c·dt·|k|max ≤ 1.9`.

The case is not in the quick set; run it with `--case 31_weibel_instability`.
Unit tests: `test/verification/instability_sweep.jl`.
