# Case 25 with a gradient of total pressure

**Both calculations fail the Table 1 overshoot test.** A spatial
discretization that balances static total pressure changed the mean
overshoot by +0.000371 ± 0.000101 across eight paired seeds. The new
mean exceeds the 1.32 limit by 0.024664. The other four published
comparisons in this screen pass in both calculations.

| Quantity | Target ± limit | Production | Trial | Change ± paired SE |
| --- | --- | ---: | ---: | ---: |
| Table 1 overshoot | 1.26 ± 0.06 | **1.344294** | **1.344664** | +0.000371 ± 0.000101 |
| Table 1 potential | 0.76 ± 0.06 | 0.717632 | 0.717647 | +0.000015 ± 0.000043 |
| Table 1 reflected fraction | 0.137 ± 0.040 | 0.138552 | 0.138602 | +0.000049 ± 0.000083 |
| Mach 10 overshoot | recorded only | 1.685166 | 1.685756 | +0.000590 ± 0.000872 |
| Mach 10 potential | 0.657 ± 0.038 | 0.684492 | 0.684778 | +0.000286 ± 0.000749 |
| Mach 10 reflected fraction | 0.21 ± 0.067 | 0.269227 | 0.268199 | −0.001028 ± 0.000720 |

As in the [Ohmic heating screen](../shock_heating_2026_12_27/README.md),
we selected the two cases with prior discrepancies, retained all eight
seeds and stopped before full qualification if either case failed.
Every leave-one-out mean of the trial overshoot exceeded 1.343.
The original [Case 25 driver](../../../validation/25_leroy1982_perp_shock/published.jl)
supplied all parameters and samples, including fixed magnetic field and
pressure at both ends, remaining drift on reinjection, 77 observations
per seed for Table 1 and 83 for Mach 10. The standard errors here use
paired differences of seed means.

## Why change two operators together?

For a stationary profile with no flow, the normal electric force in
[Leroy et al., equations 3–5](https://citeseerx.ist.psu.edu/document?doi=68609dffdcd1440b80899e0bf42cae1888f636d0&repid=rep1&type=pdf#page=2)
is proportional to the gradient of `pₑ + B²/2`. The
[production method](../../../src/initial_conditions/reflecting_wall_shock.jl)
represents the magnetic term by `B D B`, with `D` the nodal first
derivative. The [trial](paired.jl) uses `D(B²/2)`. Both approximate
the same continuum term. On five unit-density nodes with `dx = 1/4`,
`B = [1,1,2,1,1]` and `pₑ = 5/2 − B²/2`, production gives electric
forces `[0,1,0,−1,0]`. The trial gives zero at all five nodes.

Changing only the pressure flux would alter the exchange of kinetic
and magnetic energy. For adjacent fields `a, b` and normal velocities
`u, v`, the following two pairs share the same discrete work identity.

| Method | Magnetic pressure flux P | Ideal induction flux F |
| --- | --- | --- |
| Production | `ab/2` | `(ua + vb)/2` |
| Trial | `(a² + b²)/4` | `(u + v)(a + b)/4` |

Both satisfy `(v − u) P + (b − a) F = (vb² − ua²)/2`. Summing
the right side over faces leaves only endpoint terms. This checks
the spatial pairing of the two ideal terms. Diffusion, the electron
pressure equation, open boundaries, time integration and particle
sampling can all affect the full energy balance.

The [independent check](verify.py) tests both identities over 625
rational tuples. Combining the trial pressure flux with production
induction violates the identity on 400 tuples. With a separate
zero-end-flow profile the Julia driver measured instantaneous magnetic
and ion work of −1.5 and +1.5. Over 253,440 trial RK stages and 200
faces per stage, the largest face residual was below 4.3 × 10⁻¹⁶
after division by `max(1, |v b²|, |u a²|)`. Magnetic diffusion and
electron heating used their production stencils throughout.

## Reproduction

The Julia trial directly calls `step_leroy_shock!` for each control
and checks all 1,280 production observations against the
[original histories](../shock_boundary_2026_12_27/production/campaign/).
The regenerated control tables were also identical to the retained
[Table 1](../shock_heating_2026_12_27/control_table1_history.tsv) and
[Mach 10](../shock_heating_2026_12_27/control_table4_MA_10_history.tsv)
tables. The two new histories are
[Table 1](balanced_table1_history.tsv) and [Mach 10](balanced_table4_MA_10_history.tsv).

Run from the repository root with the instantiated validation environment
and a fresh `OUTPUT` directory. The Julia and Python commands **exit 1**
after reporting the two physical failures. Without `OUTPUT`, the Python
command checks the retained tables. It also rejected modified copies
with a changed control observation, altered sample time or nonfinite value.

```text
julia --startup-file=no --threads=1 --heap-size-hint=900M --project=validation benchmark/measurements/shock_pressure_2026_12_27/paired.jl OUTPUT
python benchmark/measurements/shock_pressure_2026_12_27/verify.py OUTPUT
python benchmark/measurements/shock_pressure_2026_12_27/verify.py
```

The [32 timings](cost.tsv) used a shared Windows CPU, Julia 1.13.5,
one Julia, BLAS and FFTW thread and the shock source in
`d6a6fb6ccf754e98e45e8958cbf79928f7d9b01f`. Histories took 67.67
timed seconds and 106,520,095 allocated bytes in aggregate, with peak
process memory 542,113,792 bytes. These costs include compilation
within the timed histories and exclude startup and table output.
Production calls have zero observed RK stages because only the trial
records its face work.
