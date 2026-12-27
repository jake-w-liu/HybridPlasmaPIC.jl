# Reflecting-wall arrivals and the Case 41 boundary flux

An ion sampled at the inflow now reaches the reflecting wall and can
leave again within that same step. The seed-1 [Case 41](../../../validation/41_open_hall_shock/README.md)
reference runs reproduce all five recorded scalars for each resistive
boundary choice. **The three original cross-model profile failures
remain open.**

## First arrivals

A cold source at `x = 1` injects 20 ions with inward speed 20 in a step
of 1/8. The [witness](witness.jl) uses Xoshiro seed 1 and weight 1/8.
For a sampled flight `d` the exact position at the end of the step is
`1 − d` up to the wall, then `d − 1` with the normal velocity reversed.
A flight past `d = 2` leaves through the inlet and still consumes its ID.

| Observation | [Before](before.txt) | [After](after.txt) |
| --- | ---: | ---: |
| Retained arrivals | 20 | 17 |
| Positions below zero | 12 | 0 |
| Positive final normal velocities | 0 | 9 |
| Integrated number density | 2.5 | 2.125 |
| Next ID | 21 | 21 |

Both Float32 and Float64 gave these counts. Previously the wall pass
preceded injection and deposition folded all 12 negative positions
onto the wall. The [tests](../../../test/initial_conditions/reflecting_wall_shock.jl)
add older ions and reconstruct every flight, transverse draw, retained
ID, weight, tag, normal velocity, number and momentum.

A separate rejection test deliberately makes the density workspace share
the live Mersenne Twister cache. A failed Leroy step changed its next
uniform draw from 0.7019797138879542 to −1. The new check rejects the
overlap before writing to either generator or the moment arrays. The
tests also cover a reused trial stream sharing the carried magnetic field
and a successful retry. No serialized field changed.

## Step costs

[Measurements](cost.jl) use 201 nodes, a cold stream and zero injection
density. No ion crosses either face. For each population, first run
`step_shock!` and then `step_leroy_shock!` with the same state. After
warmup, measure allocation for one step and the median of seven
20-step batches, in microseconds per step.

| Ions | RNG | Wall before | Wall after | Leroy before | Leroy after |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | Xoshiro | 9.665 | 9.820 | 9.735 | 9.745 |
| 128 | Mersenne Twister | 10.900 | 10.700 | 12.030 | 11.725 |
| 20,000 | Xoshiro | 313.295 | 281.825 | 276.180 | 275.300 |
| 20,000 | Mersenne Twister | 284.555 | 282.800 | 293.060 | 280.020 |

All eight position sums, magnetic sums and next draws matched. The
wall and Leroy steps allocated 0 and 256 bytes respectively in both
runs. The largest median ratio was 1.0161 rounded up against a preset
screen of 1.5. These short timings on a shared CPU can detect large
slowdowns. They cannot establish a speedup. Peak process sizes in the
logs include compilation. The second process also ran the witnesses
before the cost screen.

## Where the resistive flux leaves

[flux41.jl](flux41.jl) observes the production second differences inside
all four RK stages of both magnetic substeps. This replay uses the
unchanged mesh of 1,536 cells, 200 markers per cell and 400 particle
steps per inverse gyrofrequency. [Each cumulative row](flux41.tsv)
accounts for the change of `sum(H .* Bz)` from the initial state.
`H` is the summation-by-parts volume weight. The contributions are

- advection `u₁ B₁ − uₙ Bₙ`,
- the inlet penalty `−τ (Bₙ − B₀)`,
- wall and inlet resistive rates `−η (B₂ − B₁)/dx` and `+η (Bₙ − Bₙ₋₁)/dx`
  for the default three-point stencil with zero endpoint rate,
- zero exterior resistive rates for the half-cell closure.

Each stage checks the two resistive terms against the volume integral
of the actual magnetic diffusion. Time integration uses the same
`(1, 2, 2, 1)/6` weights as the field update.

| Cumulative contribution at time 20 | Zero endpoint rate | Zero exterior flux |
| --- | ---: | ---: |
| Wall advection | −0.014443 | −0.007201 |
| Inflow advection | 79.966630 | 79.967617 |
| Inlet penalty | −0.001939 | −0.003262 |
| Wall diffusion | −6.059775 | 0 |
| Inflow diffusion | −0.002030 | 0 |
| Observed change | 73.888443 | 79.957154 |

The wall accounts for 99.967% of the net loss from magnetic diffusion
in the default run. The [seed summaries](flux41.txt) match the
[archive](../../../validation/41_open_hall_shock/run_51974675496/seeds.txt).
The largest absolute cumulative balance error across both runs is below
6.4 × 10⁻¹³. This single-seed decomposition does not assign the full
profile differences to a single term. The [archive check](../../../validation/41_open_hall_shock/run_51974675496/check.jl)
reproduced all 92 decisions from the original four seeds, including the
three failures in density, magnetic field and electron pressure.

## Reproduction

Recorded on a Windows CPU with Julia 1.13.5 and one Julia, FFTW and BLAS
thread. The pre-change shock source is from
`bc20c2fa9e902d1b2072cb2e4ad568b7b297c526` and the repair is in
`d6a6fb6ccf754e98e45e8958cbf79928f7d9b01f`. The retained text excerpts
omit local paths and a separate heating witness. From the repository
root let `ENVIRONMENT` be a Julia environment developed against the
desired revision. The flux ledger uses the instantiated validation
environment on the repaired revision. Use a fresh path for `OUTPUT.tsv`.

```text
julia --startup-file=no --threads=1 --heap-size-hint=900M --project=ENVIRONMENT benchmark/measurements/shock_arrivals_2026_12_27/witness.jl
julia --startup-file=no --threads=1 --heap-size-hint=900M --project=ENVIRONMENT benchmark/measurements/shock_arrivals_2026_12_27/cost.jl
julia --startup-file=no --threads=1 --heap-size-hint=900M --project=validation benchmark/measurements/shock_arrivals_2026_12_27/flux41.jl OUTPUT.tsv
julia --startup-file=no --threads=1 validation/41_open_hall_shock/run_51974675496/check.jl
python benchmark/measurements/shock_arrivals_2026_12_27/verify.py
```

The [Python check](verify.py) reads the retained logs, validates batch
medians and allocations, checks the archived seed lines and recomputes
the cumulative flux balances independently.
