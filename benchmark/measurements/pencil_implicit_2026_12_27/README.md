# Cold plasma wave on local CPU pencils

[The experiment](../../pencil_implicit_refinement.jl) checks a standing
wave with mobile electrons and fixed ions. The [derivation and order
limits](../../../docs/DISTRIBUTED_IMPLICIT_EM.md#separating-time-mesh-and-particle-errors)
apply to periodic CIC and an odd spectral mesh. Each run has 20
deterministic trajectories including a common starting resolution in
each sweep, and 144 trajectories with random offsets. The seeded runs
use Julia's `Xoshiro(340000 + 100m + j)` for layer counts m = 1, 4, 16
and j = 1 through 48. Layouts share the same draws. They provide
replicates of the numerical calculation with different ownership,
so the effective sample size at each m remains 48.

The comparison isolates the new [closing constraint
checks](../../../docs/IMPLICIT_EM.md#tests-and-limits). The first project
used `src`, `ext` and `Project.toml` from `7da6b5fc`. The second used
the same snapshot with just `src/integrators/implicit_em.jl`,
`src/diagnostics/implicit_em.jl` and `ext/pencil_implicit_diagnostics.jl`
from `08fab647`. The latter revision also changed an unrelated friction
model outside these runs. The first driver loaded FFTW directly.
The second reads the same FFTW version from the package, so it also
works in the benchmark workflow's project. It adds the spectral package
version and individual signed work terms to the output.

## Reproduce

Use Julia 1.13.5 with the checkout, MPI.jl 0.20.29, PencilArrays 0.19.13
and PencilFFTs 0.15.4. The tests ran with SpectralOperators 0.1.10,
FFTW.jl 1.10.0 and Microsoft MPI 10.1.12498.52 on an Intel Core Ultra 7
265K under Windows. From the repository root, start Julia in this
project with `--startup-file=no --threads=1` and run

```julia
import MPI
ENV["OPENBLAS_NUM_THREADS"] = ENV["OMP_NUM_THREADS"] = "1"
for ranks in (2, 4, 8)
    project = Base.active_project()
    run(`$(MPI.mpiexec()) -n $ranks $(Base.julia_cmd()) --startup-file=no --threads=1 -O2 --project=$project benchmark/pencil_implicit_refinement.jl`)
end
```

The physical y/z layouts are (2, 1), (2, 2) and (2, 4). Each rank owns
a subset of every field and supplies round-robin markers before
initialization. The Newton solve uses absolute tolerance 10⁻¹¹,
relative tolerance zero, a five-vector GMRES restart and the default
256ε constraint checks. One setup, step and diagnostic call precede
the measured runs. On Windows several ranks can interleave their final
test summaries. Only rank zero writes the numerical records.

## Independent check

Run `julia --startup-file=no --threads=1 benchmark/measurements/pencil_implicit_2026_12_27/dense.jl`
from the repository root. This [check](dense.jl) uses only Julia standard
libraries. It builds the odd Fourier differentiation matrix D directly
from the cosecant formula and an interpolation matrix G with two
nonzero entries per marker. With layer weights W and transverse pairs
z + i x, its coupled matrix evolves

```text
E′ = 4i D B + Gᵀ W v
B′ = −i D E
v′ = −G E.
```

A dense linear solve advances the midpoint equations. A matrix
exponential gives the exact time limit. For the spatial limit,
exponentiating half a cell times D evaluates the band-limited field
at the actual offset. Two-point Gauss integration gives the continuous
layer limit because scatter times gather is quadratic in the offset.
The original locations remain as zero-weight probes in that calculation.
The independent calculation checks the saved refinement differences
and every seeded response. It also checks agreement of the two runs'
shared numerical outputs and solver counts.

All 102 checks passed. Over the three layouts the largest absolute
difference between dense and measured errors was 1.98 × 10⁻¹¹ or less
for deterministic refinements and 4.54 × 10⁻¹² or less for sampled
responses. Both limits were 2 × 10⁻⁷. The baseline and corrected runs
agreed exactly on every shared numerical record for each layout.

## Work and cost

| CPU ranks | Original run | Closing scale checks | Maximum process memory before → after, GB |
| ---: | --- | --- | ---: |
| 2 | [before](before-2.txt) | [after](ranks-2.txt) | 1.386 → 1.307 |
| 4 | [before](before-4.txt) | [after](ranks-4.txt) | 1.300 → 1.228 |
| 8 | [before](before-8.txt) | [after](ranks-8.txt) | 1.089 → 1.131 |

Each layout passed 1,648 checks per rank. The `exact` tuple reports
maximum electric, magnetic, velocity, wrapped-position and current
errors divided by the opening electric amplitude. The largest was
2.55 × 10⁻¹¹, within 2 × 10⁻⁷. Removing the CIC pair or the plasma
current, or reversing the magnetic field, each failed the respective
coarse-mesh discriminator. Peak absolute net charge density was below
8 × 10⁻¹³. The `signed` tuple gives the kinetic increment, negative
field increment, particle work, raw grid work and corrected grid work,
each divided by initial energy. The largest absolute discrepancy from
the expected transfer was below 1.17 × 10⁻¹² and the total and kinetic
energy errors were below 5.19 × 10⁻¹¹, within 2 × 10⁻⁸.

Each raw timing and allocation triple covers the full setup including
grid and initialization, all steps together, and one final diagnostic.
Each column is an independent maximum over ranks. Peak process memory
includes compilation. The table reports medians over 48 one-step solves
for each m, on 135 cells. These runs took three Newton updates, 10–12
GMRES iterations and 18–21 residual evaluations. The table gives
times in milliseconds and step allocation in decimal MB.

| Ranks | Layers | Setup after | Step before → after | MB before → after | Diagnostics after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 2.34 | 18.94 → 19.60 | 14.970 → 14.970 | 1.63 |
| 2 | 4 | 2.52 | 44.67 → 39.53 | 24.698 → 24.698 | 2.08 |
| 2 | 16 | 4.38 | 138.07 → 126.07 | 56.960 → 56.961 | 4.83 |
| 4 | 1 | 2.97 | 23.88 → 27.28 | 15.250 → 15.249 | 1.88 |
| 4 | 4 | 3.31 | 48.41 → 72.13 | 23.574 → 23.574 | 2.50 |
| 4 | 16 | 4.47 | 274.44 → 240.87 | 46.122 → 46.124 | 4.20 |
| 8 | 1 | 10.95 | 122.66 → 152.52 | 14.510 → 14.510 | 2.26 |
| 8 | 4 | 34.19 | 236.44 → 186.01 | 20.974 → 20.974 | 2.47 |
| 8 | 16 | 9.80 | 851.20 → 396.68 | 37.278 → 37.279 | 4.06 |

The runs shared the workstation with other processes and were performed
in separate batches. Timings varied in both directions, especially
on eight ranks. The small workloads and changes in host load preclude
a speed or scaling conclusion. These measurements exclude checkpoint
I/O, communication volume, multiple nodes and device execution.
