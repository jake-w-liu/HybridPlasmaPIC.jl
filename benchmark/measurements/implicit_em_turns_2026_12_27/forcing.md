# A GMRES tolerance for a highly populated plasma

A [uniform cold plasma](README.md#trajectory-current-and-self-consistent-wave)
failed after two Newton updates at 16 identical marker pairs per cell.
The failure occurred with either orbit policy and in both precisions.
The physical frequency, step and total weight were fixed. Increasing
the number of markers changed the relative importance of the particle
and field equations in the inner linear solve.

## Why the first correction stopped early

Let m be the number of coincident pairs per cell. In normalized units
the initial residual has 2m unit transverse particle rows per cell
and zero field rows. The first Krylov direction changes only the
particle velocities. An update of amplitude a leaves 2m residuals
of magnitude |1 − a| and one electric residual of magnitude |a|.
Minimizing their squared sum gives

```text
a = 2m / (2m + 1)
linear residual ratio = 1 / sqrt(2m + 1)
```

At m = 16 the Euclidean norm falls to 17.4% of its initial value.
The inner solve can stop at 25%. But the largest row is still
32/33, above the 3/4 required for the full Armijo step. Backtracking
cannot supply the missing field direction. Forcing an exact sum of
the deposited current in a separate diagnostic also left the failure.

With `component_forcing=true` the allowed Euclidean residual is
additionally capped at one quarter of the largest normalized row at
this Newton iterate. GMRES retains its existing stopping estimate
and breakdown checks. The nonlinear residual, line search and final
physical constraints still use their original limits. The new cap can
increase the cost or exhaust an iteration budget in other systems.

## Results

The [occupancy sweep](turns2forcing.txt) ran Julia 1.13.5 at `-O2` with
one Julia and BLAS thread on a shared Windows machine. It used
`5ed25dc9` with this change. The driver checks Ey/h = 1/3, vy = 2q/3,
the full periodic displacement and normalized current work of 20/9.

| Pairs per cell | Original solver | Component cap |
| --- | ---: | ---: |
| 1, 2, 4, 8 | 16/16 | 16/16 |
| 15, 16, 17, 32, 64, 256 | 0/24 | 24/24 |

Each count covers both precisions and both orbit policies. At 16 pairs,
each capped run used two Newton updates and ten residual evaluations.
Across all capped counts the worst absolute errors in electric field
divided by h, transverse velocity and work divided by h² were
4.43 × 10⁻⁶, 2.27 × 10⁻⁶ and 1.35 × 10⁻⁵ in Float32 and
9.65 × 10⁻¹³, 4.87 × 10⁻¹³ and 3.25 × 10⁻¹² in Float64.
Individual process times include shared-machine variability.

The [serial tests](turns2serial.txt) passed 709 assertions under bounds
checking. The new three-dimensional pencil test uses unit cell size,
h = 1, unit mass, unit opening Ey and 16 pairs per cell. The midpoint
solution has the same dimensionless frequency. The distributed test
also verifies the kinetic, field, raw, corrected and particle work
against 4/9 per cell. It checks mismatched options, all-rank agreement
and restart with an initially empty destination. The [local MPI runs](capped-pencils.txt)
passed 1,088 assertions on two ranks, 1,976 on four and 3,752 on eight.
Each rank used one Julia thread with MPI.jl 0.20.29 and Microsoft MPI.
These runs used one workstation.

## Reproduction

Run from the repository root in an environment containing the package.
For each policy use a fresh Julia process for each command.

```text
julia --startup-file=no -t1 -O2 benchmark/implicit_em_turns.jl --forcing
julia --startup-file=no -t1 -O0 benchmark/measurements/implicit_em_turns_2026_12_27/history.jl write POLICY DIR
julia --startup-file=no -t1 -O0 benchmark/measurements/implicit_em_turns_2026_12_27/history.jl replay POLICY DIR
```

The [writer for schemas 1–2](turns2hist0write.txt) and
[writer for 3–4](turns2hist1write.txt) used the package at `5ed25dc9`
with policies `default` and `reduced`. The new readers matched the
[default](turns2hist0replay.txt) and [reduced](turns2hist1replay.txt)
states and next steps. The [capped writer](turns2hist2write.txt) and
[combined writer](turns2hist3write.txt) used the new implementation
with policies `capped` and `capped_reduced`. Their
[readers for 5–6](turns2hist2replay.txt) and
[7–8](turns2hist3replay.txt) matched as well. These 32 raw and archive
comparisons cover each precision with and without fixed charge.
