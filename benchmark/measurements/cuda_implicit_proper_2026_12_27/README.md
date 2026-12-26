# Proper velocity in the resident Maxwell midpoint solve

Workstation, Windows, Julia 1.13.5, RTX PRO 4000 Blackwell, driver
596.36, one Julia thread and scalar indexing disabled. The tests used
`c426b8a8` with this change in an isolated project outside MPI. The
[minimum](irel1-641.txt) and [6.6.0](irel1-6.txt) device suites passed
1,125 assertions each. They compare two signed populations against the
CPU compatible triangular cloud with proper momentum, including winding,
mixed mass and charge, nonuniform transverse fields, fixed and unequal
step histories, and a high-precision kinetic energy check. Neutral
transport, failed subluminal admission and exhausted iteration budgets
have independent controls.

## Continuous reference

The [driver](../../cuda_implicit_relativistic.jl) launches two unit-density
species of charge ±1 and mass one on uniform lattices. Their proper
velocities are ±4d with d = (0.8, 0.48, −0.36). The physical velocities
are ±2.4d at c = 3. Initially E = d/4 and B = 0. For a uniform translation
on each lattice, the continuum charge vanishes. The field and momenta
remain aligned with d. The positive population obeys

```text
p′ = E        E′ = −2 p / sqrt(1 + p²/c²)        x′ = p / sqrt(1 + p²/c²)
```

Here x is displacement along d. Compare momentum, the wrapped first
coordinate and all three field components to a 2,048 step RK4 solution
at t = 1/4. Halving the number of reference steps changes the components
by less than 5 × 10⁻¹⁴. Using the classical equations at the same initial
physical velocity misses E by more than 0.001. The 8-cell experiment
uses short paths. The 128-cell experiment allows six crossings. Both
[6.4.1](iref1-641.txt) and [6.6.0](iref1-6.txt) passed 94 checks,
including energy and current assembly. The maximum error fell from
1.3515 × 10⁻⁴ at four steps to 2.1116 × 10⁻⁶ at 32 steps, with orders
2.000002–2.000041 on both grids.

## Restart

The [writer](icross1-write.txt) used CUDA.jl 6.4.1 and the
[reader](icross1-read.txt) used 6.6.0. All 240 comparisons passed across
eight schemas. Both formats loaded the initial state and the first two
completed intervals into empty species. Each reader must reproduce all
state and history fields and the next step. Runtime metadata is checked
against the current version. Log paths are redacted.

## Resource comparison

The [6.4.1 trace](irelcost1.txt) compares the same initial physical
velocities and marker positions at eight markers per species per cell.
Each method must match its own reference at t = 1/4 to 10⁻⁴. All 168
checks passed. Times in ms are medians of 26 steps or six other
service samples, excluding pair 0 and trial 0. Pair 1 reverses the
method order. Shared workstation measurements do not establish a
speed advantage.

| Cells | Velocity slots | Setup | Step | Diagnose | Save | Load | Archive | Resume | Host bytes per step |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | Classical | 2.698 | 8.107 | 1.938 | 30.746 | 11.389 | 78.705 | 10.485 | 287,896 |
| 8 | Proper | 2.234 | 7.890 | 1.921 | 28.608 | 13.815 | 77.294 | 10.855 | 288,648 |
| 128 | Classical | 2.954 | 12.949 | 2.438 | 32.365 | 12.719 | 82.933 | 14.863 | 350,712 |
| 128 | Proper | 3.317 | 12.915 | 2.459 | 31.429 | 14.533 | 82.366 | 16.491 | 351,224 |

Both movers used 288 device bytes per step at 8 cells and 512 at 128.
Each traced step made 83 downloads totaling 1,416 bytes, one 8-byte
upload and six copies between device arrays of one velocity component
each. The process peaked at 1,783,947,264 bytes including compilation.

Run the first two commands in both CUDA environments. Set the environment
variable for both restart processes. Switch from 6.4.1 to 6.6.0 before
reading. Use a new directory.

```sh
julia --startup-file=no test/runtests.jl device/cuda_implicit_yee_em
julia --startup-file=no benchmark/cuda_implicit_relativistic.jl
HPIC_CUDA_IMPLICIT_ALL=1 julia --startup-file=no benchmark/cuda_implicit_restart.jl write DIR
HPIC_CUDA_IMPLICIT_ALL=1 julia --startup-file=no benchmark/cuda_implicit_restart.jl read DIR
julia --startup-file=no --threads=1 benchmark/cuda_implicit_relativistic.jl --cost
```
