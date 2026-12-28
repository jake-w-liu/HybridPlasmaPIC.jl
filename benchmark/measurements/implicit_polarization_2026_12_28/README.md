# Implicit electromagnetic waves on one NVIDIA device

These [measurements](measurements.md) cover a periodic plasma and
conducting plates on an RTX PRO 4000 Blackwell. The baseline was
`2a56e9cc`. The trial included `42126acd` and `7f342ca8`. The last
two runs included the sign check in `a9498813`.

| Julia 1.13.5 run outside MPI | Checks passed | Coverage |
| --- | ---: | --- |
| [Baseline, 6.6.0](base6.txt) | 4,148 | Six device suites before the new witnesses |
| [Trial, 6.4.1](trial641.txt) | 5,351 | Orbit integration, charge, work, convergence, six suites and historical continuation |
| [Final, 6.6.0](trial6.txt) | 5,479 | Includes waves, long oscillator, signed beams and reflected particles |
| [Follow-up, 6.4.1](final641.txt) | 495 | Sign, fixed charge, loading, work, pressure, oscillator and reverse continuation |

These selections overlap.

## Independent references

The [orbital reference](oracle.jl) integrates translated cubic and quadratic cardinal basis functions in 256-bit arithmetic using their truncated-power antiderivatives. It reconstructs the winding from measured endpoint velocities, checks the electric and magnetic curl pair on the two endpoint fields, and evaluates charge, current, Lorentz motion, work and energy separately. It does not call the solver's stencils or Fourier routines.

For a spatially homogeneous magnetized plasma the transverse complex electric field and velocity evolve under the matrix with rows (0, 1) and (−1, 2i). The controls compare directly with both its matrix exponential and a product of Cayley rotations for alternating widths. The cavity test evolves both polarizations of a standing wave and separates time error from mesh error by retaining the other discretization in the reference.

The [subcell test](loading.jl) uses both rotating polarizations at a phase of π/2 per cell. The squared modulus of the cubic gather integrated over one cell is 136/315. Independent midpoint quadrature over interchangeable marker layers has fourth-order convergence here. The first derivative matches at both ends of the interval. The reference uses exact rationals for every loading factor.

The [oscillator](monitor.jl) uses 4,096 cells and 65,536 particles for 96 accepted steps, with 80 timed samples. Each 16-step checkpoint compares electric field and velocity against the exact time-discrete rotation. The memory sample follows three full Julia collections and synchronization of both the solver and current stream. Shared-machine times are descriptive.

The [PEC pressure check](walls.jl) uses a charge-balanced ballistic pair. Each population contributes half of the total mass. At speed 0.5 each simultaneous contact delivers a signed impulse of one Lorentz factor, including the initial outward contact. Through 240 fine steps the exact sequence of contact times is 0, 16, 32, 48, 64, 80, 96 and 112. The second macro interval ends exactly at a plate at t = 80.

## Earlier failures

The [initial probe](probe6.txt) admitted eight damaged mean fields.
A [coarse temporal order](stationary.txt) was 1.88262 at 4–8 steps.
The exact discrete map gave the same order. The later runs retain
that pair and check the 1.9–2.1 range on 8–64 steps. Twelve [loading
checks](pairedbase.txt) failed when the first reference used a Float32
literal in place of a multiplication. The explicit polynomial includes
exact checks at zero and one half. The [baseline repeat](baseextra.txt)
passed all 38 checks. A [formatter error](formaterror.txt) changed a
negative hexadecimal literal. The package test uses a named positive
constant and its negative. The probes here spell negative powers
of two with `ldexp`.

## Reproduction

Copy the probes to an empty directory with a baseline checkout named
`baseline` and a second copy named `src`. Apply the two solver changes
and tests to `src` and add the sign correction after the 6.4.1 trial.
Select a project with the indicated checkout, MPI and CUDA.jl version
for each command. Use one BLAS thread and Julia 1.13.5 with
`--startup-file=no --threads=1,0 --gcthreads=1 --heap-size-hint=1100M`.
Run each row in a fresh process. Keep the generated history, paired6,
fixed641 and fixed660 directories between commands. The probes omit
the separate formatting step from the original runs.

| Checkout | CUDA.jl | Arguments after the project switch |
| --- | --- | --- |
| baseline | 6.6.0 | `prologbase.jl suitebase.jl` |
| baseline | 6.6.0 | `prologbase.jl probe.jl write history` |
| baseline | 6.6.0 | `prologbase.jl pair.jl before` |
| baseline | 6.6.0 | `prologbase.jl baseextra.jl` |
| src | 6.4.1 | `prolog.jl verify.jl` |
| src with sign check | 6.6.0 | `prolog.jl integrated.jl` |
| src with sign check | 6.4.1 | `prolog.jl final641.jl` |
