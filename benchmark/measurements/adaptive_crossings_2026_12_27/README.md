# Ion orbits and transverse heat at a refinement interface

The orbit measurements use the periodic Float64 `AdaptiveYeeHybridPIC`
on 15 leaves and a uniformly fine control on 64. Four charged tracers
cross a refinement boundary, two at x = 1 and two at the periodic seam,
in both directions. The separate [heat test](#transverse-heat) measures
a nonvanishing error in the two-point face flux.

## Reproduction

From this directory, pass a fresh empty scratch directory `DIR` and a
project `PROJECT` with this checkout developed. Use one Julia thread
and set `OPENBLAS_NUM_THREADS=1`. Run each line in its own process.

```sh
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --heap-size-hint=2G --project=PROJECT run.jl write DIR
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --heap-size-hint=2G --project=PROJECT run.jl read DIR
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --heap-size-hint=2G --project=PROJECT transverse.jl
```

The [write](write.txt) and [read](read.txt) logs give the Git revision
and a SHA-256 digest over the sorted `src/**/adaptive_yee*.jl` sources
with LF line endings. Both used `4ac99c12` with the same digest during
other development on the workstation. Julia 1.13.5 ran on Windows 11,
Intel Core Ultra 7 265K, with FFTW.jl 1.10.0, MPI.jl 0.20.29 and
SpectralOperators.jl 0.1.10. These are local serial runs only.

## Crossing time and cadence

The box has sides (2, 3, 1). The first cell of a 2×2×2 base is split
eight ways. The uniform control uses a 4×4×4 mesh. The background
density is four, B is a unit field along z, q = 2⁻³⁸ and q/m = Ω = 4.
The low charges let the zero electric trial pass the field tolerance
of 10⁻⁸. [The script](run.jl) verifies zero E, unchanged B and zero ion
electric work throughout each refinement history. This isolates the
orbit and current deposit from nonlinear field feedback.

The complex velocity is `v(t) = v₀ exp(−iΩt)` and the displacement is
`(v(t) − v₀)/(−iΩ)`, with signed initial speed ±1/8 along x. Place each
marker a distance `|v₀| sin(Ω t*) / Ω` from the crossing. The two times
are 25/256, between macro boundaries, and 1/8, exactly halfway through
the run. Each trajectory covers one radian over 1/4 time unit.

A midpoint step of size h turns the velocity through `2 atan(Ωh/2)`.
The position follows from the same displacement formula using the
discrete velocity. Compare these cumulative angles with Ω t* to predict
when the orbit enters or leaves the fine region. Entry retries a coarse
proposal as two half steps. Exit completes the macro on half steps.
Since midpoint rotation lags, a continuous exit exactly on a boundary
can require one further split macro.

For each of the 180 macros in the refinement histories, the script
checks the schedule and the exact total charge, nodal continuity and
current paired with three constant fields. A separate geometric test
intersects each lifted segment with every x slab and periodic image.
Each marker stays inside a single y and z strip on each level. The
time-weighted charge of every leaf agrees exactly with the deposit.
The largest position or velocity difference from the discrete orbit
over all 16 histories was 6.67 × 10⁻¹⁶. The bound is 16 times the number
of macros times the local solver tolerance of 10⁻¹².

| Crossing t* | Motion | Split macros at 2, 4, 8, 16 | Position and velocity orders over successive halvings |
| --- | --- | --- | --- |
| 25/256 | Fine to coarse | 1, 2, 4, 7 | 1.967, 1.991, 1.894 |
| 25/256 | Coarse to fine | 2, 3, 5, 10 | 1.188, 1.713, 1.998 |
| 1/8 | Fine to coarse | 2, 3, 5, 9 | 1.188, 1.713, 1.876 |
| 1/8 | Coarse to fine | 1, 2, 4, 8 | 1.967, 1.991, 1.998 |

The uniform control uses 4, 8, 16 and 32 steps and gives orders 1.990,
1.997 and 1.999. With n adaptive macros of length h and f of them
split, the leading phase lag is

```text
n (Ωh)³ / 12 × (1 − 3f/(4n)).
```

Two half steps contribute one quarter of a whole step's cubic lag.
When f goes from 2 of 2 to 3 of 4, the factor grows from 1/4 to
7/16. That reduces the leading observed order by log₂(7/4) ≈ 0.807.
Dividing the measured errors by this factor gives orders 1.967–1.998
for all adaptive orbits. The 1.9–2.01 check on this diagnostic uses
the next term of the atan expansion. The raw orders above retain the
actual alignment effect.

## Cost at a common error budget and restart

Both meshes take sixteen macros for the timing comparison. Since
`x − 2 atan(x/2) ≤ x³/12` for x ≥ 0, their common end-point error
limits are `|v₀|/(12 × 16²)` in velocity and that value divided by Ω
in position. Both met the limits at both crossing times. At t* = 1/8
the maximum position and velocity errors were 6.355 × 10⁻⁶ and
2.542 × 10⁻⁵ on the adaptive mesh and 1.017 × 10⁻⁵ and 4.067 × 10⁻⁵
on the uniform mesh.

These are the second measurements for each mesh, at t* = 1/8.
All listed calls reported zero compilation time. The first measurements,
with compilation, are in the raw logs. Allocation uses decimal MB.
The process high-water marks were 1.95 GB during writing and 1.75 GB
during reading. Other jobs were active. Single samples on these small
problems give no production speed estimate.

| Mesh | Build (s) | Sixteen steps (s, MB) | Readout (ms) | Save raw, archive (ms) | Load raw, archive (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive | 1.249 | 0.345, 176.9 | 0.158 | 36.2, 98.8 | 28.4, 29.2 |
| Uniform fine | 3.046 | 1.931, 466.9 | 0.278 | 125.0, 185.9 | 162.6, 130.4 |

All eight fresh-process restores into independently built models
reproduced the complete checkpoint, detached diagnostics and next
step exactly. These trajectories do not exercise remeshing, finite
pressure, magnetic feedback, or a change of backend.

## Transverse heat

[The separate test](transverse.jl) sets the passive reservoir density
to `T = 1 + min(y, 1 − y)` in a periodic unit cube with diagonal
diffusivity (1, 0, 0). The profile is constant along x. Its physical
heat flux vanishes. A uniform mesh preserves the state exactly.

Refine the x < 1/2 slab once. For coarse width h = 1/n, adjacent
coarse and fine leaf centres now differ by h/4 in y, even though their
shared face is normal to x. The profile is linear in each leaf. The
two-point formula divides this temperature difference by the normal
centre spacing 3h/4, so the spurious flux density has magnitude 1/3.
Its sign alternates across the fine tiles. Opposite signs cancel in
the coarse cell while each fine neighbour gains or loses heat.

The [measurements](transverse.txt) reproduce that prediction on all
32, 128 and 512 interface tiles at n = 2, 4 and 8, including the seam.
The maximum change of temperature after one step of duration h²/16
is h/24, giving 1/48, 1/96 and 1/192. The uniform controls give zero.
The shared diffusion operator was run at all three resolutions. A full
public hybrid step on 8 and 36 leaves at n = 2 gives zero and 0.0208333.
Total heat is conserved throughout. The normal flux error persists
under refinement, so the test does not qualify the two-point stencil
for transverse gradients. It measures a limitation of the documented
law. No transport law or acceptance threshold changed.
