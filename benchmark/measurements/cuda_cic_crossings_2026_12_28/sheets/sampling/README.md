# Classical D1 sheet sampling through 256 cells

At 256 cells, the largest errors for a single TSC marker per cell
occur at markers that travel just 0.062 cells. In this calculation
the dominant term is the error in approximating the smooth density
integral by the marker sum. Integrating the same continuous sheet
with the same TSC shape gives a much smaller error at those markers.

## Physical device runs

The [design](design.md) keeps the maximum error over every marker,
amplitude 1/16, length 8 and final time 1. The six grids double from
8 to 256 cells. Each marker starts at the midpoint of its stratum.
The strict continuum order interval is (1.7, 2.2) for each of five
successive refinements in both position and velocity. These are
finite-resolution results for a classical wave in one dimension.

On [CUDA.jl 6.4.1](resident641.txt) and [6.6.0](resident6.txt),
the original 128-step single-marker TSC case again missed both orders
on 128 → 256 cells. The position and velocity orders were 1.47743
and 1.03293 in Float32 and 1.52563 and 1.02953 in Float64. Doubling
the steps alone gave 1.41370 and 1.03833 in Float32 and 1.43661 and
1.03825 in Float64. With two TSC markers and 128 steps the velocity
orders passed but the position orders were 1.58149 and 1.68920.

**All ten orders passed in both precisions and both releases for
the following four cases.** All use 256 steps. The table gives the
range across both observables, all five refinements and both releases.

| Shape | Markers per cell | Float32 | Float64 |
| --- | ---: | ---: | ---: |
| CIC | 32 | 1.80073–2.10594 | 1.89943–2.10787 |
| TSC | 2 | 1.80925–2.03626 | 1.90752–2.03854 |
| TSC | 4 | 1.75282–1.99562 | 1.91207–2.01250 |
| PCS | 1 | 1.82587–2.00029 | 1.82597–2.00646 |

The [reduction](verified.txt) includes the ten other combinations
of loading, shape and step count that missed at least one order.
At 128 steps no combination tested passed in both precisions. The
32-marker CIC and one-marker PCS cases each passed in Float64.
Their final Float32 position orders were 1.55935 and 1.65709.

The [device driver](resident.jl) compares the public positions
and velocities against an independent [particle calculation](line.jl)
with truncated-power splines and a dense real sine matrix. Each
release passed 336 clock, identity and discrete trajectory assertions
for 168 runs. The largest normalized deviation was 4.534 × 10⁻⁶ in
Float32 and 2.673 × 10⁻¹³ in Float64, below 6 × 10⁻⁵ and 10⁻⁹.
The warmed final step reported zero CUDA allocation bytes in all
runs. Host allocations ranged from 17,808 to 22,000 bytes in 6.4.1
and from 9,760 to 12,656 bytes in 6.6.0. Single synchronized timings
on the shared workstation do not establish sustained throughput.

## Why the TSC order drops

Write h = 8/m, k = π/4 and a = k sin(1)/16. At a stationary
compression or expansion node the continuous map changes the nearby
label spacing to (1 − a)h or (1 + a)h in the limit of fine meshes.
At compression the weights of the two nearest labels are
3/4 − (1 − a)²/4 each. Two more labels at initial offsets ±3h/2
contribute (3a/2)²/2 each. At expansion only the nearest pair
contributes, with weights (1 − a/2)²/2 each.

| Node | Limiting TSC marker sum | Exact density | Difference |
| --- | --- | --- | ---: |
| Compression | 1 + a + 7a²/4 | 1/(1 − a) | +0.00120610 |
| Expansion | 1 − a + a²/4 | 1/(1 + a) | −0.00121194 |

The [host calculation](decompose.txt) checks these limits separately
from the force and trajectory errors. On grids from 256 to 2,048,
the marker sums and integrated densities approached their respective
limits at orders within 0.01 of two. The limits differ.

To connect these results with the actual maximizing markers,
[decompose.jl](decompose.jl) compares displacements x to the
unit oscillator displacement ξ at the same Verlet times. For the
calculated acceleration F(x), the forcing of the oscillator error
is F(x) + x. At each step insert three intermediate accelerations.

1. I gathers the exact nodal acceleration on ξ.
2. S gathers the grid solution after integrating the continuous
   density against the particle shape on ξ.
3. M uses the finite marker sum on ξ with the same field solve and
   gather.

The four contributions are I + ξ, S − I, M − S and F(x) − M + x − ξ.
Their sum is exact in real arithmetic. For N steps let
φ = 2 asin(1/(2N)). At kick n the response at time 1 has weights
sin((N − n)φ)/(N² sin φ) for position and cos((N − n)φ)/N
for velocity, halving the last velocity weight. Add the known
Verlet time error of the oscillator. In forty comparisons the
normalized reconstruction error was below 1.28 × 10⁻¹⁵. Doubling
the Gauss rule from six to twelve points per polynomial interval
changed the integrated densities by less than 1.34 × 10⁻¹⁵ at the
four sampled times per trajectory.

The signed terms below are measured at the maximizing markers for
m = 256, N = 128 and one centered TSC marker per cell, in units of
10⁻⁶ times the wave amplitude.

| Quantity | Time | Gather | Integrated source | Sampling | Feedback | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Position | −0.287 | −0.385 | −0.390 | +38.176 | +0.105 | +37.219 |
| Velocity | −0.079 | +1.050 | +1.067 | −136.711 | −0.597 | −135.270 |

Restricting the source difference in M − S to the 17 nodes within
eight spacings of expansion gave +37.898 and −135.869 in the same
units. The 20 nearby markers moved at most 0.389 cells from their
initial centers over the full trajectory. Other markers crossed
cell faces. The local contribution accounts for most of each peak
without requiring a face crossing there. Unlike these TSC markers,
the single-marker CIC maxima at the same resolution occur near
displacements of 0.508 and 0.469 cells on the reference sheet.

At two TSC markers per cell the 256-cell position maximum moves
to a fast marker. Time error contributes +7.787 out of +30.527
in these units. The sampling term there is just +0.018. This
explains why reducing the time interval helps at the denser load.

## Repeating the original tests

The three original commands [repeated on CUDA.jl 6.6.0](controls.txt)
each exited 1. All 24 failed assertions remain in the record. The
largest change in any of the 108 spatial orders from the archived
values was 7.33 × 10⁻¹⁴.

| Original experiment | Passed | Failed |
| --- | ---: | ---: |
| Mixed-sign paired face heat | 164 | 4 |
| Proper TSC spatial and CIC temporal checks | 178 | 14 |
| Classical CIC with one centered marker | 84 | 6 |

The proper TSC failures are on 8 → 16 cells. In each precision
the parallel D1 position and all six D3 comparisons miss. The
[nonlinear harmonic study](../../../cuda_proper_harmonics_2026_12_28/README.md)
isolated the second harmonic for the first of these. Its sampled
linear response already misses all six D3 thresholds. The
[16 → 32 → 64 results](../../../cuda_cartesian_proper_2026_12_27/README.md)
are separate experiments. The [order bounds](../../../cuda_sound_coordinates_2026_12_28/knots/orders/README.md)
also exclude the original D1 Float64 TSC orders under the stated
discrete agreement requirement.

## Separate mixed-sign heat control

For the [paired heat](../../../cuda_paired_faces_2026_12_27/README.md)
wave let A and C denote the sums of the active diagonal and
off-diagonal conductivities, respectively. The one-dimensional
five-point stencil on the plane index has coefficients
(C/4, A, −2A − C/2, A, C/4) divided by h², with h = 4/m.
For the mixed-sign guide the absolute row sum is G = 4A/h².
If the pressure samples have absolute errors at most ε, their
contribution to rate error is at most Gε or 4Gε on the next mesh.

Let e and f be the undisturbed pointwise continuum errors on
successive meshes. Sufficient conditions on input precision alone
are `e − Gε > 2^1.8 (f + 4Gε)` and `e + Gε < 2^2.2 (f − 4Gε)`.
With ε = 2⁻ᵇ for the given pressure range, the
[calculation](heat_precision.py) gives [sufficient significand
lengths](heat_precision.txt) of 27 and 28 bits for the D2 pairs
16 → 32 and 32 → 64. These bounds omit subsequent arithmetic error.
They do not imply failure at every lower precision. An independent
stored-flux calculation reproduces the Float32 pointwise orders
1.83585 and 1.59990 there. The corresponding Float64 orders are
1.81973 and 1.95772. The original D2 and D3 8 → 16 checks miss
even with exact sampling. Mesh sizes above 64 in this control are
host calculations only.

## Reproduction

Use source `3ddb71b4` and these scripts in the same tree on Windows
with Julia 1.13.5. Set OPENBLAS_NUM_THREADS to 1. Use
`--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --heap-size-hint=1500M`.
Each Julia command used a fresh process. The device runs used an
RTX PRO 4000 Blackwell outside MPI with scalar indexing disabled.

* Run [sweep.jl](sweep.jl) for the [52 checks](sweep.txt) against the
  plane calculation. Run [decompose.jl](decompose.jl) for the 68 checks
  of the forcing and limiting densities.
* Run [resident.jl](resident.jl) once per CUDA.jl project. Each must
  load the package from this same tree. Keep the two logs separately.
  [verify.py](verify.py) recomputes all device orders and lists every
  successful sequence using the original interval.
* Run `python -B heat_precision.py` to compare the rate calculation
  with the archived device data and evaluate the input bounds.
* From the checkout root run the original Julia commands below with
  CUDA.jl 6.6.0, saving combined output in one log per command.
  Pass the three log paths in order to [controls.py](controls.py).
  It compares each spatial order decision to the archived result.

      benchmark/cuda_paired_conduction.jl
      benchmark/measurements/cuda_cartesian_proper_2026_12_27/waves.jl
      benchmark/cuda_cartesian_electrostatic.jl --single
