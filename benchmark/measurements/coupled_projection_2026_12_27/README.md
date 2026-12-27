# Coupled charge, current and Fourier projection

The [controller](../../../docs/EMPIC_COUPLED_ERROR_CONTROL.md#stabilize-charge-current-and-fourier-projections)
accepts `source_projection=:stable_v1` as the final option in a new run.
This fixes the source and modal arithmetic at construction. Both the
proposal and the checkpoint schema identify that choice. The historical
and corrected policies can accept different stages and take different
steps from the same initial data.

## A discarded electric field

The [measurement plan](contract.txt) uses a unit periodic line with four
nodes. The only marker has zero weight, unit mass and unit charge. It
starts at rest at the second node. Gauss' law requires a spatially
constant longitudinal electric field in the absence of charge, apart
from the Nyquist mode. The initial field `[0,A,0,−A]` has neither a mean
nor a Nyquist component. The projected field and marker velocity should
therefore be zero.

The [experiment](campaign.jl) sets `A = (1+70/256) × 2^28` in Float32
and `A = (1+76/256) × 2^57` in Float64. The [historical writer](historical.txt)
uses revision `af1303904351722bc99c7fd5c5ad5cbf15c6433a`. Subtraction
left a peak field of 32. With absolute field tolerance 64 the controller
accepted it. A step of 1/32 gave a speed of 1 with CIC, 3/4 with TSC
and about 2/3 with PCS. The [new writer](new.txt) solved the active
coefficient directly and gave zero field and zero speed in all 64 cases.
The paired transform counts agreed in every case. Counts were 114 or
174 for the basic pair and 130 or 190 with the extra Maxwell correction.
These counts include initialization, the first step and its verification.

The writers cover the 32 old and 32 new layouts in each precision.
Each layout chooses a transform, a pair, a tolerance layout and a shape
family. The CIC/TSC layouts use CIC for the basic pair and TSC with the
extra correction. The other layouts use PCS.

A [fresh reader](reader.txt) passed all 1,408 checks. It restored each
raw checkpoint and archive with the matching policy. Every represented
leaf of the saved state, the diagnostics and the subsequent checkpoint
matched the writer. Trying the other policy failed in both directions
and left the destination unchanged. Peak resident memory was 872.5 MiB
in the historical writer, 941.7 MiB in the new writer and 974.4 MiB
in the reader through its last restore. These process peaks include
compilation. The new writer also ran the restart tests first.

The [tight admission check](admission.jl) sets the absolute field
tolerance to 10⁻⁴. On this host all eight historical combinations of
precision and transform refused the initial state without publishing a
field change. The stable policy admitted all eight and left each tracer
at rest. [Bounds-checked runs](verify.txt) passed 1,133 checks across the
three coupled test files, spectral projection and integer transforms,
plus 32 admission checks.

The [nested restart checks](nested.jl) passed 60 assertions. A radiating
model with a receiver kept outer schema 12. Two all-mobile collisional
models kept schemas 4 and 9 for one-sided and two-sided splitting.
The inner schema changed from 4 to 36 for stable projection. Matching
raw and archived restarts repeated the next step exactly, including
the collision generator state. Changing the inner policy on restore
failed without publishing a change.

## Charged populations and oblique waves

The restart tests use two opposite charge populations with identical
velocities and positions. With `p = precision(T)`, the three weights
are `[2^p, 1, 1]` in one population and reversed in the other. On four
unit cells, separately rounded deposits at the origin left a current
of 2 for a common speed of 1. The planar mean current was 1/2 for drift
along the grid. Stable source projection gave zero charge, current,
electric and magnetic fields after a step of 1/32 in both precisions.
Stopping one unit electron left exactly one unit of unbalanced current
at the origin or 1/4 in the planar mean.

The [additional controls](controls.jl) prescribed a three-component
current at every node, then added a moving pair at an off-grid position
whose equal weights were either 1 or `2^(p+6)`. The two contributions
cancel. The maximum absolute error in [144 measured cases](controls.txt)
was zero for CIC and TSC. For PCS it was at most 1.20 × 10⁻⁷ in
Float32 and 1.12 × 10⁻¹⁶ in Float64. These are raw currents before
the Fourier correction.

The same controls use an oblique sine wave with wave vector
`(k₀,−k₀[,0])`. The perturbation of one component by one spacing at
`A` gives half that perturbation in each in-plane component after
projection. A density proportional to the cosine independently
prescribes the longitudinal coefficient. All 48 comparisons of E, B
and J on 4² and 4³ grids agreed exactly with the represented
coefficients. This geometry avoids transform cancellation from
general roots of unity. The results do not bound errors on other grids.

## Complete steps

The [cost comparison](cost.jl) uses the two policies in the same
Julia 1.13.5 process on a shared Windows host with one Julia, OpenBLAS
and FFTW thread. Each setup regenerates two populations of 64 particles
from seed 42. A sample advances a step of 1/512, times the next step,
then takes diagnostics, writes a checkpoint and restores a fresh model.
One warmup for each case precedes five measurements with alternating
order. [Raw samples](cost.txt) include setup, step, diagnostics, save
and reload times, garbage collection, allocations and peak resident
memory. The table gives medians of the measured steps.

| Mesh, shape and arithmetic | Earlier ms | Stable ms | Earlier bytes | Stable bytes | Maximum absolute change |
|---|---:|---:|---:|---:|---:|
| 8 CIC Float64, FFTW | 7.77 | 8.62 | 8,260,830 | 8,729,543 | 1.39 × 10⁻¹⁷ |
| 4×8 TSC Float32, fixed radix-2, extra Maxwell correction | 23.20 | 25.90 | 19,451,624 | 19,530,222 | 1.12 × 10⁻⁸ |
| 4³ PCS Float64, integer range recovery enabled | 30.89 | 45.01 | 25,558,430 | 25,751,505 | 2.78 × 10⁻¹⁷ |

Changes are the largest component differences between policies across
E, B, J, positions and velocities after the two steps. All 144 checks
passed, including zero accounting defects and unchanged solver counts.
In each case the accumulated costs after two steps included 10 trials,
2,816 force evaluations and 12,288 deposition contributions. FFT counts
were 712, 932 and 832 respectively. The new controller allocates scratch
for signed sums in proportion to the grid size. The process peak was
931.4 MiB including compilation and checkpoint IO.

All ratios of median times and allocated bytes stayed below the 1.5
investigation threshold. The box step was close at 1.46. Individual
timings varied substantially. For example, two of the five stable
plane steps spent about 55 ms each on garbage collection. The controller
counts source contributions and transforms. Those counts cannot predict
the cost of certifying sums or replaying an exact deposit.

## Reproduction

Use matching Julia 1.13.5 environments for the historical revision and
the revised solver. Both environments need FFTW as a direct dependency.
The package tests also require the test environment with MPI.
Set `OPENBLAS_NUM_THREADS=1`. Use an empty folder named `history` for the
intermediate states. Run the three history commands in separate processes.

```sh
d=benchmark/measurements/coupled_projection_2026_12_27
julia --startup-file=no -t1 -O0 --heap-size-hint=800M --project="$old" "$d/campaign.jl" historical history
julia --startup-file=no -t1 -O0 --heap-size-hint=800M --project="$new" "$d/campaign.jl" new history
julia --startup-file=no -t1 -O0 --heap-size-hint=800M --project="$new" "$d/campaign.jl" check history
julia --startup-file=no -t1 -O0 --heap-size-hint=800M --project="$new" "$d/controls.jl"
julia --startup-file=no -t1 -O0 --heap-size-hint=800M --check-bounds=yes --project="$new" "$d/admission.jl"
julia --startup-file=no -t1 -O0 --heap-size-hint=800M --check-bounds=yes --project="$new" "$d/nested.jl"
julia --startup-file=no -t1 --heap-size-hint=800M --project="$new" "$d/cost.jl"
julia --startup-file=no -t1 -O0 --heap-size-hint=800M --check-bounds=yes --project="$new" test/runtests.jl models/coupled_empic models/spectral_projection.jl models/empic_integer_fft.jl
```
