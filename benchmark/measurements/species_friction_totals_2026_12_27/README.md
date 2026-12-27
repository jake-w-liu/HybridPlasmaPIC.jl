# Ion drift when the total flux rounds

The two charge densities are 1 and `d = 1/2 + 2eps(T)`. Both species
move at 3/4 and the magnetic field vanishes. Each deposited flux
represents the velocity exactly, but their sum is halfway between two
representable values. At `η = 1` the [earlier stepper](before-coflow.txt)
gives a field of −2⁻²³ in Float32 and −2⁻⁵² in Float64 for charges 1
and 2. Starting from zero pressure gives positive heat even with equal
charges.

In the [stepper tests](../../../test/models/hybrid_pic_friction.jl),
`A` is the actual second flux minus `3d/4`. The slips are `−A` and
`A/d`. For charge `q` on the second population,

```text
G = (q − 1) A / (1 + q d)
S = A² (1 + q/d) / (1 + q d)
```

These equations distinguish false co-motion, a spurious force from
rounding the total, and incorrect charge weights. The tests cover
the two adjacent speeds, the common speed, charges 1 and 2, a cold
start, pressure after one step and both ion recoils. A positive step
must stay below the recommendation. The two focused suites passed
570 checks with bounds checking enabled on Julia 1.13.5.

The [rational comparison](reference.jl) uses 96 cells each for 2, 3,
6 and 12 species at both precisions. Densities vary by random powers
of two and integer factors. Half the cells share all three velocity
components exactly. The others perturb one flux by a single spacing.
The oracle forms the totals from the stored densities, fluxes and
charge ratios with exact fractions. It checks every exact zero, and
the relative errors of every normal nonzero field, heat and recoil.
The [largest errors](reference.txt) were 3.22 machine epsilons or
less in Float32 and 4.26 or less in Float64. This comparison excludes
relative errors on subnormal nonzero outputs.

## Cost and storage

[The mixing and force benchmark](costs.jl) uses 32,768 cells on a
shared Windows workstation with an Arrow Lake CPU and one Julia and
BLAS thread. Each time is the median of nine samples of twelve pairs
of calls after warm-up. The logs keep all samples on the
[earlier](before-kernels.txt) and [updated](after-kernels.txt) source.
The last two workloads use two populated species. The earlier solver
failed both accuracy controls in each precision. All the other dense
profiles use three species. The random profile uses Xoshiro seed 1234.

| Cells | Earlier Float64 ms | Updated Float64 ms | Earlier Float32 ms | Updated Float32 ms |
| --- | ---: | ---: | ---: | ---: |
| Three distinct drifts | 1.877 | 1.369 | 1.558 | 1.237 |
| Random velocities and weights | 2.051 | 1.305 | 1.194 | 1.246 |
| Shared velocity and exact totals | 2.623 | 1.644 | 1.711 | 1.375 |
| Sparse | 1.408 | 0.934 | 0.932 | 0.866 |
| Single | 0.501 | 0.412 | 0.495 | 0.416 |
| Shared velocity and rounded totals | 1.848 | 2.882 | 0.834 | 2.271 |
| One-spacing difference | 1.667 | 4.565 | 0.843 | 3.900 |

Every updated profile allocated zero bytes after warm-up. The revised
kernel groups the three component checks and skips a redundant division
when all drifts vanished. Both dense mixtures improved in Float64. The
Float32 random profile took longer, as did the profiles requiring
pairwise evaluation in every cell. The earlier kernel gave the wrong
field in both of the latter profiles. Timings vary with system load.

The [discarded cache](discarded-cache.txt) retained a vector of corrected
velocities for each ambiguous species and cell. On the two-species
Float64 test the workspace grew from 6,293,008 to 10,755,408 bytes.
The final implementation retains one byte per cell in a grid array.
The two-species Float64 workspace used 6,325,776 bytes before and after
the first invocation, up 32,816 bytes from the original implementation.
The low three bits identify components requiring pairwise differences
and bit 3 means that every drift vanished. Cells near cancellation
require extra work proportional to the square of the species count.
Summary sizes refer to Julia objects, excluding compiler memory and
external resources. The extreme-range rational path has separate costs.

The [complete stepper](../species_friction_2026_12_27/run.jl) uses
256 cells with 16 markers per cell per species and two counterstreaming
beams. It checks the analytical first kick and heating, then restores
the raw checkpoint and archive and compares the next state. The
[earlier](before-run.txt) and [updated](after-run.txt) runs each passed
these controls. The following medians use samples 1–7. Sample 0 includes
compilation. Peak resident memory through this workload, including
compilation and the two precision controls, was 900.9 and 824.5 MiB.
The short samples and concurrent jobs limit the timing comparison.

| Operation | Earlier ms | Updated ms | Earlier bytes | Updated bytes |
| --- | ---: | ---: | ---: | ---: |
| Construct and initialize | 0.7800 | 0.6943 | 1,732,850 | 1,733,250 |
| Advance | 1.4069 | 1.2650 | 20,581 | 20,613 |
| Energy budget | 0.0200 | 0.0188 | 112 | 112 |
| Write checkpoint | 18.9658 | 14.1851 | 654,780 | 654,796 |
| Restore checkpoint | 2.1458 | 1.7406 | 1,070,625 | 1,075,128 |
| Write archive | 75.7680 | 64.6132 | 1,752,908 | 1,752,924 |
| Restore archive | 3.6799 | 2.8269 | 1,549,912 | 1,554,447 |

## Uniform solution

[The refinement test](temporal.jl) uses one particle of each species
per node on eight periodic cells. The charges are 1 and 2, the masses
1 and 4 and the charge densities both one. Initial speeds are ±1/4
and the initial pressure is 1/8. With `γ = 2`, `η = 1/4` and zero
magnetic field the exact relative speed and pressure are

```text
Δ(t) = exp(−3t/8)/2
p(t) = 1/8 + (1 − exp(−3t/4))/12
```

The comparison uses `1 − h/2` for the velocities and `1` for pressure.
An [initial trial](rejected-step.txt) with `η = 1/8` and four steps
failed the timestep recommendation before any advance. The retained
8, 16, 32 and 64 step trials check momentum to 16 machine epsilons and
require orders between 1.5 and 2.6 on successive pairs through 32 steps
for Float32 and through 64 for Float64. The [earlier](before-temporal.txt)
and [updated](after-temporal.txt) errors agreed at every level. Orders
ranged from 1.996 to 2.105 for relative speed and 2.005 to 2.019 for
pressure. The largest absolute momentum errors were 2.98 × 10⁻⁷ in
Float32 and 2.78 × 10⁻¹⁶ in Float64.

## Open Hall replay

The [two historical writers](legacy.jl) use an empty high-charge
tracer for v1 and two occupied species for v2. Each saves both formats
at initialization and after one step. A fresh process loads the eight
records, compares every saved value after allowing for the endpoint
electric field and the policy identifier, then writes and restores v3
and checks the next step. The [results](restart.txt) include the old
and restored values of the transverse field. At the middle node the
initial value changed from −2⁻⁵² for v1 and −2⁻⁵⁴ for v2 to zero.
The [mixed Ohmic tests](../../../test/models/open_hall_mixed_ohmic.jl)
also reject an older field paired with the new policy, and vice versa.

## Reproduction

Use Julia 1.13.5 and three instantiated projects with MPI.jl and
HybridPlasmaPIC pointing to `b8eef1a5` for `$v1`, `d25a8177` for `$v2`
and the current checkout for `$v3`. Run from the checkout root. The
`$v2` kernel test ends with the recorded accuracy failure.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$dir = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
$here = "benchmark/measurements/species_friction_totals_2026_12_27"
$beam = "benchmark/measurements/species_friction_2026_12_27/run.jl"
foreach ($project in $v2, $v3) {
    foreach ($script in "$here/costs.jl", "$here/temporal.jl", $beam) {
        julia --startup-file=no --threads=1 --heap-size-hint=2G --project="$project" "$script"
    }
}
julia --startup-file=no --threads=1 --heap-size-hint=2G --project="$v3" "$here/reference.jl"
foreach ($version in "v1", "v2") {
    $writer = if ($version -eq "v1") { $v1 } else { $v2 }
    julia --startup-file=no --threads=1 -O0 --project="$writer" "$here/legacy.jl" write $version "$dir/$version"
    julia --startup-file=no --threads=1 -O0 --check-bounds=yes --project="$v3" "$here/legacy.jl" read $version "$dir/$version"
}
```
