# Charge lost over successive population sums

Four stationary populations occupy a single node. Write `p = precision(T)`,
`a = 2^p`, `b = 2^round(Int, 2p/3)` and `c = 2^round(Int, p/3)`.
One positive population has weights `[a, 1]`. Three negative populations
have one marker each, with weights `a-b`, `b-c` and `c+1`. Charges have
unit magnitude. Their exact sum is zero. In either precision the first
population rounds to `a`. The next partial charges are `b`, `c` and
`-1`. Each reduction removes about a third of the significand. None
triggers a test for losing half of it in one addition.

On three unit cells the uniform correction changes this residual into
`[-2/3, 1/3, 1/3]`. It leaves the electric field at the second node
equal to `-√3/(2π)` up to roundoff. Swapping the last two populations
restores zero charge and field in the original solver.

For three or more terms, including a nonzero uniform background, the
[host deposit](../../../src/coupling/moments.jl) now tracks the running
sum of absolute population contributions at each node. It bounds the
absolute partial charge before each addition. A resulting charge of at
most `sqrt(eps(T))` times this nonzero scale selects the node for exact
replay of the original marker products. This preserves earlier selections.
One or two terms keep the previous test and need no extra array. The
new check addresses severe cancellation between populations. It cannot
certify the accuracy of every ordinary sum within a population.

The [regression tests](../../../test/coupling/moments.jl) cover both
sign conventions, a nonunit charge, all four shapes on short periodic
axes, repeated images, an uncompensated unit, reversed order and the
original density scratch values. A background case gives 15.75 instead
of 16. Another case has a residual small enough for the absolute sum
but too large for the largest partial sum.

## Cost of a deposit

[The driver](check.jl) places 16,384 markers per population on a periodic
grid with unit spacing and CIC. The pair and warm cases use two and four
populations with independent positions from Xoshiro seed 918. The last
case embeds the four populations above and keeps all other markers
outside the origin's CIC support. The [original run](base-cost.txt) at
`6ff77d1d` failed six checks, each with charge −1 at the origin.
The [corrected run](fix-cost.txt) used that source with the single
`moments.jl` repair. It passed all 24 checks. At the origin all twelve
pair and warm values agreed with the original.

Each timing is the median of seven batches of five deposits in
microseconds after three warmups. Allocation is measured separately
in bytes per deposit. Each entry gives original → corrected.

| Precision | Mesh | Pair µs | Warm µs | Cancellation µs | Pair bytes | Warm bytes | Cancellation bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| Float32 | 128 | 734 → 516 | 990 → 1,522 | 1,487 → 1,754 | 2,840 → 2,840 | 3,104 → 3,680 | 3,056 → 5,528 |
| Float32 | 16² | 1,626 → 1,894 | 3,118 → 3,848 | 1,999 → 3,782 | 4,631 → 4,647 | 4,799 → 5,951 | 0 → 5,591 |
| Float32 | 8³ | 3,568 → 3,926 | 7,149 → 5,595 | 5,471 → 7,243 | 7,391 → 7,343 | 8,791 → 17,718 | 8,799 → 11,646 |
| Float64 | 128 | 272 → 273 | 1,338 → 1,075 | 1,375 → 1,600 | 0 → 0 | 0 → 1,120 | 0 → 3,848 |
| Float64 | 16² | 1,078 → 728 | 1,458 → 2,225 | 2,191 → 4,035 | 0 → 0 | 0 → 2,135 | 0 → 6,638 |
| Float64 | 8³ | 2,350 → 2,331 | 3,586 → 4,813 | 3,571 → 5,728 | 0 → 0 | 0 → 4,231 | 0 → 11,382 |

All six cancellation runs took longer with the correction. Four
populations add one grid of working precision. The existing replay
indexes the whole grid but allocates exact sums only for selected
nodes. Float32 can select additional sites even in the warm
cases. Peak process memory including compilation was 897 MB in both
runs. Other tasks were running on this workstation. These measurements
do not establish a whole-step speed ratio.

## A tracer and saved endpoints

The [original writer](base-writer.txt) at `6ff77d1d` placed a
zero-weight mobile tracer of unit charge and mass at the second node.
All four charged populations stayed at rest at the first node. After
one interval of 1/32 the full-time coupled controller gave the tracer
a velocity of −0.008614514 in both precisions, including with
`source_projection = :stable_v1`. The permuted run left it at rest.
The writer saved both raw checkpoints and checksummed archives.

The [corrected reader](fix-verify.txt) ran in a fresh process. All
24 checks on the twelve original files passed. For both precisions
and each file format it checked three outcomes.

* Schema 4 retains the original arithmetic for continuity of the
  metered history. It reproduced the original bias and matched the
  full checkpoint from an uninterrupted run after another 1/64.
* Schema 36 with the permuted populations continued with zero force
  and matched the full checkpoint after the same interval.
* Schema 36 with the erroneous endpoint failed with
  `coupled ending charge/source differs`. Saving the destination before
  and after this attempt produced identical complete checkpoint data.

The correction changes neither schema numbers nor replay tolerances.
An earlier stable file that disagrees with a fresh source calculation
can therefore be incompatible. Recompute the affected trajectory from
consistent initial data. This rejection test applies to the coupled
controller. The implicit stepper has a separate normwise charge gate.

The same process ran 86 checks on new trajectories and their raw and
archive restarts. The unmetered serial explicit and implicit models and
the stable controller kept charge, electric field and tracer velocity
zero. The legacy controller retained the bias. Restoring each new
checkpoint and advancing another 1/64 reproduced positions, velocity,
electric field and endpoint charge. All 861 checks in
`test/coupling/moments.jl` passed, including 250 new ones.
The [adjacent suites](fix-neighbors.txt) passed 2,293 checks covering
coupled restart, electrostatics, electromagnetic collections and the
implicit spectral solver. These are serial CPU results. The physical
pencils use a separate distributed moment accumulator.

## Reproduction

The measurements used Julia 1.13.5, SpectralOperators 0.1.10, FFTW 1.10.0
and MPI 0.20.29 on Windows with an Intel Core Ultra 7 265K. Julia,
OpenBLAS and FFTW used one thread each. Run the same driver from
separate Julia environments developed against the indicated revisions.
Local paths in logs are abbreviated.

```text
julia --startup-file=no --threads=1 --compiled-modules=existing --heap-size-hint=800M -O2 --project=ENVIRONMENT check.jl cost
```

For the writer use an empty directory and the original environment.
For the reader use the same directory and the corrected environment.
The verification log combines the last two driver calls and
`test/runtests.jl coupling/moments` in one process.

```text
julia --startup-file=no --threads=1 --compiled-modules=existing --heap-size-hint=800M -O0 --check-bounds=yes --project=ORIGINAL check.jl write DIRECTORY
julia --startup-file=no --threads=1 --compiled-modules=existing --heap-size-hint=800M -O0 --check-bounds=yes --project=CORRECTED check.jl read DIRECTORY
julia --startup-file=no --threads=1 --compiled-modules=existing --heap-size-hint=800M -O0 --check-bounds=yes --project=CORRECTED check.jl explicit implicit legacy stable
```

From the repository root, run the two test selections separately.

```text
julia --startup-file=no --threads=1 --compiled-modules=existing --heap-size-hint=800M -O0 --check-bounds=yes --project=CORRECTED test/runtests.jl coupling/moments
julia --startup-file=no --threads=1 --compiled-modules=existing --heap-size-hint=800M -O0 --check-bounds=yes --project=CORRECTED test/runtests.jl models/implicit_em models/coupled_empic_restart models/empic_species models/electrostatic
```
