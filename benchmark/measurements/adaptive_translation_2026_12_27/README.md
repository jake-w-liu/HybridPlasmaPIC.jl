# Periodic translations of adaptive Yee fields and particle paths

Translating the same physical data used to change the answer. The
[baseline](baseline.txt) is a source archive of
`fbbb5acd5948ddc949606d3068312603d311edcd`. The [local ordering](local.txt)
has zero discrepancies in all the translation checks. The
[historical ordering](legacy.txt) reproduces all 32 baseline rows after
excluding costs. See the [measurement contract](contract.md) and
[restart instructions](../../../docs/ADAPTIVE_YEE_TOPOLOGY.md#geometry-and-restart).

## Two small counterexamples

A unit charge in a periodic 2³ mesh with unit cell widths travels from
(1/8, 1/8, 1/8) to (3/8, 3/8, 3/8). Set the electric integral to one
on the positive x edge at (0, 1, 1), zero on the other edges, and take
its discrete curl for the magnetic flux. Translate the trajectory and
the field one cell in x.

| Quantity | Historical ordering | Local ordering |
|---|---|---|
| Work before and after translation | 5/16, −1/16 | 1/16, 1/16 |
| Difference of the electric path averages | (1/4, 0, 5/4) | (0, 0, 0) |
| Difference of the magnetic path averages | (1, 1, 1) | (0, 0, 0) |

Each individual result satisfies nodal continuity and the work identity
`sum(e .* impulse) == sum(Eavg .* displacement)`. Those checks alone
miss the loss of translation symmetry. The script also exercises an
oblique path, a crossing and a path lying on a face. It repeats the
experiment in a mesh with every odd x slab refined.

For a field-only test, use a periodic 4×2×2 mesh of size (1, 1/2, 1/2),
split every odd x slab and integrate `Ey = Bz = sin(4πx)` over the
appropriate edges and faces. All other components vanish. Both initial
Gauss residuals are exactly zero. Four vacuum steps of size 1/128 gave
the following maximum discrepancies after dividing the electric
integrals by the edge lengths and the fluxes by the face areas.

| Shift | Historical E | Historical B | Local E and B |
|---|---:|---:|---:|
| x by 1/2 | 0.0904624 | 0.0246041 | 0 |
| y by 1/4 | 0.1434401 | 0.0469846 | 0 |
| z by 1/4 | 0.1628648 | 0.0505346 | 0 |

The historical electric Hodge applied to a unit y field already differs
by 1/64 under each shift. The corresponding uniform mesh gives zero
translation error for either geometry. Float32, a 4³ base, and level
splitting with initially constant B also give zero translation error
with local ordering. The result tests invariance under these translations.
It does not establish rotational symmetry or spatial convergence.

## What changed

Global vertex and edge indices selected the root and neighbours of the
electric spanning tree. Global face order selected the reference tiles,
tetrahedron order and magnetic dual trees. The corrected construction
orders these choices by geometry inside the leaf. A further test found
that a trajectory lying on a periodic seam followed the positive-side
leaf, while the translated interior face could follow the negative side.
The default now uses the positive side at both locations. This determines
the normal E, tangential B and residence time assigned to each leaf.

[The moving-refinement test](../../../test/coupling/adaptive_yee_translation.jl)
maps vertices, oriented edges and oriented faces independently by their
coordinates on an unequal-sided 3×2×2 mesh. It translates a corner
refinement in both directions and checks work, continuity, residence,
the full field step, coarsening and the mesh energy ledger. Before
fixing the coplanar trace, six path-average assertions failed. In the
uniform case the normal electric averages were −1829/280 and −1197/904.

[Four negative controls](controls.txt) restored one old choice at a
time in a disposable Julia process. The inputs were the refined
4×2×2 particle mesh with unit base widths and the oblique, crossing
and coplanar paths of `translate.jl`. The electric test vector was
`mod(7i, 19) − 9` on edge i, and the magnetic test vector was its curl.
The Hodge column uses the electric mass applied to a unit y field on
this same mesh. Each entry is the largest absolute difference over the
three shifts. Restoring the corrected methods returned all four values
to zero.

| Change in isolation | Hodge | Impulse | E average | B average |
|---|---:|---:|---:|---:|
| Start the tree at vertex slot 1 | 0.25 | 0.68850 | 11.471 | 109.021 |
| Skip the local neighbour sort | 0.125 | 0.25000 | 8.102 | 119.404 |
| Keep the original boundary order in `_ayc_local_faces` | 0 | 0.23873 | 17.268 | 171.001 |
| Admit both sides in `_ayc_owns_trace` | 0 | 0 | 20.618 | 173.660 |

The [three-level test](levels.txt) translates the same three-dimensional
refinement and medium by (1, 1, −1) base cells and by the reverse shift.
It compares an unpartitioned field step against two successive pairs of
finest intervals on three partitions. Both runs start on 75 leaves, move
to 82 leaves, then finish a second macro step. Every mapped cochain,
clock, splitting increment, rounding increment and transfer ledger agrees
exactly. The signed mesh work was 6.3491261662 in each case.

## Joint refinement still fails a stationary-field check

The [stationary test](stationary.txt) sets E to zero and B to a unit z
field in alternating coarse and refined slabs. It measures

```text
sqrt((δeᵀ H_E δe + δbᵀ H_B δb) / volume)
```

relative to the initial cochains. At fixed base width h = 1/4, halving
the macro duration three times reduced the error at time 1/32 by factors
3.99887, 3.99972 and 3.99993. Both the single-rate control on the same
mesh and the single-level control give exact stationarity. At h = 1/4,
the full 4³ mesh, the periodically repeated 2³ tile and the partitioned
zero-current run agree exactly.

At fixed macro duration divided by h of 1/32, the first-step error stays
at 9.73927 × 10⁻⁶ across the six tile scales. The error at time 1/32
also fails to decrease in this experiment.

| 1/h | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| Final error × 10⁵ | 1.943 | 3.848 | 7.396 | 12.621 | 14.540 | 15.320 |

These runs use a two-cell periodic tile at each scale, with the explicit
unit-box comparison at 1/h = 4. The model's independent magnetic kicks
need not cancel at intermediate times. The exact split and rounding work
ledger still closes. Joint mesh and time accuracy and wave transmission
through interfaces remain open.

## Replay and costs

`resume.jl` writes raw checkpoints, checksummed archives and an independent
next-operation checkpoint. The reader starts in a new process, verifies
rejection with the opposite convention and checks the entire state before
and after the next accepted step or finest interval. Comparison includes
types, array axes, values, clocks, receipts and pending phases. The
[geometry tests](../../../test/models/adaptive_yee_geometry.jl) separately
exercise damaged policies, clocks, work and receipts.

The [frozen writer](write-v1.txt) and [historical reader](read-v1.txt)
passed all 16 cases in both formats. The 32 correct loads and the next
operation matched the frozen writer exactly. Each attempted load into
the default geometry failed and left its destination unchanged.
The [local writer](write-v2.txt) and [local reader](read-v2.txt) passed
the same 32 continuations and rejected all 32 attempts to read these
records with the historical convention. The logs record the required
`legacy_numbering` value as `requested`.

| Group | Cases in the logs |
|---|---|
| Vacuum | `vacuum`, `weighted`, `diagonal` exercise each field schema |
| Conducting sourced field | `sourced`, `sourcedgrid` before and after a mesh change |
| Partitioned Maxwell | `mr` at synchronization, `mrgrid` and `mrsource` with a pending interval after regridding |
| EMPIC | `empic`, `empmr` on a fixed mesh, `empone`, `empohm`, `empgrid` on a changed mesh |
| Hybrid | `hybrid`, `hybridgrid` and `hybridheat` with local ion steps, including a remeshed limited heat flux |

The field-only starts use nonzero `Ey = cos(πx)` and its discrete curl.
The prescribed-current path has zero drive. EMPIC uses two opposite
charges with drift. The hybrid model uses a moving ion, path density
and unit Bz. The sampled raw read of `mrsource` took 1.04 s and
allocated 478 MB for the historical convention. The next finest interval
took 16.9 ms and allocated 6.78 MB. The corresponding local read took
0.96 s and allocated 465 MB. The next interval allocated 5.65 MB
and took 514 ms after a raw load and 7.91 ms after the archive load.
The highest writer and reader process RSS values were 1.98 GB and
1.95 GB for the historical campaign and 1.94 GB and 1.93 GB for the
local campaign.

The adaptive vacuum block of
[`test/device/cuda_models.jl`](../../../test/device/cuda_models.jl)
ran in isolation on an NVIDIA RTX PRO 4000 Blackwell. Its 28 checks
passed on both [CUDA.jl 6.4.1](cuda641.txt) and [6.6.0](cuda660.txt).
They include the original serial comparison and work limits, transfer,
both replay formats, a subsequent step in each convention and rejection
of mismatched geometric policies in both directions. These CUDA runs
generated both formats with the changed code. Their scope is resident
vacuum Maxwell. The CPU translation results above use exact arithmetic
and represented cochains.

A local timing sample for the 4×2×2 Float64 wave follows. The first call
can compile code. MB means 10⁶ allocated bytes.

| Call | Baseline ms | Local ms | Baseline MB | Local MB |
|---|---:|---:|---:|---:|
| Field construction and initialization | 24.1 | 45.7 | 22.2 | 22.8 |
| First step | 49.4 | 51.0 | — | — |
| Next three steps together | 29.9 | 26.2 | 10.7 | 9.62 |

The highest process RSS reported in those campaigns was 1.87 GB and
1.96 GB, respectively. Particle coupling setup on the refined 4×2×2
mesh took 1.09 s and 1.12 s and allocated 688 MB and 675 MB. These are
individual samples on a shared workstation. They give no production
speed estimate.

The second three-level comparison took 10.14 s with zero reported
compilation time and allocated 5.33 GB cumulatively. Peak process RSS
was 2.28 GB. The two CUDA logs include compilation and replay. The
captured CUDA checkpoint and test Git blob IDs are
`1b8640a091ed92fab188bf532cd78c44ed0c7eb8` and
`0ca8501a83a82b4984fccd688a2c44c47af6b401`.

## Existing convergence checks

The [unchanged benchmark runs](orders.txt) passed the original limits.
[Ion gyration](../../adaptive_yee_gyration.jl) gave orders 1.961–1.997
in position and velocity. [Nodal heat conduction](../../adaptive_yee_conduction.jl)
gave spatial orders 1.930 and 1.982 and time orders 1.042 and 1.021 in
both Float32 and Float64.

The [crossing histories](crossings-write.txt) include 180 macro steps
and four charged tracers crossing interfaces and seams in both directions.
The adaptive raw position and velocity orders range from 1.188 to 1.998
because the fraction of split intervals varies. The existing test divides
each error by `1 − 3 × split_count / (4 × step_count)`, the accumulated
leading midpoint error weight. The resulting orders range from 1.967 to
1.998. Both ranges are reported so the change in cadence stays visible.
The largest discrepancy from the discrete rotation was 6.67 × 10⁻¹⁶.
The [independent reader](crossings-read.txt) verified all eight raw and
archive loads, diagnostics and next steps. Those logs use the crossing
script's narrower source digest over `adaptive_yee*.jl`.

## Reproduction

Use Julia 1.13.5, one Julia thread, one BLAS thread, and a separate
environment for each source tree. `OLD` points to the frozen parent
and `NEW` to the changed checkout. Use this directory for the scripts
in both cases. The logs record the checkout revision when available
and a SHA-256 digest of the sorted `src/**/adaptive_{maxwell,yee}*.jl`
files with LF line endings. The checkout included uncommitted changes,
so the digest identifies the measured code. The translation and CUDA
runs used `--compiled-modules=existing --heap-size-hint=2G --heap-target-increment=384M`.
The 16-case replay used `--compiled-modules=existing --heap-size-hint=800M --heap-target-increment=192M`.

```sh
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --project=OLD translate.jl baseline
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --project=NEW translate.jl fresh
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --project=NEW translate.jl legacy
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --project=NEW split.jl
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --project=NEW levels.jl
```

For continuation use two fresh, empty scratch directories A and B.

```sh
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --project=OLD resume.jl write A
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --project=NEW resume.jl legacy A
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --project=NEW resume.jl new B
julia --startup-file=no --threads=1 --gcthreads=1 -O0 --project=NEW resume.jl read B
```

The original convergence runs used the 800M heap hint. From the package
root, include `benchmark/adaptive_yee_gyration.jl` and then
`benchmark/adaptive_yee_conduction.jl` in one Julia process. Run the
[crossing script](../adaptive_crossings_2026_12_27/README.md#reproduction)
in its own writer and reader processes with a fresh directory.

The initial full-box comparison failed under the historical numbering.
An exploratory step at a ratio of 1/16 exceeded the solver's level-zero
bound. The admitted runs use 1/32. Three setup errors were corrected
during the investigation. The vacuum fields reside on the model, particle
archives require an RNG seed, and the periodic prescribed-current test
requires a neutralizing background.
