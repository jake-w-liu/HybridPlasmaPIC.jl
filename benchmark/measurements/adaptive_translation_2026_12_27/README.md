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

## Reproduction

Use Julia 1.13.5, one Julia thread, one BLAS thread, and a separate
environment for each source tree. `OLD` points to the frozen parent
and `NEW` to the changed checkout. Use this directory for the scripts
in both cases. The logs record the checkout revision when available
and a SHA-256 digest of the sorted `src/**/adaptive_{maxwell,yee}*.jl`
files with LF line endings. The checkout included uncommitted changes,
so the digest identifies the measured code. Local runs also used
`--compiled-modules=existing --heap-size-hint=2G --heap-target-increment=384M`.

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

The initial full-box comparison failed under the historical numbering.
An exploratory step at a ratio of 1/16 exceeded the solver's level-zero
bound. The admitted runs use 1/32. Three setup errors were corrected
during the investigation. The vacuum fields reside on the model, particle
archives require an RNG seed, and the periodic prescribed-current test
requires a neutralizing background.
