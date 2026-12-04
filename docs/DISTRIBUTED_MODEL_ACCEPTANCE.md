# Physical-pencil model acceptance

The actual rank-owned models have a separate lifecycle gate from the replicated
MPI reference and distributed FFT/operator/metadata tests. Published
`e7c3436d` passed the vacuum and charged ES, EM and hybrid lifecycle checks
on 2, 4 and 8 ranks on both Julia channels. [Exact candidate](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/47185224959)

The first latest-Julia 2-rank run at `38d1cd1` had 3,728/3,725 passing
charged assertions and a Maxwell continuation failure on `copy(::Tuple{})`.
The helper now collects tuple and vector population references. Wider
qualification includes scaling and device execution. [Historical job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/42556458252/job/128963184546)

`test/test_distributed_models_core.jl` constructs real charged electrostatic,
electromagnetic and isothermal hybrid models on physical PencilArrays, plus
nonconstant vacuum Maxwell fields. Its dyadic load starts all 64 markers on
rank0, with empty peers. Independent CIC density and ID/tag/weight inventories,
nonzero fields/acceleration, actual owner migration, all physical arrays and
phase/cache state are checked. A separate analytic single-mode KDK reference
checks nonconstant Maxwell evolution. One-rank invalid-duration rejection must
complete collectively and preserve public physical/phase state.

Every family saves an advanced boundary and advances a different positive
duration. The test damages one rank file and checks that the originating rank
reports the checksum mismatch, peers exit the same collective, and every field,
particle, clock and cache stays unchanged. It repairs the file, loads over stale
fields/clocks/counts, and repeats continuation. All 4 ES, 11 EM, 18 hybrid and 6
Maxwell arrays are compared with the saved and continued values.
This checks matching-layout carried-state restart; other layouts, closures,
precisions, shapes, backend combinations and scientific refinement remain open.

The workflow runs the file with 2, 4 and 8 actual ranks on minimum and latest
Julia. The minimum jobs reuse their existing distributed environments. Separate
latest jobs resolve the current package in their own runner environments. Existing
operator and metadata failures remain failures, with separate retained logs.
This MPI-only file is intentionally outside single-process test groups.

The canonical launcher prepares its external package environment and runs it:

```sh
julia --project=. tools/ci_distributed_fft.jl prepare "$RUNNER_TEMP/distributed-env" 2
julia --project=. tools/ci_distributed_fft.jl models "$RUNNER_TEMP/distributed-env" 2
```

Use GitHub Actions when the development machine is busy. Inspect the exact
commit, every required job and retained test log before accepting a revision.
The source contracts remain in the [ES](DISTRIBUTED_ELECTROSTATIC_IMPLEMENTATION.md),
[EM](DISTRIBUTED_EMPIC_IMPLEMENTATION.md), [hybrid](DISTRIBUTED_HYBRID_IMPLEMENTATION.md)
and [Maxwell](DISTRIBUTED_MAXWELL_IMPLEMENTATION.md) guides.

The thin-pencil electrostatic case builds `n = (4, p_y + 1, p_z + 1)` from
the process grid. Each split physical axis has one- and two-cell owners. A
single independently neutralized marker loads from rank zero near the upper
periodic corner. The case checks exact initial CIC density, an independent
Poisson Fourier sample at the origin, and inventory and ballistic migration
through all three seams under the discrete zero self-force identity. The
initial and final anchors lie on opposite owners along every split axis.
