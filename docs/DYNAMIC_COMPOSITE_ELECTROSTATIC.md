# Dynamic composite electrostatic PIC

`DynamicCompositeElectrostaticPIC` adds mesh adaptation at completed step
boundaries to the CPU 1D physical-cloud electrostatic solver. Every physical
step is a step of [the static family](STATIC_COMPOSITE_ELECTROSTATIC.md): the
same Neumann solve, triangular-cloud coupling, KDK mover, isolated free plates
and wall guards. There is one field `E` on unique leaves and one potential
`phi` on shared vertices; covered cells add neither charge nor energy.

Scope: 1D CPU only. D2/3 and periodic adaptive solves are in
[Cartesian adaptive ES](ADAPTIVE_COMPOSITE_ELECTROSTATIC.md); hybrid/EM,
distributed/device and subcycled AMR are not part of this family. Tests:
`test/models/dynamic_composite_electrostatic.jl`.

## Construct and evolve

```julia
using HybridPlasmaPIC

T = Float64
mesh = StaticAMRHierarchy1D(4, T(8), ((1, 2, 2),))
ions = ParticleSet{1,T}(1; q=1, m=1)
ions.x[1][1], ions.v[1][1] = T(3.5), T(0.1)
species = [ions, ParticleSet{1,T}(0)]
st = DynamicCompositeElectrostaticPIC(mesh, species;
    shape=YeeTriangularCloud(T(0.25)))   # also background_charge, left_plate_charge
init!(st, species)
h = T(0.01)
step!(st, species, h)
adapt!(st, species; threshold=T(0.1), buffer=1)
step!(st, species, h)
regrid!(st, species, StaticAMRHierarchy1D(4, T(8)))  # coarsen to the base mesh
budget = composite_electrostatic_diagnostics(st, species)
```

- The first positive step duration fixes all later durations. Choose it for the
  finest planned hierarchy: refinement can tighten the next-step rest-mode
  bound, and regridding neither relaxes that guard nor changes the duration.
  A zero step validates the state and advances nothing.
- Species are ordinary Float32/64 `ParticleSet` vectors with the static
  model's rules (signed q, positive m, nonnegative weights, tracers allowed).
  q/m and source types are fixed by the constructor.
- `st.mesh`, `st.E` and `st.phi` can be replaced by a successful call; refetch
  them afterwards. `st.time`, `st.step` and `st.last_dt` are global scalars.
- After external changes to fields, particles or sources, call `init!` again.
  `init!` resets global, epoch, regrid and work history on the current mesh.
- `patch_electric_field(st, patch_id)` returns a detached copy of one patch's
  field, as in the static family.

## Regrid and adapt

`regrid!(st, species, new_mesh)` accepts any canonical nested, 2:1-balanced
hierarchy with the same `nbase`, precision and length `L`. A mesh with the same
refinement tuple is a validated no-op.

`adapt!(st, species; threshold, buffer=1)` tags base cells by the undivided
second difference of the base-patch `E` (`refine_flags`). `threshold` must be
finite, nonnegative and in mesh precision; `buffer` is a nonnegative cell
distance. The two boundary cells are never tagged directly but may be added by
the buffer. Contiguous tagged runs become 2x patches, so the result is always
two-level; no tags gives the base mesh. This is a heuristic, not an error
estimate. Deeper hierarchies are available through explicit `regrid!`.

A regrid does not split, merge, reorder, reweight or kick particles. The same
particle cloud is redeposited on the new mesh, which conserves macrocharge and
background inventory; the free plates are unchanged. `E` and `phi` are the new
mesh's constrained solution, not an interpolation of the old field. The
resulting field-energy change is reported as signed **mesh energy exchange**;
it is a discretization change, not physical work.

Each `step!`, `adapt!` and `regrid!` call is atomic: a rejected call leaves
fields, particles, mesh, clocks and histories unchanged.

## Phase, history and accounting

Global time, step count and fixed duration continue across regrids. Each new
mesh starts a local epoch with local time and count zero; velocities are not
re-primed. Local count plus `epoch_start_step` equals the global count.

Before a regrid replaces an epoch, the last physical step is detached with its
own mesh and returned as `last_physical_step` in the diagnostics (absent after
`init!`). The diagnostics also return current-mesh charge, energy and
residuals, global and epoch phase, `last_regrid_report`, and the cumulative
ledger, which must satisfy exactly

```text
H(current) - initial_energy == cumulative_physical_defect + cumulative_mesh_work
```

`cumulative_physical_defect` sums the measured `ΔK + ΔU` of completed steps;
`cumulative_mesh_work` sums the field-energy change of completed regrids. Both
are measured values, not zeroed conservation claims.

## Checkpoint and archive

```julia
save_checkpoint("adaptive.chk", st, species)
archive_run("adaptive.run", st, species; rng_seed=0)
load_checkpoint!(st, species, "adaptive.chk")
load_archive!(st, species, "adaptive.run")
```

The format is `integrator = :dynamic_composite_es`, `schema_version = 1`. It
saves the current topology and static physical state, global and epoch phase,
cumulative energy and mesh work, and the optional detached previous physical
step. Restore accepts a different saved topology and particle counts, keeps the
destination's owner objects and constructor configuration, and restores saved
fields verbatim after checking them by source replay. `rng_seed` is provenance
only. Loading static-family or other-family files is not supported, and
reproducibility across Julia versions or platforms is not promised.

Each trial copies O(Np + Nleaf) storage. No allocation, speed, self-force or
refinement-order claims are made for this family.
