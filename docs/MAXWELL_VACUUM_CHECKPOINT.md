# Serial Yee vacuum checkpoint and archive

Field-only restart for the CPU `MaxwellVacuum` Yee model (Float32/64, one to
three dimensions, periodic, PEC or mixed axes):

```julia
save_checkpoint(path, model)
load_checkpoint!(model, path)
archive_run(path, model; rng_seed, normalization, boundary_desc)
```

Source: `src/io/maxwell_vacuum_checkpoint.jl`.

## Schema

The payload is `:yee_maxwell_vacuum` schema 1, with
`integrator_policy = :synchronized_yee_kdk_native_normwise_v1` and
`field_phase = :synchronized`. It stores `D`, `T`, `ncell`, `L`, `dx`,
`periodic`, `c`, `time`, `step` and `fields = (E, B)`, each component in its
actual staggered shape. The destination must match `D`, `T`, the grid, the
boundaries and `c` exactly.

Nothing else is stored: no waveform, particles, RNG, scratch or CFL value. The
model has synchronized fields and no previous-step state, so the next `dt` and
any 1D prescribed current impulse are caller inputs.

## Save, archive and restore

Save checks storage independence, shapes, finite fields, PEC constraints, `c`
and the clock, then writes atomically with Julia `Serialization` (a trusted,
same-version format). `archive_run` wraps the same payload in the checksummed
run container (`CHECKPOINT_SCHEMA_VERSION` 4). `rng_seed` is provenance only.
The default `normalization` is `"epsilon0=1;mu0=1/c^2"` and the default
`boundary_desc` lists each axis as `periodic` or `pec`. There is no
`load_archive!` method for a bare `MaxwellVacuum`; `load_archive(path)` verifies
the checksum and returns the metadata and payload.

Restore validates the whole incoming record (policy, configuration, clock,
array types and shapes, finite values, independence, PEC entries) before
changing anything. The destination's old field values need not be valid. It
then copies the six arrays verbatim, with no projection or boundary clamping,
and sets the clock. The destination arrays and clock `Ref`s keep their
identities; an in-memory payload that aliases live fields is detached first.
Save and load need exclusive access to the model.

## Coverage

`YeeConductiveLayer` and `YeePML` embed this payload as their `inner` state.
`test/test_yee_pml.jl` (conductive layer) and `test/test_yee_cpml.jl` (PML)
round-trip it through raw and archived restarts of those models. No test saves or loads a bare `MaxwellVacuum` directly. Absorbing layers
are described in [Bounded Maxwell](BOUNDED_MAXWELL_IMPLEMENTATION.md) and
[Yee PML](YEE_PML.md).
