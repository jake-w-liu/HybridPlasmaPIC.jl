# Accounted magnetic antenna in a periodic hybrid simulation

`AntennaHybridStepper` advances kinetic ions and ideal `EvolvingElectrons` on a
CPU Float32 or Float64 `FourierGrid`. It owns a detached copy of a fixed spatial
profile `E_ant`, supplied in the simulation's electric field units. This is the
prescribed Faraday drive from `apply_antenna!`, with an external work account.

```julia
using HybridPlasmaPIC

g = FourierGrid((16,), (2π,))
ions = ParticleSet{1,Float64}(32)
load_lattice!(ions, (0.0,), g.L, (32,))
set_density_weight!(ions, 1.0, g)
Ey = [0.01 * sin((j - 1) * g.dx[1]) for j in 1:g.n[1]]
profile = (zeros(length(Ey)), Ey, zeros(length(Ey)))
st = AntennaHybridStepper(g, HybridModel(EvolvingElectrons(5 / 3)), profile)
fill!(st.inner.fields.pe, 0.1)
init!(st, ions)
step!(st, ions, 0.001; NB = 2)
work = antenna_work(st)
```

The constructor accepts the usual NGP, CIC and TSC hybrid shapes. Follow the
ordinary hybrid timestep guidance and choose a timestep that also resolves the
antenna drive. Each positive outer step uses its one represented duration `h`.
A zero duration leaves fields, ion phase and ledgers as they were. A nonzero
duration that vanishes in grid precision is rejected. The profile and grid
configuration stay fixed for the life of the state. Use the inner fields to
seed the initial state, then advance through the outer integrator. The outer
integrator checks its source clock against the completed hybrid phase. If an
inner step breaks this match, reinitialize or restore the outer state.

## Source order and work

The canonical hybrid step advances particles, then advances the field and
pressure from the frozen midpoint ion moments. At this boundary the position,
magnetic field and pressure are at integer time and the stored ion velocities
are at the carried half level. The antenna changes only the magnetic field at
this boundary,

```text
B_after = B_before - h * curl(E_ant).
```

The electric field is rebuilt from the driven field by the canonical endpoint
moment and ion predictor recomputation. The drive has no direct electric kick,
particle growth, charge source or pressure heating. `NB` partitions the ordinary
magnetic and pressure evolution. It does not repeat the antenna impulse.
This post-field source split is first order for noncommuting dynamics. The
standard spectral curl preserves discrete magnetic divergence up to rounding.

The recorded source work is the exact represented change of magnetic energy
across that one operation,

```text
W = (product(dx) / 2) * sum(|B_after|² - |B_before|²).
```

Both field reductions and their difference retain the stored operands exactly.
The direct magnetic work can be positive or negative even with a fixed profile.
`antenna_work(st).last` and `.total` report the latest and accumulated work.
`.reservoir_change = -total` is the change of the prescribed external drive's
energy account from initialization. It can become negative when the drive
supplies energy. This is an accounting reservoir; there is no finite stored
energy cap or time-dependent circuit model. The ledger measures this source
operation independently of the ordinary hybrid evolution's energy error.

The canonical evolving-pressure transaction restores all public fields, ion
phase and clock if the drive or subsequent carried-E build fails. The work
receipt stays provisional until that full step completes. A failed step can
change private scratch. A zero profile selects the canonical source-free step
and maintains a zero work ledger.

## Persistence

`save_checkpoint(path, st, ions)` and `archive_run(path, st, ions; rng_seed=...)`
store schema 1 with the `:antenna_hybrid` and `:post_field_magnetic_work` tags.
The payload contains the canonical hybrid phase, complete exposed fields and
floor history, the fixed profile, source clock and exact completed source receipt. Restore
into another `AntennaHybridStepper` with the same grid and represented profile
using `load_checkpoint!` or `load_archive!`. Ion input can be a single population
or an ordered collection. Ordinary vector storage can change size. No forcing,
priming, or field recomputation is performed during restore. The archive uses
the existing checksummed container and `rng_seed` is provenance. This source
does not draw random numbers.

This first source slice covers a fixed spatial drive on the ideal evolving
pressure solver. Time-dependent waveforms, direct RF particle forcing, Raycon
power transfer, radiation in a coupled solver, other closures, and backends
remain separate implementation and validation work.
