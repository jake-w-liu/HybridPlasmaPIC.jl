# Graded scalar-conductivity Yee absorber

`YeeConductiveLayer` wraps a `MaxwellVacuum` and damps E and B in graded layers
next to the outer faces. It runs on serial CPU, Float32/64, D=1–3, all three
field components. It is an artificial absorber, **not a PML/CPML and not an exact
outgoing boundary** (the [Meep absorber notes](https://meep.readthedocs.io/en/latest/Python_User_Interface/#absorber)
draw the same distinction). For a directional PML use [`YeePML`](YEE_PML.md).

```julia
vacuum = MaxwellVacuum(g; c)
# Seed vacuum.fields at synchronized time with valid PEC data.
layer = YeeConductiveLayer(vacuum;
    dt=h, cells=((nlow, nhigh),),
    peak_rate=((rate_low, rate_high),), profile=:quadratic, face_accounting=true)
init!(layer)
step_maxwell!(layer, h)
d = absorber_diagnostics(layer)
save_checkpoint(path, layer)          # load_checkpoint!(layer, path)
archive_run(archive_path, layer; rng_seed)   # load_archive!(layer, archive_path)
```

`cells` and `peak_rate` take one `(lower, upper)` pair per axis. The vacuum must
be unadvanced; the layer borrows it exclusively, so do not step or mutate it
outside the wrapper. `init!` resets time, step count and the energy budget using
the current fields as the initial state. It validates finite PEC data but does
not clamp or project it.

## Profile and boundary rules

- Widths are nonnegative integers whose sum leaves at least one interior cell.
- An enabled face needs a positive finite `peak_rate`; a disabled face needs zero.
- Periodic axes must have both faces disabled. An all-zero profile is allowed and
  reproduces the plain vacuum map exactly.
- `profile` is `:quadratic` or `:cubic`. The rate rises from zero at the inner
  interface to the peak at the outer wall, sampled at each component's Yee
  staggering (node coordinate `i-1`, center `i-1/2`, in cells).
- At edges and corners the axis rates **add** before forming one damping factor,
  so overlap loss is counted once.

The outer boundaries stay the grid's PEC or periodic boundaries. Damping keeps
tangential E and normal B zero on PEC faces.

## Equations and admission

With ε=1 and μ=1/c², the model solves

    dE/dt = c² curl(B) - λ E - J_external
    dB/dt = -curl(E) - λ B

with `peak_rate` setting λ in inverse time. All components are damped, so
electric and magnetic divergence can change inside the layer.

Each step applies a conductivity midpoint half-step, the unchanged vacuum KDK
map, and a second half-step. Each half-step multiplies a sample by
`q = (1-r)/(1+r)` with `r = h λ/4`; the factor stays rational and only the
final field value rounds (nearest/even).

Admission requires a fixed step `h` (variable h is not supported), strict vacuum
CFL, and

    h * sum_d max(lower_peak_d, upper_peak_d) / 4 < 1,

which keeps `0 < q ≤ 1` everywhere. This is a local damping condition, not a
stability theorem for the split map. Nearest rounding and gradual underflow are
required.

`step_maxwell!(layer, h, impulse)` accepts a prescribed current in D1 only,
with the vacuum model's array rules; D2/3 impulses reject. There is no particle
injection or charge-current model.

## Energy ledger

With H = prod(dx)·Σ(E² + c²B²)/2, F0 the old fields, Fa after pre-damping, Fb
after the vacuum map and F1 after post-damping:

    L = H(F0) - H(Fa) + H(Fb) - H(F1)      (damping loss, ≥ 0)
    R = H(Fb) - H(Fa) + W                  (signed Yee-map defect)
    H(F1) - H(F0) + L + W = R

W is prescribed-source work (positive out of the fields). R is generally nonzero.
Loss is not outward Poynting flux: PEC flux is zero and periodic flux cancels.

`absorber_diagnostics` returns `time`, `step`, `field_energy`,
`field_energy_exact`, `initial_energy`, `last_loss`, `total_loss`,
`last_source_work`, `total_source_work`, `last_field_defect`,
`total_field_defect` and `bookkeeping_residual` (exact rationals for the
ledgers). `em_field_energy`, `yee_poynting` and `yee_poynting_flux` keep their
vacuum meanings.

### Per-face accounting

With `face_accounting=true` the diagnostics also return `last_face_loss` and
`total_face_loss`, one `(lower, upper)` pair per axis. For each damped sample the
measured energy decrease is split between faces in proportion λ_f/λ. Where layers
overlap, each share is a Float64 just below λ_f/λ and the last axis takes the rest. A
zero-rate face receives nothing, and the face ledgers sum exactly to the global loss.

## Checkpoint

Tag `:yee_conductive_absorber`. Schema 1 is the default layer; schema 2 adds the
face-loss policy and both face ledgers and is written when
`face_accounting=true`. A restore target must use the same accounting mode.
Fields restore verbatim; derived caches are rebuilt. Only initialized states save.

## Related models and tests

`YeeElectromagneticPIC(...; conductive_layer=(cells=..., peak_rate=..., profile=...))`
uses the same graded profile but damps only the transverse components; see
[particle boundaries in bounded Yee electromagnetics](YEE_TERMINAL_CAPTURE.md).

[`test/models/yee_conductive_layer.jl`](../test/models/yee_conductive_layer.jl)
compares steps in one to three dimensions and all ledgers with exact rational
arithmetic. It also checks how much of a wave returns, continues runs from a file
and checks the refused layers and steps. The [packet campaign](../benchmark/yee_layer_characterization/README.md)
adds oblique and two-face controls. The oblique TE return
[matches the discrete prediction](../benchmark/yee_layer_characterization/README.md#oblique-results)
within 1.1%. The [corner](../benchmark/yee_layer_characterization/README.md#corner-results)
cases passed their gates.
