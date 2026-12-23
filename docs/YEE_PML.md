# Directional ADE PML for serial Yee fields

`YeePML` wraps a `MaxwellVacuum` with a causal directional PML
built from auxiliary differential equations (ADE). It uses the
complex-frequency-shifted (CFS) stretch

    s_d = kappa_d + lambda_d / (alpha_d + p)

and supports serial CPU, Float32/64, D=1–3, all three E/B components. The
defaults kappa=1, alpha=0 give the classical stretch. Unlike the
[scalar-conductivity absorber](YEE_CONDUCTIVE_LAYER.md), each directional curl
term has its own memory. The continuous form follows
[Johnson §3.2 Eq. 7 and §3.4](https://arxiv.org/pdf/2108.05348); see also
[WarpX's PML notes](https://warpx.readthedocs.io/en/latest/theory/boundary_conditions.html).
The discrete time map below is this model's own choice.

```julia
vacuum = MaxwellVacuum(g; c)
# Seed synchronized fields with valid homogeneous PEC values.
pml = YeePML(vacuum; dt=h, cells=((nlow, nhigh),),
    peak_rate=((rate_low, rate_high),), profile=:quadratic,
    kappa_peak=((kappa_low, kappa_high),), alpha_peak=((alpha_low, alpha_high),))
init!(pml)
step_maxwell!(pml, h)
d = pml_diagnostics(pml)
save_checkpoint(path, pml)                 # load_checkpoint!(pml, path)
archive_run(archive_path, pml; rng_seed)   # load_archive!(pml, archive_path)
```

`cells`, `peak_rate`, `kappa_peak` and `alpha_peak` take one `(lower, upper)`
pair per axis; `kappa_peak=nothing` and `alpha_peak=nothing` (the defaults) mean
kappa=1, alpha=0 everywhere. The vacuum must be unadvanced and is borrowed
exclusively. `init!` zeroes all memories, the clock and the budget and leaves
the seeded fields unchanged: this is a zero-prehistory initial value problem.
Continue a run with checkpoint restore, not `init!`.

## Directional profiles, state and boundaries

- Widths are nonnegative integers leaving at least one interior cell per axis.
  Enabled faces need a positive finite rate; disabled faces need rate zero.
  Periodic axes must have both faces disabled.
- Enabled faces need finite kappa ≥ 1 and alpha ≥ 0. Disabled faces need kappa
  exactly 1 and alpha zero.
- `profile` is `:quadratic` (m=2) or `:cubic` (m=3). With η = distance/width in
  (0, 1] inside a face layer:

      lambda(x) = lambda_peak * η^m
      kappa(x)  = 1 + (kappa_peak - 1) * η^m
      alpha(x)  = alpha_peak * (1 - η)

  Outside every layer lambda=0, kappa=1, alpha=0. Alpha is largest at the
  interior interface. Each axis has at most one active face at a sample.
- Each enabled axis carries two E and two B memory arrays (at most 4/8/12 in
  D1/2/3). At corners each axis keeps its own memory; rates are not summed.
- Outer boundaries stay PEC/periodic. Memories on constrained PEC planes and
  where their rate is zero must be stored zero.
- D1 Ex and Bx have no derivative and keep their values.

Ordinary divergence can change inside the layer. Particle coupling, projection
and material models are outside this field wrapper.

## Prescribed transverse current in 1D

Set `prescribed_current=true` when constructing the wrapper. Call
`step_maxwell!(pml, h, (Ix, Iy, Iz))` with integrated normalized currents on the
three electric lattices. Supply independent ordinary vectors of the grid
precision, a zero longitudinal vector `Ix` and zeros at constrained tangential
PEC nodes. The full electric stage subtracts the impulse before rounding.
The magnetic stages and directional memories follow the same ADE updates,
with the closing magnetic stage using the driven electric field.

With no active layer this is the ordinary sourced 1D Yee map. Omit the impulse
for a source-free step on the same driven clock. An all-zero impulse gives the
same fields and work as an omitted impulse. The caller supplies later impulses,
so restart needs no callback or waveform cache.

## Equations and admission

For each active directional derivative X = D_d F, with lambda, kappa and alpha
sampled at the target staggering:

    psi_dot = -(lambda/kappa + alpha) psi - (lambda/kappa²) X
    X_pml   = X/kappa + psi

which gives X_pml = X / (kappa + lambda/(p + alpha)) for zero history. E_dot is
c² times the corrected curl of B; B_dot is minus the corrected curl of E.

One step is magnetic(h/2), electric(h), magnetic(h/2). Each substep freezes the
other field and applies the trapezoid rule to the memory. For duration δ, with
β = -1 (magnetic) or c² (electric), a = δ(lambda/kappa + alpha)/2 and
b = δ lambda/kappa²:

    psi1 = ((1-a) psi0 - b X) / (1+a)
    F1   = F0 + β δ Σ sign · (X/kappa + (psi0 - b X/2)/(1+a))

With kappa=1, alpha=0 this reduces bit-for-bit to the classical map with
r = δ lambda/2. Only final field and memory values round, each once from the exact
expression. A memory value that cannot be represented rejects the step. Values are
evaluated in double-word Float64 with an error bound and used only when the bound
fixes the rounding; otherwise the entry takes a rational path, so results are the
same. Rows with a prescribed current always take the rational path. The exchange is
summed exactly in fixed-size integer limbs.

Admission requires a fixed step `h` (variable h is not supported), strict vacuum
CFL, nearest rounding with gradual underflow, and

    h * max_face(peak_rate + alpha_peak) / 2 < 1,

which keeps each memory multiplier (1-a)/(1+a) in (0, 1]. This is a local
conditioning rule, not a proof of PML stability or a reflection bound. With all
rates zero the plain vacuum map runs unchanged.

## Signed exchange

With H = prod(dx)·Σ(E² + c²B²)/2, the model records a signed exchange P between
fields and memories (the field-norm change from the non-vacuum part
C = X(1/kappa - 1) + psibar of each corrected derivative). The exact budget is

    W = dx Σ impulse · (Eold + Enew)/2
    Hnew - Hold + P + W = R
    Hcurrent + total P + total W - initial H = total R

W is signed work from the field to the prescribed current in 1D, so W is zero
for a source-free step. P is signed field-memory exchange and R is a signed
field defect that includes finite-step and representation error. `pml_diagnostics` returns `time`, `step`, `field_energy`,
`field_energy_exact`, `electric_memory_square_sum`,
`magnetic_memory_square_sum`, `initial_energy`, `last_exchange`,
`total_exchange`, `last_field_defect`, `total_field_defect` and
`bookkeeping_residual`. Driven models also return `last_source_work` and
`total_source_work`. The memory square sums have derivative units and are not
an energy.

## Checkpoint

Tag `:yee_ade_pml`.

| Schema | Written when | `pml_policy` |
|---|---|---|
| 1 | every kappa_peak = 1 and alpha_peak = 0 | `:causal_directional_kappa1_alpha0_midpoint_kdk_original_h_v1` |
| 2 | any kappa_peak ≠ 1 or alpha_peak ≠ 0 (adds `kappa_peak`, `alpha_peak`) | `:causal_directional_cfs_kappa_alpha_midpoint_kdk_original_h_v2` |
| 3 | prescribed current with the classical stretch | `:causal_directional_kappa1_alpha0_midpoint_kdk_prescribed_current_v3` |
| 4 | prescribed current with the CFS stretch | `:causal_directional_cfs_kappa_alpha_midpoint_kdk_prescribed_current_v4` |

All four store the vacuum state, directional memories and exact exchange and
defect ledgers. Driven schemas also save cumulative work and, after a nonzero
impulse, the latest opening electric arrays and impulse. Restore recomputes
the latest work against the saved closing electric fields. The destination
must match the stretch and prescribed-current policy. Default archive
metadata names the configured stretch and includes the current policy for
driven runs.

## Tests

[`test/models/yee_pml.jl`](../test/models/yee_pml.jl) compares steps, memories and
budgets of all four schemas with an independent solution of the layer equations in
exact arithmetic. It also checks fields near the limits of the numbers and how
much of a wave returns, continues runs from a file and checks the refused layers
and steps.

The [normal-incidence packet campaign](../benchmark/yee_layer_characterization/README.md#normal-incidence-results)
passed all eight serial vacuum cases against bare PEC and extended vacuum
controls. The conductive, PML and CPML
[corners](../benchmark/yee_layer_characterization/README.md#corner-results) passed
the same relative controls. Eight oblique
[strips](../benchmark/yee_layer_characterization/README.md#oblique-results) matched
their predicted reflection within 2%, and their
[complete signals](../benchmark/yee_layer_characterization/README.md#complete-trace)
agree with the solution of the discrete equations to 1.5e-11. A pulse at the
[corner of three layers](../benchmark/yee_layer_characterization/README.md#three-dimensional-corner)
stayed below its limit, and an [open plasma](YEE_TERMINAL_CAPTURE.md#long-open-plasma)
kept its state over 80 ion transits with a layer.

## Package gates

Record of P06 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers the absorbing layers and the open Yee plasmas on one CPU process. All gates passed. The
package closes together with [P05](OPENCODE_IMPLEMENTATION_HANDOFF.md#p05), on which it depends.

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | Equations, units, staggering, limits of the step and signs of every exchange are in this guide, [Conductive layer](YEE_CONDUCTIVE_LAYER.md), [particle boundaries](YEE_TERMINAL_CAPTURE.md) and [adaptive inflow](ADAPTIVE_YEE_EMPIC.md). |
| G2 architecture | pass | Uniform models share one capture and birth path, adaptive models another. Both layers use the vacuum update of `src/models/maxwell_vacuum.jl`. |
| G3 discriminators | pass | Seeded faults change one operation at a time: [layers](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51272177175) 40 of 60 noticed, [adaptive emission](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51279807116) 34 of 40. The gaps found this way have tests since `c88c4745`, `c78ee247` and `5d2523e2`. |
| G4 independent result | pass | The [packet campaign](../benchmark/yee_layer_characterization/README.md) compares reflection with the discrete equations over angle, frequency, polarization, thickness and resolution, and measures corners of two and three layers. The [long open plasma](YEE_TERMINAL_CAPTURE.md#long-open-plasma) keeps its Maxwellian state over 80 ion transits. |
| G5 failure | pass | The tests check that refused steps, captures and births leave particles, fields, memories and ledgers unchanged. |
| G6 persistence | pass | Layer memories, wall charge, work and the random streams of births continue from raw and archive files with the same bits. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51282570926) at `f5f4c400`. |
| G8 backends | not applicable | These models are serial. Layers on devices belong to P13 and P14. |
| G9 resources and review | pass | PML-COST-001 and LAYER-COST-001 in the [cost record](DEEP_DEBUG_TRACKER.md) give paired times with equal bits. The review of the open plasma found and fixed YEE-OPEN-001, YEE-OPEN-002 and YEE-WAVE-001. |
| G10 documentation | pass | This guide, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
