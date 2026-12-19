# Yee layer packet measurements

This serial Float64 vacuum campaign compares graded conductivity, classical
ADE PML and complex-frequency-shifted PML (CPML). Run a single case or a
named geometry group from the repository root. The output directory retains
one subdirectory per case. An existing case directory is left in place.

```sh
julia --project=. benchmark/yee_layer_characterization/run.jl --list
julia --project=. benchmark/yee_layer_characterization/run.jl normal-pml /tmp/hpic-layer
julia --project=. benchmark/yee_layer_characterization/run.jl oblique /tmp/hpic-layer-oblique
julia --project=. benchmark/yee_layer_characterization/run.jl corner-cpml /tmp/hpic-layer-corner
```

Set `HPIC_REVISION` to record a source revision in the results. The
`normal` group varies carrier wavelength, resolution and layer depth
for CPML alongside the three baseline models. The `oblique` group
uses a periodic transverse strip and varies polarization, angle and
layer method. The `corner` group uses a localized diagonal packet on
a 2D PEC grid. The `all` group runs every listed case. The extended
reference makes the corner cases substantially larger than the strip.
GitHub splits `normal` into `normal-base`, `normal-variants` and
`normal-cpml-fine`. Each can also be selected by name from the command line.

## Launch and timing

Units use `c=1`, uniform dyadic spacing `dx` and `dt=dx/2`. The
synchronized magnetic field follows the exact KDK mode before spatial
tapering. For physical wave vector `k`, write

```text
K_d = 2 sin(k_d dx/2) / dx
s   = dt |K| / 2
ω   = 2 asin(s) / dt
B   = sqrt(1-s²) (K/|K|) × E
v_g,d = (K_d/|K|) cos(k_d dx/2) / sqrt(1-s²)
```

The launch evaluates every component at its own Yee coordinates. TE
uses out-of-plane E and TM uses out-of-plane B. A strip uses an integer
transverse Fourier mode, and the reported angle comes from the discrete
group velocity. The corner localizes a two-axis packet with positive
group components. The spatial taper gives the two runs identical compact
initial data on their common lattice. Tapering changes the spectral
tails and can introduce small stationary or backwards content.

The vacuum reference extends every nonperiodic upper face and keeps the
same spacing, time step and lower faces. A conservative two-cell reach
per complete step sets the reference extent. A signal starting at the
edge of the compact seed and returning from a reference upper wall
cannot reach any sampled coordinate within the run. The periodic strip
uses the same transverse extent in both runs. The campaign checks that
initial field samples on the common lattice match exactly.

The incident estimate uses the compact seed extent and the extrema of
the seeded normal group speeds. The return estimate begins with a path
to the inner layer interface and ends with the slow path to the outer
PEC surface and back. Both include a carrier-period guard. The late
window follows the return estimate for eight carrier periods. These
windows organize measurements. The tapered spectrum, delayed material
response and repeated lower-wall echoes can move signal between windows.

## Reading the records

Each strip or normal case measures the same scalar at the same physical
x location using the appropriate staggered lattice throughout. Oblique
probes select the launch harmonic by averaging over y at the coordinates
of that scalar. The reflected trace is the layer signal minus the longer
vacuum trace. The same-size bare PEC run supplies a timing and
normalization control.

- `metadata.csv` records the run parameters, digital frequency and
  group velocity, probe coordinates and time windows.
- `trace.csv` contains the raw probe signals and the vacuum-subtracted
  signal. Complex strip signals have separate real and imaginary columns.
- `summary.csv` reports return and late fluence normalized by reference
  incident fluence. The PEC return, reference leakage and early
  scattered signal help assess attribution. A slab fluence ratio is a
  band-weighted proxy. It has no separate correction for broadband
  admittance or energy outside the observation window.
- `spectrum.csv` reports windowed complex reflection response at the
  seeded frequencies. Ratios use the same polarization, transverse
  harmonic and probe lattice. The phase includes round-trip propagation.
  Bins at or below `1e-8` of peak incident spectral power have blank
  response columns.
- `budget.csv` contains field energy, conductive loss or signed PML
  exchange, the field defect and the exact bookkeeping check. Conductive
  losses use the model's per-face accounting. PML memory norms are
  recorded in their native units.

The corner trace integrates vacuum-subtracted field energy over one
common interior region and normalizes by initial reference energy. It
also records the bare PEC return and the energy of
`(Fboth − Fy_only) − (Fx_only − Fbare)` on the same grid. This cancels
the baseline PEC response and each additive single-layer effect.
The remainder includes subsequent scattering. It is an interior energy observable with no
single-face reflection coefficient. Each control uses the same test
geometry and launch, with a bare PEC face where that control has no
layer. The budgets provide separate conductivity face losses and PML
memory and exchange histories for those controls.

## Normal incidence results

The [baseline](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50433815951/job/155613479813),
[wave and depth sweep](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50433815951/job/155613479869)
and [fine grid](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50433815951/job/155613479633)
passed on Julia 1.13.5 at `1105c667`. Each job passed the same 413 regression
checks. All 104 frequency bins resolved and all 32 recorded budget checks
closed. The table gives the two window fluences divided by incident fluence.

| Case | Wavelength | Layer depth | Layer cells | Return | Late |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conductive | 1 | 2 | 32 | 2.014e-5 | 6.945e-13 |
| PML | 1 | 2 | 32 | 2.024e-5 | 6.984e-13 |
| CPML | 1 | 2 | 32 | 1.409e-5 | 3.078e-10 |
| CPML long wave | 2 | 2 | 32 | 2.121e-5 | 4.343e-9 |
| CPML short wave | 0.5 | 2 | 32 | 1.545e-6 | 4.866e-11 |
| CPML shallow | 1 | 1 | 16 | 3.773e-3 | 4.270e-9 |
| CPML deep | 1 | 3 | 48 | 5.285e-8 | 1.360e-11 |
| CPML fine | 1 | 2 | 64 | 2.073e-5 | 2.586e-10 |

Every bare PEC return ratio exceeded 0.999999 and every reference leakage
ratio was below 1.33e-10. At fixed layer depth and wavelength the fine-grid
CPML return exceeded the baseline return. These measurements establish
attenuation against the bare wall. Convergence with resolution remains open.

## Qualification

Each run requires finite summaries and closed field and material ledgers.
The strip needs a resolved spectrum and less return plus late fluence
than the bare PEC return. Reference leakage must be below the bare return.
For a corner the largest scattered peak across the three windows must stay
below the bare PEC return peak. These relative controls do not set an
absolute reflection bound. The `yee-layers` suite saves the CSVs before
checking the controls. Wider qualification includes verifying time-window
coverage and the bare PEC returns, repeating with different tapers and
reference padding, and examining late-time and overlap behavior as
resolution varies. The campaign covers normal incidence, selected 2D
oblique directions and two-face PEC overlap. Three-dimensional
corners, grazing limits, source-driven layers and particle coupling
require separate measurements.
