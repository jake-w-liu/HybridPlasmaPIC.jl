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
GitHub splits `normal` into `normal-base`, `normal-variants`,
`normal-cpml-fine` and `normal-checks`. Each can also be selected by name
from the command line. The checks refine the classical PML, widen the launch
taper and extend the vacuum reference by 512 cells, one change at a time.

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
- `trace.csv` contains the raw probe signals, the vacuum-subtracted
  signal and its [causal response](#complete-trace). Complex strip signals have
  separate real and imaginary columns.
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
- `prediction.csv` compares each strip or normal bin with the
  [discrete reflection](#discrete-reflection) and its continuum limit.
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
ratio was below 1.33e-10. These measurements establish attenuation against
the bare wall. The [discrete reflection](#discrete-reflection) explains why
the fine-grid CPML return exceeds the baseline return.

## Discrete reflection

A harmonic solution of the same KDK map and trapezoid memories gives the
exact reflection of the PEC-backed layer at each frequency. The
[recurrence](reflection.jl) marches from the wall to the probe and does not
call the time-domain model. As the grid is refined its power tends to

```text
exp(-4 cos(θ) ∫ λ ω² / (α² + ω²) dx)
```

This limit is nonzero for a finite depth. At the carrier, with depth 2 and
peak rate 4, it is 2.341e-5 for CPML and 2.331e-5 for PML. The recurrence
gives these CPML powers at normal incidence.

| Cells per unit length | Power | Distance from the limit | Order |
| ---: | ---: | ---: | ---: |
| 16 | 1.401e-5 | 9.40e-6 | |
| 32 | 2.073e-5 | 2.68e-6 | 1.81 |
| 64 | 2.272e-5 | 6.91e-7 | 1.95 |
| 128 | 2.324e-5 | 1.74e-7 | 1.99 |

Coarse layers absorb more than the continuum layer, so refinement raises the
return toward the limit at second order. Applied to the saved spectra at
`1105c667`, the incident-weighted recurrence matches all seven measured PML
and CPML return fluences within 0.2%. More depth or a larger rate lowers the
limit. A second recurrence covers the scalar layer, whose limit integrates
the imaginary part of `sqrt((ω + iλ)² - k_y²)`. It gives 2.014e-5 for the
saved conductive spectrum, equal to the measurement at four digits.

Every strip must now match its predicted return fluence within 2%, and a
control must miss by more than 2%. PML and CPML use each other's stretch.
The scalar layer uses its continuum limit, since it differs from PML by only
about 0.5% at normal incidence. This tolerance was fixed from the normal
cases before any oblique result.

[All eleven normal cases](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50441417401)
passed again at `87e30527`, now including the fine PML grid, the wider taper
and the padded reference. The return fluence of the ten PML and CPML cases
differed from the recurrence by at most 0.16%, in the short-wave case, and
every control missed by at least 6.5%. Padding the reference by 512 cells
changed no reported digit of the return. The wider taper changed the CPML
return by 0.0003% and its prediction by 0.001%.

## Complete trace

The bins assume that the return window holds the first echo and nothing else.
Slow waves can break this assumption. Their echo is cut off by the end of the
window, or it overlaps a later echo of the fast waves, which went back to the
lower wall and met the layer again. Every strip and normal case therefore also
compares its complete scattered signal, sample by sample.

The signal of the vacuum run enters the harmonic solution as a discrete
transform on a circle slightly outside the unit circle. A sample then depends
only on earlier ones, so neither the end of the record nor the windows matter.
With the reflection `r` and the round trip `e` between the probe and the lower
wall, all echoes add up to `r (1 + e) / (1 - r e)`.

The relative error over the whole signal must stay below 1e-8, for the layer
and for the bare wall, and the layer with the other stretch must miss by at
least 1e-5. The return fluence is still compared within 2%. Its prediction comes
from the bins if the second echo starts after the return window. Otherwise it
comes from the complete response.

The [fine CPML layer](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51250093231/job/158307103637)
at normal incidence and the [fine strip](#oblique-results) passed it as well. Eighteen other
cases passed, ten at normal incidence and eight strips, in
[one run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51245589994) at `55fa3e8b`
and [another](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51246613564) at
`cdb34ccc`. The error of the layer was at most 6.3e-11, in the deep case, and at
most 1.5e-11 in all others. The error of the bare wall was at most 1.5e-10. The
other stretch missed by a factor of at least 1.0 in every PML and CPML case and by
7.8e-3 for the scalar layer at normal incidence, which differs little from PML. The
measured returns equal those in the tables above and below at every digit given.

## Oblique results

The [conductive TE strip](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50440705772)
ran at `8fea564d` with a 30 degree carrier. Its prediction was computed
before the run finished. The bare PEC return ratio was 0.999994, the
reference leakage 3.9e-7 and the late ratio 1.0e-8.

| Quantity | Measured | Predicted |
| --- | ---: | ---: |
| Return fluence in the window | 5.173e-6 | 5.118e-6 |
| Incident-weighted power of the 13 bins | 5.121e-6 | 5.118e-6 |

Complex errors in single bins are larger, up to 21% in the weakly lit
0.80 bin. They come from cutting off the return: ending the window at times
50, 60 and 64 gives largest errors of 220%, 21% and 8% against the same
prediction. The window also misses waves that travel almost along the layer.
Over the band 0.52 to 1.50, the recurrence predicts 5.453e-6, of which
2.77e-7 reaches the probe after the record ends at 68.1. The remaining
5.176e-6 is within 0.2% of the 5.183e-6 in the full record. A single-bin
or near-cutoff comparison needs a longer run.

The [CPML TM strip](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50466182579)
ran at `9259ed9a`, also against a prediction computed before the run. Its
return fluence was 7.738e-5 against 7.794e-5 predicted, 0.7% lower. The
largest complex error in a resolved bin was 4.6%. The bare PEC return ratio
was 0.999994, the reference leakage 3.2e-7 and the late ratio 6.8e-9.

The [CPML TE strip](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50469470117)
ran at `4bdf031c` with the same 30 degree carrier, also against a prediction
computed before the run. Its return fluence was 7.735e-5 against 7.791e-5
predicted, 0.7% lower, and the largest complex error in a bin was 4.6%. The bare
PEC return ratio was 0.999994, the reference leakage 3.9e-7 and the late ratio 6.8e-9.

The [PML TE strip](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50469460822)
ran at `4bdf031c` with the 30 degree carrier, against a prediction computed before
the run. Its return fluence was 9.606e-5 against 9.663e-5 predicted, 0.6% lower,
and the largest complex error in a bin was 3.1%. The bare PEC return ratio was
0.999994, the reference leakage 3.9e-7 and the late ratio 5.4e-9.

The [low-angle CPML TE strip](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50469497413)
ran at `4bdf031c` with a 14.8 degree carrier, against a prediction computed before
the run. Its return fluence was 2.1182e-5 against 2.1192e-5 predicted, 0.05% lower,
and the largest complex error in a bin was 2.1%. The bare PEC return ratio was
0.999999, the reference leakage 2.1e-8 and the late ratio 3.3e-10.

The [PML TM strip](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51239935298/job/158273639816)
and the [coarse CPML TE strip](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51239935298/job/158273640157)
ran at `012ae13b` with the 30 degree carrier. The PML return was 9.609e-5 against
9.667e-5 predicted, 0.6% lower. With 8 cells per unit length the CPML return was
2.857e-5 against 2.886e-5 predicted, 1.0% lower. The coarse layer returns less than
the baseline, as at normal incidence.

The [steep CPML TE strip](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51239935298/job/158273639747)
with its 48.5 degree carrier missed the prediction of the bins in the same run.
Its return was 9.733e-4 against 1.0096e-3, 3.6% lower, and even the bare wall
returned 1.065 instead of 1. The slow waves of this packet need until time 100 to
return, but the second echo of the fast ones starts at 81. The complete response to
the saved vacuum trace contains both echoes. It agrees with the measured trace to
2.6e-12 for the layer and 1.2e-10 for the bare wall, and it gives 9.733e-4 for
the return. The PML stretch would give 1.071e-3. The miss came from the windows and
not from the layer, and it led to the comparison of complete traces above.

The [fine CPML TE strip](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51250552455/job/158308634861)
ran at `57417fba` with 32 cells per unit length and the 30 degree carrier. Its return was
9.627e-5, equal to the prediction at every digit given, while the PML stretch would return
1.0113e-4. The complete trace agreed to 2.9e-12 for the layer and 1.3e-10 for the bare wall. The
three CPML TE strips return 2.857e-5, 7.735e-5 and 9.627e-5 with 8, 16 and 32 cells per unit
length. Refinement raises the return as at normal incidence, because coarse layers absorb more
than the continuum layer.

An earlier run of the TM case was killed at its 12 GB limit after step 1250 of
2177, with 8.6 GB resident, while layer rows used rational arithmetic. With
double-word rows it had 2.8 GB resident at that step and peaked at 4.4 GB.
Rows whose exact value lies halfway between two numbers still used rationals then. Without
them [the same case](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51250093231/job/158307103978)
at `35ba07f1` returned the same fluence and ended with 0.8 GB resident. The fine TE strip has
twice as many steps on a grid four times as large, and it ended with 1.0 GB.

## Corner results

The [conductive corner](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50440724727)
passed at `8fea564d`, and the [PML](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50469479754)
and [CPML](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/50469488800) corners
passed at `4bdf031c`. Energies are divided by the initial reference energy.

| Corner | Peak scattered energy, return | Late | Peak two-face remainder, return | Late |
| --- | ---: | ---: | ---: | ---: |
| Conductive | 5.46e-7 | 6.2e-11 | 0.521 | 0.0130 |
| PML | 5.73e-6 | 1.4e-9 | 0.435 | 0.0098 |
| CPML | 2.42e-6 | 3.5e-9 | 0.563 | 0.0145 |
| CPML, fine | 4.95e-6 | 2.3e-10 | 0.540 | 0.0217 |

The [fine corner](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51250552455/job/158308635366)
passed at `57417fba`. Scattered energy before the return stayed below 7e-17 in all four.
The bare PEC corner returns a peak of 0.552, and 0.518 on the fine grid. The remainder is large because
the single-face controls each keep one bare wall. It measures how much of the
bare corner return needs both faces, not a defect of the overlap.

## Three-dimensional corner

[`corner3d.jl`](corner3d.jl) releases a compact pulse at one corner of a cube with side 4. The three
planes through this corner conduct and act as mirrors. Each of the three opposite faces has a layer
of depth 1.5 in front of its conducting wall, so waves meet the layers, their edges and their common
corner. A larger vacuum, from which nothing returns, gives the undisturbed field. The scattered
energy is that of the difference in the inner cube with side 2.5, divided by the energy of the pulse.

Before the first run the limit up to time 9 was set to 1.196e-3, the energy that a quadratic layer of
peak rate 4 returns to a ray that comes back after one face. The later peak may not exceed the
earlier one. As a control, a run without the layer of one face must exceed ten times the limit.
[With 8 cells per unit length](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51273045434/job/158382228597)
at `b8a9d06d` and [with 16](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51280898750/job/158408040511)
at `c78ee247` every check passed and all six ledgers closed exactly.

| Layers | Peak until time 9, 8 cells | 16 cells | Later peak until time 12, 8 cells | 16 cells |
| --- | ---: | ---: | ---: | ---: |
| None | 0.185 | 0.189 | | |
| Conductive | 2.16e-4 | 2.05e-4 | 3.77e-5 | 3.90e-5 |
| PML | 5.41e-5 | 6.33e-5 | 1.51e-5 | 1.75e-5 |
| CPML | 1.52e-5 | 2.82e-5 | 8.21e-6 | 1.40e-5 |
| CPML, one x or y face bare | 0.0260 | 0.0279 | | |
| CPML, z face bare | 0.0513 | 0.0542 | | |

The CPML returns more on the finer grid but stays 42 times below the limit.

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
oblique directions, two-face PEC overlap and a pulse at a corner of three
layers. The [long open plasma](../../docs/YEE_TERMINAL_CAPTURE.md#long-open-plasma)
covers particles that cross a layer. Grazing limits and source-driven layers
require separate measurements.
