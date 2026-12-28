# Upstream magnetic disturbances on the two oblique meshes

The centered derivative along the shock normal allows a disturbance that
alternates between adjacent nodes to travel **towards the inflow**. With
the same envelope on the smooth branch, it travels towards the wall.
The [frozen-ion packet experiment](packet.jl) exhibits this reversal in
the projected induction rate. The [short live runs](probe.jl) put most of
the squared upstream field difference between two left boundary laws on
the upper half of the axial spectrum. A separate test predicts the phase
and displacement on successive outputs from the discrete wave relation.

These experiments end at time 6. [Case 42](../../../validation/42_preisser2020_oblique_shock/README.md)
and [Case 46](../../../validation/46_oblique_shock_mesh/README.md) compare
ages 20 through 40 in larger boxes. Their comparisons and acceptance
criteria remain unchanged. The experiments identify a mechanism that
could affect those profiles. The contribution at the reported ages still
requires measurement.

## Paired histories

The box measures 24 by 4 ion inertial lengths. Each run uses the Case 42
1% mixture, 65° field, drift of −3.3, proton and helium spreads of 0.5,
polytropic pressure, the enthalpy gradient, CIC, the same inflow and 600
steps of 0.01. A 0.5 cell has 64 proton and 16 helium markers on average.
A 0.25 cell has 20 and 5. Halving the cell thus changes both resolution
and marker count per cell. The source RNG seed equals the initial seed
plus 1,000. The [run records](runs.tsv) include hashes of the initial
positions, velocities and weights.

* The wall run uses the specular wall, the conducting boundary law for the
  normal field and an absorbing right face with an inflow.
* The through run lets ions escape through the left face. That face has
  zero incoming particle flux and the magnetic target of the upstream
  field, with penalty speed 3.3. This comparison tests the combined
  particle and field boundary change. The control can still reflect waves.
* The Ohmic run retains the wall and uses a normalized magnetic diffusivity
  of 0.01. [Burgess et al. (2016)](https://doi.org/10.1017/S0022377816000660)
  used electrical resistivity 0.01 μ₀ V_A²/Ωᵢ for a different shock.
  Dividing by μ₀ V_A dᵢ gives 0.01 when dᵢ = V_A/Ωᵢ. The
  [mixed Ohmic law](../../../docs/OPEN_HALL_HYBRID.md#mixed-ohmic-induction)
  also changes the interspecies force and exports heat. This sensitivity
  control leaves the conversion of [Preisser et al. (2020)](https://doi.org/10.1029/2019JA027442)
  unresolved.

For each output from 4 to 6 every 0.25, the undamped wall run determines
one front by the original half-rise crossing. The first node at least
3 dᵢ ahead starts an interval of length 8 dᵢ. All three runs use the same
absolute nodes. The [spectral reduction](reduce.py) uses Fourier modes in y
and a type-I cosine transform in x, checked by reflection and by direct
cosine sums. The two axial end nodes have half weight. The upper band has
kₓ Δx > π/2. For an interval of N cells it contains indices above N/2,
including the alternating mode N. The totals combine sums of squares over
all nine outputs before taking a square root or fraction.

In the first three columns of measurements the vector is B − B₀. In
the final two it is B_wall − B_through, formed before decomposition.
The [individual outputs](spectra.tsv) also include the scalar differences
of magnitudes. The squared amplitude of a difference need not equal
the difference of the two magnetic energies.

| Seed | Δx | Wall RMS | Through RMS | Ohmic RMS | Paired RMS | Paired upper band |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5 | 0.07532 | 0.05688 | 0.06282 | 0.05282 | 97.84% |
| 1 | 0.25 | 0.12194 | 0.08802 | 0.08008 | 0.09499 | 85.69% |
| 7 | 0.5 | 0.06379 | 0.05192 | 0.05343 | 0.04579 | 97.96% |
| 7 | 0.25 | 0.11441 | 0.08938 | 0.07885 | 0.08316 | 84.79% |

The largest joint component of the paired vector is transverse mode 2
on all four sets. Its axial cosine index is 16 of 16 and 32 of 32 for
seed 1, 15 of 16 and 28 of 32 for seed 7. Modes close to the alternating
carrier therefore matter alongside the exactly alternating mode.

## Effect on averaged profiles

The profile comparison uses the transverse mean of the magnitude. Large
vector fluctuations can have little direct effect on this observable.
The [upstream samples](upstream.tsv) use the comparison coordinates from
3 to 5 dᵢ ahead in increments of 0.5. The three runs again use the same
undamped shock position at each time. Linear interpolation follows the
transverse mean, then the nine outputs are averaged. The table shows
the RMS difference between resulting profiles across those five points
in simulation units. The last column compares the two wall runs.
The file also reports the difference between the mean magnitude and
the magnitude of the mean vector, labelled gap.

| Seed | Δx | Wall vs through field | Wall vs through proton density | Wall vs through He++ density | Wall vs Ohmic field |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5 | 0.001590 | 0.000345 | 0.0000242 | 0.000729 |
| 1 | 0.25 | 0.004928 | 0.000830 | 0.0000131 | 0.004497 |
| 7 | 0.5 | 0.001678 | 0.000728 | 0.0000215 | 0.000737 |
| 7 | 0.25 | 0.007740 | 0.000894 | 0.0000059 | 0.003937 |

These direct upstream shifts are small. A causal test at the reported
ages would need to retain the transverse fields through the ramp and
downstream, check their spectrum and measure changes in the unmodified
profile comparison. A large upper-band fraction alone cannot establish
that such waves caused the late peak or profile discrepancies.

## Direction of propagation

For the field stage at frozen charge density n = 1.01 and ion drift U = −3.3,
let κ = sin(kₓ Δx)/Δx be the centered interior derivative symbol and let
k > 0 be the transverse wave number. For helicity s = ±1 the linearized
Hall equation with spatially constant moments gives

```text
ω = U κ + s (B₀ₓ κ + B₀ᵧ k) sqrt(κ² + k²) / n .
```

This follows by applying curl to the ideal and Hall terms of Ohm’s law
on a solenoidal perturbation. A helical mode is an eigenvector of curl
with eigenvalue s sqrt(κ² + k²). Resistive induction adds a decay rate
η (κ² + k²) to each amplitude. Both kₓ Δx = 0 and kₓ Δx = π have κ = 0,
but dκ/dkₓ changes from +1 to −1. Their group velocities are opposite.
The resistive term damps both equally at a given k.

The packet experiment in an 80 by 4 dᵢ box uses a compact envelope a(x)
and the discrete perturbation

```text
b = (a cos(ky), −Dₓa sin(ky)/k, s a sin(ky)).
```

The second packet replaces a at node j with (−1)ʲ a before taking the
derivative. The central packet and the boundary stimulus have disjoint
support. The boundary stimulus is a common curl at the right face so the
projection processes a finite boundary correction in both evaluations.
The difference between the plus and minus rates isolates the response of
the central packet. The derivative of its magnetic centroid and its
relative squared-amplitude rate use the full projected rates with both
production boundary laws. At k = π the observed centroid velocities for
s = −1 and +1 on the alternating branch are 4.6045 and 1.9737 at Δx = 0.5,
and 4.6160 and 1.9786 at Δx = 0.25. Both exceed the reported shock speed.
Changing to the smooth branch reverses the two signs.

The Julia calculation checks the centroid using the commutator of Dₓ
with position, which equals the average of the neighbors in the interior.
A [separate calculation](packet_independent.py) differentiates the linear
curl directly. Over [48 packets](packets.txt) it agrees with the projected
rates within 4.5 × 10⁻¹⁵ in speed and 2.8 × 10⁻¹⁵ in power. An initial
manufactured fixture with no disturbance at either endpoint triggered
the default projection work rejection at Δx = 0.25. These measurements
use the common boundary stimulus and leave the original gates intact.

## A prediction on the advancing ions and fields

The [transport test](transport.py) uses the wall-minus-through vector.
It retains both polarizations of the three nonzero positive transverse
modes below Nyquist on both meshes, k = π/2, π, 3π/2. To remove the
alternating carrier from the Fourier amplitude use

```text
A_s(j,t) = (−1)ʲ Fourier_y[δBₓ + i s δB_z](k,j,t)
ω₀       = s B₀ᵧ k² / n
v        = −U − s B₀ₓ k / n
A_s(x + v Δt,t + Δt) ≈ A_s(x,t) exp(−i ω₀ Δt) .
```

There is no fit to positions, phases, amplitudes or speeds. The output
spacing Δt = 0.25 tests a phase factor directly. The individual frequencies
cannot all be inferred unambiguously at this cadence. Each opening interval
starts at the first node at least 5 dᵢ ahead and spans 6 dᵢ. This leaves
space for both displacements. The target sample uses linear interpolation.
The controls replace v with zero or −v and retain the same phase factor.
This is a first-order packet prediction for the frozen uniform moment
limit. The actual evolving fields and ions have a wider spectrum.

The [combined error](combined.tsv) is the norm of all complex prediction
residuals divided by the norm of the corresponding opening amplitudes,
over the six mode and sign pairs, eight successive times and every axial
sample. The [individual errors](transport.tsv) include the weak modes for
which the stationary or reversed prediction performs better.

| Seed | Δx | Reverse | Stationary | Predicted |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5 | 1.143 | 0.716 | 0.201 |
| 1 | 0.25 | 1.378 | 1.160 | 0.400 |
| 7 | 0.5 | 1.440 | 0.871 | 0.225 |
| 7 | 0.25 | 1.466 | 1.372 | 0.453 |

## Replay

Run from the repository root after instantiating the validation environment.
Use a fresh output directory on a little-endian machine, Julia 1.13.5 with
one BLAS thread, Python 3.12 and NumPy. The listed measurements used
NumPy 2.5.2, Windows x86-64 and HDF5_jll 2.3.0+0. The short controls
read no external simulation data. The unaveraged histories stay local. Their [SHA-256 values](files.tsv)
identify the measured inputs. Bitwise reproduction can depend on the
platform and dependencies.

```sh
export OPENBLAS_NUM_THREADS=1
d=benchmark/measurements/oblique_upstream_2026_12_28
julia --startup-file=no --project=validation --threads=1,0 --heap-size-hint=1G "$d/probe.jl" OUTPUT 1 7
python "$d/reduce.py" OUTPUT 1 7
python "$d/transport.py" OUTPUT 1 7
python "$d/verify.py" OUTPUT
julia --startup-file=no --project=validation --threads=1,0 --heap-size-hint=1G "$d/packet.jl" > OUTPUT/packets.txt
python "$d/packet_independent.py" OUTPUT/packets.txt
```

The probe saves Bₓ, Bᵧ, B_z, charge density and the three original mean
profiles in Julia column order as Float64 every 25 steps including the
initial state. It checks the two-species charge, step acceptance and
particle budget. The [independent reader](verify.py) checks exact input
digests and reconstructs the shipped tables using direct Fourier and
cosine matrices, a separate front search and independent interpolation.
It also checks paired loading hashes, matching birth counts, final field
digests and particle budgets in the recorded run metadata.
The timing and allocated byte totals in runs.tsv exclude initialization,
the first step and file writes. Reachable size counts the state and particles
together. It is distinct from peak process memory.
