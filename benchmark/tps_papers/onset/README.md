# P3: positive-phase frozen kinetic poles

Generate the signed ion-acoustic poles of the **observed** `fast744_history`, `fast744_reset`, `fast746_history` and `fast746_reset` states at τ = 160.15. Each state has 135 wavenumbers, K = 0.005:0.0025:0.34, including K = 0.14. There are **two different products**: the full dielectric and the directly solved dielectric with the perturbed reflected-beam term removed. The latter keeps the same ambient distributions, densities, drift and finite-mass ions. It is not the reset, a new preparation, a beam-free equilibrium, or a subtraction of two pole rates.

## Run

From the package root, with the package environment installed (tested with Julia 1.13.1). Set `PAPER_ROOT` to the unpacked PLASMA paper root. Python 3 + NumPy is needed **only** to decode/hash the primary NPZ and JSON fields. No SciPy, Python fitting, archived code, saved root or initial-value trace enters the solve. If `python3` is not the interpreter with NumPy, set `PYTHON` to its executable path.

```sh
set -eu
export JULIA_PKG_OFFLINE=true OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1
: "${PAPER_ROOT:?set PAPER_ROOT to the read-only unpacked PLASMA root}"
inputs="$PAPER_ROOT/priority3_complete/kinetic_transition/compact_inputs"
case_dir=benchmark/tps_papers/onset
mkdir -p tmp
run=$(mktemp -d "$PWD/tmp/onset.XXXXXX")
julia --startup-file=no --project=. "$case_dir/generate.jl" "$inputs" "$run/data"
julia --startup-file=no --project=. "$case_dir/verify.jl" "$inputs" "$run/data" > "$run/verification.toml"
cat "$run/verification.toml"
julia --startup-file=no --project=. test/verification/tps_onset.jl
julia --startup-file=no --project=. "$case_dir/test_scripts.jl"
```

`generate.jl` requires an existing output parent and a **new** destination outside `compact_inputs`. It publishes the directory only after the solves, residuals, reverse tracking and resolution checks succeed. To run without even having a paper reference file available, supply an input directory containing **only** `driver.json` and `fast{744,746}_{history,reset}.npz` (the four primary snapshots at the root of `compact_inputs`, not the seed histograms or multi-time `onset/` data). `primary_inputs.py` pins the SHA-256 of those five files, checks NPZ CRCs and decodes the checked bytes. Julia checks counts against both the retained particle totals and densities, bin geometry, exact parallel moments, freeze time and driver domain. `verify.jl` is a separate, read-only second step; point it at the reference-bearing input tree.

| Generated file | Contents |
|---|---|
| `full_poles.csv` | 540 full-dielectric poles |
| `no_beam_poles.csv` | 540 direct no-perturbed-beam poles |
| `refinement.csv` | Coarse→primary and primary→fine phase differences for six K per state and per product |
| `metadata.toml` | Input, code and table SHA-256s; driver and mass/density normalization; quadrature orders, reverse-tracking and residual maxima |

In both pole tables `phase_real + i phase_imag` is z = ω/(k v₀), K = k v₀/ωpe. `omega_real` is K Re(z) and `growth` is **signed** K Im(z) in units of ωpe (positive for growth, negative for damping). `residual` is the absolute residual of the equation below; `dielectric_residual` is that residual divided by K². Use `physical_driver.omega_pe_s_inv` to convert rates to s⁻¹. Four K = 0.14 results from Julia, rounded for display:

| State | Full frequency | Full growth | No-beam frequency | No-beam growth |
|---|---:|---:|---:|---:|
| fast744_history | 0.005500055 | +0.00007533966 | 0.005456328 | +0.00004857167 |
| fast744_reset   | 0.005500718 | −0.00012435027 | 0.005457915 | −0.00014423660 |
| fast746_history | 0.005490120 | +0.00004085539 | 0.005446837 | +0.00001525614 |
| fast746_reset   | 0.005541965 | −0.00008461253 | 0.005497514 | −0.00010562410 |

## Solver and cross-checks

`TPSOnset` solves `K² = ne I_e(z) + ni (me/mi) I_i(z) + I_b(z)`. The electron distribution uses all occupied histogram bins, weighted by their counts. Shifting/rescaling the bin centers restores the observer's exact parallel mean and variance after smoothing (σe = 0.35). The primary ion distribution is one Gaussian with the *measured* parallel mean and width, not an electron-width kernel, an immobile background or a Boltzmann response. The mass ratio comes from `driver.json` (`mi/me = 1836.1526734215265`); the populations here have ne = 1.03232 and ni = 1.052435.

* **Ambient.** For a normalized Gaussian mixture with characteristic function `Fhat(s) = Σ p_j exp(−i u_j s − σ²s²/2)`, use `I(z) = −∫₀∞ s Fhat(s) exp(i z s) ds`. The Gaussian decay gives the causal continuation for either sign of Im(z). The integral and its z-derivative use composite Gauss–Legendre quadrature; panels resolve the phase of even the outermost occupied bins. This does not require a complex special-function package.
* **Beam.** Use the driver's continuous incident **number flux** power law in energy, isotropic forward pitch, relativistic speed `q(E) = v(E)/v₀`, and mirror loss cone `μc = √(1−1/Rm)`. Set `x = −w ≥ 0`, `D = 4 L ν/(v₀(Rm−1))`. A returning particle with `x ≤ q μc` has delay `D x/(q²−x²)`. At the end of the finite fall, incident injection is zero and reflected density is weighted by `min(delay/fall,1)`: the code checks that even the longest return samples no turn-on transient. At each velocity integrate `(2 amplitude/q²) × flux_pdf(E) × pulse × (1−(w v₀/c)²)/γ(E)` over allowed energies. Split the log-energy quadrature at the loss cone and the pulse knee; no discrete-energy staircase. Finally `I_b = ∫ H_b(w)/(w−z)² dw`. Its support is nonpositive and disjoint from the tracked positive real phase, so this expression applies on both sides of the real axis without an extra residue. Number density uses **F**, without the inertia factor, not **H**.
* **Root and convergence.** Start at K = 0.14 from a warm-ion sound-speed estimate, continue outward with a bounded, residual-decreasing complex Newton step, then re-track from the high-K end. This search is confined to `0.025 ≤ Re(z) ≤ 0.06`, `|Im(z)| ≤ 0.005`; it does not count all modes or claim arbitrary-time continuation. The residual must be ≤ min(5×10⁻¹³, 10⁻⁹ K²). At K = 0.005, 0.04, 0.14, 0.24, 0.32 and 0.34 repeat the solve with (energy, Gaussian panel, velocity panel) orders `(8,6,6)`, `(32,16,16)`, `(64,24,32)`. Require the final change in z ≤ 10⁻¹⁰ and at least a tenfold decrease unless already at the 2×10⁻¹³ floor.
* **Independent checks.** Only `verify.jl` reads the published positive-phase poles from `dispersion/spectrum.json` (SHA-256 `e1ec2d5129693ba3b004aaeac32e13b1d75af4558a65fab45e2338b9159436f7`). It checks every full pole by state and K, both signs included. For every direct no-beam pole, which is **not** sourced from that spectrum, it independently integrates `F(w)/(w−z)²` on the shifted velocity contour Im(w) = −2σ for each species. No Newton iteration, Gaussian characteristic-transform code or re-reading of generated residuals substitutes for this check. It also integrates the beam's number density, particle current and inertia-weighted density and checks charge/current against the observer (finite N and finite driver quadrature). The focused test additionally reverses the order of beam integration (energy then pitch with composite Simpson), checks the Gaussian Landau jump, exact mass scaling, a damped/growing drift control, and rejection of unsupported or malformed inputs.

## Reuse the physical state

```julia
using HybridPlasmaPIC: TPSOnset
include("benchmark/tps_papers/onset/load_inputs.jl")
a = load_onset_inputs(ENV["INPUTS"])   # INPUTS is the compact_inputs directory
s = a.states["fast744_history"]
s.electron.centers, s.electron.weights, s.electron.sigma   # normalized Gaussian mixture
s.ion.centers, s.ion.weights, s.ion.sigma, s.ne, s.ni, s.mass_ratio, s.t
TPSOnset.beam_support(a.beam), TPSOnset.beam_breakpoints(a.beam)
TPSOnset.beam_marginal(a.beam, -1.0)                         # H_b(w), already density weighted
TPSOnset.beam_marginal(a.beam, -1.0; response_weight=false)  # F_b(w), number per dw
model = TPSOnset.prepare_response(s, a.beam)
TPSOnset.pole(model, 0.14; perturbed_beam=false)
```

Treat the mixture arrays and cached model as read-only. This benchmark does not regenerate the stochastic preparation, fit a time signal, or simulate nonlinear wave evolution. The reference program's angle primitives and `wofz` were not required for the Julia calculation.
