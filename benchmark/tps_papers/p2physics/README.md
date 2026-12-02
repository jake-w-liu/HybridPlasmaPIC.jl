# Open-source kinetic response blocks (P2)

The `TPSOpenKinetics` module uses the dimensionless `exp(λt+i ky y)` convention,
Table I's `TPSTrapped` background and an orthonormal, cell-local Legendre basis.
It provides response functions for an outer field/boundary solve, not mode
frequencies inferred from a dispersion curve or checkpoint.

## Localized Maxwellian

`c = TPSOpenKinetics.cold_core(; n, degree, length, nx, perpendicular_degree,
omega_c, ky, closure_strength, closure_order, parity, source)`; all keywords
have the reference grid/source defaults except `parity=0` (no restriction).
`cold_action(c,λ,F)` maps three or five field components to three current
components. A vector is one probe; a matrix applies the same shifted operator
to every column. Index `(component-1)*n*(degree+1)+(cell-1)*(degree+1)+ell+1`
uses one-based cells/components and zero-based polynomial degree. Only the
electric field forces this isotropic core, which has zero incoming traces.
It is **not** the trapped ambient plateau or the matched passing population.

The skew DG derivative and parallel equilibrium force, and the nonnegative
`|V|` DG jump/open-face penalty and Hermite absorber, are assembled in Julia.
Block LU eliminates neighbouring spatial cells channel by channel. Opposite
cells can be folded using parallel Hermite and Legendre reflection signs;
fields outside the chosen sector are projected out. `diagnostics=true` returns
separate storage, open-face-plus-jump dissipation and absorber power per RHS.

From the package root (use new output directories beneath an existing parent):

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 JULIA_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
julia --startup-file=no --compiled-modules=existing --project=. test/test_tps_open_kinetics.jl
julia --startup-file=no --compiled-modules=existing --project=. benchmark/tps_papers/p2physics/cold_probes.jl "$OUT/cold_native"
"$PYTHON" -B benchmark/tps_papers/p2physics/verify_cold.py "$PAPER_ROOT/priority2_research" "$OUT/cold_native"
```

The native probe generator has no archive dependency. The independent verifier
hash-checks the stationary/equilibrium production source, builds its sparse DG
operator at **off-mode** frequencies in both sectors, and checks every complex
entry, each work/storage/loss budget and two Hermite controls. The `.c128`
files are little-endian complex Float64 matrices, column-major. Neither these
raw local outputs nor any paper/source archive belongs in this repository.

## Ambient half-space

`e = TPSOpenKinetics.half_range_exterior(;nx=24,perpendicular_degree=2,
electrostatic=false)`, `scattering(e,λ,:left)` and `scattering(e,λ,:right)`.
The positive half-Gaussian measure is integrated in Julia (a reorthogonalized
Stieltjes recurrence on a resolved auxiliary rule). The spatial generator
retains the normal kinetic current. Ordered complex Schur selects solutions
decaying into the specified half-space; `R = [ff fk; kf kk]` maps **outgoing
to incoming** characteristics, with the photon channels first. The full unscaled
outgoing/incoming characteristic maps are `co`, `ci`. In electrostatic control
the field state is `(φ,λEx+Jx)` and there is one optical-coordinate pair rather
than the two Maxwell pairs. No fitted radiation impedance enters either map.

```sh
julia --startup-file=no --compiled-modules=existing --project=. benchmark/tps_papers/p2physics/exterior_probes.jl "$OUT/exterior_native"
"$PYTHON" -B benchmark/tps_papers/p2physics/verify_exterior.py "$PAPER_ROOT/priority2_research" "$OUT/exterior_native"
```

The verifier rebuilds both production half-spaces at 24 and 32 velocities. It
compares every entry in each of `ff`, `fk`, `kf`, `kk` for two off-pole frequencies
and both faces, plus the velocity nodes and weights. Scattering is tested in the
physical coordinates, not by comparing gauge-dependent Schur vectors.
