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

## Trapped plateau, trapped beam, and matched passing population

**Native path:** `g = TPSOpenKinetics.orbit_model()` needs only Table I and the
specified discretization (32 cells, spatial/time degrees 7, 2 subcells, 32
geometry points, 12 energy points per panel of maximum width 3). `orbit_model`
computes critical points, cut energies, positive energy weights, closed drift
orbits and half-range passing characteristics. BigFloat (default precision;
minimum 128 bits) protects turning-point margins many orders smaller than the
well depth. Spatially unsupported legs contribute a delay, not a current or
forcing term. Every trapped connected component has both directions; passing
orbits are one directed path each. No Python, external data or frequency is
used in native initialization. The model currently fixes Table I's L, ky, Ω,
vt and ambient density; `source=TPSTrapped.reference_source(;corrugation=A)`
varies the corrugation. Defaults to the nominal reference source, **not** a
fit or an arbitrary equilibrium from a checkpoint.

`orbit_action(g,λ,F;population=:all)` maps `(Ex,Ey,Ez,By,Bz)` to `(Jx,Jy,Jz)`.
`:all = :trapped + :passing`; `:trapped = :plateau + :beam`. A no-beam control
uses just `:plateau` in the trapped response, **without renormalizing the core**.
The native orbit-time resolvent projects the exact causal triangle onto the
ordinary Legendre polynomials by integrating along lines of constant lag.
At large complex phase it uses endpoint moments, not an aliased time quadrature.
The periodic return uses `-expm1(-s*period)`; there is no prescribed bounce
count. Perpendicular eigenchannels retain the electric and magnetic force and
current vertices; the isotropic passing magnetic term cancels analytically.
`orbit_density(g;population=...)` returns independently accumulated DG moments.

`Q,T,H = passing_traces(g,λ)` gives `J_pass = orbit_action(...;population=:passing)
+ Q*incoming` and `outgoing = T*incoming + H*F`. Left face precedes right;
left-positive/right-negative velocities are *incoming*, left-negative/right-positive
*outgoing*. Within a face, velocity increases, then total perpendicular Hermite
degree and ny increase. The characteristic variable is weighted by √(n_inf w).
Example, reference S=256: `F` 1280 rows, `J` 768, `Q` 768×144, `T` 144×144,
`H` 144×1280. The direct magnetic trace columns of H are zero, not omitted.

```sh
julia --startup-file=no --compiled-modules=existing --project=. test/test_tps_open_kinetics_orbits.jl
for grid in coarse reference; do
    julia --startup-file=no --compiled-modules=existing --project=. benchmark/tps_papers/p2physics/native_orbit_probes.jl "$grid" "$OUT/${grid}_native"
    arch -x86_64 "$PYTHON_X86" -B benchmark/tps_papers/p2physics/verify_orbits.py "$PAPER_ROOT/priority2_research" "$OUT/${grid}_native" --grid "$grid"
done
```

The verifier requires extended NumPy long double (x86_64 interpreter under
Rosetta on the development host), NumPy/SciPy and a matching C++ compiler.
It copies **only** the digest-checked code listed in `orbit_sources.sha256`
to private temporary storage so compiler products/bytecode cannot enter the
archive. At one off-reference frequency it assembles fresh dense production
orbit moments before multiplying by the test fields; at another it evaluates
the production action. Both frequencies check every population and all three
trace matrices, not just a norm of the total. It also recomputes the trapped
static density directly from the production energy/turning-point quadrature.

**Optional independent geometry control, not the native initializer:**
`prepare_orbits.py` re-runs that pinned Python/x86 initialization *without a
frequency*. The little-endian `TPSORB01` ABI contains grid dimensions,
corrugation, signed velocities and weights; per orbit: h, positive measure,
orientation/closed flag, transit widths, spatial cell and the two real
orbit-time/DG Legendre observation bases (1 and vx). No poles, susceptibilities,
field data or frequency-dependent operators are read or exported. The reader
rejects incorrect dimensions, checksum, support or trailing bytes. The controls
remain large local files; never add them or the archive to git.

```sh
arch -x86_64 "$PYTHON_X86" -B benchmark/tps_papers/p2physics/prepare_orbits.py "$PAPER_ROOT/priority2_research" "$OUT/reference_geometry" --grid reference
julia --startup-file=no --compiled-modules=existing --project=. benchmark/tps_papers/p2physics/orbit_probes.jl "$OUT/reference_geometry" "$OUT/reference_orbits"
```

## Dense solver interface and refinement controls

`orbit_matrix(g,λ;population=:trapped)` / `:passing` build the actual `3S×5S`
matrices for many-column outer solves. Time propagation between disjoint time
segments factors into an observation vector times a forcing vector. Native dense
assembly accumulates those outer products and the same-segment causal triangles
only on spatial cells reached by that orbit. The periodic closure is another
outer product. No Galerkin block is read from disk. Use `orbit_action` instead
for prescribed vectors and for an independent matrix-free residual check. For
complete interior current, add `cold_action(c,λ,F)` and the incoming-port
contribution `Q*incoming` exactly once. Reference anchor fields, Green/contact
terms, exterior elimination, pole continuation and feedback are **not** parts of
this current API.

```sh
julia --startup-file=no --compiled-modules=existing --project=. benchmark/tps_papers/p2physics/dense_probes.jl reference "$OUT/reference_dense"
arch -x86_64 "$PYTHON_X86" -B benchmark/tps_papers/p2physics/verify_dense.py "$PAPER_ROOT/priority2_research" "$OUT/reference_dense" --grid reference
julia --startup-file=no --compiled-modules=existing --project=. benchmark/tps_papers/p2physics/convergence.jl "$OUT/controls"
for grid in coarse reference; do
    "$PYTHON" -B benchmark/tps_papers/p2physics/verify_density.py "$PAPER_ROOT/priority2_research" "$OUT/${grid}_native" --grid "$grid"
done
```

The full-matrix check compares both population matrices, all 15 component blocks
each. The convergence control prescribes the *same continuous fields* in both
reflection sectors on both grids and compares currents on a common quadrature of
96 cells. It reports projected electric work and the relative L² current changes
for each population; these are not eigenfrequency errors. The `work` in the
test budgets/controls is the unhalved DG pairing `Re(EᴴJ)`; divide by two for
the paper’s phasor `W_a`. No Poynting balance of a self-consistent mode is
claimed for arbitrary prescribed fields. The separate density
check compares every DG coefficient to independent lab-velocity density integrals,
with the passing continuum given by `n_inf erfcx(√Φ)`. It fails on missing or
nonfinite arrays, a failed trapped term sum, or a continuum departure >1% (with
continuum projection control <0.1%). Refinement is **not** assumed monotone.

`audit_open_source(src)` checks matching-face potential, nonnegative passing
potential, and Poisson-compatible ions, refining the resolved density minima.
`orbit_model` and the geometry reader reject a nonphysical source before building
its response. This numerical audit is not a positivity proof for arbitrary wells.

[Measured comparisons and limitations](MEASUREMENTS.md) include the full-matrix
component checks and the nonmonotone density/closure controls. Match `nx` and
perpendicular degree across the passing interior and exterior; changing just an
exterior guide field or ky describes a different model, not a matched boundary.
The reference's tiny localized cold tail is not added to the specified uniform
ambient density. The optional geometry hashing utility uses Python ≥3.11.
