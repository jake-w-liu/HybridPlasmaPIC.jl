# P2: open EM versus Poisson modes, and a common delayed return

This is a nonlinear finite-source eigenproblem, **not** an escape-rate formula.
Time convention: `exp(λt + i k_y y)`, with `λ = γ + iω`, normalized to `ω_p`.
The target branches are the high-frequency minus and plus parity modes. A
pairwise reversal is not a count of all unstable poles, or an independent
initial-value experiment. See [the checked native run](RUN_RESULTS.md) for
measured poles, signed work rates, profile changes and scope limits. For a
separate bounded-spectrum measurement seeded by one complete physical level,
see [the calibrated adaptive experiment](ADAPTIVE_CENSUS.md). It neither waits
for nor certifies a completed dyadic sweep.

`native.jl` uses `TPSOpenKinetics` for freshly built trapped/passing orbits,
localized cold Hermite–DG currents and the warm exterior, and `TPSOpenModes`
for both auxiliary field models, the joint boundary solve, current parity,
root continuation and Maxwell work/flux integration. The only external input
is the **prescribed 2-by-2 photon basis at each face**. These are physical
control coordinates from the P2 release's `research_v4/exterior/` mirror
sensitivity file (SHA bound in `network_input.py` through the frozen release
manifest); they are not susceptibilities or stored modal solutions. Both
parities and both resolutions use exactly the same X projectors. Primary generation
never reads a checkpoint current, field, frequency, adjoint or preconditioner.

- Source: Table I, corrugation A=0.10, centered equilibrium, `L=32`,
  `v_t=1/52`, asymptotic density 0.002, `Ω_c=1.5`, `k_y=0.35`.
- Resolutions follow `research_v4/coupled/global_model.py`, `orbit_populations.py`
  and the coarse/fine physical-model metadata: 24 cells × degree 5 versus
  32 × degree 7; orbit degree matches spatial degree. Energy node orders
  are 10/12, max energy panel widths 5/3, geometry order 32, subcells 2.
  Exterior: 24 signed half-range parallel nodes, perpendicular degree 2.
  Localized cold core: 32/48 parallel states, absorber strength 2, order 8.
- Faces return both photon **and** particle characteristics of the bare warm
  medium. The mirror is a lossless two-sided scatterer with `r_X=-0.9`,
  `t_X=sqrt(1-r_X²)`; it is transparent on O and all particle channels.
  An all-pass `exp(-λτ)` acts on returning X only **after** mirror elimination.
  Thus the *joint* Gram matrix is unchanged for any common outgoing state
  at real frequency. We test this at ω=0.85, 0.87, 0.89, 0.91 on both
  faces, with limiting-absorption `Re(λ)=1e-7` for the bare medium and
  `λ=iω` for the phase. At growing poles the line stores energy: that is
  not attenuation. The Poisson comparison has no photon network.
- The starting vector is the last right singular vector of a newly assembled
  current operator at a rounded band guess (`.025+.895i` minus, `.025+.870i`
  plus). Continue open → mirror at zero delay → same mirror at τ=1.78,
  retaining only the previous newly solved pole and current as seed.
  Bordered complex Broyden iterates on actual frequency-dependent residuals;
  neither the tangent, linear interpolation, nor a scalar outflow determines a
  pole. The native tangent update at the fixed initialization frequency uses
  the low rank of the homogeneous field change. No response is frozen at
  the target. Restarts in another output directory are deliberate, not
  silently selected alternate solutions.

## Run (from the package root)

The full native entry needs both nested modules in the integrated package.
Use only new output directories under a writable evidence root, never inside
an archive/reviewer tree. Do not commit these directories. Run one heavy case
at a time. Use an existing archive matching the SHA-256-checked release. No
network downloads. Commands below use POSIX shell variables chosen locally:

```sh
export OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 JULIA_PKG_OFFLINE=true
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
P=benchmark/tps_papers/p2modes
mkdir -p "$OUT/native"
"$PYTHON" -B "$P/network_input.py" "$P2_ARCHIVE" "$OUT/frozen-input.bin"
for grid in coarse fine; do for parity in -1 1; do for kind in em es; do
    julia --startup-file=no --compiled-modules=existing --project=. "$P/native.jl" \
        "$OUT/frozen-input.bin" "$OUT/native/${grid}_${parity}_${kind}" "$grid" "$parity" "$kind" || exit 1
done; done; done
"$PYTHON" -B "$P/verify.py" "$P2_ARCHIVE" "$OUT/native" > "$OUT/native-comparison.json"
# Independent dense orbit/cold/trace reconstruction at the two final delayed poles:
julia --startup-file=no --compiled-modules=existing --project=. "$P/certify_dense.jl" \
    "$OUT/frozen-input.bin" "$OUT/native" fine delayed > "$OUT/native-final-dense.toml"
for grid in coarse fine; do
    julia --startup-file=no --compiled-modules=existing --project=. "$P/budgets.jl" \
        "$OUT/native" "$grid" > "$OUT/native-budget-$grid.toml" || exit 1
done
```

`generate.jl` is a second **mixed-language** generator, not the native entry.
It stages checksum-verified *source only* outside the archive and invokes the
released Python/SciPy/C++ **unsolved blocks** at the requested frequency. The
Python child never solves a pole, chooses an eigenvector or assembles the
coupled global matrix. Julia applies the mirror, imposes joint field/particle
boundary conditions, subtracts the auxiliary contact conductivity, builds
and solves the projected current equation and continues the branch. The
final dense physical contraction and separate compiled population actions
must agree. On arm64 macOS the child uses `arch -x86_64` with the **x86**
interpreter, since the released geometry requires extended `longdouble`.
NumPy 2.3.5, SciPy 1.17.0 and the release-compatible C++ compiler are needed.

```sh
mkdir -p "$OUT/mixed"
julia --startup-file=no --compiled-modules=existing --project=. "$P/generate.jl" \
    "$P2_ARCHIVE" "$OUT/mixed/coarse_1_em" "$PYTHON_X86" coarse 1 em
"$PYTHON" -B "$P/verify.py" "$P2_ARCHIVE" "$OUT/mixed" --case coarse 1 em
julia --startup-file=no --compiled-modules=existing --project=. "$P/budgets.jl" \
    --mode "$OUT/mixed/coarse_1_em/open"
```

For each case: `open/`, `mirror/`, `delayed/` (ES: `open/` only). `mode.toml`
contains the iteration history, frequency, residuals, normalized gauge,
component work and separate medium/source photon and particle fluxes, plus
line storage. `.bin` are exact little-endian ComplexF64 column-major arrays
with one ASCII `rows cols\n` header. `verify.py` reads the fixed reference
*only after* generation; a single scalar phase/normalization from current is
used unchanged on field and both trace arrays. Missing or nonfinite data,
model/shape mismatch, poor closure and wrong growth ordering are errors.
`budgets.jl` reconstructs continuous fields by a two-direction cell sweep at
orders 24 and 36, including `B_x`; source photon flux is directly from
`±Re(E_y B_z*−E_z B_y*)/2`. Rates in the work budget are minus population
work or minus outward EM flux divided by twice this continuous energy. The
fixed-work counterfactual is reported **after** both independent solutions;
its sign failure must not be patched by adjusting the loss.

## Spectrum and pulse controls: separate the evidence levels

`census.jl` uses the coarse model and the published rectangle
`0.024 ≤ Re λ ≤ 0.075`, `0.80 ≤ Im λ ≤ 1.05`. Each point gets freshly
assembled Julia DG/kinetic matrices in both parities for EM, ES, mirror and
delayed return. It compares dense orbit moments and a separate orbit sweep.
`corner` computes twelve physical log-determinants (eliminated boundary and
two condensed operators per termination) but **does not count poles**.
`full` repeatedly doubles a complete counterclockwise uniform contour; it
requires two matching nested counts, at least three levels, resolved phase
increments below π/3, and zero eliminated-boundary winding. Each fresh node
is saved, and a failed convergence gate never produces `complete.toml`.
`full` is substantially more expensive than tracking selected branches.

```sh
julia --startup-file=no --compiled-modules=existing --project=. "$P/census.jl" \
    "$OUT/frozen-input.bin" "$OUT/fresh-corner" corner
"$PYTHON" -B "$P/verify_corner.py" "$P2_ARCHIVE" "$OUT/fresh-corner"
# Compare only common physical frequencies of a saved sweep, not its winding:
# "$PYTHON" -B "$P/verify_corner.py" "$P2_ARCHIVE" "$OUT/fresh-contour" --partial
# To generate a fresh *complete* count instead, choose a new output and use `full`.
julia --startup-file=no --compiled-modules=existing --project=. "$P/tps_census_test.jl"
```

`conditional_checks.jl` is an explicitly **conditional verifier**, never a
provider for these generators: it unwinds the complete archived contour
samples and analyzes the released six-field **time histories** (not saved
DMD results). The published physical pulses are not evolved by this script.
Blind rank-40 DMD on the late 300–600 window is midpoint mapped first;
only then compare the leading eight positive-frequency candidates to the
freshly solved coarse open poles, projecting degree 7 to 5 and testing full
six-field overlaps. The zero-beam controls report final electric over initial
magnetic norm in both parities. These conditional checks are neither fresh
complete census generation nor fresh time-domain pulse evolution.

```sh
"$PYTHON" -B "$P/conditional_inputs.py" "$P2_ARCHIVE" "$OUT/conditional-inputs"
julia --startup-file=no --compiled-modules=existing --project=. "$P/conditional_checks.jl" \
    "$OUT/conditional-inputs" "$OUT/native" > "$OUT/conditional.toml"
"$PYTHON" -B "$P/tps_check_reader.py" "$P2_ARCHIVE" "$OUT/native/coarse_-1_em" coarse -1 em open
```

The optional fine-minus `r_X=+0.3` work counterfactual uses **only this
run's native open mode** as a continuation gauge, not a stored paper pole.
The source is rebuilt, and the old state has to pass an open-boundary
physical residual check before the independent positive-mirror solve. A
SHA-256 of the supplied current is recorded. `neutral.toml` always describes
the primary `r_X=-0.9`, τ=0/1.78 loss comparison; it is not a separate
measurement at +0.3. Verification still happens strictly after generation:

```sh
julia --startup-file=no --compiled-modules=existing --project=. "$P/native.jl" \
  "$OUT/frozen-input.bin" "$OUT/fine-positive" fine -1 em "$OUT/native/fine_-1_em/open"
for cell in "$OUT/native/fine_-1_em/open" "$OUT/fine-positive/positive"; do
  julia --startup-file=no --compiled-modules=existing --project=. "$P/budgets.jl" \
      --mode "$cell" > "$cell/budget.toml"
done
"$PYTHON" -B "$P/verify_power.py" "$P2_ARCHIVE" fine-positive \
    "$OUT/native/fine_-1_em/open/budget.toml" "$OUT/fine-positive/positive/budget.toml" "$OUT/fine-positive"
"$PYTHON" -B "$P/verify_power.py" "$P2_ARCHIVE" coarse "$OUT/native-budget-coarse.toml"
for grid in coarse fine; do
  "$PYTHON" -B "$P/verify_power.py" "$P2_ARCHIVE" "$grid-pair" "$OUT/native-budget-$grid.toml" || exit 1
done
"$PYTHON" -B "$P/verify_refinement.py" "$OUT/native" > "$OUT/refinement.json"
```

The refinement diagnostic integrates complex modal currents and six fields
on the union of the two actual DG meshes, checks quadrature against analytic
modal norms, and applies **one** current phase to both current and field.
It reports profile changes; equal branch ranking is not exact profile
convergence. The checker also reconstructs full DG/velocity-trace parity and
both signed half-range particle powers (independent weighted-polynomial QR),
in addition to direct face photon flux and per-population work.

### Independent complete bounded-census certificate

```sh
"$PYTHON" -B "$P/verify_full_census.py" "$P2_ARCHIVE" "$OUT/fresh-contour" \
    --output "$OUT/verified-native-full-census.json"
"$PYTHON" -B "$P/tps_full_census_test.py"
```

Run the first command only after `census.jl ... full` finishes. The checker is
independent of the generator. It binds the native node byte inventory to its
contemporaneous `node-sha256.tsv`, reconstructs the 6/24/6/24 CCW grid and
successive doubled grids from scratch, checks all 12 absolute log determinants
and physical action/parity diagnostics, and computes 6 controlled/open ratio
windings via differences of unit-phasor arguments (radians). It checks the
closing edge, grid stability, phase resolution, zero boundary counts and the
actual stopping round against every level and the final native `complete.toml`.
Then it compares all shared physical logdet samples, independently unwinds the
pinned accepted reference contours, and counts 13 distinct identified interior
modal checkpoints across the four terminations (7 open, 6 returned). Archived
poles are a post-solve cross-check, never the supplier of the native count.
`--native-modes "$OUT/native"` also compares the eight freshly solved coarse
principal modes (residuals and same-gauge field/current/traces) to that
interior set; the tracked subset alone cannot establish completeness.

Success is exit **0** and `complete: true`. Refusal is **1**, with no new output.
An explicit `--audit-prefix` prints `complete: false` and returns **3** even for
a valid prefix; it never accepts `--output`. A corner is not a prefix of a
completed count. `--output` atomically creates a **new** external JSON; it never
overwrites an older receipt. For a generator already running before hash
receipts were implemented, an independent concurrent observer can supply
`FULL_DIR.node-sha256.tsv` beside the directory (or use `--witness FILE`).
For that legacy run, the initial prefix was witnessed after its generation;
subsequent nodes were witnessed as they appeared. Each line is contiguous
decimal file ID, TAB, lowercase SHA-256 of the observed bytes. Do not manufacture a witness from untrusted final files. This checks
integrity relative to the witness, not provenance against a coordinated
rewrite of the producer, all samples and the witness.

**If the uniform calculation actually exhausts its budget:** leave that
inventory, including missing `complete.toml` or an adverse ratio gate,
unchanged. `extend_census.jl` is a separate bounded continuation. It only
accepts a *finished* uniform source: all 960 witnessed nodes and the final
failed level, or a genuine uniform endpoint that passes absolute but not
ratio resolution/stability. The output must be a new sibling directory.

```sh
julia --startup-file=no --compiled-modules=existing --project=. "$P/extend_census.jl" \
    "$OUT/frozen-input.bin" "$OUT/fresh-contour" "$OUT/refined-contour"
"$PYTHON" -B "$P/verify_full_census.py" "$P2_ARCHIVE" "$OUT/refined-contour" \
    --output "$OUT/verified-native-refined-census.json"
```

The extension freezes a byte-checked copy of its measured uniform source.
It evaluates two **new native physical** determinants per selected arc at
its thirds, including the neighbours of any poorly resolved arc. These
abscissae never coincide with any node on the original dyadic grid. A
second resolved mesh must agree after refining the strongest remaining arcs
in *each* column and their neighbours. Both absolute and ratio arcs must
be below π/3, with zero boundary winding. A hard limit of 384 new points and
seven refinement rounds refuses an unresolved result. The checker separately
replays the exact triadic inventory and selection, including the final marker;
a successful extension identifies itself as `native_uniform_plus_triadic_neighbours`,
not as a successful original uniform run. No archived values enter its solver.

Cross-language regression (synthetic, not a physical census):

```sh
julia --startup-file=no --compiled-modules=existing --project=. "$P/tps_census_extension_test.jl" "$OUT/new-analytic-fixture"
"$PYTHON" -B "$P/tps_census_extension_reader.py" "$OUT/new-analytic-fixture"
```
