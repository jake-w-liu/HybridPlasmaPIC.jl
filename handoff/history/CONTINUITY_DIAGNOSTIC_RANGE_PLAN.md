# PIC005 first slice — normalized continuity diagnostic

Historical record for the revisions and runs identified below. See the
[package tracker](../../docs/OPENCODE_PACKAGE_STATUS.md) for current status.

Revision-scoped implementation record. The pre-edit findings and candidate
acceptance states below are historical; see the [audit tracker](../../docs/DEEP_DEBUG_TRACKER.md)
for current integration and remaining work.

The diagnostic range repair passed qualification on Julia 1.12.7 and 1.13.1.
General EMPIC now has a bounded current range recovery path pending hosted
qualification. General inverse denominator handling, Poisson/Gauss transform
range and severe FFT cancellation accuracy remain open.

- **Mode:** Repair. Complete the existing public `charge_conservation_residual` expression on selected range-sensitive finite inputs, retaining its ordinary implementation and FFTW accuracy model.
- **Requirement and acceptance criteria:** Both EMPIC1D and general EMPIC D1–3 must evaluate the represented-mode `max(abs(Δrho + dt*div(J)))/max(abs(Δrho))` (or denominator1 when represented Δrho is zero) without first requiring the density difference, intermediate Fourier coefficients, inverse butterflies, standalone divergence, timestep product, or numerator/denominator maxima to fit in T. All original finite rho/J/dt operands survive until composition. True DC charge drift stays visible; only non-DC all-null effective wavevectors are excluded. Exact integer-root DFT witnesses cover both signs, finite and zero residuals, M±tiny bands, cancellation, all axes, coupled components, and finite ratios of unrepresentable maxima. Existing ordinary return values and allocations must remain measured-equivalent; exceptional costs and limits must be recorded. No claim of an exact arbitrary-grid DFT or complete PIC005 closure.
- **Baseline or reproduction evidence:** `/tmp/empic_boundary_audit_v2_112.log` is terminal0,256 witness assertions on Julia1.12.7: diagnostic inverse-density overflow, dt*div overflow followed by cancellation, divergence underflow restored by dt, and divergence overflow suppressed by dt, alongside the separate current cases. Driver and exact bounds: `/tmp/empic_boundary_audit_v2.jl`, `/tmp/empic_boundary_audit_handoff.md`. Current scalar-final source remains affected. `/tmp/pic005_raw_current_coupled_probe113.log` additionally verifies798 current-boundary assertions and8 exact-dyadic representation assertions on Julia1.13.1; these remain queued, not claimed repaired by this slice. Temporary complete diagnostic prototype `/tmp/pic005_dyadic_fft_prototype_v2.jl` passes1,211/1,211 on Julia1.12.7, including96 diagnostic cases and exact forward/inverse Gaussian-integer DFTs on D1–3. `/tmp/pic005_dyadic_fft_prototype_v2_112.log` prints the actual frozen module and EM hash. The identical prototype also passes1,211/1,211 on Julia1.13.1, terminal0: `/tmp/pic005_dyadic_fft_prototype_v2_113.log`.
- **Root cause or design gap (VERIFIED):** `full_pic.jl:1110–1137` and`:1731–1774` materialize Δrho in T, apply a raw forward/inverse transform, materialize a standalone derivative/divergence, then form the dt product, numerator and normalization in T. The installed AbstractFFTs inverse plan executes the unnormalized backward transform before multiplying by1/N (`definitions.jl:269,279–285`), so mathematically finite final data do not protect its butterflies. A one-mantissa normalizer also loses the tiny term of exact M−tiny; `/tmp/pic005_raw_current_coupled_probe113.log` verifies this separately. The existing finite-coefficient scalar projection owner cannot reconstruct prior transform loss.
- **Contract and invariants:** Keep original ordinary arithmetic and FFT calls when selection does not find a range-sensitive stage. Continue to call canonical `deriv!`/`divergence!` before the exceptional diagnostic path, preserving its finite-input, dynamic-range and multiplier-bound rejections. Keep existing acceptance of finite zero/negative diagnostic dt; no new public dt validation, and nonfinite dt/source operands stay on the existing path rather than entering Rational conversion. Diagnostic physical rho/J/E/B state remains unchanged; grid scratch is allowed to change and the grid is already non-thread-safe. No state/checkpoint/schema/cache/dependency/API addition. BigFloat is not used by production. This does not establish MPFR thread safety or support another hardware rounding/flush-to-zero mode. FFTW remains the transform: exact chunk decomposition and exact composition of its returned floats do not remove within-band FFT rounding/cancellation on general grids.
- **Canonical owner and affected surfaces:** Put one private normalized dyadic transform beside existing EM scaled spectral helpers in `full_pic.jl`; reuse `_em_power_of_two`, `_em_field_exponents`, `_em_scale_bounds`, shared `_exact_rational`/`_from_exact`, and `_spectral_mode_is_null`/`_spectral_wavevector`. Both public diagnostic overloads delegate their exceptional expression to one common owner over grid/rho/J/dt. Keep the previous ordinary wrapper loops, with range flags fused into existing density-copy and residual loops; reuse the existing exponent selector for canonical divergence restoration risk. Do not add a third TwoSum implementation or call gyro/AMR-private helpers. Root owns `em_field_energy` overloads and adjacent energy helpers in the same source; all PIC005 edits avoid them. Tests go in `test/test_empic.jl`, covering both families, so no include request is needed.
- **Compatibility and migration decision:** Public signatures, return type T, normalization, DC/Nyquist rules, ordinary operator order and errors remain. Selected exceptional finite-input results change from NaN/Inf/incorrect1 to the complete residual. Truly unrepresentable final normalized results retain floating Inf instead of being clamped; canonical rejection remains rejection. No changes to deposition, charge arrays, particle phase/clock, current outputs, ES/Gauss initialization or checkpoint data. All repository callers must be covered: `test_empic.jl`, `test_empic1d.jl`, electromagnetic I/O residual comparisons, and relevant validation examples (16 and20). The separate current transform failures remain open with their exact witnesses.
- **Implementation strategy:** Cold input delta is constructed exactly from original stored floats, then a finite dyadic radix expansion feeds the existing FFT plans. For every real/imaginary entry, denominator is a power of two; signed digits are grouped by binary weight and converted losslessly to T. Normalize each digit below1 and retain its exact power-of-two scale outside the transform. Choose an integer-derived width `max(1,p-ceil_log2(N)-2)`, using the existing integer ceil-log idiom (not floating log2). The two spare bits provide integer-sum headroom for the exact Gaussian-root acceptance fixtures when the bound is positive; no such exactness is promised when N is so large the width floors at1, or when twiddles are non-Gaussian. Stream one hardware work array and one exact accumulated output, skipping empty bands; do not retain all band arrays. After forward transforms, mask only the non-DC null density modes and compose `deltahat + dt*i*sum(k_d*Jhat_d)` exactly before normalized inverse transformation. Reconstruct represented density independently for the denominator, then compare exact absolute maxima and convert the final rational ratio once. All these modal operations are dyadic; non-dyadic current projection is a later slice with its own inverse-materialization contract. For lowest/highest nonzero bit positions L/H and width w, at most `floor(H/w)-floor(L/w)+1` bands exist. L/H are bounded by hardware input exponents and the finite number of k/dt products/FFT reconstructions; dense integer widths are likewise bounded for a fixed type and grid size. No data-dependent unbounded refinement/tolerance loop is introduced.
- **Verification strategy:** Before promotion, inspect the exact prototype arithmetic and run native-version focused oracles, selection checks, ordinary allocation/state comparison and a local consumed-output cost sample. Permanent tests must reject: (1) only checking nonfinite values (underflow-restored-by-dt witness); (2) one shared scale or one mantissa per exact coefficient (M±tiny and unequal-component cancellation); (3) materializing standalone divergence, numerator or denominator before the final ratio (four original boundaries); and (4) dropping DC to improve residuals (explicit charge-drift negative control). Add odd/non-power-of-two grids with independent high-precision DFT tolerances, preserving the stated floating-transform limit; check invalid input behavior, zero/negative dt, all-null/mixed Nyquist modes, scratch reuse and unchanged physical state. Native final-source focused/full EM-family affected-caller regressions, concrete and matched package JET, formatter1 idempotence and complete diff review are required. Final freezes must compose only owned full_pic hunks and test_empic against committed HEAD, excluding root's concurrent energy hunks and IO changes unless explicitly committed. No further broad suite until final source stabilizes.

## Prototype correction retained

The initial temporary width=p candidate passed the96 residual cases but failed12 strict arbitrary complex forward/inverse DFT checks: `/tmp/pic005_dyadic_fft_prototype112.log` (1,119pass/12fail). A p-bit digit leaves no spare mantissa capacity for butterfly sums. The independent child checked the actual v2 proof: Gaussian-root components sum N signed integer digits, and `w+ceil_log2(N)<=p−2` keeps those integer sums representable for the tested power-of-two shapes. v2 narrows the digit width, retains every original bit, and passes the same assertions without weakening their equality. This is finite-fixture and bit-capacity evidence, not a universal FFT accuracy proof.

## Earlier prototype observations

The prototype's maximum observed occupied band count is45 over340 transform samples, maximum represented bit span2,099; these are observations, not final upper bounds or production measurements. Final production measurements and gates are recorded below. Current correction and non-dyadic inverse policy remain an explicit subsequent slice.

The child independently rejected a fixed low-bit cutoff for later non-dyadic current coefficients: `/tmp/pic005_fixed_tail_counterexample.jl`, `/tmp/pic005_fixed_tail_counterexample112.log`,16/16 on Julia1.12.7. An omitted tail below qmin−p−2 changes both a nearest-neighbor midpoint and finite-versus-infinite overflow rounding in an exact DC inverse witness. This is a representation counterexample, not a newly reproduced production input or a proof that these denominators arise from admissible PIC state. It rules out a generic cutoff claim absent a reachable-value/separation argument. That is why this brief does not claim the non-dyadic current boundary solved.

## Final verification

The immutable `/tmp/pic005-diagnostic-prototype-rpzn57rx` snapshot is based on
`b725c71` and includes the pushed field-energy repair. Both native versions pass
**29,113 assertions** across complete EM, EM1D and electromagnetic I/O suites
(12m23.0s on 1.12.7; 11m52.0s on 1.13.1). The 900 new assertions cover independent
exact small-grid DFTs, range boundaries, error/state contracts and odd-grid
accuracy. Logs: `/tmp/pic005_final_v4_regression112.log` and `113.log`.

Final SHA256 values:

- `src/models/full_pic.jl`:
  `ba62bd1a5c060b847205a5329e8563089db5c2ea275ae82776bb5b1a55bc6a50`.
- `test/test_empic.jl`:
  `4fc4e2a5bfc12d346ad912e08820a19b394c543c911c10feb1ee784ae7617fdb`.

Both versions pass 33 concrete compiler assertions; package findings match the
baseline leaf messages exactly (26/25). Logs: `...v4_compiler112.log`, `113.log`
and `...v4_package_compare112.log`, `113.log`. The final iteration uses bounded
spatial-current iteration and an explicit exact-complex conversion type;
earlier unsuccessful type-constraint experiments were not promoted. An inline
shared finisher preserves ordinary allocation behavior.

Ordinary capture (96 checks) and comparison (65 checks) pass on each version:
32 configurations retain bitwise results and unchanged physical state and warmed
allocation counts. This means zero added allocation, not zero total allocation.
Logs: `...v4_ordinary{112,113}.log` and `...v4_ordinary_comparison{112,113}.log`.
Final singleton-grid boundaries pass 48 checks on 1.12. JuliaFormatter 1.0.62 is
idempotent at margin 100 (`...v4_formatter112.log`). Root reviewed the complete
production/test diff and checked the live bytes against the frozen hashes.
All abbreviated filenames above begin `/tmp/pic005_final`.

## Resource and timing measurements

The final cold-path sample passes 96 assertions per version across 32 fixtures,
with three equal allocation samples per fixture. Allocations are
91,800–621,008 B/call on 1.12 and 91,016–611,728 B/call on 1.13:
`/tmp/pic005_final_v4_cold{112,113}.log`.
The wider `floatmax(T) - smallest_subnormal(T)` density difference passes another
24 assertions over eight configurations, allocating 517,992–6,375,016 B/call.
Observed CPU times are 0.553–7.455 ms and wall times 0.546–19.557 ms on this
shared machine (`/tmp/pic005_final_v4_wide112.log`). These are allocated bytes,
not retained heap or peak RSS.

No plans, caches or new state are retained. A conservative Float64, 3D, 64-cell
bound is at most 468 transforms and 10,476-bit final ratio integers; this is a
work/representation bound, not expected latency. Derivation and executable check:
`/tmp/pic005_diagnostic_bound_review.md` and
`/tmp/pic005_diagnostic_band_bounds.py`.

One eight-pair timing window covers 16 configurations on Julia 1.12.7 with one
Julia and one FFTW thread. Every consumed checksum matches. Candidate/baseline
CPU median ratios span 0.978–1.110, with individual ratios 0.643–1.376; wall median
ratios span 0.905–1.380, with individual ratios 0.346–1.902. Other regression jobs
were active. This variation does not support an isolated or portable latency
claim. Raw pairs and load are retained in `/tmp/pic005_final_benchmark_pairs.json`,
`/tmp/pic005_final_benchmark_summary112.log` and `/tmp/pic005_benchmark_load112.log`.

## Preserved failures and remaining work

Validation cases 16 and 20 return the same eight metric values on the baseline
and candidate, on both Julia versions. Case 16 passes all six metrics in native
environments with HDF5 available. An earlier harness lacked a direct HDF5
installation and failed that metric; its failure remains in
`/tmp/pic005_final_regression112.log` and the dependency check in
`/tmp/pic005_original_environment_hdf5112.log`.

Case 20's charge residual is **9.889422779356765e-7**, exceeding its unchanged
**1e-8** tolerance on both baseline and candidate. Its frequency error remains
0.013636642520216225 against tolerance 0.03. This validation is not green and
requires a separate repair. The subsequent particle replay and exact DC bound
verify deposition-induced total-charge drift; see the
[charge-deposition plan](CHARGE_DEPOSITION_CONSERVATION_PLAN.md).
Logs: `/tmp/pic005_final_v4_validation{112,113}.log` and the corresponding
`validation_comparison` logs.

Severe arbitrary-grid cancellation accuracy is also unresolved. Stored nearly
opposite current components on a 5×5 grid produce residuals about 0.915 and
1.286 on the forced normalized path, against converged independent references
about 4.55e-8 and 6.44e-17 for Float32/64. The original 8-pass/2-fail probe remains
`/tmp/pic005_subnormal_divergence_probe112.log`.
**VERIFIED:** the independent decomposition in
`/tmp/pic005_conditioning_error_budget_probe112.log` (16 checks) measures
normalized current-forward error budgets 3.2875/2.7866, while inverse errors are
3.84e-8/2.15e-16. Significant error precedes exact modal composition. Merely
selecting this same path more often or refining only its inverse cannot recover
those lost coefficients. This finding is confined to the measured algorithm and
inputs; it does not establish a universal accuracy limit.

A stronger accuracy contract needs a separately verified transform or error
policy. The detailed assessment, formulas, source references and test requirements
are retained in `/tmp/pic005_conditioning_accuracy_assessment.md`. Source-scale
heuristics or agreement between two FFT band widths must not be labeled a
certified error bound. Keep the existing severe-case target and validation
thresholds unchanged while investigating that follow-up.


## Legacy diagnostic plan reuse — pre-edit brief

- **Mode:** measured performance repair in the existing EMPIC1D diagnostic.
- **Acceptance:** reuse owned FFT plans; preserve transform order, normalization,
  DC/Nyquist rules, valid grid-shaped state, errors and physical state. Require
  exact differential results and lower measured allocation; no accuracy claim.
- **Baseline:** AbstractFFTs `definitions.jl:61–68` constructs a new plan for each
  raw `fft!`/`ifft!`. The frozen two-line prototype passes 12,246 checks across
  Float32/64, 26 lengths, one/two FFTW threads, repeated buffers, public range and
  error cases, and changes to global thread settings after grid construction.
  Log: `/tmp/pic005_plan_reuse_probe112.log`.
- **Verified cause:** the legacy method plans per call despite grid-owned
  ESTIMATE plans in SpectralOperators `periodic_fourier.jl:103–104`. General EM
  and canonical spectral operators already use those plans.
- **Contract:** the same separate temporary density buffer survives canonical
  derivative scratch reuse. Existing grid thread-safety constraints apply;
  no cache, state, schema, dependency or public API is added.
- **Owner:** only the forward and inverse calls in
  `charge_conservation_residual(::EMPIC1D, dt)`; use `es.g.plan`/`es.g.iplan`.
- **Compatibility:** existing grids retain the plans selected at construction,
  matching the other spectral paths. A later global FFTW setting change does
  not re-plan this one diagnostic. No dynamic re-planning contract was documented.
- **Strategy:** replace the two raw calls with the existing plans. The measured
  source is frozen at `/tmp/pic005-plan-reuse-t516vhs3`, SHA256
  `699decbfa1eef1ff70cbb081ce6ddc656cc68199f067fbfbc8e422652863f9af`.
- **Verification:** latest-version differential probe; every complete testset
  directly calling the diagnostic in both EM test files; both-version concrete
  and package compiler gates, formatter and final diff. Existing full range
  assertions remain intact. Wrong normalization, overwritten scratch and wrong
  axes/null masking must fail independent DFT and nonzero-current controls.

One completed eight-pair benchmark over 24 configurations measures exactly
544 fewer allocated bytes/call. Candidate/baseline CPU median ratios are
0.025–0.033 at N=4/5, 0.087–0.123 at N=128, 0.154–0.186 at N=129,
0.439–0.582 at N=1024 and 0.734–0.884 at N=4096. All consumed checksums match;
both benchmark servers exit successfully. Large-grid individual ratios reach
2.159 under shared load, so this is a local measurement, not a portable speed
claim. Raw evidence: `/tmp/pic005_plan_reuse_benchmark112.log` and
`/tmp/pic005_plan_reuse_benchmark_pairs.json`.

Final gates pass on Julia 1.12.7 and 1.13.1: 19,980 runtime assertions per
version (12,246 differential/applicability, 4,456 complete EM caller testsets,
3,270 restart assertions and eight validation-16 checks). All six validation
metrics exactly match the committed baseline. All 33 concrete compiler calls
are clean; package findings retain the exact baseline leaf-message multisets
(26/25). JuliaFormatter 1.0.62 is idempotent and the final diff contains only
the two planned FFT-call replacements. Logs and executable commands are in
`/tmp/pic005_plan_reuse_handoff.md`; the runtime logs use the prefixes
`/tmp/pic005_plan_reuse_{probe,regression,integration}{112,113}.log`.
Validation 20 and severe cancellation accuracy remain separate open findings.


## Bounded current projection range recovery

General `EMPIC{D}` selects an exceptional path when the raw current, density
subtraction or projected spectrum reaches the FFT range guard. It rebuilds
`Δρ = ρ_after − ρ_before` from the original stored endpoints and transforms the
raw current and density difference in dyadic bands. The shared longitudinal
projector takes the signed source `−Δρ̂` and the represented step `dt`, so each
effective nonzero wavevector satisfies `i k · Ĵ = −Δρ̂/dt` before inverse
rounding. The recovered DC current is the exact sum of the raw current. Only
non-DC all-null effective wavevectors are zeroed. Modes with some zero
wavevector components keep their transverse current.

Each inverse component scales its spectrum by an exact common odd denominator.
Use the largest odd factor already present when all other odd factors divide
it. Otherwise, build their least common multiple up to one additional
potential binary band. The scaled spectrum is dyadic. A forward transform
of the conjugated spectrum yields the real part of the unnormalized
inverse. A single exact division by the common denominator times the cell
count restores physical units before conversion to field precision. The
native path handles spectra whose exact common denominator exceeds the bound.
[Bound and arithmetic](../../docs/EMPIC_RANGE_PLAN.md).

The existing native FFT and modal order stays in use for ordinary data and
when that bounded denominator condition fails. The completed current is copied
only after every inverse succeeds. A metered attempt counts each FFT it
actually executes, including occupied recovery bands and any native FFTs used
before recovery was selected. Existing collection and implicit acceptance
rules still govern publication of their staged steps. The specialized
`EMPIC1D` current path is unchanged.

The dyadic bands use FFTW and retain its within-band rounding error. The
independent arbitrary-grid cancellation cases below remain open. Hosted
qualification of this source should check exact small integer-root DFT
witnesses for both signs, density subtraction and inverse overflow, DC and
all-null or mixed Nyquist modes, unsupported denominator fallback, ordinary
bitwise equivalence, and metered staged rollback. The ordinary and exceptional
cost of this path has yet to be measured.

## Historical current-transform follow-up on Julia 1.13.2

The actual pushed `6ad7276` source still reproduces the separate current
materialization defects on Julia 1.13.2. The unchanged exact integer-root probe
passes **798 defect-witness assertions** plus eight dyadic representation
controls, terminal exit 0. Its finite expected currents become nonfinite after
raw forward FFT or inverse materialization; raw-current and charge arrays remain
unchanged. This verifies the remaining defect, not a repair. Source SHA256:
`07ffcf03d21f7572e9bf5068321dd7ab1c5df414654667d121a6a3e245130e49`.
Driver: `/tmp/pic005_raw_current_coupled_probe.jl`; refreshed log:
`/tmp/hybrid-current-materialization-6ad7276-baseline1132.log`.

An isolated rational-inverse experiment factors a common odd denominator from
all exact spectral coefficients, leaving dyadic scaled inputs for the existing
band transform. It restores that denominator after the transform and before
final hardware conversion. Unlike a fixed binary tail cutoff, this retains the
entire represented rational input. The least common multiple can grow with grid
size and denominator diversity; resource measurements remain required.

The first Julia 1.13.2 probe passes **508 assertions**, terminal exit 0, against
independent exact forward/inverse DFTs on 1D–3D grids with axes of length 1, 2 or
4. It covers signed complex inputs, widely separated exponents, different odd
denominators, dyadic equality, invalid rational inputs, and the retained
midpoint/overflow-tail counterexamples. This proves these controls only; FFTW
twiddle rounding on arbitrary grids and severe cancellation are still open.
No production code is edited. Brief and source:
`/tmp/hybrid-current-rational-transform-{brief.md,prototype.jl}`; log:
`/tmp/hybrid-current-rational-transform-prototype1132.log`.


Both refreshed Julia 1.12.7 runs also finish successfully: 806 baseline
witness/representation checks and 508 isolated rational-transform checks.
Logs use the same prefixes with suffix `112.log`. The actual-grid denominator
probe passes 36 divisibility/parity checks on 1.13.2. For anisotropic Float64
16³ geometry, 448 distinct odd denominator factors produce a 44,918-bit common
denominator although each individual factor has at most 112 bits. That width
alone spans 1,152 bands of the existing 39-bit band width. This is a measured
representation-growth warning, not an observed count of executed FFTs or full
call memory/time. Complete current performance must be measured before accepting
this representation. Evidence: `/tmp/hybrid-current-rational-denominators.jl`
and `...denominators1132.log`.


The subsequent complete-current prototype passes **884 assertions per version**
on 1.12.7 and 1.13.2 (876 raw-current/coupled-axis checks plus eight representation
controls), both terminal exit 0. It retains exact density/current coefficients
through projection and the rational inverse; all analytically finite expected
currents in the refreshed baseline witnesses become finite and match their
independent integer-root wave values. Raw current and charge snapshots remain
unchanged. This is an isolated general-EMPIC experiment, with no ordinary fast-path,
legacy-family, public-step or complete-call resource acceptance yet.
Source and logs: `/tmp/hybrid-current-rational-pipeline-prototype-v2.jl` and
`...prototype-v2-{112,1132}.log`. The original driver omitted FFTW from its imports
and failed with three passes/one error before evaluating the prototype current;
that original source/log is retained. The corrected driver adds only the missing
import, without altering numerical assertions or production code.


An independent density-source extension passes **9,912 assertions per version**
with terminal exit 0. It uses analytic cosine/sine modes and independent
nearest-even rounding cells to cover subtraction/forward/inverse range loss,
subnormal source and timestep factors, anisotropic derivative scales, and the
complete `floatmax - tiny` difference on every axis in 1D–3D. Source, raw-current
and physical field arrays remain unchanged. Driver:
`/tmp/hybrid-current-rational-density-prototype.jl`; logs:
`...density-prototype{112,1132}.log`. These are still isolated pipeline checks;
ordinary dispatch, arbitrary-grid conditioning, public steps, legacy current
and production resource acceptance remain open.

The first complete-call resource probe passes **736 exact spatial/repeat
assertions** on Julia 1.13.2, terminal exit 0. It uses origin impulses on eight
Float32/64 anisotropic grids with 4, 16, 32 or 64 cells and an independent
integer-root inverse DFT. All expected finite cells satisfy their nearest-even
rounding intervals; the baseline produces 1, 7 and 18 nonfinite component cells
on each type's 16-, 32- and 64-cell cases. The prototype allocates 177,016 to
8,694,008 bytes per complete call. Shared-host median times range 0.244 to
14.157 milliseconds; these are measured small-grid observations, not bounds or
ordinary-path speed comparisons. Driver: `/tmp/hybrid-current-rational-resource-prototype.jl`; log:
`...resource-prototype1132.log`. No production current path has been changed.

The larger-grid extension passes 40 finite-output, repeat and state-preservation
checks on 1.13.2, terminal exit 0. Complete 8³ calls allocate **810,838,152 B**
for Float32 and **811,238,592 B** for Float64; three warmed samples take
3.35–5.17 s and 2.28–2.61 s, respectively, under shared host load. These are
aggregate allocated bytes, not peak memory. The 8² controls allocate about
11.8 MB per call. This measures a substantial exceptional-path cost; it does
not establish exact spatial accuracy for those non-integer twiddles or a
portable speed bound. Evidence: `/tmp/hybrid-current-rational-resource-larger.jl`
and `...resource-larger1132.log`. A smaller representation or measured justified
cost policy is still required before production acceptance.


## Dyadic digit extraction allocation — PERF-005

Pre-edit brief and contract:

- Mode: measured allocation optimization in the existing exceptional transform.
- Acceptance: identical signed digits, output arrays, errors and physical state;
  lower complete-call allocations; unchanged ordinary diagnostics.
- Baseline: the Float64 8³ current research call on actual 1.13.2 allocates
  811,238,592 bytes. The unchanged production owner forms a reduced rational for
  every component and exponent band before integer division/modulo.
- Cause — VERIFIED: changing only this extraction reduces that call to
  577,696,680 bytes in three warmed samples with identical output hashes.
  Profile/counterfactual logs: `/tmp/hybrid-em-dyadic-allocation-profile-{base1132,v1-1132}.log`.
  Sampled allocation attribution is incomplete; it is not a total-memory proof.
- Invariants: the preceding input scan validates power-of-two denominators.
  For `n/2^d`, retain `floor(abs(n)/2^(d+band*width)) mod 2^width` and the original
  sign. Preserve band width/order, skipped empty bands, FFTs and reconstruction.
- Owner: `_em_dyadic_transform` in `src/models/full_pic.jl`, used by both public
  continuity diagnostic families and the isolated current research prototype.
- Compatibility: no API, schema, dependency, ordinary arithmetic or current
  projection policy changes; retain invalid-operand rejection.
- Strategy: shift the integer magnitude by `d+band*width`, then mask its low
  `width` bits. Julia's negative shift direction retains the same floor digit.
- Verification: independent rational floor/mod and exact DFT controls, archived
  baseline transform differentials, complete diagnostic/resource/state checks,
  concrete and full package diagnostic comparison, Aqua and formatting.

Both actual Julia **1.12.7 and 1.13.2** pass **1,536 differential assertions**,
**1,695 numerical/state/compiler/quality assertions** and **424 complete-call
resource controls per baseline/candidate snapshot**, all terminal exit 0.
The 360 new permanent assertions cover signed band boundaries, low tails,
forward/inverse exact integer-root transforms, invalid operands and input state.
All 28 concrete compiler analyses are clean. Package reports remain 22/21;
all terminal findings and complete printed trees match the respective baseline.

Across each runtime's 52 measured calls, all output hashes match. Sixteen
ordinary cases retain their allocation totals; 32 exceptional public diagnostic
cases allocate 11.74–27.17% less on 1.12.7 and 11.98–27.19% less on 1.13.2.
The four external prototype calls improve by 18.83–28.77% and 18.92–28.79%.
Each observed candidate exceptional allocation is below the smallest matching
baseline sample, including two variable baseline cases whose cause is unmeasured.
Batched ordinary checks preserve all checksums and allocation totals. Timing
variation is retained; no portable speed or peak-memory claim follows.

Final patch SHA256: `7bacd30f95f6eb560b898c537ed1439e0f1b3ffbccc11110a658945f815834c1`.
All 180 source/test hashes and a fresh patch replay match the tested candidate.
Commands, raw logs, preserved harness failures and exact terminal statuses:
`/tmp/hybrid-em-dyadic-allocation-handoff.md`; machine-readable verification:
`...-final-verification.json`, `...-quality-statuses.json`, `...-resource-statuses.json`.
The pushed optimization `afc324f` now has fully green
[GitHub CI](CI_RELIABILITY_PLAN.md#acceptance-run-at-afc324f): 368,815/368,816
assertions on actual 1.12.7/1.13.2, plus formatting and all MPI ranks.
The current prototype still allocates roughly 578–594 MB at 8³. Its rational
inverse policy and arbitrary-grid accuracy remain separate open work.

## Arbitrary-grid current conditioning — October 16

The unchanged isolated rational-current prototype fails the fixed engineering
accuracy target `64eps(T)*norm(J_reference, Inf) + qmin/2` on six of 26 fixtures
on **both Julia 1.12.7 and 1.13.2**. Each matrix process exits 1 with 1,880
other checks passing and six accuracy failures; 16 independent oracle controls
pass separately. All outputs are finite and repeatable, physical inputs remain
unchanged, and references at 1,024/2,048/4,096 bits meet the declared convergence
checks. Numerical convergence is not a rigorous enclosure. The target is an
engineering acceptance threshold, not a claimed FFT forward-error theorem.

The failing 5×5 cases are nearly longitudinal currents at large scale, near
underflow and with permuted anisotropic wavevectors. Relative errors are
0.99607/0.66667/0.85694 for Float32 and 1.39573/0.82143/0.58780 for Float64.
**VERIFIED:** the recorded forward/modal, inverse and final-rounding decomposition
places at least 84.6% of each failure's measured error before inverse rounding,
using the reverse triangle inequality. This statement concerns the measured
prototype and fixtures; refining only its inverse does not meet these targets.
Driver, raw results and logs: `/tmp/hybrid-current-conditioning-v1/audit.jl`,
`results{112,1132}.toml`, `audit{112,1132}.log`. Stored-input and output-bit
comparisons across runtimes pass (`comparison.log`).

A bounded follow-up applies the exact projector to spatial operands before
each mode's unchanged rational/FFTW transform, then uses the unchanged rational
inverse. Both versions still fail all six targets (1,170 other checks pass,
terminal exit 1). Relative errors become 0.83265/0.79167/0.52439 and
1.57655/1.14286/0.58684, respectively. Thus this specific reordering has mixed
effects and is not a repair. Evidence: `coupling.jl`, `coupling{112,1132}.log`
and `coupling{112,1132}.toml` in the same artifact directory.

The conditioning prototype remains isolated. The bounded production range
path above factors and reuses the unrounded projector. The six failing cases
and their unchanged target still require an independently checked transform
accuracy or error policy before claiming arbitrary-grid current acceptance.

### Integer enclosure experiment

An isolated direct-transform prototype passes the unchanged target on all 26
fixtures on Julia 1.12.7 and 1.13.2, including the six retained failures above.
Each process exits 0 with 851 root-enclosure controls, 138 transform/sign and
normalization controls, and 2,786 physical-current/state checks. The algorithm
uses integer outward-rounded Taylor intervals for roots of unity and exact
rational centers/radii through the full projection and inverse. It does not
use MPFR; the independent 4,096-bit serial reference does.

Its reported certificate bounds output error using an explicit enclosure and
a lower bound on the reference norm. This is experimental evidence, not a
production guarantee or an independent proof review. All inputs remain
unchanged and repeated outputs/enclosures agree. Accepted precisions are
128, 256 and 2,048 bits. Measured warmed calls allocate 347,608–42,146,688 B
on 1.12.7 and 347,576–42,146,688 B on 1.13.2 across these small fixtures.
The direct transform has quadratic work and the experiment is explicitly
capped at 125 cells; neither is a production fallback policy.

Artifacts: `/tmp/hybrid-current-certified-v1/{algorithm,check}.jl`,
`check-v1-{112,1132}.log`, `results{112,1132}.toml` and `initial-hashes.json`.
Algorithm SHA256:
`cf6690abbf964da45d86e11bc6e7ae40f70aa2280423027a10f340167289ee61`.
Remaining work: independent enclosure review, scalable transforms and bounded
storage, overflow-boundary decisions, precision-exhaustion/error semantics,
concurrency and full solver integration. No production current code is changed.

The subsequent isolated mixed-radix experiment uses separable transforms and
fixed-point integer centers/radii; modal factors round outward instead of
accumulating unrelated rational denominators. The final allocation refinement
passes **7,713** arithmetic/transform/conditioning checks per runtime, including
exact equality of all 26 outputs, centers, radii and certificate decisions to
its predecessor. It also passes **228,214** exact Fourier-mode/resource/error
checks at 8³, 12³ and 16³, and **361** Gaussian overflow-threshold and four-thread
shared-read-only-state checks per runtime. All six processes exit 0 on
1.12.7/1.13.2; original targets remain unchanged.

Across the 18 larger fixtures, warmed complete calls allocate
50,357,144–496,507,976 B. The refinement reduces allocation by 19.26–54.62%
on 1.12.7 and 19.35–54.62% on 1.13.2 versus its measured fixed-point predecessor;
this is aggregate allocation, not peak memory or a portable timing claim.
Small-case reductions are 8.51–51.05%. Resources remain substantial. Prime
line lengths still use a direct transform; the research cell cap and bounded
precision schedule are not production policies.

Frozen sources, raw logs and per-case comparisons:
`/tmp/hybrid-current-scalable-v2/{algorithm,check,resources,edges_threads}.jl`,
`verification.json` and `initial-hashes.json`. Algorithm SHA256:
`224b98ce1b0b9acaf1f8319ba5f846cb3786cabdc16405a3f2c0ab867bc30854`.
A production path for the enclosure algorithm still needs dispatch, general
overflow and precision-exhaustion decisions, a larger-prime cost policy, and
solver integration.
