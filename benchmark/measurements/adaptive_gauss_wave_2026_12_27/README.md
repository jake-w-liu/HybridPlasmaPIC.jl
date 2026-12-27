# Adaptive Maxwell waves with and without discrete Gauss compatibility

**The adaptive runs failed the spatial accuracy screen in both directions.**
Moving the parent-average magnetic force to the coarse step kept the
stationary field exact in all ten candidate runs. The wave test still
failed under both time splits and the public single-rate solver on
the adaptive mesh. Removing the incompatible gradient component from
the analytic data reduced the measured wave error. Both successive
ratios remained below 3.5.

## Wave results

[The full wave log](wave.txt) contains 36 paired evolutions, including
the time refinements. Each entry in the table gives relative full-field
error ratios for n = 4 to 8, then 8 to 16. The ratio is the coarser
error divided by the finer error. The same threshold applies to all
columns. For electric and magnetic Hodge matrices H and M, the reported
relative error is

    √((‖δe‖²_H + ‖δb‖²_M) / (‖e_ref‖²_H + ‖b_ref‖²_M)).

| Evolution | Direction | Raw wave | Compatible wave |
|---|---|---|---|
| Original split | +x | 2.3931, 2.9089 | 2.6536, 3.1825 |
| Original split | −x | 2.4198, 2.9118 | 2.6707, 3.1835 |
| Candidate split | +x | 2.3945, 2.9113 | 2.6561, 3.1880 |
| Candidate split | −x | 2.4213, 2.9142 | 2.6733, 3.1890 |
| Single rate on adaptive mesh | +x | 2.3960, 2.9106 | 2.6583, 3.1867 |
| Single rate on adaptive mesh | −x | 2.4224, 2.9146 | 2.6749, 3.1897 |
| Uniform fine | +x | 3.9780, 3.9946 | 3.9780, 3.9946 |
| Uniform fine | −x | 3.9780, 3.9946 | 3.9780, 3.9946 |

The final assertion records **24 failed ratios out of 32**, one for
each adaptive entry and mesh pair. This includes all eight failed
ratios in the original four raw split series. All 32 successive
counterpropagating error ratios exceeded 1.0. All 12 fixed-mesh
temporal ratios on the adaptive mesh were in [4.0050, 4.0080], inside
the unchanged interval (3.9, 4.1). Both wave families give identical
uniform-fine results.

At n = 16, the compatible single-rate run on the adaptive mesh gave
relative error 0.010541 in +x and 0.010539 in −x. The uniform-fine
control gave 0.000879 in both directions. The corresponding sampled
counterpropagating errors were 0.003823 and 0.004079 on the adaptive
mesh and 0.000431 on the fine mesh.

All adaptive runs use Δt = h/32 in the spatial sweep. Uniform fine
uses twice the resolution on each axis and two steps per macro interval.
The time check uses successive endpoint differences for h/32, h/64 and
h/128 at n = 4. The transverse periodic tile has side length 2h, so
the experiment holds the longitudinal domain fixed and changes the
transverse period. The ratios describe these three scales.

## Why a charge constraint limits the raw comparison

The raw incident field has E along y, B along z and propagation direction
s = ±1 along x. Set h = 1/n on a periodic box (1, 2h, 2h) with n×2×2 base
cells. Refine the entire half x ≥ 1/2. In the analytic solution,

    x₀ = 1/2 − s/32
    Ey = cos(2π(x − x₀ − s t))
    Bz = s Ey.

The crest passes x = 1/2 halfway through the interval from 0 to 1/16.
Edge integrals use the electric value at the edge x coordinate. Face
integrals include the exact sinc average of the cosine across x. Each
coefficient is first evaluated in Float64. The algebra below treats
those represented cochains as exact numbers. No phase or amplitude fit
is used.

Let G be the discrete gradient and C the curl on this fixed mesh.
Write e₀ and e_T for the initial and final
raw electric samples. Define p as the H-orthogonal projection of e₀ − e_T
onto the range of G. [The calculation](projection.jl) finds p = Gφ by
solving

    Gᵀ H G φ = Gᵀ H (e₀ − e_T).

The code fixes one potential to zero. Symmetry in y and z reduces the
solve to a quotient by translation through one root cell in either
direction. It checks every original vertex equation, curl identity
and orthogonality with rational arithmetic. The two endpoint
projections give p by subtraction.

**Assumption.** The stored numerical state starts at these same raw
cochains, uses the same fixed Hodge and evolves with zero impressed
current and no change to the reference charge. Let q = Gᵀ H (e_num − e₀)
be the actual net nodal drift after storage. The bound with ε = 0 requires
exact preservation of that initial discrete charge. The bound with
ε > 0 applies only when ‖q‖∞ ≤ ε. Here every row uses its own measured
exact rational ‖q‖∞. A different solver may use the same bound only
if it satisfies the same drift limit. No projection of the numerical
endpoint is made.

For electric endpoint error δe = e_num − e_T we have

    pᵀ H δe = ‖p‖²_H + φᵀ q.
    |φᵀ q| ≤ ‖φ‖₁ ε.

Cauchy–Schwarz and the nonnegative magnetic energy give the relative
full-field error floor

    max(0, ‖p‖²_H − ‖φ‖₁ ε) / (‖p‖_H √(‖e_T‖²_H + ‖b_T‖²_M)).

When p vanishes the floor is zero. The code checks the pairing and the
squared lower bound exactly before printing Float64 results. The
`necessary_fraction` value is the squared floor divided by the measured
squared full-field error. Its denominator includes magnetic error.

The calculation only constrains this comparison to the raw interpolant.
It gives no bound on a different Hodge, an imposed charge or a different
analytic sampling operator. A nonzero gradient part can coexist with
error in the transverse dynamics.

### Consequence for this sequence

The measured lower bounds exceed 0.04622, 0.02464 and 0.009675
on the adaptive mesh at n = 4, 8 and 16 in either direction. At n = 16 they account for
45.58–45.75% of the squared raw error on the adaptive mesh. This last
fraction is a lower bound computed separately for each run.

The largest adaptive raw error at n = 4 was below 0.10102. Keeping that
accuracy and passing both successive ratios greater than 3.5 would
require an n = 16 error below 0.10102 / 3.5² < 0.008247. This is below
the measured lower bound. Changing the time split alone cannot achieve
that combination if the same charge constraint and drift limit are
retained. This finite comparison does not predict an asymptotic order.

## Control with compatible analytic data

The [new contract](contract.md) was set after the original
[constant and raw-wave screen](followup-contract.md),
[spatial diagnostic](spatial-contract.md) and [charge bound](charge-contract.md).
All runs reported below use the same solver source. The charge bound now
uses the exact measured drift. Its exploratory calculation used the next
Float64 above each logged maximum as a conservative ε.

The second analytic family removes only the H-orthogonal gradient
component at each sampling time. It uses the same magnetic flux and
has exactly zero discrete charge before conversion to field storage.
Its curl is unchanged. This leaves the integrated Faraday relation
intact. The projected analytic derivative need not equal the discrete
Ampère load. This control separates the effect of charge incompatibility
from the remaining spatial error.

Each pair of solves starts separately, uses the same time policy and
advances without analytic forcing. The raw start and the compatible
start differ by a discrete gradient p₀. In exact arithmetic all magnetic
updates and electric kicks then agree. The difference should be
(e_raw − e_compatible, b_raw − b_compatible) = (p₀, 0) at every time.
The logged `residual` measures the deviation at the endpoint in the
full-field Hodge norm, relative to the initial raw norm. The test checks
the relative residual against 128 n eps(Float64) and requires bitwise
agreement of the uniform fine endpoints.

The paired experiment changes the definition of the analytic data. In
particular, projected fields can have components absent in the raw
plane wave. The component errors in each row are measured against the
corresponding reference. The sampled counterpropagating error is the
weighted RMS of (δEy − s δBz)/2 along y = z = 0. A periodic plane
wave interacts with both interfaces, so this diagnostic cannot by
itself determine a reflection coefficient.

Across all 36 pairs the largest relative residual in this invariant
was 2.34 × 10⁻¹⁶ or less. The largest compatible nodal charge after
initial storage was 2.62 × 10⁻¹⁸ or less. Changes in electric and
magnetic Gauss residuals from each compatible start were below
3.75 × 10⁻¹⁷ and 8.36 × 10⁻¹⁸, respectively.

At n = 16 in +x, the raw initial charge is exactly zero. Both runs
then start with identical represented fields. The projected reference
alone removes a gradient component of relative size 0.0096753 at the
end. In −x the initial data need a correction and the final reference
already has zero charge. This directional check also shows why
projecting only the start would leave a biased comparison.

## Spatial residual before a single step

[The spatial calculation](spatial.jl) compares the instantaneous Maxwell
operator with the integrated analytic time derivatives. It evaluates

    r_E = H⁻¹ Cᵀ M b − e′
    r_B = −C e − b′.

[All 16 residual cases](spatial.txt) pass the roundoff checks for
Faraday and the uniform-grid identity
`r_E = (sinc(h)^2 − 1) e′` where applicable. Here the uniform control
uses the base spacing h. On the half-refined mesh the raw Ampère
residual relative to the Hodge norm of e′ decreases from 0.38357 to
0.03959 in +x and from 0.31809 to 0.02948 in −x between n = 4 and 32.
Between 93.98% and 99.43% of its squared norm comes from leaves
touching either interface. Each sum of leaf squares reproduces the
full squared norm exactly.

At n = 4, 8 and 16, only 16.21–32.11% of the squared Ampère residual
lies in gradients. The code independently projects the analytic
derivative and the residual, then checks the remaining Ampère relation
exactly. At n = 16 the compatible relative residual is 0.07042 in +x and
0.04792 in −x. Thus a spatial discrepancy remains before the choice of
time integrator can matter. The instantaneous residual alone cannot
establish the endpoint convergence rate.

A next independent check would apply the electric and magnetic Hodge
forms to locally affine fields across each interface, measure their
moment errors separately, and repeat both wave screens after any change.
The same tests must still check positive energy, incidence identities,
translation symmetry and the field work ledger.

## Stationary field under joint refinement

[The static run](static.txt) starts from E = 0 and unit Bz on a
two-cell periodic tile with odd x slabs refined. At n = 4 the code
also checks a full unit cube with 4³ roots. At fixed n = 4, halving
the step three times gives the original split error ratios 3.99887,
3.99972 and 3.99993. All three lie in (3.9, 4.1). At fixed Δt/h = 1/32,
the same split produces first-step error 9.73927 × 10⁻⁶ at all six
scales. Error at time 1/32 increases under this joint refinement.

| 1/h | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| Original split, final error × 10⁵ | 1.943 | 3.848 | 7.396 | 12.621 | 14.540 | 15.320 |
| Candidate, final error | 0 | 0 | 0 | 0 | 0 | 0 |
| Uniform fine, final error | 0 | 0 | 0 | 0 | 0 | 0 |

In all ten candidate cases the initial and final cochains agree exactly
and the measured splitting and rounding work are zero. The tile and full
cube give equal first-step and final errors for each policy. On both
static and wave problems the unmodified two-level map must reproduce a
public step, fields and both work terms. The signed work ledger is
checked at every split step. Single-rate runs use the corresponding
modified-energy ledger.

## How the stationary control works

For unit permeability and c = 1, let C be the oriented curl, D the
electric displacement cochain, b the magnetic flux and H the electric
mass. The source-free semidiscrete equations are

    D' = Cᵀ (M₀ + M₁)b
    b' = −C H⁻¹D

where M₀ and M₁ are the two levels' leaf contributions to the magnetic
mass. The published composition applies the M₀ kick with a half macro
step on either side of a pair of M₁ substeps. Even when the total force
is zero on a constant b, intermediate kicks can create a nonzero D that
gets used in the drift.

For each refined base parent P, assemble the child sum M_P. Let K
contain the three cochains representing unit Cartesian fields. In
integral coordinates each entry of K is its face area or zero. Assemble

    U_P = M_P K
    G_P = Kᵀ U_P
    R_P = U_P G_P⁻¹ U_Pᵀ.

[The benchmark](operators.jl) checks G_P = volume(P) I exactly. Then R_P K = M_P K.
The aggregate R = Σ_P R_P is transferred to the coarse kick. Equivalently
replace the magnetic matrices by M₀ + R and M₁ − R without changing their
sum. Evaluating Cᵀ U_P times three averages is enough to implement the
correction. No estimated equilibrium, threshold or field reset is used.

For any b, bᵀ(M_P − R_P)b is the minimum of
(b − Kα)ᵀ M_P (b − Kα) over constant vectors α. The two new level forms
are positive semidefinite and sum to the same magnetic mass. Each is
bounded above by the full form. Each annihilates a globally constant
magnetic field after the adjoint curl. The fine form vanishes on K, and
the coarse one gives the full zero force. The cochain incidence identities
still apply to each individual kick and drift. These are algebraic
properties of this two-level operator, with no assertion of stability
for every product of the split flows.

The candidate lives only in this benchmark. It has no production
checkpoint format, particle coupling, source treatment, material jumps,
partitioning, accelerator implementation, deeper levels or moving mesh.
The production time policy is unchanged. Exact equilibrium
would make the original nonzero-error temporal ratio undefined. Here the
baseline retains its fixed-mesh ratio check. A separate nonconstant
wave supplies the time-order test for both policies.

## Reproduction and provenance

Set `HPIC` to the path of an instantiated environment containing this
checkout. Run [run.jl](run.jl) from this folder in separate processes.
The recorded runs used Julia 1.13.5.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for mode in static spatial wave
do
    julia --startup-file=no --threads=1 --gcthreads=1 -O0 \
        --compiled-modules=existing --heap-size-hint=480M \
        --heap-target-increment=96M --project="$HPIC" run.jl "$mode"
done
```

The final command returns an error after listing every failed ratio.
In [evolution.jl](evolution.jl), pair 1 means n = 4 to 8 and pair 2
means n = 8 to 16.

Each log header records the working copy revision, CPU, Julia version,
Julia and BLAS threads. Other work was in progress on the checkout.
`digest` is SHA-256 over the concatenated contents of the sorted
`src/**/adaptive_{maxwell,yee}*.jl` paths. `code` uses the same procedure
for this directory's sorted `.jl` and `*contract.md` files. Both hashes
normalize CRLF to LF.

`seconds` and `bytes` on a family row include advancement and its checks.
For a pair, the projection line reports its setup and three samples. The
following timing row includes mesh setup, both solves, projection and
diagnostics. Timings include compilation where applicable. The single
process high-water mark is `rss_B`. These data are from one shared
workstation. They include exact-arithmetic diagnostics outside the solver.

| Run | Cases | Elapsed | Peak process RSS | Exit |
|---|---:|---:|---:|---:|
| Stationary | 27 | 61 s | 1.005 GB | 0 |
| Spatial residual | 16 | 52 s | 0.944 GB | 0 |
| Wave | 72 | 197 s | 1.344 GB | 1 |

The launch guard observed 12.09, 8.97 and 11.81 GiB free, respectively.
For the n = 16 forward candidate pair, setting up the projection and
sampling three times took 0.175 s and allocated 196 MB cumulatively.
The raw and compatible advances including checks took 5.00 and 5.89 s,
allocating 1.33 and 1.28 GB. Units for GB and MB are decimal.

Rechecking the earlier experiment against these logs gave identical
reported errors, Gauss drifts and work for all 27 stationary and 26
overlapping raw wave cases. All 16 earlier spatial diagnostic rows also
matched on their common physical quantities. The wave failure trace
omits the local absolute path prefix.
