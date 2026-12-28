# Reaction inventories, scattering and pair injection

P36, M061 and M062. Julia 1.13.5, one Julia, BLAS and FFTW thread
on the Windows workstation. The five corrections through `e3eb3195`
are compared with `a9498813`. The later recoil check starts from
`aefab53f`. The differences affect the serial solvers.

## Mass ratio and ionization

[The incident beam](recoil.jl) moves with the impact targets.
Cold elastic partners have the same transverse drift and differ only
along z. The elastic radius is r = mₙ |g| / (mₚ + mₙ). Even an exact
reversal can change the velocity by at most 2r. Relative to the
ionization threshold the maximum kinetic energy is 2 mₚ r² / Eᵢ.

| Precision | Upper bound | [Before](recoil-before.txt) | [After](recoil-after.txt) |
| --- | ---: | ---: | ---: |
| Float32 | 0.249993 | 4.127324 | 0.127324 |
| Float64 | 0.002883 | 4.001468 | 0.001468 |

Each old update shifted the common transverse velocity by one unit
in the last place. The earlier small-speed guard in `40e2aa35` missed
these light targets. The guard now tests the scattering radius. The
impact stage kept its atom, IDs and RNG state. The [focused registry](tests.txt)
passed 5,966 checks. Run `recoil.jl` from the corresponding checkout
root with FFTW and HybridPlasmaPIC in the project. The test uses a fresh
scratch directory. It reports the old counterexample without failing
the process.

[The alternating comparison](alternating.jl) takes a pristine local
`aefab53f` checkout as its only argument. It loads the old update under
a separate name and uses 65,536 particles, fixed input arrays and RNG
state, and 51 measured pairs. Allocation was zero in both kernels.
The [median paired ratios](timing.txt) were 1.005 for Float32 and
1.193 for Float64. The latter is a measurable cost.

## Independent electromagnetic pair study

At `a9498813`, [paired.jl](paired.jl) injects a unit pair into a
homogeneous transverse field. After injection at τ, J′ = 5E/4 and
E′ = −J give E(1) = cos(√(5/4)(1−τ)). The analytical reference keeps
the requested injection time even when the solver can insert only at
the next step. All [3,788 checks](paired.txt) passed. The declared
orders are 1.85–2.15 with aligned births and 0.85–1.15 with a
consistent delay. An inverted current, omitted current and missing
priming impulse each exceeded the endpoint limit of 10⁻⁵.

| Deadline | Number of substeps | Fitted order | Finest three levels |
| --- | ---: | ---: | ---: |
| 1/2 | 1 | 2.0008 | 2.0001 |
| 1/2 | 2 | 2.0002 | 2.0000 |
| 1/3 | 1 | 0.9726 | 0.9902 |
| 1/3 | 2 | 0.9741 | 0.9910 |

Run the script from the checkout root. A separate CIC loading test
on 8–64 cells found order 1.995 ± 0.010 for interpolation of a
known vacuum mode. Across seeds 1001–1064 the cosine mean of 16–256
new pairs gave RMS exponent 0.483 ± 0.038. Errors are paired jackknife
standard errors over 32 spatial sample blocks or 64 seeds respectively.
These measurements isolate the initial distribution and interpolation.

## Five corrections through e3eb3195

The changes protect the common drift, accepted pair IDs, the elastic
energy and momentum relation, inactive electric axes and the exhaust
history. [The integrated tests](growth98tests.txt) passed 17,580
assertions. [The JET run](growth98jet.txt) reported no package errors
and 86 external reports. [All 18 prior histories](growth98replay.txt)
repeated their next steps from raw and archive data. See the earlier
[ionization comparison](../ionization_history_2026_12_27/README.md).
Set PROJECT to a Julia environment with each checkout developed locally and its test dependencies installed. The two measurement
directories are siblings of the checkout. Set D to the absolute path
of this measurements folder. With a single thread, use the following
commands on the corresponding revision.

```sh
# On the parent
julia --startup-file=no --project="$PROJECT" -O2 benchmark/ionizing_electrostatic.jl measure ../before equal_pairs elastic elastic_gas gas
# On the candidate
julia --startup-file=no --project="$PROJECT" -O1 --check-bounds=yes test/runtests.jl coupling/ particles/collisions particles/ionization_bounds integrators/ionizing_e integrators/collisional_electrostatic models/implicit_em models/empic models/paired_empic models/full_pic
julia --startup-file=no --project="$PROJECT" -O2 benchmark/ionizing_electrostatic.jl measure ../after equal_pairs elastic elastic_gas gas
julia --startup-file=no --project="$PROJECT" -O2 "$D/replay.jl"
```

[The four comparisons](replay.txt) checked diagnostics, state and next
state. The common-weight step removed 540 pairs. Minimum allocation
rose from [5,167,815](pre_cost.txt) to [6,168,069 bytes](post_cost.txt)
with the new ID inventory. The first restore timing went from 11.84 to
30.54 ms. [Eleven timed repeats](repeated.jl) on the same files gave
medians of [12.63](repeat_pre.txt) and [12.73 ms](repeat_post.txt).

The [full local Case 49](full49.jl) passed [64 checks](full49.txt).
[An independent Python calculation](check49.py) used NumPy and SciPy
to recompute the references from the [recorded table](case49/49_reaction_statistics.csv).
[The largest absolute discrepancy](case49_crosscheck.txt) was
6.96 × 10⁻¹⁴. These runs preceded the light-target correction.
The broader reaction, migration and resource gates remain open.

## Migration after growth

On the `e3eb3195` reaction sources, [two](mig98r2.txt),
[four](mig98r4.txt) and [eight](mig98r8.txt) Microsoft MPI ranks
passed 147 assertions per rank. Run the [same migration test](../ionization_history_2026_12_27/migration.jl)
with the MPI harness on one node, bounds checks and one Julia and BLAS
thread per process. The source step remains serial. The test moves the
resulting populations between ranks and verifies every received row.

## Cold scattering on restart

With positive weights, equality in 2 M K ≥ |P|² requires a single
velocity across the entire incoming beam. The reader reconstructs
this velocity from the moments and requires it to be representable.
A nonzero exchange with prescribed cold targets then requires a
positive relative speed and represented collision probability.

[The reproducer](cold-replay.jl) changes one or eight identical
electrons moving with the gas into stationary electrons, then assigns
their energy and impulse to the gas. [Before the check](cold-before.txt)
both readers accepted these changes at both precisions. The next
interval created one or eight false births. [After the check](cold-after.txt)
all eight restores failed without changing their destinations.
[The changed test module](tests-cold.txt) passed 1,745 checks.

Run [science.jl](science.jl) in a fresh process from the checkout
root. An independent angular integral includes both the chance of
scattering and the speed-dependent probability of subsequent
ionization above threshold. With 65,536 primaries the predicted
birth fraction is 0.432911. All five observables in both precisions
were within 1.57 standard errors. Four wrong laws missed the
five-standard-error bound. [The recorded run](fresh.txt) includes
18 compound source checks and 170 paired electromagnetic checks.
