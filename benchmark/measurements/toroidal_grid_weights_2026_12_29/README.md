# Physical-volume loading and live Hall waves on ToroidalGrid

The [contract](contract.md) records the criteria and the changes after a
failed first trial. The [model guide](../../../docs/TOROIDAL_GRID_HYBRID.md#particle-weights-and-physical-volume)
derives the revised shape. The [source fingerprints](sources.txt) identify
the local snapshots. The parent was c1b7edc5. Both trees used Julia 1.13.6,
one CPU thread, one OpenBLAS thread and a 1300M heap hint on the same
Windows workstation. The private environments shared FFTW 1.10.0,
SpectralOperators 0.1.10 and MPI 0.20.29. No MPI ranks or GPU ran.

## Charge and current

For a uniform distribution in Cartesian space, the previous method put
13/12 of the physical charge on the first ring. The excess survived
refinement. This follows from integrating the radial weight. The
[old implementation](parent-components.txt) gave the same factor on
three meshes with independent volume quadrature. The revised deposition
and gather use a common positive shape. The table shows the largest
absolute cell density error for a unit distribution. In each of the
last three columns [one correction is disabled](components.jl).

| Cells | Parent | Revised | No radial correction | Linear angle | Uniform ring away from axis |
|---|---:|---:|---:|---:|---:|
| 3 × 5 × 4 | 0.08732 | 1.45e−15 | 0.0950 | 0.0191 | 0.00220 |
| 4 × 8 × 3 | 0.08915 | 2.00e−15 | 0.0926 | 0.0114 | 0.00196 |
| 8 × 15 × 3 | 0.08703 | 4.22e−15 | 0.0882 | 0.00359 | 0.000947 |

The [compact tests](../../../test/models/toroidal_hybrid_pic.jl) use
another quadrature, constant vertical speed and an arbitrary Cartesian
virtual field. They include Float32, Float64 and an inner hole of radius
0.01. The [component checks](components.txt) include an additional
comparison of the underflow predicate across the exponent range.

## Sampling and independent tracer trajectories

The [sampling study](science.jl) fixes the mesh at 3 × 5 × 4, draws r
with density 2r and integrates both angles uniformly. The importance
weight is 2π² R/N. The vertical speed is 0.3 (1 − r²) and the axial
toroidal field amplitude is 0.85. A fixed charge density of 0.5 prevents
an empty-cell singularity. Each realization advances the coupled
population and fields by 2⁻¹⁰. The observables are initial density
relative to unity and endpoint electric field relative to deterministic
quadrature. Values are volume-weighted RMS relative errors over 16
independent seeds per count. Uncertainties are first-order standard
errors from the sample variance of the squared errors.

| Markers | Density | Endpoint electric field |
|---:|---:|---:|
| 512 | 0.1813 ± 0.0052 | 0.08558 ± 0.00207 |
| 2048 | 0.09575 ± 0.00302 | 0.04535 ± 0.00103 |
| 8192 | 0.04803 ± 0.00123 | 0.02297 ± 0.00060 |
| 32768 | 0.02351 ± 0.00075 | 0.01059 ± 0.00032 |

The [parent](parent-science.txt) missed the density screen with exponent
0.369. The [revised](science.txt) exponents were 0.491 for density and
0.503 for the field. Doubling the order of both meridional quadratures
changed the reference electric field by 2.16e−8 in relative L².
Quadrupling the azimuthal samples changed it by 9.84e−5, less than
1% of the smallest measured sampling error.

The orbit test isolates the particle force in the stationary vacuum
field with a weightless tracer, a resting ion and a fixed background.
Write κ = B₀R₀ for unit charge and mass. For meridional velocity
V (cos χ, sin χ) the exact radius is R(χ) = R(0) exp(V sin χ / κ).
The time and height follow by integrating R/κ and V sin χ R/κ in χ.
The third error measures the change of v_z − κ log(R/R(0)). The
integrator takes 32 steps on each of the n = 4, 8, 16 meshes.

| Test | Position orders | Velocity orders | Axial canonical momentum orders |
|---|---:|---:|---:|
| Outward, 4n × 4n angles | 2.14, 1.84 | 2.15, 2.03 | 2.16, 1.98 |
| Inward, (4n+1) × (4n−1) angles | 1.96, 1.88 | 1.94, 1.92 | 1.93, 1.90 |

The [trial](rejected.txt) without symmetric angular redistribution
missed the first position order at 0.77. The inward case was held
out until the redistribution was fixed.

## Coupled wave and time error

The [independent assembly](wave.jl) evolves a linear perturbation in face
flux and velocity. It constructs the signed incidence from face loops,
the field transfer from endpoint chords and two explicit radial
matrices, and the volume, particle and Hodge weights by quadrature.
No implementation function supplies an entry of the reference matrix.

At a stationary population and harmonic field B the first variations of
the position weights multiply zero ion velocity and zero electric field.
The density variation multiplies the zero opening relative current.
With L the line transfer followed by incidence, G the particle scatter,
V the volume matrix, H the magnetic weight including inverse permeability,
and W the particle weights, the remaining first-order equations are

```text
J   = V⁻¹ Lᵀ H f               Jᵢ = q V⁻¹ G W v
E   = (J − Jᵢ) × B / ρ
f'  = −L E                    x' = v
v'  = q/m [Gᵀ E + v × (Gᵀ B)]
```

The solver advances two opposite small kicks on four positive-weight
ions. The centered difference is compared at t = 0.634035 against the
matrix exponential of the independent equations. [Relative errors](validation.txt)
after eight steps were 6.07e−6 for flux, 2.87e−7 for velocity and
2.74e−7 for displacement. The six observed orders ranged from 3.64 to
4.12. A finite kick of amplitude 0.01 gave peak relative perturbation
energy drift of 1.12e−8 over eight periods of the fastest linear mode.
This checks a finite interval and the discrete linearization. The
[mesh study](final.txt) separately compares to continuum fields. Its
two live induction orders were 1.97 and 2.07.

## Cost and range

The [original benchmark](../../toroidal_grid_hybrid.jl) gives the
following medians of five warm samples with 8,192 live ions on
8 × 32 × 32 cells. Both [parent](parent.txt) and [candidate](final.txt)
ran from extracted sources with matching Git metadata lookup. An earlier
pair with and without a Git directory gave different archive costs and
was excluded. Both final processes peaked below 0.8 GB including the
n = 16 refinement. The times vary on this shared host. These measurements
compare the same physical inputs. The parent cannot meet the first-ring
density criterion by mesh refinement alone, so the numbers cannot
establish a speed gain at matched density accuracy.

| Operation | Parent ms | Revised ms | Parent bytes | Revised bytes |
|---|---:|---:|---:|---:|
| Setup | 3.938 | 4.048 | 4,696,507 | 4,701,202 |
| Step | 16.402 | 15.923 | 14,790,473 | 14,795,680 |
| Diagnostics | 2.976 | 2.648 | 2,363,686 | 2,368,333 |
| Raw save | 35.637 | 32.712 | 15,642,280 | 15,647,679 |
| Raw restore | 20.754 | 16.775 | 17,397,889 | 17,403,224 |
| Archive save | 99.519 | 98.864 | 19,724,248 | 19,729,439 |
| Archive restore | 26.326 | 21.651 | 18,779,608 | 18,785,023 |

On a separate random population of the same size the new angular exchange
[initially](before-range.txt) raised deposit cost from 623 to 1,355 μs.
For a positive contribution dq, the smallest nonzero product among dq
and the magnitudes of dq v is dq times the least nonzero factor among
1 and |v|. Rounding is monotone. One lower-limit check suffices and a
nonfinite sum stays nonfinite until recovery. Thus overflow can be
checked once per cell. The [revised median](components.txt) was 709 μs
with the same 263,534 allocated bytes as the original. New metric setup
took 9.2 μs, shape coefficients 4.8 μs, mapping 707 μs and electric
gather 255 μs. Gather allocated zero bytes. The shape coefficients are
computed once for all five evaluations in a step. Restoring both record
formats from before this optimization and taking the next unequal step
[matched every checkpoint value](final.txt).

## Verification boundary

The [bounds-enabled selection](neighbors.txt) passed 10,147 assertions
in 20 test files, including shear, annulus and solid-axis models. The
[wave, public API and fresh-process checks](validation.txt) cover the
finite-time wave, inference, IO failure and recovery, raw and archive
schema 3 continuation and migration from a full 8,192-ion parent save.
The [parent writer](historical.txt) also produced two small records.
Their [48 migration checks](confirm.txt) passed for both formats.
Schema 1 used the historical replay operator retained in the parent.
An original schema 1 executable was unavailable in this source snapshot.
The historical replay method is retained until a new step succeeds.
The same log records JuliaFormatter 1.0.62 and 1,042 focused assertions.
The logs use LF line endings with personal path prefixes removed.

The [frozen crosswalk](../../../handoff/2026-11-09/ROADMAP_CROSSWALK.json#L736)
maps M035 and M036 to P19. Its M037 separately adds the P20 loading,
boundary and backend work. The serial model here has a cold equilibrium,
a stationary conducting wall and contained trajectories. It does not
implement general material returns or imported plasma equilibria.
This record does not establish the full P20 package, long-time stability,
distributed or device qualification, independent release review or
exact-revision CI.

## Integrated CPU repeat

On Julia 1.13.5 the [20 neighboring files](r609tests.txt) passed 10,147
assertions. The [matrix exponential comparison](r609waves.txt) repeated
six wave checks. Peak relative energy drift over eight fast periods was
1.115 × 10⁻⁸. The [sampling and tracer runs](r609science.txt) passed all
16 checks, with RMS exponents 0.4912 for density and 0.5025 for the
electric field. A [support sweep](support.jl) evaluated [43,200 samples](r609support.txt)
through both seams, on both sides of the first and last half cells and
for central holes down to 10⁻⁶. All indices were valid and all weights
were finite and between zero and one. Peak partition-of-unity errors
were 9.65 × 10⁻⁸ in Float32 and 6.90 × 10⁻¹⁴ in Float64.

The [earlier writer](r609old.txt) produced a synthetic [schema 1](r609old1.txt)
and an actual [schema 2](r609old2.txt) record. Both passed 24 assertions
on load, resave and continuation to schema 3. A separate [full population](r609migration.txt)
passed the same checks. The 1.13.5 processes used one BLAS thread,
one Julia compute thread, bounds checks, existing compiled modules,
a 1450M heap hint and optimization level 1.

## Reproduction

Use Julia 1.13 with one Julia thread, one OpenBLAS thread and the project
for the source under test. Set STUDY to this directory. Before switching
from c1b7edc5, run the parent benchmark, run its save mode into a new
directory called old, and use the candidate's components.jl and
historical.jl scripts with the parent project. Pass two new directory
names to historical.jl, one for each schema. This script creates a
synthetic schema 1 step through the parent's historical operator and a
normal schema 2 step. Switch to the revised project and run the commands
below. Repeat the migrate.jl command for each of the two small records.

```sh
julia --project=. --startup-file=no -t1 --check-bounds=yes -O0 test/runtests.jl meshes/curvilinear meshes/toroidal fields/toroidal models/toroidal models/sheared initial_conditions/toroidal io/toroidal
julia --project=. --startup-file=no -t1 benchmark/toroidal_grid_hybrid.jl
julia --project=. --startup-file=no -t1 "$STUDY/components.jl"
julia --project=. --startup-file=no -t1 "$STUDY/science.jl"
julia --project=. --startup-file=no -t1 --check-bounds=yes "$STUDY/wave.jl"
julia --project=. --startup-file=no -t1 --check-bounds=yes "$STUDY/migrate.jl" old
julia --project=. --startup-file=no -t1 benchmark/toroidal_grid_hybrid.jl fresh save
julia --project=. --startup-file=no -t1 --check-bounds=yes benchmark/toroidal_grid_hybrid.jl fresh load
```
