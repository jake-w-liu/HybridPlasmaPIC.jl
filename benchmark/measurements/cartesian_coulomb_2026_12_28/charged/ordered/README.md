# A velocity bath followed by Coulomb scattering

The [public test](../../../../../test/device/cuda_cartesian_bath_coulomb.jl)
compares the intermediate velocity with an isolated bath and the
final velocity with an isolated Coulomb map. Using two cells per axis
gives a vanishing projected field at nonzero charges. The
[initial 6.4.1](ord141641.txt) and [6.6.0](ord1416.txt) tests used
neutral markers, which the cross channel correctly refused. The
corrected tests keep both species charged. Further tests cover inactive
and overlapping species, nonuniform stochastic weights, empty packets,
a nonzero field, damaged intermediate and final velocities, mismatched
epochs and order, a failed writer and a failed scatter after a valid bath.

## Moment equations

The [independent calculation](operators.jl) extends the [five-particle
angular integrals](../portable/moments.jl). Each cell holds three
negative particles of mass 1 and two positive particles of mass 2
with equal weights. A third population supplies the four-phase charge
wave. The two active bath frequencies are 16 and 2. The temperature
is 1/16. The wave population has no bath or collisions. The electric
field amplitude is 16/π.

The field impulse acts first. For component means u and second moments
G, the bath acts by

```text
aᵢ = exp(−νᵢ h)
uᵢ' = aᵢ uᵢ
Gᵢⱼ' = aᵢ aⱼ Gᵢⱼ + δᵢⱼ (1 − aᵢ²) θ / mᵢ .
```

The transverse energy sum receives the variance term twice.
The self triplet and pair precede the shuffled cross visits. Averaging
the conditional moments over their permutations gives a linear map
on 56 entries including the constant. Its repeated product gives the
finite-step prediction. Exponentiating the sum of the generators gives
the continuous reference. With the bath disabled, both agree with the
earlier calculation. The bath alone agrees with its matrix exponential.

The [GPU driver](thermal.jl) uses eight seeds at 2, 4, 8 and 16 steps
over 1/16 with 16,384 cells per geometry. It checks field, charge, cell
occupancy, transfer and conservation at every step. Displacements
stayed below 0.0844 cell. The upper bound on pair speed from the
post-bath kinetic energy stayed below 3.786, within the speed floor of
8. The angular law therefore has a fixed rate in this sample. Gaussian
noise is unbounded, so these checks apply to the recorded ensemble.

## Physical results

| CUDA.jl | Public tests | Moment and resource tests | Download per step | Median step time ratio with and without the bath |
| --- | ---: | ---: | ---: | ---: |
| 6.4.1 | [818](ord143641.txt) | [10,145](therm147641.txt) | 896–904 B | 1.077 |
| 6.6.0 | [818](ord1436.txt) | [10,145](therm1476.txt) | 900–912 B | 1.074 |

All 36 numerical rows matched between releases. The largest discrepancy
of the six final observables across the three field signs was 4.035
standard errors against a limit of five. Reversing the two sources,
omitting the field, omitting scattering, removing noise or turning off
the entire bath each missed by at least 80.64 standard errors at two
steps. The observed mean relative drift orders were 0.764 in D1,
0.780 in D2 and 0.809 in D3 at both precisions. The leave-one-seed-out
uncertainty ranged from 0.041 to 0.057. The analytic order was 0.777
over the same range.

CUPTI recorded 37 downloads and zero uploads per combined step, six
more downloads and 160 more bytes than scattering alone. Device copy
volume was unchanged. A buffer rotation retains the intermediate
velocity. Each ratio uses 11 synchronized timings per path after four
warm steps and one transfer trace. Ratios varied under workstation
load. Live memory includes other allocations in the process. Host
snapshots for science checks were outside the cost measurements.

## Reproduction

Use Julia 1.13.5 and one BLAS thread with the corresponding CUDA project
on a physical device outside MPI. From the package root run the public
test and thermal.jl separately with `--startup-file=no --threads=1,0
-O1 --check-bounds=yes --heap-size-hint=2G`. The recorded GPU was an
RTX PRO 4000 Blackwell running driver 596.36. The baseline tree was
9a3f622f with the cyclic count correction and this source combination.

The [matrix-only run](ord147theory.txt) is a control. Other combinations,
broader rate regimes and full reconstruction of earlier collision
counts remain open.
