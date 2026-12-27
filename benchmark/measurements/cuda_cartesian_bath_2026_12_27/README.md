# A velocity bath on Cartesian CUDA particle grids

These runs used Julia 1.13.5, one Julia thread, the RTX PRO 4000
Blackwell and Windows driver 596.36. The tree was `d1b7e931` with the
Cartesian bath changes in this revision. CUDA scalar indexing was
disabled. CUDA.jl 6.4.1 and 6.6.0 ran in separate processes outside MPI.

The [focused run](ou1-reg641.txt) on 6.4.1 passed 458 checks. The
[full explicit electrostatic group](ou2-reg6.txt) on 6.6.0 passed
4,121 checks. Before applying the bath the coupled particles and fields
must reproduce a separate field-only advance. The test compares work
and impulse against high-precision differences of the stored velocities.
It includes a zero-rate population, a zero-weight tracer, both charge
signs and a Float64 draw outside Float32 storage. The last case must
reject both the force and the bath update. Edits to the final velocity,
the pre-bath witness and the last work are refused.

## Damped oscillations and thermal statistics

In the [damped runs](ou2-science.txt), each side of a periodic box of
length eight has eight cells. One marker starts at each cell center.
Velocity points along the diagonal, with component amplitude 1/16.
The reduced reference groups particles by the sum of their cell
indices. It sums the CIC vertices using binomial multiplicities, solves
for every resolved positive sine mode directly, then integrates the
nonlinear plasma force and linear drag together by RK4. The two reference
steps 1/256 and 1/512 agree to within 10⁻¹² through time one.

With rate 1/2 and zero temperature, the production step ends with
full drag. Halving the interval twice from 1/8 gave maximum error
orders 1.021–1.055 over displacement and velocity across one to three
dimensions and both precisions. The D1 Float64 CIC control uses the
original specialized path. In a separate test the initial velocity was
multiplied by exp(−νh/2) and the reported final velocity divided by that
factor. This places a half-drag on each end, retaining full drag between
field steps. Orders were 1.998–2.012 for this symmetric experiment.

A neutral population of 32,768 markers of mass two starts with velocity
(−1/4, 0, 1/4). For rate 1.5 and temperature 1/2, the predicted mean
is the initial velocity times exp(−1.5t), and the variance per component
is (1 − exp(−3t))/4. The covariance between times 1/2 and 1 is the
first variance times exp(−0.75). Fit and held-out seeds test all three
components against these moments. The covariance standard error uses
the joint Gaussian fourth moment with known means. The largest
discrepancy across all ensembles was 2.693 standard errors or less
against a limit of five. The cumulative work differed from the
measured kinetic change by at most 2.73 × 10⁻¹². All 114 checks passed.

## Cross-version replay

The [6.4.1 writer](ou2-writer.txt) saved 257 neutral markers after two
steps on every Cartesian dispatch. The [6.6.0 reader](ou2-reader.txt)
started empty. It checked both raw files and archives for 22 dispatches
covering NGP through PCS, D1–3 and Float32/64. The two specialized
D1 Float64 CIC and TSC dispatches have a different schema. All 88
comparisons passed, including the next step, after removing only the
runtime label. The coupled, charged same-version tests above separately
check the interaction with Poisson and the two electric kicks.

## Cost and device traffic

The [cost run](ou2-cost.txt) on 6.4.1 used an active charged CIC
population with one marker per cell, rate two, temperature 1/4 and
step 1/32. Entries are medians in milliseconds for five warm
constructions, 31 steps and three calls per service. Other jobs
were active. These are workload measurements on a shared machine.

| Side | Storage | Setup | Step | Diagnose | Save | Load | Archive | Restore | Host bytes/step | Device bytes/step |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | Float32 | 9.632 | 1.144 | 1.165 | 17.783 | 3.887 | 68.893 | 2.613 | 38816 | 4 |
| 4 | Float64 | 11.503 | 1.107 | 1.253 | 15.717 | 4.220 | 63.171 | 2.303 | 35296 | 8 |
| 16 | Float32 | 13.806 | 1.436 | 5.988 | 19.102 | 3.009 | 84.304 | 4.591 | 43008 | 20 |
| 16 | Float64 | 15.239 | 1.288 | 6.266 | 19.864 | 4.498 | 72.989 | 5.649 | 39504 | 40 |

Each profiled step downloaded five 24-byte status records, one
32-byte work and momentum record and one scalar of the field precision.
It uploaded eight bytes. The allocation columns exclude persistent
buffers. Peak process RSS including compilation was 1,815,068,672 bytes.
The 24 checks include identical state after both load services.

## Reproduction

The projects below point to the same checkout with the indicated CUDA
version and cuFFT. Use a fresh existing directory for DIR.

```sh
file=benchmark/cuda_cartesian_electrostatic.jl
julia --startup-file=no -t1 --project=cuda641 --check-bounds=yes test/runtests.jl device/cuda_electrostatic_cartesian_bath
julia --startup-file=no -t1 --project=cuda6 --check-bounds=yes test/runtests.jl device/cuda_electrostatic
julia --startup-file=no -t1 --project=cuda641 "$file" --bath
julia --startup-file=no -t1 --project=cuda641 "$file" write-bath DIR
julia --startup-file=no -t1 --project=cuda6 "$file" read-bath DIR
julia --startup-file=no -t1 --project=cuda641 "$file" --bath-cost
```
