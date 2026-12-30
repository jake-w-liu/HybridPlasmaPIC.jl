# Cartesian Ohmic heating on one NVIDIA device

The [transport controls](transport_plan.md) fix the signs, initial values
and thresholds for a helical mode. At each RK4 stage the magnetic
field provides both the resistive induction and the electron heat
source. The ion push uses the ideal field. A pressure remainder
records energy increments too small to change the public pressure
word in one step.

## Physical runs

All CUDA results here used an RTX PRO 4000 Blackwell outside MPI.
File names end in `641` for CUDA.jl 6.4.1 and `6` for CUDA.jl 6.6.0.
The Julia versions were 1.13.5 and 1.13.6. The runner used a single
Julia thread, one BLAS thread and scalar indexing disabled. Local paths
are abbreviated. Long failure logs contain the assertion and compiler
excerpts. The runs span successive candidates. Only the last registered
test file below ran on the implementation with all the corrections.

| Check | 6.4.1 | 6.6.0 |
| --- | --- | --- |
| Helical mode, both signs, D1–3, Float32 and Float64 | [312](runs/r737helical641.txt) | [312](runs/r737helical6.txt) |
| Original 8, 16, 32 mesh test | [282 passed, 6 failed](runs/r740mesh641.txt) | [282 passed, 6 failed](runs/r740mesh6.txt) |
| Supplemental lattice and finer mesh test | [456](runs/r740resolved641.txt) | [456](runs/r740resolved6.txt) |
| Sampling and held-out seeds | [686](runs/r740noise641.txt) | [686](runs/r740noise6.txt) |
| Historical checkpoint continuation | [36](runs/r760back641.txt) | [36](runs/r760back6.txt) |
| Transport continuation from opposite CUDA release | [72](runs/r763read641.txt) | [72](runs/r763read6.txt) |
| Registered device file after the Hall and carry fixes | [579](runs/r779lifecycle641.txt) | [579](runs/r779lifecycle6.txt) |

## Scientific limits

The [independent temporal reconstruction](oracle/r787temporal.txt)
found slopes from 1.9631 to 2.1364 across the two precisions in the
initial helical runs. At the finest step the maximum relative velocity
error was below 0.000389. Deliberate changes of sign, heating and ion
force produced clearly different observables. The [CPU reference](runs/r707cpu.txt)
is a separate check.

The original heat order on the negative branch fails on 8 to 16 cells
for CIC, TSC and PCS in both precisions. On a translated lattice the
gather and scatter gains are both g. The velocity equation has a term
i(g²−1)u from the unsmoothed gyration. The [independent semidiscrete
solution](oracle/r787analytic.txt) predicts coarse heat orders near
1.770, 1.739 and 1.661 for the three shapes. In addition, a warm public
Float32 pressure quantizes small changes. [Direct time stepping](oracle/r787discrete.txt)
and [sampling controls](oracle/r787sampling.txt) separate these effects.
The original 8 to 32 screen is retained. On the finer 16 to 64 pairs,
the 6.4.1 integrated heat orders range from 1.9224 to 2.0129.
The additional study uses the public pressure and its stored remainder.
It does not replace the public pressure test.

## Failure records

* r714 and r715 distinguish loss of the Ohmic field under pressure
  cancellation. r720 checks the derivative tag. The old controls
  deliberately assert the former behavior. Exit zero on a witness
  alone does not imply correct arithmetic.
* r718 contains the initial mesh and noise trials. The r723 and r731
  small pulses expose lost increments. r724 and r726 failed compilation
  with a mixed-precision tuple. r729 and r730 rejected the ordered
  record keys. r736 and r737 record subsequent runs.
* r744 used a frozen-ion expectation after the half kick. The original
  input is in [frozen_trial.jl](frozen_trial.jl). The corrected
  [weak force test](weak.jl) includes the ion response. Compare r749,
  r750, r758 and r768. r756 and r758 separate loss of a Hall kick
  from rejection of a small finite speed. r768balanced641 had no valid
  environment and [r770](runs/r770balanced641.txt) repeated that test.
* r759 and r764 exposed force and replay defects. r768 and r769
  checked the fixes. [The next independent probes](probe_regression.jl)
  found pressure carry cancellation even with a nonzero weighted sum,
  and accepted missing arithmetic tags. [The Hall probe](probe_hall.jl)
  showed a lost term in J × B. r774 records the failures. r779 covers
  those three corrections. [Direct ion recoil](recoil/README.md)
  covers the separate weak species friction and specialized D1 force
  failures in r774. The original coarse heat discrepancies remain.

## Reproduction

Use a prepared project pointing at the checkout with the indicated
CUDA.jl version. Start in the repository root. The registered file uses
the package test runner. Pass `mesh`, `resolved` and `noise` separately
to [refine.jl](refine.jl). The original `mesh` run has the known failures
above. The subdirectory [runs](runs) preserves all three outcomes.

```
julia --startup-file=no --threads=1,0 --check-bounds=yes -O1 test/runtests.jl device/cuda_cartesian_transport.jl
julia --startup-file=no --threads=1,0 --check-bounds=yes -O1 benchmark/measurements/cuda_transport_2026_12_30/helical.jl cuda
julia --startup-file=no --threads=1,0 --check-bounds=yes -O1 benchmark/measurements/cuda_transport_2026_12_30/refine.jl mesh
```

For fresh-process migration use [migrate.jl](migrate.jl) with
`write transport <new-directory>` then `read transport <same-directory>`
on the opposite release. Use the same procedure in reverse. The historical
writers used `2d567c74` with the driver and `historical` in place of
`transport`. Each test compares the state at restore and after the changed
step, excluding process metadata. For independent reductions run
`python -B` on each of analytic.py, discrete.py, temporal.py, controls.py
and sampling.py in [oracle](oracle). Sampling requires NumPy.

[Stability check measurements](rates/README.md) compare the seven
component reductions with the fused GPU reduction on two grids and
both precisions. The paired times cover only the frozen magnetic bounds.
