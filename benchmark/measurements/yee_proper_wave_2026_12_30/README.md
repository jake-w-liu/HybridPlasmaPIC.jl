# Relativistic Yee mode with two moving populations

The [plan](PLAN.md) specifies the unequal orbit counts, shape gains,
two particle masses, continuous and discrete references and acceptance
limits. The independent [Decimal calculation](r785ref.txt) predicts
the electric field at time one to be 0.740639995. Removing the positive
species current changes it by 0.05036. Classical motion changes it by
0.03207 and omitting one derivative changes it by 0.20011.

The 2D solver gave the following weighted errors against continuous
time with mesh and loading held fixed.

| Steps | Error | Order to next resolution |
| ---: | ---: | ---: |
| 4 | 0.01689196 | 1.98678 |
| 8 | 0.00426188 | 1.99667 |
| 16 | 0.00106793 | |

The 3D held-out case covers seam crossings and continuation after raw
and archive restore. Its maximum discrepancy from the four-step discrete
reference was 2.51 × 10⁻¹⁴. The baseline [997 checks](r785proper.txt)
ran with the same Yee solver as the clock revision `140b71ca`.
A [second run](r786strict.txt) with the changes in `8c3f83c4` and
additional checks at the earlier one-species budgets passed all
1,030 assertions. The latter checks require temporal order 1.9 to 2.1
and the discrepancy at step k within 32 k times the nonlinear tolerance.
The results concern a fixed periodic mesh on CPU. They do not measure
continuum spatial convergence, statistical sampling, or a device backend.

Run from this directory with a prepared project containing the tested
HybridPlasmaPIC source. Julia 1.13.6 used one Julia and one BLAS thread.
The Python program writes the decimal table beside itself.

```
python -B proper_reference.py
julia --startup-file=no --threads=1,0 --check-bounds=yes -O1 proper_wave.jl
```
