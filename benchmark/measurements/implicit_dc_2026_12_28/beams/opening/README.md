# Opening velocities in a cancelling axial current

The Float64 restart regression in GitHub run 52437827797 failed on the
second step. The same inputs passed on Windows. A local
[Linux run](before-linux.txt) also failed at the second step, with an
electric residual of 3.23863 × 10⁻¹⁴ against 2.84217 × 10⁻¹⁴. The
opening fields already differed after the first step of length 12.
Rounding a raw field to the nearest Ampère target in the next step
can exceed the entire error allowance.

For a three-node Float64 line with zero opening axial field and raw
current more than 64 times the corrected peak, the solver now tries
the full kick rounded once at the converged gather. It redeposits
at the new velocities, reconstructs the axial field and checks the
direction against the original linear bound. A later high-current
update can resolve a velocity defect larger than one epsilon even
when the raw field row alone is feasible. All trials still pass
through the original residual and work checks. The first-step
velocity bound in the test now applies to all four sign and forcing
combinations.

The two targeted test sets passed 432 checks in [Linux](r383ci.txt)
and [Windows](r383bwin.txt) before the extra assertions. With the
new assertions they passed 436 checks on both
[Linux](r383gate.txt) and [Windows](r383gatewin.txt).
The [three-step sweep](r383bscan.txt) reached 442/496 histories
with no lost completions relative to the [stream correction](../README.md).
All 16 Float64 histories completed. The 54 remaining refusals were
Float32. The [independent solution](r383banalytic.txt) on the last
two steps of the 16 Float64 runs gave maximum relative errors of
2.236 × 10⁻¹⁵ in E, 1.868 × 10⁻⁹ in kinetic change and 1.638 × 10⁻¹⁵
in particle work. The largest local current difference from the
analytic projection of the stored samples reached 2.370 spacings.
See the [reduction](comparison.txt) for the other maxima.

Run from the source root with one BLAS and FFTW thread and a Julia
project pointing at that tree. The solver results used `0183f2fb`
with this nonlinear update. Use Julia 1.13.6 with
`--startup-file=no -O0 --check-bounds=yes --threads=2` for
[rows.jl](rows.jl), which selects the two package test sets. Linux
used Ubuntu under WSL with JULIA_CPU_TARGET set to `haswell,-rdrnd`.
For the sweep and [analytic comparison](../compare64exact.jl) use
Julia 1.13.5 on Windows with `--startup-file=no -O1 --check-bounds=yes
--threads=1,0`. Run [scan.jl](../../finite/velocity/response/correction/scan.jl)
without arguments and the analytic comparison with `revised`. Run
`python -B compare.py` on the saved results. The [JET test](r377jet.txt)
was the separate check of the serial dispatch and rank fixes at
`6b9bc255`, before the numerical change.
