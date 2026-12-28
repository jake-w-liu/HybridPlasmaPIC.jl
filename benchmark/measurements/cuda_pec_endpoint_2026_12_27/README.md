# Conducting-plate endpoints on CUDA

## Discriminating examples

The [earlier midpoint run](before.txt) stored a zero rounded velocity
defect while the magnetic rotation missed the represented force by
1/8. In separate rows a transverse Ampère change of 1/16 and a Faraday
change of 1/8 disappeared. The [longitudinal run](small-before.txt)
lost 1/8 and refused a solvable second trial when the first scaled
residual overflowed. A contact at a strictly positive gap also rounded
to time zero.

A leg with endpoints one spacing on either side of 1.5 spends half
the time in each cell. Dividing the two coordinates by 0.75 before
splitting assigned one third to one cell. Another [incident-particle test](incident-before.txt)
gave classical incoming normal momenta of +1/2 for both cases, while
the equations on the incoming leg give +1/4 and −1/2. A force that
cancels over the complete bounce need not cancel before reflection.

The device now splits with physical distances, checks the incoming
leg and bounds endpoint defects with directed rounding. It preserves
the rounded solver report and existing schemas. The bounds apply to
represented coefficients and geometry. They cannot reconstruct an
arbitrary-precision relativistic orbit.

## Results

The [256-bit reference](reference.jl) checks 32 variable-duration cases
on both plates with two charge signs, both velocity laws and cell width
0.75. Maximum absolute differences for wall impulse, current, Lorentz
and Maxwell rows were below 9.69 × 10⁻¹⁷, 2.36 × 10⁻¹⁶, 1.63 × 10⁻¹⁴
and 7.76 × 10⁻¹⁴ on both releases.

| Checks per release | Count |
| --- | ---: |
| Boris, midpoint and origin tests | 1,345 |
| Ordinary raw and archived capacitor histories | 384 |
| Capacitor error at step 30 | 66 |
| Capacitor and wave refinement | 4,607 |
| Fifteen inconsistent files and destination rollback | 31 |
| High-precision reference | 608 |
| Total | 7,041 |

The [6.4.1](final641.txt) and [6.6.0](final6.txt) independent runs
used the proposed PEC changes at `fa78ac16`. The same five files
applied at `683c2dfb` passed the recheck on [6.4.1](pec69final641.txt)
and [6.6.0](pec69final6.txt). The [6.4.1 reference](pec69reference641.txt)
and [6.6.0 reference](pec69reference6.txt) ran separately.
The regular device test harness also passed the same 1,345 assertions
on [6.4.1](pec69suite641.txt) and [6.6.0](pec69suite6.txt).
The 48 compatible files hold steps 0–2 in each of schemas 1–8.
Earlier trajectories whose latest interval disagrees with the corrected
endpoints require recomputation.

For 256 cells and 256 markers per cell per species, CUDA.jl 6.4.1
used 24 device bytes per step throughout. The medians of 27 steps
after three warmups were 4.66 and 9.49 ms for classical and relativistic
motion [before](hist-before.txt), 6.02 and 10.65 ms in the first
[corrected run](final641.txt) and 10.64 and 10.54 ms in the [repeat](pec69final641.txt).
The shared GPU, concurrent compilation and different process loads
limit comparisons. The measurements give no evidence of a speedup.

## Reproduction

Run from the repository root on a CUDA device outside MPI. Use
Julia 1.13.5, one Julia thread, one OpenBLAS thread, and a fresh process
for each script. Set `D` to the directory containing this file and
`DIR` to a new scratch directory. Keep the same scripts for both builds.
Run the four writers on the earlier package. Use CUDA.jl 6.6.0 for
the three failure controls and 6.4.1 for ordinary histories.

```text
julia --startup-file=no -t1 D/probe.jl write DIR
julia --startup-file=no -t1 D/small.jl write DIR
julia --startup-file=no -t1 D/incident.jl write DIR
julia --startup-file=no -t1 D/history.jl write DIR
```

With the package containing the fix, run both readers on each release.

```text
julia --startup-file=no -t1 D/verify.jl read DIR
julia --startup-file=no -t1 D/reference.jl
```
