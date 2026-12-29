# Energy, exposure and opening clocks in the toroidal models

The reference is `2d567c74` with the regression tests added. The four
candidate changes were isolated together before committing them as
`7abab800`, `65bd0868`, `02c8e642` and `dd66efb3`. The Julia tests used
bounds checking and one thread. Serial and MS-MPI runs used Julia
1.13.6. Physical CUDA runs used the RTX PRO 4000 Blackwell outside MPI.

## Serial and distributed controls

The [original serial run](r754old.txt) had 759 passes, 46 failures and
one error. Four unit masses at axial speed 2⁻⁵³⁷ contribute 2⁻¹⁰⁷³,
although one marker's energy rounds to zero in binary64. At the
opposite extreme a finite speed of 2⁵¹³ caused a conversion error.
The revised summation retains short binary terms outside the useful
exponent range of a Float64 pair. The [four-rank run](r748solid.txt)
passed 139 checks on each rank, including the split tiny population
before and after a step.

Moving equal and opposite amounts between work entries can imply a
negative initial field or kinetic energy while leaving the signed
total intact. The hybrid check subtracts the ion work and the kinetic
time defect. The electrostatic check subtracts the electric change.
Both require a result between zero and the initial total.

For the RF source, a sum of three positive binary durations cannot
generally equal a power of two minus the smallest tick. A separate
edit adds a full spacing at an opening that can only have accumulated
three quarters of that spacing in rounding error. The tests include
both scheduled and unscheduled exposure. These are necessary checks.
They do not recover arbitrary histories. [Independent arithmetic](checks.py)
enumerated 36,774 cases at reduced precision and retained all 8,000
sampled positive histories at 24 or 53 bits
([output](checks.txt)).

Run `test/runtests.jl` with `electrons/annulus_rf_heating.jl`,
`models/toroidal_solid_electrostatic.jl`,
`models/toroidal_solid_electrostatic_restart.jl` and
`models/toroidal_solid_hybrid_pic.jl`. An [initial candidate](r745new.txt)
had a failure and an error because the test reinstated the saved
work objects as live storage. Independent copies in both test
fixtures kept the alias checks intact. The [retest](r754new.txt)
passed all 810 assertions.

## Resident solid torus

Changing the opening time after publication bypassed the old
clock check during capture, a zero interval and the next positive
step. A fourth assertion checks that the original state survives.
The fixed-step replay now checks that opening on each path.

| CUDA.jl | Original device/cuda_models.jl | With opening check |
| --- | --- | --- |
| 6.4.1 | [182 passed, 4 failed](r747old641.txt) | [186 passed](r747new641.txt) |
| 6.6.0 | [182 passed, 4 failed](r747old6.txt) | [186 passed](r747new6.txt) |

These results address clock and work consistency on one host. Long
trajectories, accuracy at boundary contacts and scaling need separate
measurements.
