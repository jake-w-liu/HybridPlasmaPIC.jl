# Two magnetized, moving species on the device and CPU pencils

The [reference](wavecommon.jl) represents the transverse plane by a
complex number. Both species have unit mass and density 1/2, with
opposite charges ±1. The particles start a quarter cell off the axial
nodes. Each plane translates together, preserving transverse uniformity.
Take the fundamental mode on five axial cells, guide field B₀ = 0.75,
light speed c = 1.5 and amplitude 1/16. Let G be the sum of the analytic
shape weights times exp(ikjΔx) at the offset. Deposition gives the
conjugate factor. With y = (ck)² + B₀² + |G|² the two frequencies obey

    ω² = (y ± sqrt(y² − 4(ck B₀)²)) / 2.

The amplitude ratios are i k / ω for the transverse magnetic field and
i q G / (ω − q B₀) for each species velocity. The perpendicular velocity
and gathered wave magnetic field are collinear, so their axial force
vanishes. The phase advances by 2 atan(ωh/2) per midpoint step.
This predicts positions modulo the box, velocities, E, B, raw and
projected midpoint currents and zero net charge without calling the
production shape, dynamics or transform code.

The three outer durations are 1/4, 3/8 and 3/16 with two substeps for
CIC and three for TSC and PCS. Both precisions and both roots run on
each backend. At the third step the saved continuation must match every
checked field, particle, clock and report value exactly. The independent
energy includes the guide field. Work is checked separately.

* The [GPU driver](integrated.jl) ran outside MPI on an RTX PRO 4000
  Blackwell in Julia 1.13.5. The 1D through 3D measurements use
  [CUDA.jl 6.4.1](r552wave641.txt) and [6.6.0](r552wave6.txt) with
  scalar indexing disabled. Each passed 396 wave assertions in 36 cases
  plus 6,461 registered assertions. The largest pointwise errors were
  2.39e-5 in Float32 and 1.07e-14 in Float64. This build used the
  device changes through 0e16e53c before the formatting pass.
* The [CPU pencils](wavempi.jl) ran in 3D on one host with both process
  grid orientations. The [two](r558r2.txt), [four](r558r4.txt) and
  [eight](r558r8.txt) rank runs passed 168 wave assertions per rank plus
  28,904 registered assertions in aggregate. They used the [corrected endpoint
  check](../pencils/README.md). The [two](r553r2.txt) and
  [four](r553r4.txt) rank development controls predate the sum
  remainder correction. The rotating modes alone did not distinguish
  those two checks.

The eight-rank development control completed the wave tests but its
registered pulse fixture gave an empty partition on the second FFT
transpose. With 2 × 4 ranks the three-point y axis could only supply
three slices. The fixture now tiles the original three-point period
three times in y at the same spacing. This retains the wavelength,
amplitude, derivative, pass and fail steps and tolerances. The eight-rank
run above used the corrected fixture and the endpoint sum remainder.

From the root, run Julia 1.13.5 with `--startup-file=no --threads=1,0`
and the matching environment. Pass the absolute path of `integrated.jl`
directly to Julia for each GPU version. Separately launch `wavempi.jl`
under MS-MPI with the pencil dependencies and without CUDA. Use the
same rank count for `test/mpi/pencil_implicit_empic.jl` with the MPI
test harness. [verify.py](verify.py) checks the precision, shapes,
signs, dimensions, limits and rank counts in the saved logs and produces
[these maxima](summary.txt). This is a finite-mode check on one machine.
It does not measure distributed GPU execution or mesh convergence.
