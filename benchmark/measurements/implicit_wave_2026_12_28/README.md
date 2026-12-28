# Independent implicit electromagnetic wave checks

P18 and M034, Julia 1.13.5 on Windows, one Julia and BLAS thread.
The initial study used the CPU sources at `1ab4298d` and the device
sources with the overflow repair in `cd448120`. Later repeats also
include the exact work policy from `0dcc425c`. No device tests ran
under MPI.

## Charged periodic waves

Run [implicit_periodic_wave.jl](../../implicit_periodic_wave.jl) with
`julia --startup-file=no --threads=1 --project=.`. A layer of electrons
lies on nodes or half cells. Its magnetic force vanishes in the circularly
polarized wave. Its transverse current changes the fields. The response
is the weighted mean of the squared interpolation factors because both
gather and scatter act on the layer. An independent oscillator evolves
the mode with that response and the grid's wave number.

Use 2, 4 and 8 midpoint steps for the time study. For the mesh study
fix four steps and remove spatial dispersion and smoothing from the
reference. The grids have 9, 17 and 33 nodes for the spectral method
and 16, 32 and 64 for Yee. The [1,917 checks](periodic-benchmark.txt)
gave time orders 1.960–1.994 and mesh orders 1.956–2.028. Holding both
discretizations fixed and sampling layer translations gave RMS
exponent 0.52248 for both methods. The common exponent comes from
reusing the same translation samples.

In [cuda_implicit_wave.jl](../../cuda_implicit_wave.jl), hold the clock
at 16 steps and use 16, 32 and 64 cells. In both polarizations the
observed mesh orders for electric and magnetic fields and transverse
velocity were 1.9475–2.0557. This separate check supplements the
existing temporal and joint refinements. Run [device.jl](device.jl)
from the checkout root with a CUDA project, `--threads=1,0 -O1
--check-bounds=yes`. The program also runs loading, proper momentum
and plate refinements. The initial [6.4.1](device-science641.txt) and
[6.6.0](device-science.txt) runs passed 11,207 checks each on the RTX
PRO 4000 Blackwell. Repeating the study at `93308e46` with
the added mesh benchmark passed the same 11,207 checks on
[6.4.1](w100641.txt) and [6.6.0](w1006.txt).

## Nonuniform conducting plates

Run [implicit_pec_wave.jl](../../implicit_pec_wave.jl) with the same CPU
command. A symmetric electron sheet stays centered while its transverse
velocity and both fields evolve. The independent reference uses the
measured cell and dual widths, integrated triangular cloud and a dense
Maxwell response. Changing the sign of the current, omitting the current
or replacing the metric changed the solution by at least 0.1108.

The [first test set in the log](wave.txt) passed 2,464 checks. In the
four time studies the electric, magnetic and velocity orders were
1.9895–1.9988 against the interval 1.8–2.2. At four steps on 16, 32
and 64 cells a separate continuum series gave spatial orders of
2.0027–2.0218 against 1.75–2.25. The sampled velocity RMS exponent was
0.546 at 16, 64 and 256 draws. The log includes restart and resource
measurements for these probes.

## Longitudinal work at the seam

The final [projection experiment](../../implicit_em_projection.jl)
supersedes the shorter second test set in the plate log. Use the CPU
command above. A charge traverses multiple cells and the periodic seam.
A dense odd-grid Gauss solve with independent scalar bisection fixes the
endpoint. The direct scatter performs particle work. The projected
current closes continuity and performs field work. These two currents
can differ at a converged nonlinear solution.

[All 1,059 checks](projection.txt) passed. At Float64 tolerance
10⁻¹² the measured signed projection work remained −0.0455523549114
with other terms about 4.53 × 10⁻¹³. Tightening the solve cannot
remove that difference for this discretization. These are serial and
one-device studies. They do not establish multi-device ownership or
distributed restart equivalence.
