# Three-axis marker noise in live annular electron heating

The [study](../../raycon_angular_noise.jl) follows the
[fixed controls](contract.md) for P38 and M063. Each of the 30 cells
retains its total ion weight. The markers move independently from
the cell centre by up to one eighth of a cell in each coordinate at
loading. Four intervals then advance the particles, fields and pressure
with a new ray trace at each opening. The absorbed fraction counts both
the annular deposit and the part absorbed outside the mesh. The
remaining launch energy is accounted for separately.

## Independent checks

The density prediction uses the quiet marker weights. It reconstructs
the flux surface by scalar root finding in SI units, differentiates the
Solovev flux with respect to distance along each ray from the magnetic
axis and includes the half widths at radial boundaries. The toroidal
average cancels the dependence on the initial toroidal offsets. At each
cell the remaining linear interpolation gives a bilinear polynomial
in the independent uniform radial and poloidal offsets X and Y on
[−1, 1]. For P markers per cell, the variance of the normalized opening
density is the sum of (b²+c²)/3 + d²/9 over cells, divided by P, where
b, c and d multiply X, Y and XY in the single-marker polynomial.

At the predicted density the [SI reference](../../raycon_absorption_reference.jl)
integrates 16,384 RK4 steps at constant opening pressure. The local slope
of absorbed fraction with normalized density is 0.397985. Multiplying
the predicted density RMS by the magnitude of this slope gives a linear
estimate for the opening absorption RMS.

## Results

Each RMS below measures deviation from the quiet run over 24 draws.
Parentheses give a standard error estimated from the sample variance of
the squared deviations and linear propagation through the square root.

| P | Predicted density RMS | Density RMS | Predicted first share RMS | First share RMS | Four-step share RMS |
|---|---:|---:|---:|---:|---:|
| 1 | 0.022383 | 0.027081 (0.002242) | 0.008908 | 0.010718 (0.000864) | 0.010720 (0.000864) |
| 4 | 0.011191 | 0.011491 (0.001522) | 0.004454 | 0.004563 (0.000598) | 0.004564 (0.000598) |
| 16 | 0.005596 | 0.004238 (0.000434) | 0.002227 | 0.001685 (0.000172) | 0.001685 (0.000172) |

The endpoint orders were 0.6690, 0.6673 and 0.6673. The high sample RMS
at P = 1 and low sample RMS at P = 16 steepen the observed slopes.
The analytical opening density scales as P^−0.5. These finite ensembles
do not establish a higher asymptotic order. All three wrong predictions
in the contract missed the density tolerance in all 72 draws. The
largest relative density error was 1.42e−13 or less. The first absorbed
fraction agreed with the independent calculation within 6.8e−11 absolute.
All four steps in each run closed the energy accounts and passed the
charge test. The cumulative share is a prediction from the coupled run.
The independent SI check covers its first interval only.

## Finite-sample context

After the coupled experiment a [separate calculation](sampling.jl)
sampled the analytical loading polynomial directly, using 2,048 new
replicates with the same number of draws at each endpoint. The
[median order](sampling.txt) was 0.4992 with empirical 2.5th and
97.5th percentiles 0.3475 and 0.6405. Only 18 replicates reached the
observed 0.6690 before rounding. Thus the reported density slope
is unusually steep for this sample size. The original seeds, test
limits and results remain unchanged. This extra calculation describes
sampling variation in the initial density alone. It reuses the
coupled experiment to obtain its loading geometry and does not
advance additional plasma realizations. Run `sampling.jl` with the
flags below to repeat both parts.

## Reproduction

From the package root with dependencies instantiated and BLAS set to one
thread, run

```sh
julia --startup-file=no --threads=1,0 --gcthreads=1 --compiled-modules=existing -O1 --heap-size-hint=1300M --check-bounds=yes --project=. benchmark/raycon_angular_noise.jl
```

[Serial CPU output](noise.txt) records the seed of each draw, elapsed
times, allocated bytes and peak process memory (1,314,869,248 bytes
including compilation). The run used Julia 1.13.5 on Windows x86-64
with FFTW 1.10.0, SpectralOperators 0.1.10, MPI 0.20.29,
PencilArrays 0.19.13 and PencilFFTs 0.15.4 in a private environment
pointing to the package at bd6ae3e4 with the Raycon input checks.
The timings include diagnostics. This is a small numerical study at
fixed mesh, timestep, ray controls and pressure initialization.
Production scale, long-time evolution, wall interaction, mode conversion,
distributed execution and comparison with experimental data remain open.

## Repeated coupled runs

[A second run](r596noise.txt) and [a third with the receiver checks](r599bsample.txt)
gave identical per-seed densities, absorbed shares and independent
predictions. They used Julia 1.13.5 with one compute and one BLAS
thread and included compilation. The last run also reproduced the
recorded 2,048-ensemble summary. These are repeats of the same draws.
The uncertainty estimates still use 24 independent draws per level.

From this directory run `python -B verify.py`. The [independent
calculation](verify.py) reads all three tables and recomputes the
RMS, uncertainty and convergence orders for the three observables.
[The recomputed maxima](summary.txt) were 1.4111e−13 relative for the
density and 6.79491e−11 absolute for the first absorbed fraction.
