# Nonlinear Harris sheet against a separate RK4 integration

This control compares the particle trajectories, magnetic field and X/O flux
with an independently integrated solution of the same spatially discretized
equations. It uses two realizations at a small fixed mesh and a short time.
The full Case 32 histories have a larger mesh, more particles and ten times
the duration. Their thresholds and the verification of the other terms in
Ohm's law remain separate.

## Reproduce

Use Julia 1.13 or later, Python 3.12 or later and the NumPy version in
`requirements.in`. From the repository root, run the following commands.

```sh
julia --project=validation -e "import Pkg; Pkg.instantiate()"
python -m pip install -r validation/32_magnetic_reconnection/independent_nonlinear/requirements.in
python -B validation/32_magnetic_reconnection/independent_nonlinear/test_reference.py
python validation/32_magnetic_reconnection/independent_nonlinear/compare.py
```

Once the dependencies are installed, both tests run offline. The comparison
accepts `--julia PATH`, `--project DIR` and `--artifact-dir DIR`. The Julia
environment must load the checkout containing these scripts. The default
output directory is `artifacts` beside this file. A failed check, incomplete
trajectory or missing X/O pair gives a nonzero exit status.

| Output | Content |
|---|---|
| `checks.csv` | Each limit, measured value and pass status |
| `convergence.csv` | Error against fine RK4, difference between RK4 runs and observed order |
| `flux.csv` | Initial flux and each solver's closing flux |

## What is shared

The periodic square has side 12.8, with 16×32 cells and 4,096 PCS markers.
The lower and upper sheets lie at one and three quarters of the box. Their
width is 0.5, the background density is 0.2, both temperatures are 0.25,
the reversing field amplitude is 1 and the seed flux amplitude is 0.1.
Only hyperresistivity is active, with `η_H = 0.001`.

For each seed, `generate.jl` checks bitwise equality of the initial samples
across four refinements and runs the package to time 1.6 using 40, 80,
160 and 320 particle steps. Eight magnetic substeps per particle step
keep the refinement ratio fixed for both integrators. The script passes
temporary little-endian Float64 snapshots to `compare.py`. Each snapshot
contains marker x, y, three velocities and weight, then the three magnetic
and three electric components and density in x-fastest order.

The NumPy calculation starts from the initial marker coordinates, velocities,
weights and B. It uses the initial density and E only for comparison. Every
RK4 stage deposits cubic B-spline moments, computes the fields by Fourier
differentiation, gathers the ion force and advances all the variables together.
The equations in these units are

```text
J = curl B
F = (J/n − u_i) × B − grad(0.25 n)/n
E = F − η_H laplacian(J)
dB/dt = −curl E
dv/dt = gather(F) + v × gather(B)
dx/dt = v_xy
```

The Laplacian retains both Nyquist planes. Each first derivative vanishes
on its own Nyquist plane. Both solutions use the same independent flux
diagnostic. It recovers the Fourier potential from the in-plane field,
excludes the Nyquist planes, then uses a direct trigonometric sum to locate
the lower valley. Newton iteration refines its maximum and minimum to
stationary points of the potential. The X point must be a saddle and the
O point a minimum. This calculation tests the field evolution. It leaves
the package's interpolated flux diagnostic to its existing separate tests.

## Limits and controls

RK4 takes 1,280 and 2,560 steps. Both grids hit the final time and every
required velocity time `1.6 − dt/2` exactly in step counts. Errors are RMS
over components and particles or cells, using the shortest periodic
displacement for position. Flux errors are absolute.

* Initial density and E must agree within `1e-12` in maximum norm. Reversing
  the sign of the hyperresistive term must produce an error of at least
  `1e-8`, four decades above that roundoff allowance.
* For each observable, both final step halvings must show order
  `log2(error_coarse/error_fine)` between 1.75 and 2.25. The target is
  second order in the coupled leapfrog step.
* The RK4 refinement difference must be at most 1% of the finest Julia
  error for every observable. The finest flux error must be at most 1% of
  the absolute RK4 flux change.
* Comparing the finest marker velocities at the wrong integer time must
  increase the RMS error at least tenfold.

The small analytic tests cover the periodic spline, a force-free decaying
mode, a Nyquist contribution to diffusion, a shifted analytic X/O pair,
invalid input and mismatched time grids.

## Measured results

Seed 1 was used in exploratory runs. Seed 2 was first run after setting
the limits above. Julia 1.13.5, Python 3.12.10 and NumPy 2.5.2 passed
all 34 comparisons and the four analytic and input test groups.
The opening flux was 0.199999930975 in both runs.

| Seed | Fine RK4 flux | Finest Julia flux | Absolute error | Final order of flux |
|---|---:|---:|---:|---:|
| 1 | 0.208271291906 | 0.208270524143 | 7.68e−7 | 2.0013 |
| 2 | 0.182459507768 | 0.182459635264 | 1.27e−7 | 2.0027 |

The final orders of position, velocity and B ranged from 1.9994 to
2.0031. The flux changes had opposite signs across the two realizations.
The close agreement for each seed supports the time integration on this
mesh. The direction and distribution of nonlinear flux changes across
realizations remain open.
