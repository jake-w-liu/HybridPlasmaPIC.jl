# Case 43 — Temperature-gradient instability of a gyrokinetic slab

An ion temperature that varies across the field makes drift waves unstable and lets them carry heat
down the gradient. This case starts [`SlabGyrokineticPIC`](../../docs/SLAB_GYROKINETIC.md) with one
such wave and compares its frequency, growth rate, shape and heat flux with the linear theory.
`reference.jl` solves that theory and uses nothing of the simulated model.

## Setup

Ion charge and mass, guide field, mean ion density and mean ion temperature are one.

| Quantity | Value |
| --- | --- |
| Box | 12 × 12 × 300 ion gyroradii, periodic |
| Ion temperature | `1 + 0.8 cos(2πx/12)`, with a uniform density of guiding centres |
| Electrons | adiabatic with the temperature 4, no response to a potential that depends on x only |
| Wave | one period along y and one along z, amplitude 1e-5 times a potential of norm one |
| Cells | 16 × 8 × 8, and 24 × 12 × 12 |
| Markers | 48 places along x, 32 parallel speeds, 6 magnetic moments, rows of 8 × 8 along y and z |
| Rings | 8 points |
| Time | 30 steps of 6, in which the wave grows by a factor of about 20 |

The rings of hot ions are larger than those of cold ions, so the ion density varies along x although
the density of the guiding centres does not. The slab therefore has a static potential of up to 0.17,
which moves the ions along y. The theory includes it.

A row of markers has at least one marker for each cell along y and z. An undisturbed row then
produces no wave at all, and the amplitude can stay small enough for the linear theory. The offsets
of the rows come from a Kronecker sequence. Rows at equal places would add up their errors.

## The reference

The linear equations give δf for a potential with a complex frequency ω. The field equation then
becomes a matrix for the harmonics along x, and ω is a root of its determinant. The mesh enters
through the transform of the quadratic particle shape. A separate Python program with other
quadratures gave the same roots and fluxes, which `validation/test/temperature_gradient.jl` checks.

| Mesh | ω | Heat flux |
| --- | --- | ---: |
| 16 × 8 × 8 | 0.02853 + 0.01734i | 0.5162 |
| 24 × 12 × 12 | 0.02429 + 0.01886i | 0.5283 |
| none | 0.01988 + 0.01915i | 0.5190 |

The heat flux is twice the mean of the flux along x times `sin(2πx/12)`, for a potential of norm one.
The theory leaves out the aliases of the mesh and takes full rings. With both effects the Python
program moves the growth rate by 0.3% on the coarse mesh.

## What is compared

Seven runs start from the mode of their own mesh. The first has the setting of the table. One has the
finer mesh, and each of the others doubles the number of steps, places, speeds, moments or ring points.

| Quantity | Limit |
| --- | ---: |
| Frequency | 3% |
| Growth rate | 5% |
| Heat flux | 6% |
| Part of the wave that is neither the mode nor its mirror image | 5% |
| Change of the total energy, relative to the energy of the wave at the end | 5% |
| Change of the parallel momentum, relative to `kz` times that energy over the frequency | 5% |
| Change of the number of ions | 0 |
| Roots of the determinant that grow faster than 0.0015 | exactly 2 |
| Order of the mesh error of ω in the theory, on 32 and 64 cells along x, against 2 | 0.5 |

The limits were fixed before the first run of this package. Trials with the Python program and
260,000 to 590,000 markers had missed the frequency by up to 2%, the growth rate by up to 3%, the flux
by up to 5% and the energy by 3%.

## Results

[The hosted run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51371668229/job/158722220023)
at `1f5a02f0` passed all 51 checks. The columns give the differences from the theory of the same mesh,
and the change of the energy.

| Run | Frequency | Growth rate | Heat flux | Other waves | Energy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Basic setting | 0.8% | 2.3% | 0.0% | 3.0% | 3.2% |
| Finer mesh | 1.0% | 0.8% | 2.8% | 2.1% | 1.0% |
| 60 steps | 1.4% | 2.1% | 0.3% | 2.9% | 0.8% |
| 96 places | 0.3% | 0.1% | 1.2% | 1.9% | 0.3% |
| 64 speeds | 0.9% | 0.3% | 1.2% | 1.2% | 0.8% |
| 12 magnetic moments | 0.4% | 0.8% | 0.7% | 0.8% | 0.3% |
| 16 points on a ring | 0.0% | 0.5% | 0.2% | 2.4% | 1.5% |

The parallel momentum changed by at most 0.3% and the number of ions not at all. Two of the checks
concern the theory alone: it has exactly one growing mode and its mirror image, and its ω approaches
the value without a mesh with the order 1.92 on 32 and 64 cells along x. With 24 cells the frequency is
still 22% above that value in the theory and 23% in the simulation, so a study of the frequency itself
needs more cells.

The runs took 64 minutes on four threads and 5.3 GB. The basic one follows 589,824 markers and spent
48 µs on a marker in each step.

## Running

The case is `default=false` and uses all threads of Julia, one for each run.

```bash
julia --threads=4 --project=validation validation/43_slab_temperature_gradient/run.jl
```

The runner writes the checks to `43_slab_temperature_gradient.csv`, the history of each run to
`43_slab_temperature_gradient_<run>.csv` and the time and memory to
`43_slab_temperature_gradient_costs.csv`.
