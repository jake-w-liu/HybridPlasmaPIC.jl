# Case 44 — Waves and a rotating gas between the walls of a toroidal annulus

This case compares [`ToroidalAnnulusHybridPIC`](../../docs/TOROIDAL_ANNULUS_HYBRID.md) with two
solutions that use nothing of the simulated model. Small waves of a cold plasma test the conducting
walls, the curved metric and the Hall term. A gas without fields between two diffuse walls that turn
together tests the flight of the ions and their contacts with the walls.

## Waves

Ion charge, ion mass and density are one. The field is `16/R` along the torus, so it is one on the
axis. The walls lie at the minor radii 4 and 8 around the major radius 16. The electrons have no
pressure. At the start the ions move with the amplitude 1e-4 times

```text
sin(π(r - 4)/4) cos(nϕ) × (cos θ, sin θ, sin θ)    along R, along the torus and along Z.
```

| Wave | n | Section | Markers in a cell |
| --- | ---: | --- | --- |
| Ring | 0 | circle | 2×2×1 |
| Circle | 1 | circle | 2×2×2 |
| Shaped | 1 | elongation 1.5, radial shift 0.1, triangularity 0.2 | 2×2×2 |

The meshes have 13×19×13, 17×25×17, 25×37×25 and 33×49×33 nodes in r, θ and ϕ. A run ends
after four inverse gyrofrequencies. The number of steps grows with the square of the number
of radial cells, from 90 to 640. Two more runs on the second mesh double the number of steps, and the
number of markers in both directions of the section.

`reference.jl` solves the linear equations

```text
du/dt = E + u × B0,    E = -(u - ∇×b) × B0,    db/dt = -∇×E
```

with polynomials in r, Fourier modes in θ and the exponential of their matrix in time. The tangential
electric field vanishes on the walls. A separate Python program with the same method gave the same
values, which `validation/test/toroidal_annulus_walls.jl` checks.

The error of the velocity is that of all markers in the directions of R and Z, relative to the
reference. Nothing accelerates the ions along the torus. The error of the field is that of all
three components at all nodes.

## Gas

The walls lie at the minor radii 0.5 and 1 around the major radius 3, with the shaped section. Both have
the temperature 1 and turn with the angular velocity 0.5. The 17,280 ions start at rest with twice this
temperature and a uniform density. After 80 steps of 0.25 the case takes the means of 240 steps. Then
the density is proportional to `exp(R²/8)`, the mean velocity is `R/2` along the torus and the
temperature is 1, in each of six ranges of R.

## What is compared

| Quantity | Limit |
| --- | ---: |
| Velocity and field of the ring on its finest mesh | 4% |
| Velocity and field of the circle on its finest mesh | 6.5% |
| Velocity and field of the shaped section on its finest mesh | 10% and 6.5% |
| Order of these errors between the two finest meshes, against 2 | 0.5 |
| Change of an error with twice the number of steps | 0.002 |
| Change of an error with four times the number of markers | 0.02 |
| Change of the total energy, relative to the energy of the wave | 1% |
| Change of the reference between 15×23 and 18×29 nodes | 0.5% |
| Share of the ions, mean velocity and temperature of the gas in each range | 2% |
| Magnetic field, electric field and electron pressure of the gas | 0 |

The limits were fixed before the first run of this package. The number of ions limits the means of
the gas to about 0.3%.

## Results

All 49 checks passed at `02a7ddb0` with the original limits.
The [ring](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51922297030/job/160532198574),
[circle](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51922297030/job/160532198351)
and [shaped section](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51922297030/job/160532198514)
each passed ten checks. The runner at `fed3bb58` used the same solver
and validation checkout as the [19 gas checks](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51887640432/job/160433856486).
All four artifacts contain identical Julia 1.13.5 manifests. The
[49 distinct metrics](run_02a7ddb0/checks.tsv) and [19 timed runs](run_02a7ddb0/runs.tsv)
retain the original values, in the order ring, circle, shaped and gas.
Only the separators and repeated headers changed. The gas row has
`NaN` in the three wave columns. Its bin and field errors are in the
checks table.

| Hosted artifact | SHA-256 of the archive reported by GitHub |
| --- | --- |
| [Ring](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51922297030/artifacts/17902658641) | `7ff78f917fc1ab02b7cb354369f3b3bb1c8abf5233254e7381dcbcda48344075` |
| [Circle](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51922297030/artifacts/17903719676) | `3de7dfa4abfec504fc1a6728e164faf9dcf2f0f3b7cbc0217cdbd758f459e232` |
| [Shaped](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51922297030/artifacts/17905702634) | `61e243ad6c67b05dc459bb33afa84217780fecc54fed5bf694e2e9f7aed58163` |
| [Gas](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51887640432/artifacts/17901921345) | `8ecb60d31eb43deb2646d25080d40617e5fb16ffda7bc7d57aa58c660f22aeeb` |

### Earlier runs and changes in cost

The [first run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51406445184) had three nodes along the torus for the
ring and no mesh above 25×37×25 for the other waves. It ran out of memory after eight of its runs.

- The ring was wrong by 98%. The model interpolates the Cartesian components of the velocity and of
  the fields between the nodes. These components turn along the torus, by 120° between two of three
  nodes, even if the wave does not depend on ϕ. A linear program with this interpolation gives the same
  error. With 33 nodes along the torus it gives about 3.7% in velocity.
- The circle and the shaped section had errors of 7.8% and 12.2% in the velocity on 25×37×25 nodes. They
  fell with the order 1.8, so they need one finer mesh.

The [second run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51466205841/job/159048890687)
reported 13 of 19 simulations before cancellation at the 350-minute job limit. On 33×49×33 nodes
the ring had errors of 3.73% in velocity and 3.47% in field. For the circular section with one
period along the torus they were 4.68% and 4.66%. The log has no result for the finest shaped mesh
or the rotating gas.

At `f9df1662` the [ring](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874619039/job/160386961499)
and [circle](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874619039/job/160386961542)
passed ten checks each. The velocity and field errors were 3.73% and 3.47%
for the ring and 4.68% and 4.66% for the circle.
The [shaped section](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874619039/job/160386961450)
passed the other ten wave checks. At the finest resolution the velocity
error was 7.24% against 10% and the field error was 3.60% against 6.5%.
Changing the reference resolution changed the prediction by 0.344%
against 0.5%. The gas has a separate set of nineteen checks. In the
[first separate gas job](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51874619039/job/160386961512)
the last progress report was step 32 at 10,831.9 seconds. The job
reached its 350-minute limit without reporting the checks.

The [gas benchmark](../../benchmark/annulus_gas.jl) runs the original first
four steps and compares every saved value after restore. On [one Zen 5
runner](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875281242/job/160381677721)
the two warm steps took 227.81 and 212.36 seconds at `d8734c36`, then
93.89 and 90.79 seconds at `abc5037f`. All saved values agreed. The outer
wall heat denominator grew from 2,293,972 bits after step one to 6,589,377
after step three. These measurements cover startup and early evolution
only. The [later comparisons](../../docs/TOROIDAL_ANNULUS_HYBRID.md#rotating-wall-cost-and-reproducibility)
measure the contact search, parallel flights and exact energy arithmetic.
The hosted `annulus-gas` group runs the full 320-step accuracy check alone.

The [full gas run at `02a7ddb0`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51887640432/job/160433856486)
passed all 19 checks. Across the six radial bins, the largest relative
errors were 0.688% for the number share, 0.278% for the toroidal speed
and 0.415% for the temperature. The final field was exactly zero.
The 17,280 markers completed 80 settling and 240 sampling steps in
15,492 seconds on Julia 1.13.5. Peak process memory was 7.92 GB.
The first 64 steps averaged 28.0 seconds including compilation. The
last 64 averaged 69.7 seconds. The outer heat denominator reached
488,268,057 bits by step 256.

## Running

The case is `default=false` and uses all threads of Julia, one for each run.

```bash
julia --threads=4 --heap-target-increment=1G --gc-sweep-always-full --project=validation \
    validation/44_toroidal_annulus_walls/run.jl
```

[Case 41](../41_open_hall_shock/README.md#running) explains the two options of the garbage collector.

The runner writes the checks to `44_toroidal_annulus_walls.csv`, and the errors and the time of each run
to `44_toroidal_annulus_walls_runs.csv`.

The hosted `annulus` group runs four jobs with `HPIC_ANNULUS_PART` set to `ring`, `circle`,
`shaped` or `gas`. An unset variable runs the full case. Each wave job runs all six settings and
both reference resolutions. The gas uses the full initial load, marker order, seed and sequence
of steps. The log records elapsed time and peak process memory in bytes as the calculation advances.

Check all four artifacts from the same revision. Each wave must report ten passing checks and
the gas must report nineteen. Across the four files this gives 49 distinct checks and 19 rows
of costs. The [test](../test/toroidal_annulus_walls.jl) compares the joined checks with one
run of a smaller problem.

To repeat a missing part from a previous checkout, run
`julia --project=. benchmark/annulus_case.jl baseline shaped` from the
repository root. Supply a clean checkout of the target revision as
`baseline` and use `ring`, `circle`, `shaped` or `gas` as the last argument.
The script uses that checkout's validation project and writes its resolved
manifest and the case tables under `results/<revision>/<part>`.
