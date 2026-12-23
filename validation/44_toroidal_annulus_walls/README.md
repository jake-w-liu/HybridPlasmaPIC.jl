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

| Wave | n | Section | Nodes in r, θ and ϕ | Markers in a cell |
| --- | ---: | --- | --- | --- |
| Ring | 0 | circle | 13×19×3, 17×25×3, 25×37×3, 33×49×3 | 2×2×1 |
| Circle | 1 | circle | 13×19×13, 17×25×17, 25×37×25 | 2×2×2 |
| Shaped | 1 | elongation 1.5, radial shift 0.1, triangularity 0.2 | as for the circle | 2×2×2 |

A run ends after four inverse gyrofrequencies. The number of steps grows with the square of the number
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

The limits were fixed before the first run of this package. A linear program with the same differences
and markers had given the errors 3.2% and 2.9% for the ring on 33×49 nodes and 8.2% and 4.1% for the
shaped section on 25×37 nodes. The number of ions limits the means of the gas to about 0.3%.

## Results

The case has not finished a run yet.

## Running

The case is `default=false` and uses all threads of Julia, one for each run.

```bash
julia --threads=4 --project=validation validation/44_toroidal_annulus_walls/run.jl
```

The runner writes the checks to `44_toroidal_annulus_walls.csv`, and the errors and the time of each run
to `44_toroidal_annulus_walls_runs.csv`.
