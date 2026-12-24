# Case 47 — Collisional relaxation of protons, He++ and electrons

A uniform plasma of the [collisional hybrid](../../docs/COLLISIONAL_HYBRID.md) starts away from
equilibrium. Collisions between the ions, the friction of the electrons and the
[exchange of heat](../../docs/ELECTRON_ION_THERMAL_EXCHANGE.md) with them bring it to one temperature
and one velocity. The case checks how fast this happens and that no energy or momentum is lost.

## Setup

The density of the electrons, the magnetic field and the mass of a proton are one. The field lies
along x, so the drifts feel no magnetic force.

| Quantity | Heat | Drift |
| --- | --- | --- |
| Densities of protons and He++ | 0.8 and 0.1 | same |
| Temperatures of protons, He++ and electrons | 0.3, 1.2, 0.6 | 0.3, 0.6, 0.2 |
| Drifts of protons and He++ along the field | none | −0.2 and 0.6 |
| Collisions between ions | Coulomb logarithm 10, `ε₀ = √10` | none |
| Collisions with electrons | the same logarithm, electron mass 1/25 | Coulomb resistivity `0.005/T_e^1.5` |
| Cells and markers | 32 cells of one ion inertial length, 2048 protons and 256 He++ in each | same |
| Time step and end | 0.05 and 40 | same |

Two further runs of the first plasma use another seed and twice the markers. Both plasmas are
repeated with half of the step.

## Reference

`reference.jl` does not use the simulated model.

- Without drifts the ions keep isotropic velocity distributions. The reference solves their Landau
  equation on 400 speeds. This matters here: the fourth moment of He++ rises 16% above that of a
  Maxwellian, and an estimate with Maxwellian distributions misses its temperature by up to 7%.
- With collisions between ions and electrons only, the mean velocities and temperatures obey five
  ordinary differential equations. The friction depends on the changing electron temperature.

The [tests](../test/collisional_relaxation.jl) compare both solutions with separate Python programs and
the first rates with the formula of Spitzer.

## What is compared

The limits were fixed before the first run and hold at all ten output times.

| Quantity | Limit |
| --- | ---: |
| Temperatures of protons, He++ and electrons | 2% |
| Fourth moment of the ion velocities, relative to the square of the second | 2% |
| Drifts, relative to their first difference | 1% |
| Change of the total energy | 1% |
| Change of the total momentum, relative to the thermal momentum of the protons | 0.1% |

A reference with 20% more collisions must break these limits, which shows that they can detect a
wrong rate.

## Results

The case has not finished a run yet.

## Running

The case is `default=false` and runs its six plasmas side by side on all threads of Julia.

```bash
julia --threads=4 --project=validation validation/47_collisional_relaxation/run.jl
```

The runner writes the checks to `47_collisional_relaxation.csv` and the history of each run with its
reference to `47_collisional_relaxation_<run>.csv`.
