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
| Cells of one ion inertial length | 32 | 32 |
| Protons and He++ markers in a cell | 8192 and 1024 | 2048 and 256 |
| Time step and end | 0.05 and 40 | same |

Two further runs of the first plasma use another seed and twice the markers. Both plasmas are
repeated with half of the step. In a Maxwellian sample of N markers the ratio of the fourth moment has
the relative standard error `sqrt(0.53/N)`, which is 0.4% for the He++ of the first plasma.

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

The [run at `49dd41d7`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51488137821) meets all 44 limits. The table gives the largest errors of
all output times.

| Quantity | First run | Other seed | Half step | Twice the markers | Limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Temperature of the protons | 0.22% | 0.19% | 0.27% | 0.18% | 2% |
| Temperature of He++ | 1.48% | 1.05% | 1.09% | 1.08% | 2% |
| Temperature of the electrons | 0.03% | 0.03% | 0.02% | 0.03% | 2% |
| Fourth moment of the protons | 0.25% | 0.15% | 0.43% | 0.18% | 2% |
| Fourth moment of He++ | 0.83% | 1.78% | 1.07% | 0.67% | 2% |

The energy changes by at most 0.012%, and by 0.003% with half of the step. In the plasma with drifts,
the drifts are within 0.08%, the temperatures within 0.2% and the energy within 0.04%. A reference
with 20% more collisions breaks the limits by factors of 3.1 and 4.0.

### A corrected law

An [earlier run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51483568875) broke the
limits. He++ stayed up to 3.9% too hot, and the fourth moments were off by up to 2.6% for the protons
and 7.8% for He++. Energy, momentum, the electron temperature and all drifts were within their limits.

The cause was the law of the heat exchange. It scaled the ion velocities to the new temperature,
which keeps the shape of their distribution, while collisions with electrons also bring this shape
towards a Maxwellian. A separate C program with the same scaling repeated these errors at four time
steps down to 0.025. With drag and diffusion for each ion they vanished in the noise. The model now
uses [drag and diffusion](../../docs/ELECTRON_ION_THERMAL_EXCHANGE.md#publication-and-rejection).

The plasma without drifts now has four times as many markers, because the sampling error of the
fourth moment of He++ was 0.8%, close to the limit. The limits are unchanged.

## Running

The case is `default=false` and runs its six plasmas side by side on all threads of Julia.

```bash
julia --threads=4 --project=validation validation/47_collisional_relaxation/run.jl
```

The runner writes the checks to `47_collisional_relaxation.csv` and the history of each run with its
reference to `47_collisional_relaxation_<run>.csv`.
