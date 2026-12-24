# Case 49 — Statistics of the reactions with neutrals

The tests of [`IonizingElectrostaticPIC`](../../docs/IONIZING_ELECTROSTATIC.md) repeat every single
reaction from its random numbers. This case asks whether many reactions together obey the physical
laws. Its references are rate equations, kinematics and conserved sums, which do not use the
simulated model.

All electrons and ions fill a uniform box. Their charge is so small that no field matters. Electrons
have the mass one, and the units are arbitrary.

## Single batches

Each batch has 65,536 electrons of every listed speed. One batch has no error of the time step, so
only the finite number of electrons separates its means from the expected ones.

| Part | What happens | Compared |
| --- | --- | --- |
| `threshold_massive` | Seven beams on neutrals at rest, whose area changes with the energy. The neutrals take no energy. | number of ionizations; none for a beam with exactly the binding energy or less |
| `threshold_finite` | The same on neutrals of mass 3, which leave only 3/4 of the energy for the reaction | same |
| `warm` | Five beams on a warm gas. The slowest three can ionize only because the neutrals move. | number of ionizations, and mean velocity of the neutrals that react |
| `recoil` | Every electron ionizes a neutral of mass 3. | directions of both relative motions of the three products, their independence, and the mean energy of each product |
| `elastic` | One beam on neutrals of mass 4 at rest | number of collisions, and directions in the frame of the centre of mass |

## Evolutions

| Part | What happens | Reference |
| --- | --- | --- |
| `avalanche` | Each electron can ionize four times, and the gas has three neutrals for each. | Rate equations of the electrons on each step of the energy ladder and of the remaining gas. |
| `cooling` | Fast electrons collide with a cold gas of mass 4. | The mean of 1/v grows linearly in time, by the density times the area divided by the mass. |
| `equilibrium` | Electrons and equally many neutrals of mass 4 exchange momentum and energy. | One velocity and one temperature from the conserved sums, and the fourth moment of a Maxwellian. |
| `recombination` | Warm electrons of two weights recombine with ions of a third one. | The density follows 1/(1 + t). |

The law of the cooling is exact. A collision with random direction in the frame of the centre of mass
multiplies the mean of 1/v by 1 + 1/mass, and collisions happen at a rate proportional to v.

The [tests](../test/reaction_statistics.jl) compare the rate equations and the reactions with a warm
gas with a separate Python program.

## What is compared

The limits were fixed before the first run.

| Quantity | Limit |
| --- | ---: |
| Means of a single batch | 4.5 of their standard errors |
| Shares of the electrons on each step of the ladder | 1% of all electrons |
| Remaining gas, mean of 1/v, density, temperature, fourth moment | 1% |
| Common drift at the end | 1% of the thermal speed |
| Ionizations below the threshold, neutrals against new ions, charge, repeated identifiers | exact |

## Results

The case has not run yet.

## Running

The case is `default=false` and runs its parts side by side on all threads of Julia.

```bash
julia --threads=4 --project=validation validation/49_reaction_statistics/run.jl
```

The runner writes the checks to `49_reaction_statistics.csv`.
