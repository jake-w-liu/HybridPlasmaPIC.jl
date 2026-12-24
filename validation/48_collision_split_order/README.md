# Case 48 — Order in the time step with Coulomb collisions

The models with Coulomb collisions alternate between moving the particles in their fields and
scattering them. This case measures how fast the mean result approaches the exact one when the time
step falls. A split that is written symmetrically is not automatically of second order, so the order
of each model is measured here.

## Waves with friction

Two cold species of opposite motion form a wave with one period in a box of four cells. Collisions
between them act as friction. All particles start in the middle of the cells and barely move, and
every pair is slower than `u_floor = 1`, so all pairs collide at the same rate. The mean over the
random numbers then obeys linear equations, although the simulation uses the full nonlinear models.

| Quantity | Electrostatic | Electromagnetic and coupled | Hybrid |
| --- | --- | --- | --- |
| Model | `CollisionalElectrostaticPIC` | `CollisionalEMPICStepper` with `:integer_endpoint` and `:full_time_endpoint` | `CollisionalHybridStepper` |
| Charges and masses | −1, 1 and 1, 4 | same | 1, 2 and 1, 4 |
| Wave | along x | helical, across x | helical, across x and a field of 1 along x |
| Wave number | 0.5 | 0.5 | 1 |
| Decay rate of the relative velocity | 0.5 | 0.5 | 0.5 |
| Observed field at times 1 to 8 | E | E | B |

Each run has 65,536 particles of each species in a cell and is repeated with 16 seeds.

| Run | Split | Angle law | Steps | Expected order |
| --- | --- | --- | --- | ---: |
| `one_sided` | collisions after the fields | `:exact_mean` | 1/2, 1/4, 1/8 | 1 |
| `two_sided` | half of the collisions on each side | `:exact_mean` | 1, 1/2, 1/4 | 2 |
| `unequal` | the same | `:exact_mean` | 1/2 and 1/4, times 4/3 and 2/3 in turn | 2 |
| `takizuka_abe` | the same | `:takizuka_abe` | 1/2, 1/4, 1/8 | 1 |

The law of Takizuka and Abe has a mean deflection with an error of second order in each step, so no
split can make it better than first order. The coupled model has no run with this law: the errors of
its method of Heun would hide the first order at these steps.

### Reference

`reference.jl` gives the exact mean of the waves on the same four cells, as an exponential of a small
matrix. It does not use the simulated models. The [tests](../test/collision_split_order.jl) compare it
with a separate Python program that integrates the equations of motion of every cell. They also run
all models without collisions, where one particle in a cell is enough and no noise hides the order.

### Error of the mean

The noise of the 16 seeds would add to a plain difference. The case therefore multiplies the
deviations of different seeds only, whose noise is independent. This estimate of the squared error
has the right mean. The jackknife over the seeds gives its uncertainty.

## Angle laws at a real collision rate

In a warm plasma the rate falls with the cube of the relative velocity, and each particle meets one
random partner in a step. Hot He++ in eight times as many cooler protons then relaxes with an error
that falls more slowly than the first power of the step, with both angle laws. The second part
compares the laws there, for the temperature of He++ at time 8 and steps of 1.6 to 0.2. The reference
is the Landau equation of [case 47](../47_collisional_relaxation/README.md). No order is claimed for
this plasma.

## What is compared

The limits were fixed before the first run.

| Quantity | Limit |
| --- | ---: |
| Order between the two smallest steps, expected 1 | ±0.35 |
| Order between the two smallest steps, expected 2 | ±0.3 |
| Standard error of each order | 0.1 |
| Error of the runs of second order at a step of 1/4 | 1.5%, coupled model 5% |
| He++ temperature: error with `:exact_mean` relative to that with `:takizuka_abe` | 0.8 at each step |
| He++ temperature: error with `:exact_mean` at a step of 0.2 | 2% |

## Results

The case has not run yet.

## Running

The case is `default=false` and runs on all threads of Julia.

```bash
julia --threads=4 --project=validation validation/48_collision_split_order/run.jl
```

The runner writes the checks to `48_collision_split_order.csv` and the errors at all steps to
`48_collision_split_order_errors.csv`.
