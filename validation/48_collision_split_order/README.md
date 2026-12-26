# Case 48 — Order in the time step with Coulomb collisions

The models with Coulomb collisions alternate between moving the particles in their fields and
scattering them. This case measures how fast the mean result approaches the linear wave reference
as the time step falls. A split that is written symmetrically can miss second order, so the order
of each model is measured here.

## Waves with friction

Two cold species of opposite motion form a wave with one period in a box of four cells. Collisions
between them act as friction. All particles start in the middle of the cells and barely move, and
every pair is slower than `u_floor = 1`, so all pairs collide at the same rate. The reference
linearizes the motion around the cell midpoints. The simulation retains the nonlinear terms,
so a finite wave amplitude can contribute to the measured error.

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

`reference.jl` gives the exact mean of the linearized waves on the same four cells as the exponential of a small
matrix. It does not use the simulated models. The [tests](../test/collision_split_order.jl) compare it
with a separate Python program that integrates the equations of motion of every cell. They also run
all models without collisions, where one particle in a cell is enough and no noise hides the order.

### Error of the mean

The noise of the 16 seeds would add to a plain difference. The case therefore multiplies the
deviations of different seeds only, whose noise is independent. This estimate of the squared error
has the right mean. The jackknife over the seeds gives its uncertainty.

## Angle laws at a real collision rate

In a warm plasma the rate falls with the cube of the relative speed above the speed floor. Each
proton meets one random He++ ion per step. Each He++ ion meets eight protons. The second part
compares the two laws for the temperature of He++ at time 8, with steps of 1.6, 0.8, 0.4 and 0.2.
Each run starts with 65,536 hot He++ ions and eight times as many cooler protons. It is repeated
with 16 seeds. The reference is the Landau equation of
[case 47](../47_collisional_relaxation/README.md). No order is claimed for this plasma.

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

The [first run](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51505775927/job/159181590989)
hit the 14 GiB memory limit after 1,115 seconds in the case. The log contained no completed
comparison or record of which model was running. This run establishes no order.

In the [hybrid job at `da49408a`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875048209/job/160387086790)
the unequal-step order was 2.056 with standard error 0.006. At mean step 1/4
the error was 2.050% with standard error 0.008 percentage points. This
exceeded the 1.5% limit. Equal steps gave 1.387% at the same mean step.
The [noise-free comparison](../../benchmark/hybrid_collision_order.jl)
separates the field update from the split using the same mode and steps.
Only the seeded runs count toward acceptance.

The [diagnostic at `0f50aeb3`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51881516840/job/160401711591)
reproduced the field update with a scalar helical wave to within
1.5 × 10⁻¹⁴ in relative norm. At unequal mean step 1/4 the field error
was 2.042%. The scalar control with a direct Boris half kick gave 0.927%.
Changing just the closing electric field gave 2.013%.

Run the additional `hybrid-boris` workflow group to test
[`:coulomb_boris_coulomb`](../../docs/COLLISIONAL_HYBRID.md#direct-boris-half-kick)
with the original seeds, particles, intervals, reference, estimator and
limits. Its one-sided control is unchanged. The `collision-order` group
continues to test the original joined kick, including its failed fit.

The [direct kick at `0d9e4e88`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51884347585/job/160419659313)
passed all ten hybrid checks. The uncertainties are standard errors.
For unequal intervals only the two finest mean steps enter the order.

| Intervals | Order | Relative error at mean step 1/4 |
| --- | ---: | ---: |
| Equal | 2.047 ± 0.017 | 0.646% ± 0.007% |
| Unequal | 2.147 ± 0.013 | 0.936% ± 0.008% |

Both errors meet the 1.5% limit. This comparison measures the serial
wave. The distributed solver needs separate checks on its own layouts.
The [repeat with separate labels at `6d712901`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51917805947/job/160522931071)
passed all ten `hybrid_boris` checks and reproduced both errors.

## Running

The case is `default=false` and runs on all threads of Julia.

```bash
julia --threads=4 --heap-target-increment=1G --gc-sweep-always-full --project=validation \
    validation/48_collision_split_order/run.jl
```

The runner writes the checks to `48_collision_split_order.csv` and the errors at all steps to
`48_collision_split_order_errors.csv`. The two Julia options control collection during
[long runs](../../README.md#long-runs). The log gives the seed range, elapsed time, allocated
bytes and collection time for each step size, and the largest resident memory so far in bytes.

The hosted `collision-order` group runs five jobs. Each sets `HPIC_COLLISION_ORDER_PART` to one
of the names below. An unset variable runs the full case. Each part keeps its original seeds
and uses its own artifact directory. The coupled run rejects any subdivided field step.

| Part | Seeds | Checks | Errors by step |
| --- | ---: | ---: | ---: |
| `electrostatic` | 1–176 | 10 | 11 |
| `electromagnetic` | 177–352 | 10 | 11 |
| `coupled` | 353–480 | 8 | 8 |
| `hybrid` | 481–656 | 10 | 11 |
| `relaxation` | 1–128 | 5 | 8 |

Read all five jobs for the same revision. A failed job can leave the workflow green.
For each CSV, join the data rows in table order, keeping one header. Require 43 distinct
checks with status `pass` and 49 distinct combinations of model, run and step in the error
table. Require the five model names above. The separate direct-kick
experiment uses `hybrid_boris` for its model and metric prefix, including
its one-sided controls. Exclude its rows from the original five parts.
Earlier CSVs used `hybrid` for both experiments, so use the job name and
revision to distinguish them. The [tool test](../test/collision_split_order.jl)
checks that the joined tables reproduce the full run and that the direct
experiment has distinct labels.
