# Common implicit particle and Maxwell substeps on CPU pencils

For a requested interval H, each rank solves the whole particle and
field system on each of N represented intervals h = H/N. The solver
checks the clock in advance, migrates the private particle population
and verifies the new owners and deposited charge before the next
solve. It publishes only after all N solves have passed. The public
step counts full calls. The current, the density pair and the work
and residual report describe the last substep. There is one common
schedule for all mobile populations.

## Independent physical checks

The [standing-wave calculation](wave.jl) places the mobile lattice
one quarter cell away from the fixed ions. For each particle shape
it computes a complex gather factor G by the truncated power formula
for cardinal B-splines. Adjoint deposition contributes the conjugate.
For unit plasma frequency, c = 2 and k = ±2π/11, the squared frequency
is (2k)² + |G|². The phase after N steps is 2N atan(ωh/2).

At fixed grid and marker count, step counts 2, 4 and 8 to time one
gave orders 1.9147–1.9781 for both signs with CIC, TSC and PCS.
The largest fine phase error was 0.00436. The maximum discrepancy
from the discrete solution was below 2 × 10⁻¹². Both MPI ranks
passed 66 assertions. These orders isolate the time discretization.

The [coupled rotation](gyrosub.jl) solves a rational nine-component
midpoint system for two mobile populations and the electric field
in a prescribed uniform magnetic field. It checks the three shapes,
both precisions and the four combinations of reduced turns and
component forcing. The 24 policies use two through five substeps.
[The two-rank log](r502science.txt) records 29,712 and 44,112 checks
including repartition and restart.

## Compatibility and resources

The [prior writer](r500legacy.txt) saved schemas 1–12 before the
schedule extension. The [new reader](r502legacy.txt) restored
all twelve and matched every stored field, clock and report value
after the next step. A count greater than one adds twelve to the
schema and requires the same count on restore.

[Clock and cost checks](subcost.jl) passed [213 assertions per rank](r502cost.txt).
On 5³ cells, one call with three substeps gave the same particles,
source bindings, fields, physical time and last field change as
three separate calls at every one of eleven boundaries. The median
maximum-rank allocations for the three solves were 30,093,034 and
30,798,245 bytes respectively. Median times were 89.06 and 93.98 ms.
Their ranges overlap on this shared workstation.

The registered pencil test passed [4,430](r502r2.txt),
[7,742](r502r4.txt) and [14,366](r502r8.txt) assertions summed over
two, four and eight local ranks. The largest reported per-process
peak was 1,365,110,784 bytes. The [registered serial selection](r502suite.txt)
also passed 2,461 checks on Julia 1.13.6. Multi-node performance and
different particle schedules within one solve remain open.

## Reproduction

Use [the pencil setup](../README.md). From the checkout root run
[science.jl](science.jl) and subcost.jl by absolute path on two ranks.
For [legacy.jl](../legacy.jl), set PENCIL_COMPARE to the same new
directory in both processes. Run with no argument on the preceding
line correction and with argument `read` on this revision. For the
registered tests run `mpi/pencil_implicit_empic` with the project MPI
harness on 2, 4 and 8 ranks. Local paths have been normalized.
