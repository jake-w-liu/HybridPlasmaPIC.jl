# Earlier ionization events in saved histories

After two intervals the last event list can be empty even when the
cumulative source has changed kinetic energy, target work and particle
momentum. A consistent latest interval alone cannot establish that the
earlier moments are attainable.

The [history controls](histories.jl) build seven small examples, including
moving and stationary neutrals, a grid with no electrostatic derivative
mode, and finite-mass recoil. With the original state as a starting
point they change a single receipt at a time and produce both a raw file
and an archive with its checksum. The [earlier package](receipts72prior.txt)
loaded all 60 damaged files. The [corrected reader](receipts72.txt) refused
each one and preserved the destination. The independent review recorded
the same [original](original_final.txt) and [corrected](corrected_final.txt)
results. The [bounds-checked suite](hist72unit.txt) passed 5,651 checks.

The [source guide](../../../docs/IONIZING_ELECTROSTATIC.md#restart)
derives upper bounds on the kinetic loss and the covariance between
primary recoil and target work. For finite-mass impact, subtracting
the primary moments from the outgoing totals leaves a separate test
of the newborns. Nonzero field work requires an active derivative
mode and a dyadic receipt. These are necessary conditions. They do
not uniquely recover the earlier trajectories.

## Arithmetic across exponents

[Extreme exponents](stress.jl) samples velocities, masses and binding
energies from a fixed generator in both precisions. For each eligible
event it computes the kinetic loss from the represented velocities as
a rational number and checks both the recoil and the loss bound.
In 2,130 Float32 and 2,001 Float64 cases, the maximum loss divided
by the binding energy was 5.991 and 7.857 rounded up, respectively.
All [8,262 independent checks](stress.txt) and [their repeat](stress72.txt)
passed. The analytic factor of 16 remains unchanged.

## Reproduction

From the repository root, use Julia 1.13.5 with one Julia and one
BLAS thread. Run the first command with the package at `683c2dfb`
and the other commands with the corrected package. Use the same
scripts throughout. Here `D` is this directory.

```text
julia --startup-file=no -t1 -O0 D/histories.jl original
julia --startup-file=no -t1 -O0 D/histories.jl fixed
julia --startup-file=no -t1 -O1 D/stress.jl
julia --startup-file=no -t1 -O0 --check-bounds=yes test/runtests.jl integrators/ionizing models/paired_empic integrators/collisional_electrostatic particles/collisions particles/ionization_bounds
```
