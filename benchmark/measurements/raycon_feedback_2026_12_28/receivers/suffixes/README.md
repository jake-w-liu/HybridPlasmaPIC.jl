# Pending ion heat with a changing deposition map

For a ring with N earlier steps, each positive balance is one of at
most N nonempty suffix sums of its dose history. Every sector on that
ring receives the same dose. A release clears its whole balance. If
all N distinct positive balances are present, the largest must equal
the total dose per sector. No earlier deposit can be missing from that
maximum. If the sum of the ring maxima is smaller than the mapped
energy per sector, at least one ring with fewer than N distinct positive
balances has released heat at every sector. Count the least expensive
such ring when bounding the required marker pairs.

On bd6ae3e4 a two-step live history with its entire launch spent on the
first step accepted a coordinated edit to the pending fields and ideal
work. One sector on every ring retained a positive dose, but those peaks
accounted for only half the mapped energy. There was no earlier delivery
that could have supplied the remainder. The
[restart regression](../../../../../test/raycon/annulus_feedback.jl)
also checks continuation with the original heat.

## Finite enumeration

The [independent inventory](inventory.py) starts with empty balances in
two rings with three sectors each. At each step it supplies either ring
with a nonnegative integer dose up to a combined cumulative per-sector
supply of three. It enumerates every subset of releases at that boundary.
For each state it retains the minimum total number of releases, counting
one marker pair per release. The only inputs to the next transition are
the balances and the total remaining supply. The program makes no use
of a bound on the number of distinct balances.

For zero through four steps this gives 1, 235, 548, 560 and 560 reachable
combinations of balances and total supply. The [Julia check](check.jl)
also tries every unreachable combination over the same integer grid.
For each feasible one it requires success with the minimum marker budget
and, for a positive minimum, rejection one below. Julia 1.13.5 on
Windows x86-64, one Julia thread, one BLAS thread and bounds checks
enabled, passed 83,784 assertions over 81,920 inputs.

From this directory, with the package environment instantiated, run

```sh
python inventory.py | julia --startup-file=no --threads=1,0 --check-bounds=yes --project=../../../../.. check.jl
```

The inventory bounds total marker use. It leaves the allocation of
marker pairs to particular timesteps free. A checkpoint satisfying this
necessary condition can still lack a trajectory through the prescribed
plasma and launch history.

## File replay

[This restart driver](reload.jl) combines the midpoint and resolved
policies with a single receiver, one selected species and a joint
receiver. Each of the six runs exercised both file formats.
[All 12 edits loaded](r599history.txt) in the earlier checkout.
[The new readers](r599files.txt) refused all of them while preserving
the live destination and restoring the unchanged histories. The
candidate also contained the separate impulse check. The two logs are
the receiver portions of joint runs and include the final exit codes.

Use one BLAS thread from the project root and Julia 1.13.5. Pass
`before` on 83b4ca5d and `after` with the updated readers.

```sh
julia --startup-file=no --threads=1,0 --check-bounds=yes -O1 --project=. benchmark/measurements/raycon_feedback_2026_12_28/receivers/suffixes/reload.jl after
```

## Momentum carried by an earlier ion release

Let M be the represented ion mass, N the number of completed
intervals before the last one and W the ideal kinetic work received
during those intervals. The [receiver equations](../../../../../docs/RAYCON_ANNULUS_HEATING.md)
give ‖ΔP‖² ≤ 2MNW. The velocity spacing and parity checks alone
admitted a change of five units in any component, about 3.11 million
times the bound in squared norm.

[The original reader](r599historyImpulse.txt) accepted the changed
impulse in all six files. [The corrected receiver](r599filesImpulse.txt)
refused all six and retained step zero. These are the impulse portions
of the same runs as the receiver logs above. The two-species reader
checks the work of each population against its own mass.
[All 3,481 neighboring assertions](r599brf.txt) passed, including
near-equality cases in Float32 and Float64. The first attempt named
a nonexistent separate joint test file and stopped before exercising
the solver. The selection below includes all annulus model files.

```sh
julia --startup-file=no --threads=1,0 --check-bounds=yes -O1 --project=. benchmark/measurements/raycon_feedback_2026_12_28/receivers/suffixes/impulse.jl after
julia --startup-file=no --threads=1,0 --check-bounds=yes -O1 --project=. test/runtests.jl models/toroidal_annulus_ raycon/annulus_feedback raycon/annulus_heating
```

Use `before` with the earlier checkout.
