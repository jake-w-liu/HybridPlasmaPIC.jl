# Cold ionization batches and incident moments

The file for a legacy cold batch records the recoil and loss but
omits individual primary velocities at opening. At each newborn
position only surviving primaries with its weight could have reacted.
Including every such candidate leaves the incident total moments
known even when several assignments are possible. Unrelated rows
elsewhere cannot supply additional energy.

Write the candidate mass, momentum and energy as M, P and K.
With recoil R, target-frame loss L and signed frame work W the
incident spread is `2M(K + L + W) − |P + R|²`. A negative value
is impossible. At zero all the incident velocities must equal the
same representable vector. Replay then checks the draw, cooling,
order, and which changed rows had to react. Positive spread still
requires separate bounds.

## Checks

The [first run](r523before.txt) wrote and read 92 impossible files.
The primary edit made the spread −7/64 in the two-row axial control.
The transverse edit tests the equality case, including runs with
an additional unrelated spectator. [After correction](r523after.txt),
the 508 independent assertions cover rejection by both writers and
both readers, preservation of prior files and live states, genuine
continuation, two precisions and seven target policies.
[The neighboring selection](r523suite.txt) passed 7,246 checks.

Validation of a saved 8,192-row batch took a median 2.55 ms before
and 3.44 ms after for a stationary target. The minimum allocations
were 534,097 and 563,209 bytes. For velocity streams the corresponding
figures were 6.28 and 7.75 ms and 3,701,015 and 3,727,087 bytes.
These are eleven samples per case on a shared machine.

Use Julia 1.13.5 with one Julia, BLAS and FFTW thread, bounds checks
and `-O1 --compiled-modules=existing`. Run [check.jl](check.jl)
from each checkout by absolute path. Pass `old DIRECTORY` with
the ionization code at `135d27f9`, then `new DIRECTORY` on this
change using the same new directory. The private checkouts included
independent changes to other models. For the package run select
`particles/collisions particles/ionization_bounds integrators/ionizing_
integrators/collisional_electrostatic models/paired_empic`.
