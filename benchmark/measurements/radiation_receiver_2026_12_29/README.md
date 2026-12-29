# Inferring admissible radiation receiver histories

A calorimeter cools its opening inventory, then collects up to its
remaining capacity. The mount receives the momentum associated with
the collected share. If a kick calendar confines the radiation to a
single interval, changing the absorbed momentum while keeping the
energy fixed violates that share.

For a capacity C and cooling power C per time unit, a single deposit
at the initial kick saturates the receiver. Durations 1/4, 1/8 and
1/16 leave 13 C / 16. Adding C / 24 to the released total at both
ends of the last interval preserves the final transfer but implies an
unrepresentable earlier duration of 1/6. The [prior reader](r483rad0.txt)
accepted 37 C / 48 and then produced 13 C / 48 after a further half
step. The [revised reader](r483rad1.txt) rejects the edit.

The [additional cases](verifyrad.jl) distinguish a second kick at
3/16 from one at the inferred first boundary 1/4. The boundary kick
can refill the receiver. Earlier histories that satisfy the same
aggregate constraints need not be distinguishable. All
[4,731 related assertions](r481rad.txt) passed on Julia 1.13.6.

[Independent enumeration](receiver_lattice.py) checked cooling and
saturation implications on [216,960 short histories](lattice.txt).
These include 33 determined second intervals, 1,278 forced single
collections and 1,920 cases with incident radiation confined to the
first interval. This finite grid checks arithmetic implications only.

## Growth and restart

[Before](r483prior.txt) and [after](r483now.txt) runs matched the exact
512-step states, diagnostics and following steps for both sealed and
cooled receivers. Each run checked raw and archive restores at five
lengths. With cooling, retained history grew from 4,616 bytes at step
16 to 127,632 at 512. The first momentum denominator grew from 4,044
to 127,057 bits. The sealed history remained 992 bytes. The
[earlier study](../radiation_history_2026_12_28/README.md) explains
why this accumulation can grow. Long-run resource acceptance stays open.

## Reproduction

Use one Julia and BLAS thread with the package test dependencies,
`--startup-file=no --threads=1,0 --compiled-modules=existing -O1
--check-bounds=yes`. Run verifyrad.jl by absolute path from each root
on Julia 1.13.5. The earlier receiver sources match `53536e68`. Run
[paired.jl](../radiation_history_2026_12_28/paired.jl) with arguments
`before <directory>` and `candidate <directory>` in that order.
Use a new shared directory. Run the Python 3 enumeration separately.

The registered command is `test/runtests.jl models/radiating_empic
particles/radiation_reaction fields/antenna models/antenna_hybrid`.
The test checkout also included the contemporary annulus repairs.
Paths in the logs have been normalized.
