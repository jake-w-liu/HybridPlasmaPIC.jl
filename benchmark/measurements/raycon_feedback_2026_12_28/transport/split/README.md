# An incident endpoint and a converted launch share one time

A185 used `d4c24052` with the [listed files](pins.txt) from the
[rounding study](../../refresh/radical/README.md). After subtracting
the current time from the conversion time, adding that rounded step
back can miss the conversion by one floating-point spacing. If the
incoming state ends in wavevector space, a gap can count a reset to
position space as a physical switch. An overshoot can reverse time.

[Two complete 62 MHz traces](positive3.txt) transferred 23.979527%
and 23.979530% of the launch to deuterium. Both failed a Maslov
count check. [Both signs](gap.txt) also occurred with both cold
tensors. The forward integrator now assigns the conversion time
to the last incident sample after an advance. An unresolved segment
retains its launch. There is no change to the integrated absorption
or the stored power. [All 128 launches per tensor](post.txt) then
had coincident times. [216 checks](variants.txt) include both signs
of the mode, both maps and edited branches.

The time spacing also affects derivatives used for interpolation.
The [old writer](replay-old.txt) produced a live resolved electron
map. The new formula changes four entries by at most 9.63 × 10⁻¹⁸
at unchanged mapped power. The [reader](replay-new.txt) reproduced
the exact original map and state in both formats, then stepped
with the new map. Historical replay still requires an entire match.

## Independent control

At 55.5 MHz a [fixed-step SI reference](si55.jl) initially
[exceeded unit absorption](alt-write2.txt) with 8,192 and 16,384
steps. With 1,048,576 and 2,097,152 steps it [passed unchanged
limits](alt-write3.txt). The fine electron and ion fractions agreed
with the adaptive ray within 7.3 × 10⁻¹⁵ and 1.0 × 10⁻¹⁰.
A four-step pulse heated two receivers. The [reader and repeat](post.txt)
checked first-step pressure, marker charge and current, energy,
negative-duration rollback and restart. The [clock, moment and
mapping checks](edge.txt) passed 18,416 assertions. The serial
suite passed [9,232 before](suite2.txt) and [9,257 after](suite3.txt).
The observations overlap. They are separate from the longer
resource comparisons.

## Reproduction

Use Julia 1.13.5 from each tree root with its test environment,
one Julia and BLAS thread, `--startup-file=no -O1 --threads=1,0`
and a 1 GB heap hint. Use an empty directory for `RAYCON_STUDY`.
Use the same script paths and directory in both processes.

1. In the previous tree run [positive3.jl](positive3.jl),
   [validgap.jl](validgap.jl), [replay.jl](replay.jl) with
   `write`, and [alt.jl](alt.jl) with `write d4c`.
2. In the fixed tree run `replay.jl read`, [post.jl](post.jl),
   [variants.jl](variants.jl) and [edge.jl](edge.jl). The published
   repeat explicitly fails on a missed or rejected launch in the
   fixed scan. The earlier diagnostic recorded counts.
3. [check.jl](check.jl) runs seven serial files, omitting the MPI
   import in the support module. The commands above exercise CPU
   Raycon and annulus coupling only.

## Second writer and reader

The [independent writer](r349write.txt) used `c12fad74`.
[The integrated reader](r349post.txt) used the source through
`89b80689` with the A183 checkpoint checks. The reader passed
57 checks on the old files, 131 on the repeated pulse and
the full cold scan. The same tree passed [216 launch checks](r349variants.txt)
and [18,416 clock and mapping checks](r349edge.txt).
