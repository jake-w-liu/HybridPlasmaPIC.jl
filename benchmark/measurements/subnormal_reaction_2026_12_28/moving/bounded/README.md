# Rounding the outgoing velocity after an oblique collision

The [moving target correction](../README.md) at `c383debe` used exact
fractions and a 192-bit azimuth for uncertain components. This change
first encloses the outgoing Cartesian velocity with the existing
two-part arithmetic. Reducing the turn to the nearest quarter puts
the sine and cosine series within π/4. The radius includes the low
part of π and the first omitted terms. Only three unambiguous rounds
can return early. Any uncertain component repeats the entire calculation
with the previous method.

## Agreement and cost

The [seeded comparison](ax150round.txt) passed 14,545 assertions.
All 8,192 outputs matched the preceding method bit for bit. Of these,
6,352 had a conclusive enclosure. Timings below are warm medians of
seven runs over 1,024 vectors **already on the correction path**, in
the same Julia process.

| Precision and input | Earlier ms | Current ms | Earlier bytes | Current bytes | Resolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float32 ordinary | 194.28 | 1.86 | 83,208,272 | 0 | 1,024 |
| Float32 near cancellation | 266.32 | 1.74 | 80,907,744 | 0 | 1,024 |
| Float64 ordinary | 402.18 | 1.12 | 171,399,384 | 0 | 1,024 |
| Float64 near cancellation | 496.35 | 458.53 | 162,598,360 | 162,439,408 | 1 |

Float64 cancellation still needs the expensive calculation in almost
every case. The [ordinary 65,536-marker test](ax150new.txt) used the
same supplied workspace, output hashes and next RNG words as the
[previous result](../README.md). Float32 allocation fell from 82,008
bytes to zero and the median went from 3.118 to 3.054 ms. Float64
retained zero allocation and the median went from 3.375 to 2.809 ms.
These small timing differences include concurrent workstation activity.

Follow the [parent reproduction steps](../README.md#reproduction) and
place [rounding.jl](rounding.jl) beside startup.jl in the scratch
directory. Run it with the same Julia options. The moving-target
controls passed 2,356 assertions, the [package tests](ax150added.txt)
passed 6,292 including 48 new checks next to the quarter turns, and
[Case 49](ax150case.txt) passed all 64 decisions.
