# Consistency of successive prescribed RF releases

For three previous intervals two independent partial balances can fix
both interior release times. Offsetting two sector balances by equal
and opposite amounts can preserve every energy sum while forcing one
duration between Float64 values. The steady and scheduled restart tests
construct those edits, check refusal and continue the unchanged state.
When a schedule contains a plateau, the check uses the range of possible
release times. The range and spacing constraints are necessary conditions.

[sequence.jl](sequence.jl) ran with Julia 1.13.5 from the package root
using the test environment, one BLAS thread and
`--startup-file=no --threads=1,0 -O1 --heap-size-hint=1G --check-bounds=yes`.
[The run](clk173final.txt) accepted 9,000 valid schedules in each of
Float32 and Float64, covering exact boundaries, rounded clocks and
plateaus. It independently recomputed the work and momentum transfer of
256 kicks using exact represented inputs. The largest absolute difference
from the requested energy was under 0.183 eps, with the signed difference
preserved in the work record. All 182 prescribed ion RF assertions passed.
