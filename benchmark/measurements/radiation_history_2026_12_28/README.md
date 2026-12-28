# Radiation chronology and receiver storage

A review of `8c540784` found that two different impossible opening
times passed the [previous reader](forge_before.txt), in schemas 4
and 10. The first differed by half an ulp at a tie after two durations.
The second used three equal field intervals whose sum gives the right
clock but whose individual duration is strictly between the quotients
of two adjacent macro durations. Both changed later exact endpoints.

The new reader checks the one addition when there are two prior
unsplit steps. It also verifies that one earlier subcycled interval
can be generated from a representable macro duration.
[Clock checks](clocks.jl) passed on [1,758 Float32 and 1,890 Float64
controls](rad110clocks.txt). The [combined test run](power110tests.txt)
on `a4a4c8cb` plus the radiation, source chronologies and Raycon
changes passed 5,903 checks on Julia 1.13.5. It used a single Julia
and BLAS thread with `-O1 --check-bounds=yes`. The test selectors were
`models/radiating_empic particles/radiation_reaction fields/antenna models/antenna_hybrid raycon/ electrons/annulus_rf_heating models/toroidal_annulus_ion_rf`.

## Exact momentum of a saturating receiver

Use [paired.jl](paired.jl) in separate processes with those flags,
first with the original project and arguments `before DIR`, then
with the new project and `candidate DIR`. Supply the same scratch
directory. Each beam has eight markers on four cells, duration 1/512,
capacity 1/4096 and capture fraction 3/4. Cooling power is either
1/1024 or zero. The program advances an independent balance for
stored energy and absorbed momentum, verifies the two partitions,
checks net charge and replays step 513 after both file formats.

The [initial writer](paired_before.txt) and [reader](paired_after.txt)
and a repeat with [the newer parent](rad110old.txt) and
[the integrated change](rad110new.txt) agree on every saved leaf,
the diagnostics and the next step. The table gives the latter
candidate's measurements. History size is Julia's summary size,
and the bit count is for the first momentum denominator.

| Cooling | Step | Partial captures | Denominator bits | History B | Raw B | Archive B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/1024 | 16 | 16 | 4,044 | 4,616 | 8,408 | 8,857 |
| 1/1024 | 128 | 128 | 31,963 | 32,528 | 46,025 | 46,474 |
| 1/1024 | 512 | 512 | 127,057 | 127,632 | 173,802 | 174,251 |
| Zero | 16 | 1 | 267 | 992 | 3,248 | 3,697 |
| Zero | 512 | 1 | 267 | 992 | 3,358 | 3,803 |

Partial capture multiplies each step's momentum by an exact energy
ratio. Its denominator can contribute new factors to the sum on
every step. The clock fix preserves that exact law. Long-run memory
and throughput qualification for this receiver remain open.

## Distributed antenna pulse

At the third accepted interval, the earliest valid opening must
allow two previous steps of at least twice the smallest normal
duration each. The same final time can result from a shorter,
unattainable opening. That change would credit a previous unit of
reservoir power again. The distributed reader and live ledger now
apply the same lower bound as the serial solver.

Run `test/mpi/pencil_hybrid_antenna.jl` under Microsoft MPI with one
Julia and BLAS thread per rank and bounds checking enabled. All 16
checks passed per rank on [two](pen1102.txt), [four](pen1104.txt)
and [eight](pen1108.txt) ranks. The new test checks the unit supply
and recovered state before and after refusing the impossible opening.
One launcher invoked before creation of the temporary MPI project
exited without running the tests. The linked runs used the completed
project. All ranks were on one Windows workstation.
