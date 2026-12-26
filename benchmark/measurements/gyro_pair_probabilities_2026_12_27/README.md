# Gyrocentre pair event probabilities

The baseline is `56a311634fa6cd1a075d081929b9c44f1b316485` on Julia 1.13.5. Use one
Julia, FFTW and BLAS thread. Compare the same source files, resolved
dependencies and hardware for both runs. A label inside the checkpoint
configuration describes how the last pair events were drawn.

## Checks set before the repair

A scalar Xoshiro uniform has 24 or 53 binary digits. Regard those digits
as the first part of a continuous uniform draw. In the single cross pair
the first digit is zero and the next exceeds 1/8. The represented event
probability is below 1/512 of one digit interval. The first half-step or
endpoint must therefore decline this pair. The unambiguous control uses
Xoshiro(197) at rate 64. Both runs use a 3³ grid, one marker of each sign
with unequal masses and magnetic moments, four ring points and a 1/32
interval. Check electrostatic, zero-radius electromagnetic and both
single and table-driven coupled electromagnetic sources in each precision.

Use separate Julia processes with the old and new package projects.
Both must consume their own saved state and the new reader must accept
the earlier raw and archive records. Require identical represented
physical values, receipts, RNG state and next accepted step where that
next draw is unambiguous. Verify the first resave and its next step too.
The old reader must refuse a new policy without publishing anything.

Time seven warmed samples of setup, a full step, diagnostics and both
save/load paths at Float32 for the unambiguous electrostatic and channel
profiles. Retain every sample and process peak. Screen median wall time
at 1.5 times the baseline and median allocations at 1.05 times it. The
separate 2²⁷-draw uniform trial measures the decision overhead and
frequency with seed 197. Its count alone cannot certify the law.

## Execution

I used Windows x86-64 on an Intel Core Ultra 7 265K. The old environment
points at a source archive of the commit above. The new environment
points at the checkout. Each process prints SHA-256 hashes of the
four production sources with LF endings. JuliaFormatter changed the
line wrapping in the checkpoint reader between the first comparison
and the repeat. The raw logs retain both digests.

Use separate Julia processes with `--startup-file=no --threads=1 -O1`.
Add `--check-bounds=yes` except for the cost runs. Pass the two package
projects with `--project`. In an empty scratch directory `DIR`, run this
directory's `run.jl` with the following arguments in order.

| Project | Arguments | Log |
| --- | --- | --- |
| old | `write DIR/old` | writeold.txt |
| old | `read DIR/old` | readold.txt |
| new | `write DIR/new` | writenew.txt |
| new | `read DIR/old` | migrate.txt |
| new | `read DIR/new` | readnew.txt |
| old | `reject DIR/new` | reject.txt |
| new | `compare DIR` | compare.txt |
| old, new | `cost DIR` | costold.txt, costnew.txt |
| new, old | `cost DIR` | costnew2.txt, costold2.txt |

## Results

All eight rare cases sampled one pair before and zero after the fix.
The rare states use the explicit Xoshiro words `(0, 1 << 62, 0, 0)`.
The archive label 197 identifies the control seed. Only the serialized
RNG specifies the rare stream. The older reader rejected all 16 new
raw files and all 16 archives before publishing. The new reader
restored both formats for all 16 earlier and all 16 revised fixtures,
including the old electromagnetic opening states. An immediate resave
and a subsequent restore retained the last draw policy. Every checked
continuation reproduced the expected state including the RNG. Comparing
the old and new control runs directly gave identical states, diagnostics
and continuations in all eight cases after removing the added policy tag.

The independent trial used a represented probability of 2⁻³⁴ in
Float32. Seven of the original 2²⁷ scalar draws were zero. The baseline
accepted all seven, compared to zero after refinement. The intended
mean is 1/128 events. The original time was 0.123 s and the revised
time was 0.136 s, with 1,328 allocated bytes for each trial.

First pass medians for full calls follow. Process peaks including
compilation were 930 and 997 MiB respectively. Allocation totals are
bytes per call.

| Profile and operation | Old ms | New ms | Old bytes | New bytes |
| --- | ---: | ---: | ---: | ---: |
| cross setup | 0.505 | 0.456 | 352084 | 352100 |
| cross step | 3.163 | 3.182 | 3538254 | 3538254 |
| cross diagnostics | 0.221 | 0.236 | 199158 | 199158 |
| cross save | 16.374 | 16.507 | 720802 | 699339 |
| cross archive | 70.107 | 110.672 | 713947 | 719243 |
| cross load | 2.188 | 2.484 | 708121 | 725520 |
| cross reopen | 2.510 | 2.255 | 754878 | 739879 |
| channels setup | 3.204 | 3.386 | 4269971 | 4269955 |
| channels step | 22.175 | 23.475 | 27228804 | 27228804 |
| channels diagnostics | 1.865 | 2.240 | 1923404 | 1923420 |
| channels save | 43.864 | 41.755 | 30915466 | 30920572 |
| channels archive | 90.445 | 96.976 | 30924956 | 30934188 |
| channels load | 26.570 | 27.295 | 30932097 | 30926682 |
| channels reopen | 26.081 | 27.189 | 31155700 | 31162763 |

All allocation medians met the screen. The initial cross archive
write took 1.58 times the baseline, exceeding the 1.5 threshold.
The other 13 wall-time medians met the screen. Both runs include
large individual time excursions.

Repeating in reverse order gave 62.805 and 64.344 ms for that
archive write. The channel archive write then exceeded the time
screen at 84.071 and 160.552 ms. Cross raw and archive loads exceeded
the allocation screen at 708,201 and 758,286 bytes, and 731,463 and
772,773 bytes, respectively. All other repeat medians met their
screens. Peak resident sizes were 911 and 990 MiB. The repeat took
0.120 and 0.136 s for the uniform trial, again with seven and zero
hits. The two step medians were 3.619 and 3.097 ms for cross and
21.025 and 22.583 ms for channels. These shared-host measurements
leave the archive timing and the small cross restore allocation
screens open. They cover small CPU runs with two markers.
