# Forecast the projected axial residual before a second update

A first Newton trial can miss the axial tolerance even when its
nearest raw Ampère targets fit. The Float32 projection retains
only their mean and adds the inverse derivative of the charge.
On a strongly driven line the latter is already in the Float64
transform workspace. Forecast this projected residual and, if it
misses, try the [existing stream correction](../beams/README.md)
while the first linear budget is available. The forecast only
selects a trial. Acceptance still tests the actual raw and
projected rows, original linear reduction, velocity defect,
physical endpoint and work.

The [new regression](projtest.jl) had [12 failures out of 128](beforewide.txt)
without this change. Later trials spent more evaluations and
could only accept a worse velocity choice. With the forecast,
the [independent package and projection run](post.txt) passed
8,069 checks. [Physical tests](physics.txt) passed 112 more.

## What changed

The [reduction](comparison.txt) compares the original 4,255
successful rows and 221 [more recent completions](../beams/README.md)
against the [new results](early.txt). All 4,476 remained successful.
The original 4,255 rows matched exactly. Of the 221 recent gains,
57 changed counters. Three also changed signed work. At rows
3175, 4263 and 5351 the relative error in kinetic change fell from
18.421% to 11.015%. The worst error over the 221 fell to 11.018%.
No velocity impulse reversed or missed a reference response
larger than two epsilons. The [496 histories](historyearly.csv)
kept every disposition. The [3D controls](r368weak.txt) also
reproduced the earlier 1,440 output rows.

**A separate Float32 limitation remains.** The [256-bit comparison](fullreference.csv)
checks every successful row. Among the original 4,255 successes
the kinetic change from stored velocities was zero 2,004 times
and had the wrong sign 66 times. Even rounding each reference
velocity once gives 1,668 zero changes and 64 reversals. The
maximum relative error of the stored change was 99.30 times the
magnitude of the reference change. Particle work retained its
sign on all 4,476 rows. Its maximum relative error was 0.004613
on the older set and 5.08 × 10⁻⁷ on the 221 gains. A small
velocity error does not imply accurate kinetic work.

In `fullreference.csv` the columns are case index, recent gain,
reversed and missed impulse counts, equality to rounded reference
velocities, scaled velocity residual, reference and stored kinetic
change, particle work, kinetic change at rounded reference velocities,
three relative errors in the same order, relative field error and
velocity error in epsilons. The [gain table](early_change.csv)
includes both old and new relative kinetic errors.

## Cost and reproduction

Use the [same Julia setup](../beams/README.md), one Julia and
one BLAS thread, and set `HPIC_BEAM_OUT` to an empty directory.
The control is the solver in `9440be98`. The independent audit
used a private copy of the earlier solver and applied the patch.
The parent used `7a1be2ef` with both solver changes, checking
the numerical source against the patch. Run the following from
each package root with absolute paths to this directory's drivers.

1. On the control run `wide.jl 0:base193` and separately
   `before.jl` for the original negative control (exit 1).
2. On the new tree run `post.jl 0:early` then `physics.jl`
   in fresh processes. The parent reproduced all 8,069 and
   112 checks. The two studies gave identical wider comparisons,
   history digests and full references. The first numeric argument
   in the run label differs between trials. It does not configure
   the solver. The TSV output is archived here with a txt extension.
   Run `python -B compare.py` for the summary.
3. Repeat the previous [serial selections](../beams/README.md)
   and `weak.jl` for the [4,618 package checks](r368full.txt)
   and the 3D controls. The cold transverse orders were
   1.987–1.997 for the two precisions and both forcing policies.
   All [32 raw restores](r368physics.txt) reused the original
   solver arrays and longitudinal workspace.

The warmed [control](r368base.txt) and [candidate](r368post.txt)
had 51,441 and 51,365 second-step evaluations including failed
trials. The 221 gains saved 185 evaluations in total, with two
increases of 28 and 34. Combined step allocations fell from
6.1004 to 6.0980 GB. Combined step times were 17.29 and 17.38 s
on a shared machine. No speedup is established. This proposal
affects only the serial Float32 spectral line.
