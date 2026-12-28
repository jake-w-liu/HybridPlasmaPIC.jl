# Could this recombination history have happened?

In a unit box with four cells, one unit-weight ion and a step of
1/16, the optical depth seen by its cell mate is k/4 for rate k.
At the smallest positive rate the depth rounds to zero. At 2²⁰ the
represented probability is one. Swapping just the recorded rate for
the matching destination rate used to admit either contradictory
history. A later product birth could also spend a donor at probability
zero. Both public readers accepted all [32 cases](before_probe.txt)
on `f3350347`. The updated readers [reject all 32](after_probe.txt)
and leave the destination unchanged. The archive controls used freshly
computed checksums.

The reader checks necessary bounds. Walking the removals backwards
bounds the partner inventory available at each draw. Untouched
co-located particles bound the hazard from below. A partial survivor
does not take another turn in the same step. For product draws, several
donors with individually unrepresentable probabilities can still have
a positive combined hazard. The validator checks that sum before
refusing a birth. The residence clock has separate competing draws.
This evidence does not reconstruct absent past positions or RNG draws.

## Reproduction and coverage

Use the [frozen contract](contract.txt), Julia 1.13.5, one Julia,
BLAS and FFTW thread, startup files disabled, `-O1` and a 1 GB heap
hint. Run [probe.jl](probe.jl) on the parent and then with the
argument `check` on the new source. [matrix.jl](matrix.jl) covers
the lifecycle of the two affected product policies in D1–3, both
precisions and all four shapes. Invoke the scripts from the checkout
root with a matching test environment.

The [parent](before_tests.txt) passed 6,314 assertions. The
[new run](verify.txt) passed 6,360 and all 960 lifecycle checks.
All 64 Case 49 criteria passed. The [separate calculation](case49_crosscheck.txt)
agreed within 6.96 × 10⁻¹⁴. The paired EMPIC study passed 3,788 checks
with time orders 2.0008 and 0.9726 for the aligned and delayed maps
at one substep. Its mesh and noise orders were 1.995 and 0.483.
The [charged-wave check](charged_crosscheck.txt) uses archived evidence.

Use the same 18 names from [the table](metrics.csv) in both trees,
in that order. Set OLD and NEW to fresh output directories and pass
the model names as individual arguments in place of NAMES. Run
these three commands as Julia scripts, first in the parent checkout
and then twice in the updated one.

```text
benchmark/ionizing_electrostatic.jl measure OLD NAMES
candidate.jl OLD measure NEW NAMES
benchmark/ionizing_electrostatic.jl replay NEW NAMES
```

The [parent](baseline.txt) and [candidate](candidate.txt) matched
on every saved leaf, diagnostic and next step with 65,536 markers per
species on 1,024 cells. They recorded 14,939 births, 2,746 removals
and 147,575,232 raw file bytes across the 18 models. Each history
continued from raw and archive in a fresh process. The
[three paired EM histories](em_replay.txt) also continued in D1–3,
including the last batch of 256 pairs.

## Cost limitations

[metrics.py](metrics.py) reduces the two writer logs. The largest
ratio of median step times was 1.262. Peak RSS changed from
1,089,802,240 to 1,136,713,728 bytes. The [unpaired measurements](metrics.txt)
include slower diagnostics, saves and loads. The warm-cell load ratio
reached 2.426 and residence load reached 1.515.

Run [qualify.jl](qualify.jl) with the parent checkout, OLD and the
number of calls per block. The [one-call comparison](controls.txt)
passed 16 of 18 screens over [198 pairs](calibration.txt). Unequal
weights gave ratios 2.432 and 2.348. The doubled cell-local control
missed the paired screen at 1.49969. A [four-call repeat](control_followup.txt)
passed six screens in 66 more pairs. The [original and repeat results](controls.csv)
retain both failures. This shared workstation study leaves the full
resource gate and migration costs open.

Run [metrics.py](metrics.py) to reconstruct all 18 model rows and
[verify_controls.py](verify_controls.py) to check all 24 control
rows against their 264 raw pairs. The earlier publication omitted
both CSV files because the repository ignores generated tables.
The archived copies include both original misses.
