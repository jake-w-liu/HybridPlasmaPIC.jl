# M063 schedule integrity and restart

Freeze the comparison at `c426b8a89eb16c70797572cec2ed3557394522d0`.
Use one Julia 1.13.5 thread, one GC thread and one BLAS thread on the
Windows Intel Core Ultra 7 265K host. Use the same local manifest for
the parent and candidate except for their checkout paths. Record the
resolved numerical dependencies. Other jobs can share this workstation.

An annular source uses the exact integral of its specified piecewise
linear gain, subject to its existing launch limit. The trapezoid prefix
is derived from those knots. A changed prefix must invalidate the
model before any source or particle update, including zero steps,
diagnostics, either save or a restore onto damaged configuration.
The two sources may have independent schedules. Retain schema 86017
and the original midpoint and resolved policies. Keep the separate
standalone ray solver unchanged.

Challenge the guard by changing the electron prefix alone, the ion
prefix alone, and an interior entry while the final integral remains
unchanged. For a zero gain the heating must vanish. A failed call must
leave the state and any previous output in place. After repair, require
the complete state to match a clean run.

Measure a prescribed chord from (2.3,0) to (2.4,0) on a 3 × 5 × 3 grid
with 240 cold markers. Both launches use unit power. The electron
channel maps the entire calibrated power and the ion channel maps 1/4.
With h = 1/1024, a triangular gain over 4h with a unit peak at 2h gives
exact cumulative electron work h at step 2 and 2h at step 4. The ion
work before rounding plus pending heat must equal a quarter of each.
Use 3 and 257 equally spaced knots describing the same pulse. Measure
setup, two steps, diagnostics, raw and archive writes and independent
restores. Repeat from both formats in a fresh process and compare the
full state at steps 2 and 4 against the uninterrupted run and parent.

After an excluded warmup, retain five trials per policy and schedule.
Screen the ratio of medians and median of paired ratios of elapsed
times and allocations at 1.5 for each operation. Include process peak
memory, file sizes and any misses. These short runs test for regression
on this workload only.
