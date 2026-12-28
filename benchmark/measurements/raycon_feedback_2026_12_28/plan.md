# M063 live receiver regression plan

The baseline is `aacbb617`, the last paired live cost study before
the changes to partial releases, attenuation and ray conversion. Use
`f3350347` as the candidate and Julia 1.13.5 with one Julia, GC,
OpenBLAS and FFTW thread, bounds checking, optimization level one
and a 2,500 MB heap hint. The machine is shared. Start each writer
in a fresh process after at least 11 GiB of system memory is free.

Keep the [original M063 limits](../raycon_m063_2026_12_27/contract.md)
and [feedback comparison](../raycon_replay_2026_12_28/plan.md).
Rerun the separate SI, temporal and spatial calculations and both
electron and ion histories. For each receiver use the unmodified
128-step writer with four samples every 32 steps. Run A1 B1 B2 A2
A3 B3 in that order. Compare the complete saved states and require
continuation from both files at step 96 through the final state in
a fresh reader. Keep failures including any change of numerical map
visible. For each operation compute the median of its timed blocks
per writer, then both the ratio of medians and the median paired
ratio. Retain the 1.5 screen on elapsed time and allocated bytes,
the existing growth and conservation checks, peak resident memory
and file sizes. No rank or accelerator claim follows from this test.

## Larger resolved histories

Use 8 and 16 radial cells with 2M + 1 poloidal nodes and three
sectors, four radial markers per cell and the existing cold electron
and warm ion configurations. The ions use two opposed beams. Use
resolved deposition with the original 0.008 trace and 10⁻⁹ tolerance.
Keep all checks for accounting, positive energy, launch shares and
raw and archive equality. Run four intervals of 1/8192, then two
further intervals to compare continuation against both file formats
in a new process. Require the full opening and continuation states
to match across runs and against the parent. This extends the size
range of the history test. The 128-step check remains on the original
grids.

Use one warmup per receiver, then three trials per profile in a
process. Reverse the size order on the second trial. Apply the same
1.5 resource screen to both statistics for these three observations,
including setup, diagnostics and both forms of I/O. All flags stay
visible. This study has no exclusive use of the workstation.

## Check the two larger-grid timing flags and the trace repair

The first pair had two elapsed flags in [scale.txt](scale.txt). The
eight-cell electron diagnostic collected garbage in one of three
baseline samples and two of three new samples. The 16-cell ion raw
writer collected in one and two as well. Keep the elapsed costs
including GC and the same 1.5 screen. Repeat all operations and
receiver sizes in the same Float64 histories in reverse tree order, using
the source at `d5ffbc1f` with the supplied-trace validation change
followed by the unchanged `aacbb617` control. Require the same fresh
process checks, and compare the full saved records to the first
baseline. Report any further flags. This comparison includes the
cost of checking the shape, lineage and power of live rays.
