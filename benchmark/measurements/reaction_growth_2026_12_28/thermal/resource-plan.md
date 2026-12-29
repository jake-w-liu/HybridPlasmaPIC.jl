# Measurement plan for the thermal target correction

Freeze the baseline at 950be543. Use the private patch for the candidate.
Read the benchmark sources from the corresponding copy. Use the package seeds,
Float64 65,536 markers per sign, 1,024 cells, six steps of size 1/256
and the ordinary warm_gas, warm_cells, moving_warm_cells, elastic_gas cases.
The programs use the same source inputs and Julia 1.13.5, -O1, bounds checks,
one Julia, BLAS and FFTW thread and a 1,500 MB heap hint. Run the parent first.

Use the standard benchmark's one warm setup and step plus five timed full steps.
Report the median and minimum allocated bytes for evolution. Retain the timing
and allocation of setup, diagnostics, raw and archive write and read, file lengths,
GC times and process peaks including compilation. Single-sample services identify
leads. For any changed operations screen 1.5x ratios. This is a shared-host check.
It will not settle previous one-call or transport outliers or establish a speedup.

For identical physics require exact agreement on every state, diagnostic and
next step, both formats. Use the regular restore methods on an independent
build. The separately tested cancellation cases have a deliberately different
physical answer, established with rational arithmetic and the sampled Xoshiro
sequence. Do not pool these cases into normal-input equivalence claims.
