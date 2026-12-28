# Storage for dense signed deposits

[Saturating Float32 counters](plan.md) reduced visit storage from 8
to 4 bytes per grid point. Each 4,096-node Float32 operation allocated
16,384–16,400 fewer bytes in this sample. Both Float64 profiles
allocated zero in the measured operations before and after. The
three-cell stress case had the same 1,592 bytes and its charge time
increased by 28%. These shared-host samples establish the memory
saving. Measured time ratios varied from 0.736 to 1.280.

All four processes passed 102 checks each, including bitwise
comparison with the initial writer. All ten [operation screens](ratios.txt)
passed. Each process recorded nine timed calls for each operation,
after a warm call. Ratios use the median of the two process medians
for each build. Raw logs are in execution order
[A1](visit97a1.txt), [B1](visit97b1.txt), [B2](visit97b2.txt),
[A2](visit97a2.txt). These are CPU-only deposit operations. The
[full step measurements](../dense_reaction_2026_12_28/README.md)
precede this storage change.

Run [measure.jl](measure.jl) in each project under Julia 1.13.5
with `--startup-file=no --threads=1,0 --gcthreads=1 --heap-size-hint=850M`
and one BLAS thread. Use two checkouts of the solver, A at `d0a4ffca`
and B with the counter change. Pass a common writable scratch
directory as the first argument and write on A1 or read on B1, B2
and A2 as the second. Run `python ratios.py` here to recompute
the comparison from the published logs, which append exit status
and abbreviate scratch paths.
