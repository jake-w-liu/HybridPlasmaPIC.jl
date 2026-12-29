# Measure transport after reaction growth

Repeat the [original handoff](../../ionization_history_2026_12_27/migration.jl)
at `e3eb3195` and `037db446` on 2, 4 and 8 Microsoft MPI ranks. The
two revisions have the same migration code. The comparison measures
the cost of transferring the restored populations under realistic
variability. Keep the global 16-cell box, two source ranks at opposite
ends, eight post-removal markers per sign and 64 supplied markers
per sign under both identifier policies. Verify the original 147
checks on each rank in a separate test module.

Repeat the exact source, deletion, raw and archive scenario with
a timing wrapper inside the migration function. For each of the
12 transfer calls, make 16 separate copies of the input outside
the timed interval. Measure 16 migrations together after a barrier.
Record one warm block and nine subsequent blocks without discarding
any timed block. Keep GC in the time and record elapsed time on the
slowest rank, maximum local GC time, sum of local bytes allocated and
peak resident bytes on the largest rank. Divide block time and
allocations by 16 for per-call costs. Record global moved counts,
lost counts, local sends and receives. Check every transferred
coordinate, velocity, weight, ID and tag against the original rows.
Count the fixed-width particle data separately from wire framing
and control traffic.

Alternate revision order across 2, 4 and 8 ranks. Use Julia 1.13.5,
one compute thread per rank, no interactive threads, one BLAS thread,
checked bounds, `-O1` and a 1 GiB heap hint. Retain all observations
on the shared workstation and flag any per-call time or allocation
ratio above 1.5 using both the ratio of medians and the median of
paired ratios. This covers migration after serial evolution. It
cannot qualify distributed source evolution, inter-node costs,
shifts in transport at production scale or exclusive performance.
