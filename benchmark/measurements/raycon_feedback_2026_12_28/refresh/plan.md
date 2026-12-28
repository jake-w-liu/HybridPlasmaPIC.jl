# Reusing annulus work inside one locked operation

The first two [large-grid comparisons](../plan.md) flagged different
elapsed costs. The reverse order flagged electron archive at eight cells
and archive restore at sixteen. Neither run showed a persistent flag.
The earlier candidate is measured in [r312scale.txt](../r312scale.txt).
Inspecting the writers shows that each reconstructs the full endpoint
on both the live and detached state. Diagnostics and both forms of
advancement also calculate the same opening reservoirs twice.

Use `c12fad74` as the immediate baseline. Preserve schema 86017, the
source histories, linear and nonlinear checks, all rejection cases and
the exact accepted states. Use the [original larger-grid script](../scale.jl)
with both receiver types and both grids. Run each process once in each
order, three timed samples per profile and process. The two baseline
and two candidate processes use the same one-thread settings. Include
all GC. Record all per-process flags. For each profile use six samples
per operation and tree and compute the original two 1.5 screens over
the pooled data as well. Check the same raw and archive files in fresh
processes through two additional intervals.

The optimization target is at least 20% fewer allocated bytes in both
writers on all four profiles and lower median save times. Keep the same
1.5 screen on all other operations, allocated bytes, peak memory and
file sizes. Check prescribed schedules, cold and warm feedback, material
contacts, alias and corruption rejection, and continuation from old files.
There is no timing exclusivity on this host.
