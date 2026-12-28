# Raycon feedback after the inverse phase correction

Use the [original M063 study](../raycon_m063_2026_12_27/contract.md)
without changing its fit or resource limits. The parent source is
`31ef65af`. The candidate adds the four changes to RF and ray
diagnostics through `aacbb617`. Resolve both with the same manifest
apart from the project path. Use Julia 1.13.5 on one Julia, OpenBLAS
and GC thread with a 2.5 GB heap hint on this shared workstation.
Only begin a process above 11 GiB free system memory. An exclusive
workstation is unavailable.

Repeat the independent SI, mesh, loading, time and adaptive ray
comparisons with the candidate. For both electron and ion feedback,
write three pairs of 128-step histories with four blocks each,
alternating parent then candidate, candidate then parent and parent
then candidate. Record all 25 timed operations and allocations from
each history, file bytes and peak memory. Group the four blocks of
each operation by the median per writer. Check both the ratio of
medians across writers and the median of the three paired ratios
at 1.5. Retain any failures including timing variability. Compare
all four records of each pair and repeat raw and archive continuation
from step 96 through 128 in a fresh process. Keep the small scheduled
workloads and all original schedule timing flags separate.
