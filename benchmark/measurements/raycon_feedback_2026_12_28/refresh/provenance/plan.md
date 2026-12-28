# Provenance in plain source distributions

In the [128-step study](../accepted/long.txt), the electron archive took
2.03 times as long despite a smaller payload allocation. A raw save
took about 32 ms. An archive took 266 ms. Both paths reconstruct
and validate the same endpoint, but only the archive captures
metadata. In the [initial profile](r347before.txt), the median cost
of starting Git to discover that there is no checkout was 55.72 ms.
The complete metadata operation took 60.19 ms. This is a separate
measurement on a shared Windows host. It does not establish the
cause of the full difference.

Measure 24 warm trials in each process after a warmup. Interleave
each operation with its reverse order. Compare a plain directory
and a real Git checkout, including an explicit Git directory, a
checkout above the source and a worktree pointer. Require unchanged
commit discovery, including after the directory acquires a checkout.
The aim is at least 80% lower median metadata time in the plain
distribution. Do not cache a path, version, environment or timestamp.
Report the allocation cost. Keep Git as the authority where a
repository might exist.

Repeat both [128-step histories](../accepted/plan.md) and the
[larger grids](../radical/plan.md) with the split alignment and
provenance changes. Use the same baseline, thresholds, workloads,
independent writers and order. Keep the two sets of thresholds
separate. Preserve every flag from every run. Require full exact
continuation of the live records. Real Git checkout costs and
metadata are separate controls. These serial results concern
the stated source layouts only.
