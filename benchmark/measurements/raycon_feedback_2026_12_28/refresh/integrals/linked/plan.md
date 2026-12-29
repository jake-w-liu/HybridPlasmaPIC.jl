# Recheck the live source after the time and ancestry fixes

Repeat the [integral study](../plan.md) without changing its
control, measurements or decisions. Use `b9ddb6db` for B. It
contains the midpoint exposure correction and checks ancestry
when an intermediate ray has no geometric samples. Use the
new B drivers for both checkout paths exactly as in the earlier
[processor affinity design](../../affinity/plan.md). Keep the
same old controls, including the files saved in the initial
long-history and larger-grid experiments. Require all eight
larger writers to improve median time and save at least 20%
of the allocation. Keep all paired and pooled 1.5 screens
including GC. Record incompatibilities, changes to scientific
outputs and timing flags even if a separate repeat passes.

Use fresh processes and new output directories. The host is
shared with independent validation work, including CUDA. Launch
only after the preceding pinned study exits. Use the same core,
flags, heap hint and thread settings.
