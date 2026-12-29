# Specialize the magnetic geometry and keep exact ion grouping

Use the previous [affinity protocol](../affinity/plan.md) in full.
Keep the historical control at `c12fad74` and compare against
`9440be98` plus the derivative-order specialization and exact
nearest-node selection. These are the six code and regression
files from the A195 proposal. This includes the newer pressure
and lineage checks. Keep all work and validation active. Use
the same drivers and inputs for both revisions. Load the Windows
affinity file only into these workers. This leaves other workloads
on the Core Ultra 7 265K unrestricted.

Preserve each raw sample and all individual and pooled flags
over 1.5. For the larger 8 and 16 cell receivers require all
eight writer medians to improve and reduce allocations at least
20% on each. Repeat 128-interval histories and prior raw and
archive reads. Keep the earlier unrestricted and affinity results
separate. Do not infer exclusive timings from these runs.
