# Hosted verification

The [main workflow](../.github/workflows/HybridPlasmaPIC-CI.yml) uses Julia
1.12 and latest stable. It runs the package suite, Aqua and JET gates, a
format check, CUDA host-load checks, real MPI smoke and FFT checks, and
physical-pencil model jobs on 2, 4, and 8 ranks. Accelerator acceptance also
requires execution on the target GPU.

The staged matrix has 15 package groups on each Julia channel. The main
revision `454b7df2` had 13. Groups 7, 14 and 15 in the staged matrix split
existing restart coverage without removing cases. The published and staged
run IDs are in the [continuation handoff](CLAUDE_HANDOFF.md#published-and-staged-revision-boundaries).

Use the [Implementation essentials workflow](../.github/workflows/implementation-essentials.yml)
for hosted focused checks and `format-candidate` for an exact formatter
patch after the implementation pass. Keep all assertions and numerical,
resource, Aqua and JET gates in force. The same ref and SHA share one
concurrency group, so let the automatic push run register before considering
another dispatch.

Review the exact candidate's complete run and its logs before a fast-forward.
Then verify the automatic run on the exact published `main` SHA. Record actual
results, check stale or failed jobs from raw evidence, and retain measured
costs separately from functionality. [Package status](OPENCODE_PACKAGE_STATUS.md) · [Exact-revision audit](DEEP_DEBUG_TRACKER.md#current-progress) · [Historical CI records](../handoff/history/CI_RELIABILITY_PLAN.md)
