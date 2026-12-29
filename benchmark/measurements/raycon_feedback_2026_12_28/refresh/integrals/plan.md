# Repeat the receiver comparison with exact ring sums

Keep the [geometry study](../geometry/plan.md) and
[affinity protocol](../affinity/plan.md) unchanged. Use `c12fad74`
for A. Use `9a964c1d` plus the Float32 coordinate policy and
the three annulus source and regression files for B. The receiver
uses no electrostatic stepper. The B drivers must come from the
same checkout, including when launched in the A environment.
Use the same 24 processes with separate work directories.

This study follows a four-case check of the isolated observation
against a saved diagnostic. All four reproduced each field and used
fewer allocated bytes. In this repeat keep initialization, evolution,
GC, observation, file transfer and exact continuation in the
measurement as before. Keep all individual flags and the original
1.5 threshold on both pooled ratios. Require all eight larger
writer medians to improve and each allocation to fall by at least
20%. Retain the previous eight-cell diagnostic miss separately.
Other jobs can use the same processor. Both physical CUDA suites
are running in separate processes on the workstation.
