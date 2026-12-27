# Species friction in the Metal hybrid solver

This [serial CPU replay](cpu_replay.jl) uses Julia 1.13.5 on the Windows
workstation with one thread and ordinary arrays. Each kernel runs one
index at a time. It exercises the extension source including the clock,
particle and field updates and raw persistence. It cannot test Metal
lowering, device arithmetic, concurrent atomic ordering or GPU costs.

Run from the root with the checkout developed in the active Julia
environment. Supply the four files of `ext/metal_hybrid` from
`1a3051e2` in a separate directory for the first call.

```sh
julia --startup-file=no --threads=1 --heap-size-hint=800M benchmark/measurements/metal_friction_2026_12_27/cpu_replay.jl /path/to/old/metal_hybrid
julia --startup-file=no --threads=1 --heap-size-hint=800M benchmark/measurements/metal_friction_2026_12_27/cpu_replay.jl
```

Each beam has one ion per unit cell, with charges and masses 1 and 2.
The eight-cell periodic grid has zero magnetic field and pressure,
η = 1/16 and Δt = 1/32. For equal unit velocities and densities of
charge 1 and 40, both forces vanish. For equal charge densities of 1
and velocities 1 and 1 + ε, the charge-weighted bulk velocity is
1 + ε/2. Thus the two slips are −2ε/3 and 4ε/3 and their field is
ε/3, where ε is the Float32 spacing at 1.

The [earlier source](before.txt) gives a nonzero common-motion force
and four times the expected field for the second case. It accepts a
changed slip or share after one step. The [corrected source](after.txt)
recovers both predictions and rejects all four changed records without
changing the destination.

The last four lines measure just the added host moment checks on warm
snapshots of the first profile. At 8,192 cells the medians of seven
calls are 1.447 ms at initialization and 0.412 ms after stepping.
The main scratch arrays use 1,310,720 and 327,680 bytes respectively.
These are separate from copying the snapshot and replaying the spectral
fields. No full-solver timing claim follows from them.
