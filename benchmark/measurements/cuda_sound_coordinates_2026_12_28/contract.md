# Coordinate and restart checks

Keep the 108 quarter-period tests and thresholds in
`cuda_wave_controls_2026_12_27/acoustic.jl`. Change only the Float32
coordinate option. The earlier Float32 failures, initial pilot results
and one-step-per-cell results stay on record. The pilot compared
carrying a displacement, widening just the shape arithmetic and doing
both, on the last mesh pair. Qualification repeats the full launch
and evaluates every stage using the selected coordinates.

Use a free-streaming control with zero temperature, no electromagnetic
fields, speed −2⁻²⁴ along x, spacing one and a step of 1/8. The
TSC lattice has 16 identical markers per cell on grids (256,) and
(16,8,8). At the seam a negative low part of a position is a distance
below the domain length. Require exact, periodic single-precision
positions after 32 intervals, unit density and exact velocities.
Replay in a new process on each runtime with changed particle counts.
Require identical physical snapshots before and after another interval
from raw files and archives. Only the two package versions in runtime
metadata can change.

Measure setup, 31 synchronized steps after warmup, copy sizes with a
device trace, snapshot, both save and restore times and file lengths.
Profile with and without the option. Per transfer between host and
device allow at most 24 bytes during a step. Include memory estimates
and retain slow samples. A time ratio over 1.5 warrants review. These
runs measure the cost of retaining displacement, without a speed target.
