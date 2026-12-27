# The side of an interior plate-grid cell plane

A four-cell PEC cavity of length 1.2 has represented cell width 0.3.
The exact product of that width and three is halfway between
`prevfloat(0.9)` and `0.9`. Dividing either coordinate by the stored
width gives three. A stationary electron just left of the plane
sees unit longitudinal field, while one just to its right sees zero.
The old mover took both samples on the right.

The [CUDA tests](../../../test/device/cuda_pec_boris.jl) distinguish the
two points, check the force and transverse-current split and include the
case where storage rounding gives a second crossing. The
[replay driver](replay.jl) covers schemas 1 through 8, both particle
movers, classical and proper-velocity motion and one or two subcycles.

Use Julia 1.13.5 and separate projects with each source developed.
The writer used CUDA.jl 6.4.1 and the two pre-change PEC files from
`0a37f3c2` in a workspace with concurrent periodic solver development.
The physical device was an RTX PRO 4000 Blackwell. Run from the reader
checkout and choose an unused directory.

```sh
script=benchmark/measurements/cuda_pec_plane_2026_12_27/replay.jl
julia --startup-file=no --threads=1 --project=OLD "$script" write DIRECTORY
julia --startup-file=no --threads=1 --project=NEW "$script" read DIRECTORY
```

The [writer](pec_write.txt) tested three positions before and after a
step. All 48 raw and 48 archive states were read with both
[CUDA.jl 6.4.1](pec_final641.txt) and [CUDA.jl 6.6.0](pec_final66.txt).
The readers accepted all 48 openings and 32 unaffected advanced states.
Each accepted file repeated the next step exactly. The other 16 files
would have left a charged particle at rest under a nonzero field. Both
readers rejected them and preserved the destination. Each reader
passed 240 persistence and 315 device assertions.
