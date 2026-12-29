# CUDA hybrid restart at the lower limit of the normal range

[velocity.jl](velocity.jl) places two tracers at the same node. Equal
and opposite normal fluxes must be able to cancel. With only one flux,
division by the background density rounds the velocity to zero. The
stepper rejects this loss at initialization. The earlier reader accepted
the same data when a checkpoint stored zero velocity. Intersecting
the range of possible normalized velocities with the forward path's
admissible values preserves cancellation and the smallest normal result.

[friction.jl](friction.jl) adds an empty low-charge population. Multiplying
its relative charge by the total density gives a subnormal numerator.
In one case the exact numerator of 1.5 subnormal units rounded to two.
Dividing by density then gave a normal share 33% too large. The reader
now requires the product to be positive and normal before division,
as the forward calculation does.

| Operation | CUDA.jl 6.4.1 | CUDA.jl 6.6.0 |
| --- | --- | --- |
| Velocity before | [12 edits accepted](r698old641.txt) | [12 edits accepted](r698old6.txt) |
| Velocity after | [120/120](r701velocity641.txt) | [120/120](r701velocity6.txt) |
| Friction before | [6 edits accepted](r700old641.txt) | [6 edits accepted](r700old6.txt) |
| Friction after | [54/54](r701friction641.txt) | [54/54](r701friction6.txt) |

Each edit tests raw restore and archive publication. The earlier
version also reloads the bad archive. Revised cases verify failure
before changing the destination or the preceding archive. Positive
controls round-trip on each version. Coverage includes D1 and D3
Float64, D2 Float32, both signs of flux and the two integrators RK4
and CAM-CL for velocity. Friction uses RK4.

## Reproduction

The RTX PRO 4000 Blackwell ran Julia 1.13.5 outside MPI. Use a
project resolving the respective checkout, CUDA.jl and MPI.jl.
Set one BLAS thread. From the checkout root run either driver
with `before` at the previous version and `after` with the changes.
The runs used `790c6030` plus the native midpoint change and
`7968c3f0` plus the midpoint and replay changes, respectively.
These CIC examples use no nearest-node policy.

```powershell
julia +1.13.5 --startup-file=no --threads=1,0 --project=$project -O1 --check-bounds=yes "$study/velocity.jl" after
julia +1.13.5 --startup-file=no --threads=1,0 --project=$project -O1 --check-bounds=yes "$study/friction.jl" after
```
