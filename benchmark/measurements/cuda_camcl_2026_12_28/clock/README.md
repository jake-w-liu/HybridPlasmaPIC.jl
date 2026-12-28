# CAM-CL receipt and interval checks

Both [CUDA.jl 6.4.1](cl187641.txt) and [6.6.0](cl1876.txt) passed
1,672 checks on an RTX PRO 4000 with Julia 1.13.5, outside MPI.
The original Float64 line constructor applied the RK4 sixth-step limit
to a cyclic update. The cyclic mover uses a half kick. Its default
interval now accepts the same lower endpoint as an explicit step.
The ordinary RK4 constructor still rejects the smaller value.

[verify.jl](verify.jl) checks 160 represented clocks in both precisions,
including large subcycle counts. It also runs the production interval,
rollback and mixed-speed tests. [The independent comparison](verified_probe.jl)
uses the serial magnetic pair and recomputes the midpoint charge and
current from half-drift positions and kicked velocities. The final
population may be empty and the serial predictor can reuse its scratch.
The independent scatter avoids relying on those overwritten arrays.

The profile of the coupled 5 by 4 and 4 by 3 by 3 runs saw no uploads
during the measured step. The 2D run downloaded 2,468 bytes over
142 calls and the 3D run downloaded 2,672 bytes over 144 calls on
each CUDA version.
These small-grid totals depend on the chosen population and step.

Run the following script at the repository root, with one BLAS thread,
a project containing CUDA and this checkout, and
`--startup-file=no --threads=1,0 -O1 --check-bounds=yes`.

```julia
using Test
@testset "Cyclic clocks, copies and coupled motion" begin
    include("benchmark/measurements/cuda_camcl_2026_12_28/clock/verify.jl")
    Base.include(Module(gensym()), joinpath(pwd(), "test", "device", "cuda_cartesian_camcl.jl"))
end
```
