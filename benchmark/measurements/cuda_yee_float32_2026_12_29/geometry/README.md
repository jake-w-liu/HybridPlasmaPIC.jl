# Periodic Yee initialization, force and replay

A constant periodic density has no longitudinal nonzero modes. A
forward transform on an odd mesh could leak that density into the
electric field. On a uniform deposit we now set every face to the
prescribed mean. If all samples have the same sign and their
magnitudes span at most a factor of two, subtracting their minimum
in the existing field workspace preserves each difference exactly.
The stored density is unchanged.

The [static charge checks](../../../../test/device/cuda_yee_dc.jl)
cover both precisions, signed backgrounds and a one-node contrast.
The [geometry tests](../../../../test/device/cuda_yee_geometry.jl)
include a CIC marker just to the left of a face whose quotient rounds
to the face. The sign of the fused difference chooses the force side.
They also require every retained neutral PCS orbit to satisfy the
same coordinate checks as a live step, including internal subcycles.

On one RTX PRO 4000 Blackwell, the periodic selection passed
5,262 assertions each on [6.4.1](r486test641.txt) and
[6.6.0](r486test6.txt). Earlier Float32 checkpoints from the other
runtime continued for 144 raw and archived cases per direction,
covering all 24 schemas. The [6.4.1](r486restart641.txt) and
[6.6.0](r486restart6.txt) readers each passed 1,012 assertions
including writing the next set of files. These comparisons cover
the [earlier fixtures](../README.md). A history affected by the
former seed or force error can fail bitwise replay and require
recomputation from an earlier state.

Use [the previous setup](../initial/README.md) outside MPI and the
filter `test/runtests.jl device/cuda_yee_`. Write the old files on
the opposite runtime with [restart.jl](../restart.jl) at `ca71292d`.
Run that driver in another process with arguments
`read <old-directory> write <new-directory>`. The physical runs
used Julia 1.13.5, one compute and BLAS thread, and bounds checking.
