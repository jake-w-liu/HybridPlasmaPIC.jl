# Drift relative to a single populated species

With two ions at every node, both with unit mass and charge, take
weights 1 and 2 and transverse speeds 1 and 2. A tracer with charge 11
has zero weight. Density is three and flux is five at every node.
The species and bulk speeds must agree. The magnetic field and pressure
are zero.

On the RTX PRO 4000, Julia 1.13.5, CUDA.jl 6.4.1, the
[original kernels](slipold.txt) from `6ae2c612` produced a spurious
drift term G of 6.66 × 10⁻¹⁶ in Float64 and −3.58 × 10⁻⁷ in Float32.
At resistivity 1/16 this created a nonzero electric field. Eighteen
checks failed in D1 Float64 and D2 Float32 and Float64 together.
The first change made both G and the individual slip S vanish but
exposed a mismatch in Float32 initial velocity replay on
[6.4.1](slipnew.txt) and [6.6.0](slipnew6.txt).

The final test passed 42 checks on [6.4.1](slip2.txt) and
[6.6.0](slip26.txt). A reconstructed legacy Float32 record passes
with its original slip and field intact. Replacing the slip, G and
electric field at just one node by the corrected values must fail
before publication. Both versions use the same signed moment bounds
as before in cells containing more than one species.

The files retain the printed extrema, error category and test summaries
where available. The focused process ran the shared resident conversion
and the last test set of
[cuda_cartesian.jl](../../../test/device/cuda_cartesian.jl).
To exercise that test together with the other Cartesian models run
`julia --startup-file=no -t1 --project=PROJECT test/runtests.jl device/cuda_cartesian`
on a physical NVIDIA GPU in each CUDA project.
