# Publication to the original explicit particle sets

A second ParticleSet can share every particle array with the first
and still be a distinct mutable object. When a solver swaps arrays
at publication, only the object receiving that swap advances. In
the failing D1 example the substitute reached 1/32 and the caller's
original position remained zero.

The hybrid, electrostatic and proper-velocity steppers keep an
immutable tuple of their original population objects. The Cartesian
paths also use tuples. Each public entry point checks object identity
in addition to storage and species data. CAM-CL uses the core check.

The [new tests](../../../../../test/device/cuda_explicit_owners.jl)
first share the complete set of device arrays, then replace the
population entry. Initialization, zero and positive steps, snapshot,
raw and archive reads and writes must all reject the substitution.
Both files, the CUDA context and the stream must survive. After
restoring the original object both continuation routes advance it
from zero to 1/32.

| Physical runtime | Owner tests including adjacent families | Hybrid, ES and CAM-CL |
| --- | ---: | ---: |
| CUDA.jl 6.4.1 | [264](r503owner641.txt) | [2,135](r503near641.txt) |
| CUDA.jl 6.6.0 | [264](r503owner6.txt) | [2,135](r503near6.txt) |

Run outside MPI on the physical NVIDIA card with Julia 1.13.5,
one BLAS thread, `--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`
and the CUDA test project. Use test/runtests.jl with
`device/cuda_explicit_owners.jl device/cuda_resident_owners.jl`,
then `device/cuda_hybrid.jl device/cuda_electrostatic.jl device/cuda_electrostatic_replay.jl device/cuda_camcl_mixed.jl device/cuda_cartesian_camcl.jl`.
These runs used the CUDA sources of `89b9bb11` with the
owner correction on one RTX PRO 4000 Blackwell.
