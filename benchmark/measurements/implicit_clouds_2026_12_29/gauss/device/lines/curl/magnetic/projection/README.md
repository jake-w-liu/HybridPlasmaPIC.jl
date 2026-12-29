# Transverse magnetic initialization

A component Bᵈ is unchanged by a magnetic projection if, for
every component Bᵐ, either its m derivative or its d derivative
vanishes. The correction in Fourier space is a sum of terms
proportional to kᵈ kᵐ Bᵐ. In particular, a 2D magnetic field
pointing out of the plane needs no longitudinal correction.

The [three tests](seed.jl) on a 3 × 3 mesh place a uniform
level on one line, a much smaller pulse on the next and zero on
the last. In the first test the rounded DC field is 1. Adding
it back to a binary64 fluctuation near −1 cannot give 2⁻⁵⁵.
All three initializations at `c7240790` lost their pulses.
The subsequent electric impulse at [2, 2] was zero. The revised
initialization copies the original value on each axis certified
by the existing variation mask. It still projects the other axes.

| Precision | Large value | Small value | h | c | Revised E₂ at [2, 2] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Float64 | 3 | 2⁻⁵⁵ | 2⁻⁶⁴ | 2⁴⁰ | 2.199521215800169 × 10⁻¹² |
| Float64 | 3 × 2⁴⁰ | 2⁻¹⁵ | 2⁻¹⁶ | 1 | 5.630774312448432 × 10⁻¹⁰ |
| Float32 | 3 × 2⁵⁶ | 1/4 | 2⁻¹² | 1 | 7.380369 × 10⁻⁵ |

The log entry `wrong_opening` compares the observed impulse with
the midpoint equation evaluated using the requested opening, in
units of machine epsilon. Before correction these errors ranged
from 309 to over 1.26 million. They are now below 0.00003.
The registered tests also interchange x and y, require the
correctly rounded impulse, and mix longitudinal and transverse
components on 1D, 2D and 3D meshes.

| Device runs | CUDA.jl 6.4.1 | CUDA.jl 6.6.0 |
| --- | --- | --- |
| Original | [Three lost](r663magnet641.txt) | [Three lost](r663magnet6.txt) |
| Revised | [Three retained](r669magnet641.txt) | [Three retained](r669magnet6.txt) |
| Curl and projection tests | [923 passed](r669pulse641.txt) | [923 passed](r669pulse6.txt) |

The runs used Julia 1.13.6 and one BLAS thread on an RTX PRO
4000 Blackwell outside MPI. The first tree had the three CUDA
implicit EM files at `c7240790`. The second changed only the
initial magnetic component selection and added the tests. Use a
project pointing to the corresponding checkout and set `STUDY`
to this directory.

```sh
julia --startup-file=no --threads=1,0 --project="$PROJECT" "$STUDY/seed.jl"
julia --startup-file=no --threads=1,0 --project="$PROJECT" test/runtests.jl device/cuda_implicit_em_curls
```
