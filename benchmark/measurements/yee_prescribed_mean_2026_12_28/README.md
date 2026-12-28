# Uniform Ex in an alternating field

Gauss fixes differences and leaves the uniform mode free. Put four
ions of charge one and weight 2A at even nodes of an eight-cell unit
mesh. Add background −A. With CIC the resulting charge is ±A and
the zero-mean electric field is ±A/2. At A = 2⁶⁰ adding a unit
offset in Float64 loses it on every face. The same loss occurs with
both smoother shapes in this test. The alternating amplitude changes
with shape.

[The baseline](em96old.txt) had 36 failures out of 66 on CUDA.jl
6.6.0. The stored mean was zero despite the specified sign. Both
readers accepted edited initial and first-step records. A = 2²⁰
with the same signed offsets is the resolved control. The [initial
batch trial](em96before.txt) also hit the existing native Boris
range rejection while preparing a continuation. The six complete
trials use the per-particle certificate to exercise both stages.
That change is confined to the probe. Package tests independently
exercise the default batch policy at initialization.

For explicit Yee, sum the stored values exactly in signed base-2²⁴
digits. The device sends 720 bytes independent of the grid size
when checking a nonzero bias. The relative bound sqrt(eps(Float64))
requires at least half the significand in the prescribed mean.
This new admission check applies to explicitly biased seeds and
their replay, including the opening retained after step one. It
does not apply to later fields evolving under Ampère's law.
The implicit solver shares the signed sum and keeps its own
nonlinear tolerance.

[66 physical checks](em96fix6.txt) and the [4,051 adjacent
checks](em96all6.txt) passed on CUDA.jl 6.6.0. Julia 1.13.5 ran
outside MPI on an RTX PRO 4000 Blackwell. For reproduction run
[mean.jl](mean.jl) and then `test/runtests.jl device/cuda_yee_em
device/cuda_implicit_fixed_charge device/cuda_implicit_origin
device/cuda_implicit_yee_em` with the local package, CUDA and MPI
in the project. The first checkout used the explicit owner from
`0f09d301`. The corrected test checkout used `d6979877` with the
implicit changes in `42126acd`, `7f342ca8` and the explicit fix here.

The same checkout on CUDA.jl 6.4.1 passed the [66 bias checks](em96fix641.txt)
and [4,051 adjacent checks](em96all641.txt). Both versions used the
same physical GPU. The later implicit sign test from `a9498813` is
outside these runs.
