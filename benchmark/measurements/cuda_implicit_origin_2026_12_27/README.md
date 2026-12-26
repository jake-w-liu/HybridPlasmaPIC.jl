# Initial field replay on the periodic CUDA Yee grid

The [original run](before.txt) used `dbd33219` with Julia 1.13.5, one
Julia thread, CUDA.jl 6.6.0 and an RTX PRO 4000 Blackwell on Windows.
It followed one marker of mass and charge one with weight 1/4,
position 1.25 and normal proper velocity 0.1. The period and cell
count were both 8, the wave speed was 1 and the background density
was −1/32. The variable-step solver took steps of 1/8.

Changing only the prescribed mean electric field from 1/4 to zero
made the initial checkpoint fail. After one step, the same edit
survived loading into a solver configured for zero mean, saving and
continuation. Both the changed and unchanged files gave a normal
proper velocity of 0.16360968063390402 at time 1/4. A constant
electric field has zero divergence. During replay of the first
interval, the reader now applies the original Gauss inverse and mean
to the opening charge and checks every longitudinal field value.

The [new tests](../../../test/device/cuda_implicit_origin.jl) passed
[96 assertions](replay.txt) across all eight schemas. They check
unchanged destinations after rejected raw and checksummed archives,
then compare legitimate restarts and the next step. The isolated
source was `dbd33219` with both the [plate trace repair](../cuda_pec_origin_2026_12_27/README.md)
and this periodic change. The project pointed to that copy.
Device scalar indexing was disabled.

```sh
julia --startup-file=no --threads=1 --project=cuda6 test/runtests.jl device/cuda_implicit_origin
```

## The first two variable intervals

At step two the opening time is the first step size. In the same
[original run](clock-before.txt), the reader accepted a first interval
of `floatmin(Float64)` followed by 1/8, with a rounded sum of 1/8.
But that first interval could never run on this grid. The electric
half coefficient `dt*c²/(2dx)` would be subnormal. Replay now checks
the first duration with the same coefficient builder as evolution.
For later steps the opening time sums multiple intervals. Individual
earlier durations cannot be recovered from that sum.

The [repeat](clock.txt) added the clock check to the isolated source
above. The periodic suites passed 1,259 assertions. In schemas 2, 4,
6 and 8, both readers rejected the impossible history without changing
the destination. A vacuum with half the spacing admitted the same
small first step and reproduced the saved state.

The same process ran two independent physical comparisons.
The [proper velocity study](../../cuda_implicit_relativistic.jl)
passed 94 checks with temporal orders 2.000002–2.000041 at 8 and
128 cells. The [cavity study](../../cuda_pec_midpoint.jl) passed 4,531
checks. Its time and mesh orders were 1.987–1.999 and 1.991–1.999
respectively for the standing wave. The loading slope was 0.507.

```sh
julia --startup-file=no --threads=1 --project=cuda6 -e '
    using HybridPlasmaPIC
    import CUDA
    include("test/runtests.jl")
    empty!(ARGS)
    module ProperBeam
        include("benchmark/cuda_implicit_relativistic.jl")
    end
    module PECWave
        include("benchmark/cuda_pec_midpoint.jl")
    end
' device/cuda_implicit_origin device/cuda_implicit_yee_em
```
