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
