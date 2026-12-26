# Periodic CUDA Boris restart and the Gauss field

The [original probe](before.txt) used eight unit cells, wave speed 1,
a timestep of 1/8 and a uniform background of −1/32. One marker of
unit mass and charge had weight 1/4, position 1.25 and longitudinal
velocity 0.1. The stored `mean_electric_x` was changed from 1/4 to
zero to match a second solver. All field and particle values were
left intact.

The CIC reader for schema 1 loaded both the altered seed and the
altered first step. The relativistic PCS reader for schema 24, with
two subcycles and longitudinal current correction, rejected the
altered seed but loaded the altered first step. The two step-one
restores reproduced their altered snapshots exactly, could be saved
again, and reached the same longitudinal velocities as their controls
at time 1/4. The velocities were 0.17516837343573574 for schema 1 and
0.16194844162449307 for schema 24.

The seed and the first completed step both retain the initial fields.
The reader now applies the original Gauss inverse to the stored
opening charge, includes the prescribed mean and compares every
opening longitudinal electric value. It does not repeat the atomic
charge deposit. Later openings have evolved under Ampère's law.

The [new tests](../../../test/device/cuda_yee_origin.jl) exercise all
24 schemas with ordinary and relativistic Boris motion, all three
particle shapes, one or two subcycles and both current policies.
At steps zero and one they check rejection without publication and
subsequent use of the same state. At steps zero through two they
check valid raw and archive restarts through the next step.
Together with the existing Yee suite, [1,309 assertions passed](replay.txt).

Both runs used Julia 1.13.5 with one thread on Windows, CUDA.jl 6.6.0
and an RTX PRO 4000 Blackwell. Device scalar indexing was disabled.
The isolated source was `dbd33219` with the [PEC](../cuda_pec_origin_2026_12_27/README.md)
and [implicit periodic Maxwell](../cuda_implicit_origin_2026_12_27/README.md)
repairs. The rerun also included the [electrostatic](../cuda_implicit_electrostatic_origin_2026_12_27/README.md)
and periodic Boris repairs. The local project pointed to this source.

```sh
julia --startup-file=no --threads=1 --project=cuda6 test/runtests.jl device/cuda_yee_origin device/cuda_yee_em
```

## Pinned CUDA 6.4.1 check

The [second CUDA environment](pinned-origins.txt) used the same GPU,
Julia version and isolated source with all five CUDA repairs above.
The four regression files passed 965 assertions. The runs covered
separate local saves and loads on each CUDA version.

The [closing field probe](ey-check.jl) ran first in the same process.
It changed just one transverse electric value by 1/4 at step one
without changing the stored current impulse. The existing field
receipt rejected the edit on CIC, TSC and PCS single steps, schemas
1–3. Raw and archive loads left the destination unchanged. All 15
probe assertions passed separately from the 965 above.

The probe originally ran from the source root. The copy here adjusts
its relative helper path to the measurement directory. The command
below uses that location.

```sh
julia --startup-file=no --threads=1 --project=cuda641 -e '
    using HybridPlasmaPIC
    import CUDA
    println((; VERSION, Julia_threads=Threads.nthreads(), CUDA=Base.pkgversion(CUDA), device=CUDA.name(CUDA.device())))
    include("benchmark/measurements/cuda_yee_origin_2026_12_27/ey-check.jl")
    include("test/runtests.jl")
' device/cuda_implicit_electrostatic_origin device/cuda_implicit_origin device/cuda_pec_origin device/cuda_yee_origin
```
