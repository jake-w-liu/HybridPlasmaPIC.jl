# The initial mean in periodic CUDA Vlasov–Ampère restart

One marker of mass and charge one, weight 1/4, position 1.25 and
longitudinal velocity 0.1 moved on eight cells of width 1. The
background charge was −1/32 and the timestep was 1/8.

The [original reader](before.txt) rejected a seed with `mean_electric`
changed from 1/4 to zero. After one step the same edit survived a raw
restore into a solver configured for zero mean. The restored snapshot
matched the altered payload exactly. The state could be saved again
and continued to time 1/4. Its longitudinal velocity was
0.1653527036094736, identical to the unaltered run.

Gauss's law alone cannot detect a constant field offset. At the first
completed step the preceding positions are still the initial ones.
Restore now repeats the initialization from those positions and checks
every opening electric value before rerunning the nonlinear step.
At subsequent steps the mean evolves through the uniform current.

The [new regression](../../../test/device/cuda_implicit_electrostatic_origin.jl)
checks both raw and archive reads, including rejection without changing
the destination, a subsequent step, and continuation from a valid
witness. Together with the existing model suite,
[179 assertions passed](replay.txt). Physical controls include a uniform
plasma oscillation crossing the periodic seam and a direct integral of
the TSC face current across chart boundaries.

The isolated source was `dbd33219` with the [PEC](../cuda_pec_origin_2026_12_27/README.md)
and [implicit periodic Maxwell](../cuda_implicit_origin_2026_12_27/README.md)
repairs. The rerun added the electrostatic repair. The local project
pointed to this source on Windows with Julia 1.13.5, one Julia thread,
CUDA.jl 6.6.0 and an RTX PRO 4000 Blackwell. Device scalar indexing
was disabled.

```sh
julia --startup-file=no --threads=1 --project=cuda6 test/runtests.jl device/cuda_implicit_electrostatic_origin device/cuda_models
```
