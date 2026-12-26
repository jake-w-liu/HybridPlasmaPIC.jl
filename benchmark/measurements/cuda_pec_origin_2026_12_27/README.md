# Initial field replay in CUDA conducting cavities

The [original run](before.txt) used `dbd33219`, Julia 1.13.5 with one
thread, CUDA.jl 6.6.0 and a single RTX PRO 4000 Blackwell on Windows.
A marker of unit charge and mass, weight 1/4 and normal velocity 0.1
started at 1.25 in an eight-cell cavity of length 8. The wave speed
was 1 and the timestep was 1/8. The relativistic midpoint solver used
absolute and relative tolerances of 1e−13 and a limit of 64 iterations.

Changing only `configuration.left_electric` from 1/4 to zero made the
initial checkpoint fail. The file after one step passed in a destination
with the changed configuration. Its saved opening field still started
at 1/4. The next normal velocity agreed with the unchanged 1/4 run.
For a given current impulse, Ampère preserves a constant offset.
Gauss differences cannot detect one. The reader now recomputes the first opening field
from nodal charge and the prescribed left trace.

The [regression](../../../test/device/cuda_pec_origin.jl) starts the
marker in the first cell at 1/4 so that the trace changes in the first
step. It checks both the rejection and unchanged destination with raw
and checksummed inputs. Valid files must reproduce the endpoint and
the next step for all eight schemas. The [four suites](replay.txt)
passed 849 assertions in an isolated copy of `dbd33219` with the PEC
repair and test. Device scalar indexing was disabled.

```sh
julia --startup-file=no --threads=1 --project=cuda6 test/runtests.jl \
    device/cuda_pec_origin device/cuda_pec_midpoint device/cuda_pec_boris device/cuda_yee_em
```

The project bound HybridPlasmaPIC to that isolated source. The log
also records the Julia and CUDA versions and device name. The check
applies to the saved interval. After the first step its opening has
already evolved, so the initial trace constraint no longer applies.
