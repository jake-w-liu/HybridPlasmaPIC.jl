# Metal Yee restart checks in a serial CPU simulation

**Apple GPU verification remains open.** These results come from
Julia 1.13.5 on Windows with one CPU thread and bounds checking.
No Metal runtime, Apple GPU or device compiler was involved.

The [reproducer](cpu_replay.jl) loads the Yee kernels, evolution and
checkpoint source in full, including their public raw and archive
readers. It executes one kernel index at a time with ordinary CPU
vectors and serial equivalents of the device memory operations.
Snapshot provenance identifies this surrogate as version 0.0.0.
The calculation uses a single marker so the sums have no competing
particle updates. It cannot check concurrent atomics, device memory
ownership, queue ordering, native rounding or GPU cost.

## What changed

One marker of mass and charge one, weight 1/4, position 1.25 and
longitudinal velocity 0.1 moves on eight unit cells. The background
charge is −1/32 and the timestep is 1/8. The [original decisions](before.txt)
show two independent discrepancies.

- The seed and opening probes each replace the prescribed initial
  mean electric field of 1/4 with zero and load into a solver
  configured for zero mean. All six schemas rejected this edit on
  the seed. At step one they accepted it even though the initial
  electric field was still present as the opening field.
- The closing probe increases a single final `Ey` value by 1/4 and
  keeps the stored impulse and prior fields unchanged. The single
  CIC and TSC schemas accepted it. The single PCS and all subcycled
  schemas rejected it.

Restore now checks the original Gauss solve against the saved
opening charge at steps zero and one. It also replays a completed
Maxwell step for every shape, including undivided CIC and TSC steps.
The [repeat](replay.txt) rejected both kinds of changes. The
[shared tests](../../../test/device/support/metal_yee_origin.jl)
passed 252 assertions on the CPU simulation. They check both raw
and archive restores, rollback, continued use and legitimate
restart through the following step.

## Reproduction

The isolated package used `dbd33219` and the CUDA restart changes
described in the [CUDA evidence](../cuda_yee_origin_2026_12_27/README.md).
The two CPU runs differed only in the Metal Yee checkpoint file.
The helper line ranges in the script refer to this revision. Use
a fresh Julia process with a project pointing to the isolated source.
With the original checkpoint file, add `observe` to print the
three decisions without running the regression assertions.

```sh
julia --startup-file=no --threads=1 --check-bounds=yes -O0 --project=cuda6 benchmark/measurements/metal_yee_origin_2026_12_27/cpu_replay.jl
```

On a Metal-capable machine, the [device entry point](../../../test/device/metal_yee_origin.jl)
uses private Metal allocations and requires a functional backend.
Run the two files in the device environment for hardware verification.

```sh
julia --startup-file=no --threads=1 test/runtests.jl device/metal_yee_origin device/metal_yee_em
```
