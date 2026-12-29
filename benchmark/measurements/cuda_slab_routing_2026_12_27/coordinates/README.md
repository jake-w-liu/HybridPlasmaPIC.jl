# Local CUDA tests for the slab solver

These runs exercise physical kernels on one RTX PRO 4000 Blackwell,
outside MPI, on Windows with Julia 1.13.5 and one BLAS thread.
No result here establishes delivery to a second GPU. Restart across
ranks, transport, live rebalance, conservation and scaling on distinct
devices remain open.

## Unresolved first-cell displacement

[baseline.jl](baseline.jl) loads the previous slab code at `c4ccdbaa`.
With x = 2⁻¹⁰⁰⁰, dx = 2¹⁰⁰ and w = 2⁹⁷⁰, the cell fraction rounds to
zero. Rational arithmetic gives the second CIC node a contribution
w x / dx² = 2⁻²³⁰. With eight cells and unit step the corresponding
mean current impulse is w x / (8 dx) = 2⁻¹³³.
On [6.4.1](r577before641.txt) and [6.6.0](r579baseline6.txt)
the first node cancelled its opposite weight, the whole array was
zero, both drift paths reported success and the general route lost
the current. The host restart routine assigned cell 1.

The [new tests](../../../../test/device/cuda_slab_kernels.jl) require
the same supported range for ownership, charge, both routes and
checkpoint repartition. Both builds passed all 29 checks in this test
set. TSC uses the same floor coordinate for ownership and current.

Run the driver in a CUDA test environment pointing at the respective
checkout, from its root. Set STUDY to the absolute path of this folder.

```sh
julia --startup-file=no --threads=1,0 --compiled-modules=existing --project="$CUDA_ENV" -O1 --check-bounds=yes --heap-size-hint=1G "$STUDY/baseline.jl"
```

## Accepted bath state

[prebath.jl](prebath.jl) ran on the slab solver at `b5d2fd6c` with
the coordinate correction. The [6.4.1](r579prebath641.txt) and
[6.6.0](r579prebath6.txt) results show that changing the epoch changed
the counter key and still passed the original admission check. Changing
both work totals to 99 at step one also passed. Agreement between ranks
alone cannot reveal identical edits.

Each build now passes 32 local controls covering CIC and TSC with both
empty and occupied starting populations, including internally consistent
work and momentum edits. The [multi-device driver](../../../cuda_mpi_electrostatic/run.jl)
also checks that edits on all ranks leave the state unchanged. This
collective check requires more than one physical device.

## Optical stock before the first draw

Changing a depth from 0.5607914498434297 to 0.5 leaves the shard sorted.
[The earlier reader](prestock.jl) on the same revision as the bath
witness accepted the change, so the next interval selected three
neutrals in place of two. See the [6.4.1](r579prestock641.txt)
and [6.6.0](r579prestock6.txt) runs for both shapes.

Each ordinal must belong to this rank, regenerate its exact depth and
satisfy strict sorted order. Given the checked shard length, these
requirements also enforce uniqueness and completeness. The new checks
run on device before use and share the field status download.
Each release passed 38 tests for the first draw, including rollback
after rejected edits.

## Transfers and verification cost

Each direct departure downloads a 64-byte record including its
destination. The seven words that remain after host grouping use
56 bytes. The existing payload pair still reports the MPI send and
receive sizes. The new diagnostic separates local downloads, sends
and uploads. For 2,048 departures the measured packet buffers held
131,072 bytes before grouping and 114,688 bytes afterward for both
CIC and TSC. No MPI message was sent in this experiment.

[joint.jl](joint.jl) ran the registered kernel and source files plus
[stress.jl](stress.jl) and [stock_cost.jl](stock_cost.jl) on the four
slab corrections applied to `05f53841`. The physical results on
[6.4.1](r579joint641.txt) and [6.6.0](r579joint6.txt) each include
2,767 registered assertions, 16,294 endpoint, conservation, packing
and stream controls, and nine cost controls. A preliminary 6.4.1 run
on the coordinate-only change stopped in the separate stress driver
when it requested the later staging helper. Only the combined run
counts here.

| CUDA.jl | Field check only | Field and 1,048,576 clocks | Change in host allocations |
| --- | ---: | ---: | ---: |
| 6.4.1 | 97.9 µs | 219.2 µs | 848 to 1,632 bytes |
| 6.6.0 | 58.9 µs | 190.7 µs | 176 to 976 bytes |

These are medians of 23 alternating pairs with 4,096 field cells.
Checking the stock adds a linear pass. The measured device allocations
were zero. Launch latency varies under shared load. [verify.py](verify.py)
checks the archived logs and produces the [counts and medians](summary.txt).

Reuse the baseline command above with the filename changed to
`prebath.jl` or `prestock.jl` on the coordinate-only slab source.
Use `joint.jl` for the combined version. From this directory run
`python -B verify.py` for the retained evidence.
