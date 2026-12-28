# Slab reaction checkpoint validation

The writer now replays the most recently issued product records
before it allocates a checkpoint generation. The optical source also
recomputes each neutral depth by its draw ordinal. The earlier checks
could accept an altered coordinate or transverse velocity and a
one-ulp change in an optical depth even when a subsequent read would
reject the file.

[Local device replay](source.jl) exercised CIC and TSC, rate and
optical sources and ten corruptions in total. On one RTX PRO 4000
Blackwell, [CUDA.jl 6.4.1](source641.txt) and [6.6.0](source6.txt)
each rejected all ten and passed 2,266 source checks from
`test/device/cuda_slab_source_kernels.jl`. Run the device scripts
separately in the matching CUDA project, outside MPI. These checks
use production device kernels on a local shard. They do not exercise
collective publication. The new test in the
[multi-GPU driver](../../../cuda_mpi_electrostatic/run.jl) changes
one rank's product, checks the manifest and directory contents after
rejection and restores the live velocity. It still needs multiple
physical GPUs.

## Cost of matching issued IDs

The [host driver](cost.jl) uses MS-MPI 10.1 and MPI.jl 0.20.29 with
`COMM_SELF`. It warms the lookup, measures one replay and requires
the last member of each species to be the only member of the latest
batch. With 262,144 issued pairs and a stock of 524,288 records,
keeping the temporary request buffers local to their preparation
closure reduced Julia allocations from
[265,743,880 bytes](sl214old.txt) to [22,547,224 bytes](sl214new.txt).
The corresponding values for 16,384 pairs were 16,543,304 and
1,411,960 bytes. These are local allocations. Communication cost and
multi-rank memory remain unmeasured.

Both drivers used Julia 1.13.5, one thread, `--startup-file=no`,
`-O1`, `--heap-size-hint=1G` and `--check-bounds=yes`. The host
driver initializes MPI itself.
