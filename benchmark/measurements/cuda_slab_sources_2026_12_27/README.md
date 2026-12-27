# Source calculations within one CUDA slab

The [physical device test](../../../test/device/cuda_slab_source_kernels.jl)
runs on the Windows RTX PRO 4000 Blackwell with Julia 1.13.5, a single
CPU thread and driver 596.36. CUDA scalar indexing is disabled.
The source kernels were taken from `bc20c2fa`. The same environment
also contained the independent public motion methods from `484464f5`.

[CUDA.jl 6.4.1](s152test.txt) and [CUDA.jl 6.6.0](s152test6.txt)
each passed 2,074 assertions, including the original 88 checks on
migration, halos, particle coupling and the Gauss solve. An initial
version of the source fixture ran CUDA bitonic sort on a zero-length
array and reported two integer division errors. The production shard
constructor already guards empty and singleton arrays. The test now
uses that constructor and checks the entire returned shard against
the independent host ordering.

## What the device executed

* Two and five cyclic partitions split one or 513 ordinals. The kernels
  formed optical depths, ordered the local stock and selected destination
  slabs of widths 2, 7 and 7. The test driver assembled each destination
  list on the host. Empty partitions are included.
* The pair and photoionization kernels wrote both species at the same
  positions. The final ID was `typemax(UInt64)`. The test reconstructed
  positions, six-direction recoil and counts from explicit Philox
  counter addresses. It checked both CIC and TSC, replayed the rows,
  changed the last tag and verified rejection. Device masks, scans,
  sorted keys and the matching charge kernels yielded zero deposited
  charge independently for each member of a coincident pair.
* In the velocity bath, 511 IDs share the same low word. Two additional
  markers have IDs one and `typemax(UInt64)`. The host reconstructed
  the Box–Muller draws, signed energy transfer and momentum. The test
  includes zero weights, the maximum channel and step, and a changed
  high word. Reassigning the 513 markers to five batches preserved
  every velocity and every recorded transfer bit for bit.

In a project with this checkout, CUDA and MPI installed, run outside MPI.

```sh
julia --startup-file=no -t1 --heap-size-hint=900M test/runtests.jl device/cuda_slab
```

No rank-to-rank traffic or multi-device timings are measured here.
Public stepper construction still requires distinct physical devices.
The [lifecycle and transport gates](../../../docs/CUDA_MPI_ELECTROSTATIC.md)
remain open.
