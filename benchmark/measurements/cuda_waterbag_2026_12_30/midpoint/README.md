# Nearest-node coupling at represented midpoints

With h = nextfloat(1), x = 2.5 + 2eps(1) lies below 5h/2 but the
quotient rounds to 2.5 in both precisions. The next coordinate
lies above the same boundary. A pair with opposite charge belongs
on nodes two and three (zero based). Depositing both on node three
erased the electric field and left the pair at rest. The revised
field magnitude is about 0.45926 in this eight-cell example.

[knot.jl](knot.jl) compares exact represented coordinates and uses
a direct Fourier sum. [device_knot.jl](device_knot.jl) checks charge,
field, motion and a passive probe in classical and proper-velocity
runs, with a true tie control. The revised kernel uses a downward
rounded fused multiply-add to distinguish a negative gap smaller
than one subnormal. Negative periodic images retain the residual
of adding the period.

| Test | CUDA.jl 6.4.1 | CUDA.jl 6.6.0 |
| --- | --- | --- |
| Prior pair and probe | [28 failures in 88](r673knot641.txt) | [28 failures in 88](r673knot6.txt) |
| Revised pair and probe | [88/88](r688knot641.txt) | [88/88](r688knot6.txt) |
| Original checkpoint writers | [30/30](r679past641.txt) | [30/30](r679past6.txt) |
| Replay, new runs and continuation | [196/196](r688past641.txt) | [196/196](r688past6.txt) |
| Physical midpoint scan | [13,263 nodes](r693scan641.txt) | [13,263 nodes](r693scan6.txt) |

The first four rows ran on Julia 1.13.5 at `71fcbbbb` and
`fe27fc8b` plus the native Cartesian policy change. [replay.jl](replay.jl)
used separate processes for writing and reading raw and archived
states at steps zero and one. Both precisions covered electrostatic,
signed-bin, proper velocity, hybrid RK4 and CAM-CL. Restored
snapshots matched their old writer on republication and after one
more step. Fresh native NGP runs carry `ngp = :physical_midpoint`.
Loading an earlier file retains the old rule. Reinitializing the
four noncyclic cases restored the new policy. Compensated coordinates
were outside this experiment.

[device_scan.jl](device_scan.jl) used Julia 1.13.6 on `790c6030`
plus the integrated CUDA edits. The previous rule missed 649 of
6,072 Float32 nodes and 947 of 7,191 Float64 nodes per release.
All revised nodes matched the [rational reference](ngp_scan.jl),
including four signed zero cases. All CUDA measurements used an
RTX PRO 4000 Blackwell outside MPI.

The registered coupling, midpoint, drift and primitive tests passed
[4,453 assertions on 6.4.1](r693suite641.txt) and
[4,453 on 6.6.0](r693suite6.txt).

## CPU

[The prior CPU run](r685original.txt) failed 35 of 45 Float32
checks and stopped before Float64. The first correction still
rounded to an adjacent node on a wide Float32 axis. With 16,777,220
cells, spacing 1.5 and x = 25,165,826 the exact quotient is
50,331,652/3. The correct node 16,777,217 cannot be represented
as Float32. The test evaluates the stencil without allocating this
grid. [The revised CPU run](r696cpu.txt) on Julia 1.13.6 at
`7968c3f0` plus the CPU changes passed 2,918 checks, including
272 midpoint and wide-axis checks.

## Reproduction

Resolve each checkout and CUDA.jl release in a separate project.
Use the same single Julia and BLAS thread for every command. From
the root of each corresponding checkout use this directory's
absolute path as `$study`. Use an empty `$records` directory per release.

```powershell
julia --startup-file=no --threads=1,0 --project=$project "$study/device_knot.jl"
julia --startup-file=no --threads=1,0 --project=$prior "$study/replay.jl" write $records
julia --startup-file=no --threads=1,0 --project=$project "$study/replay.jl" read $records
julia --startup-file=no --threads=1,0 --project=$project "$study/device_scan.jl"
julia --startup-file=no --threads=1,0 --project=$cpu test/runtests.jl coupling/ngp_midpoints coupling/deposit coupling/moments coupling/shapes electrons/thermal_exchange
```

For the prior pair study use the original checkout and project.
Logs omit local user paths. Metal and multi-device tests remain open.
