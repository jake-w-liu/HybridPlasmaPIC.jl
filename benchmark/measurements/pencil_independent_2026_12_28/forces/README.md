# Reusing implicit midpoint force buffers

On a local orbit the opening owner already has one velocity row per
mobile particle. Gather directly into those component offsets in species
order. A routed orbit still gathers by population and returns by ID.
One vector maximum now replaces three scalar maxima for the opening
scales and for every successful residual. Each group saves two reductions.

## Verification

The [two](mpi2.txt), [four](mpi4.txt) and [eight](mpi8.txt) rank runs
of mpi/pencil_implicit_empic passed 1,235, 2,267 and 4,331 assertions
summed across ranks. The added test compares both fields and all
components with the per-species gather, including empty ranks. It
corrupts a single component length on the populated rank, checks
failure before writing there and repeats the gather after repair.
The first test expected the originating error text on the remote
rank too. The rerun checks both the originating cause and the
collective message seen by the other ranks. No implementation
change was needed for that test failure.

## Charged circular wave

Both groups used Julia 1.13.5 with Microsoft MPI on one Windows
workstation, one Julia and BLAS thread per rank, -O1, a 1G heap hint
and bounds checks enabled. A used 78665f11 and B overlaid the three
extension files in this change. The fixed problem has 9³ nodes and
one mobile and one fixed particle per node. Run two groups from
their respective checkouts with the same new shared directory,
using role A or B and setting N to 2, 4 and 8 in turn.

```sh
mpiexec -n N julia --startup-file=no --threads=1,0 --heap-size-hint=1G -O1 --check-bounds=yes --project=ENV benchmark/pencil_implicit_wave.jl ROLE DIRECTORY
```

The three step sizes precede six alternating comparisons in
ABBAABBABAAB order. Each measurement takes eight steps. The driver
reports the largest per-rank cost. [compare.py](compare.py) checks
the errors, energy drift and observed orders in the six force128
logs, then reports [all five cost comparisons](compare.txt).
All printed physics values agreed exactly. The time order of each
component increased from 1.890 to 1.971 under refinement.

| Ranks | Median allocated bytes per step A → B | Median paired change | Median milliseconds A → B |
| ---: | ---: | ---: | ---: |
| 2 | 35,487,941 → 35,237,543 | −0.706% | 97.0 → 84.9 |
| 4 | 26,465,534 → 26,309,762 | −0.589% | 62.6 → 63.2 |
| 8 | 21,898,504 → 21,793,031 | −0.483% | 180.8 → 261.4 |

Allocations decreased in every pair. Process high-water memory
increased. Times varied with concurrent workstation activity,
especially in the eight-rank group which overlapped another MPI run.
These measurements support an allocation reduction only. They do
not establish lower latency, good strong scaling or multi-node
performance.

Run [profile.jl](profile.jl) with two ranks from the B checkout
and give it an empty output directory. The [first](alloc-0.tsv)
and [second](alloc-1.tsv) rank sampled allocations at probability
0.04 in a separate warmed step. The recorded sample sizes include
exact stencil products, final deposition rounding and normalization
of the charge difference. They identify targets for subsequent work.
