# Charge and current on strong uniform streams

On nine cells of width 1/32 a beam at speed 36 completes 128 turns.
A compensating background cancels its charge. A weak pair initially
shares a node. Only its positive member moves one cell. In binary64 ε
the two charge changes are −96,256 and +96,256. The uniform part of
the strong current has zero divergence.

The [original run](baseline.txt) reported integrated continuity
194.1423 ε, below the 256 ε limit. [Independent differentiation](exact.py)
gave 469.04637 ε. The odd trigonometric matrix and direct transform at
95 decimal digits agree. Gauss and Ampère errors in the same units
were below 10⁻⁹ and 15. The new check reuses the centered endpoint
transform pair for the current. The [first repeat](r441scan.txt) on
CUDA.jl 6.6.0 accepted 688 of 2,880 cases, down from 692. The largest
independent residual was 256 ε. The 120 Maxwell refusals were unchanged.
This scan checks admitted states. A separate comparison is needed
for false refusals.

## Electrostatic cancellation

Opposite integer-node TSC sheets with weights 2⁶⁵ must cancel. The
earlier solver admitted a unit background and a zero represented
mean in place of the prescribed unit mean on alternating sheets.
The candidate rejected both. With unit spacing and duration, two
additional half-weight sheets carrying the same current give a net
face impulse of ±1/8. [Exact dyadic arithmetic](signed.py) and
[physical data](r441old.txt) show the loss to zero. Carrying signed
remainders recovers both impulses and the corresponding field work
in the [updated run](r443new.txt). The represented kinetic change of
these very heavy particles remains zero. The particle and total energy
defects are still reported.

The [6.4.1](r441foc641.txt) and [6.6.0](r441foc.txt) targeted runs
each passed 29 spectral and 28 electrostatic assertions. The broader
[6.4.1](r443f641.txt) and [6.6.0](r443f.txt) runs passed 5,550 each,
including both groups, Maxwell, implicit Yee, fixed charge and other
resident models.

## Resource comparison

At 257 and 1,025 cells with four particles per cell, the [old](r443old.txt)
and [new](r443new.txt) CUDA.jl 6.6.0 traces had identical copy counts
and sizes. Electrostatic steps downloaded 1,640 bytes and spectral
steps 4,032 bytes. Both uploaded eight bytes. These uniform oscillators
exercise the usual step. A nearly uniform varying current incurs the
extra centered check. After 20 steps the largest field, velocity or
charge error was below 5.53 × 10⁻¹¹ for ES and 1.39 × 10⁻¹⁷ for EM.

The first comparison exceeded 1.5× on ES step and setup at 257 cells
(2.408 and 1.932) and EM diagnostics at 1,025 cells (2.208).
In the [alternating](r464before.txt) [repeat](r464after.txt) we
took 13 pairs of blocks after warmup, changing the leader each round
and verifying a 20-step result and exact restore every time. Each block
measures five setups, five steps, 13 diagnostic calls, three saves
and three restores. The largest ratio of medians was 1.475 and the
largest median of paired ratios was 1.401 over all 20 comparisons.
Setup now initializes a 720-byte device mean accumulator. The ES
step added 2,464 and 2,656 median host bytes with unchanged device
allocations. [Full reductions](results.txt) include both trials.
Shared GPU and host activity limit timing precision.

## Reproduction

Use the CUDA extension and device tests at `536097f4` as reference.
The private project used `6c7b2b34` for the rest of the package.
The candidate adds both changes above. From each source root run
Julia 1.13.5 outside MPI with one Julia and BLAS thread, bounds checks,
`-O1 --startup-file=no --compiled-modules=existing`, a project resolving
that checkout and the chosen CUDA version. Use absolute paths to these
scripts. [scan.jl](scan.jl) takes `before` or `after`. [full.jl](full.jl)
runs six device files. [cost.jl](cost.jl) alone runs the unpaired
study. For [paired.jl](paired.jl) start cost.jl in both roots with
`before DIR` and `after DIR` respectively, using the same empty directory.
Run exact.py with mpmath, signed.py and [compare.py](compare.py)
with Python 3. Captured paths are shortened.
