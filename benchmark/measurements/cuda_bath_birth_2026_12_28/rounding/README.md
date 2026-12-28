# Finite source clocks and coefficients on the GPU

For (2⁵⁴−1)/(2⁵⁴+1), dividing two already rounded integers gives 1.
Rounding once gives the preceding Float64. At time one the former
creates a pair one interval early. Using the same ratio as the binding
energy with a unit photon also used to suppress a positive recoil.
At Float32 precision, the duration 1 + 2⁻²⁴ + 2⁻⁵⁴ is just above the
midpoint. A Float64 intermediate puts it on the tie. The updated code
keeps the input until rounding to the requested precision.

[Bracket tests](bracket.jl) passed [14 of 20 before](gb295before.txt)
and [20 of 20 after](gb295after.txt) the conversion change. The
[independent run](independent.txt) and [reader](independent_read.txt)
exercise bath, photon, interval and restart paths.

## Reproduction on one device

Use Julia 1.13.5 from the project root, one OpenBLAS thread, no MPI
launcher and `--startup-file=no --threads=1,0 --check-bounds=yes -O1 --heap-size-hint=1G`.
Develop the project into each pinned CUDA test environment. The paired
runs used `f3350347` with the eight implementation and test files of
this change on an RTX PRO 4000 Blackwell with CUDA runtimes 13.4 and 13.5.

| Invocation | CUDA.jl 6.4.1 | CUDA.jl 6.6.0 |
| --- | ---: | ---: |
| [inputs.jl](inputs.jl) | [18,256](gb307641.txt) | [18,256](gb3076.txt) |
| [run.jl](run.jl) write DIR | [10,216](gb319write641.txt) | [10,216](gb315w6.txt) |
| run.jl read DIR | [144](gb319read641.txt) | [144](gb319read6.txt) |
| run.jl cross OTHER_DIR WRITER_VERSION | [288](gb319cross641.txt) | [288](gb319cross6.txt) |

Run each row in a new process. Use a separate directory per writer.
The first driver includes 8,664 comparisons against a 256-bit quotient
and the hardware growth, Yee and hybrid tests. Its initial invocation
lacked the test support module and was rerun with that import.
The second checks input boundaries (2,686), stock and aliasing (96),
independent physics including direct transforms, kicks, work and random
counters (7,302), resources (72) and file creation (60).

Both file formats cover two sources in D1–3, both precisions, changed
destination counts and two further steps. The same-version reader
compares the entire snapshot. Running it across versions failed 72
comparisons because the runtime records the active CUDA and cuFFT
package versions. The separate cross-version driver verifies the two
writer strings and compares every field including the two reader
strings. All physical state and history matched exactly.

## Resident costs after growth

At 257, 4,097 and 65,537 births per species, the 48 Float64 or 56 Float32
pointers were unchanged, measured device allocations were zero and live
device bytes before and after the 24 steps agreed. The first combined
run saw live bytes fall from 304,732 to 84,004 when earlier fixtures
were reclaimed. Collecting and synchronizing after the oracle run
isolated these fixtures before taking the baseline. The equality check
is unchanged. The six 12-step averages spanned 54,784–60,123 host bytes
and 0.778–1.848 ms on 6.4.1, and 29,552–33,748 bytes and 0.700–3.111 ms
on 6.6.0. Timings on the shared GPU do not establish a speedup.
