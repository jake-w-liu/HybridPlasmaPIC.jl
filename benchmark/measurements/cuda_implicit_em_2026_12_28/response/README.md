# Coupled response, mean current and Maxwell curls

All runs used Julia 1.13.5 on one RTX PRO 4000 Blackwell outside MPI.
The baseline for the oscillators is `5d467ca5`. The candidate includes
the endpoint force check from `7788efed` and the new fixed-step schema 2.

## Mean electric oscillation

With uₛ the initial transverse velocity and nₛ the mean number density,
J₀ = Σ nₛ qₛ uₛ and ω² = Σ nₛ qₛ²/mₛ over mobile species. At zero
initial electric and magnetic field the midpoint rotation after N
steps has angle θ = 2N atan(hω/2). Then E = −J₀ sin(θ)/ω and
vₛ = uₛ + (qₛ/mₛ) J₀ (cos(θ) − 1)/ω². The solver now uses this
response for the proposal for every collection. The full residual
retains the original tolerances.

[response.jl](response.jl) compares 20 steps on five nodes at h = 1/8.
Errors are absolute differences divided by eps(T). The velocity
column gives the maximum across species. Other cases include near
cancellation, a fixed neutralizer and six populations in two batches.

| Configuration | Velocity trials | Field error | Velocity error |
| --- | ---: | ---: | ---: |
| Float64 split, old | 121 | 614.375 | 346.625 |
| Float64 split, new | 40 | 0.0625 | 0 |
| Float32 split, old | 59 | 0.07925 | 36.40593 |
| Float32 split, new | 40 | 0.20425 | 0.09407 |
| Float64 unequal masses, old | 120 | 78.625 | 106.5 |
| Float64 unequal masses, new | 40 | 0 | 0 |

In Float32 the split case now follows the single population, including
its slightly larger field error. Across eight new cases the maximum
errors stayed below two spacings for both observables. Trial counts
alone do not establish a proportional reduction in wall time.

## Two lost differences

On three nodes a = 0.05 × 2³⁶ and nextfloat(a) have the same rounded
product with 3. Using a for the current and nextfloat(a) for the
initial E, h = 1 should leave a field of 4.76837158203125 × 10⁻⁷.
The earlier computation gave zero. Both new runs recovered the
difference and kept the uniform projected current equal to the raw one.

On a three-point line with fundamental wavenumber √3 the derivative
at node j is f[j+1] − f[j−1]. Opposite changes of one spacing can
disappear when both midpoints round to the same guide field. The
[device test](../../../../test/device/cuda_implicit_em.jl) checks both
choices of field. The computed Ampère or Faraday residual is 1/64
within one spacing at unity. The default solve rejects the update
without changing the state. A separate control requests a larger
tolerance to measure the rejected residual.

## Verification and compatibility

The [6.4.1](mp272641.txt) and [6.6.0](mp2726.txt) focused suites each
passed 2,396 assertions. The two-trial uniform step transferred 4,040
bytes with 94 kernels. [Independent checks](independent.jl) use a
complex matrix solve for oblique Maxwell modes, a magnetized orbit,
complementary weights, changed inventories and warm allocations.
The 96 measured steps on 9³, 17³ and 33³ meshes per CUDA version
used zero new device bytes.

[Legacy producers on 6.4.1](mp279prior641.txt) and [6.6.0](mp277prior6.txt)
wrote 72 files each. The [6.4.1 reader](mp279after641.txt) and
[6.6.0 reader](mp279after6.txt) each passed 1,026 assertions including
372 for schema 1. Each recovered 36 initialization files and 24 valid
one-step files exactly. The 12 remaining one-step files per version
violated the independent endpoint force or curl bounds. Every rejection
preserved the destination. A preliminary driver named its enclosing
module Matrix, shadowing the Julia type in the independent checks.
Both final runs used a distinct module name.

Every dimension and precision combination of the circular wave used
initialization, step one and step two. [Old 6.4.1](mpcr275legacy6.txt)
and [old 6.6.0](mpcr275legacy641.txt) files from `7788efed` restored into
the other runtime and took exactly the original next step. The same
comparison passed on new [6.4.1 files](mpcr275read6.txt) and
[6.6.0 files](mpcr275read641.txt). Each direction and schema passed 252
checks covering 36 raw or archive restores. New writers passed 108 each
on [6.4.1](mpcr275write641.txt) and [6.6.0](mpcr275write6.txt).

## Reproduction

From the repository root set `$study` to this directory. Use one
OpenBLAS thread and a project resolving the selected revision and
CUDA.jl. Use a fresh directory per writer. For the legacy comparison
write with the earlier project and read using the same CUDA version.
For the wave comparison run the reader with the other CUDA version.
The final argument selects the expected schema. The old wave writer
uses the original two-argument script.

    julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --project="$project" "$study/checks.jl"
    julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --project="$project" "$study/response.jl"
    julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --project="$project" "$study/independent.jl"
    julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --project="$old" "$study/legacy.jl" write "$legacy"
    julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --project="$project" "$study/legacy.jl" read "$legacy"
    julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --project="$project" "$study/../cross.jl" write "$wave" 2
    julia --startup-file=no --threads=1,0 -O1 --check-bounds=yes --project="$other" "$study/../cross.jl" read "$wave" 2
