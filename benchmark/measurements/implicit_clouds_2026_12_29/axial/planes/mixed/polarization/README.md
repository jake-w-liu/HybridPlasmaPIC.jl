# Isolating the two transverse Maxwell polarizations

## A failure through the public step

Consider variation on axis d. With cyclic axes d, t, r, a pulse Eₜ
drives Bᵣ. Adding a uniform Bₜ must leave it uniform and Eᵣ zero.
On a nine-cell line with c = 2 and h = 1/4, a Float64 guide of
2⁻¹⁰⁰ changed to values between −3.205 × 10⁻²⁷ and 2.354 × 10⁻²⁷
despite a magnetic residual of 4.164 × 10⁻¹⁷. All eight [public
controls before correction](r605pre.txt) showed leakage in at least
one output. The previous axial repair in b0e364f9 protects E_d and
B_d. These transverse rows belong to different polarizations.

The [two-rank control](r605prer2.txt) failed 112 of 576 checks on each
rank. Its log retains the measured global errors, failed expressions,
evaluations and summaries from the failed MS-MPI launch. No comparison
limit was changed.

## Inverse

For an exactly repeated line the two transverse subsystems are (Eₜ, Bᵣ)
and (Eᵣ, Bₜ). Pack one subsystem at a time as z = E + i R B, with R
the preconditioner's field ratio. Use a = h c k_d / 2 for the first
pair and its negative for the second. The inverse for each Fourier mode
is

    z_out(k) = [z(k) + a conj(z(−k))] / (1 + a²).

Using the two factors of 1/hypot(1,a) avoids forming a². Constant
pairs are copied. The separate-spectrum path for extreme field scales
retains its range checks. Both paths discard fictitious off-axis modes
only after checking exact equality across all transverse planes.

For pencils the plane agreement test already provides all samples of
the line to every rank. Each rank uses transient one-dimensional
buffers for the packed pairs. This avoids exchanging opposite modes
between ranks. Only owned cells are written. Generic multidimensional
inputs still use the distributed transforms.

## Evidence

The [two-pair reference](pairdense.jl) solves a real trigonometric
collocation problem at 192 bits, starting with the actual represented
samples. Each polarity is repeated alone. The maximum absolute error
is divided by the larger of the driving amplitude and the reference
peak. The limit is 64 machine epsilons. The response must also be
bitwise equal with and without the independent pair.

| Experiment | Float32 maximum scaled error | Float64 maximum scaled error | Responses changed by other pair |
|---|---:|---:|---:|
| [Serial before](r605pre.txt) | 8.15 × 10⁷ | 1.41 × 10¹⁴ | 76 / 192 |
| [Serial after](r605polar.txt) | 1.79 × 10⁻⁷ | 3.77 × 10⁻¹⁶ | 0 / 192 |
| [Two ranks before](r605prer2.txt) | 1.07 × 10⁸ | 2.24 × 10¹⁴ | 56 / 192 |
| [Two](r605r2.txt), [four](r605r4.txt) and [eight](r605r8.txt) ranks after | 2.39 × 10⁻⁷ | 5.43 × 10⁻¹⁶ | 0 / 480 |

The [pencil probe](pencil_polar.jl) uses analytic harmonics on 9³
and 9 × 11 × 13 grids, all three orientations and both packing
policies. The MPI results include 30,304 rank-local registered
assertions, 1,119 cold-sheet assertions per rank and the axial and
mixed controls. The [serial model tests](r605serial.txt) passed 2,819
assertions. The [line study](r605sheets.txt) and [3D serial study](r605sheet3d.txt)
repeated all 5,103 and 1,119 cold-sheet checks, respectively.

## Warm inverse cost

The [original timing procedure](../README.md) compares each method with
the inverse from 7779262b. With a weak packed Float32 pulse on 9 × 11 × 13,
the median time ratios at 9 and 144 applications per batch fell from
1.992 and 1.863 to 0.240 and 0.237. The maximum of the 84 primary ratios
fell from 1.963 to 1.125. Oblique cases retained a 1.103 median ratio to
the original. All 140 serial comparisons including repeats allocated
zero bytes on warm calls. No distributed throughput or crossover
claim follows from these serial measurements. The plane check and
replicated one-dimensional scratch have separate communication and
allocation costs.

## Reproduction

Run the [public step](polar.jl) and dense reference together via
[serial.jl](serial.jl) with argument `assert`. The baseline omits
this argument to record the failures of isolation. Run the
[extended suite](../suite.jl) for the four historical controls and
the new production comparison, keeping the former assertions.
Launch [pencil_polar.jl](pencil_polar.jl) on 2, 4 or 8 CPU ranks.
All invocations start at the checkout root with Julia 1.13.5,
one BLAS thread, `--threads=1,0 --startup-file=no --compiled-modules=existing -O1 --check-bounds=yes`
and the project pointing to that checkout. The runs used MS-MPI
on one Core Ultra 7 265K. [verify.py](verify.py) reproduces the
[summary](summary.txt) from logs with local paths removed.
