# Axial and transverse fields in one Maxwell inverse

For a wave depending only on coordinate d, the curl has zero d
component. Both longitudinal inputs pass unchanged through the vacuum
block. Any sum of longitudinal waves on their respective axes and
constants is also unchanged. This includes Cartesian charge waves with
a uniform guide field. There is no amplitude threshold in this test.

A gradient-only shortcut left a failure when transverse forcing was
present. [Serial measurements](r600original.txt) show up to
1.156 × 10¹⁴ relative error in a weak axial row. The separate
[two-rank control](r600prer2.txt) reached 9.885 × 10¹³. A small
absolute residual can hide this error.

## Verification

[Mixed inputs](mixed.jl) alternate strong electric and magnetic fields
and include a known transverse response. After the change all
[20 serial inputs](r600corrected.txt) retained both axial fields exactly
and satisfied the transverse bound. The [registered implicit tests](r600serial.txt)
passed 2,789 assertions.

The [rank driver](pencil_mixed.jl) uses the same bound of 64 machine
epsilons for the transverse solution. [Pure axial inputs](../pencil_axis.jl)
also include a transverse field that is constant within each pencil but
jumps at an ownership boundary. Its magnetic response must exceed 0.001.
Each rank classifies local variation and intersects its admissible axes
with those of every other rank. For each remaining possibility the
global maximum and minimum must agree on each transverse plane. This
checks the pencil boundaries before bypassing any transforms.

| CPU ranks | Original | Only gradients preserved | Both kinds of input | Registered assertions summed across ranks |
|---:|---|---|---|---:|
| 2 | [original](r594r2.txt) | [gradients](r597r2.txt) | [combined](r600r2.txt) | 4,896 |
| 4 | [original](r594r4.txt) | [gradients](r597r4.txt) | [combined](r600r4.txt) | 8,674 |
| 8 | [original](r594r8.txt) | [gradients](r597r8.txt) | [combined](r600r8.txt) | 16,230 |

The first two columns retain only the axial sections of their runs.
Both later implementations preserve the pure axial rows exactly across
60 cases. The combined implementation also preserves the axial response
with transverse forcing in all 60 further cases. Each case is global.
The last column counts separate rank-local assertions in the registered
MPI test. The combined logs also contain the cold-sheet experiment.

## Contamination of transverse modes

Skipping only the inverse transform of the longitudinal rows still
allowed numerical off-axis modes from the forward transform to enter
the transverse response. The [first timing pilot](pilot.txt) failed eight comparisons
against the previous transverse bits on 9 × 11 × 13. Keeping the forward
transform restored those bits. To resolve which result was right,
[modal.jl](modal.jl) uses an independent 192-bit real trigonometric
collocation solve from the represented samples. Each case repeats
without the axial inputs. The error scale is the larger of the drive
and the peak magnitude of the reference response.

The four controls in the [run record](r603modal.txt) are the original
inverse from 7779262b, the retained forward transform, the omitted
forward and inverse transforms, and the revised package. The first
two changed the transverse result in 160 of 256 cases. The last two
eliminated that dependence. Maximum scaled errors fell from
1.1155 × 10⁸ to 3.577 × 10⁻⁷ in Float32 and from 2.533 × 10¹⁴ to
7.772 × 10⁻¹⁶ in Float64. The separate classifier covered 17,173
combinations of constant, singleton, axis and corner support.

## Cost and limitations

The [timing driver](rebench.jl) alternates the order of nine batches
of warmed inverse applications with the same data and plans. All
84 comparisons had zero Julia allocation in both implementations.
The median ratio of revised to original batch medians was 0.656 for
purely longitudinal lines and 0.216 for the corresponding multidimensional
inputs. Strong and weak mixed inputs in multiple dimensions gave 1.020
and 1.063. Oblique data gave 1.078. The packed weak Float32 case on
9 × 11 × 13 exceeded 1.5. Seven repeats each at 9 and 144 calls per
batch gave median ratios 1.992 and 1.863. A separate probe also detected
a transfer between the two transverse polarizations. The [paired inverse](polarization/README.md) subsequently
resolved both issues. The extended suite keeps the four historical
controls and adds the paired solver as a fifth comparison.

## Reproduction

Use Julia 1.13.5 with `--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`
and one BLAS thread in an environment pointing to the tested checkout.
Run [suite.jl](suite.jl) from its checkout root for the dense reference,
classifier, [three historical controls](controls.jl) and repeated
timings. Run [mixed.jl](mixed.jl) with the argument `assert`. For MPI
run each pencil driver with `--assert` using 2, 4 and 8 processes,
PencilArrays, PencilFFTs and MPI. The measured host used MS-MPI
and a Core Ultra 7 265K. Original runs without these arguments report
the discrepancy before imposing exact preservation.

[verify.py](verify.py) recomputes the [summary](summary.txt) with the
Python standard library. Paths and trailing spaces have been removed
from the logs. This comparison covers one host and the spectral vacuum
block. It does not establish multi-node scaling or accelerator behavior.
