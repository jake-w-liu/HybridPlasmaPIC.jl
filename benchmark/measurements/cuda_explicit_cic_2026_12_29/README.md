# A nonzero CIC displacement can round to a node

Place opposite charges at zero and x in a cell of length dx.
Choose exact powers of two so that x/dx rounds to zero, but
w x/dx² at node two is normal. The other axes have unit spacing.

| Type | x | dx | w | Charge density at node two | Weighted scalar |
|---|---:|---:|---:|---:|---:|
| Float32 | 2⁻¹²⁰ | 2⁴⁰ | 2¹⁰⁰ | 2⁻¹⁰⁰ | 2⁻⁶⁰ |
| Float64 | 2⁻¹⁰⁰⁰ | 2¹⁰⁰ | 2⁹⁷⁰ | 2⁻²³⁰ | 2⁻¹³⁰ |

The earlier resident solver returned zero in all six cases and
restored each incorrect charge. Public scalar deposition and
gather also returned zero on either side of the seam. The device
now refuses a nonzero displacement whose CIC coordinate vanishes.
The pair source applies the same rule during host replay. This
retains representable small weights. With compensated Float32
hybrid coordinates the contribution remains representable in a
wider chart and is retained.

| CUDA.jl | [Earlier behavior](loss.jl) | [Integrated checks](verify.jl) |
|---|---|---|
| 6.4.1 | [measurements](r526prior641.txt) | [6,221 passes](r526combined641.txt) |
| 6.6.0 | [measurements](r526prior6.txt) | [6,221 passes](r526combined6.txt) |

The four registered files account for 2,968 checks. The additional
[range controls](controls.jl) cover D1–3, both charge policies,
unchanged state and the two Float32 coordinate policies. The
[line and orbit references](discrete.jl) include 192-bit sine sums
for CGL, a 25-step oblique electrostatic mode with two half kicks
per step and synchronized scatter and gather. For the warmed
electrostatic advances both versions measured zero allocated
device bytes. Standalone public scalar scatter plus gather used
4,160 device bytes at 257 markers and 19,580 or 35,000 at 4,112
markers in Float32 or Float64, respectively.

## Position rounding

The original additional [continuum comparison](continuum.jl)
[missed twice on 6.4.1](continuum641.txt). The discrepancies from
the unrounded displacement in the Float64 case were 2.206e-14 and
5.067e-15 at 25 steps, above 16 eps(T). Both remain visible in the
integrated logs. The rational reference separately follows the
specified rounding of every velocity half kick and stored position.
All 1,547 position and velocity pairs agree exactly. After removing
the position summation roundoff the two errors are 6.21e-20 and
6.96e-20, below the same limit. The direct continuum misses remain
part of the record.

Use Julia 1.13.5 with one BLAS thread on the RTX PRO 4000 Blackwell,
outside MPI, with scalar indexing disabled, cuFFT and the relevant
CUDA.jl project. From each checkout root run the drivers by absolute
path with `--startup-file=no --threads=1,0 --compiled-modules=existing
-O1 --check-bounds=yes`. Run `loss.jl` on the explicit solver code at
`ef2fcdd2` and `verify.jl` on this revision. The independent analyst
also ran the continuum test in a private working tree with the CIC
and CGL changes. Its archived log includes the preceding testsets.
