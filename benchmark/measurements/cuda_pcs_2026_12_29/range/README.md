# Individual cubic weights near underflow

With unit spacing the outer cubic weight on the right of a marker
at r in [0, 1) is r³/6. Consider an otherwise zero field with value
w at the corresponding node. Gathering a scalar and depositing a
source of size w at that node must both give w r³/6.

[Original results](original.txt) from 2c799854 show the limits of
the represented-weight contract. At r = 2⁻⁵⁰ in Float32 with w =
2¹⁰⁰, the expected 1.4802974 × 10⁻¹⁶ became zero. At 2⁻⁴⁹ the
result was 50% high. At r = 2⁻³⁶⁰ in Float64 with w = 2⁹⁷⁰ a
representable 1.2839533 × 10⁻³⁴ became zero. At 2⁻³⁵⁷ it was
25% low. The same lost term was visible on each side of the seam
and on a three-dimensional plane.

An electrostatic example uses a positive marker and a compensating
negative marker at the origin. Only the positive marker reaches
the measured node. The missing charge survived save and restore.
Stationary species in the implicit electromagnetic solver also
admitted the lost Float64 term. The signed-bin charge sum already
rejected the nonzero Float64 subnormal at r = 2⁻³⁵⁷.

[probe.jl](probe.jl) prints samples or error strings and exact-rational
targets. The [first trial](first_trial.txt) recovered the Float32
samples and rejected unresolved Float64 coefficients before publication.
It evaluated the wide cubic even at an exact knot. The final implementation
also skips that work at zero, checks the compensated local distance
and tests a three-axis product below the signed-bin limit.

## Cost

[paired.jl](paired.jl) compares the original and revised resident
gather on the same inputs, including exact knots. The test uses
65,537 markers and alternates execution order over 33 pairs of
16 launches. Every output matched its original bit for bit on these
inputs. Every timed block reported zero device allocation.
[samples.csv](samples.csv) records per-launch microseconds and
allocation per 16 launches. [cost.csv](cost.csv) reports the separate
medians and the median of the paired ratios. The measurements ran
on a shared RTX PRO 4000 Blackwell.

On CUDA.jl 6.4.1 the Float32 PCS median paired ratios were 1.003 in
D1 and 1.063 in D3. D3 used 62 registers compared with 56 for the
original. Float64 PCS gave 1.056 in D1 and 1.008 in D3. Control
CIC ratios ranged from 0.967 to 1.029. The first CUDA.jl 6.6.0
trial gave 1.200 and 1.060 in Float32, with the extra wide cube
at zero. The two builds have different launch costs.

Set HPIC_PCS_OLD to an extracted git archive of 2c799854.
Run both scripts from the checkout root in a CUDA environment pointing
to the revision being measured. Use Julia 1.13.5 with
`--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --heap-size-hint=1500M`
and one BLAS thread. The original and first trial probes used
CUDA.jl 6.6.0. [check.py](check.py) reproduces the [paired medians](checked.txt).

## Regression checks

The [first trial on 6.6.0](first6.txt) passed 6,371 device checks.
Its combined process exited with a failure in the preceding center-only
Landau study. Those physical controls remain separate from these tests.

The final kernels passed 6,373 assertions on each of
[6.4.1](candidate641.txt) and [6.6.0](r601pcs6.txt). The five device
files cover Cartesian coordinates, particle coupling, electrostatic
replay, implicit substeps and primitives. The second log also includes
the public probe. The tests ran on one RTX PRO 4000 Blackwell outside
MPI. Earlier records with missing charge can fail reconstruction.
The schema is unchanged.
