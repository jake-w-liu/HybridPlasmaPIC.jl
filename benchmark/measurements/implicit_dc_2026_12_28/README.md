# Retaining uniform current and fields in implicit spectral EMPIC

A periodic gradient has zero average. Removing all spatial variation
from a longitudinal field must leave its mean. This also holds when
correcting a longitudinal current between equal endpoint densities.

## A converged zero with the wrong current

On a 3 × 3 × 3 periodic grid with unit spacing, take unit charges
with weights (A, 1, A) and velocities (1, 1, −1) along one axis.
Add fixed opposite charges with matching weights. Take A = 2²⁹ for
Float32 or 2⁵⁸ for Float64 and mass 4096 A. In a step of six the
midpoints traverse one period and the endpoints two. The electric
kick is below half a spacing at unit speed. Both densities vanish.

```text
J = 9 / 27 = 1/3        E₁ = −6 J = −2
corrected work = 6 × 27 × (−1) × (1/3) = −54
```

The [original solve](checks/probe-0.txt) returned zero current and
work in 24 of 36 large-contrast trials across the two precisions,
serial and two-rank layouts, three axes and three translations.
The [field probe](checks/beam-0.txt) lost both means on the same
translations. The deposit was correct. The FFT erased the middle
contribution before deleting the other modes. Newton then saw no error.

The amplitude-32 trials of [the first driver](checks/probe.jl) used mass
2¹⁷. The kick is resolvable, so the uniform orbit above does not apply.
The original solver refused 20 of those 36 cases. That separate
finite-mass convergence question remains open.

## Correction and checks

The implicit solver sums the represented inputs exactly. A change of d
in the zero coefficient shifts the inverse by d/N. The largest physical
amplitude is at least any retained Fourier quadrature divided by N.
When the local spectrum proves the change is within one machine epsilon
of this lower bound, keep the FFT result. Otherwise install the sum
rounded at transform precision with its forward scaling. This rule
does not bound the other coefficients or final inverse rounding.

The [current](checks/confirmed.jl) and [field](checks/verifybeam.jl)
controls use amplitude 32, the original contrast and the highest finite
power of two. They hold mass at 2^(precision+17). All 108 cases per
control passed in the [current](checks/streams-0.txt) and
[field](checks/beams-0.txt) runs. The permanent test also separates
the opposing currents across owners on a 5 × 5 × 3 mesh.

An [unconditional replacement](checks/unconditional-history.txt)
changed the continued field by up to 3.77 × 10⁻¹³ and failed exact
history comparison. The final [reader](dc139newread.txt) and
[fresh reader](dc139newcheck.txt) preserved the saved boundary,
a new checkpoint and continuation exactly against the [previous
writer](dc139oldwrite.txt). This is one two-rank history. Other
trajectories can change with the projection.

## Reproduction

Use Julia 1.13.5, FFTW 1.10.0, MPI.jl 0.20.29 and Microsoft MPI on
Windows with `--startup-file=no --threads=1,0 -O1 --heap-size-hint=1G
--check-bounds=yes` and one BLAS and FFTW thread. Copy [checks](checks)
to a fresh directory and create an empty sibling named `records`.
Run each driver on two ranks from the root of the package under test.

* Run `confirmed.jl streams` and `verifybeam.jl beams`. Rank zero
  also runs the serial controls. The first probes used 2e242b8b
  with the subsequent staged force buffers.
* Run `history.jl oldwrite` with the pencil optimization from 22c6f19d
  over 368f388f. Use the same records for `history.jl newread` and
  `history.jl newcheck` with the correction over 2fc827a7.
* The [serial selection](dc138serial.txt) passed 7,184 assertions in
  models/implicit_em, models/spectral_projection and models/full_pic.
  The mpi/pencil_implicit_empic test passed 1,275, 2,347 and 4,491
  rank-local assertions with [two](mpi2.txt), [four](mpi4.txt) and
  [eight](mpi8.txt) ranks. The adjacent mpi/pencil_empic and
  mpi/pencil_fourier cases passed [1,285 and 580](adjacent/mpi4.txt)
  on their four-rank layout.

## Cost of retaining the global mean

Two independent MPI groups ran benchmark/pencil_implicit_wave.jl
in alternating order ABBAABBABAAB after warmup. A used the history
writer code described above and B used the correction. Run
`python compare.py` to reproduce [the differences](cost.txt).

| Ranks | A step ms | B step ms | Median paired time ratio | Median paired allocated byte ratio |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 53.73 | 55.99 | 1.049 | 1.010 |
| 4 | 104.06 | 98.09 | 1.003 | 1.023 |
| 8 | [42.54](dc140A8.txt) | [51.56](dc140B8.txt) | 1.313 | 1.045 |

Of twelve printed physical lines, ten differed on two ranks, four on
four ranks and all twelve on eight ranks. The largest changes in
continuum and Cayley errors were 3.56 × 10⁻¹² and 5.81 × 10⁻¹². All original wave checks passed
with orders between 1.890 and 1.971. The additional mean reduction
has a measurable allocation cost. Timing varied substantially under
concurrent workstation load. The eight-rank groups had paired time
ratios from 0.996 to 1.535. The [one-group runs](separate/README.md)
measure later revisions with the additional transverse projection and
weak-kick corrections.
