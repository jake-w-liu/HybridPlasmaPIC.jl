# Periodic Yee stability and persistence

Tests ran on the RTX PRO 4000 Blackwell in Windows with Julia 1.13.5
outside MPI. The original probes used the particle certificate as in
`2ccfc79c` on CUDA.jl 6.6.0. The two fixes were tested together on
`b44a7d56` plus the changes to the periodic Yee solver. The first two
6.4.1 test processes stopped before loading CUDA because the recorded
package was missing locally. Reinstantiating the pinned project
restored CUDA.jl 6.4.1 and confirmed a functional device.

## Rounded Maxwell factors

On four cells take dx = 1.2, c = 1.003 and h = 1.1964107676969093.
In exact arithmetic on those Float64 inputs, 1 − hc/dx is positive,
about 6.26 × 10⁻¹⁸. With α = RN(h/(2dx)) and β = RN(hc²/dx),
2αβ − 1 is also positive, about 3.10 × 10⁻¹⁷. The alternating
mode advances by a unit-determinant matrix with trace 2 − 8αβ.
The strict stable range requires 0 < 2αβ < 1.

The [old one-interval result](stability_before.txt) accepted that
step and reached a peak electric field of 64.192 after 32 intervals
starting from zero E and alternating unit Bz. Two subcycles already
rejected the same coefficients. The [public test](../../../test/device/cuda_yee_em.jl)
now rejects both forms and advances the immediately preceding Float64
step size. The full file passed 1,022 checks on
[6.4.1](yfcfl641.txt) and [6.6.0](yfixcfl6.txt).

```text
julia --startup-file=no --threads=1 test/runtests.jl device/cuda_yee_em.jl
```

## Replay before writing

After one charged step on four cells of length 2 with dt = 0.01,
we changed either one endpoint velocity or one stored opening
coordinate by 1/8. The [old writer](writers_before.txt) replaced
a valid file in all eight trials. The reader refused each replacement.
The probe used classical per-particle and relativistic kicks with
either one or two fine intervals.

The new [writer tests](../../../test/device/cuda_yee_origin.jl)
perturb those same quantities with longitudinal correction both off
and on, for both raw files and archives. After each refusal the two
files retain their original bytes. Reverting the edit recovers the
original state. A fresh restore continues identically. The complete
file passed 1,160 checks on [6.4.1](yfsn641.txt) and [6.6.0](yfixsn6.txt).

```text
julia --startup-file=no --threads=1 test/runtests.jl device/cuda_yee_origin.jl
```

## Charge replay

In the [original probe](charge_before.txt) four stationary positive
markers exactly balanced a negative uniform background. Changing the
weights from (2, 2, 2, 2) to (3, 1, 2, 2) left the saved total and
fields unchanged. After loading this state, a subsequent step showed
a Gauss error and continuity error of 1/2 each. The charge guard
checks every closing deposit and, where the opening positions are
available, the opening and intermediate charges as well. The
[method](../../../docs/CUDA_YEE_CHARGE_REPLAY.md) accounts for the
unknown order of atomic additions within each species.

Both initial trials at `1291924a` plus the charge guard rejected all
targeted edits. Two checks per runtime failed because damaged seeds
reached the Gauss inverse or field comparison first, on
[6.4.1](ych1test641.txt) and [6.6.0](ych1test6.txt). Checking seed
charge before the transform now reports the underlying inconsistency.
With the same assertions in place, [6.4.1](ych2test641.txt) and
[6.6.0](ych2test6.txt) each passed 2,309 checks. The
[regressions](../../../test/device/support/cuda_yee_charge_replay.jl)
include attempts to replace valid files, different admissible atomic
orders, repeated slots on two-cell rings and a changed fine charge
between the opening and closing orbits.

A separate [summation experiment](bounds.jl) checks the dyadic total
against direct rational addition and tests both ends of an incoming
interval. It enclosed all [72,928 finite results](ych2bound.txt) from
2,400 input sets. The calculation tests the host bound separately from
the two physical GPU runs.

```text
julia --startup-file=no --threads=1 test/runtests.jl device/cuda_yee_em.jl device/cuda_yee_origin.jl
julia --startup-file=no --threads=1 benchmark/measurements/cuda_yee_replay_2026_12_27/bounds.jl
```
