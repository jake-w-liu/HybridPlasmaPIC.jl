# Endpoint checks with three samples on each axis

A single conjugate Fourier pair gives the derivative at each point
as the difference between its right and left neighbors times k/√3.
Here k is the **stored** positive wave number. This gives a direct
check of both curls, Gauss's law, magnetic divergence and continuity
without transforming the state. All results below are per release on
one RTX PRO 4000 Blackwell, Julia 1.13.6, CUDA.jl 6.4.1 and 6.6.0,
one Julia thread and one BLAS thread outside MPI. Scalar indexing
was disabled. The host references use 384-bit arithmetic on the
stored endpoints after the device computation.

## Electric impulses

The [pulse sweep](pulses.jl) covers both orientations, three
locations and amplitudes 256, 2,048 and 16,384. The length
ratios are 1, 2²⁴, 2⁴⁸ and 2⁶⁴ with no markers, and 2⁴⁸ and
2⁶⁴ with one neutral marker. The wave speed is 2⁻⁴⁴ and the
step is one, with two iterations available. At ratio 2⁴⁸ the
earlier solver recorded zero Faraday error for the second line
at amplitude 2,048. The stored endpoint missed by 3.53504e−13
against a limit of 64ε = 1.42109e−14.

| Device check | Within bounds | Accepted outside bounds | Refused | Logs for 6.4.1 and 6.6.0 |
| --- | ---: | ---: | ---: | --- |
| Earlier policy at `c7240790` | 16 | 68 | 24 | [first](r662power641.txt), [second](r662power6.txt) |
| Direct curls and neutral retry | 34 | 0 | 74 | [first](r664power641.txt), [second](r664power6.txt) |
| Direct curls and divergences | 36 | 0 | 72 | [first](r667power641.txt), [second](r667power6.txt) |

Every refused step left the opening unchanged. Accepted states
survived a zero-duration check. The smaller pulse passes in all
six groups. The [separate representation study](../fields.jl)
still gives 96 valid and 84 refused vacuum pulses per budget,
with 1,114 checks on [6.4.1](r667round641.txt) and [6.6.0](r667round6.txt).
The [weak pulses](../../direct.jl) passed again on
[6.4.1](r667direct641.txt) and [6.6.0](r667direct6.txt).

## Charge and magnetic constraints

In the [moving charge experiment](divergence.jl) the signed
charges at three nodes start at (3j, −3j, 0). After one step
the charges have reversed. A negative marker that travels one
full period cancels the raw midpoint current. Continuity therefore
requires the divergence of the corrected current to equal twice
the initial charge. The experiment uses three cyclic translations
of each of 29 loads. For j = 96 the opening Gauss error reached
402.876ε. For j = 69 the solver reported 256ε for continuity
where the direct check measured 390.498ε.

| Check | Invalid opening accepted | Invalid step accepted | Opening refused | Step refused | Valid steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier [6.4.1](r666div641.txt), [6.6.0](r666div6.txt) | 27 | 19 | 20 | 12 | 9 |
| Revised [6.4.1](r667div641.txt), [6.6.0](r667div6.txt) | 0 | 0 | 44 | 34 | 9 |

The same script checks 180 magnetic openings on rectangular
meshes. The number passing rose from 22 to 43. Every accepted
opening met the 256ε divergence limit. The check sums the signed
wave-number products before enclosing the common irrational
factor. This retains cancellation between derivatives on different
axes. The direct results must pass even when the transform
reported a small residual. If both checks pass the solver keeps
the original report for exact replay. Legacy integrated mean
checks remain binding.

The broader device comparison before the neutral ordering
change below passed 6,961 tests on [6.4.1](r678suite641.txt)
and [6.6.0](r678suite6.txt) across the spectral implicit and
Maxwell suites. Each release passed 240 historical archive
checks ([6.4.1](r678archives641.txt), [6.6.0](r678archives6.txt))
and 68 comparisons at fixed iteration budgets
([6.4.1](r678branches641.txt), [6.6.0](r678branches6.txt)).
These counts overlap the focused checks.

## Neutral tracers

An independent comparison added a single drifting neutral
marker to a weak electric pulse. The grid has three or five
points on its short axis and three on the long axis. The
two precisions, both signs, two positive durations and one
or two iterations give 32 field comparisons. The transverse
magnetic impulse at the neighboring point follows from the
odd-grid Fourier derivative of a single sample. Its magnitude
is h k |E₃| / (2 sin(π/N)), with N the short-axis count.

Giving the inverse priority whenever a marker was present
caused eight refusals and 16 impulse errors of 8.55ε to
19.35ε against ε/8. The initial runs failed 56 of 424
assertions on [6.4.1](r680passive641.txt) and
[6.6.0](r680passive6.txt). With identical proposal order
the two runs of each pair agreed in every field and the
work record. The marker moved by h/128 without changing
velocity or contributing charge or current. A screened
slot receives the opening field before a possible
signed-zero velocity gather. The rejected estimate is
discarded before the inverse. The tracer and charge tests
passed 552 checks on [6.4.1](r683passive641.txt) and
[6.6.0](r683passive6.txt). The pulse sweep still had 36
valid and 72 refused cases per release with no false
acceptances ([6.4.1](r683power641.txt), [6.6.0](r683power6.txt)).
All 68 fixed-budget comparisons also passed on
[6.4.1](r683branch641.txt) and [6.6.0](r683branch6.txt).

## Reproduction

Run from the checkout with a project bound to that checkout.
Use the [earlier instructions](../../README.md#reproduction) for the
archive inputs and the larger sweeps. Compare the two study scripts
at `c7240790` and the revised checkout, keeping the script paths fixed.

```sh
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$PROJECT" "$STUDY/pulses.jl"
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$PROJECT" "$STUDY/divergence.jl"
julia --startup-file=no --threads=1,0 --heap-size-hint=1550M --project="$PROJECT" test/runtests.jl device/cuda_implicit_em_pairs device/cuda_implicit_em_passive
```

The registered test passed 72 checks on [6.4.1](r674pairs641.txt)
and [6.6.0](r674pairs6.txt), including replay, continuation and
rollback. The direct bounds apply only when every axis has three
points. Larger grids still use transform-based certificates.
