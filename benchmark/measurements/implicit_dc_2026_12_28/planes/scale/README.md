# Retain an independent transverse wave after subtracting a gradient

A 5 × 5 × 3 trial starts with E₃ varying as (L, 0, −L) along z and
E₁ as (a, −a, 0) along z, with no charge. L is a quarter of the
largest finite number. The projection removes E₃ and must keep E₁.
Use amplitudes of 1, 3,000, 6,000, 32,768 and 200,000 times the smallest
positive subnormal. Repeat with L = 0, both precisions and both
two-rank layouts.

Before this correction, [all 20 controls](mpi-probe.txt) at L = 0
passed. With the gradient present the preflight rejected eight trials
and the other twelve lost up to 1,619 subnormal units. The previous
scale followed the original gradient after it had been removed in
scratch. The new bound includes the actual transform input and the
physical mean whenever the unshifted magnitude exceeds the safe limit.
[All 40 trials](sc156probe.txt) now have zero component error. The
separate higher-weight nonlinear rows still include refused solves.

## Commands and cost

Use the [finite-mass setup](../../finite/README.md#reproduction) with
the P18 source through `34eb7b29` before and the scaling change after.
Run mpi-probe.jl with common.jl next to it on two local ranks. Run
mpi-final.jl on two ranks after the change and serial-tests.jl on one
process. The [additional checks](mpi-final.txt) passed 384 assertions
on E, B, J and unchanged raw current. The magnitude check made no new
collective calls. For 1,000 ordinary preflights it used zero allocated
bytes and 0.13–0.16 ms. With rescaling it used 624 bytes per call and
1.05–1.42 ms per 1,000 calls. The [serial suites](serial-tests.txt)
passed 7,226 assertions. The full mpi/pencil_implicit_empic suite
passed [1,347](mpi2.txt), [2,491](mpi4.txt) and [4,779](mpi8.txt) rank-local
assertions on two, four and eight ranks.
