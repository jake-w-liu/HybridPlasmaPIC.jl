# Monotone variable intervals at coefficient floors

An independent reproduction on `c3713548` changed only the counts
and times of two accepted vacuum steps. The periodic unit mesh and
response frequency 2⁻⁵¹⁰ require h² times the least normal Float64 to
remain normal. The predecessor of 1 fails, while 1 succeeds. Even at
that lower bound each of the first 2⁵³ steps advances by at least 1.
Claiming an opening of 2⁵³ after 2⁵³ + 1 intervals requires a stall.
The nearest legal later opening advances by two. The plate cases use
mesh width 4. The magnetic coefficient h/8 would be subnormal at
four times the least normal value. Even that duration, with strict
progress, exceeds the forged opening after 2⁵⁴ earlier steps.

Both file formats admitted all three impossible histories and replaced
the live states. See the [failure excerpt](regression641.txt) from the
31-assertion device regression. The fix uses a saturated upper clock
and a strictly advancing lower clock. After a stall the latter moves
one representable value for every remaining interval. This bounds the
possible histories without claiming to reconstruct them.

Run from a CUDA-enabled checkout with Julia 1.13.5 outside MPI on the
RTX PRO 4000 Blackwell. Use one Julia and one BLAS thread.

```
julia --startup-file=no -O1 --heap-size-hint=1100M --check-bounds=yes test/runtests.jl integrators/abstract_integrator device/cuda_implicit_origin device/cuda_implicit_work device/cuda_implicit_yee_em device/cuda_implicit_fixed_charge device/cuda_pec_midpoint device/cuda_pec_origin
```

The isolated fix over `452ec49b` passed 6,469 assertions on both
[CUDA.jl 6.4.1](clk108test641.txt) and [6.6.0](clk108test6.txt).
The tests include rejection without publication, both legal neighboring
histories, continuation and direct Float32 and Float64 clock checks.
No physical run was advanced through 2⁵³ steps.
