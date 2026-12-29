# Independent endpoint curls on serial grids and CPU pencils

The stepper accepted a three-point pulse above its Maxwell tolerance
when a nearby line carried a much larger transverse level. One offset
per component cannot remove that level independently for two different
derivatives. Centering the rounded midpoint by line still missed four
cases. When a line is shifted, the final check now restores the remainder
of the endpoint sum before differentiation. The particle midpoint and
the original checks are unchanged.

[Direct comparison](direct.jl) uses two MS-MPI ranks on one host, Julia
1.13.5, MPI.jl 0.20.29, one thread per rank and no CUDA extension.
It reconstructs the physical endpoints, forms their midpoint at 256
bits and applies the three-point trigonometric derivative with
coefficient π / (L sin(π/3)). The reference calculation uses no
library FFT, reported residual or stored midpoint. The vacuum step
lasts one time unit. Each axis pair, precision and field has 48
patterns at absolute tolerance 64 eps(T) with zero relative tolerance.

| Check | Accepted | Above limit among accepts | Refused at final check | At or below limit among refusals |
| --- | ---: | ---: | ---: | ---: |
| [Original](r558r550r2.txt) | 2,558 | 866 | 0 | 0 |
| [Shifted midpoint only](r558r553r2.txt) | 1,696 | 4 | 862 | 0 |
| [Endpoint sum remainder](r558r558r2.txt) | 1,692 | 0 | 866 | 0 |

Of 2,688 trials per build, 130 stopped earlier in the nonlinear solve
and give no final decision. The peak reached 15.47 times the limit.
After repair the largest accepted ratio was 0.605 and the smallest
rejected ratio 1.209. This covers serial 2D and 3D plus distributed 3D.
The [serial regressions](r556serial.txt) passed 2,667 assertions. See
[magnetized pairs](../magnetized/README.md) for the separate moving
plasma and restart checks.

Run from the checkout root with the package, test and pencil dependencies
active. Set `HPIC_CURL_STAGE=candidate` and invoke
`mpiexec -n 2 julia --startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes --project=<environment> <absolute-path-to-direct.jl>`.
Use `HPIC_CURL_STAGE=before` with the original CPU solver at 62005c89.
The intermediate development build returned the divergence line shift
directly from `_implicit_em_curl_line!`. The candidate used c4ccdbaa
with this CPU solver and its tests. Run `test/runtests.jl models/implicit_em`
for the serial selection. [verify.py](verify.py) rebuilds the
[counts and extrema](summary.txt) from the two-rank records.
