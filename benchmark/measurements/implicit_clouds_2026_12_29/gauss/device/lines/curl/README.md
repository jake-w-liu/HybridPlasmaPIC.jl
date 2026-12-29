# A small pulse on a different line from a large field

The vacuum case has a 3 × 3 mesh and only an initial Ez.
One entire line carries a large constant. On a short transverse
line a signed pulse drives a small magnetic response. A single
global reference can erase a difference when a midpoint is
rounded. An unshifted large level on another line can also
contaminate the derivative through the FFT.

[curl.jl](curl.jl) runs the actual nonlinear time step on the GPU,
then reads the proposed fields, including proposals rejected for
Maxwell residuals. For a periodic three-node line the derivative is
the difference of the two neighboring samples times π/(L sin(π/3)).
The independent check applies this formula to the stored endpoints
before taking the midpoint. It measures both Maxwell equations
against the original absolute limit of 64 eps(T).

Each precision and interval policy covers two axis arrangements,
three level locations, two pulse signs, six strengths and six
durations. The nearest measured residual to the limit was more
than 6.47 eps(T) away. Category 8 storage refusals never reached
the Maxwell comparison and are reported separately.

| Precision, per interval policy | Float64 | Float32 |
|---|---:|---:|
| Trials | 432 | 432 |
| Storage refusals in both runs | 0 | 42 |
| Original incorrect admissions | 69 | 66 |
| Original incorrect refusals | 34 | 34 |
| New admissions | 316 | 277 |
| New Maxwell refusals | 116 | 113 |
| New disagreements | 0 | 0 |

Both fixed and prescribed intervals gave these counts on each
CUDA release. The largest admitted residual fell from 1,238.23
eps(T) or less to under 51.60 eps(T). Line references use existing
transform space. The extra pass costs a transform pair and status
read when a component has several varying axes or an unresolved
transverse difference. Saved passing reports survive when the
independent residual passes too. A historical record outside
the tolerance must still be refused.

| CUDA.jl | Original | Corrected | Registered checks |
|---|---|---|---|
| 6.4.1 | [sweep](r530prior641.txt) | [sweep](r530after641.txt) | [4,079](r530suite641.txt) |
| 6.6.0 | [sweep](r530prior6.txt) | [sweep](r530after6.txt) | [4,079](r530suite6.txt) |

Use Julia 1.13.5, one BLAS thread and
`--startup-file=no --threads=1,0 --compiled-modules=existing -O1 --check-bounds=yes`
from the root of each checkout with the package developed locally.
Run outside MPI on a physical NVIDIA device. Call the script by
absolute path with argument `baseline` on the implicit code at
`ef2fcdd2`, then without arguments on this change. The private
worktrees also contained changes to other models. The registered
test command is `test/runtests.jl device/cuda_implicit_em`.
