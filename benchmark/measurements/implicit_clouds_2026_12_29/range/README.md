# Forces and range retries at the limits of a wide stencil

On a three-cell torus set every axial electric value to the smallest
positive representable number u, with charge 1, mass u and zero weight
for a tracer. A step of 1/4 gives it velocity 1/4. Individually
rounding all TSC or PCS products at the origin gave zero force and
zero reported residual in both precisions. A second case used a normal
mass and a longer step. [Eight tracer impulses vanished](edge.txt).

The implicit gather now marks each component with a subnormal
contribution or intermediate overflow. For N stencil terms it replays
the component if the accumulated value is nonfinite, or if its magnitude
is below N times the smallest normal value and a nonzero contribution
entered the subnormal range. The replay sums the represented tensor
weights times the field values, with a rounding certificate or exact
binary arithmetic. Other components keep the original arithmetic.
The [independent checks](final.txt) include an overflowing intermediate
sum, ordinary cubic tails at a knot and all 24 serial schemas. The
[serial regression](r387cpu.txt) passed 3,160 assertions.

## MPI failure and recovery

A private Newton deposit can exceed the working precision on a single
pencil. The former local exception escaped the nonlinear trial handler.
Now both exchanges finish and the maximum over axial planes also
carries the failure code. All ranks reject the trial before a transform.
An invalid initial iterate leaves the published state intact. A full
directional derivative probe that exceeds range can retry at half the
length, subject to the existing budget. Non-trial deposits keep their
previous errors.

The [two](r387mpi2.txt), [four](r387mpi4.txt) and [eight](r387mpi8.txt)
rank runs passed 3,815, 6,787 and 12,731 rank-local checks. All three
shapes and both precisions exercised charge and current overflow,
the single retry and a moving tracer. The [two-rank](r388write2.txt)
and [four-rank](r388write4.txt) writers and [fresh reader](r388check2.txt)
repeated the six changed-rank histories with the same maximum errors
as the [first implementation](../README.md).

## Offset circular wave

Use two moving populations with opposite charges and a third, fixed
population to make the charge exactly neutral. The wave propagates
along z with two periods in nine cells. On a lattice shifted from the
nodes, the gather of a Fourier mode multiplies its complex amplitude by
G = ∑ wⱼ exp(i k j Δz). Deposition multiplies by its conjugate. The
[reference](wave.jl) evaluates G from integer tables of the weights
at shifts 1/4 and 5/8. For c = 1 the resulting frequency satisfies
ω² = k² + |G₁|² + |G₃|²/2. The fixed-step midpoint advance has phase
2 atan(ω h/2) per step. Comparing with that phase checks the discrete
equations. Comparing with ω h instead measures time convergence.

The Float64 [serial](r387wave.txt) and [distributed](wave_mpi.jl)
runs used step lengths 1/4, 1/8 and 1/16 at fixed mesh and final
time 1. Each process checked 417 assertions. The table reports
extrema over serial and [two](r387wave2.txt), [four](r387wave4.txt)
and [eight](r387wave8.txt) ranks.

| Shape | Time orders | Maximum discrete error | Maximum relative energy drift |
| --- | --- | ---: | ---: |
| CIC | 1.97077–1.99258 | 2.179 × 10⁻¹⁰ | 6.453 × 10⁻¹¹ |
| TSC | 1.97162–1.99280 | 1.418 × 10⁻¹¹ | 1.579 × 10⁻¹² |
| PCS | 1.97295–1.99314 | 1.762 × 10⁻¹¹ | 1.112 × 10⁻¹¹ |

Run `python -B compare.py` for the [reduction](comparison.txt).
The per-step times and maximum allocations per process were measured
on a shared workstation with other jobs active. They do not establish
multi-node scalability.

## Reproduction

Use the [parent instructions](../README.md) with the range changes.
The isolated solver runs used `c056b93f` with the stencil and range
changes. For serial coverage use `test/runtests.jl coupling/shapes
coupling/deposit models/implicit_em`. Run [final.jl](final.jl) in a
fresh process with the CPU test dependencies. Run [wave.jl](wave.jl)
on one process, and [wave_mpi.jl](wave_mpi.jl) on 2, 4 and 8 ranks.
The distributed wave uses process grids 2 × 1, 2 × 2 and 2 × 4.
The [pencil driver](../pencils.jl) and package MPI tests use the same
arguments as in the parent instructions.

## Final dispatch check

The [first replay](r387guards.txt) passed 2,200 checks. An inference
run then identified an overly general private gather signature.
Restricting it to the same particle set, grid and shape as the public
method kept the [2,200 checks](r390guards.txt) and
[3,160 model and coupling checks](r390cpu.txt) green on `4d814a21`
with this repair. The [JET run](r390jet.txt) passed all 26 checks
with zero package reports and 86 external reports. The MPI method
uses the shared stencil directly and its dispatch did not change.
