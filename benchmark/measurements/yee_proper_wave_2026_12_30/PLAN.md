# Relativistic oblique Yee wave on a periodic lattice

## Contract frozen before generating the first solution

Target P18 G3–G6 and G9 on the serial Float64 2D and 3D Yee solver with
a pair of moving populations, unequal orbit counts and no stationary
background. The parent source is 140b71ca. This extends the two- and
three-dimensional transverse test in benchmark/implicit_yee_em_mode.jl.
The experiment tests the relativistic discrete gradient and the complete
field and particle update. The checkerboard fixes a mesh eigenmode. It
cannot establish mesh convergence, sampling noise or backend performance.

Use a periodic two-cell grid on each axis with spacings (1, 2, 1/2),
tensor cloud half-widths (3/8, 3/2, 1/8) and light speed 1/2. For 2D
suppress the last coordinate. Set the initial electric field to
Ez = 2 σ where σ = (−1)^(i+j), with all other fields zero. Load a
unit-density electron population with (q,m) = (−1,1) and a positive
unit-density population with (q,m) = (1,2). Use a full lattice of
resting markers for each, weight equal to cell volume. Each sits on
an x,y node. In 3D the electron columns with σ = +1 and −1 begin
1/32 above or below z faces respectively. The positive columns use
the opposite offsets. Both populations cross both seam directions.
Use one orbit leg for the electrons and two for the heavier population.
Each leg sees the same field midpoint.

## Independent reduction

The Nyquist nodal electric gather averages 1−2|x|/dx against a triangle
of mean absolute coordinate a/3. Hence S = (1−2aₓ/3dx)(1−2aᵧ/3dy)
= 3/8. Adjacent half-edge magnetic basis weights have opposite signs,
so the magnetic force cancels. At fixed x,y all z markers in a column
translate together, retaining the full periodic scatter on each edge
and node. Therefore charge stays zero, each field has the same σ, and
a scalar integrated electric amplitude A determines all proper velocities
and magnetic fields. With κₓ = 2, κᵧ = 1 and W = c²(κₓ²+κᵧ²) = 5/4,
the amplitudes obey

    A' = E,       A(0) = 0,   E(0) = 2
    B = (κᵧ A, −κₓ A, 0),    uₛ = qₛ S A / mₛ
    γₛ = sqrt(1 + (uₛ/c)²),  zₛ' = uₛ / γₛ
    E' = −W A − J,           J = S Σ qₛ zₛ'

For midpoint time integration the work gradient on one leg is
V = (u₀+u₁)/(γ₀+γ₁). A leg advances u by exactly the same amount
as its siblings. Since V Δu = c² Δγ, the average of the leg velocities
telescopes to the same quotient over the full interval. At Δu = 0
the constant velocity gives the same result. Thus the scalar residual
for A₁ is

    2(A₁−A₀)/h − 2E₀ + h [W(A₁+A₀)/2 + S Σ qₛ Vₛ] = 0.

It is strictly increasing by convexity of the kinetic energy. Solve by
bisection in decimal arithmetic with 55 significant digits. Recover
E₁ = 2(A₁−A₀)/h − E₀ and accumulate the z displacements h Vₛ.
An independent continuous-time RK4 solution at 1024 and 2048 steps
must agree within 10⁻¹² at time one, and the final finer total energy
must differ from its initial value by less than 10⁻¹².

## Pass criteria

* Run the production 2D solver for 4, 8 and 16 steps to time one. The
  corresponding 3D solver holds out the 4-step trajectory. Use a fixed
  absolute nonlinear tolerance of 512 eps(Float64) and the default
  constraint limits. Preserve all solver checks. No retries or relaxed
  step sizes after a failed solve.
* At every step compare all six fields, all three currents, every
  particle coordinate and proper velocity, the charge and energy and
  five work terms per volume with the independent discrete values.
  Allow 128 times the step count times the solver tolerance for the
  largest error. This extends the 32-fold single-species mode budget
  to two populations and two orbit legs. Require Gauss, magnetic
  divergence and continuity ≤ 256 eps(Float64), residuals within the
  fixed tolerance, exact particle–grid pairing and a closing work ledger.
* Estimate both temporal orders from the final RMS error in the energy
  norm of E, cB and mass-weighted proper velocity, compared with the
  independent continuous solution. Require 1.85–2.15, and a finest
  error under 0.005. No fitted frequency. Hold out the 3D z motion,
  exact restart and both signs of displacement at the period seam.
* Demonstrate discrimination by requiring changes above 10⁻⁴ in the
  time-one electric field for each of three wrong solvers at 16 steps.
  Substitute classical velocity, drop the positive population current,
  or omit the y derivative in Ampère.
* Compare bitwise-equal raw and archive restores into two independent
  destinations before and after the final held-out 3D step, retaining
  both exact orbit histories and reports. Time all stages, record
  allocations and process peak RSS. These are observations for this
  study, with no speed target or comparison to a production run.

Run python proper_reference.py first. Then use Julia ≥ 1.13 in an
environment pointing at the tested source with one Julia and one BLAS
thread, startup disabled, bounds checks enabled and optimization level
1. Pass 2, 3 or no argument to proper_wave.jl. Each dimension can run
separately to bound the process lifetime. The reference data are read
from the directory of the scripts.
