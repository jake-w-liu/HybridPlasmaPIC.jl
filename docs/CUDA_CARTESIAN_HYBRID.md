# Periodic CUDA hybrid on Cartesian grids

## Model

Native Cartesian NGP now resolves [physical midpoints](../benchmark/measurements/cuda_waterbag_2026_12_30/midpoint/README.md)
before assigning the nearest node. Older NGP records lacking the
`ngp = :physical_midpoint` configuration entry keep their original
rounded-quotient rule during restore and continuation. This change
does not alter the compensated coordinate policy.

`cuda_hybrid_stepper` accepts one, two or three periodic axes. The
isothermal, polytropic, algebraic CGL, adiabatic, Ohmic heating and
conducting paths use three velocities and Float32 or
Float64 positions, velocities, weights, fields and cuFFT data. Select
`NGP()`, `CIC()`, `TSC()` or `PCS()` for both deposit and gather. D1
Float64 CIC and TSC retain the [specialized solver](CUDA_HYBRID.md) for its original closures,
its additional closures and its existing restart formats.

For species with positive charges and masses, divide the deposited
number and velocity moments by the full Cartesian cell volume. Sum
with the ion charges to obtain density n and flux n u. The model uses

```text
p = Te n  or  p = p₀ (n/n₀)²       J = curl B
R = η J - ηH ∇²J
E = -u × B + (J × B - grad p) / n + R
dB/dt = -curl E           dv/dt = (q/m) (E - R + v × B)
```

For the second law pass `PolytropicElectrons(pe0, n0, T(2))`.
The default polytropic path requires exactly two. It carries the reference
pressure and density in the grid precision and uses the same scaled
mantissas and ratio correction as the D1 quadratic kernel. For Float32
it evaluates the scaled product in Float64 before rounding the result.
A nonzero pressure outside the supported normal range rejects the step.
The reported represented internal energy uses the exact product of all
cell widths and the sum of the stored pressures.

Every first derivative uses the spectral odd symbol, including zero
on an even Nyquist plane. An inactive derivative vanishes. The curl
keeps the transformed components until all three outputs have been
formed. In D1, Bx must be constant. In higher dimensions supply a
solenoidal initial field. The solver does not clean an inconsistent
initial B. Check it with `cuda_hybrid_host_diagnostics`.

## Differentiation near a uniform field

The derivative of a constant should vanish even when the FFT length
is prime. Uncorrected roundoff in a large uniform background can
exceed the derivative of a small resolved perturbation. The device
now removes a reference in the nullspace of the operator before the
transform when the departure from that reference is small.

For a pressure gradient, each even axis gives two parity classes and
each odd axis gives one. For the curl of a vector, component j may
also vary freely along axis j. For the divergence, component j may
vary freely along every axis except j. The full Laplacian uses only
one global constant so the Nyquist mode survives. For CGL, the parallel pressure uses the field axis in the principal
case. The perpendicular pressure uses the remaining axes. A reused
shear stress must preserve both differentiated axes. In three
dimensions it can vary freely along the third.

For each component the device finds the largest absolute input A and
the largest absolute difference δ from the first value of each class.
When A > 0 and δ ≤ √eps(T) A, classes with reference magnitude above
2δ are shifted. The subtraction is exact because the operands have
the same sign and lie within a factor of two. Each unshifted class
then has magnitude at most 3δ. A conservative bound of 4δ sets the
input scale for that component. Other components use A. The common
scale and three thresholds occupy four device scalars. Two existing
FFT buffers hold partial reductions. Host divergence diagnostics
apply the same subtraction to a detached field before a host FFT.

The [prime-length tests](../test/device/cuda_hybrid_null.jl) compare
a unit perturbation on a large background with a 160-bit sine sum.
The [device measurements](../benchmark/measurements/cuda_hybrid_null_2026_12_29/README.md)
also cover equilibrium, range, restart and host transfers. New
checkpoints store `configuration.fourier = :derivative_null_v1`. A
missing tag selects the original FFT inputs for exact historical
replay, subsequent steps and later saves. This choice also applies
to the hybrid core in CAM-CL. Successful initialization starts a new
trajectory with centered transforms.

## Compensated particle coordinates

On a Float32 grid, pass `particle_coordinates = :compensated` to carry
each drift's rounding remainder and use it in the particle shape.
The public positions, velocities, fields and Fourier transforms remain
Float32. The solver stores a Float64 remainder per particle and axis.
It computes separate remainders for the midpoint and trial endpoint.
Both drifts retain the addition errors because a knot can lie between
adjacent Float32 coordinates. Even a nonzero remainder from a rounded
Float64 sum can put the marker on the wrong side of that knot.
Only an accepted step exchanges the old and new arrays.

[Physical CUDA tests](../benchmark/measurements/cuda_sound_coordinates_2026_12_28/knots/README.md)
check these distances against rational splines and follow coupled
two- and three-dimensional trajectories on both supported CUDA builds.

For a coordinate x with remainder r the solver locates a knot of the
particle shape and computes the signed distance ((x−k dx)+r)/dx
in Float64. The knot k is an integer for CIC and PCS and a half-integer
for NGP and TSC. When x is zero and r is negative, the solver uses L
in place of x. Subtracting the knot first preserves a change of NGP
cell or a small outer spline weight even when x+r rounds to x in
Float64. Both scatter and gather use this distance. An older checkpoint
whose density lost such a contribution can fail the existing density
replay check. Reinitialization starts at the public
positions with zero remainders. Omitting the option preserves the
original closure policy, including the drift correction for Float32 CGL.

For schemas 1–19 the option adds 19, giving 20–38. For Ohmic heating
it maps 39 and 40 to 41 and 42.
Raw and archived snapshots store the accepted remainder arrays in
`offsets`, or in `gyrotropic.offsets` for CGL. Each remainder must
round back to the public coordinate on its periodic branch. The
[directional spacing test](../benchmark/measurements/cuda_cartesian_turns_2026_12_27/midpoints/README.md)
includes the even-significand rule at an exact tie. All
remainders must be zero before the first step. The reader checks the
density from the same coordinates even when changing the particle count.
The destination must request the same coordinate policy.

## Scaled polytropic pressure

For a different power use `polytropic_power=:scaled`. For example,
given a matching Float32 population on the device,

```julia
closure = PolytropicElectrons(0.125f0, 1f0, Float32(5/3))
st = cuda_hybrid_stepper((32, 16), (32f0, 16f0), HybridModel(closure), ions;
    dt=1f0/128, polytropic_power=:scaled, shape=TSC())
```

This selects the Cartesian implementation in all three dimensions.
The reference pressure may be zero. Otherwise both it and the reference
density must be positive normal values in the grid precision. The
exponent γ must satisfy 1 < γ ≤ 3 both before and after conversion.
Use a positive density floor. The pressure is p₀(n/n₀)^γ. Its
represented internal energy uses the exact stored grid sum of p times
the exact volume divided by the represented γ minus one.

The device divides the binary fractions of n and n₀, retaining the
division residual for a first-order correction. If the difference of
binary exponents is e, split eγ into an integer and a remainder
computed with fused multiply-add. Evaluate the bounded fractional
power in Float64 and combine the integer exponent with that of p₀
before rescaling. Float32 rounds only the final pressure. Nonzero
pressure must finish in the normal range. The [physical tests](../benchmark/measurements/cuda_polytropic_power_2026_12_27/README.md)
include independent pressure values, a cold ion sound wave, replay
and transfer counts. The original one-step-per-cell quarter-period
density and pressure orders still miss the target. An independent discrete calculation
reproduces the sign change of the density error.
[Using eight steps per cell](../benchmark/measurements/cuda_wave_controls_2026_12_27/README.md#quarter-period-ion-sound-wave)
resolved the Float64 order failures. The two Float32 density orders
of 1.625 and 1.434 still missed the target on both CUDA versions.
With [compensated particle coordinates](../benchmark/measurements/cuda_sound_coordinates_2026_12_28/README.md)
these became 2.092 and 1.735. At eight steps per cell the same 108
checks passed on each runtime. The coarser time schedule retains its
original result.

Keep the original quadratic path when continuing an existing schema.
With the new policy, ideal, dissipative, and charge-weighted mixture
states use schemas 17, 18 and 19. The receiver checks the saved power,
arithmetic policy and pressure as part of constitutive replay. As with
other prescribed closures, resistive losses do not heat these electrons.

## Algebraic CGL pressure

Use `CGLElectrons(p_perp0, p_parallel0, n0, B0)` with a magnetic seed
and ideal, massless Ohm coefficients. The two coefficients are uniform.
They represent the invariants C⊥ = p⊥/(n|B|) and C∥ = p∥ |B|²/n³.
The closure derives both pressures from density and the trial field,
including every RK4 stage. Do not supply a separate pressure seed.
The represented magnitude must be at least 10⁻¹². Both pressures may
be zero. A nonzero coefficient or pressure that falls outside the
normal range of the grid precision rejects the operation.

For a unit vector b along the magnetic field, replace grad p in Ohm's
law by the three components of div P. For component i the force is

```text
D_i p⊥ + sum_j D_j [(p∥ − p⊥) b_i b_j]
```

Here j ranges over the active axes. For i beyond the mesh dimension
the first derivative is zero, but the sum can still be nonzero.
In particular, dropping the third component in D2 changes the electric
field. The kernel evaluates the products with scaled Float64 arithmetic
and rounds both pressures and the symmetric stress components to the
grid precision. The derivative of p⊥ is taken separately to preserve
small variations in the anisotropic part. If B has only one nonzero
component throughout the grid and that axis is active, the tensor
is diagonal. The solver differentiates p∥ along that axis and p⊥
along the remaining axes. This preserves the entire parallel force
when p∥ is too small to affect the rounded difference p∥ − p⊥.
The device detects this case in the principal pressure reduction.

A small transverse field can also leave a finite longitudinal force.
If |Bᵢ|/2 exceeds both other component magnitudes at every node and
axis i is active, the solver instead differentiates the two terms
of Pᵢᵢ = p∥ + (p⊥ − p∥)(Bⱼ² + Bₖ²)/|B|² separately. Here j and k are the
two transverse axes. The solver makes one choice over the entire grid.
The [inclined-field comparison](../benchmark/measurements/cuda_cgl_inclination_2026_12_28/README.md)
covers all active axes at both precisions.

Cartesian schemas 14 and 33 use policy 3 for these derivatives.
A reader replays policy 1 with the separate perpendicular pressure
and stress derivatives on every grid. Policy 2 uses the principal
derivatives only for exact axial alignment. Zero time, rejection and
a second save preserve the policy. A new initialization or a successful
positive step selects policy 3.

The checkpoint stores p⊥ in `fields.pe` and the complete div P
in `fields.gradp`. The magnitude and p∥ are in `gyrotropic.fields`.
Diagnostics integrate the represented p⊥ + p∥/2 over the cell volume
and report the largest defect of each invariant. Restore compares
both pressures, magnitude, force, reciprocal density, current and
electric field after recomputing them on the destination device.
It also repeats the magnetic stages from the opening B and frozen
midpoint density and velocity in `gyrotropic.opening`. Those moments
are carried because parallel scatter order can differ. The specialized
[D1 Float64 CIC and TSC solver](CUDA_HYBRID_CGL.md) retains its own
integrator ID and schemas 13 and 14.

Float32 drift keeps a Float64 position remainder for each marker
coordinate. It adds the remainder to the next increment before
rounding and wrapping. A position just below the upper boundary can
round to zero with a negative remainder. If a short flight rounds
onto the seam in Float64, the drift [centers the displacement](../benchmark/measurements/cuda_cartesian_turns_2026_12_27/README.md#a-short-flight-through-the-seam)
to retain the sign of the crossing. Gather, deposition and the
public positions all use the same rounded Float32 coordinates.
The remainders in `gyrotropic.offsets` start at zero and must round
back to the saved coordinates. Separate proposed and accepted vectors
cost 16 bytes per marker per active axis. Only the accepted vectors
are saved. This change addresses a [measured loss of temporal order](../benchmark/measurements/cuda_cartesian_cgl_2026_12_27/README.md)
in transverse waves.

When a midpoint or endpoint displacement spans a period, the drift
reduces it before adding the opening coordinate. For native arithmetic
the device also reduces the fused product residual. This avoids collapsing
a uniform stream onto a single coordinate when a long displacement would
erase the opening position. The [periodic drift checks](../benchmark/measurements/cuda_cartesian_turns_2026_12_27/README.md)
include a field-aligned CGL stream. This arithmetic cannot resolve forces
along an undersampled orbit.

For ordinary magnitudes, one reduction over the two principal pressures
bounds the anisotropic stress entries. Reusing the Fourier transforms
of symmetric entries reduces six forward transforms to five in D2 and
nine to seven in D3. Large pressures retain separate input scaling.
In [two paired D3 runs](../benchmark/measurements/cuda_cartesian_cgl_2026_12_27/README.md#reusing-the-shear-stresses)
the combined changes removed 90 device-to-host transfers per step
and reduced all eight warm step medians. Process peak memory rose in
both pairs.

## Evolving adiabatic pressure

For `HybridModel(EvolvingElectrons(T(5/3)))` supply `pe` as a disjoint
device array of the grid size and precision. Omitting it selects a cold
initial state. The ideal model requires η = ηH = de² = 0. It has no
conductive heat flux. Each magnetic RK4 stage uses its own pressure,
current and electron velocity. Only the midpoint density n and ion
velocity u remain frozen during the field subcycles.

```text
uₑ = u − J/n
∂p/∂t = −uₑ ⋅ grad p − γp div uₑ
```

Both trial and final pressures must be finite and nonnegative. The
method rejects an inadmissible pressure before publishing any particle
or field. In particular it does not clip the pressure. For the admitted
range of this native calculation, a nonzero Fourier derivative product
must survive multiplication by its symbol. A null symbol at DC or the
even Nyquist is still valid. In the tests a long domain and a tiny
normal pressure would otherwise erase a wave whose advective rate is
π/2 times the pressure amplitude.

Cartesian schema 7 stores the opening magnetic field and pressure and
the frozen n and u. A fresh restore repeats the complete RK4 field
interval and checks the final pressure and magnetic field bit for bit
on the device. The initial record instead repeats its integer fields
and moments. This checks the stored field evolution. It cannot recover
the full particle history that preceded those moments. Internal energy
uses the represented pressure integral divided by γ − 1.

With a uniform unit density, a unit flow along the last axis and no
magnetic field, the field subcycle translates a sinusoidal pressure
wave. For a unit time interval the errors with one, two and four
substeps were 6.136 × 10⁻⁴, 3.684 × 10⁻⁵ and 2.444 × 10⁻⁶ on a
4×8 Float32 mesh, and 6.135 × 10⁻⁴, 3.679 × 10⁻⁵ and 2.399 × 10⁻⁶
on a 4×4×8 Float64 mesh with CUDA.jl 6.4.1. This is a test of
fourth-order field evolution at prescribed moments. Separate particle
trajectories at changed intervals compare against `HybridStepper`.

## Ohmic electron heating

For periodic Cartesian grids, use
`HybridModel(TransportElectrons(T(3/2)); η = 1/4)` with the same `pe`
input as for evolving adiabatic pressure. The example uses γ = 3/2.
A positive η requires a single ion species. The closure requires zero
hyperresistivity and electron inertia. It has no heat conduction.

At each magnetic RK4 stage, use the stage current both to add ηJ to the
electric field and to heat the electrons at the pressure rate
(γ − 1)η |J|². The kernel scales the components before squaring so a
representable heat source can survive overflow or underflow of |J|².
The total field includes the pressure term before adding ηJ. For the
ion kick and velocity prediction, evaluate the ideal force directly.
Subtracting ηJ from a rounded total field could erase a small ion force.
With η = 0 the update agrees with `EvolvingElectrons`.

A positive η stores a Float64 pressure remainder on both sides of the
step, including when the public arrays use Float32. Both words take part
in the following update. The initial remainder must be positive zero.
When the sum of advection, compression and heating has magnitude below
one eighth of the largest contribution, policy 2 sums the signed
directional products in a floating-point expansion. This retains the
small rate before the RK4 combination. The reader replays the latest
interval of a policy 1 file with the original arithmetic. The next
accepted positive interval takes policy 2.

The ion force retains the individual motional and Hall contributions
when large opposing terms would hide a much smaller acceleration.
A split prescribed-pressure record carries `recoil = :direct_ideal`,
the Fourier policy and the applicable native NGP policy. A historical
record without the recoil tag continues with its original subtraction
until reinitialization.

Schemas 39 and 40 identify ideal and resistive transport, respectively.
With compensated Float32 coordinates these become 41 and 42. All four
require the derivative policy and native NGP records also require the
physical midpoint tag. A positive η binds the magnetic stability bound
to the saved opening density, velocity and magnetic field. Restore
repeats the joint pressure and field integration and compares the rates
and endpoint before replacing the destination. See the
[helical decay, cancellation and restart controls](../benchmark/measurements/cuda_transport_2026_12_30/README.md).

## Spectral heat transport

Use `ConductingElectrons(γ; κ)` or
`FieldAlignedConductingElectrons(γ; κ_parallel, κ_perpendicular)` in the
ideal massless hybrid model. Supply device pressure with `pe` as above.
Use `heat_operator = :spectral` or omit the keyword. The existing D1
Float64 CIC and TSC [field-aligned implementation](CUDA_HYBRID_THERMAL_TRANSPORT.md)
retains its spectral and face operators and its own work history.
The Cartesian method adds the following term to each pressure stage,

```text
(γ − 1) div(K grad(p/n))
K = κ⊥ I + (κ∥ − κ⊥) B Bᵀ / |B|².
```

Use all three magnetic components even when only one or two spatial
derivatives are active. Unequal coefficients require a nonzero direction
at every node, including the seed and RK trials. They also require a
nonzero direction at the completed endpoint. Scale the field by
the leading power of two of its largest component. The Nyquist diagonal
uses a convex average. For ordinary modes, start with the weaker isotropic
response and project the contrast with a dot or double cross product.
The dot product retains up to six Float64 terms, including product
residuals. When κ⊥ > κ∥, one transverse component combines two
determinants. If their weighted sum is less than one eighth of the
larger contribution in magnitude, the solver repeats that sum using
both full determinants. The expansion then has at most 16 terms.
When both coefficients are positive, a second cancellation can occur
between the weaker isotropic response and the projected contrast.
Below the same relative threshold the solver forms the numerator
of the complete flux component from both eigenvalues. For scaled
field u and gradient g the numerator is

```text
κ∥ u_d (u ⋅ g) + κ⊥ Σ_{j≠d} u_j (u_j g_d − u_d g_j).
```

The seven products contribute at most 56 Float64 words before division
by the squared field magnitude. A nonzero product in any expansion
below 2⁻⁹⁶⁸ rejects the step to keep its low bits within Float64 range.
The [mixed heat controls](../benchmark/measurements/cuda_principal_pressure_2026_12_28/README.md)
test the full numerator against high-precision projections. Four
one-step wave fits missed the order floor. The RK4 polynomial
predicts the same misses. Refining to 2, 4 and 8 steps passed on
both runtimes under the original limits.

The vector of odd derivatives sees the whole tensor. Each imaginary
even-axis Nyquist channel sees only its corresponding diagonal. Equal
coefficients use the full second derivative, including the Nyquist
plane, and permit a zero field.

The solver subtracts the temperature at the beginning of each coordinate
line before transforming. A compensated difference of products keeps
slopes that would disappear if the two ratios were rounded separately.
Both spectral and paired face conduction use this subtraction. If both
positive cross products are normal and below 2⁻⁹¹⁵, the implementation
multiplies them and the denominator by 2¹²⁸ before cancellation. This
keeps the low bits of a product of two Float64 significands in range.
The original checks on the cross products and denominator still apply.
The directional FFTs reuse the three complex input buffers. Heat occupies
the stage pressure rate until the adiabatic term is added. The mean
heat is removed before that addition. Only scalar reductions and
status checks require host synchronization. The native arithmetic can
reject extreme intermediate products, including those of the pressure
and density used for the temperature difference. The strict frozen
diffusion bound for a magnetic step of length h is

```text
h (γ − 1) max(κ∥,κ⊥) Σd max(kd²) < (557/200) min(n).
```

Here h is the ion interval divided by NB. The check uses the actual
deposited midpoint density. It controls pure heat diffusion. It does
not guarantee stability of the Hall and advection terms.

Cartesian schemas 8 and 9 store the isotropic and field-aligned
coefficients, respectively, together with the same opening fields,
pressure and frozen ion moments as schema 7. The reader repeats the
entire field interval and checks the carried state before publication.
This history supports restart and represented internal energy. Separate
integrated conduction and adiabatic work ledgers remain specific to
the specialized thermal solver.

Active Float64 Cartesian heat uses checkpoint `policy = 2` for the
scaled temperature difference in schemas 8–13 and 15–16. In D2 and D3
with κ⊥ > κ∥ = 0, schemas 9, 12, 13 and 16 use `policy = 3` in both
precisions for the transverse projection. With distinct positive
coefficients these schemas use `policy = 4` for the complete numerator.
The same rules apply to the compensated Float32 schemas 28, 31, 32 and 35.
Both policies include the scaled temperature difference for Float64.
A reader replays earlier intervals
with the arithmetic recorded in the file and requires the exact stored
endpoint. A zero interval, a rejected step or a second save preserves
the policy. A successful initialization or positive interval selects
the current arithmetic. Other Float32 cases, inactive heat and the
separate D1 thermal solver keep their previous policies. The
[two-cell replay](../benchmark/measurements/cuda_temperature_product_2026_12_27/README.md)
shows how losing a product residual can change the stored pressure.
The [transverse heat study](../benchmark/measurements/cuda_transverse_heat_2026_12_28/README.md)
checks both projection rules, midstage magnetic nulls, restart, and
copy sizes on CUDA.jl 6.4.1 and 6.6.0.

The [physical tests](../test/device/cuda_cartesian.jl) compare two changed
steps and both restored trajectories with serial Fourier evolution. They
also check a two-node temperature gradient smaller than the spacing
between rounded quotients. In a separate experiment let the guide field
be (1,1,1), n = 1, u = 0, γ = 2 and the initial pressure be one plus a
cosine of amplitude 1/4. Axis one has wave number π and the other axes
have π/2. With D active axes, κ∥ = 1/8 and κ⊥ = 1/32, the decay rate is

```text
π² [κ⊥(1 + (D−1)/4) + (κ∥−κ⊥)(1 + (D−1)²/4)/3].
```

A full tensor on the Nyquist channel, zeroing this channel and dropping
the ordinary off-diagonal terms give different rates. The device results
matched the RK4 polynomial within 32 machine epsilons in D2 Float32
and D3 Float64. Both orders exceeded 3.7 over one, two and four
substeps. The four-substep errors at time 3/4 were below 4 × 10⁻⁶.
All 728 targeted checks passed on each of CUDA.jl 6.4.1 and 6.6.0.
Use `write DIRECTORY heat` and `read DIRECTORY heat` with the
[restart driver](../benchmark/cuda_hybrid_restart.jl). All twelve raw
and archived restores across these two runtimes matched the saved state
apart from reader provenance. The largest absolute physical difference
after the next step was 4.45 × 10⁻¹⁶ rounded up.

## Paired face conduction

Choose `heat_operator = :paired_faces` with `ConductingElectrons` or
`FieldAlignedConductingElectrons` and supply `pe` as for spectral heat.
The operator is available in D1–3 with Float32 and Float64. It uses the
Cartesian solver even for Float64 D1 CIC or TSC. The specialized D1
`:faces` operator and its history stay separate. Varying conductivity
and heat caps do not use this option.

At each site let Θ = p/n. Let g⁺ and g⁻ be the forward and backward
slopes in the positive coordinate directions. Set z = (g⁺ + g⁻)/2
and a = (g⁺ − g⁻)/2. With the local tensor K defined above, form
w = Kz and q = diag(K)a. For a face from site i to its neighbor j
in direction d the positive temperature-gradient flux is

```text
F_d(i+1/2) = [(w_d + q_d)_i + (w_d − q_d)_j] / 2
pressure rate = (γ − 1) Σ_d [F_d(i+1/2) − F_d(i−1/2)] / dx_d .
```

Both cells use the same pair of contributions. The total heat source
telescopes in exact arithmetic. Summation by parts gives

```text
−Σ Θ rate / (γ − 1) = Σ [zᵀKz + Σ_d K_dd a_d²] ≥ 0 .
```

One can also obtain this quadratic form by averaging over the 2ᴰ
independent choices of one-sided slopes. This is the basis of the
[independent tests](../test/device/cuda_cartesian_faces.jl). In the
isotropic case the kernel directly uses the ordinary face slope.
The diagonal term damps an alternating temperature even when its
centered derivative vanishes, provided K has a positive diagonal in
that direction. Positive semidefiniteness does not imply a discrete
maximum principle. A negative trial pressure rejects the step.

Each stage uses two kernels and the complex FFT inputs already owned
by the solver. The first stores the two signed contributions in the
real and imaginary slots of one array per axis. The second averages
the pairs and takes their divergence. Differences of ratios, tensor
projections and divergence use Float64 arithmetic. Stored contributions
and rates use field precision. Native range checks apply to intermediates
as well as stored values. No thermal FFT or global mean subtraction is
needed. The frozen-density diffusion bound is

```text
h (γ − 1) max(κ∥,κ⊥) Σ_d 4/dx_d² < (557/200) min(n) .
```

Here h is the magnetic substep. The bound follows by replacing K by
its largest eigenvalue in the quadratic form and bounding each
periodic first difference by 2/dx. The Hall and advection limits
still apply separately.

Schemas 15 and 16 record the isotropic and field-aligned face
policies. Restore replays all RK4 stages with the stored opening
moments. The [workstation results](../benchmark/measurements/cuda_paired_faces_2026_12_27/README.md)
include a coupled diagonal wave, both restart formats and copy
traces. The original mixed-sign mesh study missed four pointwise
order checks on the coarsest pair. The discrete symbols explain
the cancellation. An [independent five-point calculation](../benchmark/measurements/cuda_wave_controls_2026_12_27/README.md)
also reproduced the coarse misses and showed the effect of rounding
the Float32 input on finer meshes. The original checks remain open.
An [input error bound](../benchmark/measurements/cuda_cic_crossings_2026_12_28/sheets/sampling/README.md#separate-mixed-sign-heat-control)
gives sufficient pressure significand lengths of 27 and 28 bits
for pointwise D2 orders on 16 → 32 and 32 → 64 cells, respectively,
before any arithmetic error in the heat calculation.

## Harmonic heat flux

For ideal Ohm and evolving scalar pressure, choose
`FluxLimitedConductingElectrons` with `conductivity = :constant` or
`:spitzer`, `FieldAlignedFluxLimitedConductingElectrons` or
`FieldAlignedSpitzerConductingElectrons`. These use Cartesian schemas
10 through 13 respectively. Set `pe` to the pressure on the device.
The reference coefficients are scalars and must also have a supported
grid representation. The law evaluates the original coefficients in
Float64, including on a Float32 grid. Both conductivities zero turn off
conduction. An all-cold grid has zero heat flux. Unequal conductivities
still require a nonzero direction at every RK4 trial. A checkpoint
with a magnetic null during such a trial fails replay even if its
opening and closing fields are nonzero. The spectral method rejects
mixed cold and warm cells with active conduction.

Write Θ = p/n and let D be the vector of odd derivatives and N the
separate even-axis Nyquist channels. The temperature multiplier σ is
one for constant conductivity or (Θ/Θref)^(5/2) for Spitzer transport.
With the same reference tensor K as above, form

```text
G = (K DΘ, diag(K) NΘ)
q_sat = α p sqrt(Θ / m_e)
F = σ G / (1 + σ |G| / q_sat)
pressure rate = (γ − 1) [sum(D_d F_odd,d) − sum(N_d F_even,d)].
```

The physical flux points down the gradient. F here has the sign
appropriate for the positive divergence in the pressure equation.
Even in D1 and D2, all three ordinary components enter the common cap.
The projected source has its mean removed. A native range check and
a second norm check after rounding guard the cap. The denominator uses
a cap reduced by 32 Float64 epsilons and two grid epsilons. Unresolved
nonzero products and a negative or unresolved net projected entropy
source reject the trial. The entropy check uses the centered reciprocal
temperature with a fused numerator and compares the net to 64 Float64
epsilons times the sum of absolute terms.

For Spitzer transport each of the four RK stages must pass the
unattenuated diffusion test above with the rate multiplied by
(nextfloat(max Θ)/Θref)^(5/2). The host compares integer powers of
the scalar extrema and rate after squaring the positive inequality.
The grid and orbit data stay on the device. The public restart retains
the opening state and repeats the interval, with the same work-ledger
scope as schemas 8 and 9.

The [physical checks](../test/device/cuda_cartesian.jl) passed 1,784
assertions on each of CUDA.jl 6.4.1 and 6.6.0 with scalar indexing
disabled. This total includes the earlier 728 spectral checks, 944
limited checks and 112 contrast checks. Directly supplied slopes
separate the projection from Fourier differentiation. In particular
B = (1,1,0) and g = (1,−1,0) must retain the weak transverse flux when
κ∥ / κ⊥ = 2⁵⁵. A three-term dot at contrast 2¹¹¹ also requires retaining
a term smaller than the spacing of a product residual. The tests use
256-bit reference arithmetic, both axis orders and both flux laws.
They make no accuracy claim for a gradient already lost in the FFT.

The [independent reference](../benchmark/cuda_harmonic_conduction.jl)
passed 202 checks per runtime. With B = (1,2,2), n = 1, p = 1 + cos(x)/4,
κ∥ = 1/8, κ⊥ = 1/64, α = 1/32 and unit electron mass, differentiating
the continuum capped flux gives RMS orders 1.5000–1.5118 over 32–512
nodes for the two mobilities. The absolute value of the slope has a
corner at each extremum. With eight nodes and frozen density, orders
for one, two, four and eight RK4 substeps were 4.009–4.068 against
1,024 independent dense substeps. The 512-step control differed by
less than 10⁻¹³.

An initial comparison incorrectly kept the ions at rest in a complete
coupled step. This failed nine checks and produced a pressure error of
1.86 × 10⁻⁴. Priming, the first Boris kick and compression give a real
pressure change of about −7.48 × 10⁻⁵ for the constant case. The dense
coupled comparison now includes those terms, both Hall curls and the
evolving direction. It keeps the separate frozen-stage tests and the
original error limits.

Use `write DIRECTORY limited` in CUDA.jl 6.4.1 and
`read DIRECTORY limited` in 6.6.0 with the
[restart driver](../benchmark/cuda_hybrid_restart.jl).
All 24 raw and archived restores across three grids and four laws
passed after changing particle counts. The largest absolute difference
one step later was below 4.45 × 10⁻¹⁶. The new projection also passed
the twelve earlier schema 8 and 9 histories. See the
[measurements](../benchmark/measurements/cuda_harmonic_heat_2026_12_27/README.md)
for synchronized costs and transfer counts.

## Resistive induction and ion recoil

For the prescribed scalar closures both coefficients default to zero.
Set `η` and `ηH` on `HybridModel`.
For one ion species no extra keyword is needed. With positive η and
several species pass `species_drag = :charge_weighted` to
`cuda_hybrid_stepper`. The explicit choice preserves the earlier
constructor rejection of unspecified Cartesian mixtures. The specialized
D1 Float64 solver also accepts its original mixture call without the
keyword. Pure hyperresistivity works with any admitted population count.

The [charge-weighted friction law](EVOLVING_ELECTRONS.md#friction-with-several-ion-species)
uses a separate slip and current share for each ion species. An empty
row contributes zero slip and retains its charge-dependent share.
For two uniform beams with charges 1 and 2, masses 1 and 4, equal unit
charge densities and velocities ±1/4, the field is −η/6. The two
accelerations are −η/2 and η/4. The tests check both kicks and the
vanishing total momentum change. A rounded-away intermediate velocity,
slip or current share can erase a finite force after rescaling. In this
case the device rejects the candidate before publishing it.

Each magnetic RK4 stage computes the current from its own B. The
Laplacian of that current uses the full squared wavenumber, even on a
plane where one first derivative vanishes. The ion kick and the
integer-time predictor use the ideal field I directly. For a mixture,
let G be the friction field, aₛ the current share and wₛ the slip.
The total electric field and the electric force per unit ion charge are

```text
E   = I + η (J + G) − ηH ∇²J
Eₛ  = I + η (J − aₛ J + G − wₛ)
```

The common hyperresistive term cancels in Eₛ. The kernel retains the
product residual of aₛ J and adds the terms as an expansion. This
preserves a weak slip under a common current and a small current share
when I cancels ηJ. The prescribed closures do not evolve a reservoir
for the lost magnetic energy.

New dissipative records store I in `Eforce` and set
`configuration.recoil = :direct_ideal`. The reader replays this field
from the predictor moments separately from E. The direct policy
requires the Fourier tag and, for native NGP, the particle chart tag.
Earlier records without a recoil tag keep the original subtraction at
both particle stages until a successful `init!`. The
[device tests](../test/device/cuda_cartesian_transport.jl) cover both
policies, including the specialized D1 implementation.

For a frozen mode let k be the vector of odd derivative symbols and
q the full vector including Nyquist. The positive decay rate is
|k|² (η + ηH |q|²). The solver combines the largest magnitudes per
axis to bound each squared norm separately. For the imaginary part it
uses K max|uᵢ| + K² max|Bᵢ| max(1/n), where K sums the largest odd
wavenumbers over axes. Multiplication by the magnetic substep gives
the coordinates tested against the same RK4 stability polygon as
in D1. The Fourier bound is conservative. It does not guarantee
nonlinear stability for arbitrary spatially varying moments.

The [tests](../test/device/cuda_cartesian.jl) use a mixed mode
Bz = (−1)ⁱ sin(πy/4) on a unit grid. Omitting π² from its Laplacian
or dropping the x component of R changes Ex. A second mode has
B = (sin ky, 0, cos ky) and J = −kB. Its magnetic amplitude decays
as exp[−k²(η + ηH k²)t] while the ions stay at rest. Six coupled
trajectories, the two mode controls, rollback and restart passed
663 checks on each of CUDA.jl 6.4.1 and 6.6.0.

### One occupied ion species

When only one population carries charge at a node, its drift relative
to the bulk is identically zero. A second species with zero weight
does not change that identity. Dividing a flux of five by a density of
three and multiplying by a rounded reciprocal previously gave different
last bits and an unphysical force. Both the D1 and Cartesian paths now
count occupied species during the existing positive charge reduction
and set that slip to zero. The initial checkpoint replay accepts the
old division rule or the exact identity consistently across the grid.
[The device comparison](../benchmark/measurements/cuda_single_slip_2026_12_27/README.md)
includes a historical payload and a rejected mixture of the two rules.

If all populations carrying charge at a node have the same ion
charge q, each of those species has a unit current share and G is
zero. Individual drifts may still be nonzero. A third population
with a different charge and zero density does not change either
identity. The direct policy enforces both during the moment reduction.
[Device controls](../benchmark/measurements/cuda_transport_2026_12_30/recoil/README.md) exercise both precisions
with and without empty species and verify restart.

### Equal velocities across species

Two populated species can have the same velocity even when division
by the density rounds differently from multiplication by its reciprocal.
Also, summing species densities and fluxes separately can change their
ratio. For nearby velocities the D1 and Cartesian solvers accumulate
the mean velocity relative to the species with the largest charge
density so far. If another species has a larger charge density, the
mean shifts to its frame. This preserves the contribution of a small
population in either order. A component with a common exact velocity
has zero slip for every species.

Write (ρ, f) and (r, g) for the charge density and flux of the incoming
and reference species. For speeds within four machine epsilons times
the reference speed, the difference is (r f − ρ g) / (r ρ). Float32
products fit in Float64. Float64 products use scaled significands and
a fused correction. The same formula against the total density and
flux resolves a species close to the mean of a wider distribution.

The [physical comparison](../benchmark/measurements/cuda_mixed_slip_2026_12_27/README.md)
checks both effects. An unprimed mixture repeats the signed scatter
to check each slip against the completed mean. Unique deposited values
give an exact check. When atomic summation order can change a grid
value, the reader also bounds the sum of f − ρ u around the saved bulk
velocity u. The reader accepts the two earlier rules when a single rule
explains the whole file within the permitted atomic order. Primed records
retain their charge, combined friction and constitutive checks because
the predictor velocities are no longer present.

### Range checks during replay

Each population's density and charge product must lie in the range
accepted by the forward solver. The same check applies to the extra
charge ratio in species friction and to the signed flux at an unprimed
boundary. A large population can mask an invalid small contribution in
the rounded total. The reader and writer therefore intersect the allowed
interval with zero and the finite normal values at each operation. Exact
cancellation of a signed sum remains valid. A different atomic addition
order may move an endpoint out of range while leaving an admissible value
inside the interval.

The [range checks](../benchmark/measurements/cuda_hybrid_replay_2026_12_27/README.md)
exercise both sides of the smallest normal result, including the cases
where a loaded state used to survive a second save and then fail a step.

## Example

```julia
using HybridPlasmaPIC
import CUDA
CUDA.allowscalar(false)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
n = (16, 8)
L = Float32.(n)
p = ParticleSet{2,Float32}(prod(n))
for (j,I) in enumerate(CartesianIndices(n)), d in 1:2
    p.x[d][j] = I[d] - 0.75f0
end
p.v[1] .= 1f0 / 32
ions = ParticleSet{2,Float32}(map(dev,p.x), map(dev,p.v), dev(p.weight),
    dev(p.id), dev(p.tag), p.q, p.m)
model = HybridModel(IsothermalElectrons(1f0 / 16))
B = (dev(fill(0.5f0,n)), dev(zeros(Float32,n)), dev(zeros(Float32,n)))
st = cuda_hybrid_stepper(n,L,model,ions; shape=PCS(), dt=1f0/128, B)
init!(st)
step!(st)
step!(st; dt=1f0/256)
report = cuda_hybrid_host_diagnostics(st)
```

The species objects stay bound. Reacquire particle and field arrays
after a successful operation. Empty populations may accompany loaded
ones. The grid needs at least two cells on every axis and a density
at or above the positive floor at every node. Use ordinary, disjoint
CUDA DeviceMemory arrays on the same device and context. A positive
step primes a physical velocity if necessary, applies the Boris kick
over half the previous plus half the new interval and drifts over
the new interval. Frozen midpoint moments drive the RK4 magnetic
substeps. A predicted endpoint velocity supplies the carried fields.
The particles keep the half-step velocity.

An exponent spread that defeats the batch accuracy test triggers a
device check of each kick using the scalar first-order error estimate.
The kick must reproduce the native values and pass the same error
budget. Unresolved rows reject the candidate. The Float32 scatter
uses Float64 products and atomics before cell-volume normalization.
The gather also accumulates the Float32 stencil in Float64, then checks
its final conversion. This preserves the small tensor-product tails near
periodic corners even when their product alone would underflow.
The moments return to Float32 before charge accumulation. Atomic
addition order can vary between runs. Subnormal physical outputs
and lost contributions detected by the range checks reject the
candidate. There is no CPU particle or field solve during a step.

## Restart and numerical checks

The [range checks during replay](../benchmark/measurements/cuda_hybrid_replay_2026_12_30/README.md)
require a nonzero signed flux to produce a normal velocity unless
the scatter interval permits exact cancellation. A friction share
requires a positive normal numerator even for an empty species.
These checks also run before archive publication.

Raw and run-archive snapshots use `:cuda_hybrid_cartesian` schema 1 for
isothermal electrons and 2 for quadratic electrons. With dissipation,
schemas 3 and 4 also bind the transport coefficients and store the
latest frozen stability scales. Charge-weighted mixtures use schemas
5 and 6, which add the friction field, current shares and slips.
Restore checks the frozen bound, redeposits each species and bounds
the shares and combined friction before replacing the destination. All schemas bind geometry,
species parameters and order, shape, closure and its coefficients,
density floor, default interval, subcycle count, previous interval
and velocity phase. The clock starts at zero. Each later clock must
be reachable from a smaller represented time by adding the last interval,
allowing for the normal half steps required by earlier kicks.
Before saving or restoring, the device checks the [charge deposited
at the particle positions](CUDA_HYBRID.md#phase-diagnostics-and-continuation)
against each saved density. The bound counts repeated visits along
every short periodic axis. On Float32 grids the two bounds pass
through Float64 volume division and then Float32 conversion before
charge multiplication, just as in the forward scatter. This allows
different valid atomic orders even at a rounding tie. An unprimed
record also requires the integer velocities to reproduce the bulk
moments and any individual ion slips within the signed scatter bound.
The device also rebuilds the pressure,
reciprocal density, derivatives, current and electric field from the
saved predictor moments and B. Bitwise agreement is required before
publication. An incompatible cuFFT result can therefore preclude
migration. Different marker counts in the destination are supported.
The saved moments are part of the state. Atomic history and the
previous orbit are not reconstructed.

The [trajectory suite](../test/device/cuda_cartesian.jl) compares
two unequal steps and continuation with a serial Fourier solver.
The six quadratic cases include both precisions in D1, D2 and D3.
The independent pressure check evaluates the density law in BigFloat at
each node. The range tests set p₀ = n₀ = 2^±80 in Float32 or 2^±600 in
Float64 at n = 1. The exact pressure is 1/n₀ even where an unscaled
square would overflow or round to zero. Negative controls include a
one-ulp change in saved pressure, a changed reference density and a
wrong schema. The quadratic cases and range tests passed 723 assertions
on each of CUDA.jl 6.4.1 and 6.6.0.
The absolute component limits are 2 × 10⁻¹⁰ for Float64 and 64
machine epsilons for Float32. A separate single-mode test checks
all curl signs and Hall terms. [Spline tests](../test/device/cuda_primitives.jl)
sum periodic images independently and check the scatter and gather
work identity on a two-cell axis, ties, seams and CUDA block edges.
A launch with 8,388,608 blocks of 256 threads records the indices
and activity mask of its final block. The last index is 2³¹ and the
last active index is 2³¹ − 3. Separate device probes compare all four
spline stencils against translated periodic images near 2²⁴ cells
for Float32 and 2³¹ − 3 cells for Float64. Only the final block and
the sampled stencils are copied back. This checks index arithmetic
without requiring a mesh of that size. The primitive suite including the specialized D1 work checks passed
1,524 assertions on each of CUDA.jl 6.4.1 and 6.6.0.

Two oppositely directed ion beams on every node keep zero net
current in a constant unit axial field. For a positive beam starting
at unit y velocity the exact transverse velocity is (cos t, −sin t).
At output time 1 the comparison uses t = 1 − h/2. The measured
maximum velocity errors on CUDA.jl 6.4.1 were

| Precision | h = 1/4 | h = 1/8 | h = 1/16 | Orders |
| --- | ---: | ---: | ---: | --- |
| Float32 | 0.00900595 | 0.00230064 | 0.000581084 | 1.969, 1.985 |
| Float64 | 0.00900595 | 0.00230072 | 0.000581101 | 1.969, 1.985 |

This isolates temporal centering.

### Continuation in a different process

Run [the restart driver](../benchmark/cuda_hybrid_restart.jl) in two
Julia processes. Give it `write DIRECTORY extended` with CUDA.jl 6.4.1
and `read DIRECTORY extended` with CUDA.jl 6.6.0. The directory must be
new for the writer. All 18 raw and archive restores across isothermal,
adiabatic and resistive two-ion runs matched the saved state exactly
apart from the reader's runtime record. The worst difference after
halving the interval and advancing once was 4.45 × 10⁻¹⁶. The grids
were 32 Float64 cells, 8×7 Float32 cells and 5×4×3 Float64 cells.

## Coupled ion and whistler dispersion

The [cold-wave driver](../benchmark/cuda_hybrid_wave.jl) loads one
marker per node with unit charge, mass and number density, zero
temperature and a unit axial field. A circular wave has transverse
field b = By + i Bz and velocity u = uy + i uz. With phase kx + ωt,
the axial forces cancel. For node-aligned CIC, u = kb/ω and
ω² − k²ω − k² = 0. The two signed
frequencies at k = π/4 are −0.53536177 and 1.15221204. Evaluating the
field at time 1 and the ions at 1 − h/2 checks the Hall term, curl
signs and leapfrog phase independently of the serial integrator.

The [CUDA.jl 6.4.1 run](../benchmark/measurements/cuda_hybrid_2026_12_26/wave.txt)
passed 42 checks across both branches on Float64 grids of size 8 and
8 × 3 × 2 and a Float32 grid of size 8 × 3. Two RK4 substeps were used
for h = 1/8, 1/16 and 1/32. The measured orders were 1.997–2.003 for
the magnetic field and 2.018–2.092 for velocity. The gate for each
order was 1.8–2.2. At h = 1/32 the maximum relative errors were below
7.26 × 10⁻⁵ and 9.70 × 10⁻⁵ respectively. The largest absolute frequency
error was below 5.75 × 10⁻⁵. All three limits were 10⁻³.

The first Float32 run stopped on cancellation of intermediate RK4
rates for an almost stationary axial field. The device now retries an
inconclusive native combination with the shared error-free sums and
checks the final rounding before publication. Unresolved combinations
still reject the step. This temporal refinement uses a smooth,
node-aligned wave.

At unit spacing the stencil gain G is 1 for node-aligned NGP and
CIC, (3 + cos k)/4 for TSC and (2 + cos k)/3 for PCS. Scattering
and gathering each contribute a factor G. In the (b, u) basis the
signed frequency matrix has rows (k², Gk) and (Gk, G² − 1), giving

```text
ω² − (k² + G² − 1)ω − k² = 0
u/b = Gk / (ω + 1 − G²).
```

The [extended dispersion run](../benchmark/measurements/cuda_hybrid_null_2026_12_29/README.md)
tests both signs on a Float32 11 × 3 × 2 grid for all four shapes
and on a Float64 11 × 3 grid for PCS. At the finest interval it checks
that using the ideal Alfvén frequency ±k, reversing the sign or replacing a spline
by a point particle gives a distinguishable frequency. The original
space and time grids and tolerances remain in the driver.

## Mesh and particle refinements

The [independent refinement driver](../benchmark/cuda_hybrid_refinement.jl)
uses D1 Float64 CIC, length 8 and final time 1/4. One marker at the center
of each cell gives a CIC gain of cos(k Δx/2) between staggered samples.
At fixed h = 1/512, the 8, 16 and 32 cell meshes yielded orders
1.975–1.997 for the field and 1.929–1.990 for ion velocity across the
two branches. Each fell inside the required interval 1.8–2.2. Reversing
the Hall sign, dropping the Hall term or changing the sign of the
frequency predicted a relative field error above 0.05 on the finest
mesh. The acceptance ceiling for the correct model was 0.01.

For particle noise the grid had 16 cells, h = 1/64 and P independent,
uniform positions in each cell. Two adjacent cells contribute to the
initial nodal density. Each contributes a sample mean with variance
1/(12P), so the predicted RMS density error is 1/√(6P). Magnetic
field and ion bulk velocity were compared to the same discretization
with 512 evenly spaced particles per cell, normalized by the respective
wave amplitudes. The following RMS values use seeds 701201 to 701212.
The exponent uses the endpoints of the range. The other two levels
test monotonicity.

| Observable | P = 4 | P = 16 | P = 64 | P = 256 | Exponent | Four held-out seeds |
|---|---:|---:|---:|---:|---:|---:|
| Initial density | 0.22292 | 0.09880 | 0.04754 | 0.02317 | 0.544 | 0.525 |
| Final magnetic wave | 0.06217 | 0.02910 | 0.01384 | 0.00680 | 0.532 | 0.542 |
| Final velocity wave | 0.03391 | 0.01590 | 0.00783 | 0.00404 | 0.511 | 0.547 |

The fit required 0.35–0.65 and seeds 701213 to 701216 had a separate
0.25–0.75 gate. Density RMS divided by its prediction ranged from
0.809 to 1.092, inside 0.65–1.35. These finite samples characterize
stratified loading over a quarter time unit. They do not bound
long-time noise or results on other shapes. All 247 assertions passed
on [CUDA.jl 6.4.1](../benchmark/measurements/cuda_hybrid_2026_12_26/refinement-641.txt)
and [6.6.0](../benchmark/measurements/cuda_hybrid_2026_12_26/refinement-660.txt).

## Tensor weights close to underflow

The [CIC quotient](../benchmark/measurements/cuda_explicit_cic_2026_12_29/README.md) must retain the nonzero
displacement from the first node. A vanished weight in the ordinary
chart causes rejection. Compensated Float32 coordinates can retain
the same displacement through a wider quotient.

For a PCS marker at distance r from the first node in cell units, the
far node receives r³/6. At r = 2⁻⁵⁰ this rounds to zero in Float32.
Multiplication by a field of 2¹⁰⁰ should give 2⁻⁵⁰/6. Ordinary Float32
coordinates now evaluate subnormal or vanished cubic tails in Float64
before applying the field or source. Native Float32 tensor factors
must give a nonzero product of at least 2⁻⁴⁵⁰, preserving the range
required by the signed charge bins. A zero distance still gives zero.
The resident solvers reject a positive cubic weight that cannot be
resolved as a normal Float64 number. Earlier records with lost charge
can fail reconstruction on load.

For a three-dimensional Float64 PCS stencil with offset 2⁻¹¹⁹ on
each axis, the weight at the far corner rounds to zero if computed
separately. A field of 2⁸⁹⁰ at that corner contributes
1.5104871453700287 × 10⁻⁵⁷ to the gathered field. Multiplying each
factor into the field preserves the term. The CPU and CUDA tests use
a marker of weight 2²⁰⁰ to check the adjoint work of 2427.259259259259.
Device deposition tests the smallest nonzero per-axis weights in the
same order as the scatter. The Cartesian and specialized D1 hybrid
gathers also reject a weighted field sample that vanishes despite a
nonzero field and nonzero represented shape factors. They check the
sample after retrying a tiny tensor weight with the field first. An
exactly zero factor or cancellation between samples remains valid.
In a shared-host run, the median CPU Float64 3D PCS
vector gather for 2048 markers increased from about 514 to 546 μs.
Normal-range results were bitwise unchanged with zero heap allocations.

## Device motion and reductions

The [primitive suite](../test/device/cuda_primitives.jl) checks the
specialized D1 Float64 and Cartesian D3 Float32 and Float64 pushes
directly with scalar indexing disabled. For each row it substitutes
the result into the implicit midpoint Lorentz equation,

```text
v₁ − v₀ = (q/m) k [E + (v₀ + v₁) × B / 2].
```

Here k = 3/32 is the kick interval while h = 1/8 is the drift interval.
The largest component residual must be at most 64 machine epsilons
in the normalized sample. Reversing the magnetic sign and dropping the
electric force must each produce a residual above 0.01 on the nonuniform
rows. The wrapping reference takes the exact rational remainder of
the represented drift at h/2 and h. It tests exact crossings,
negative and positive winding, and velocities as large as the largest
consecutive integer in the storage precision. It does not add precision
to the position before wrapping.

The row counts 0, 1, 2, 255, 256, 257 and 513 check inactive lanes,
partial blocks and exact multiples. The tests compare every motion
scale and the reduced extrema, then inject a nonfinite field into
row 257 and check its index in the failure record. These 613 additional
checks brought the suite to 2,137 passes on each CUDA.jl version.
