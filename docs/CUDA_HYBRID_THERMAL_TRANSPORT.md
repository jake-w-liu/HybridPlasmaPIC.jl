# Field-aligned electron heat transport on CUDA

The [resident CUDA hybrid solver](CUDA_HYBRID.md) advances live scalar electron pressure in D1/3V with `HybridModel(FieldAlignedConductingElectrons(γ; κ_parallel, κ_perpendicular); nfloor)`. This mode uses ideal massless Ohm coefficients, Float64, periodic boundaries, and CIC or TSC. Pass `pe` to `cuda_hybrid_stepper` as a normal or zero, nonnegative Float64 device vector on the same device as the ions. The default seed is a cold, zero-pressure state. With unequal conductivities, seed a magnetic field with nonzero magnitude at every grid point. Use `init!` before the first step.

```julia
model = HybridModel(FieldAlignedConductingElectrons(5/3;
    κ_parallel=0.04, κ_perpendicular=0.01); nfloor=1e-8)
pressure = dev([0.1 + 0.01*cospi(2j/N) for j in 0:N-1])
B = (dev(ones(N)), dev(fill(0.6, N)), dev(zeros(N)))
st = cuda_hybrid_stepper((N,), (L,), model, species;
    dt=1e-4, NB=2, B=B, pe=pressure)
init!(st)
step!(st)
```

The example assumes the `dev`, `N`, `L`, and `species` setup in the companion guide. It supplies a tilted magnetic field so both parallel and perpendicular conductivities contribute to axial heat transfer.

Pressure and the two transverse magnetic components share the hybrid stepper's frozen-midpoint RK4 stages. In D1 the axial electron velocity equals the axial charge-weighted ion velocity because `Jx=0`. Pressure uses the odd spectral derivative for advection and compression. The device evaluates `T=pe/n` from the actual stage pressure and frozen density and forms the full three-component magnetic projection

```text
Kxx = (κ_parallel*Bx^2 + κ_perpendicular*(By^2+Bz^2)) / |B|^2 .
```

By default `heat_operator=:spectral` uses the same spatial operator as
the serial conducting closure. Let D be the odd Fourier derivative and N
the projector onto the alternating mode times its absolute wavenumber
(zero for odd grids). Two applications of the full complex derivative,
with the represented nodal Kxx between them, give
`real((D+iN) Kxx (D+iN) T) = D Kxx D T - N Kxx N T`.
The device subtracts the minimum represented temperature before the
first transform and the mean source after the second. The pressure rate
includes the factor γ−1. The frozen diffusion bound requires
`(h/NB)(γ−1) κ_max max(k_full²)/min(n) < 2.785`. The Float64 device
quotient and sums can differ from the wider host computation, especially
when the temperature variation is close to the rounding error.

Set `heat_operator=:faces` for the original discretization. Each periodic face uses the arithmetic mean of its adjacent `Kxx` values and the difference in their temperatures. The same represented face transfer enters adjacent pressure equations with opposite signs. This centered face operator acts on the axial Nyquist component and captures variable conductivity from changing transverse magnetic fields. It is a different spatial stencil from the CPU spectral heat operator. Equal conductivities take the continuous isotropic limit at zero field.

The face method checks the explicit heat bound `2(h/NB) a κ_max ≤ min(n)`, where `a` is the represented `(γ−1)/dx²`. This is a bound for the conductive graph. Choose an interval that also resolves advection, compression, and the Hall wave. The solver rejects unsupported materialization, density-floor activation, negative stage pressure, and undefined field direction before publishing. Rejection and zero duration preserve the accepted fields, pressure, particles, clock and latest thermal work.

`cuda_hybrid_host_diagnostics` reports the represented electron internal energy and exact rational sums of the latest stage-integrated adiabatic and conduction increments. Paired conductive transfers have zero net source before finite arithmetic. `conduction_materialization_exact` measures the signed net represented conductive increment, and `pressure_update_materialization_exact` is the difference between the actual pressure change and the two represented increments. These quantities expose the roundoff in the thermal ledger. The split time integration does not impose exact total energy conservation.

Raw and archived checkpoints use schemas 15 and 16 for spectral CIC and TSC. The face method retains schemas 11 and 12. Select the matching heat operator before loading an earlier record. The reader rejects a mismatch before publication. The files include opening pressure and B, frozen moments, latest thermal increments, the opening clock and completed endpoint fields. Both writers and readers check the opening clock, endpoint pressure gradient, density reciprocal, electric field and current and replay all latest field, pressure and thermal work stages from the saved midpoint moments before publishing. Atomic particle deposition remains outside the exact replay scope. The closure is resident on a single NVIDIA device. Transverse spatial heat exchange, dissipative Ohm heating and collective multi-device runs remain separate.
