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

Each periodic face uses the arithmetic mean of its adjacent `Kxx` values and the difference in their temperatures. The same represented face transfer enters adjacent pressure equations with opposite signs. This centered face operator acts on the axial Nyquist component and captures variable conductivity from changing transverse magnetic fields. It is a different spatial stencil from the CPU spectral heat operator. Equal conductivities take the continuous isotropic limit at zero field.

Each RK4 interval checks the explicit heat bound `2(h/NB) a κ_max ≤ min(n)`, where `a` is the represented `(γ−1)/dx²`. This is a bound for the conductive graph. Choose an interval that also resolves advection, compression, and the Hall wave. The solver rejects unsupported materialization, density-floor activation, negative stage pressure, and undefined field direction before publishing. Rejection and zero duration preserve the accepted fields, pressure, particles, clock and latest thermal work.

`cuda_hybrid_host_diagnostics` reports the represented electron internal energy and exact rational sums of the latest stage-integrated adiabatic and conduction increments. Paired conductive transfers have zero net source before finite arithmetic. `conduction_materialization_exact` measures the signed net represented conductive increment, and `pressure_update_materialization_exact` is the difference between the actual pressure change and the two represented increments. These quantities expose the roundoff in the thermal ledger. The split time integration does not impose exact total energy conservation.

Raw and archived checkpoints use schemas 11 and 12 for CIC and TSC. They include opening pressure and B, frozen moments, latest thermal increments, the opening clock and completed endpoint fields. Restore checks the endpoint pressure gradient, density reciprocal, electric field and current and replays all latest field and pressure stages from the saved midpoint moments before publishing. Atomic particle deposition remains outside the exact replay scope. The closure is resident on a single NVIDIA device. Transverse spatial heat exchange, dissipative Ohm heating and collective multi-device runs remain separate.
