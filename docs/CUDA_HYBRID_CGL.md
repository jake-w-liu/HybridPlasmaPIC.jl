# Gyrotropic CGL electron pressure on CUDA

The [Cartesian implementation](CUDA_CARTESIAN_HYBRID.md#algebraic-cgl-pressure)
extends algebraic CGL to three spatial dimensions, both storage
precisions and all four shapes. This page describes the specialized
D1 path and its original checkpoint layouts.

The [resident CUDA hybrid solver](CUDA_HYBRID.md) accepts `HybridModel(CGLElectrons(p_perp0, p_par0, n0, B0); nfloor)` with Float64, ideal massless Ohm coefficients, periodic D1/3V and CIC or TSC. Supply a magnetic seed with a constant axial component and `|B| ≥ 1e-12` at every point. This keeps the actual field magnitude above the cutoff used by the serial stress operator. The same bound applies to every stage. Both reference pressures may be zero.

```julia
model = HybridModel(CGLElectrons(0.04, 0.06, 1.0, 1.0); nfloor=1e-8)
B = (dev(ones(N)), dev([0.08*sinpi(2j/N) for j in 0:N-1]), dev(zeros(N)))
st = cuda_hybrid_stepper((N,), (L,), model, species; dt=1e-4, NB=2, B=B)
init!(st)
step!(st)
```

Use the companion guide's `dev`, `N`, `L` and `species` setup. The example's transverse field varies in space, so the tensor can exert a transverse pressure force even though the mesh has only one spatial axis.

The electron pressures obey the algebraic invariants `p_perp/(n|B|) = Cperp` and `p_parallel |B|²/n³ = Cpar` using the supplied closure's stored coefficients. The device evaluates both pressures with scaled Float64 mantissas at each RK4 magnetic stage using its actual trial field and frozen midpoint density. For `b=B/|B|` and `d=p_parallel-p_perp`, the three force components are

```text
div(P) = (Dx(p_perp) + Dx(d bx bx), Dx(d bx by), Dx(d bx bz)).
```

The odd spectral derivative `Dx` uses the same centered Nyquist convention as the scalar hybrid. All three force components enter `E` with the factor `-1/n` before Faraday and at the particle gather endpoints. At the closing boundary the pressures and stresses use the final predictor density and accepted magnetic field. Pressure, force, fields, particles and the opening witness publish together. A failed density, magnetic magnitude or arithmetic bound leaves the prior accepted state in place.

`cuda_hybrid_host_snapshot(st)` exposes `fields.pe` as perpendicular pressure and `gyrotropic.fields.parallel` as parallel pressure. `gyrotropic.fields.stress` stores the three anisotropic terms `(d bx bx, d bx by, d bx bz)`; add perpendicular pressure to its first component for `Pxx`. The full available divergence and the represented magnetic magnitude are also saved. `cuda_hybrid_host_diagnostics(st)` reports the represented electron internal energy `∫(p_perp + p_parallel/2) dx`, exact absolute defects of both invariants relative to the stored coefficients, and maximum absolute force in each component. Total energy estimates retain the solver's field and velocity phases.

Raw and archived checkpoints use schemas 13 and 14 for CIC and TSC. Restore rederives the closing principal pressures, stress, divergence, reciprocal density, electric field and current. For an advanced state it also replays the latest magnetic RK4 cycle from the saved opening B, midpoint moments and accepted duration. Replay covers the field stages and endpoint constitutive law. It uses stored midpoint moments because floating-point atomic deposition can accumulate in different orders.

The owner covers one CUDA device and the algebraic CGL closure. Kinetic stabilization, evolving gyrotropic pressure, heat transport, and resistivity are outside this configuration. Magnetic and firehose or mirror dynamics can require a smaller interval than an isotropic run.
