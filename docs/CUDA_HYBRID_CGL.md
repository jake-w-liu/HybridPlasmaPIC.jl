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

The odd spectral derivative `Dx` uses the same centered Nyquist convention as the scalar hybrid. If `abs(Bx)/2 > max(abs(By), abs(Bz))` everywhere, the first component uses the equivalent expression `Dx(p_parallel) - Dx(d (by² + bz²))`. For an exactly axial field it reduces to `Dx(p_parallel)`. This keeps a smaller parallel pressure from disappearing through cancellation with the perpendicular pressure. For example, on a four-node period of length four, `B=(1,0,0)`, density `(1,2,1,1)`, `Cperp=2^60` and `Cpar=1` give a first-node divergence of `7π/4`. Forming the stress difference first erases the parallel pressure.

All three force components enter `E` with the factor `-1/n` before Faraday and at the particle gather endpoints. At the closing boundary the pressures and stresses use the final predictor density and accepted magnetic field. Pressure, force, fields, particles and the opening witness publish together. A failed density, magnetic magnitude or arithmetic bound leaves the prior accepted state in place.

`cuda_hybrid_host_snapshot(st)` exposes `fields.pe` as perpendicular pressure and `gyrotropic.fields.parallel` as parallel pressure. `gyrotropic.fields.stress` stores the three anisotropic terms `(d bx bx, d bx by, d bx bz)`. For a nearly axial field, reconstruct `Pxx` from `p_parallel − d (by² + bz²)` using the saved magnitude and B. When an individual transverse correction falls below the supported range, the solver retries with the combined radius `hypot(by, bz)` and checks the resulting product. The stored divergence is the force used by the solver. The full available divergence and the represented magnetic magnitude are also saved. `cuda_hybrid_host_diagnostics(st)` reports the represented electron internal energy `∫(p_perp + p_parallel/2) dx`, exact absolute defects of both invariants relative to the stored coefficients, and maximum absolute force in each component. Total energy estimates retain the solver's field and velocity phases.

Raw and archived checkpoints use schemas 13 and 14 for CIC and TSC. Both writers and readers rederive the closing principal pressures, stress, divergence, reciprocal density, electric field and current. For an advanced state they also check the opening clock and replay the latest magnetic RK4 cycle from the saved opening B, midpoint moments and accepted duration. Replay uses stored midpoint moments because floating-point atomic deposition can accumulate in different orders.

Policy 2 uses the axial expression above. Restoring and immediately resaving an older policy 1 file preserves its original arithmetic and carried field. The next positive step uses the saved field for the particle kick and evaluates the new stages and endpoint with policy 2.

The owner covers one CUDA device and the algebraic CGL closure. Kinetic stabilization, evolving gyrotropic pressure, heat transport, and resistivity are outside this configuration. Magnetic and firehose or mirror dynamics can require a smaller interval than an isotropic run.
