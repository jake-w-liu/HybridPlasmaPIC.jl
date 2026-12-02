# Flux-limited electron conduction

`FluxLimitedConductingElectrons` evolves scalar electron pressure on a
serial periodic CPU `HybridStepper`. It uses the existing joint pressure and
magnetic field RK4 stages. It supports 1D–3D Float32/Float64 Fourier grids,
NGP/CIC/TSC, a unit-charge ion population or an ordered positive-ion
collection, and the existing constant `η, ηH ≥ 0` transport with `de2 = 0`.

```julia
closure = FluxLimitedConductingElectrons(
    5 / 3;
    kappa = 0.01,
    electron_mass = 1 / 1836,
    conductivity = :constant,
)
model = HybridModel(closure)
```

Initialize the model's stored pressure and magnetic field before `init!`.
The code uses actual deposited electron density and the exact original
pressure/density quotient Θ = pe/ne at each pressure stage. Conductivity
`:constant` uses `kappa` directly. With `:spitzer`, the normalized conductivity
is `kappa*(Θ/reference_temperature)^(5/2)`. The caller supplies the reference
conductivity in code units. The closure validates both its stored coefficients
and their representability at grid precision. The operator uses the original
stored coefficients. The default α evaluates `0.4*sqrt(2/pi)` in Float64 before
conversion to the closure type. Use the explicit `{Float32}` constructor to
choose Float32 coefficient storage.

The physical model limits the flux by
`q_sat = α*pe*sqrt(Θ/electron_mass)`, with electron mass in reference ion-mass
units. The flux is `-κ(Θ)*grad(Θ)/(1 + κ(Θ)*abs(grad(Θ))/q_sat)` where the
absolute value is the gradient's vector norm. Heat flux is measured in
reference pressure times Alfvén speed. The empirical electron cap comes from
[Cowie and McKee, Eq. 7](https://adsabs.harvard.edu/pdf/1977ApJ...211..135C).
The harmonic transition and reference temperature exponent correspond to
[Orlando et al., Eqs. 2–4](https://www.pas.rochester.edu/~shuleli/0706/orlando2005.pdf).

## Fourier stages

The represented gradient consists of the real odd derivative D and the
positive diagonal Nyquist channel N for each even axis. The mobility is
shared over the entire vector. With `q = -a*(DΘ,NΘ)` the heat source is
`H = -Σ D_d q_Dd + Σ N_d q_Nd`. Odd and Nyquist operators both kill constants,
with `D* = -D` and `N* = N`. For ideal transforms their joint squared
wavenumbers recover the full classical Laplacian at constant conductivity
when the limiter is removed. The Nyquist channel is a discrete completion of
the operator. The first D components represent spatial heat flux.

Directed square-root enclosures retain original factors even when a partial
classical flux or thermal speed cannot fit grid precision. The selected
mobility is the lower bound of an interval with width at most
`16*2^-precision(T)` times the lower bound. Both gradient and divergence use
the existing two-term Fourier preparation. Before admitting the computed flux
the code checks the joint cap on the actual prepared residuals plus their
removed line anchors. Exact output line projection gives `sum(H) = 0` before
rounding the complete signed pressure rate. Transform approximation, stage
combination and pressure advection have their own errors.

Write `s = Q(RN_T(γ_grid - 1))` and `g = Q(γ_grid) - 1`, where Q denotes
exact conversion. The computed conductive pressure rate is `s*H`.
At frozen density and positive temperature its scalar entropy derivative is
`V*s/g * Σ H/Θ`, with cell volume V. The operator rejects a negative computed
projected rate. This condition is distinct from the ideal quadratic balance
`<Θ,H> = -Σ a*|(DΘ,NΘ)|²`. The final combined RHS is rounded once, and the
RK step can change density. The gate makes no claim about full-step entropy.

Active nonuniform conduction requires strictly positive pressure. A constant
Θ gives an exact zero heat source, including the wholly cold extension where
the entropy derivative is undefined. A mixture of cold and warm pressure
rejects. Zero kappa uses the old transport arithmetic and does not prepare
the quotient or flux. The frozen pure-diffusion timestep check uses actual
density and the classical conductivity at each actual RK stage.
`recommended_dt` uses the current maximum pressure and `nfloor` for its
Spitzer estimate. The nonlinear coupled stages can still reject a recommended
step. Reduce and refine the timestep for the intended simulation.

## Constant field-aligned conductivity

Use `FieldAlignedFluxLimitedConductingElectrons` with `κ_parallel` and
`κ_perpendicular` to keep directional heat transport under the same physical
saturation law. Both conductivities are fixed normalized scalars. This
closure does not apply the isotropic Spitzer temperature law to the tensor.

```julia
closure = FieldAlignedFluxLimitedConductingElectrons(
    5 / 3;
    κ_parallel = 0.02,
    κ_perpendicular = 0.005,
    electron_mass = 1 / 1836,
)
```

At each actual pressure stage let
`A = κ_perpendicular*I + (κ_parallel-κ_perpendicular)*B*Bᵀ/(B·B)`.
The projector uses the three original stored components of B. Unequal
coefficients require finite nonzero B, including at initialization,
completed boundaries and restore. An exactly parallel-only or
perpendicular-only conductivity is admissible. The equal-coefficient
limit follows the constant-isotropic arithmetic and does not require
nonzero B. Two zero coefficients follow inactive transport.

Pad the odd spatial gradient `G_D` with zeros outside the grid dimensions
and form the physical classical flux magnitude from all three components of
`P=A*G_D`. The Nyquist completion uses `P_N,d=A_dd*N_d(Θ)` on each represented
axis. One harmonic scale is shared by these rows:

```text
ℓ = 1 / (1 + sqrt((|P|² + |P_N|²)/q_sat²))
q_D = -ℓ P
q_N = -ℓ P_N
```

An out-of-plane component has zero divergence in D<3 but still limits the
physical flux. Its exact square is subtracted from the local cap budget
before the prepared odd and Nyquist components are checked. This certifies
the same joint cap for the actual prepared inputs to the transforms and their
remaining physical components. Only the represented odd and Nyquist rows
enter the conservative source. Axis-line projection preserves zero global
mean. In ideal channels, `sum(Θ*H) = -sum(ℓ*(G_Dᵀ A G_D + Σ A_dd G_N,d²))`
is nonpositive since A is positive semidefinite. The code checks projected
entropy separately from that quadratic argument. For each frozen stage,
`max(κ_parallel, κ_perpendicular)` bounds the effective tensor norm and
sets the conservative pure-diffusion cap.

## Diagnostics and restart

`electron_conduction_diagnostics(st, species)` deposits fresh density at the
current positions and evaluates the same projected source without changing
physical state. It records the exact pre-rounding internal energy and variance
rates, ideal quadratic channel dissipation, measured adjoint defect, and the
maximum squared cap fractions before and after flux preparation. At positive
temperature the reported entropy target, chain-rule defect and measured
adjoint defect sum to the computed conductive entropy rate. The report
labels wholly cold and inactive domains. It describes the current snapshot.
Complete-RHS publication rounding and previous stages are outside this
diagnostic.

Policy-4 raw checkpoints and archives save all present closure parameters,
pressure, carried force, fields, phase and clock. They validate the exact
saturation, channel, two-preparation and admission tags and reconstruct
derived scratch. A plain matching-concrete-type destination can restore
active saved parameters into an initially zero-conductivity instance.
Policy 5 adds the original conductivity pair and requires the full-tensor
cap and magnetic direction tags. It validates the incoming magnetic field
under the saved coefficient pair. Policies 1–4 retain their existing
valid payloads. Collisional composition
retains its fixed model and outer checkpoint schema. Optional electron–ion
thermal exchange requires exact agreement with its bound electron mass and
uses the existing grid gamma requirement of 5/3.

The focused tests use independent four-point Fourier rows, a negative-entropy
witness, complete steps, rollback and raw/archive continuation. Minimum/latest
Julia CI and full-step resource validation are pending for the field-aligned
extension. Its controls compare against independent dense-tensor Fourier rows,
test the omitted physical component's effect, and exercise the lifecycle and
restart. Mixed cold fronts, state-dependent tensor coefficients, arbitrary
coefficient fields, physical boundaries, implicit, device and MPI execution
remain outside this implementation.
