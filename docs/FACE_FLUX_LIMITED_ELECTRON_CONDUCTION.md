# Face flux-limited conduction across cold fronts

Two closures conduct electron heat through cell faces instead of Fourier
modes, so the stored scalar pressure may contain exactly cold cells next to
warm ones:

- `FaceFluxLimitedConductingElectrons`: constant isotropic conductivity with a
  hot-donor cap on each face (checkpoint policy 7 in 1D, 8 in 2D/3D).
- `JointFaceFluxLimitedConductingElectrons`: field-aligned tensor conductivity
  with one cap per donor cell (policy 9).

Both run on the explicit serial periodic CPU `HybridStepper` (scalar or
collection ion interface) on Cartesian 1D–3D `FourierGrid`s, with constant
`η, ηH ≥ 0` and `de2 = 0`. `CollisionalHybridStepper` rejects them. The deposited midpoint
density must be finite and at least `nfloor`. For positive-pressure states the
spectral closures in
[FLUX_LIMITED_ELECTRON_CONDUCTION.md](FLUX_LIMITED_ELECTRON_CONDUCTION.md) are
an alternative.

```julia
closure = FaceFluxLimitedConductingElectrons(; kappa = 0.03, electron_mass = 1 / 1836)
model = HybridModel(closure; nfloor = 1e-6)
```

`γ` defaults to 5/3 and `alpha` to `0.4*sqrt(2/pi)`. Build the
`HybridStepper`, set the stored pressure (zeros mark the cold region) and B,
then call `init!`. With `kappa = 0` the ordinary transport stages run without
conductive half maps.

## Face law

Let `Θ = pₑ/n`. Cell `i` shares a face with its forward periodic neighbour
`i+e_d` on each axis `d`; `H` is the hotter of the two cells. Positive flux
points forward.

```text
q_class   = κ (Θ[i] − Θ[i+e_d]) / dx[d]
q_sat     = α pₑ[H] sqrt(Θ[H] / mₑ)
q_d[i]    = q_class q_sat / (q_sat + |q_class|)
dpₑ[i]/dt = (γ−1) Σ_d (q_d[i−e_d] − q_d[i]) / dx[d]
```

Equal temperatures, including two cold cells, give zero flux. A hot donor can
heat a cold receiver. The cap root is rounded down, so each face flux stays
strictly below its hot-side cap. Each face is capped independently.

## Coupled step

Each magnetic subcycle `h = dt/NB` is a Strang split: a conduction map of
width `h/2`, the usual coupled B/pressure RK4 step, then another `h/2`
conduction map. Each conduction map is a two-stage SSPRK2 step that uses the
midpoint density and recomputes `Θ` and the hot donor at each stage.
Temperatures, fluxes and limits are rounded toward zero to 128 bits. All later
sums are exact, so both cells of a face take the same transfer. The final
pressure is rounded to its storage type.

The isolated conduction step requires

```text
h (γ−1) κ Σ_d 1/dx[d]² / min(n) < 1
```

Under this bound each Euler stage is a density-weighted convex combination of
neighbouring temperatures. Before the final rounding the map therefore conserves
thermal energy exactly, keeps pressure nonnegative and stays within the initial
temperature range up to the 128-bit rounding. Rounding the final pressure gives a small signed energy
defect, which is reported. A positive cell stays positive after rounding.
Singleton axes transfer nothing but are still counted in the bound.

`recommended_dt(stepper; NB)` applies the same rule with `nfloor` as the
density bound. The interior Hall/RK4 stages still require finite nonnegative
pressure; a failed stage rejects the whole step and restores fields, particles,
clocks and thermal receipts. The split does not by itself set the temporal
order of the full particle–field scheme.

## Entropy, diagnostics and restart

For positive pressure the conductive entropy at fixed density is
`prod(dx) Σ n log Θ / (γ−1)`. Each Euler stage, and so the SSPRK2 map,
cannot decrease it before the final rounding. A map that starts with a cold cell begins at entropy
−∞ and contributes no finite entropy term.

`face_flux_conduction_diagnostics(stepper)` returns `last` and `cumulative`
receipts over both conductive half maps of every subcycle (not the interior
Hall/transport stages):

| Field | Meaning |
| --- | --- |
| `storage_energy` | signed thermal-energy defect from rounding |
| `finite_entropy_bounds` | interval enclosing the represented entropy change |
| `max_cap_fraction_squared` | largest squared fraction of the cap used |
| `maps`, `finite_entropy_maps` | total maps; maps with finite entropy |
| `negative_entropy_maps`, `unresolved_entropy_maps` | represented decrease; sign not resolved |
| `cold_to_positive_maps`, `remaining_cold_maps` | maps that end fully warm; maps that stay cold |
| `warmed_cells` | individual cold-to-positive cell transitions |

These counts never alter an accepted trajectory. The joint closure adds
`saturation_scope = :joint_directional_donor`.

Raw checkpoints and checksummed archives store the closure coefficients, step
phase and thermal receipts. Policy 7 (1D) and policy 8 (2D/3D, bound to the
grid dimensions and spacings) cover the isotropic closure. Restore rebuilds
face scratch. For active conduction, each accepted subcycle contributes two
half maps. Subtracting the last step from the cumulative record must leave
at least one pair for each earlier step. The remaining entropy bounds must
agree with the remaining counts of negative and unresolved maps. The cap
fraction is a maximum, so it only bounds the earlier values.

The [restart tests at `1bbba1d3`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875554678/job/160382559216)
exercise these checks with one subcycle followed by two, under both the
isotropic and joint closures. The [joint reference](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51875558468/job/160382569900)
reproduced the 64² errors and the exact cold-front cap fraction below.

## Joint field-aligned face cap

```julia
closure = JointFaceFluxLimitedConductingElectrons(5/3;
    kappa_parallel = 0.03, kappa_perpendicular = 0.003,
    magnetic_scale = 0.1, electron_mass = 1/1836,
    reference_temperature = 1.0)
```

Defaults: `kappa_perpendicular = kappa_parallel`, `magnetic_scale = 1`,
`reference_temperature = nothing`. The constructor requires
`κ∥ ≥ κ⊥ ≥ 0` and a positive field scale `B₀`. The tensor uses all three
components of B in any dimension:

```text
K(B) = κ∥ I − (κ∥ − κ⊥) (|B|² I − B Bᵀ) / (|B|² + B₀²)
```

It is isotropic at a magnetic null and carries oblique heat through its
off-diagonal terms. With a `reference_temperature`, `K` is multiplied by
`min((Θ/Θref)^(5/2), 1)`. Each half map uses its own magnetic field and each
Euler stage recomputes `Θ`. Setting both conductivities to zero disables the
maps.

Discretization:

- Warm edges use the harmonic endpoint temperature `m = 2ΘᵢΘⱼ/(Θᵢ+Θⱼ)` and
  the weighted entropy gradient `v_d = m σ (1/Θᵢ − 1/Θⱼ)/dx[d]` (`σ` is the
  edge orientation). The matched adjoint makes the warm entropy production
  proportional to `vᵀ K v ≥ 0`
  ([anisotropic diffusion and discrete entropy](https://arxiv.org/abs/0707.2616)).
- Edges with a cold endpoint use a diagonal flux from the temperature
  difference and the hot-side coefficient, so they can warm a cold cell.
- Donor cap: the Euclidean norm of a donor's per-axis outgoing demand is
  limited by `q_sat/(q_sat + demand)`
  ([Cowie and McKee 1977](https://www.pas.rochester.edu/~shuleli/docs/cowiemckee1977.pdf)).
  A second limit keeps the outgoing pressure in one Euler stage at most half
  the starting pressure. Opposite faces never cancel in the cap test.
- On an all-warm stage, with `rᵢ = Δpᵢ/pᵢ ≥ −1/2`, an extra common scale
  `Σ nᵢ rᵢ / Σ nᵢ rᵢ²` is applied when needed so that the ideal entropy
  cannot decrease.

The policy guarantees nonnegative pressure and nondecreasing global ideal
entropy; oblique flux can still move heat against the temperature difference
on a single warm face.

The isolated conduction bound for a full subcycle is

```text
8 h (γ−1) κ∥ (Σ_d 1/dx[d])² / min(n) < 1
```

and drives `recommended_dt` with `nfloor`. Policy 9 stores the operator,
limiter and the constant or capped-Spitzer choice.

## Joint tensor reference

Run [the reference campaign](../benchmark/limited_heat_reference.jl) with
`julia --startup-file=no --threads=1 --project=. benchmark/limited_heat_reference.jl`.
At unit density and γ = 2, set θ = x + y, p = 1 + cos(θ)/8 and
B = (1, ±1, sin θ). The spatial reference differentiates
`[(1,1) K (1,1)ᵀ] dp/dθ` analytically and integrates the corresponding
entropy production over a period. The 16², 32² and 64² grids must give
orders 1.75–2.25 and final relative errors below 1% for both the source
and entropy rate. The two orientations use constant and capped Spitzer
coefficients, respectively, with a large finite flux cap.

A full hybrid step also evolves a 2×2 checkerboard with pressures 1 and 0.
At B = (1,0,0), the two axes initially demand heat in the ratio 4 to 3.
The vector demand is five times the cap, so the squared fraction after
limiting must equal 25/36. A two-temperature calculation checks the
pressure, storage energy and finite entropy alongside cold-cell warming,
rollback at the strict step bound and checkpoint continuation.

[Julia 1.13.5 at `5c7d5ec4`](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/49458316816/job/152248826521)
passed 946 regression checks and both reference cases. Source orders ranged
from 1.928 to 1.984 and entropy orders from 2.001 to 2.003. At 64² the
largest relative errors were 0.227% for the source and 0.0585% for entropy.
The two checkerboards gave the exact squared cap fraction 25/36. The
largest absolute pressure error was `1.12e-16`.

These Float64 cases cover periodic serial transport. Collisional composition,
MPI, GPU and nonperiodic boundaries remain outside the face closures.

## Package gates

Record of P40 for the [gates of every package](OPENCODE_IMPLEMENTATION_HANDOFF.md#acceptance-contract-for-every-package).
It covers the closures of this guide and the [spectral ones](FLUX_LIMITED_ELECTRON_CONDUCTION.md)
in the periodic hybrid model. The other models that use limited heat are named in the
[package status](OPENCODE_PACKAGE_STATUS.md).

| Gate | Result | Evidence |
| --- | --- | --- |
| G1 model | pass | Laws, caps, steps, entropy and limits are in the two guides. |
| G2 architecture | pass | One set of cell formulas serves the serial and the distributed spectral fluxes, and both face closures share their half steps, storage and reports. Each has its own law for a cell. |
| G3 discriminators | pass | [Seeded faults](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51395587411): 39 of 60 noticed. The real gaps have [tests](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51397418697) since `f8613bd8`. The others change a repeated check, the margin of an error bound, or a part that other files test. |
| G4 independent result | pass | The [joint reference](#joint-tensor-reference) gives the orders 1.93 to 2.00 for source and entropy. The [field-aligned reference](FLUX_LIMITED_ELECTRON_CONDUCTION.md#tests-and-limits) agrees with exact integrals. Tests compare each closure with matrices, and one step of each face law with plain formulas for random densities and fields. |
| G5 failure | pass | `test/integrators/extrapolated_leapfrog.jl` checks that a rejected stage or start brings back the whole plasma. |
| G6 persistence | pass | The same file continues every closure from a checkpoint and refuses damaged electron records. |
| G7 compiler and CI | pass | [Full CI](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/51505604915) passed at `0d0b00df`. |
| G8 backends | pending | The distributed model has one harmonic cap. No limited closure runs on a GPU, and the face closures are serial. |
| G9 resources and review | pending | FACE-COST-001 and SERIAL-HEAT-COST-001 in the [cost record](DEEP_DEBUG_TRACKER.md) give times before and after with equal states, but from different machines. A comparison in one job is missing. HALL-COST-002 covers the open Hall model. |
| G10 documentation | pass | The two guides, [package status](OPENCODE_PACKAGE_STATUS.md) and [support matrix](OPENCODE_SUPPORT_MATRIX.md). |
