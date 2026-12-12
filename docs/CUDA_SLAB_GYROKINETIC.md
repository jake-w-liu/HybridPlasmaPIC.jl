# Resident CUDA full-f slab gyrokinetics

`cuda_slab_gyrokinetic_pic` evolves signed gyrocentres and a self-consistent
electrostatic potential on one NVIDIA device. It implements the collisionless
kinetic branch of the [full-f slab model](SLAB_GYROKINETIC.md) for a uniform
positive guide field and a three-dimensional periodic Float64 grid.

```julia
using HybridPlasmaPIC
import CUDA

ion = GyrocentreSet{Float64}(2; q=1.0, m=1.0)
electron = GyrocentreSet{Float64}(2; q=-1.0, m=0.1)
ion.X[1] .= (2.0, 6.0)
electron.X[1] .= (2.01, 5.99)
ion.X[2] .= (1.0, 4.0)
electron.X[2] .= ion.X[2]
ion.X[3] .= (2.0, 5.0)
electron.X[3] .= ion.X[3]
ion.mu .= 0.01
electron.mu .= 0.005
model = cuda_slab_gyrokinetic_pic(
    (9, 9, 9), (8.0, 8.0, 8.0), [ion, electron];
    B0=1.0, permittivity=1.0, dt=1e-3, nring=16,
)
step!(model)
report = slab_gyrokinetic_diagnostics(model)
```

The constructor uploads detached seed arrays and returns a ready state. The
ordered populations must have exactly neutral represented charge
`Σₛ qₛ Σₚ wₛₚ = 0`, with positive total mass and nonzero charged inventory.
Individual populations can be empty. The fixed policy includes species
factors, marker counts, magnetic moments, weights, IDs and tags. `init!(model)`
resets the clock and work from the current synchronized phase.

## Rings, field, and time phases

Use coherent SI-form units as for the CPU slab. Physical magnetic moment
`μ=m v_perp²/(2 B0)` gives a fixed ring radius
`ρ_L²=2m μ/(q² B0)`. Each positive radius samples `nring` regularly spaced
points in the perpendicular plane. Zero radius uses the equivalent point
sample. The signed TSC charge terms are rounded Float64 values accumulated
in integer bins, so their nodal sums do not depend on GPU arrival order. The
potential force averages the derivatives of those same local TSC basis
functions. Difference-based derivatives give exactly zero force for a
constant represented potential.

The polarization coefficient uses the fixed mass inventory
`χ = Σₛ mₛ Σₚ wₛₚ/(B0² V)`. The field equation for nonzero modes is

```text
[χ(kx²+ky²) + ε(kx²+ky²+kz²)] φ_k = ρ_k
```

where `ε` is the supplied positive permittivity. The full wavenumbers include
Nyquist modes. The DC potential is fixed to zero. A fresh forward transform
of the stored real potential checks the represented modal equation and zero
gauge. The deposited density's DC mode must agree with the exactly neutral
inventory within the numerical deposition and FFT envelope. The constructor
requires at least three points on each periodic axis and at least three ring
points.

The uniform-guide characteristics are

```text
Xdot = (-∂y ψ/B0, ∂x ψ/B0, v_parallel)
v_parallel_dot = -(q/m) ∂z ψ
```

where `ψ` is the ring-averaged potential. Classical RK4 solves for the potential
at all four stages. A fifth solve binds the endpoint density, potential and
field report to the completed particle phase. Position updates wrap in each
periodic axis. The fixed user-chosen timestep controls orbit accuracy. The
interface does not infer it from a gyrokinetic stability certificate.

## Diagnostics and restart

`slab_gyrokinetic_diagnostics(model)` returns the represented residual and
source DC, parallel momentum, parallel and magnetic-moment kinetic energy,
polarization and vacuum field energy, and the maximum `k_perp ρ_L` covered by
the grid and population. The signed work ledger adds measured physical energy
changes of each macro. Those changes include the temporal scheme and numerical
arithmetic. The diagnostic amplitude alone does not certify the gyrokinetic
ordering.

Fields, FFT arrays, marker phases, and accumulation scratch stay resident
during stepping. Normal steps transfer only control and diagnostic scalars.
Calling `cuda_slab_gyrokinetic_snapshot` explicitly downloads the synchronized
cochains, marker arrays and latest opening phase. Raw `save_checkpoint` /
`load_checkpoint!` and `archive_run` / `load_archive!` use the same family
and fixed run policy. Loading verifies the exact fixed marker metadata and
replays the latest RK4 interval on the destination device before publishing
particles, fields or clock. The initial checkpoint replays its field solve.
Rejected stages and failed restores leave the accepted phase available.

The CUDA scope covers the uniform-guide electrostatic model with kinetic
electrons and reference polarization. Mirrors, electromagnetic Ampère
coupling, adiabatic electrons, collisions, weight sources, Float32, MPI and
multiple devices require separate implementations.
