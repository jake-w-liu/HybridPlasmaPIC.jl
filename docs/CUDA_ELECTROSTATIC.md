# Resident CUDA electrostatic PIC

`cuda_electrostatic_stepper` advances the periodic electrostatic
Vlasov–Poisson system on one NVIDIA device. It supports D1/3V Float64
particles, matched CIC or TSC scatter and gather, a uniform fixed background
charge, and any fixed ordered combination of positive, negative or neutral mobile
species. The CUDA extension owns device fields, cuFFT plans and candidate
particle storage.

```julia
using HybridPlasmaPIC
import CUDA

N, L, np = 64, 2π, 128
p = ParticleSet{1,Float64}(np; q=-1.0, m=1.0)
load_lattice!(p, (0.0,), (L,), (np,))
fill!(p.weight, L / np)
p.v[1] .= 1e-3 .* sin.(p.x[1])

dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
electrons = ParticleSet{1,Float64}(map(dev, p.x), map(dev, p.v),
    dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
st = cuda_electrostatic_stepper((N,), (L,), electrons;
    dt=1e-3, background_charge=1.0, shape=TSC())
init!(st)
step!(st)
budget = cuda_electrostatic_host_diagnostics(st)
```

This model uses electric units with normalized permittivity one. The caller
selects a timestep to resolve the plasma oscillations and particle
transport. The example supplies no general stability or accuracy bound.

## Device map and periodic charge

The default `shape=CIC()` couples to two adjacent grid nodes.
`shape=TSC()` uses three consecutive nodes around the nearest grid node,
with ties to the even node in zero-based indices. All support nodes wrap
periodically. The scatter and both electric half-kick gathers use the
same represented stencil weights. On a two-node mesh, two support entries
can address the same node and both contributions enter the scatter and gather.

Each species deposits nonnegative number weights into its own number
density using a device atomic scatter. The number density is divided by the
represented cell width, multiplied by the signed species charge, and added
to the charge grid in population order. The raw grid includes the fixed
background. Atomic accumulation order can change roundoff.

For a nonzero resolved signed wavenumber, the resident Fourier solve uses
`Êₓ = -im*ρ̂/k`, with one normalization after inverse cuFFT. The periodic
electric field has no prescribed spatial mean. The zero mode of the charge
is projected from the solve, and the even-grid Nyquist mode is projected
because the centered real derivative has that null mode. Both values remain
in the raw charge grid. The diagnostics report the represented mean charge
and the signed coefficient of the alternating sequence `(-1)^(i-1)`.
The reported Gauss residual compares the stored electric derivative against
the charge after removing those two components. A nonzero reported charge
mode identifies the part of the represented source outside the solve.

Initialization solves from the loaded positions and retains the loaded
integer velocity. One positive step applies the first electric half kick,
drifts and wraps the candidate positions, deposits and solves at those
positions, and applies the second electric half kick from that new field.
Positions, all three velocity components and fields share integer time at
accepted boundaries. The field accelerates only longitudinal velocity.
The two transverse velocities and ordinary-step provenance leaves retain
their original device storage. A true zero timestep validates the current
boundary and leaves the state unchanged.

## Admission and publication

The model requires a functional CUDA and cuFFT context, a periodic D1
Fourier grid, finite normally represented positive mass and timestep, and
normal or zero signed charges. The half-kick coefficient is rounded once
from the original represented factors `dt*q/(2*m)`. Device arithmetic
uses explicit round-to-nearest products and sums for force and drift.
Unsupported native range, deposition, interpolation, drift, wrapping or
Fourier scaling rejects the private candidate. This model has no host
arithmetic fallback.

Particle leaves are one-based, ordinary contiguous DeviceMemory CuVectors
on the same context and device. Each population can be empty within the
nonempty ordered owner list. Weights must be nonnegative and positions lie
in `[0,L)`. The object order and original charges/masses remain fixed.
Explicit reinitialization or restore may change counts. Scratch, fields and
particle storage roles are checked for independence.

Positive steps replace the resident longitudinal position and velocity
leaves and both public field leaves after synchronization. Refetch them
after mutation because earlier references may become scratch. The
operation restores the caller's context and stream before publication.
Expected validation and numerical failures leave the live fields, particles
and clock intact. Device/context loss or an asynchronous driver failure
can leave the device unusable.

The hot evolution uses bounded scalar status and FFT-control transfers and
keeps all particle and field physics resident. The explicit host snapshot
and diagnostics perform full transfers on request. The diagnostics return
exact reductions of represented kinetic and electric energy and make no
claim of discrete total-energy conservation.

## Restart and qualification

`save_checkpoint(path, st)` and `archive_run(path, st; rng_seed=...)` write the
same ordinary host payload. CIC uses its original electrostatic schema 1
and TSC uses schema 2. Saved state includes actual integer positions and
velocities, signed species configuration, all provenance leaves, raw charge,
electric field, represented Poisson multiplier and fixed step history. The archive seed records
provenance. The model owns no RNG. Atomic summation order and FFT rounding
can vary across GPU executions.

`load_checkpoint!(st, path)` and `load_archive!(st, path)` prepare complete
replacements on the bound device, validate and synchronize them, then
publish without an implicit field solve or velocity adjustment. Matching
shape, geometry, background, timestep, species order and charge/mass are required.
The saved counts can differ from the current counts. The run archive
verifies its checksum before restoration.

This source requires real NVIDIA qualification for kernel lowering,
independent deposit and orbit references, even and odd grids, half-cell
ties, wrapped and two-node support, changed-count raw and archive restart,
failure and rollback, and resident transfer and allocation costs. Scope
ends at a single-device D1 nonrelativistic electrostatic solver with CIC and TSC.
