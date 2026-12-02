# Resident periodic CUDA Yee electromagnetic PIC

`cuda_yee_em_stepper` couples nonrelativistic kinetic particles to
self-consistent Maxwell fields on a single NVIDIA device. It supports
periodic D1/3V Float64, signed mobile species, a fixed uniform background
charge, nodal CIC charge and transverse impulse, and the matching
piecewise-constant longitudinal face impulse. Electric and magnetic fields
and all particle positions and velocities share integer time at completed
boundaries. The normalized units have `ε₀ = 1` and `μ₀ = 1/c²`.

```julia
using HybridPlasmaPIC
import CUDA

N, L, np = 64, 8.0, 128
host = ParticleSet{1,Float64}(np; q=-1.0, m=1.0)
load_lattice!(host, (0.0,), (L,), (np,))
fill!(host.weight, L / np)
host.v[2] .= 1e-3 .* sin.(2π .* host.x[1] ./ L)
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
electrons = ParticleSet{1,Float64}(map(dev, host.x), map(dev, host.v),
    dev(host.weight), dev(host.id), dev(host.tag), host.q, host.m)
st = cuda_yee_em_stepper((N,), (L,), electrons;
    c=1.0, dt=1e-3, background_charge=1.0)
init!(st)
step!(st)
budget = cuda_yee_em_host_diagnostics(st)
```

The example sets a small transverse current. The factory also accepts a
fixed ordered vector of populations. Each population can be empty and the
owner list must be nonempty. Original q/m, order, timestep, grid and wave
speed are fixed.

## Stagger and charge conservation

Nodal arrays store `ρ, Ey, Ez, Bx` at `x_i`. Face arrays store
`Ex, By, Bz` at `x_i + dx/2` with the same array index `i`. There are
`N` entries per component, and the last face is also the left edge of
node one. For a node, the backward face derivative is
`DₓF[i]=(F[i]-F[i-1])/dx`. The forward node derivative at face `i` is
`(F[i+1]-F[i])/dx`.

The particle maps to its periodic cell and local fraction `f` through the
same native coordinate routine in charge, gather and drift current. The
CIC node fractions are `1-f` and `f`. Each face gather is constant inside
the cell. An exact node selects the cell to its right for the face gather.
A crossing drift is split at the node between cells. The integer wind is
applied to the lifted cell index, preserving the endpoint fraction.

Within a drift piece in cell `i`, from local fraction `a` to `b`, its
longitudinal electric impulse on that face is `q*w*(b-a)`. In exact
arithmetic on the represented geometry and the shared stored particle
charge factor, the following identity holds.

```text
ρ_new[i] - ρ_old[i] + (Ix[i] - Ix[i-1])/dx = 0 .
```

The two endpoint CIC weights change by opposite amounts, and the face
impulse adds the same signed change. At an intermediate node the two
successive piece endpoints cancel. The identity includes periodic seams.
The two transverse impulses use the half-kicked transverse velocity times
piece duration and the average of each linear nodal shape along that
piece. Durations are proportional to absolute piece length in the
represented logical drift. A stationary piece takes the whole step
with unchanged endpoint weights. All three impulses are stored before
Maxwell evolution. Finite Float64 products and CUDA atomic ordering
introduce represented residuals measured from the actual stored arrays.

## Initialization and coupled step

Supply finite optional device `E` and `B` tuples. Longitudinal `Bx` must be
constant. Initialization deposits the loaded charge, keeps the seed
transverse fields and magnetic field, and constructs the initial `Ex`
from the periodic backward divergence. The bootstrap uses a resident
cuFFT inverse multiplier `dx/(1-exp(-im*θ))` on every nonzero mode. The
even-grid Nyquist is included with real multiplier `dx/2`. Only the
charge DC mode is projected. The raw stored charge preserves the fixed
background and the full charge deposit, and diagnostics expose its
mean. `mean_electric_x` supplies the initial uniform field. Subsequent
steps evolve `Ex` through Ampère's law, including its mean.

Starting with synchronized fields, the first Boris half kick uses
the loaded magnetic and electric interpolation. Candidates drift
with their half-kicked velocities, wrap, deposit the new charge and
the actual trajectory impulse, and then advance the fields by
magnetic half, sourced electric full, magnetic half. The sourced
electric row is `E_new=E_old+h*c²*curl(B_half)-I`. The second Boris
half kick uses the new actual fields and positions. A failed candidate
publishes no fields, particle phase, impulse or clock.

The kernel requires strict `h*c/dx < 1`, finite native coefficients
and signed normal or zero charge, and strictly less than half a cell
of physical displacement along each accepted drift. A logical path
can cross at most one checked interface. These conditions limit the
supported native integrator and do not guarantee nonlinear stability
or resolve relativistic motion. Unsupported range or Boris native
certification rejects the transaction. The implementation keeps
particle and field arrays resident throughout initialization and
evolution. Synchronized scalar controls and reductions are used.
Full host transfers occur in explicitly requested diagnostics,
snapshots and persistence.

## Diagnostics and persistence

The resident state keeps the prior accepted fields, particle
velocities and actual last current impulse. Snapshots retain those
arrays and the current integer phase. Diagnostics report the represented
Gauss residual after removing the raw mean, charge continuity error
and longitudinal Ampère rounding error. In represented arithmetic
the change of projected Gauss residual is the negative continuity
residual plus the divergence of the Ampère rounding error and any
change in represented mean charge.

Field and particle energies use the stored operands. Signed work
leaving the field through the actual current is

```text
W = dx * sum(I * (E_old + E_new)) / 2 .
```

The field energy change plus `W`, kinetic energy change minus `W`, and
total physical energy change are reported independently. The method
uses explicit splitting and finite arithmetic and does not enforce
discrete physical energy conservation.

Raw checkpoints and checksummed archives use distinct schema 1.
They store signed population configuration and provenance, all current
fields/particles, prior fields/velocities, actual input impulse,
staggered bootstrap metadata and fixed integer clock. Changed-count
restore prepares complete ordinary DeviceMemory replacements on the
bound device before publication. The decoder checks the clock and replays
both magnetic half-steps and all three electric components from the prior
accepted fields and stored impulse. It restores the accepted physical
fields and velocities as stored. After a successful step or restore, refetch
the arrays from the state and populations because former published
buffers can serve as new scratch. Write access to those arrays during
state operations is outside the exclusive-use contract.

Kernel lowering, numerical propagation, restart, late-rejection and
resource acceptance require real NVIDIA execution. This source is scoped
to one device, fixed-step periodic D1, nonrelativistic particles, and the
stated shape and resolved drift domain. Boundaries, collisions,
relativistic species, higher dimensions and wider native-range repair
are separate capabilities.
