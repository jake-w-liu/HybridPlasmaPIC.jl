# Full-f gyrocentres in a periodic Cartesian slab.
# Physical mu=m*vperp^2/(2B), coherent SI-form units.

"""
    GyrocentreSet{T}(N; q=1, m=1)

CPU full-f gyrocentre population with three position vectors `X`, parallel
velocity `vpar`, physical magnetic moment `mu`, number `weight`, IDs and tags.
The charge is signed and nonzero. Populate initial data before constructing
`SlabGyrokineticPIC`. No artificial
perpendicular particle velocities or delta-f weights are stored.
"""
struct GyrocentreSet{T<:Union{Float32,Float64}}
    X::NTuple{3,Vector{T}}
    vpar::Vector{T}
    mu::Vector{T}
    weight::Vector{T}
    id::Vector{UInt64}
    tag::Vector{UInt32}
    q::T
    m::T
end
function GyrocentreSet{T}(N::Integer; q = one(T), m = one(T)) where {T<:Union{Float32,Float64}}
    _boris_accuracy_mode() ||
        throw(ArgumentError("gyrocentres require nearest rounding and gradual underflow"))
    count = _particle_length(N)
    charge = _require_finite_real("gyrocentre q", q, T)
    iszero(charge) && throw(ArgumentError("gyrocentre q must remain nonzero in storage"))
    mass = _require_finite_positive_real("gyrocentre m", m, T)
    return GyrocentreSet{T}(
        ntuple(_ -> zeros(T, count), 3),
        zeros(T, count),
        zeros(T, count),
        ones(T, count),
        _particle_ids(count),
        zeros(UInt32, count),
        charge,
        mass,
    )
end
nparticles(p::GyrocentreSet) = length(p.weight)
Base.eltype(::GyrocentreSet{T}) where {T} = T
_sg_arrays(p::GyrocentreSet) = (p.X..., p.vpar, p.mu, p.weight, p.id, p.tag)

struct _SlabGyroStage{T}
    X::NTuple{3,Vector{T}}
    vpar::Vector{T}
end
_SlabGyroStage(::Type{T}, N::Int) where {T} =
    _SlabGyroStage{T}(ntuple(_ -> zeros(T, N), 3), zeros(T, N))
_sg_arrays(p::_SlabGyroStage) = (p.X..., p.vpar)

"Scalar field receipt; saturated displayed values do not replace exact acceptance comparisons."
struct SlabGyrokineticFieldReport{T}
    residual::T
    tolerance::T
    source_norm::T
    gauge::T
    gauge_tolerance::T
    ion_dc_mean::T
    ion_dc_imaginary::T
    ion_dc_inventory_defect::T
    charge_defect::T
    electron_response_amplitude::T
    range_resolved::Bool
end

struct _SlabGyroWork{T}
    old::Vector{_SlabGyroStage{T}}
    trial::Vector{_SlabGyroStage{T}}
    endpoint::Vector{_SlabGyroStage{T}}
    rates::NTuple{4,Vector{_SlabGyroStage{T}}}
    rho::Array{T,3}
    phi::Array{T,3}
    source::Array{Complex{T},3}
    phihat::Array{Complex{T},3}
    rho_exact::Union{Nothing,Array{Rational{BigInt},3}}
end

const _SlabPitchQ = Rational{BigInt}

struct _SlabMaxwellianFLR{T}
    temperatures::Tuple{Vararg{T}}
    symbol::Matrix{_SlabPitchQ}
end

struct _SlabPitchReport
    scattered::NTuple{2,Int}
    kinetic_rounding::_SlabPitchQ
    field_energy_change::_SlabPitchQ
    parallel_impulse::_SlabPitchQ

    function _SlabPitchReport(
        scattered::NTuple{2,Int},
        kinetic_rounding::_SlabPitchQ,
        field_energy_change::_SlabPitchQ,
        parallel_impulse::_SlabPitchQ,
    )
        return new(scattered, kinetic_rounding, field_energy_change, parallel_impulse)
    end
end

_sg_zero_pitch_report() =
    _SlabPitchReport((0, 0), zero(_SlabPitchQ), zero(_SlabPitchQ), zero(_SlabPitchQ))

struct _SlabPitchDiffusion{T}
    rate::T
    rng::Random.Xoshiro
    trial_rng::Random.Xoshiro
    mu::Vector{Vector{T}}
    radius::Vector{Vector{T}}
    report::Base.RefValue{_SlabPitchReport}
end
_sg_zero_collision_report(::_SlabPitchDiffusion) = _sg_zero_pitch_report()

struct _SlabGyroMirrorRing{T}
    center::NTuple{3,T}
    radius::T
    mu::T
    B::Rational{BigInt}
    derivative_B::Rational{BigInt}
    bx::Rational{BigInt}
    bz::Rational{BigInt}
    frame_turn::Rational{BigInt}
end

const _SlabMirrorHarmonic = @NamedTuple{mode::Int, phase_turns::Rational{BigInt}}
_sg_default_mirror_harmonic() = (mode = 1, phase_turns = zero(Rational{BigInt}))
_sg_is_default_mirror_harmonic(h::_SlabMirrorHarmonic) = h.mode == 1 && iszero(h.phase_turns)

struct _SlabGyroMirror{T}
    amplitude::T
    wavenumber::Rational{BigInt}
    harmonic::_SlabMirrorHarmonic
    rings::Vector{Vector{_SlabGyroMirrorRing{T}}}

    function _SlabGyroMirror(
        amplitude::T,
        wavenumber::Rational{BigInt},
        harmonic::_SlabMirrorHarmonic,
        rings::Vector{Vector{_SlabGyroMirrorRing{T}}},
    ) where {T}
        return new{T}(amplitude, wavenumber, harmonic, rings)
    end
end

const _SlabMirrorVector = NTuple{3,Rational{BigInt}}

struct _SlabGyroVectorField
    B::Rational{BigInt}
    squared_B::Rational{BigInt}
    derivative_B::Rational{BigInt}
    direction::_SlabMirrorVector
    curl_direction::_SlabMirrorVector
    torsion::Rational{BigInt}
    frame::NTuple{2,_SlabMirrorVector}
    derivative_frame::NTuple{2,_SlabMirrorVector}
end

struct _SlabGyroVectorMirrorRing{T}
    center::NTuple{3,T}
    radius::T
    mu::T
    field::_SlabGyroVectorField
    Bstar::_SlabMirrorVector
    parallel_Bstar::Rational{BigInt}
end

struct _SlabGyroVectorMirror{T}
    amplitude::T
    y_amplitude::T
    wavenumber::Rational{BigInt}
    harmonics::NTuple{2,_SlabMirrorHarmonic}
    rings::Vector{Vector{_SlabGyroVectorMirrorRing{T}}}

    function _SlabGyroVectorMirror(
        amplitude::T,
        y_amplitude::T,
        wavenumber::Rational{BigInt},
        harmonics::NTuple{2,_SlabMirrorHarmonic},
        rings::Vector{Vector{_SlabGyroVectorMirrorRing{T}}},
    ) where {T}
        return new{T}(amplitude, y_amplitude, wavenumber, harmonics, rings)
    end
end

struct _SlabGyroSpatialField
    B::Rational{BigInt}
    squared_B::Rational{BigInt}
    gradient_B::_SlabMirrorVector
    direction::_SlabMirrorVector
    curl_direction::_SlabMirrorVector
    torsion::Rational{BigInt}
    frame::NTuple{2,_SlabMirrorVector}
    derivative_x_frame::NTuple{2,_SlabMirrorVector}
    derivative_z_frame::NTuple{2,_SlabMirrorVector}
end

struct _SlabGyroSpatialMirrorRing{T}
    center::NTuple{3,T}
    radius::T
    mu::T
    field::_SlabGyroSpatialField
    Bstar::_SlabMirrorVector
    parallel_Bstar::Rational{BigInt}
end

struct _SlabGyroSpatialMirror{T}
    amplitude::T
    y_amplitude::T
    wavenumber::Rational{BigInt}
    transverse_wavenumber::Rational{BigInt}
    harmonics::NTuple{2,_SlabMirrorHarmonic}
    shear::_SlabMirrorHarmonic
    rings::Vector{Vector{_SlabGyroSpatialMirrorRing{T}}}
end

const _SlabGyroFullVectorMirror = Union{_SlabGyroVectorMirror,_SlabGyroSpatialMirror}
const _SlabGyroFullVectorField = Union{_SlabGyroVectorField,_SlabGyroSpatialField}
const _SlabGyroFullVectorRing = Union{_SlabGyroVectorMirrorRing,_SlabGyroSpatialMirrorRing}

_sg_mirror_harmonics(mirror::_SlabGyroMirror) = (mirror.harmonic, _sg_default_mirror_harmonic())
_sg_mirror_harmonics(mirror::_SlabGyroFullVectorMirror) = mirror.harmonics
_sg_custom_mirror(::Nothing) = false
_sg_custom_mirror(mirror::_SlabGyroMirror) = !_sg_is_default_mirror_harmonic(mirror.harmonic)
_sg_custom_mirror(mirror::_SlabGyroVectorMirror) =
    !all(_sg_is_default_mirror_harmonic, mirror.harmonics)
_sg_custom_mirror(::_SlabGyroSpatialMirror) = true

function _sg_mirror_harmonic_configuration(mirror)
    harmonics = _sg_mirror_harmonics(mirror)
    return (
        mirror_modes = map(h -> h.mode, harmonics),
        mirror_phase_turns = map(h -> deepcopy(h.phase_turns), harmonics),
    )
end

const _SlabPolarizationQ = Rational{BigInt}
const _SlabPolarizationRow =
    NamedTuple{(:z_gradient, :in_plane_weight, :y_stiffness),NTuple{3,_SlabPolarizationQ}}

const _SlabVectorPolarizationRow =
    NamedTuple{(:xx, :xy, :xz, :yy, :yz, :zz),NTuple{6,_SlabPolarizationQ}}

struct _SlabGyroPolarization{T,R}
    rows::Vector{R}
    x_gradient::_SlabPolarizationQ
    vacuum_stiffness::NTuple{3,_SlabPolarizationQ}
    scale::_SlabPolarizationQ
    minimum_eigenvalue::_SlabPolarizationQ
    potential::Array{_SlabPolarizationQ,3}
    action::Array{_SlabPolarizationQ,3}
    rhs::Vector{T}
    solver::_ConjugateGradients{T}
end

const _SlabGyroInventory = NamedTuple{(:charge, :mass, :ne0),NTuple{3,Rational{BigInt}}}

function _sg_pitch_setup(::Type{T}, rate::Real, rng, counts) where {T}
    stored = _require_finite_nonnegative_real("gyrocentre pitch collision rate", rate, T)
    if iszero(stored)
        iszero(rate) ||
            throw(ArgumentError("nonzero pitch collision rate must survive grid conversion"))
        rng === nothing || throw(ArgumentError("a collision RNG requires a positive pitch rate"))
        return nothing
    end
    rng isa Random.Xoshiro ||
        throw(ArgumentError("active pitch diffusion requires an explicit Xoshiro"))
    _validate_collisional_rng(rng)
    return _SlabPitchDiffusion{T}(
        stored,
        deepcopy(rng),
        deepcopy(rng),
        [zeros(T, n) for n in counts],
        [zeros(T, n) for n in counts],
        Ref(_sg_zero_pitch_report()),
    )
end

include("slab_gyrokinetic_em_free_energy.jl")
include("slab_gyrokinetic_em.jl")
include("slab_gyrokinetic_pairs.jl")
include("slab_gyrokinetic_em_coupled_pairs.jl")
include("slab_gyrokinetic_weights.jl")

# Published arrays are writable by their callers. Keep a private copy so a
# finite edit cannot be mistaken for the result of the last field solve.
const _SlabAcceptedEM{T} = @NamedTuple{apar::Array{T,3}, canonical::Vector{Vector{T}}}
mutable struct _SlabAccepted{T}
    const motion::Vector{_SlabGyroStage{T}}
    const rho::Array{T,3}
    const phi::Array{T,3}
    const electromagnetic::Union{Nothing,_SlabAcceptedEM{T}}
    clock::Tuple{T,Int,T}
    report::Union{Nothing,SlabGyrokineticFieldReport{T}}
    ampere::Union{Nothing,_SlabEMReport}
    energy::Union{Nothing,_SlabEMEnergy}
end

function _sg_accepted(work::_SlabGyroWork{T}, em) where {T}
    magnetic =
        em === nothing ? nothing : (apar = copy(em.apar), canonical = map(copy, em.canonical))
    return _SlabAccepted{T}(
        deepcopy(work.old),
        copy(work.rho),
        copy(work.phi),
        magnetic,
        (zero(T), 0, zero(T)),
        nothing,
        nothing,
        nothing,
    )
end

"""
    SlabGyrokineticPIC(g, populations; B0, Te=nothing, e=1, permittivity=nothing, nring=16,
                      field_rtol=sqrt(eps(T)), field_atol=0,
                      pitch_collision_rate=0, pair_collision_rate=0, pair_collision_weighting=:equal,
                      pair_collision_populations=nothing, collision_rng=nothing,
                      pair_collision_channels=(),
                      pair_collision_law=:default,
                      mirror_amplitude=0, mirror_y_amplitude=0,
                      mirror_modes=(1,1), mirror_phase_turns=(0,0), mirror_x_shear=nothing,
                      permeability=nothing, ampere_atol=0,
                      electromagnetic_gyroaverage=:finite_larmor,
                      electromagnetic_free_energy=nothing,
                      weight_bath=nothing, polarization=permeability === nothing ? :reference : :local_perpendicular)

Collective 3D periodic CPU full-f positive-ion gyrokinetics with equilibrium
long-wavelength polarization, modified adiabatic electrons and fixed number
weights. This policy uses a positive `Te`. To evolve kinetic electrons, pass
a positive `permittivity`, omit `Te` and supply an exactly neutral signed
collection of ion and electron gyrocentres. The field then has a full
vacuum Laplacian in addition to polarization.
A positive `pitch_collision_rate` and explicit `collision_rng::Xoshiro`
enable local test-particle pitch diffusion at fixed gyrocentre position and
local magnetic magnitude, for either geometry and field response.
A positive `pair_collision_rate` uses cell-local, equal-weight conservative
pair relaxation with an explicit Xoshiro. Electromagnetic pairs require
`electromagnetic_gyroaverage=:zero_larmor` for perpendicular energy exchange.
With finite Larmor averaging, `pair_collision_law=:fixed_ring_parallel`
exchanges canonical parallel velocities between equal-weight markers of one
population whose exact nonzero ring rows agree. Add
`pair_collision_weighting=:weighted` for a weighted reflection of the
parallel velocities, which keeps their current up to rounding.
Use `pair_collision_law=:coupled_ring_parallel` to include distinct
finite-Larmor rows in the same spatial cell. That law keeps the weighted
canonical momentum up to rounding and checks the energy of each exchange
with the self-consistent parallel vector potential.
With `pair_collision_populations=(i, j)` it exchanges between those two
populations using each marker's charge, mass and weight.
Use `pair_collision_channels=((populations=(i,j), rate=nu), ...)` for ordered
disjoint cross-population channels. The scalar rate then pairs unlisted
populations within themselves.
The weighted option also allows unequal positive weights within a population
in the other constant and mirror guide pair laws. In the electrostatic slab,
`pair_collision_populations=(i, j)` selects one interspecies law with a positive
pair rate and explicit Xoshiro. Choose distinct indices for populations that
each include a positive-weight marker. Their physical masses and positive
weights may differ. The electrostatic selection uses the default
`pair_collision_weighting`. A static mirror guide
exchanges perpendicular energy at fixed positions and parallel velocities for
either population selection. With a mirror, `pair_collision_law=:mirror_thermal`
instead relaxes parallel and perpendicular energy together at fixed positions,
conserving the weighted scalar parallel momentum and the local `mu*|B|` kinetic
energy, with the full-vector `B*par` phase-space Jacobian in the sampled law.
The default leaves magnetic moments fixed. Call `init!`, then `step!`.
The four RK4 stages and completed endpoint each solve the common potential.
Positive `mirror_amplitude=a` uses divergence-free `B=B0*(a*sin(2π*z/Lz),0,1)`,
local Larmor rings and mirror/curvature characteristics. Positive
`mirror_y_amplitude=b` adds the component `B0*b*cos(2π*z/Lz)` and uses the full
vector guiding-centre field with a positive parallel symplectic factor.
Use `mirror_modes=(nx,ny)` with positive integers and
`mirror_phase_turns=(fx,fy)` to set the harmonic and phase of each transverse
component. The angles are `2π*(nx*z/Lz+fx)` and `2π*(ny*z/Lz+fy)`.
`mirror_x_shear=(mode=n, phase_turns=f)` multiplies the y component by
`sin(2π*(n*x/Lx+f))`. This collisionless kinetic electrostatic option
requires positive `mirror_y_amplitude` and local perpendicular polarization.
Pass positive `permeability` with exactly neutral kinetic species to solve
the reduced electromagnetic problem. Its constant-guide policy uses paired
polarization and evolves canonical parallel momentum internally.
With adiabatic electrons, charged gyrocentres of either sign require positive
net kinetic charge. The default electrostatic field response uses homogeneous
reference polarization.
`polarization=:local_perpendicular` uses a conservative local perpendicular tensor.
`polarization=:maxwellian_flr` takes one positive reference energy per population
in `polarization_temperatures` and uses the Maxwellian Bessel response in a
uniform electrostatic slab.
`weight_bath` selects a number-preserving full-f weight source for the uniform,
collisionless kinetic slab with local perpendicular polarization. Supply one
Maxwellian and weight-quantum declaration per active population.
Set `electromagnetic_free_energy` to a reference with one temperature per
population and common normalized `parallel_edges` and `moment_edges` to
measure coarse-grained gyrocentre relative entropy and stage-resolved work.
It supports source-free EM, symmetric zero-Larmor perpendicular pairs and
the fixed- or coupled-finite-ring parallel endpoint exchanges.
See `docs/SLAB_GYROKINETIC.md` for units, nullspace and acceptance limitations.
"""
mutable struct SlabGyrokineticPIC{T,G}
    const g::G
    const owners::Vector{GyrocentreSet{T}}
    const B0::T
    const Te::T
    const e::T
    const permittivity::T
    const nring::Int
    const field_rtol::T
    const field_atol::T
    const chi::T
    const alpha::T
    const ne0_display::T
    const _inventory::_SlabGyroInventory
    const rho_gc::Array{T,3}
    const phi::Array{T,3}
    const _counts::Vector{Int}
    const _qm::Vector{NTuple{2,T}}
    const _mu::Vector{Vector{T}}
    const _weight::Vector{Vector{T}}
    const _radius::Vector{Vector{T}}
    const _components::Vector{Tuple}
    const _phases::Vector{NTuple{2,T}}
    const _lambda::Array{T,3}
    const _gain::T
    const work::_SlabGyroWork{T}
    # All collision laws share one model type. A type of its own for each law would compile
    # init! and step! again, while a step looks up the law only a few times.
    const pitch::Union{Nothing,_SlabPitchDiffusion{T}}
    const pair::Union{Nothing,_SlabPairRelaxation{T}}
    const electromagnetic::Union{Nothing,_SlabGyroEM{T}}
    const mirror::Union{
        Nothing,
        _SlabGyroMirror{T},
        _SlabGyroVectorMirror{T},
        _SlabGyroSpatialMirror{T},
    }
    const polarization::Union{
        Nothing,
        _SlabGyroPolarization{T,_SlabPolarizationRow},
        _SlabGyroPolarization{T,_SlabVectorPolarizationRow},
    }
    const flr::Union{Nothing,_SlabMaxwellianFLR{T}}
    const weight_bath::Union{Nothing,_SlabGyroWeightBath{T}}
    initialized::Bool
    time::T
    step::Int
    last_dt::T
    last_report::Union{Nothing,SlabGyrokineticFieldReport{T}}
    const _accepted::_SlabAccepted{T}
    const busy::Threads.Atomic{Bool}

    function SlabGyrokineticPIC{T,G}(
        g::G,
        owners::Vector{GyrocentreSet{T}},
        B0::T,
        Te::T,
        e::T,
        permittivity::T,
        nring::Int,
        field_rtol::T,
        field_atol::T,
        chi::T,
        alpha::T,
        ne0_display::T,
        _inventory::_SlabGyroInventory,
        rho_gc::Array{T,3},
        phi::Array{T,3},
        _counts::Vector{Int},
        _qm::Vector{NTuple{2,T}},
        _mu::Vector{Vector{T}},
        _weight::Vector{Vector{T}},
        _radius::Vector{Vector{T}},
        _components::Vector{Tuple},
        _phases::Vector{NTuple{2,T}},
        _lambda::Array{T,3},
        _gain::T,
        work::_SlabGyroWork{T},
        pitch::Union{Nothing,_SlabPitchDiffusion{T}},
        pair::Union{Nothing,_SlabPairRelaxation{T}},
        electromagnetic::Union{Nothing,_SlabGyroEM{T}},
        mirror::Union{
            Nothing,
            _SlabGyroMirror{T},
            _SlabGyroVectorMirror{T},
            _SlabGyroSpatialMirror{T},
        },
        polarization::Union{
            Nothing,
            _SlabGyroPolarization{T,_SlabPolarizationRow},
            _SlabGyroPolarization{T,_SlabVectorPolarizationRow},
        },
        flr::Union{Nothing,_SlabMaxwellianFLR{T}},
        weight_bath::Union{Nothing,_SlabGyroWeightBath{T}},
        initialized::Bool,
        time::T,
        step::Int,
        last_dt::T,
        last_report::Union{Nothing,SlabGyrokineticFieldReport{T}},
        busy::Threads.Atomic{Bool},
    ) where {T,G}
        return new{T,G}(
            g,
            owners,
            B0,
            Te,
            e,
            permittivity,
            nring,
            field_rtol,
            field_atol,
            chi,
            alpha,
            ne0_display,
            _inventory,
            rho_gc,
            phi,
            _counts,
            _qm,
            _mu,
            _weight,
            _radius,
            _components,
            _phases,
            _lambda,
            _gain,
            work,
            pitch,
            pair,
            electromagnetic,
            mirror,
            polarization,
            flr,
            weight_bath,
            initialized,
            time,
            step,
            last_dt,
            last_report,
            _sg_accepted(work, electromagnetic),
            busy,
        )
    end
end

_sg_volume(g) = prod(_exact_rational, g.L)
_sg_cell_volume(g) = _sg_volume(g) / length(g.cbuf)
_sg_collision(st) = st.pitch === nothing ? st.pair : st.pitch
function _sg_inventory(populations, g, e)
    Q = _exact_rational
    charge = mass = zero(Rational{BigInt})
    for p in populations
        number = _exact_float_sum(p.weight)
        charge += Q(p.q) * number
        mass += Q(p.m) * number
    end
    return (charge = charge, mass = mass, ne0 = charge / (Q(e) * _sg_volume(g)))
end
_sg_kinetic_electrons(st) = !iszero(st.permittivity)
_sg_signed_adiabatic(st) = st.work.rho_exact !== nothing && !_sg_kinetic_electrons(st)

function _sg_population(p::GyrocentreSet{T}; values = true) where {T}
    N = nparticles(p)
    all(a -> length(a) == N, _sg_arrays(p)) ||
        throw(DimensionMismatch("gyrocentre component counts differ"))
    isfinite(p.q) && !iszero(p.q) && isfinite(p.m) && p.m > 0 || throw(
        ArgumentError("gyrocentre charge must be finite and nonzero and mass finite and positive"),
    )
    if values
        all(a -> all(isfinite, a), (p.X..., p.vpar, p.mu, p.weight)) ||
            throw(ArgumentError("gyrocentre physical values must be finite"))
        all(>=(zero(T)), p.mu) && all(>=(zero(T)), p.weight) ||
            throw(ArgumentError("gyrocentre mu and full-f weights must be nonnegative"))
    end
    return nothing
end
function _sg_grid(g::FourierGrid{3,T}) where {T}
    all(>=(3), g.n) ||
        throw(ArgumentError("slab gyrokinetics requires at least three cells per axis"))
    metadata = SpectralOperators._fourier_metadata(g.n, g.L)
    isequal(g.dx, metadata.dx) &&
        isequal(g.midx, metadata.midx) &&
        isequal(g.kfull, metadata.kfull) &&
        isequal(g.kvec, metadata.kvec) &&
        isequal(g.ik, metadata.ik) || throw(ArgumentError("gyrokinetic Fourier metadata changed"))
    all(a -> a isa Array{Complex{T},3} && size(a) == g.n, (g.cbuf, g.tbuf, g.abuf, g.sbuf)) ||
        throw(ArgumentError("gyrokinetic Fourier buffers must be matching ordinary Arrays"))
    return nothing
end
function _sg_work_arrays(w::_SlabGyroWork)
    arrays = Any[w.rho, w.phi, w.source, w.phihat]
    w.rho_exact === nothing || push!(arrays, w.rho_exact)
    for collection in (w.old, w.trial, w.endpoint, w.rates...), p in collection
        append!(arrays, _sg_arrays(p))
    end
    return arrays
end
function _sg_storage_arrays(st)
    arrays = Any[st.rho_gc, st.phi, st._counts, st._qm, st._phases, st._lambda]
    accepted = st._accepted
    push!(arrays, accepted.rho, accepted.phi)
    for row in accepted.motion
        append!(arrays, _sg_arrays(row))
    end
    magnetic = accepted.electromagnetic
    if magnetic !== nothing
        push!(arrays, magnetic.apar, magnetic.canonical)
        append!(arrays, magnetic.canonical)
    end
    for p in st.owners
        append!(arrays, _sg_arrays(p))
    end
    append!(arrays, st._mu)
    append!(arrays, st._weight)
    append!(arrays, st._radius)
    st.weight_bath === nothing || _sg_weight_storage!(arrays, st.weight_bath)
    append!(arrays, _sg_work_arrays(st.work))
    collision = _sg_collision(st)
    if collision !== nothing
        append!(arrays, collision.mu)
        append!(arrays, collision.radius)
    end
    pair = st.pair
    if pair !== nothing
        push!(arrays, pair.cells, pair.order)
        if pair.opening !== nothing
            append!(arrays, _sg_em_pair_source_arrays(pair.opening))
        end
    end
    if st.mirror !== nothing
        push!(arrays, st.mirror.rings)
        append!(arrays, st.mirror.rings)
    end
    st.polarization === nothing || append!(arrays, _sg_polarization_arrays(st.polarization))
    st.flr === nothing || push!(arrays, st.flr.symbol)
    append!(arrays, _sg_em_arrays(st.electromagnetic))
    append!(
        arrays,
        (
            st.g.cbuf,
            st.g.tbuf,
            st.g.abuf,
            st.g.sbuf,
            st.g.midx...,
            st.g.kfull...,
            st.g.kvec...,
            st.g.ik...,
        ),
    )
    return arrays
end
function _sg_storage(st)
    arrays = _sg_storage_arrays(st)
    _particle_arrays_overlap(arrays) && throw(
        ArgumentError("gyrokinetic public/private/metadata storage roles must be independent"),
    )
    return nothing
end
function _sg_validate_spatial_mirror(st, mirror::_SlabGyroSpatialMirror)
    mirror.transverse_wavenumber == _exact_rational(2π) / _exact_rational(st.g.L[1]) &&
        mirror.shear.mode > 0 &&
        0 <= mirror.shear.phase_turns < 1 &&
        isfinite(st.permittivity) &&
        st.permittivity >= floatmin(typeof(st.permittivity)) &&
        iszero(st.alpha) &&
        st.polarization !== nothing &&
        st.electromagnetic === nothing &&
        _sg_collision(st) === nothing ||
        throw(ArgumentError("gyrokinetic transverse shear configuration changed"))
    return nothing
end

function _sg_geometry(st)
    N = length(st.owners)
    if st.mirror !== nothing
        amplitude = st.mirror.amplitude
        active = if st.mirror isa _SlabGyroFullVectorMirror
            y = st.mirror.y_amplitude
            isfinite(y) && _stored_positive(y) && _stored_nonnegative(amplitude)
        else
            _stored_positive(amplitude)
        end
        isfinite(amplitude) &&
            active &&
            all(h -> h.mode > 0 && 0 <= h.phase_turns < 1, _sg_mirror_harmonics(st.mirror)) &&
            st.mirror.wavenumber == _exact_rational(2π) / _exact_rational(st.g.L[3]) ||
            throw(ArgumentError("gyrokinetic mirror configuration changed"))
        st.mirror isa _SlabGyroSpatialMirror && _sg_validate_spatial_mirror(st, st.mirror)
        length(st.mirror.rings) == length(st._counts) &&
            all(i -> length(st.mirror.rings[i]) == st._counts[i], eachindex(st._counts)) ||
            throw(DimensionMismatch("gyrokinetic mirror ring cache must match the fixed inventory"))
    end
    st.polarization === nothing || _validate_sg_polarization(st)
    if st.flr !== nothing
        size(st.flr.symbol) == (st.g.n[1], st.g.n[2]) && length(st.flr.temperatures) == N ||
            throw(DimensionMismatch("gyrokinetic Maxwellian polarization geometry changed"))
    end
    st.electromagnetic === nothing || _sg_em_geometry(st.electromagnetic, st)
    all(
        a -> length(a) == N,
        (st._counts, st._qm, st._mu, st._weight, st._radius, st._components),
    ) || throw(DimensionMismatch("gyrokinetic fixed inventory geometry changed"))
    length(st._phases) == st.nring && all(phase -> all(isfinite, phase), st._phases) ||
        throw(ArgumentError("gyrokinetic fixed quadrature geometry changed"))
    a = st._accepted
    all(
        data -> size(data) == st.g.n,
        (
            st.rho_gc,
            st.phi,
            st._lambda,
            st.work.rho,
            st.work.phi,
            st.work.source,
            st.work.phihat,
            a.rho,
            a.phi,
        ),
    ) || throw(DimensionMismatch("gyrokinetic field/work geometry changed"))
    magnetic = a.electromagnetic
    if magnetic !== nothing
        size(magnetic.apar) == st.g.n &&
            length(magnetic.canonical) == N &&
            all(k -> length(magnetic.canonical[k]) == st._counts[k], eachindex(st.owners)) ||
            throw(DimensionMismatch("gyrokinetic accepted electromagnetic geometry changed"))
    end
    rho_exact = st.work.rho_exact
    if rho_exact !== nothing
        size(rho_exact) == st.g.n ||
            throw(DimensionMismatch("signed gyrokinetic charge workspace geometry changed"))
    end
    for k in eachindex(st.owners)
        all(a -> length(a) == st._counts[k], (st._mu[k], st._weight[k], st._radius[k])) ||
            throw(DimensionMismatch("gyrokinetic invariant/radius geometry changed"))
    end
    st.weight_bath === nothing || _sg_weight_bath_geometry(st, st.weight_bath)
    for collection in (a.motion, st.work.old, st.work.trial, st.work.endpoint, st.work.rates...)
        length(collection) == N ||
            throw(DimensionMismatch("gyrokinetic stage population count changed"))
        for k in eachindex(collection)
            all(a -> length(a) == st._counts[k], _sg_arrays(collection[k])) ||
                throw(DimensionMismatch("gyrokinetic stage component geometry changed"))
        end
    end
    collision = _sg_collision(st)
    if collision !== nothing
        length(collision.mu) == N == length(collision.radius) ||
            throw(DimensionMismatch("gyrokinetic collision workspace population count changed"))
        for k in eachindex(st.owners)
            length(collision.mu[k]) == st._counts[k] == length(collision.radius[k]) ||
                throw(DimensionMismatch("gyrokinetic collision workspace marker count changed"))
        end
    end
    pair = st.pair
    if pair !== nothing
        pair_count = _sg_pair_workspace_length(st._counts, pair.populations, pair.channels)
        length(pair.cells) == length(pair.order) == pair_count ||
            throw(DimensionMismatch("gyrokinetic pair grouping workspace geometry changed"))
        opening = pair.opening
        if opening isa _SlabEMPairInputs
            length(opening.X) == N == length(opening.mu) && all(
                k ->
                    length(opening.mu[k]) == st._counts[k] &&
                        all(a -> length(a) == st._counts[k], opening.X[k]),
                eachindex(st._counts),
            ) || throw(DimensionMismatch("electromagnetic pair source witness geometry changed"))
        elseif opening isa _SlabEMParallelPairInputs
            length(opening.canonical) == N &&
                all(k -> length(opening.canonical[k]) == st._counts[k], eachindex(st._counts)) ||
                throw(DimensionMismatch("fixed-ring parallel source witness geometry changed"))
        end
    end
    return nothing
end
function _sg_bind(st::SlabGyrokineticPIC{T}, populations; values = true) where {T}
    _boris_accuracy_mode() ||
        throw(ArgumentError("slab gyrokinetics requires nearest rounding and gradual underflow"))
    populations isa AbstractVector ||
        throw(ArgumentError("gyrocentre populations must be an ordered vector"))
    Base.require_one_based_indexing(populations)
    length(populations) == length(st.owners) ||
        throw(DimensionMismatch("gyrocentre population count changed"))
    _sg_grid(st.g)
    _sg_geometry(st)
    collision = _sg_collision(st)
    for k in eachindex(st.owners)
        p = populations[k]
        p === st.owners[k] || throw(ArgumentError("gyrocentre population identity/order changed"))
        _sg_population(p; values)
        nparticles(p) == st._counts[k] ||
            throw(DimensionMismatch("gyrocentre particle count changed"))
        all(pair -> pair[1] === pair[2], zip(_sg_arrays(p), st._components[k])) ||
            throw(ArgumentError("gyrocentre component identities changed"))
        isequal((p.q, p.m), st._qm[k]) &&
            ((collision !== nothing && !values) || isequal(p.mu, st._mu[k])) &&
            isequal(p.weight, st._weight[k]) ||
            throw(ArgumentError("gyrokinetic fixed charges/masses/mu/weights changed"))
    end
    if collision !== nothing
        _validate_collisional_rng_pair(collision.rng, collision.trial_rng, "gyrokinetic collisions")
        if collision isa _SlabPairRelaxation && collision.opening !== nothing
            _validate_collisional_rng_pair(
                collision.rng,
                collision.opening.rng,
                "gyrokinetic pair opening",
            )
            _validate_collisional_rng_pair(
                collision.trial_rng,
                collision.opening.rng,
                "gyrokinetic pair opening",
            )
        end
    end
    _sg_storage(st)
    return nothing
end
function _sg_acquire(st)
    Threads.atomic_cas!(st.busy, false, true) == false ||
        throw(ArgumentError("gyrokinetic state/grid workspace is already in use"))
    return nothing
end
_sg_release(st) = (Threads.atomic_xchg!(st.busy, false); nothing)

function _sg_clock_interval(time::T, step::Int, h::T) where {T}
    iszero(step) && return iszero(time) && iszero(h)
    0 < h <= time || return false
    step == 1 && return time == h
    # Each step advances by at least one representable time from zero.
    # Positive IEEE encodings are ordered, including the subnormal range.
    bits = _fixed_clock_bits(time)
    step <= bits || return false
    lower = _ieee_from_bits(oftype(bits, step - 1))
    upper = prevfloat(time)
    # The previous clock must round to time when h is added. Addition is
    # monotone, so only the two floats bracketing the exact difference
    # can be needed, clipped to the admissible range.
    x = clamp(time - h, lower, upper)
    return x + h == time ||
           (x > lower && prevfloat(x) + h == time) ||
           (x < upper && nextfloat(x) + h == time)
end

function _sg_phase(initialized, time::T, step::Int, h::T, report) where {T}
    initialized && isfinite(time) && time >= 0 && step >= 0 && isfinite(h) && h >= 0 ||
        throw(ArgumentError("invalid synchronous gyrokinetic phase"))
    _sg_clock_interval(time, step, h) ||
        throw(ArgumentError("gyrokinetic clock/completed interval disagree"))
    report isa SlabGyrokineticFieldReport{T} ||
        throw(ArgumentError("gyrokinetic boundary requires its field receipt"))
    return nothing
end

function _sg_check_parallel_field(st)
    mirror = st.mirror
    if mirror isa _SlabGyroFullVectorMirror
        Q = _exact_rational
        for ps in st.owners, p in eachindex(ps.weight)
            X = ntuple(d -> ps.X[d][p], 3)
            field = _sg_mirror_at(mirror, X, st.g, st.B0)
            _sg_parallel_Bstar(field, Q(ps.m) * Q(ps.vpar[p]) / Q(ps.q))
        end
    end
    return nothing
end

function _sg_boundary(st)
    _sg_phase(st.initialized, st.time, st.step, st.last_dt, st.last_report)
    all(isfinite, st.rho_gc) && all(isfinite, st.phi) ||
        throw(ArgumentError("gyrokinetic boundary fields must be finite"))
    st.electromagnetic === nothing || _sg_em_boundary(st.electromagnetic)
    for p in st.owners, d = 1:3, x in p.X[d]
        0 <= x < st.g.L[d] ||
            throw(ArgumentError("gyrocentre boundary positions must be periodic representatives"))
    end
    a = st._accepted
    isequal((st.time, st.step, st.last_dt), a.clock) && isequal(st.last_report, a.report) ||
        throw(ArgumentError("gyrokinetic clock or field receipt changed since acceptance"))
    isequal(st.rho_gc, a.rho) && isequal(st.phi, a.phi) ||
        throw(ArgumentError("gyrokinetic fields changed without init!"))
    for (p, row) in zip(st.owners, a.motion)
        if !isequal((p.X, p.vpar), (row.X, row.vpar))
            _sg_check_parallel_field(st)
            throw(ArgumentError("gyrocentre motion changed without init!"))
        end
    end
    em, magnetic = st.electromagnetic, a.electromagnetic
    if em !== nothing && magnetic !== nothing
        isequal(em.apar, magnetic.apar) && isequal(em.canonical, magnetic.canonical) ||
            throw(ArgumentError("gyrokinetic canonical phase changed without init!"))
        isequal(em.report[], a.ampere) || throw(
            ArgumentError("gyrokinetic electromagnetic endpoint differs from its Ampère receipt"),
        )
        isequal(em.energy[], a.energy) || throw(
            ArgumentError("gyrokinetic electromagnetic endpoint energy differs from its receipt"),
        )
    end
    return nothing
end

function SlabGyrokineticPIC(
    g::FourierGrid{3,T},
    populations::AbstractVector;
    B0,
    Te = nothing,
    e = one(T),
    permittivity::Union{Nothing,Real} = nothing,
    nring = 16,
    field_rtol = sqrt(eps(T)),
    field_atol = zero(T),
    pitch_collision_rate::Real = zero(T),
    pair_collision_rate::Real = zero(T),
    pair_collision_weighting::Symbol = :equal,
    pair_collision_populations::Union{Nothing,Tuple{Integer,Integer}} = nothing,
    pair_collision_channels = (),
    pair_collision_law::Symbol = :default,
    collision_rng = nothing,
    mirror_amplitude::Real = zero(T),
    mirror_y_amplitude::Real = zero(T),
    mirror_modes = (1, 1),
    mirror_phase_turns = (0, 0),
    mirror_x_shear = nothing,
    permeability::Union{Nothing,Real} = nothing,
    ampere_atol::Real = zero(T),
    electromagnetic_gyroaverage::Symbol = :finite_larmor,
    electromagnetic_free_energy = nothing,
    weight_bath = nothing,
    polarization::Symbol = permeability === nothing ? :reference : :local_perpendicular,
    polarization_temperatures = nothing,
) where {T<:Union{Float32,Float64}}
    _boris_accuracy_mode() ||
        throw(ArgumentError("slab gyrokinetics requires nearest rounding and gradual underflow"))
    _sg_grid(g)
    Base.require_one_based_indexing(populations)
    isempty(populations) && throw(ArgumentError("at least one gyrocentre population is required"))
    all(p -> p isa GyrocentreSet{T}, populations) ||
        throw(ArgumentError("gyrocentre populations must match grid precision"))
    owners = GyrocentreSet{T}[p for p in populations]
    foreach(_sg_population, owners)
    B = _require_finite_positive_real("B0", B0, T)
    charge = _require_finite_positive_real("e", e, T)
    kinetic = permittivity !== nothing
    temp, epsilon = if kinetic
        Te === nothing ||
            throw(ArgumentError("kinetic gyrokinetic electrons use permittivity without Te"))
        permittivity > 0 || throw(ArgumentError("permittivity must be strictly positive"))
        zero(T), _require_finite_positive_real("permittivity", permittivity, T)
    else
        Te isa Real || throw(ArgumentError("adiabatic gyrokinetic electrons require a positive Te"))
        _require_finite_positive_real("Te", Te, T), zero(T)
    end
    count = _require_positive_intlike("nring", nring)
    count >= 3 && Float64(count) == count || throw(
        ArgumentError("nring must be at least three and exactly representable in phase precision"),
    )
    rtol = _require_finite_nonnegative_real("field_rtol", field_rtol, T)
    atol = _require_finite_nonnegative_real("field_atol", field_atol, T)
    rtol < 1 && (!iszero(rtol) || !iszero(atol)) ||
        throw(ArgumentError("field tolerances require rtol<1 and a positive tolerance"))
    Q = _exact_rational
    inventory = _sg_inventory(owners, g, charge)
    if kinetic
        inventory.mass > 0 && iszero(inventory.charge) || throw(
            ArgumentError(
                "kinetic gyrocentre populations require exact neutrality and positive total mass",
            ),
        )
    else
        inventory.charge > 0 ||
            throw(ArgumentError("adiabatic electrons require positive net gyrocentre charge"))
    end
    signed_charge = kinetic || any(p -> p.q < 0, owners)
    chi = _from_exact(T, inventory.mass / (_sg_volume(g) * Q(B)^2))
    alpha = kinetic ? zero(T) : _from_exact(T, Q(charge)^2 * inventory.ne0 / Q(temp))
    display = kinetic ? zero(T) : _from_exact(T, inventory.ne0)
    coefficients = kinetic ? (chi, epsilon) : (chi, alpha, display)
    all(x -> isfinite(x) && x >= floatmin(T), coefficients) ||
        throw(ArgumentError("gyrokinetic field coefficients must be positive normal values"))
    counts = map(nparticles, owners)
    amplitude = _sg_mirror_amplitude(T, "mirror_amplitude", mirror_amplitude)
    y_amplitude = _sg_mirror_amplitude(T, "mirror_y_amplitude", mirror_y_amplitude)
    mirror_modes isa Tuple &&
        mirror_phase_turns isa Tuple &&
        length(mirror_modes) == length(mirror_phase_turns) == 2 ||
        throw(ArgumentError("mirror modes and phase turns require x and y entries"))
    x_harmonic, y_harmonic = map(_sg_mirror_harmonic, mirror_modes, mirror_phase_turns)
    harmonics = (iszero(amplitude) ? _sg_default_mirror_harmonic() : x_harmonic, y_harmonic)
    mirror = if mirror_x_shear !== nothing
        mirror_x_shear isa NamedTuple &&
            length(mirror_x_shear) == 2 &&
            hasproperty(mirror_x_shear, :mode) &&
            hasproperty(mirror_x_shear, :phase_turns) ||
            throw(ArgumentError("mirror_x_shear requires mode and phase_turns"))
        kinetic &&
            permeability === nothing &&
            polarization === :local_perpendicular &&
            _stored_positive(y_amplitude) &&
            iszero(pitch_collision_rate) &&
            iszero(pair_collision_rate) &&
            pair_collision_channels isa Union{Tuple,AbstractVector} &&
            isempty(pair_collision_channels) || throw(
            ArgumentError(
                "transverse mirror shear requires positive mirror_y_amplitude and collisionless kinetic local-perpendicular electrostatics",
            ),
        )
        shear = _sg_mirror_harmonic(mirror_x_shear.mode, mirror_x_shear.phase_turns)
        rings = [Vector{_SlabGyroSpatialMirrorRing{T}}(undef, N) for N in counts]
        _SlabGyroSpatialMirror(
            amplitude,
            y_amplitude,
            Q(2π) / Q(g.L[3]),
            Q(2π) / Q(g.L[1]),
            harmonics,
            shear,
            rings,
        )
    elseif !iszero(y_amplitude)
        rings = [Vector{_SlabGyroVectorMirrorRing{T}}(undef, N) for N in counts]
        _SlabGyroVectorMirror(amplitude, y_amplitude, Q(2π) / Q(g.L[3]), harmonics, rings)
    elseif !iszero(amplitude)
        rings = [Vector{_SlabGyroMirrorRing{T}}(undef, N) for N in counts]
        _SlabGyroMirror(amplitude, Q(2π) / Q(g.L[3]), x_harmonic, rings)
    else
        nothing
    end
    electromagnetic_gyroaverage in (:finite_larmor, :zero_larmor) ||
        throw(ArgumentError("electromagnetic gyroaverage must be :finite_larmor or :zero_larmor"))
    zero_larmor = electromagnetic_gyroaverage === :zero_larmor
    zero_larmor &&
        permeability === nothing &&
        throw(ArgumentError("zero-Larmor gyroaverage requires the electromagnetic slab"))
    pair_collision_weighting in (:equal, :weighted) ||
        throw(ArgumentError("gyrocentre pair collision weighting must be :equal or :weighted"))
    weighted_pair = pair_collision_weighting === :weighted
    pair_collision_law in
    (:default, :fixed_ring_parallel, :coupled_ring_parallel, :mirror_thermal) || throw(
        ArgumentError(
            "gyrocentre pair law must be :default, :fixed_ring_parallel, :coupled_ring_parallel or :mirror_thermal",
        ),
    )
    coupled_exchange = pair_collision_law === :coupled_ring_parallel
    parallel_exchange = pair_collision_law === :fixed_ring_parallel || coupled_exchange
    channels = _sg_ring_channels(T, pair_collision_channels, owners)
    active_channels = !isempty(channels)
    (!active_channels || (coupled_exchange && pair_collision_populations === nothing)) || throw(
        ArgumentError(
            "active pair channels require the coupled ring law and a dedicated channel list",
        ),
    )
    cross_exchange = coupled_exchange && pair_collision_populations !== nothing
    disabled_cross = cross_exchange && iszero(pair_collision_rate)
    disabled_channels =
        coupled_exchange &&
        iszero(pair_collision_rate) &&
        !active_channels &&
        !isempty(pair_collision_channels)
    thermal_pair = pair_collision_law === :mirror_thermal
    if thermal_pair
        !iszero(pair_collision_rate) && mirror !== nothing && permeability === nothing || throw(
            ArgumentError(
                "mirror thermal pairs require a positive pair rate, a static mirror guide and the electrostatic slab",
            ),
        )
    end
    if parallel_exchange
        (!iszero(pair_collision_rate) || disabled_cross || active_channels || disabled_channels) &&
            permeability !== nothing &&
            !zero_larmor || throw(
            ArgumentError(
                "parallel ring exchange requires finite-Larmor electromagnetics and a positive enabled rate",
            ),
        )
        pair_collision_populations === nothing ||
            cross_exchange ||
            throw(ArgumentError("fixed-ring parallel exchange requires same-population pairs"))
    end
    weighted_pair &&
        iszero(pair_collision_rate) &&
        !disabled_cross &&
        !active_channels &&
        !disabled_channels &&
        throw(ArgumentError("weighted gyrocentre pairs require a positive pair collision rate"))
    if pair_collision_populations !== nothing
        iszero(pair_collision_rate) &&
            !disabled_cross &&
            throw(ArgumentError("interspecies gyrocentre pairs require a positive collision rate"))
        (!weighted_pair || cross_exchange) || throw(
            ArgumentError("interspecies and weighted same-population laws cannot be combined"),
        )
        disabled_cross &&
            _sg_pair_population_indices(pair_collision_populations, owners; require_weights = false)
    end
    pitch, pair = if iszero(pair_collision_rate) && !active_channels
        _sg_pitch_setup(T, pitch_collision_rate, collision_rng, counts), nothing
    else
        iszero(pitch_collision_rate) ||
            throw(ArgumentError("enable a single gyrocentre collision policy"))
        permeability === nothing ||
            zero_larmor ||
            parallel_exchange ||
            throw(
                ArgumentError(
                    "electromagnetic pairs require explicit zero-Larmor averaging or parallel ring exchange",
                ),
            )
        active_pair = _sg_pair_setup(
            T,
            pair_collision_rate,
            collision_rng,
            owners,
            counts,
            g,
            mirror,
            weighted_pair,
            pair_collision_populations,
            channels,
            zero_larmor,
            parallel_exchange,
            coupled_exchange,
            thermal_pair,
        )
        nothing, active_pair
    end
    if permeability !== nothing
        kinetic &&
            mirror === nothing &&
            pitch === nothing &&
            polarization === :local_perpendicular || throw(
            ArgumentError(
                "electromagnetic slab requires kinetic electrons, a constant guide, paired polarization and no pitch diffusion",
            ),
        )
    end
    polarization in (:reference, :local_perpendicular, :maxwellian_flr) || throw(
        ArgumentError(
            "gyrokinetic polarization must be :reference, :local_perpendicular or :maxwellian_flr",
        ),
    )
    flr = if polarization === :maxwellian_flr
        mirror === nothing && permeability === nothing || throw(
            ArgumentError("Maxwellian FLR polarization requires a uniform electrostatic slab"),
        )
        _sg_maxwellian_flr(g, owners, B, polarization_temperatures)
    else
        polarization_temperatures === nothing || throw(
            ArgumentError("polarization_temperatures requires polarization=:maxwellian_flr"),
        )
        nothing
    end
    electromagnetic_free_energy === nothing ||
        permeability !== nothing ||
        throw(
            ArgumentError(
                "gyrokinetic electromagnetic free energy requires an electromagnetic slab",
            ),
        )
    free = _sg_free_setup(T, electromagnetic_free_energy, owners)
    electromagnetic = _sg_em_setup(g, owners, permeability, ampere_atol, rtol, zero_larmor, free)
    bath = if weight_bath === nothing
        nothing
    else
        kinetic &&
            mirror === nothing &&
            electromagnetic === nothing &&
            pitch === nothing &&
            pair === nothing &&
            polarization === :local_perpendicular || throw(
            ArgumentError(
                "gyrokinetic weight bath requires a uniform collisionless kinetic slab with local perpendicular polarization",
            ),
        )
        _sg_weight_bath_setup(T, weight_bath, owners, g)
    end
    tensor =
        polarization === :local_perpendicular ?
        _sg_polarization_storage(g, mirror, chi, alpha, epsilon) : nothing
    radii = [T[_sg_radius(T, p.q, p.m, B, mu) for mu in p.mu] for p in owners]
    phases = NTuple{2,T}[]
    for k = 0:(count-1)
        sine, cosine = sincospi(2 * (Float64(k) / Float64(count)))
        push!(phases, (T(cosine), T(sine)))
    end
    lambda = zeros(T, g.n)
    gain = one(T)
    if tensor === nothing
        flr_symbol = flr === nothing ? nothing : flr.symbol
        for I in CartesianIndices(lambda)
            all(==(1), Tuple(I)) && continue
            operators = _sg_mode_operators(_ExactNumber(), g, I, chi, alpha, epsilon, flr_symbol)
            value = _from_exact(T, sum(operators))
            isfinite(value) && value >= floatmin(T) || throw(
                ArgumentError(
                    "gyrokinetic non-DC field symbols must be positive finite normal values",
                ),
            )
            lambda[I] = value
            gain = max(gain, inv(value))
        end
    end
    isfinite(gain) || throw(ArgumentError("gyrokinetic inverse field gain must be finite"))
    stages() = [_SlabGyroStage(T, N) for N in counts]
    work = _SlabGyroWork{T}(
        stages(),
        stages(),
        stages(),
        ntuple(_ -> stages(), 4),
        zeros(T, g.n),
        zeros(T, g.n),
        zeros(Complex{T}, g.n),
        zeros(Complex{T}, g.n),
        signed_charge ? zeros(Rational{BigInt}, g.n) : nothing,
    )
    st = SlabGyrokineticPIC{T,typeof(g)}(
        g,
        owners,
        B,
        temp,
        charge,
        epsilon,
        count,
        rtol,
        atol,
        chi,
        alpha,
        display,
        inventory,
        zeros(T, g.n),
        zeros(T, g.n),
        counts,
        [(p.q, p.m) for p in owners],
        [copy(p.mu) for p in owners],
        [copy(p.weight) for p in owners],
        radii,
        Tuple[_sg_arrays(p) for p in owners],
        phases,
        lambda,
        gain,
        work,
        pitch,
        pair,
        electromagnetic,
        mirror,
        tensor,
        flr,
        bath,
        false,
        zero(T),
        0,
        zero(T),
        nothing,
        Threads.Atomic{Bool}(false),
    )
    _sg_bind(st, populations)
    return st
end

function _sg_mirror_amplitude(::Type{T}, name, input) where {T}
    input >= 0 || throw(ArgumentError("$name must be nonnegative"))
    amplitude = _require_finite_nonnegative_real(name, input, T)
    iszero(amplitude) &&
        !iszero(input) &&
        throw(ArgumentError("positive $name must survive grid conversion"))
    return amplitude
end

function _sg_mirror_harmonic(mode, phase_turns)
    mode isa Integer && !(mode isa Bool) && 1 <= mode <= typemax(Int) ||
        throw(ArgumentError("mirror mode must be a positive integer within Int range"))
    phase_turns isa Union{Integer,Rational,Float16,Float32,Float64,BigFloat} &&
        isfinite(phase_turns) || throw(
        ArgumentError("mirror phase turns must be finite integer, rational or floating values"),
    )
    return (mode = Int(mode), phase_turns = mod(_exact_rational(phase_turns), 1))
end

function _sg_radius(::Type{T}, q, m, B, mu) where {T}
    Q = _exact_rational
    radius = _sqrt_from_exact(T, 2Q(m) * Q(mu) / (Q(q)^2 * Q(B)))
    isfinite(radius) && (iszero(mu) || !iszero(radius)) ||
        throw(ArgumentError("gyrocentre radius must be finite and positive when mu is positive"))
    return radius
end

function _sg_mirror_sine(phase)
    Q = _exact_rational
    fraction = _from_exact(Float64, phase)
    # At subnormal phase the cubic correction is below binary64 relative
    # accuracy. Retain the exact linear factor until the complete geometry.
    return abs(fraction) < floatmin(Float64) ? Q(Float64(π)) * phase : Q(sinpi(fraction))
end

function _sg_mirror_wave(phase)
    # Reduce around each trigonometric zero before conversion to avoid losing
    # either a small tilt or its small derivative close to a field extremum.
    integer = floor(Int, phase + 1 // 2)
    remainder = phase - integer
    sine = _sg_mirror_sine(remainder)
    cosine = _sg_mirror_sine(1 // 2 - abs(remainder))
    return isodd(integer) ? (-sine, -cosine) : (sine, cosine)
end

function _sg_mirror_wave(harmonic::_SlabMirrorHarmonic, phase)
    _sg_is_default_mirror_harmonic(harmonic) && return _sg_mirror_wave(phase)
    # In units of π, a complete longitudinal period advances the harmonic
    # by an even integer. Reduce exactly before entering the local trig kernel.
    return _sg_mirror_wave(mod(harmonic.mode * phase + 2 * harmonic.phase_turns, 2))
end

function _sg_mirror_tilt(mirror::_SlabGyroMirror, phase)
    harmonic = mirror.harmonic
    sine, cosine = _sg_mirror_wave(harmonic, phase)
    amplitude = _exact_rational(mirror.amplitude)
    return amplitude * sine, amplitude * mirror.wavenumber * harmonic.mode * cosine
end

function _sg_mirror_tilt(mirror::_SlabGyroFullVectorMirror, phase)
    # A circularly polarized guide retains constant represented magnitude.
    x_harmonic, y_harmonic = mirror.harmonics
    x_sine, x_cosine = _exact_unit_circle(_sg_mirror_wave(x_harmonic, phase)...)
    y_sine, y_cosine = if x_harmonic == y_harmonic
        x_sine, x_cosine
    else
        _exact_unit_circle(_sg_mirror_wave(y_harmonic, phase)...)
    end
    x, y = map(_exact_rational, (mirror.amplitude, mirror.y_amplitude))
    k = mirror.wavenumber
    return (
        x * x_sine,
        y * y_cosine,
        x * k * x_harmonic.mode * x_cosine,
        -y * k * y_harmonic.mode * y_sine,
    )
end

function _sg_mirror_field(mirror::_SlabGyroMirror, z::T, length_z::T, B0::T) where {T}
    Q = _exact_rational
    period = Q(length_z)
    wrapped = _periodic_coordinate(Q(z), zero(period), period, period)
    u, du = _sg_mirror_tilt(mirror, 2 * wrapped / period)
    metric_squared = 1 + u^2
    metric = _scaled_positive_rational_root(Float64, metric_squared, RoundNearest)
    return (
        B = Q(B0) * metric,
        derivative_B = Q(B0) * u * du / metric,
        bx = u / metric,
        bz = inv(metric),
        frame_turn = du / metric_squared,
    )
end

_sg_vector_cross(a, b) = ntuple(i -> _gyro_exact_cross_component(a, b, i), 3)
_sg_vector_dot(a, b) = sum(map(*, a, b))

function _sg_mirror_field(mirror::_SlabGyroVectorMirror, z::T, length_z::T, B0::T) where {T}
    Q = _exact_rational
    period = Q(length_z)
    wrapped = _periodic_coordinate(Q(z), zero(period), period, period)
    u, v, du, dv = _sg_mirror_tilt(mirror, 2 * wrapped / period)
    metric2 = 1 + u^2 + v^2
    metric = _scaled_positive_rational_root(Float64, metric2, RoundNearest)
    plane2 = 1 + u^2
    plane = _scaled_positive_rational_root(Float64, plane2, RoundNearest)
    change = (u * du + v * dv) / metric2
    zq = zero(metric)
    direction = (u / metric, v / metric, inv(metric))
    derivative = map((a, b) -> a - b * change, (du / metric, dv / metric, zq), direction)
    curl = (-derivative[2], derivative[1], zq)
    first = (inv(plane), zq, -u / plane)
    first_change = u * du / plane2
    dfirst = map((a, b) -> a - b * first_change, (zq, zq, -du / plane), first)
    second = _sg_vector_cross(direction, first)
    dsecond = map(+, _sg_vector_cross(derivative, first), _sg_vector_cross(direction, dfirst))
    base = Q(B0)
    B = base * metric
    return _SlabGyroVectorField(
        B,
        base^2 * metric2,
        B * change,
        direction,
        curl,
        (v * du - u * dv) / metric2,
        (first, second),
        (dfirst, dsecond),
    )
end

_sg_mirror_at(mirror, X, g, B0) = _sg_mirror_field(mirror, X[3], g.L[3], B0)

_sg_spatial_shear_wave(mirror::_SlabGyroSpatialMirror, phase_x) =
    _exact_unit_circle(_sg_mirror_wave(mirror.shear, phase_x)...)

function _sg_mirror_at(mirror::_SlabGyroSpatialMirror, X, g, B0)
    Q = _exact_rational
    period_x, period_z = Q(g.L[1]), Q(g.L[3])
    phase_x = 2 * mod(Q(X[1]), period_x) / period_x
    phase_z = 2 * mod(Q(X[3]), period_z) / period_z
    u, longitudinal_v, uz, longitudinal_vz = _sg_mirror_tilt(mirror, phase_z)
    shear, cosine = _sg_spatial_shear_wave(mirror, phase_x)
    v = shear * longitudinal_v
    vz = shear * longitudinal_vz
    vx = longitudinal_v * mirror.transverse_wavenumber * mirror.shear.mode * cosine
    metric2 = 1 + u^2 + v^2
    metric = _scaled_positive_rational_root(Float64, metric2, RoundNearest)
    plane2 = 1 + u^2
    plane = _scaled_positive_rational_root(Float64, plane2, RoundNearest)
    zq = zero(metric)
    change_x = v * vx / metric2
    change_z = (u * uz + v * vz) / metric2
    direction = (u / metric, v / metric, inv(metric))
    db_x = map((a, b) -> a - b * change_x, (zq, vx / metric, zq), direction)
    db_z = map((a, b) -> a - b * change_z, (uz / metric, vz / metric, zq), direction)
    curl = (-db_z[2], db_z[1] - db_x[3], db_x[2])
    # W⋅curl(W)/|W|² for the unnormalized direction W = (u, v, 1).
    torsion = (v * uz - u * vz + vx) / metric2
    first = (inv(plane), zq, -u / plane)
    first_change_z = u * uz / plane2
    dfirst_z = map((a, b) -> a - b * first_change_z, (zq, zq, -uz / plane), first)
    second = _sg_vector_cross(direction, first)
    dsecond_z = map(+, _sg_vector_cross(db_z, first), _sg_vector_cross(direction, dfirst_z))
    base = Q(B0)
    B = base * metric
    return _SlabGyroSpatialField(
        B,
        base^2 * metric2,
        (B * change_x, zq, B * change_z),
        direction,
        curl,
        torsion,
        (first, second),
        ((zq, zq, zq), _sg_vector_cross(db_x, first)),
        (dfirst_z, dsecond_z),
    )
end

# Non-throwing admission of `B*par = |B| + change`. When the torsion term is
# negative, also check the sign before approximation of the square-root magnitude.
_sg_parallel_Bstar_admits(field::_SlabGyroFullVectorField, change) =
    (change >= 0 || change^2 < field.squared_B) && field.B + change > 0

function _sg_parallel_Bstar(field::_SlabGyroFullVectorField, coefficient)
    change = coefficient * field.torsion
    _sg_parallel_Bstar_admits(field, change) ||
        throw(ArgumentError("gyrocentre full-vector B* parallel must be strictly positive"))
    return field.B + change
end

function _sg_polarization_row(mirror::Union{Nothing,_SlabGyroMirror}, phase, χ, inverse_spacing)
    u = mirror === nothing ? zero(_SlabPolarizationQ) : first(_sg_mirror_tilt(mirror, phase))
    metric2 = 1 + u^2
    return (
        z_gradient = -u * inverse_spacing[3],
        in_plane_weight = χ / (2 * metric2^2),
        y_stiffness = χ * inverse_spacing[2]^2 / (2 * metric2),
    )
end

function _sg_polarization_row(mirror::_SlabGyroVectorMirror, phase, χ, inverse_spacing)
    u, v, _, _ = _sg_mirror_tilt(mirror, phase)
    return _sg_vector_polarization_row(u, v, χ, inverse_spacing)
end

function _sg_vector_polarization_row(u, v, χ, inverse_spacing)
    dx, dy, dz = inverse_spacing
    factor = χ / (2 * (1 + u^2 + v^2)^2)
    # W²I - (u,v,1)(u,v,1)' is the squared cross-product form.
    return (
        xx = factor * (1 + v^2) * dx^2,
        xy = -factor * u * v * dx * dy,
        xz = -factor * u * dx * dz,
        yy = factor * (1 + u^2) * dy^2,
        yz = -factor * v * dy * dz,
        zz = factor * (u^2 + v^2) * dz^2,
    )
end

_sg_zonal_row(row::_SlabPolarizationRow, dx) = row.in_plane_weight * dx^2
_sg_zonal_row(row::_SlabVectorPolarizationRow, dx) = row.xx

function _sg_polarization_rows(mirror::Union{Nothing,_SlabGyroMirror}, nz, χ, inverse_spacing)
    Q = _exact_rational
    return _SlabPolarizationRow[
        _sg_polarization_row(mirror, 2 * Q(k - 1) / nz, χ, inverse_spacing) for k = 1:nz
    ]
end

function _sg_polarization_rows(mirror::_SlabGyroVectorMirror, nz, χ, inverse_spacing)
    Q = _exact_rational
    return _SlabVectorPolarizationRow[
        _sg_polarization_row(mirror, 2 * Q(k - 1) / nz, χ, inverse_spacing) for k = 1:nz
    ]
end

_sg_grid_polarization_rows(mirror, grid, χ, spacing) =
    _sg_polarization_rows(mirror, grid.n[3], χ, spacing)

function _sg_grid_polarization_rows(mirror::_SlabGyroSpatialMirror, g, χ, spacing)
    Q = _exact_rational
    nx, _, nz = g.n
    shear = [first(_sg_spatial_shear_wave(mirror, 2Q(i - 1) / nx)) for i = 1:nx]
    # The y direction shares one row per x-z node, with x contiguous.
    rows = Vector{_SlabVectorPolarizationRow}(undef, Base.checked_mul(nx, nz))
    for k = 1:nz
        u, v, _, _ = _sg_mirror_tilt(mirror, 2Q(k - 1) / nz)
        for i = 1:nx
            rows[i+(k-1)*nx] = _sg_vector_polarization_row(u, v * shear[i], χ, spacing)
        end
    end
    return rows
end

function _sg_polarization_coefficients(g, mirror, chi, alpha, epsilon)
    Q = _exact_rational
    inverse_spacing = map(x -> inv(Q(x)), g.dx)
    χ, α = Q(chi), Q(alpha)
    rows = _sg_grid_polarization_rows(mirror, g, χ, inverse_spacing)
    x_gradient = inverse_spacing[1]
    polarization_upper = 4χ * sum(abs2, inverse_spacing)
    vacuum = map(d -> Q(epsilon) * d^2, inverse_spacing)
    if !iszero(epsilon)
        # The vacuum stiffness is positive on every nonconstant mode.
        # The periodic 1D modes satisfy 4 sin(π/n)^2 >= 16/n^2.
        lower = 16 * minimum(d -> vacuum[d] / g.n[d] / g.n[d], 1:3)
        return rows, x_gradient, vacuum, polarization_upper + 4 * sum(vacuum), lower
    end
    # On zero-mean x-only fields, 4 sin(π/nx)^2 >= 16/nx^2. Both
    # oriented difference sets contribute the same x-only quadratic.
    zonal_lower = 2 * minimum(row -> _sg_zonal_row(row, x_gradient), rows) * (Q(4) / g.n[1])^2
    # Split any zero-mean field into its x-only and P_yz parts. The squared
    # triangle bound gives ||v_zonal||² <= 2*(Qpol(v) + upper*||P_yz v||²)/zonal_lower.
    minimum_eigenvalue = min(zonal_lower / 2, α / (1 + 2 * polarization_upper / zonal_lower))
    return rows, x_gradient, vacuum, polarization_upper + α, minimum_eigenvalue
end

function _sg_polarization_storage(
    g::FourierGrid{3,T},
    mirror::Union{Nothing,_SlabGyroMirror,_SlabGyroFullVectorMirror},
    chi::T,
    alpha::T,
    epsilon::T,
) where {T<:Union{Float32,Float64}}
    rows, x_gradient, vacuum, scale, minimum_eigenvalue =
        _sg_polarization_coefficients(g, mirror, chi, alpha, epsilon)
    return _sg_make_polarization(g, rows, x_gradient, vacuum, scale, minimum_eigenvalue)
end

function _sg_make_polarization(
    g::FourierGrid{3,T},
    rows::Vector{R},
    x_gradient::_SlabPolarizationQ,
    vacuum::NTuple{3,_SlabPolarizationQ},
    scale::_SlabPolarizationQ,
    minimum_eigenvalue::_SlabPolarizationQ,
) where {T<:Union{Float32,Float64},R}
    n = length(g.cbuf)
    solver = _ConjugateGradients(T, n)
    return _SlabGyroPolarization{T,R}(
        rows,
        x_gradient,
        vacuum,
        scale,
        minimum_eigenvalue,
        zeros(_SlabPolarizationQ, g.n),
        zeros(_SlabPolarizationQ, g.n),
        zeros(T, n),
        solver,
    )
end

_sg_polarization_arrays(w::_SlabGyroPolarization) =
    (w.rows, w.potential, w.action, w.rhs, _solver_arrays(w.solver)...)

function _validate_sg_polarization(st)
    w, g = st.polarization, st.g
    expected = _sg_polarization_coefficients(g, st.mirror, st.chi, st.alpha, st.permittivity)
    isequal((w.rows, w.x_gradient, w.vacuum_stiffness, w.scale, w.minimum_eigenvalue), expected) ||
        throw(ArgumentError("gyrokinetic local polarization coefficients changed"))
    s, n = w.solver, length(g.cbuf)
    size(w.potential) == size(w.action) == g.n &&
        all(a -> length(a) == n, (w.rhs, s.x, s.r, s.p, s.Ap)) &&
        isempty(s.z) ||
        throw(DimensionMismatch("gyrokinetic local polarization workspace layout changed"))
    return nothing
end

function _sg_polarization_transfer(row::_SlabPolarizationRow, x_gradient, dx, dy, dz)
    in_plane = row.in_plane_weight * (x_gradient * dx + row.z_gradient * dz)
    return (x_gradient * in_plane, row.y_stiffness * dy, row.z_gradient * in_plane)
end

function _sg_polarization_transfer(row::_SlabVectorPolarizationRow, x_gradient, dx, dy, dz)
    return (
        row.xx * dx + row.xy * dy + row.xz * dz,
        row.xy * dx + row.yy * dy + row.yz * dz,
        row.xz * dx + row.yz * dy + row.zz * dz,
    )
end

# Each local linear row contributes its value times that same row's transpose.
# A single owner supplies the cold CG action, original residual and energy.
function _sg_apply_local_polarization!(w::_SlabGyroPolarization, g)
    values, out = w.potential, w.action
    fill!(out, zero(_SlabPolarizationQ))
    nx, ny, nz = g.n
    x_dependent = length(w.rows) != nz
    for I in CartesianIndices(values), shift in (-1, 1)
        i, j, k = Tuple(I)
        ix = CartesianIndex(mod1(i + shift, nx), j, k)
        iy = CartesianIndex(i, mod1(j + shift, ny), k)
        iz = CartesianIndex(i, j, mod1(k + shift, nz))
        center = values[I]
        tx, ty, tz = _sg_polarization_transfer(
            w.rows[x_dependent ? i + (k - 1) * nx : k],
            w.x_gradient,
            values[ix] - center,
            values[iy] - center,
            values[iz] - center,
        )
        out[I] -= tx + ty + tz
        out[ix] += tx
        out[iy] += ty
        out[iz] += tz
    end
    return out
end

function _sg_add_field_response!(w::_SlabGyroPolarization, alpha, g)
    values, out = w.potential, w.action
    nx, ny, nz = g.n
    if iszero(alpha)
        wx, wy, wz = w.vacuum_stiffness
        for k = 1:nz, j = 1:ny, i = 1:nx
            center = 2 * values[i, j, k]
            x = center - values[mod1(i - 1, nx), j, k] - values[mod1(i + 1, nx), j, k]
            y = center - values[i, mod1(j - 1, ny), k] - values[i, mod1(j + 1, ny), k]
            z = center - values[i, j, mod1(k - 1, nz)] - values[i, j, mod1(k + 1, nz)]
            out[i, j, k] += wx * x + wy * y + wz * z
        end
    else
        for i = 1:nx
            mean = sum(values[i, j, k] for j = 1:ny, k = 1:nz) / (ny * nz)
            for j = 1:ny, k = 1:nz
                out[i, j, k] += alpha * (values[i, j, k] - mean)
            end
        end
    end
    return out
end

function _sg_load_local_potential!(w::_SlabGyroPolarization, input)
    length(input) == length(w.potential) ||
        throw(DimensionMismatch("gyrokinetic local potential length differs"))
    for i in eachindex(input)
        x = input[i]
        isfinite(x) || throw(ArgumentError("gyrokinetic local potential must be finite"))
        w.potential[i] = _exact_rational(x)
    end
    return nothing
end

struct _SlabPolarizationOperator{T,G,R}
    data::_SlabGyroPolarization{T,R}
    grid::G
    alpha::_SlabPolarizationQ
end

Base.eltype(::_SlabPolarizationOperator{T}) where {T} = T
Base.size(A::_SlabPolarizationOperator) = (length(A.data.rhs), length(A.data.rhs))
Base.size(A::_SlabPolarizationOperator, d::Integer) = d <= 2 ? length(A.data.rhs) : 1
function LinearAlgebra.mul!(out::Vector{T}, A::_SlabPolarizationOperator{T}, x::Vector{T}) where {T}
    w, g = A.data, A.grid
    _sg_load_local_potential!(w, x)
    _sg_apply_local_polarization!(w, g)
    _sg_add_field_response!(w, A.alpha, g)
    mean = sum(w.potential) / length(w.potential)
    for i in eachindex(out)
        out[i] = _from_exact(T, w.action[i] / w.scale + mean)
        isfinite(out[i]) ||
            throw(ArgumentError("gyrokinetic local polarization action exceeds range"))
    end
    return out
end

function _sg_local_residual!(st)
    data, w, g = st.polarization, st.work, st.g
    _sg_load_local_potential!(data, w.phi)
    _sg_apply_local_polarization!(data, g)
    _sg_add_field_response!(data, _exact_rational(st.alpha), g)
    n = length(w.rho)
    # The exact volume-average absolute residual bounds all normalized Fourier
    # components. Check both nodal storage and the original adjoint ring rows.
    mean = _exact_float_sum(w.rho) / n
    represented =
        sum(i -> abs(data.action[i] - (_exact_rational(w.rho[i]) - mean)), eachindex(w.rho)) / n
    st.electromagnetic === nothing && return represented
    source = w.rho_exact
    source === nothing && throw(
        ArgumentError("gyrokinetic electromagnetic residual requires the exact charge source"),
    )
    source_mean = sum(source) / n
    original = sum(i -> abs(data.action[i] - (source[i] - source_mean)), eachindex(source)) / n
    return max(represented, original)
end

function _sg_ring(st::SlabGyrokineticPIC{T}, stage, k, p, radii, moments = st._mu) where {T}
    X = ntuple(d -> stage[k].X[d][p], 3)
    mirror = st.mirror
    if mirror !== nothing
        field = _sg_mirror_at(mirror, X, st.g, st.B0)
        q, m = st._qm[k]
        mu = moments[k][p]
        radius = _sg_radius(T, q, m, field.B, mu)
        if field isa _SlabGyroFullVectorField
            Q = _exact_rational
            coefficient = Q(m) * Q(stage[k].vpar[p]) / Q(q)
            parallel = _sg_parallel_Bstar(field, coefficient)
            Bstar = map(
                (b, curl) -> field.B * b + coefficient * curl,
                field.direction,
                field.curl_direction,
            )
            if field isa _SlabGyroSpatialField
                return _SlabGyroSpatialMirrorRing(X, radius, mu, field, Bstar, parallel)
            end
            return _SlabGyroVectorMirrorRing(X, radius, mu, field, Bstar, parallel)
        end
        return _SlabGyroMirrorRing(
            X,
            radius,
            mu,
            field.B,
            field.derivative_B,
            field.bx,
            field.bz,
            field.frame_turn,
        )
    end
    em = st.electromagnetic
    radius = em !== nothing && em.zero_larmor ? zero(T) : radii[k][p]
    B = (zero(st.B0), zero(st.B0), st.B0)
    return (X, radius, B, _gyro_ring_geometry(X, radius, B))
end
function _sg_ring_point(ring, phase)
    point = _gyro_ring_point(ring..., phase...)
    all(isfinite, point) || throw(ArgumentError("gyrocentre ring point is not representable"))
    return point
end

function _sg_ring_point(ring::_SlabGyroMirrorRing{T}, phase) where {T}
    iszero(ring.radius) && return ring.center
    Q = _exact_rational
    cosine, sine = map(Q, phase)
    radius = Q(ring.radius)
    # e1=(b_z,0,-b_x), e2=(0,1,0), so e1 × e2 = b.
    offsets = (radius * cosine * ring.bz, radius * sine, -radius * cosine * ring.bx)
    point = map((x, shift) -> _from_exact(T, Q(x) + shift), ring.center, offsets)
    all(isfinite, point) ||
        throw(ArgumentError("gyrocentre mirror ring point is not representable"))
    return point
end
function _sg_frame_vector(frame, cosine, sine)
    return map((e1, e2) -> cosine * e1 + sine * e2, frame...)
end

function _sg_ring_point(
    ring::Union{_SlabGyroVectorMirrorRing{T},_SlabGyroSpatialMirrorRing{T}},
    phase,
) where {T}
    iszero(ring.radius) && return ring.center
    Q = _exact_rational
    radial = _sg_frame_vector(ring.field.frame, map(Q, phase)...)
    radius = Q(ring.radius)
    point = map((x, direction) -> _from_exact(T, Q(x) + radius * direction), ring.center, radial)
    all(isfinite, point) ||
        throw(ArgumentError("gyrocentre full-vector ring point is not representable"))
    return point
end

_sg_cells(point, g) = ntuple(d -> _periodic_cell_position(point[d], g.L[d], g.dx[d]), Val(3))
_sg_stencil(point, g) = map(cell -> _stencil1d(TSC(), cell), _sg_cells(point, g))

# The nodes under a point along each axis.
_sg_nodes(stencils, g) =
    ntuple(d -> ntuple(i -> _wrapped_cell(stencils[d][1] + i - 1, g.n[d]), Val(3)), Val(3))

# The smallest number other than zero in a tuple of numbers between -1 and 1.
@inline _sg_least(row) = min(map(x -> ifelse(iszero(x), one(x), abs(x)), row)...)

_sg_deposited_ring(st, stage, k, p, radii) =
    st.mirror === nothing ? _sg_ring(st, stage, k, p, radii) : st.mirror.rings[k][p]

function _sg_deposit_exact!(
    st::SlabGyrokineticPIC{T},
    stage,
    radii,
    moments,
    reuse_rings,
    marker_weights = nothing,
) where {T}
    out, g, scratch = st.work.rho, st.g, st.work.rho_exact
    Q = _exact_rational
    z = zero(Rational{BigInt})
    sums = scratch === nothing ? fill(z, g.n) : fill!(scratch, z)
    for (k, pset) in enumerate(st.owners), p in eachindex(pset.weight)
        ring = if reuse_rings
            _sg_deposited_ring(st, stage, k, p, radii)
        else
            value = _sg_ring(st, stage, k, p, radii, moments)
            st.mirror === nothing || (st.mirror.rings[k][p] = value)
            value
        end
        number = marker_weights === nothing ? pset.weight[p] : marker_weights[k][p]
        charge = Q(pset.q) * Q(number)
        for phase in st._phases
            stencil = _sg_stencil(_sg_ring_point(ring, phase), g)
            iszero(charge) && continue
            weights = map(row -> map(Q, row[2]), stencil)
            nodes = ntuple(3) do d
                ntuple(i -> _wrapped_cell(stencil[d][1] + i - 1, g.n[d]), 3)
            end
            for iz = 1:3, iy = 1:3
                yz = charge * weights[3][iz] * weights[2][iy]
                iszero(yz) && continue
                for ix = 1:3
                    wx = weights[1][ix]
                    iszero(wx) && continue
                    sums[nodes[1][ix], nodes[2][iy], nodes[3][iz]] += yz * wx
                end
            end
        end
    end
    divisor = st.nring * _sg_cell_volume(g)
    for i = 1:length(out)
        out[i] = _from_exact(T, sums[i] / divisor)
        isfinite(out[i]) || throw(ArgumentError("gyroaveraged charge density is not representable"))
    end
    return out
end

function _sg_deposit!(
    st::SlabGyrokineticPIC{T},
    stage,
    radii = st._radius,
    moments = st._mu,
) where {T}
    st.electromagnetic === nothing || return _sg_em_deposit_charge!(st, stage, radii)
    # Signed species can cancel even when every native partial is finite.
    # Retain the original marker and basis factors until one nodal rounding.
    st.work.rho_exact === nothing || return _sg_deposit_exact!(st, stage, radii, moments, false)
    out, g = st.work.rho, st.g
    fill!(out, zero(T))
    lost = false
    for (k, pset) in enumerate(st.owners), p in eachindex(pset.weight)
        ring = _sg_ring(st, stage, k, p, radii, moments)
        st.mirror === nothing || (st.mirror.rings[k][p] = ring)
        charge = pset.q * pset.weight[p]
        lost |= _deposition_product_lost(pset.q, pset.weight[p], charge)
        for phase in st._phases
            stencils = _sg_stencil(_sg_ring_point(ring, phase), g)
            nx, ny, nz = _sg_nodes(stencils, g)
            wx, wy, wz = map(last, stencils)
            # All weights are at most one, so this is the smallest of all products below.
            smallest = abs(charge) * _sg_least(wx) * _sg_least(wy) * _sg_least(wz)
            lost |= !iszero(charge) && !(smallest >= 2floatmin(T))
            # A sum that is not finite stays so and is found below.
            @inbounds for c = 1:3, b = 1:3, a = 1:3
                out[nx[a], ny[b], nz[c]] += charge * wx[a] * wy[b] * wz[c]
            end
        end
    end
    volume = _from_exact(T, _sg_cell_volume(g))
    denominator = T(st.nring) * volume
    lost |= T(st.nring) != st.nring || !isfinite(denominator) || denominator < floatmin(T)
    if !lost
        for I in eachindex(out)
            original = out[I]
            out[I] /= denominator
            lost |= _deposition_range_lost(out[I]) || (!iszero(original) && iszero(out[I]))
        end
    end
    lost && return _sg_deposit_exact!(st, stage, radii, moments, true)
    all(isfinite, out) || throw(ArgumentError("gyroaveraged charge density is not representable"))
    return out
end

# The smallest magnitude of a field other than zero, and the largest one.
function _sg_magnitudes(field::Array{T}) where {T}
    low, high = T(Inf), zero(T)
    @inbounds @simd for i in eachindex(field)
        x = abs(field[i])
        low, high = min(low, ifelse(iszero(x), T(Inf), x)), max(high, x)
    end
    return low, high
end

# A number `at(q, a, b)` of the field lies on the node q along one axis and on the nodes a and b
# along the two others. Return the derivative along the first axis, and whether two parts of a sum
# cancelled each other exactly.
@inline function _sg_slope(at, pair, wa, wb, dx)
    total, cancelled = zero(dx), false
    for a = 1:3, b = 1:3
        center = at(2, a, b)
        left, right = pair.left * (at(1, a, b) - center), pair.right * (at(3, a, b) - center)
        line = left + right
        next = total + line * wa[a] * wb[b]
        cancelled |= (iszero(line) & !iszero(left)) | (iszero(next) & !iszero(total))
        total = next
    end
    return total / dx, cancelled
end

# The value and the gradient of a potential at a point with TSC weights. A constant potential has
# exactly no gradient. `magnitudes` are those of the field.
function _sg_sample(field, point, g::FourierGrid{3,T}, magnitudes = _sg_magnitudes(field)) where {T}
    cells = _sg_cells(point, g)
    stencils = map(cell -> _stencil1d(TSC(), cell), cells)
    pairs = map((cell, stencil) -> _tsc_derivative_pair(cell, stencil[1]), cells, stencils)
    nodes, weights = _sg_nodes(stencils, g), map(last, stencils)
    (nx, ny, nz), (wx, wy, wz), (low, high) = nodes, weights, magnitudes
    # A sum of numbers with the magnitude m or more is zero or at least m*eps/2. A gradient takes
    # three such sums in a row. With these bounds no number on the way to the sample leaves the
    # normal range.
    edges = min(map(pair -> _sg_least((pair.left, pair.right)), pairs)...)
    smallest = low * _sg_least(wx) * _sg_least(wy) * _sg_least(wz) * edges
    if smallest * (eps(T)^3 / (16 * max(one(T), maximum(g.dx)))) >= floatmin(T) &&
       high <= floatmax(T) / 64 * min(one(T), minimum(g.dx))
        value, cancelled = zero(T), false
        @inbounds for c = 1:3, b = 1:3, a = 1:3
            next = value + field[nx[a], ny[b], nz[c]] * wx[a] * wy[b] * wz[c]
            cancelled |= iszero(next) & !iszero(value)
            value = next
        end
        at_x(q, a, b) = @inbounds field[nx[q], ny[a], nz[b]]
        at_y(q, a, b) = @inbounds field[nx[a], ny[q], nz[b]]
        at_z(q, a, b) = @inbounds field[nx[a], ny[b], nz[q]]
        gx, cancelled_x = _sg_slope(at_x, pairs[1], wy, wz, g.dx[1])
        gy, cancelled_y = _sg_slope(at_y, pairs[2], wx, wz, g.dx[2])
        gz, cancelled_z = _sg_slope(at_z, pairs[3], wx, wy, g.dx[3])
        cancelled | cancelled_x | cancelled_y | cancelled_z || return (value, gx, gy, gz)
    end
    return _sg_exact_sample(field, nodes, weights, pairs, g)
end

@noinline function _sg_exact_sample(field, nodes, weights, pairs, g::FourierGrid{3,T}) where {T}
    Q = _exact_rational
    total = zero(Rational{BigInt})
    slopes = [zero(Rational{BigInt}) for _ = 1:3]
    # The derivatives of the three weights in cells.
    changes = map(pairs) do pair
        delta = Q(pair.delta)
        (delta - 1 // 2, -2 * delta, delta + 1 // 2)
    end
    for O in CartesianIndices((3, 3, 3))
        value = Q(field[ntuple(d -> nodes[d][O[d]], Val(3))...])
        row = ntuple(d -> Q(weights[d][O[d]]), Val(3))
        total += value * prod(row)
        for d = 1:3
            slopes[d] += value * prod(Base.setindex(row, changes[d][O[d]], d))
        end
    end
    sample = (_from_exact(T, total), ntuple(d -> _from_exact(T, slopes[d] / Q(g.dx[d])), Val(3))...)
    all(isfinite, sample) ||
        throw(ArgumentError("gyroaveraged potential sample/gradient is not representable"))
    return sample
end

function _sg_stream_add(state, sample)
    parts, exact = state
    if exact === nothing
        updated = _gyro_ring_add(parts, sample)
        return updated[3] ? (updated, nothing) :
               (parts, _gyro_exact_parts(parts) + _exact_rational(sample))
    end
    return parts, exact + _exact_rational(sample)
end

function _sg_stream_add(state, sample::Rational{BigInt})
    parts, exact = state
    total = exact === nothing ? _gyro_exact_parts(parts) : exact
    return parts, total + sample
end

_sg_ring_z_gradient(ring, phase, sample) = sample[4]
function _sg_ring_z_gradient(ring::_SlabGyroMirrorRing, phase, sample)
    iszero(ring.radius) && return sample[4]
    Q = _exact_rational
    cosine, sine = map(Q, phase)
    gx, gy, gz = map(Q, Base.tail(sample))
    radius = Q(ring.radius)
    radial = (gx * ring.bz - gz * ring.bx) * cosine + gy * sine
    rotation = (gx * ring.bx + gz * ring.bz) * cosine
    # Include both rho' and e1'=-frame_turn*b in the derivative of the
    # deposited ring's pullback. Only the centre's z coordinate varies them.
    return gz - radius * (ring.derivative_B * radial / (2 * ring.B) + ring.frame_turn * rotation)
end

function _sg_ring_z_gradient(ring::_SlabGyroVectorMirrorRing, phase, sample)
    iszero(ring.radius) && return sample[4]
    Q = _exact_rational
    cosine, sine = map(Q, phase)
    field = ring.field
    radial = _sg_frame_vector(field.frame, cosine, sine)
    rotation = _sg_frame_vector(field.derivative_frame, cosine, sine)
    radius_change = field.derivative_B / (2 * field.B)
    derivative = map((a, b) -> a - radius_change * b, rotation, radial)
    return Q(sample[4]) + Q(ring.radius) * _sg_vector_dot(map(Q, Base.tail(sample)), derivative)
end

_sg_ring_gradient(ring, phase, sample) =
    (sample[2], sample[3], _sg_ring_z_gradient(ring, phase, sample))

function _sg_ring_gradient(ring::_SlabGyroSpatialMirrorRing, phase, sample)
    iszero(ring.radius) && return Base.tail(sample)
    Q = _exact_rational
    cosine, sine = map(Q, phase)
    field = ring.field
    radial = _sg_frame_vector(field.frame, cosine, sine)
    gradient = map(Q, Base.tail(sample))
    radial_sample = _sg_vector_dot(gradient, radial) / (2 * field.B)
    dx_frame = _sg_frame_vector(field.derivative_x_frame, cosine, sine)
    dz_frame = _sg_frame_vector(field.derivative_z_frame, cosine, sine)
    radius = Q(ring.radius)
    correction_x = _sg_vector_dot(gradient, dx_frame) - field.gradient_B[1] * radial_sample
    correction_z = _sg_vector_dot(gradient, dz_frame) - field.gradient_B[3] * radial_sample
    return (gradient[1] + radius * correction_x, sample[3], gradient[3] + radius * correction_z)
end

function _sg_gather(
    st::SlabGyrokineticPIC{T},
    ring,
    magnitudes = _sg_magnitudes(st.work.phi),
) where {T}
    sums = ntuple(_ -> ((zero(T), zero(T), true), nothing), Val(4))
    for phase in st._phases
        sample = _sg_sample(st.work.phi, _sg_ring_point(ring, phase), st.g, magnitudes)
        gx, gy, gz = _sg_ring_gradient(ring, phase, sample)
        sums = (
            _sg_stream_add(sums[1], sample[1]),
            _sg_stream_add(sums[2], gx),
            _sg_stream_add(sums[3], gy),
            _sg_stream_add(sums[4], gz),
        )
    end
    values = (
        _gyro_ring_mean(sums[1]..., st.nring, T),
        _gyro_ring_mean(sums[2]..., st.nring, T),
        _gyro_ring_mean(sums[3]..., st.nring, T),
        _gyro_ring_mean(sums[4]..., st.nring, T),
    )
    all(isfinite, values) ||
        throw(ArgumentError("gyroaveraged potential/gradient is not representable"))
    return values
end

function _sg_fft!(out, field, g::FourierGrid{3,T}, gain::T) where {T}
    magnitude = maximum(abs, field)
    isfinite(magnitude) || throw(ArgumentError("gyrokinetic FFT input must be finite"))
    safe = SpectralOperators._fft_safe_magnitude(T, length(field), gain)
    scale = SpectralOperators._fft_input_scale(magnitude, safe)
    SpectralOperators._copy_fft_input!(out, field, scale)
    g.plan * out
    all(isfinite, out) || throw(ArgumentError("gyrokinetic FFT data are not finite"))
    return scale
end
# Return a represented approximation to 1 - exp(-b)*I₀(b). At small b
# evaluate the complement divided by b to avoid losing its leading term.
function _sg_maxwellian_complement(b::_SlabPitchQ)
    x = _from_exact(Float64, b)
    x <= eps(Float64) / 4 && return b
    if x <= 1
        term = total = 1.0
        correction = 0.0
        m = 1
        while true
            term *= -x * (2m + 1) / (m + 1)^2
            abs(term) <= eps(Float64) / 8 && break
            total, correction = _gyro_compensated_add(total, correction, term)
            m += 1
        end
        return b * _exact_rational(total + correction)
    end
    if x <= 128
        # Sum the positive scaled I₀ series, stopping after a bound on
        # its decreasing tail falls below the rounding scale.
        term = total = exp(-x)
        correction = 0.0
        m = 1
        while true
            ratio = (x / (2m))^2
            if ratio < 1 && term * ratio <= (1 - ratio) * (eps(Float64) / 8)
                break
            end
            term *= ratio
            total, correction = _gyro_compensated_add(total, correction, term)
            m += 1
        end
        return _exact_rational(1 - (total + correction))
    end
    # The Bessel integral bounds Γ₀ by 1/sqrt(pi*b) + exp(-b)/2.
    x >= 0x1p112 && return one(_SlabPitchQ)
    # Twelve corrections of the large-argument scaled I₀ expansion.
    term = total = 1.0
    for m = 1:12
        term *= (2m - 1)^2 / (8m * x)
        total += term
    end
    return _exact_rational(1 - total / sqrt(2π * x))
end

function _sg_maxwellian_flr(g::FourierGrid{3,T}, owners, B, input) where {T}
    input isa Union{Tuple,AbstractVector} && length(input) == length(owners) || throw(
        ArgumentError(
            "Maxwellian FLR polarization requires one reference temperature per population",
        ),
    )
    temperatures = map(Tuple(input)) do value
        value isa Real && !(value isa Bool) ||
            throw(ArgumentError("gyrokinetic polarization temperatures must be real energies"))
        _require_finite_positive_real("gyrokinetic polarization temperature", value, T)
    end
    Q = _exact_rational
    volume = _sg_volume(g)
    guide_squared = Q(B)^2
    species = Tuple{_SlabPitchQ,_SlabPitchQ}[]
    for (p, temperature) in zip(owners, temperatures)
        number = _exact_float_sum(p.weight)
        iszero(number) && continue
        charge_squared = Q(p.q)^2
        push!(
            species,
            (
                charge_squared * number / (volume * Q(temperature)),
                Q(p.m) * Q(temperature) / (charge_squared * guide_squared),
            ),
        )
    end
    nx, ny = g.n[1], g.n[2]
    kx_squared = [Q(g.kfull[1][i])^2 for i = 1:(nx÷2+1)]
    ky_squared = [Q(g.kfull[2][j])^2 for j = 1:(ny÷2+1)]
    symbol = Matrix{_SlabPitchQ}(undef, nx, ny)
    for j = 1:ny, i = 1:nx
        # Canonical full Fourier metadata puts the nonnegative modes first,
        # including the even-grid Nyquist. The symbol is even in each axis.
        ix, jy = abs(g.midx[1][i]) + 1, abs(g.midx[2][j]) + 1
        if i != ix || j != jy
            symbol[i, j] = symbol[ix, jy]
            continue
        end
        kperp_squared = kx_squared[ix] + ky_squared[jy]
        symbol[i, j] = sum(
            amplitude * _sg_maxwellian_complement(kperp_squared * radius_squared) for
            (amplitude, radius_squared) in species
        )
    end
    return _SlabMaxwellianFLR{T}(temperatures, symbol)
end

# The polarization and the electron or vacuum response of one mode, in the numbers of `number`.
function _sg_mode_operators(
    number::N,
    g::FourierGrid{3},
    I::CartesianIndex{3},
    chi,
    alpha,
    epsilon,
    flr_symbol,
) where {N}
    kx, ky, kz = map((k, i) -> number(k[i]), g.kfull, Tuple(I))
    kperp_squared = kx * kx + ky * ky
    polarization =
        flr_symbol === nothing ? number(chi) * kperp_squared : number(flr_symbol[I[1], I[2]])
    iszero(epsilon) || return polarization, number(epsilon) * (kperp_squared + kz * kz)
    screened = g.midx[2][I[2]] != 0 || g.midx[3][I[3]] != 0
    return polarization, number(screened ? alpha : zero(alpha))
end
function _sg_mode_operators(number::N, st::SlabGyrokineticPIC, I) where {N}
    flr_symbol = st.flr === nothing ? nothing : st.flr.symbol
    return _sg_mode_operators(number, st.g, I, st.chi, st.alpha, st.permittivity, flr_symbol)
end

# The components of symbol * phi - rho in one mode.
function _sg_mode_defects(number::N, st, I, source_scale, phi_scale) where {N}
    symbol = +(_sg_mode_operators(number, st, I)...)
    return map(reim(st.work.phihat[I]), reim(st.work.source[I])) do phi, rho
        symbol * (number(phi) * number(phi_scale)) - number(rho) * number(source_scale)
    end
end

# The largest of these components in exact arithmetic. Certified numbers exclude the modes that
# cannot hold it. The mean has no equation.
function _sg_modal_defect(st, source_scale, phi_scale)
    nearest = _boris_accuracy_mode()
    largest, bound = zero(Rational{BigInt}), 0.0
    for I in Iterators.drop(CartesianIndices(st.work.source), 1)
        if nearest
            a, b = _sg_mode_defects(_BoundedNumber(), st, I, source_scale, phi_scale)
            _bounded_at_most(a, bound) && _bounded_at_most(b, bound) && continue
        end
        defects = _sg_mode_defects(_ExactNumber(), st, I, source_scale, phi_scale)
        largest = max(largest, map(abs, defects)...)
        bound = max(0.0, prevfloat(_from_exact(Float64, largest)))
    end
    return largest
end

# A lower bound of the symbols of all modes but the mean.
function _sg_minimum_symbol(st)
    st.polarization === nothing || return st.polarization.minimum_eigenvalue
    modes = Iterators.drop(CartesianIndices(st.work.source), 1)
    return minimum(I -> sum(_sg_mode_operators(_ExactNumber(), st, I)), modes)
end

# The largest response e * |phi - mean(phi)| / Te of adiabatic electrons. Their density is linear
# in phi, so the smallest and the largest potential of each plane decide about it.
function _sg_response_amplitude(st::SlabGyrokineticPIC{T}) where {T}
    Q = _exact_rational
    ne0, density_factor = st._inventory.ne0, Q(st.alpha) / Q(st.e)
    response_factor = Q(st.e) / Q(st.Te)
    amplitude = zero(Rational{BigInt})
    for plane in eachslice(st.work.phi; dims = 1)
        mean_phi = _exact_float_sum(plane) / length(plane)
        for phi in extrema(plane)
            response = Q(phi) - mean_phi
            density = ne0 + density_factor * response
            materialized = _from_exact(T, density)
            density > 0 && isfinite(materialized) && materialized > 0 || throw(
                ArgumentError(
                    "linear adiabatic electron density must remain finite and strictly positive",
                ),
            )
            amplitude = max(amplitude, abs(response_factor * response))
        end
    end
    return amplitude
end

function _sg_source_norm(st, source_scale)
    spectrum = st.work.source
    magnitude = zero(source_scale)
    for i = 2:length(spectrum)
        z = spectrum[i]
        magnitude = max(magnitude, abs(real(z)), abs(imag(z)))
    end
    Q = _exact_rational
    return Q(magnitude) * Q(source_scale) / length(spectrum)
end

function _sg_solve_local_polarization!(st::SlabGyrokineticPIC{T}, source_scale) where {T}
    Q = _exact_rational
    data, w = st.polarization, st.work
    data === nothing &&
        throw(ArgumentError("gyrokinetic local field solve requires paired polarization"))
    n = length(w.rho)
    mean = _exact_float_sum(w.rho) / n
    for i in eachindex(w.rho)
        data.potential[i] = Q(w.rho[i]) - mean
    end
    magnitude = maximum(abs, data.potential) / data.scale
    power =
        iszero(magnitude) ? 0 :
        ndigits(numerator(magnitude); base = 2) - ndigits(denominator(magnitude); base = 2)
    # Keep the largest normalized RHS component in [1/2, 2) so CG's first
    # dot product cannot mistake a small nonzero physical source for zero.
    potential_scale = _em_power_of_two(power)
    source_scale_exact = data.scale * potential_scale
    for i in eachindex(data.rhs)
        data.rhs[i] = _from_exact(T, data.potential[i] / source_scale_exact)
    end
    # The constant projector in the candidate operator only fixes the gauge.
    # The physical residual below excludes it and uses the exact original RHS.
    tolerance =
        (Q(st.field_atol) + Q(st.field_rtol) * _sg_source_norm(st, source_scale)) /
        (2 * source_scale_exact)
    atol = _from_exact(T, tolerance)
    if !isfinite(atol)
        atol = floatmax(T)
    elseif Q(atol) > tolerance
        atol = prevfloat(atol)
    end
    operator = _SlabPolarizationOperator(data, st.g, Q(st.alpha))
    solver = data.solver
    solution = _conjugate_gradients!(solver, operator, data.rhs; atol)
    solver.solved || throw(
        ArgumentError("gyrokinetic local polarization solve failed: $(_solver_status(solver))"),
    )
    all(isfinite, solution) || throw(ArgumentError("gyrokinetic local potential is nonfinite"))
    center = _exact_float_sum(solution) / n
    for i in eachindex(w.phi)
        w.phi[i] = _from_exact(T, (Q(solution[i]) - center) * potential_scale)
    end
    return nothing
end

function _sg_field_receipt(st::SlabGyrokineticPIC{T}, source_scale, phi_scale) where {T}
    Q = _exact_rational
    g, w = st.g, st.work
    N = length(w.rho)
    source_norm = _sg_source_norm(st, source_scale)
    local_tensor = st.polarization !== nothing
    residual =
        local_tensor ? _sg_local_residual!(st) : _sg_modal_defect(st, source_scale, phi_scale) / N
    tolerance = Q(st.field_atol) + Q(st.field_rtol) * source_norm
    if residual > tolerance
        message =
            local_tensor ? "gyrokinetic potential failed its fresh original tensor residual" :
            "gyrokinetic potential failed its fresh modal field residual"
        throw(ArgumentError(message))
    end
    largest = maximum(z -> max(abs(real(z)), abs(imag(z))), w.phihat)
    gauge_tolerance = Q(st.field_rtol) * Q(largest) * Q(phi_scale) / N
    if !iszero(st.field_atol)
        gauge_tolerance += Q(st.field_atol) / _sg_minimum_symbol(st)
    end
    gauge =
        local_tensor ? abs(_exact_float_sum(w.phi)) / N :
        max(abs(Q(real(w.phihat[1]))), abs(Q(imag(w.phihat[1])))) * Q(phi_scale) / N
    gauge <= gauge_tolerance ||
        throw(ArgumentError("gyrokinetic potential failed its zero-mean gauge gate"))
    inventory = st._inventory
    amplitude = _sg_kinetic_electrons(st) ? zero(Rational{BigInt}) : _sg_response_amplitude(st)
    mean_real = Q(real(w.source[1])) * Q(source_scale) / N
    mean_imag = Q(imag(w.source[1])) * Q(source_scale) / N
    dc_defect = mean_real - inventory.charge / _sg_volume(g)
    charge_defect = _sg_cell_volume(g) * _exact_float_sum(w.rho) - inventory.charge
    values = map(
        x -> _from_exact(T, x),
        (
            residual,
            tolerance,
            source_norm,
            gauge,
            gauge_tolerance,
            mean_real,
            mean_imag,
            dc_defect,
            charge_defect,
            amplitude,
        ),
    )
    any(isnan, values) && throw(ArgumentError("invalid gyrokinetic field diagnostic"))
    return SlabGyrokineticFieldReport{T}(values..., all(isfinite, values))
end
function _sg_field_and_scale!(st::SlabGyrokineticPIC{T}) where {T}
    g, w = st.g, st.work
    source_scale = _sg_fft!(w.source, w.rho, g, st._gain)
    if st.polarization === nothing
        for I in CartesianIndices(g.cbuf)
            if all(==(1), Tuple(I))
                g.cbuf[I] = zero(Complex{T})
            else
                source, divisor = w.source[I], st._lambda[I]
                value = source / divisor
                # An active component lost before inverse rescaling cannot be
                # recovered by that scale. Reject this admitted-range boundary.
                all(part -> iszero(part(source)) || !iszero(part(value)), (real, imag)) ||
                    throw(ArgumentError("gyrokinetic modal division lost a nonzero component"))
                g.cbuf[I] = value
            end
        end
        all(isfinite, g.cbuf) || throw(ArgumentError("gyrokinetic modal potential is not finite"))
        g.iplan * g.cbuf
        SpectralOperators._store_fft_output!(w.phi, g.cbuf, source_scale)
    else
        _sg_solve_local_polarization!(st, source_scale)
    end
    all(isfinite, w.phi) || throw(ArgumentError("gyrokinetic potential is not representable"))
    phi_scale = _sg_fft!(w.phihat, w.phi, g, one(T))
    return _sg_field_receipt(st, source_scale, phi_scale), phi_scale
end
_sg_field!(st) = first(_sg_field_and_scale!(st))

function _sg_characteristic(st, ring, k, v, gx, gy, gz)
    q, m = st._qm[k]
    return (
        _gyro_scaled_ratio((-gy,), (st.B0,)),
        _gyro_scaled_ratio((gx,), (st.B0,)),
        v,
        _gyro_scaled_ratio((-q, gz), (m,)),
    )
end

function _sg_characteristic(
    st::SlabGyrokineticPIC{T},
    ring::_SlabGyroMirrorRing,
    k,
    v,
    gx,
    gy,
    gz,
) where {T}
    Q = _exact_rational
    q, m = map(Q, st._qm[k])
    velocity = Q(v)
    ax, ay, az = q * Q(gx), q * Q(gy), q * Q(gz) + Q(ring.mu) * ring.derivative_B
    bstar_y = m * velocity * ring.frame_turn * ring.bz / (q * ring.B)
    # B*/|B|=(bx,bstar_y,bz) and B_parallel*=|B| since b·curl(b)=0.
    # A=mu*grad(|B|)+q*grad(gyroaverage(phi)); use its same components in
    # both equations so the mirror/curvature terms have consistent signs.
    dX = (
        velocity * ring.bx - ring.bz * ay / (q * ring.B),
        velocity * bstar_y + (ring.bz * ax - ring.bx * az) / (q * ring.B),
        velocity * ring.bz + ring.bx * ay / (q * ring.B),
    )
    dv = -(ring.bx * ax + bstar_y * ay + ring.bz * az) / m
    return map(x -> _from_exact(T, x), (dX..., dv))
end

function _sg_mirror_force(field::_SlabGyroVectorField, q, mu, gx, gy, gz)
    Q = _exact_rational
    return (q * Q(gx), q * Q(gy), q * Q(gz) + mu * field.derivative_B)
end

function _sg_mirror_force(field::_SlabGyroSpatialField, q, mu, gx, gy, gz)
    gradients = map(_exact_rational, (gx, gy, gz))
    return map((electric, magnetic) -> q * electric + mu * magnetic, gradients, field.gradient_B)
end

function _sg_characteristic(
    st::SlabGyrokineticPIC{T},
    ring::_SlabGyroFullVectorRing,
    k,
    v,
    gx,
    gy,
    gz,
) where {T}
    Q = _exact_rational
    q, m = map(Q, st._qm[k])
    velocity = Q(v)
    force = _sg_mirror_force(ring.field, q, Q(ring.mu), gx, gy, gz)
    drift = _sg_vector_cross(ring.field.direction, force)
    Bstar, parallel = ring.Bstar, ring.parallel_Bstar
    dX = map((b, d) -> (velocity * b + d / q) / parallel, Bstar, drift)
    dv = -_sg_vector_dot(Bstar, force) / (m * parallel)
    return map(x -> _from_exact(T, x), (dX..., dv))
end

function _sg_rhs!(out, st::SlabGyrokineticPIC{T}, stage, radii, moments) where {T}
    _sg_deposit!(st, stage, radii, moments)
    _, scale = _sg_field_and_scale!(st)
    em = st.electromagnetic
    if em !== nothing
        _sg_em_solve!(em, st, map(pop -> pop.vpar, stage); skin = true)
        _sg_em_receipt!(st, stage; report = false)
    end
    magnitudes = _sg_magnitudes(st.work.phi)
    for (k, pset) in enumerate(st.owners), p in eachindex(pset.weight)
        rate = if em === nothing
            ring = _sg_deposited_ring(st, stage, k, p, radii)
            _, gx, gy, gz = _sg_gather(st, ring, magnitudes)
            _sg_characteristic(st, ring, k, stage[k].vpar[p], gx, gy, gz)
        else
            _sg_em_characteristic(st, k, p)
        end
        all(isfinite, rate) ||
            throw(ArgumentError("gyrocentre characteristic rate is not representable"))
        for d = 1:3
            out[k].X[d][p] = rate[d]
        end
        out[k].vpar[p] = rate[4]
    end
    return scale
end

function _sg_copy!(dest, source)
    for k in eachindex(dest)
        for d = 1:3
            copyto!(dest[k].X[d], source[k].X[d])
        end
        copyto!(dest[k].vpar, source[k].vpar)
    end
    return nothing
end
function _sg_affine!(dest, old, rates, op)
    for k in eachindex(dest), c = 1:4
        target = c == 4 ? dest[k].vpar : dest[k].X[c]
        initial = c == 4 ? old[k].vpar : old[k].X[c]
        vectors = map(r -> c == 4 ? r[k].vpar : r[k].X[c], rates)
        for p in eachindex(target)
            target[p] = op(initial[p], map(a -> a[p], vectors)...)
            isfinite(target[p]) || throw(ArgumentError("gyrocentre RK stage is not representable"))
        end
    end
    return nothing
end
function _sg_rk4_after_first!(st, h, radii, moments)
    w = st.work
    _sg_affine!(w.trial, w.old, (w.rates[1],), _RK4Affine(h, 2))
    _sg_rhs!(w.rates[2], st, w.trial, radii, moments)
    _sg_affine!(w.trial, w.old, (w.rates[2],), _RK4Affine(h, 2))
    _sg_rhs!(w.rates[3], st, w.trial, radii, moments)
    _sg_affine!(w.trial, w.old, (w.rates[3],), _RK4Affine(h, 1))
    _sg_rhs!(w.rates[4], st, w.trial, radii, moments)
    _sg_affine!(w.endpoint, w.old, w.rates, _RK4Affine(h, 6))
    _sg_wrap!(w.endpoint, st.g)
    _sg_deposit!(st, w.endpoint, radii, moments)
    return _sg_field_and_scale!(st)
end

function _sg_wrap!(stage, g)
    for pop in stage, d = 1:3, p in eachindex(pop.vpar)
        x = pop.X[d][p]
        isfinite(x) || throw(ArgumentError("gyrocentre endpoint must be finite before wrapping"))
        pop.X[d][p] = _periodic_coordinate(x, zero(x), g.L[d], g.L[d])
    end
    return nothing
end
function _sg_publish!(
    st,
    stage,
    rho,
    phi,
    time,
    step,
    h,
    report;
    em_report = nothing,
    em_energy = nothing,
    em_free = nothing,
    collision_candidate = nothing,
    weight_candidate = nothing,
)
    em = st.electromagnetic
    if em !== nothing
        em_report isa _SlabEMReport && em_energy isa _SlabEMEnergy ||
            error("electromagnetic slab publication requires an admitted Ampère receipt")
        (
            em.free === nothing ? em_free === nothing :
            em_free isa _SlabFreeHistory{eltype(st.phi)}
        ) || error("electromagnetic slab publication differs from its free-energy policy")
    end
    if collision_candidate !== nothing
        collision, receipt = collision_candidate
        if collision isa _SlabPairRelaxation
            opening = collision.opening
            if opening isa _SlabEMPairInputs
                _sg_em_pair_publish_opening!(
                    opening,
                    map(p -> p.X, st.work.old),
                    st._mu,
                    collision.rng,
                )
            elseif opening isa _SlabEMParallelPairInputs
                _sg_em_parallel_publish_opening!(
                    opening,
                    map(p -> p.vpar, st.work.old),
                    collision.rng,
                )
            end
        end
        _sg_publish_collision!(st, collision, collision.trial_rng, receipt)
    end
    if em !== nothing
        copyto!(em.apar, em.trial_apar)
        for k in eachindex(stage)
            copyto!(em.canonical[k], stage[k].vpar)
        end
        em.report[] = em_report
        em.energy[] = em_energy
        em.free === nothing || (em.free.history[] = em_free)
    end
    st.weight_bath === nothing || _sg_publish_weight_bath!(st, weight_candidate, step)
    for k in eachindex(st.owners)
        for d = 1:3, p in eachindex(st.owners[k].vpar)
            @inbounds st.owners[k].X[d][p] = stage[k].X[d][p]
        end
        for p in eachindex(st.owners[k].vpar)
            @inbounds st.owners[k].vpar[p] = em === nothing ? stage[k].vpar[p] : em.mechanical[k][p]
        end
    end
    for I in eachindex(st.rho_gc)
        @inbounds st.rho_gc[I] = rho[I]
        @inbounds st.phi[I] = phi[I]
    end
    st.initialized = true
    st.time, st.step, st.last_dt, st.last_report = time, step, h, report
    a = st._accepted
    _sg_copy!(a.motion, st.owners)
    copyto!(a.rho, rho)
    copyto!(a.phi, phi)
    a.clock, a.report = (time, step, h), report
    magnetic = a.electromagnetic
    if em !== nothing && magnetic !== nothing
        copyto!(magnetic.apar, em.apar)
        foreach(copyto!, magnetic.canonical, em.canonical)
        a.ampere, a.energy = em_report, em_energy
    end
    return st
end
# Two-point distribution on the deflection complement. Its first two
# Legendre moments are the Lorentz semigroup moments in exact-real arithmetic.
function _sg_pitch_law(::Type{T}, rate, h) where {T}
    s = _exact_rational(rate) * _exact_rational(h) / 2
    0 < s <= 1 || throw(ArgumentError("pitch diffusion requires 0 < rate*dt/2 <= 1"))
    stored = _from_exact(T, s)
    delta = _exact_rational(-expm1(-stored))
    delta > 0 || throw(ArgumentError("pitch diffusion interval is not representable"))
    span = 3 - delta
    loss = 2delta * span / 3
    return (loss = loss, probability = 3 / (2span))
end

function _sg_pitch_row(::Type{T}, v, mu, mass, B, loss, cosine) where {T}
    Q = _exact_rational
    v0, mu0 = Q(v), Q(mu)
    mu_scale = 2Q(B) / Q(mass)
    vperp2 = mu_scale * mu0
    speed2 = v0^2 + vperp2
    transverse2 = loss * (2 - loss) * vperp2
    transverse =
        iszero(transverse2) ? zero(speed2) :
        _scaled_positive_rational_root(T, transverse2, RoundDown)
    target = (1 - loss) * v0 + transverse * Q(cosine)
    next_v = _from_exact(T, target)
    isfinite(next_v) ||
        throw(ArgumentError("scattered gyrocentre parallel velocity is not representable"))
    # The truncated transverse root leaves the exact target inside the original
    # sphere. If nearest rounding crosses the surface, its inward neighbor is
    # the adjacent representable value inside, without changing the sampled law.
    next_v2 = Q(next_v)^2
    if next_v2 > speed2
        next_v = copysign(prevfloat(abs(next_v)), next_v)
        next_v2 = Q(next_v)^2
    end
    mu_exact = (speed2 - next_v2) / mu_scale
    mu_exact >= 0 || throw(ArgumentError("pitch diffusion exceeded the original speed"))
    next_mu = _from_exact(T, mu_exact)
    isfinite(next_mu) && (iszero(mu_exact) || !iszero(next_mu)) ||
        throw(ArgumentError("scattered gyrocentre magnetic moment is not representable"))
    return next_v, next_mu
end

_sg_collision_law(::Type{T}, work::_SlabPitchDiffusion, h) where {T} =
    _sg_pitch_law(T, work.rate, h)

function _sg_stage_collision!(
    st::SlabGyrokineticPIC{T},
    stage,
    work::_SlabPitchDiffusion,
    law,
) where {T}
    Q = _exact_rational
    count = 0
    radius_changed = false
    energy = impulse = zero(_SlabPitchQ)
    reference_B = Q(st.B0)
    mirror = st.mirror
    for (k, ps) in enumerate(st.owners), p in eachindex(ps.weight)
        v, mu = stage[k].vpar[p], work.mu[k][p]
        iszero(v) && iszero(mu) && continue
        Q(rand(work.trial_rng, T)) < law.probability || continue
        cosine = cospi(T(2) * rand(work.trial_rng, T))
        abs(cosine) <= 1 || throw(ArgumentError("pitch diffusion azimuth is not valid"))
        field = if mirror === nothing
            nothing
        else
            position = ntuple(d -> stage[k].X[d][p], 3)
            _sg_mirror_at(mirror, position, st.g, st.B0)
        end
        B = field === nothing ? reference_B : field.B
        next_v, next_mu = _sg_pitch_row(T, v, mu, ps.m, B, law.loss, cosine)
        if field isa _SlabGyroFullVectorField
            factor = Q(ps.m) / Q(ps.q)
            _sg_parallel_Bstar(field, factor * Q(v))
            _sg_parallel_Bstar(field, factor * Q(next_v))
        end
        radius = _sg_radius(T, ps.q, ps.m, st.B0, next_mu)
        # The stored reference radius can round the same way for two moments
        # even when the actual fixed-position mirror rings differ.
        if B == reference_B
            radius_changed |= !isequal(radius, work.radius[k][p])
        elseif !radius_changed
            old_local = _sg_radius(T, ps.q, ps.m, B, mu)
            new_local = _sg_radius(T, ps.q, ps.m, B, next_mu)
            radius_changed = !isequal(old_local, new_local)
        end
        weight = Q(ps.weight[p])
        mass = Q(ps.m) * weight
        energy += mass * (Q(next_v)^2 - Q(v)^2) / 2 + weight * B * (Q(next_mu) - Q(mu))
        impulse += mass * (Q(next_v) - Q(v))
        stage[k].vpar[p] = next_v
        work.mu[k][p] = next_mu
        work.radius[k][p] = radius
        count = Base.checked_add(count, 1)
    end
    return (; count, energy, impulse, transfer = zero(_SlabPitchQ), radius_changed)
end

_sg_collision_receipt(::_SlabPitchDiffusion, first, second, field_change) = _SlabPitchReport(
    (first.count, second.count),
    first.energy + second.energy,
    field_change,
    first.impulse + second.impulse,
)

# Called only after marker, phase, field, history and RNG validation. Fixed
# vector lengths and Xoshiro-to-Xoshiro copies leave no preparation here.
function _sg_publish_collision!(st, collision, rng, report)
    if !_sg_parallel_em_pairs(st.pair)
        for k in eachindex(st.owners)
            copyto!(st.owners[k].mu, collision.mu[k])
            copyto!(st._mu[k], collision.mu[k])
            copyto!(st._radius[k], collision.radius[k])
        end
    end
    copy!(collision.rng, rng)
    collision.report[] = report
    return nothing
end

function _sg_activate_collision!(st, collision)
    copy!(collision.trial_rng, collision.rng)
    for k in eachindex(st.owners)
        copyto!(collision.mu[k], st._mu[k])
        copyto!(collision.radius[k], st._radius[k])
    end
    return nothing
end

# Use the same field quadratic in the main energy diagnostic and collision
# work receipt. FFT coefficients are already available after field admission.
function _sg_field_energy(st, scale, potential = st.work.phi)
    Q = _exact_rational
    data = st.polarization
    if data !== nothing
        _sg_load_local_potential!(data, potential)
        _sg_apply_local_polarization!(data, st.g)
        volume = _sg_cell_volume(st.g) / 2
        Upol = volume * sum(i -> data.potential[i] * data.action[i], eachindex(data.action))
        _sg_add_field_response!(data, Q(st.alpha), st.g)
        total = volume * sum(i -> data.potential[i] * data.action[i], eachindex(data.action))
        return Upol, total - Upol
    end
    Upol = Uresponse = zero(_SlabPitchQ)
    factor = _sg_cell_volume(st.g) * Q(scale)^2 / (2length(st.phi))
    for I in CartesianIndices(st.work.phihat)
        z = st.work.phihat[I]
        square = Q(real(z))^2 + Q(imag(z))^2
        pol, response = _sg_mode_operators(_ExactNumber(), st, I)
        Upol += pol * square
        Uresponse += response * square
    end
    return Upol * factor, Uresponse * factor
end

function init!(st::SlabGyrokineticPIC{T}, populations::AbstractVector = st.owners) where {T}
    _sg_acquire(st)
    try
        _sg_bind(st, populations)
        _sg_copy!(st.work.endpoint, populations)
        _sg_wrap!(st.work.endpoint, st.g)
        _sg_deposit!(st, st.work.endpoint)
        report = _sg_field!(st)
        em = st.electromagnetic
        em_report = em === nothing ? nothing : _sg_em_init!(em, st, st.work.endpoint)
        em_energy =
            em_report === nothing ? nothing : _sg_em_energy_history(st, em_report, true, st._mu)
        em_free =
            em === nothing || em.free === nothing ? nothing :
            _sg_free_initial(st, st.work.endpoint, em_report, em_energy)
        collision = _sg_collision(st)
        collision === nothing || (collision.report[] = _sg_zero_collision_report(collision))
        return _sg_publish!(
            st,
            st.work.endpoint,
            st.work.rho,
            st.work.phi,
            zero(T),
            0,
            zero(T),
            report;
            em_report,
            em_energy,
            em_free,
        )
    finally
        _sg_release(st)
    end
end
function step!(st::SlabGyrokineticPIC{T}, populations::AbstractVector, dt::Real) where {T}
    _sg_acquire(st)
    try
        _sg_bind(st, populations)
        _sg_boundary(st)
        h = _require_finite_real("gyrokinetic dt", dt, T)
        h >= 0 && (iszero(dt) || !iszero(h)) || throw(
            ArgumentError(
                "gyrokinetic dt must be nonnegative and nonzero inputs must survive conversion",
            ),
        )
        if iszero(h)
            _sg_check_parallel_field(st)
            return st
        end
        time, count = _validated_step_clock(st.time, st.step, h)
        w, collision = st.work, _sg_collision(st)
        pair = st.pair
        parallel_pairs = _sg_parallel_em_pairs(pair)
        coupled_parallel = _sg_coupled_em_pairs(pair)
        weighted_parallel = parallel_pairs && pair !== nothing && pair.weighted
        _sg_copy!(w.old, populations)
        em = st.electromagnetic
        free = em === nothing ? nothing : em.free
        free_opening = free === nothing ? nothing : _sg_free_opening(st)
        free_electrostatic = free === nothing ? nothing : _sg_field_energy(st, one(T), st.phi)
        free_velocity = free === nothing ? nothing : map(p -> p.vpar, populations)
        free_before =
            free === nothing ? nothing :
            _sg_free_phase(
                st,
                populations,
                free_velocity,
                st._mu,
                free_electrostatic,
                em.report[].magnetic_energy,
            )
        free === nothing ||
            free_before == free.history[].latest.after ||
            throw(
                ArgumentError(
                    "gyrokinetic free-energy opening phase differs from its accepted endpoint",
                ),
            )
        if em !== nothing
            for k in eachindex(w.old)
                copyto!(w.old[k].vpar, em.canonical[k])
            end
        end
        radii, moments, opening = if collision === nothing || parallel_pairs
            (st._radius, st._mu, nothing)
        else
            law = _sg_collision_law(T, collision, h)
            _sg_activate_collision!(st, collision)
            first = _sg_stage_collision!(st, w.old, collision, law)
            before = if first.radius_changed
                initial_scale =
                    st.polarization === nothing ? _sg_fft!(w.phihat, st.phi, st.g, one(T)) : one(T)
                sum(_sg_field_energy(st, initial_scale, st.phi))
            else
                zero(_SlabPitchQ)
            end
            (collision.radius, collision.mu, (; collision, law, first, before))
        end
        free_opened = if free === nothing || opening === nothing
            free_before
        else
            _sg_free_phase(
                st,
                populations,
                free_velocity,
                moments,
                free_electrostatic,
                em.report[].magnetic_energy,
            )
        end
        first_scale = _sg_rhs!(w.rates[1], st, w.old, radii, moments)
        first_interval = if opening === nothing
            nothing
        else
            work =
                opening.first.radius_changed ?
                sum(_sg_field_energy(st, first_scale)) - opening.before : zero(_SlabPitchQ)
            (collision = opening.collision, law = opening.law, event = opening.first, work = work)
        end
        report, endpoint_scale = _sg_rk4_after_first!(st, h, radii, moments)
        free_parallel =
            free !== nothing && parallel_pairs ? _sg_free_parallel_phase!(st, w.endpoint, moments) :
            nothing
        free_preclose_moments =
            free === nothing || opening === nothing ? nothing : map(copy, moments)
        free_collision_work = nothing
        collision_receipt = if parallel_pairs
            active = pair
            active isa _SlabPairRelaxation ||
                throw(ArgumentError("fixed-ring parallel exchange lacks its pair workspace"))
            copy!(active.trial_rng, active.rng)
            for k in eachindex(w.old)
                copyto!(w.old[k].vpar, w.endpoint[k].vpar)
            end
            em_phase = em::_SlabGyroEM{T}
            receipt = if coupled_parallel
                initial = free_parallel === nothing ? nothing : free_parallel.ampere
                _sg_em_coupled_ring_step!(st, w.endpoint, active, h; initial)
            else
                probability = _sg_collision_law(T, active, h)
                weighted_parallel &&
                    free_parallel === nothing &&
                    _sg_em_parallel_pair_opening!(em_phase, st, w.endpoint)
                _sg_parallel_ring_pairs!(
                    em_phase,
                    st.owners,
                    st._mu,
                    w.endpoint,
                    active,
                    probability,
                )
            end
            _validate_collisional_rng(active.trial_rng)
            receipt
        elseif first_interval === nothing
            nothing
        else
            active = first_interval.collision
            second = _sg_stage_collision!(st, w.endpoint, active, first_interval.law)
            free === nothing ||
                (free_collision_work = (first_interval.event.energy, second.energy))
            # At fixed X the represented radius determines the deposit.
            # Reuse the admitted field whenever every ring remains unchanged.
            closing_work = if second.radius_changed
                before = sum(_sg_field_energy(st, endpoint_scale))
                _sg_deposit!(st, w.endpoint, radii, moments)
                report, scale = _sg_field_and_scale!(st)
                sum(_sg_field_energy(st, scale)) - before
            else
                zero(_SlabPitchQ)
            end
            receipt = _sg_collision_receipt(
                active,
                first_interval.event,
                second,
                first_interval.work + closing_work,
            )
            _validate_collisional_rng(active.trial_rng)
            receipt
        end
        em_report = if em === nothing
            nothing
        else
            (weighted_parallel || coupled_parallel || free_parallel !== nothing) ||
                _sg_em_solve!(em, st, map(pop -> pop.vpar, w.endpoint); skin = true)
            _sg_em_receipt!(st, w.endpoint)
        end
        em_energy =
            em_report === nothing ? nothing : _sg_em_energy_history(st, em_report, false, moments)
        em_free = if free === nothing
            nothing
        else
            _sg_free_complete(
                st,
                free_opening,
                free_before,
                free_opened,
                free_preclose_moments,
                w.endpoint,
                moments,
                em_report,
                em_energy,
                collision_receipt,
                free_collision_work;
                parallel_before = free_parallel === nothing ? nothing : free_parallel.phase,
            )
        end
        collision_candidate = collision === nothing ? nothing : (collision, collision_receipt)
        weight_candidate = nothing
        if st.weight_bath !== nothing
            report, weight_candidate = _sg_finish_weight_bath!(st, w.endpoint, h, report)
        end
        return _sg_publish!(
            st,
            w.endpoint,
            w.rho,
            w.phi,
            time,
            count,
            h,
            report;
            em_report,
            em_energy,
            em_free,
            collision_candidate,
            weight_candidate,
        )
    finally
        _sg_release(st)
    end
end

function _sg_vector_kperp_squared(corners, direction)
    kx, ky, kz = corners
    # The squared projection is convex in k and even under whole-vector
    # reversal. Four corners suffice for the rectangular full-k envelope.
    return maximum(
        sum(abs2, _sg_vector_cross((sx * kx, sy * ky, kz), direction)) for sx in (-1, 1),
        sy in (-1, 1)
    )
end

"""Synchronous physical reservoirs and field receipt; no finite-step conservation theorem."""
function slab_gyrokinetic_diagnostics(st::SlabGyrokineticPIC{T}, populations = st.owners) where {T}
    _sg_acquire(st)
    try
        _sg_bind(st, populations)
        _sg_boundary(st)
        Q = _exact_rational
        Kpar = Kmu = momentum = zero(Rational{BigInt})
        number = Rational{BigInt}[]
        charge = Rational{BigInt}[]
        mirror = st.mirror
        radius = zero(T)
        coverage_squared = zero(Rational{BigInt})
        parallel_min = nothing
        corners =
            mirror === nothing ? nothing : map(axis -> maximum(x -> abs(Q(x)), axis), st.g.kfull)
        for p in st.owners
            n = _exact_float_sum(p.weight)
            push!(number, n)
            push!(charge, Q(p.q) * n)
            for i in eachindex(p.weight)
                Kpar += Q(p.weight[i]) * Q(p.m) * Q(p.vpar[i])^2 / 2
                if mirror === nothing
                    Kmu += Q(p.weight[i]) * Q(p.mu[i]) * Q(st.B0)
                else
                    X = ntuple(d -> p.X[d][i], 3)
                    field = _sg_mirror_at(mirror, X, st.g, st.B0)
                    Kmu += Q(p.weight[i]) * Q(p.mu[i]) * field.B
                    local_radius = _sg_radius(T, p.q, p.m, field.B, p.mu[i])
                    radius = max(radius, local_radius)
                    kperp_squared = if field isa _SlabGyroFullVectorField
                        coefficient = Q(p.m) * Q(p.vpar[i]) / Q(p.q)
                        parallel = _sg_parallel_Bstar(field, coefficient)
                        parallel_min = if parallel_min === nothing
                            parallel
                        else
                            min(parallel_min, parallel)
                        end
                        _sg_vector_kperp_squared(corners, field.direction)
                    else
                        kx, ky, kz = corners
                        ky^2 + (abs(field.bz) * kx + abs(field.bx) * kz)^2
                    end
                    coverage_squared = max(coverage_squared, Q(local_radius)^2 * kperp_squared)
                end
                momentum += Q(p.weight[i]) * Q(p.m) * Q(p.vpar[i])
            end
        end
        local_tensor = st.polarization !== nothing
        kinetic = _sg_kinetic_electrons(st)
        scale = local_tensor ? one(T) : _sg_fft!(st.work.phihat, st.phi, st.g, one(T))
        Upol, Uresponse = _sg_field_energy(st, scale, st.phi)
        background =
            (local_tensor || kinetic) ? _exact_float_sum(st.rho_gc) / length(st.rho_gc) :
            zero(_SlabPolarizationQ)
        pairing =
            _sg_cell_volume(st.g) * sum(
                ((Q(a) - background) * Q(b) for (a, b) in zip(st.rho_gc, st.phi));
                init = zero(Rational{BigInt}),
            ) / 2
        em = st.electromagnetic
        ampere = em === nothing ? nothing : _sg_em_replay!(st, populations, em.apar, em.canonical)
        ampere === nothing ||
            isequal(ampere, em.report[]) ||
            throw(
                ArgumentError(
                    "gyrokinetic electromagnetic endpoint differs from its Ampère receipt",
                ),
            )
        magnetic = ampere === nothing ? zero(Kpar) : ampere.magnetic_energy
        total = Kpar + Kmu + Upol + Uresponse + magnetic
        if mirror === nothing
            radius = maximum((r for rs in st._radius for r in rs); init = zero(T))
            k2 =
                maximum(_exact_rational(x)^2 for x in st.g.kfull[1]) +
                maximum(_exact_rational(y)^2 for y in st.g.kfull[2])
            coverage_squared = Q(radius)^2 * k2
        end
        coverage = _sqrt_from_exact(T, coverage_squared)
        reservoirs = map(
            x -> _from_exact(T, x),
            (Kpar, Kmu, Upol, Uresponse, total, Upol + Uresponse - pairing),
        )
        displayed_momentum = _from_exact(T, momentum)
        resolved =
            all(isfinite, (reservoirs..., displayed_momentum, radius, coverage)) &&
            st.last_report.range_resolved
        diagnostics = (
            time = st.time,
            step = st.step,
            last_dt = st.last_dt,
            phase = :synchronous_integer,
            velocity_time_offset = zero(T),
            number = number,
            charge = charge,
            electron_background_charge = -sum(charge),
            parallel_momentum = displayed_momentum,
            energy = (
                parallel = reservoirs[1],
                magnetic_moment = reservoirs[2],
                polarization = reservoirs[3],
                electron_response_free_energy = kinetic ? zero(T) : reservoirs[4],
                total = reservoirs[5],
                field_pairing_defect = reservoirs[6],
                range_resolved = all(isfinite, reservoirs),
            ),
            max_radius = radius,
            max_resolved_kperp_radius = coverage,
            last_field = st.last_report,
            range_resolved = resolved,
        )
        if kinetic
            diagnostics = merge(
                diagnostics,
                (
                    electron_policy = :kinetic_full_f,
                    energy = merge(diagnostics.energy, (vacuum_electric = reservoirs[4],)),
                ),
            )
        end
        if st.flr !== nothing
            diagnostics = merge(
                diagnostics,
                (
                    polarization_policy = :maxwellian_flr,
                    polarization_temperatures = st.flr.temperatures,
                ),
            )
        end
        if em !== nothing
            current_energy = em.energy[]::_SlabEMEnergy
            current_energy.after == total || throw(
                ArgumentError(
                    "gyrokinetic electromagnetic endpoint energy differs from its receipt",
                ),
            )
            diagnostics = merge(
                diagnostics,
                (
                    electromagnetic_policy = :constant_guide_canonical_apar,
                    last_ampere = deepcopy(em.report[]),
                    energy = merge(
                        diagnostics.energy,
                        (
                            magnetic = _from_exact(T, magnetic),
                            last_total_change = current_energy.after - current_energy.before,
                            cumulative_total_change = current_energy.after - current_energy.initial,
                        ),
                    ),
                ),
            )
            if em.free !== nothing
                current = _sg_free_phase(
                    st,
                    populations,
                    em.mechanical,
                    st._mu,
                    (Upol, Uresponse),
                    magnetic,
                )
                current == em.free.history[].latest.after || throw(
                    ArgumentError("gyrokinetic free energy differs from the accepted endpoint"),
                )
                budget = _sg_free_diagnostics(em.free; parallel = _sg_parallel_em_pairs(st.pair))
                diagnostics = merge(diagnostics, (free_energy = budget,))
            end
        end
        pair = st.pair
        if em !== nothing && em.zero_larmor
            diagnostics = merge(diagnostics, (electromagnetic_gyroaverage = :zero_larmor,))
        end
        if _sg_coupled_em_pairs(pair)
            energy = em.energy[]::_SlabEMEnergy
            receipt = _sg_ring_work_report(pair.report[])
            work = receipt.kinetic_energy_change + receipt.field_energy_change
            diagnostics = merge(
                diagnostics,
                (
                    energy = merge(
                        diagnostics.energy,
                        (
                            last_parallel_collision_kinetic_work = receipt.kinetic_energy_change,
                            last_parallel_collision_magnetic_work = receipt.field_energy_change,
                            last_parallel_collision_residual = work,
                            last_mover_energy_change = energy.after - energy.before - work,
                        ),
                    ),
                ),
            )
        elseif em !== nothing &&
               pair !== nothing &&
               (em.zero_larmor || pair.report[] isa _SlabWeightedParallelPairReport)
            energy = em.energy[]::_SlabEMEnergy
            collision_rounding = pair.report[].kinetic_rounding
            source =
                em.zero_larmor ? (; last_perpendicular_collision_rounding = collision_rounding) :
                (; last_parallel_collision_rounding = collision_rounding)
            diagnostics = merge(
                diagnostics,
                (
                    energy = merge(
                        diagnostics.energy,
                        (;
                            source...,
                            last_mover_energy_change = energy.after - energy.before -
                                                       collision_rounding,
                        ),
                    ),
                ),
            )
        end
        if local_tensor
            diagnostics = merge(diagnostics, (polarization_policy = :local_perpendicular,))
        end
        if mirror isa _SlabGyroFullVectorMirror
            geometry = if mirror isa _SlabGyroSpatialMirror
                :transversely_sheared_periodic_mirror
            else
                :full_vector_periodic_mirror
            end
            diagnostics = merge(
                diagnostics,
                (
                    magnetic_geometry = geometry,
                    mirror_amplitude = mirror.amplitude,
                    mirror_y_amplitude = mirror.y_amplitude,
                    minimum_parallel_Bstar = parallel_min,
                ),
            )
        elseif mirror !== nothing
            diagnostics = merge(
                diagnostics,
                (magnetic_geometry = :planar_periodic_mirror, mirror_amplitude = mirror.amplitude),
            )
        end
        if _sg_custom_mirror(mirror)
            diagnostics = merge(diagnostics, _sg_mirror_harmonic_configuration(mirror))
        end
        if mirror isa _SlabGyroSpatialMirror
            diagnostics = merge(diagnostics, (mirror_x_shear = deepcopy(mirror.shear),))
        end
        if st.weight_bath !== nothing
            bath = st.weight_bath
            return merge(
                diagnostics,
                (
                    weight_bath = (
                        last_transfer = deepcopy(bath.last),
                        total_transfer = _sg_add_weight_transfer(bath.prior, bath.last),
                    ),
                ),
            )
        end
        if st.pair !== nothing
            if !isempty(st.pair.channels)
                diagnostics = merge(diagnostics, (pair_collision_channels = st.pair.channels,))
            end
            return merge(diagnostics, (last_pair_collision = deepcopy(st.pair.report[]),))
        elseif st.pitch !== nothing
            return merge(diagnostics, (last_pitch_collision = st.pitch.report[],))
        end
        return diagnostics
    finally
        _sg_release(st)
    end
end
