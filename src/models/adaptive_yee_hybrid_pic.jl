const _AYHYMControls = @NamedTuple{
    edge_atol::_CompositeQ,
    face_atol::_CompositeQ,
    position_atol::_CompositeQ,
    velocity_atol::_CompositeQ,
    max_iterations::Int,
    max_orbit_iterations::Int,
}

const _AYHYMLocalControls = NamedTuple{
    (fieldnames(_AYHYMControls)..., :ion_substeps),
    Tuple{fieldtypes(_AYHYMControls)...,Int},
}

const _AYHYMPath =
    @NamedTuple{start::_AdaptiveYeePoint, finish::_AdaptiveYeePoint, charge::_CompositeQ}

const _AYHYMCurrent = @NamedTuple{
    charge_before::Vector{_CompositeQ},
    charge_after::Vector{_CompositeQ},
    impulse::Vector{_CompositeQ},
}

const _AYHYMPrevious{T} =
    @NamedTuple{magnetic::Vector{_CompositeQ}, ions::Vector{_AdaptiveYeeHybridIon{T}}}

const _AYHYMDensity =
    @NamedTuple{ion_charge_density::Vector{_CompositeQ}, live_leaf_charge::Vector{_CompositeQ}}

const _AYHYMOhmic = @NamedTuple{electric::Vector{_CompositeQ}, joule_work::_CompositeQ}
const _AYHYMElectronHeat = NamedTuple{
    (:energy, :deposited, :previous),
    <:Tuple{Vector{_CompositeQ},Vector{_CompositeQ},Union{Nothing,Vector{_CompositeQ}}},
}

struct _AYHYMExternalHeating
    power_density::Union{_CompositeQ,Array{_CompositeQ,3}}
    per_step::Vector{_CompositeQ}
    total_per_step::_CompositeQ
    envelope::Union{Nothing,_AntennaLinearEnvelope{_CompositeQ}}
    bound_density::Union{_CompositeQ,Array{_CompositeQ,3}}
    bound_step::Vector{_CompositeQ}
end

struct _AYHYMExternalHeatSchedule
    sources::Vector{_AYHYMExternalHeating}
    bound::Vector{_AYHYMExternalHeating}

    _AYHYMExternalHeatSchedule(sources::Vector{_AYHYMExternalHeating}) = new(sources, copy(sources))
end

const _AYHYMExternalHeat = Union{_AYHYMExternalHeating,_AYHYMExternalHeatSchedule}

const _AYHYMHeatLink = @NamedTuple{left::Int, right::Int, exchange::_CompositeQ}
const _AYHYMSpitzerHeatLink = @NamedTuple{
    left::Int,
    right::Int,
    scale::_CompositeQ,
    left_fraction::_CompositeQ,
    right_fraction::_CompositeQ,
}
const _AYHYMHeatDiffusivityInput = Union{_AycScalar,NTuple{3,_AycScalar}}
const _AYHYMHeatAddress = Tuple{Int,NTuple{3,Int}}
const _AYHYMHeatDiagonal = NTuple{3,_CompositeQ}

struct _AYHYMHeatRegions
    coefficients::Dict{_AYHYMHeatAddress,_AYHYMHeatDiagonal}

    function _AYHYMHeatRegions(coefficients::Dict{_AYHYMHeatAddress,_AYHYMHeatDiagonal})
        return new(coefficients)
    end
end

struct _AYHYMHeatSpitzer{T<:Union{Float32,Float64}}
    reference_temperature::_CompositeQ
    reference_diffusivity::_CompositeQ
    maximum_diffusivity::_CompositeQ
    interpolate_face_temperature::Bool

    function _AYHYMHeatSpitzer{T}(
        reference_temperature::_CompositeQ,
        reference_diffusivity::_CompositeQ,
        maximum_diffusivity::_CompositeQ,
        interpolate_face_temperature::Bool,
    ) where {T}
        return new{T}(
            reference_temperature,
            reference_diffusivity,
            maximum_diffusivity,
            interpolate_face_temperature,
        )
    end
end

struct _AYHYMHeatTensor
    tensor::NTuple{3,_AYHYMHeatDiagonal}
    displacement::_CompositeQ
end

const _AYHYMParallelDiffusivity = Union{_CompositeQ,_AYHYMHeatSpitzer}
const _AYHYM_SPITZER_COEFFICIENT_KEYS =
    (:reference_temperature, :reference_diffusivity, :maximum_diffusivity)

struct _AYHYMAlignedHeatLaw{K<:_AYHYMParallelDiffusivity}
    parallel_diffusivity::K
    displacement::_CompositeQ

    function _AYHYMAlignedHeatLaw(
        parallel_diffusivity::K,
        displacement::_CompositeQ,
    ) where {K<:_AYHYMParallelDiffusivity}
        return new{K}(parallel_diffusivity, displacement)
    end
end

const _AYHYMFaceHeatDiffusivity = Union{_CompositeQ,_AYHYMHeatDiagonal,_AYHYMHeatRegions}
const _AYHYMFixedHeatDiffusivity = Union{_AYHYMFaceHeatDiffusivity,_AYHYMHeatTensor}

struct _AYHYMLimitedHeatLaw
    coefficient::_AYHYMHeatDiagonal
end

const _AYHYMHeatDiffusivity =
    Union{_AYHYMFaceHeatDiffusivity,_AYHYMHeatSpitzer,_AYHYMLimitedHeatLaw}
const _AYHYMHeatTile = @NamedTuple{coarse::Int, opposite::Int}

struct _AYHYMLimitedHeatStencil
    diffusivity::_AYHYMLimitedHeatLaw
    links::Vector{_AYHYMHeatLink}
    tiles::Vector{_AYHYMHeatTile}

    _AYHYMLimitedHeatStencil(law::_AYHYMLimitedHeatLaw) =
        new(law, _AYHYMHeatLink[], _AYHYMHeatTile[])
end

struct _AYHYMFixedHeatStencil{D<:_AYHYMFixedHeatDiffusivity}
    diffusivity::D
    links::Vector{_AYHYMHeatLink}

    function _AYHYMFixedHeatStencil(
        diffusivity::D,
        links::Vector{_AYHYMHeatLink},
    ) where {D<:_AYHYMFixedHeatDiffusivity}
        return new{D}(diffusivity, links)
    end
end

struct _AYHYMSpitzerHeatStencil{T<:Union{Float32,Float64}}
    diffusivity::_AYHYMHeatSpitzer{T}
    links::Vector{_AYHYMSpitzerHeatLink}

    function _AYHYMSpitzerHeatStencil(
        diffusivity::_AYHYMHeatSpitzer{T},
        links::Vector{_AYHYMSpitzerHeatLink},
    ) where {T}
        return new{T}(diffusivity, links)
    end
end

struct _AYHYMAlignedHeatStencil{L<:_AYHYMAlignedHeatLaw}
    diffusivity::L
    periods::_AYHYMHeatDiagonal
    maximum_exchange_per_volume::_CompositeQ
    limit_per_volume::Union{Nothing,_CompositeQ}

    function _AYHYMAlignedHeatStencil(
        diffusivity::L,
        periods::_AYHYMHeatDiagonal,
        maximum_exchange_per_volume::_CompositeQ,
        limit_per_volume::Union{Nothing,_CompositeQ},
    ) where {L<:_AYHYMAlignedHeatLaw}
        return new{L}(diffusivity, periods, maximum_exchange_per_volume, limit_per_volume)
    end
end

const _AYHYMHeatStencil = Union{
    _AYHYMFixedHeatStencil,
    _AYHYMSpitzerHeatStencil,
    _AYHYMAlignedHeatStencil,
    _AYHYMLimitedHeatStencil,
}

const _AYHYMHeatSubstepPolicy = @NamedTuple{base::Int, per_level::Bool}

# Leaf i takes counts[i] equal substeps of the fixed interval, and each face
# link uses the finer count of its two leaves. Every count divides `ticks`,
# the finest count. The groups list leaves and links by count in ascending
# order, so each tick visits only the groups that act at that tick.
struct _AYHYMHeatSubsteps
    policy::_AYHYMHeatSubstepPolicy
    counts::Vector{Int}
    ticks::Int
    link_counts::Vector{Int}
    leaf_groups::Vector{Pair{Int,Vector{Int}}}
    link_groups::Vector{Pair{Int,Vector{Int}}}
    # Typed constructor only: `_ayhym_heat_substeps` builds every field exactly.
    _AYHYMHeatSubsteps(
        policy::_AYHYMHeatSubstepPolicy,
        counts::Vector{Int},
        ticks::Int,
        link_counts::Vector{Int},
        leaf_groups::Vector{Pair{Int,Vector{Int}}},
        link_groups::Vector{Pair{Int,Vector{Int}}},
    ) = new(policy, counts, ticks, link_counts, leaf_groups, link_groups)
end

struct _AYHYMHeatDiffusion{S<:_AYHYMHeatStencil}
    stencil::S
    inverse_volume::Vector{_CompositeQ}
    flux_cap::Union{Nothing,_CompositeQ}
    maximum_transfer::Union{Nothing,Vector{_CompositeQ}}
    substeps::Union{Nothing,_AYHYMHeatSubsteps}

    function _AYHYMHeatDiffusion(
        stencil::S,
        inverse_volume::Vector{_CompositeQ},
        flux_cap::Union{Nothing,_CompositeQ},
        maximum_transfer::Union{Nothing,Vector{_CompositeQ}},
        substeps::Union{Nothing,_AYHYMHeatSubsteps},
    ) where {S<:_AYHYMHeatStencil}
        if substeps !== nothing
            stencil isa _AYHYMFixedHeatStencil{<:_AYHYMFaceHeatDiffusivity} &&
                length(substeps.counts) == length(inverse_volume) &&
                length(substeps.link_counts) == length(stencil.links) || throw(
                ArgumentError("adaptive Yee diffusion substeps require a fixed face diffusivity"),
            )
        end
        return new{S}(stencil, inverse_volume, flux_cap, maximum_transfer, substeps)
    end
end

_ayhym_diffusivity(::Nothing) = nothing
_ayhym_diffusivity(diffusion::_AYHYMHeatDiffusion) = diffusion.stencil.diffusivity

_ayhym_diffusivity_record(value::Union{_CompositeQ,_AYHYMHeatDiagonal}) = value
_ayhym_diffusivity_record(law::_AYHYMLimitedHeatLaw) =
    (; law.coefficient, reconstruction = :limited_linear)
_ayhym_diffusivity_record(law::_AYHYMHeatTensor) = (; law.tensor, law.displacement)
function _ayhym_diffusivity_record(law::_AYHYMAlignedHeatLaw)
    return (
        parallel_diffusivity = _ayhym_diffusivity_record(law.parallel_diffusivity),
        displacement = law.displacement,
    )
end
function _ayhym_diffusivity_record(law::_AYHYMHeatSpitzer)
    parameters = (; law.reference_temperature, law.reference_diffusivity, law.maximum_diffusivity)
    return law.interpolate_face_temperature ?
           (; parameters..., discretization = :face_temperature) : parameters
end
function _ayhym_diffusivity_record(regions::_AYHYMHeatRegions)
    coefficients = regions.coefficients
    return sort!(collect(coefficients); by = first)
end

const _AYHYMReceipt{T} = @NamedTuple{
    dt::T,
    iterations::Int,
    coupled_evaluations::Int,
    edge_tolerance::_CompositeQ,
    face_tolerance::_CompositeQ,
    position_tolerance::_CompositeQ,
    velocity_tolerance::_CompositeQ,
    max_edge_residual::_CompositeQ,
    max_face_residual::_CompositeQ,
    magnetic_energy_before::_CompositeQ,
    magnetic_energy_after::_CompositeQ,
    magnetic_energy_change::_CompositeQ,
    magnetic_applied_work::_CompositeQ,
    kinetic_before::_CompositeQ,
    kinetic_after::_CompositeQ,
    kinetic_change::_CompositeQ,
    ion_electric_work::_CompositeQ,
    velocity_residual_work::_CompositeQ,
    drift_residual_work::_CompositeQ,
    ideal_ion_work::_CompositeQ,
    face_residual_work::_CompositeQ,
    edge_residual_work::_CompositeQ,
    total_energy_change::_CompositeQ,
}

const _AYHYMAdiabaticHeatReceipt = @NamedTuple{
    leaf_heat::Vector{_CompositeQ},
    nodal_heat::Vector{_CompositeQ},
    entropy_after::Vector{_CompositeQ},
    energy_before::_CompositeQ,
    energy_after::_CompositeQ,
    storage_rounding::_CompositeQ,
}

const _AYHYMAdiabaticJouleReceipt = @NamedTuple{
    leaf_heat::Vector{_CompositeQ},
    nodal_heat::Vector{_CompositeQ},
    entropy_after::Vector{_CompositeQ},
    energy_before::_CompositeQ,
    energy_after::_CompositeQ,
    storage_rounding::_CompositeQ,
    leaf_joule_heat::Vector{_CompositeQ},
    leaf_external_heat::Vector{_CompositeQ},
}

const _AYHYMAdiabaticHeater = Union{_AYHYMAdiabaticHeatReceipt,_AYHYMAdiabaticJouleReceipt}

include("adaptive_yee_hybrid_conduction.jl")
include("adaptive_yee_limited_heat.jl")

struct _AdaptiveYeeHybridPhase{T}
    time::T
    step::Int
    magnetic::Vector{_CompositeQ}
    electric::Vector{T}
    ions::Vector{_AdaptiveYeeHybridIon{T}}
    paths::Vector{_AYHYMPath}
    current::_AYHYMCurrent
    receipt::Union{Nothing,_AYHYMReceipt{T}}
    previous::Union{Nothing,_AYHYMPrevious{T}}
    density::Union{Nothing,_AYHYMDensity}
    ohmic::Union{Nothing,_AYHYMOhmic}
    electron_heat::Union{Nothing,_AYHYMElectronHeat}
    electron_diffusion::Union{Nothing,Vector{_CompositeQ}}
    electron_pressure::Union{Nothing,_AdaptiveYeePressureReceipt}
    electron_adiabatic::Union{Nothing,_AdaptiveYeeAdiabaticReceipt}
    electron_adiabatic_heat::Union{Nothing,_AYHYMAdiabaticHeater}
    electron_adiabatic_conduction::Union{Nothing,_AYHYMAdiabaticConductionReceipt}
    ion_substeps::Union{Nothing,_AYHYLocalIonSteps{T}}
    ion_exchange::Union{Nothing,_AYHYIonExchangeWork}

    function _AdaptiveYeeHybridPhase{T}(
        time::T,
        step::Int,
        magnetic::Vector{_CompositeQ},
        electric::Vector{T},
        ions::Vector{_AdaptiveYeeHybridIon{T}},
        paths::Vector{_AYHYMPath},
        current::_AYHYMCurrent,
        receipt::Union{Nothing,_AYHYMReceipt{T}},
        previous::Union{Nothing,_AYHYMPrevious{T}},
        density::Union{Nothing,_AYHYMDensity},
        ohmic::Union{Nothing,_AYHYMOhmic},
        electron_heat::Union{Nothing,_AYHYMElectronHeat},
        electron_diffusion::Union{Nothing,Vector{_CompositeQ}},
        electron_pressure::Union{Nothing,_AdaptiveYeePressureReceipt},
        electron_adiabatic::Union{Nothing,_AdaptiveYeeAdiabaticReceipt},
        electron_adiabatic_heat::Union{Nothing,_AYHYMAdiabaticHeater},
        electron_adiabatic_conduction::Union{Nothing,_AYHYMAdiabaticConductionReceipt},
        ion_substeps::Union{Nothing,_AYHYLocalIonSteps{T}},
        ion_exchange::Union{Nothing,_AYHYIonExchangeWork},
    ) where {T}
        return new{T}(
            time,
            step,
            magnetic,
            electric,
            ions,
            paths,
            current,
            receipt,
            previous,
            density,
            ohmic,
            electron_heat,
            electron_diffusion,
            electron_pressure,
            electron_adiabatic,
            electron_adiabatic_heat,
            electron_adiabatic_conduction,
            ion_substeps,
            ion_exchange,
        )
    end
end

const _AYHYMPressureMeshWork =
    @NamedTuple{energy_before::_CompositeQ, energy_after::_CompositeQ, mesh_work::_CompositeQ}

struct _AYHYMRegridReport{T}
    time::T
    step::Int
    before_refinements::Tuple
    after_refinements::Tuple
    magnetic_energy_before::_CompositeQ
    magnetic_energy_after::_CompositeQ
    mesh_work::_CompositeQ
    electron_pressure::Union{Nothing,_AYHYMPressureMeshWork}
end

struct _AYHYMPendingRegrid{T}
    origin::NamedTuple
    meshes::Vector{Tuple}
    last::_AYHYMRegridReport{T}
    mesh_work::_CompositeQ
    pressure_mesh_work::Union{Nothing,_CompositeQ}

    function _AYHYMPendingRegrid(
        origin::NamedTuple,
        meshes::Vector{Tuple},
        last::_AYHYMRegridReport{T},
        mesh_work::_CompositeQ,
        pressure_mesh_work::Union{Nothing,_CompositeQ},
    ) where {T}
        return new{T}(origin, meshes, last, mesh_work, pressure_mesh_work)
    end
end

struct _AdaptiveYeeHybridContext{T<:Union{Float32,Float64},N,C<:AdaptiveYeeCoupling{T}}
    operator::AdaptiveYeeHallInduction{T}
    coupling::C
    density::N
    phase::_AdaptiveYeeHybridPhase{T}
    remesh::Union{Nothing,_AYHYMPendingRegrid{T}}
    diffusion::Union{Nothing,_AYHYMHeatDiffusion}
    external_heat::Union{Nothing,_AYHYMExternalHeat}
    pressure::Union{Nothing,_AdaptiveYeeBarotropicPressure{T}}
    adiabatic_conduction::Union{Nothing,_AYHYMAdiabaticConduction}
end

"""
    AdaptiveYeeHybridPIC(mesh, magnetic, ions, ion_charge_density;
                         dt, edge_atol, face_atol, position_atol, velocity_atol,
                         max_iterations, max_orbit_iterations, resistivity=nothing,
                         electron_heat=nothing, electron_diffusivity=nothing,
                         electron_heat_flux_cap=nothing, electron_heat_power_density=nothing,
                         electron_heat_envelope=nothing, electron_heat_sources=nothing,
                         electron_pressure=nothing, electron_entropy=nothing,
                         electron_diffusion_substeps=nothing, ion_substeps=nothing,
                         legacy_numbering=false)

Own a synchronized adaptive Yee Hall and mobile-ion phase on a fully
periodic domain. Supply a fixed charge density or an
[`AdaptiveYeePathIonDensity`](@ref) policy. An optional nonnegative
resistivity adds electron-ion friction and magnetic Joule loss. The path
density can name several ion species with their own friction. Advance
via `step!(model)` at the represented interval `dt`. Read a detached
accepted state with `adaptive_yee_hybrid_state(model)`.
Use `legacy_numbering=true` to continue a checkpoint whose configuration
predates the `geometry_policy` key.
Supply `electron_heat` as a nonnegative initial energy density to
accumulate resistive heat as exact per-leaf energy. A scalar supplies a
uniform density, and a vector follows the canonical leaf order.
`electron_heat_power_density` supplies a fixed nonnegative external heat
rate per volume. Pass a scalar or a 3D base-cell array. The exact deposited
energy enters the reservoir before diffusion and is reported separately
from Joule work. The optional `electron_heat_envelope=(times=..., gains=...)`
scales the source by a nonnegative piecewise-linear pulse, integrated over
each exact physical interval. The gain is zero outside the knot range.
Use `electron_heat_sources` for a collection of independent sources with
`power_density` and an optional `envelope` on each entry. Source deposits
add where their base-cell profiles overlap. Supply either this collection
or the single-source keywords.
For periodic Hall with `AdaptiveYeePathIonDensity`, `ion_substeps` caps the
finest dyadic tick count per macro step. Each ion follows its opening level
and retries on a finer crossing. Pressure and resistivity use the summed
orbit current at the same field midpoint. Thermal sources or diffusion act
on the accepted coupled interval.

`electron_diffusivity` adds conservative thermal diffusion after Joule
deposition. Supply a nonnegative scalar or one coefficient per Cartesian
axis, either uniformly or per leaf. For a uniform scalar or diagonal
coefficient, `(coefficient=κ, reconstruction=:limited_linear)` uses a
limited transverse reconstruction at refinement interfaces in a single
pass. Use a named tuple with positive
`reference_temperature`, `reference_diffusivity` and `maximum_diffusivity`
for bounded scalar Spitzer diffusion. Add `discretization=:face_temperature` to
sample the law at the interpolated face temperature and allow heat into cold leaves.
Use `(tensor=K, displacement=δ)` for an exact symmetric positive-semidefinite
3×3 tensor projected onto periodic directional leaf overlaps. Use
`(parallel_diffusivity=κ, displacement=δ)` for passive heat transport
along the leaf-averaged magnetic field of the accepted Hall endpoint.
The parallel coefficient can also use the three Spitzer parameters,
evaluated at the mean temperature of each projected leaf pair.
Diffusion also runs with zero resistivity.
Set `electron_heat_flux_cap` to a positive finite maximum energy transfer
per unit area and time. For tensor transport, each overlap uses its volume
divided by the dominant-axis displacement as its projected area. The fixed
interval must satisfy the diffusion positivity limit on every mesh.
For a scalar, per-axis or per-leaf face diffusivity, `electron_diffusion_substeps`
splits the diffusion stage into equal leaf substeps. Pass a positive integer `m`
for `m` substeps on every leaf, `:level` for `2^(level-coarsest)` substeps per leaf, or
`(base=m, per_level=flag)`. Each coarse-fine face uses the finer leaf's substeps,
and the coarse leaf receives the summed face transfers at the end of its own
substep. Each leaf then needs only `h Σ κ A/d ≤ m_leaf V`.
With ideal Hall and path ion density, a positive `electron_pressure`
coefficient enables the conservative barotropic pressure law `p=κ*n²/2`
without the separate heat reservoir. For source-free γ=2 pressure, supply
positive extensive nodal values through `electron_entropy` with path ion
density. The model advances this tracer with the electron number flux and
saves its physical pressure work separately from remesh energy. The
external heat keywords and resistive Joule work heat this reservoir after
the adiabatic step. The heater records the source deposits and the signed
storage rounding separately. With this closure, scalar
`electron_diffusivity` adds an uncapped nodal temperature-conduction pass
after heating.
"""
struct AdaptiveYeeHybridPIC{T<:Union{Float32,Float64},N}
    _controls::Union{_AYHYMControls,_AYHYMLocalControls}
    dt::T
    _state::Base.RefValue{_AdaptiveYeeHybridContext{T,N}}
    _busy::Threads.Atomic{Bool}
end

function _ayhym_duration(::Type{T}, dt::_AycScalar) where {T}
    isfinite(dt) && dt >= 0 ||
        throw(ArgumentError("adaptive Yee hybrid model requires finite nonnegative dt"))
    iszero(dt) && return zero(T)
    stored = dt isa T ? dt : _from_exact(T, _exact_rational(dt))
    isfinite(stored) && stored > 0 ||
        throw(ArgumentError("adaptive Yee hybrid model dt is outside represented range"))
    return stored
end

_ayhym_density(profile, count) = _amv_leaf_values(profile, count, "ion charge density")

function _ayhym_density(policy::AdaptiveYeePathIonDensity, count)
    return AdaptiveYeePathIonDensity(
        _ayhy_path_background(policy.background, count),
        deepcopy(policy.species),
    )
end

function _ayhym_stationary_heat(energy::Vector{_CompositeQ})
    return (; energy, deposited = fill(zero(_CompositeQ), length(energy)), previous = nothing)
end

_ayhym_initial_heat(operator, ::Nothing) = nothing
function _ayhym_initial_heat(operator, profile)
    volumes = operator.topology.cell_volumes
    density = _amv_leaf_values(profile, length(volumes), "electron heat density")
    all(>=(zero(_CompositeQ)), density) ||
        throw(ArgumentError("adaptive Yee hybrid electron heat density must be nonnegative"))
    return _ayhym_stationary_heat(map(*, density, volumes))
end

function _ayhym_power_density(value)
    value isa _AycScalar && isfinite(value) && value >= 0 || throw(
        ArgumentError("adaptive Yee external heat power density must be finite and nonnegative"),
    )
    return _exact_rational(value)
end

_ayhym_heat_envelope(::Nothing, ::Type) = nothing

function _ayhym_heat_envelope(profile, ::Type{T}) where {T}
    pulse = _linear_envelope(profile, T, "adaptive Yee external heat envelope")
    all(>=(zero(T)), profile.gains) ||
        throw(ArgumentError("adaptive Yee external heat envelope gains must be nonnegative"))
    Q = _exact_rational
    return _AntennaLinearEnvelope(map(Q, pulse.times), map(Q, pulse.gains), pulse.prefix)
end

function _ayhym_external_heating(mesh, dt, ::Nothing, envelope)
    envelope === nothing ||
        throw(ArgumentError("adaptive Yee external heat envelope requires a power density"))
    return nothing
end

function _ayhym_external_heating(mesh, dt, profile::_AycScalar, envelope)
    density = _ayhym_power_density(profile)
    return iszero(density) ? nothing : _ayhym_heat_power_stencil(mesh, dt, density, envelope)
end

function _ayhym_external_heating(mesh, dt, profile::AbstractArray{<:Real,3}, envelope)
    Base.require_one_based_indexing(profile)
    size(profile) == mesh.nbase ||
        throw(DimensionMismatch("adaptive Yee external heat power density must use the base grid"))
    density = map(_ayhym_power_density, Array(profile))
    representative = first(density)
    all(==(representative), density) &&
        return _ayhym_external_heating(mesh, dt, representative, envelope)
    return _ayhym_heat_power_stencil(mesh, dt, density, envelope)
end

function _ayhym_heat_source_schedule(mesh, dt, ::Type{T}, entries) where {T}
    entries isa Union{Tuple,AbstractVector} && !isempty(entries) ||
        throw(ArgumentError("adaptive Yee heat sources require a nonempty tuple or vector"))
    sources = _AYHYMExternalHeating[]
    for entry in entries
        entry isa NamedTuple &&
            haskey(entry, :power_density) &&
            (length(entry) == 1 || (length(entry) == 2 && haskey(entry, :envelope))) || throw(
            ArgumentError(
                "adaptive Yee heating source expects power_density and optional envelope",
            ),
        )
        power = entry.power_density
        power isa Union{_AycScalar,AbstractArray{<:Real,3}} || throw(
            ArgumentError("adaptive Yee source power_density needs a scalar or 3D base-cell array"),
        )
        envelope = _ayhym_heat_envelope(get(entry, :envelope, nothing), T)
        source = _ayhym_external_heating(mesh, dt, power, envelope)
        source === nothing || push!(sources, source)
    end
    return isempty(sources) ? nothing : _AYHYMExternalHeatSchedule(sources)
end

function _ayhym_leaf_power_density(profile::Array{_CompositeQ,3}, address::_AYHYMHeatAddress)
    level, indices = address
    base_cell = map(index -> ((index - 1) >> level) + 1, indices)
    return profile[base_cell...]
end

_ayhym_leaf_power_density(power::_CompositeQ, address) = power

function _ayhym_heat_power_stencil(mesh, dt, density, envelope)
    interval = _exact_rational(dt)
    per_step = map(mesh.volumes, mesh.addresses) do volume, address
        interval * volume * _ayhym_leaf_power_density(density, address)
    end
    return _AYHYMExternalHeating(
        density,
        per_step,
        sum(per_step),
        envelope,
        deepcopy(density),
        deepcopy(per_step),
    )
end

_ayhym_validate_heat(::Nothing) = nothing
function _ayhym_validate_heat(source::_AYHYMExternalHeating)
    _validate_linear_envelope(source.envelope)
    isequal(source.power_density, source.bound_density) &&
        isequal(source.per_step, source.bound_step) ||
        throw(ArgumentError("adaptive Yee external heat profile or leaf supply changed"))
    return nothing
end

function _ayhym_validate_heat(schedule::_AYHYMExternalHeatSchedule)
    isequal(schedule.sources, schedule.bound) ||
        throw(ArgumentError("adaptive Yee external heat sources changed"))
    foreach(_ayhym_validate_heat, schedule.sources)
    return nothing
end

_ayhym_rebuild_heat_power(mesh, dt, ::Nothing) = nothing
function _ayhym_rebuild_heat_power(mesh, dt, source::_AYHYMExternalHeating)
    rebuilt = _ayhym_heat_power_stencil(mesh, dt, source.power_density, source.envelope)
    rebuilt.total_per_step == source.total_per_step ||
        throw(ArgumentError("adaptive Yee remesh changed the external heat supply"))
    return rebuilt
end

function _ayhym_rebuild_heat_power(mesh, dt, schedule::_AYHYMExternalHeatSchedule)
    sources = map(source -> _ayhym_rebuild_heat_power(mesh, dt, source), schedule.sources)
    return _AYHYMExternalHeatSchedule(sources)
end

function _ayhym_add_external_heat!(energy, source::_AYHYMExternalHeating, dt, step::Int)
    if source.envelope === nothing
        map!(+, energy, energy, source.per_step)
    else
        interval = _exact_rational(dt)
        opening = (step - 1) * interval
        mean_gain = _antenna_scale(source.envelope, opening, interval) / interval
        _ayhym_add_heat_supply!(energy, source.per_step, mean_gain)
    end
    return nothing
end

_ayhym_add_external_heat!(energy, ::Nothing, dt, step::Int) = nothing

function _ayhym_add_heat_supply!(energy, supply, gain)
    if isone(gain)
        map!(+, energy, energy, supply)
    elseif !iszero(gain)
        map!((before, added) -> before + added * gain, energy, energy, supply)
    end
    return nothing
end

function _ayhym_add_external_heat!(energy, schedule::_AYHYMExternalHeatSchedule, dt, step::Int)
    interval = _exact_rational(dt)
    opening = (step - 1) * interval
    for source in schedule.sources
        mean_gain =
            source.envelope === nothing ? one(_CompositeQ) :
            _antenna_scale(source.envelope, opening, interval) / interval
        _ayhym_add_heat_supply!(energy, source.per_step, mean_gain)
    end
    return nothing
end

function _ayhym_heat_supply_gains(envelope, interval, step)
    z = zero(_CompositeQ)
    if envelope === nothing
        unit = one(_CompositeQ)
        return unit, iszero(step) ? z : unit, step * unit
    end
    time = step * interval
    exposure = _antenna_integral(envelope, time)
    previous_exposure = iszero(step) ? z : _antenna_integral(envelope, time - interval)
    next_exposure = _antenna_integral(envelope, time + interval)
    return (
        (next_exposure - exposure) / interval,
        (exposure - previous_exposure) / interval,
        exposure / interval,
    )
end

function _ayhym_heat_source_record(source::_AYHYMExternalHeating)
    envelope = source.envelope
    profile =
        envelope === nothing ? nothing :
        (times = Tuple(envelope.times), gains = Tuple(envelope.gains))
    return (power_density = source.power_density, envelope = profile)
end

function _ayhym_external_heat_state(source::_AYHYMExternalHeating, dt, step::Int)
    next_gain, last_gain, cumulative_gain =
        _ayhym_heat_supply_gains(source.envelope, _exact_rational(dt), step)
    supply =
        source.envelope === nothing ? source.per_step :
        map(energy -> energy * next_gain, source.per_step)
    return (
        power_density = source.power_density,
        next_leaf_supply = supply,
        last_supply = source.total_per_step * last_gain,
        cumulative_supply = source.total_per_step * cumulative_gain,
    )
end

function _ayhym_external_heat_state(schedule::_AYHYMExternalHeatSchedule, dt, step::Int)
    z = zero(_CompositeQ)
    supply = fill(z, length(first(schedule.sources).per_step))
    interval = _exact_rational(dt)
    sources = map(schedule.sources) do source
        next_gain, last_gain, cumulative_gain =
            _ayhym_heat_supply_gains(source.envelope, interval, step)
        _ayhym_add_heat_supply!(supply, source.per_step, next_gain)
        return (;
            _ayhym_heat_source_record(source)...,
            last_supply = source.total_per_step * last_gain,
            cumulative_supply = source.total_per_step * cumulative_gain,
        )
    end
    return (
        sources = sources,
        next_leaf_supply = supply,
        last_supply = sum(source -> source.last_supply, sources),
        cumulative_supply = sum(source -> source.cumulative_supply, sources),
    )
end

function _ayhym_diffusion_coefficient(value::_AycScalar)
    isfinite(value) && value >= 0 ||
        throw(ArgumentError("adaptive Yee electron diffusivity must be finite and nonnegative"))
    return _exact_rational(value)
end

function _ayhym_diffusion_coefficient(values::NTuple{3,_AycScalar})
    axes = map(_ayhym_diffusion_coefficient, values)
    isotropic = first(axes)
    return all(==(isotropic), axes) ? isotropic : axes
end

function _ayhym_heat_diffusion(mesh, dt, ::Nothing, ::Nothing; substeps = nothing)
    substeps === nothing ||
        throw(ArgumentError("adaptive Yee diffusion substeps require nonzero electron diffusivity"))
    return nothing
end
function _ayhym_heat_diffusion(mesh, dt, ::Nothing, ::_CompositeQ; substeps = nothing)
    throw(ArgumentError("adaptive Yee heat flux cap requires nonzero electron diffusivity"))
end

_ayhym_heat_substep_policy(::Nothing) = nothing

# Normalize the public substep option. The legacy single pass maps to
# `nothing`, so models without subcycling keep their schemas and records.
function _ayhym_heat_substep_policy(value)
    base, per_level = if value === :level
        (1, true)
    elseif value isa Integer && !(value isa Bool)
        (value, false)
    elseif value isa NamedTuple
        length(value) == 2 && haskey(value, :base) && haskey(value, :per_level) || throw(
            ArgumentError("adaptive Yee diffusion substeps require only base and per_level"),
        )
        (value.base, value.per_level)
    else
        throw(ArgumentError("adaptive Yee diffusion substeps need an integer, :level or a policy"))
    end
    base isa Integer && !(base isa Bool) && 1 <= base <= typemax(Int) ||
        throw(ArgumentError("adaptive Yee diffusion substep base must be a positive Int"))
    per_level isa Bool ||
        throw(ArgumentError("adaptive Yee diffusion substep per_level must be a Bool"))
    policy = _AYHYMHeatSubstepPolicy((Int(base), per_level))
    return policy.base == 1 && !policy.per_level ? nothing : policy
end

function _ayhym_heat_substep_groups(counts::Vector{Int})
    groups = Dict{Int,Vector{Int}}()
    for (index, count) in enumerate(counts)
        push!(get!(Vector{Int}, groups, count), index)
    end
    return sort!(collect(groups); by = first)
end

function _ayhym_heat_substeps(mesh, links, policy::_AYHYMHeatSubstepPolicy)
    levels = map(first, mesh.addresses)
    coarsest = minimum(levels)
    counts = Vector{Int}(undef, length(levels))
    for (index, level) in enumerate(levels)
        count = policy.base
        if policy.per_level
            for _ = 1:(level-coarsest)
                count = try
                    Base.checked_mul(count, 2)
                catch err
                    err isa OverflowError || rethrow()
                    throw(ArgumentError("adaptive Yee diffusion substep count overflows Int"))
                end
            end
        end
        counts[index] = count
    end
    ticks = maximum(counts)
    all(count -> iszero(ticks % count), counts) ||
        throw(ArgumentError("adaptive Yee diffusion substep counts must divide the finest count"))
    link_counts = Vector{Int}(undef, length(links))
    for (index, link) in enumerate(links)
        left, right = counts[link.left], counts[link.right]
        count = max(left, right)
        # On a dyadic schedule the finer count is a multiple of the coarser.
        iszero(count % left) && iszero(count % right) || throw(
            ArgumentError("adaptive Yee diffusion face substeps must nest both leaf substeps"),
        )
        link_counts[index] = count
    end
    return _AYHYMHeatSubsteps(
        policy,
        counts,
        ticks,
        link_counts,
        _ayhym_heat_substep_groups(counts),
        _ayhym_heat_substep_groups(link_counts),
    )
end

_ayhym_heat_flux_cap(::Nothing) = nothing
function _ayhym_heat_flux_cap(value::_AycScalar)
    isfinite(value) && value > 0 ||
        throw(ArgumentError("adaptive Yee heat flux cap must be finite and positive"))
    return _exact_rational(value)
end

_ayhym_rebuild_heat_diffusion(mesh, dt, ::Nothing) = nothing
function _ayhym_rebuild_heat_diffusion(mesh, dt, diffusion::_AYHYMHeatDiffusion)
    diffusivity = _ayhym_diffusivity(diffusion)
    schedule = diffusion.substeps
    schedule === nothing && return _ayhym_heat_diffusion(mesh, dt, diffusivity, diffusion.flux_cap)
    # Recompute the leaf and face counts from the levels of the new hierarchy.
    return _ayhym_heat_diffusion(
        mesh,
        dt,
        diffusivity,
        diffusion.flux_cap;
        substeps = schedule.policy,
    )
end

_ayhym_heat_diagonal(value::_CompositeQ) = ntuple(_ -> value, Val(3))
_ayhym_heat_diagonal(value::_AYHYMHeatDiagonal) = value

function _ayhym_heat_regions(mesh::CartesianAMRHierarchy{3}, profile::AbstractVector)
    Base.require_one_based_indexing(profile)
    length(profile) == length(mesh.addresses) ||
        throw(DimensionMismatch("adaptive Yee electron diffusivity requires one value per leaf"))
    regions = Dict{_AYHYMHeatAddress,_AYHYMHeatDiagonal}()
    for (address, entry) in zip(mesh.addresses, profile)
        entry isa _AYHYMHeatDiffusivityInput || throw(
            ArgumentError("adaptive Yee leaf diffusivity requires a scalar or a Cartesian triple"),
        )
        regions[address] = _ayhym_heat_diagonal(_ayhym_diffusion_coefficient(entry))
    end
    all(diagonal -> all(iszero, diagonal), values(regions)) && return nothing
    # Keep the coarsest equivalent partition across compatible hierarchies.
    for parent in Iterators.reverse(mesh.refinements)
        parent isa _AYHYMHeatAddress ||
            throw(ArgumentError("adaptive Yee heat mesh has an invalid refinement address"))
        children = _camr_children(parent)
        diagonal = get(regions, first(children), nothing)
        diagonal === nothing && continue
        all(child -> get(regions, child, nothing) == diagonal, children) || continue
        for child in children
            delete!(regions, child)
        end
        regions[parent] = diagonal
    end
    return _AYHYMHeatRegions(regions)
end

function _ayhym_heat_diffusion(
    mesh::CartesianAMRHierarchy{3},
    dt,
    diffusivity::_AYHYMHeatDiffusivityInput,
    flux_cap;
    substeps::Union{Nothing,_AYHYMHeatSubstepPolicy} = nothing,
)
    coefficient = _ayhym_diffusion_coefficient(diffusivity)
    coefficient isa _CompositeQ &&
        iszero(coefficient) &&
        return _ayhym_heat_diffusion(mesh, dt, nothing, flux_cap; substeps)
    return _ayhym_build_heat_diffusion(
        mesh,
        dt,
        coefficient,
        _ayhym_heat_diagonal(coefficient),
        flux_cap;
        substeps,
    )
end

function _ayhym_heat_diffusion(
    mesh::CartesianAMRHierarchy{3},
    dt,
    profile::AbstractVector,
    flux_cap;
    substeps::Union{Nothing,_AYHYMHeatSubstepPolicy} = nothing,
)
    regions = _ayhym_heat_regions(mesh, profile)
    return _ayhym_heat_diffusion(mesh, dt, regions, flux_cap; substeps)
end

function _ayhym_heat_diffusion(
    mesh::CartesianAMRHierarchy{3},
    dt,
    regions::_AYHYMHeatRegions,
    flux_cap;
    substeps::Union{Nothing,_AYHYMHeatSubstepPolicy} = nothing,
)
    diagonals = Vector{_AYHYMHeatDiagonal}(undef, length(mesh.addresses))
    for (index, address) in enumerate(mesh.addresses)
        diagonal = _acq_material_value(regions.coefficients, address)
        diagonal === nothing &&
            throw(ArgumentError("adaptive Yee heat remesh must preserve diffusivity interfaces"))
        diagonals[index] = diagonal
    end
    return _ayhym_build_heat_diffusion(mesh, dt, regions, diagonals, flux_cap; substeps)
end

# Subcycling needs a fixed face diffusivity; tensor, field-aligned and Spitzer
# laws accept the keyword only to reject it with the constructor's message.
_ayhym_require_no_substeps(::Nothing) = nothing
_ayhym_require_no_substeps(::_AYHYMHeatSubstepPolicy) =
    throw(ArgumentError("adaptive Yee diffusion substeps require a fixed face diffusivity"))

function _ayhym_heat_diffusion(
    mesh::CartesianAMRHierarchy{3,T},
    dt,
    spec::NamedTuple,
    cap;
    substeps::Union{Nothing,_AYHYMHeatSubstepPolicy} = nothing,
) where {T}
    _ayhym_require_no_substeps(substeps)
    if haskey(spec, :reconstruction) || haskey(spec, :coefficient)
        return _ayhym_limited_heat_input(mesh, dt, spec, cap)
    elseif haskey(spec, :parallel_diffusivity)
        return _ayhym_aligned_heat_input(mesh, dt, spec, cap)
    elseif haskey(spec, :tensor) || haskey(spec, :displacement)
        return _ayhym_tensor_heat_input(mesh, dt, spec, cap)
    end
    required = _AYHYM_SPITZER_COEFFICIENT_KEYS
    extra = haskey(spec, :discretization)
    length(spec) == length(required) + extra && all(k -> haskey(spec, k), required) ||
        throw(ArgumentError("adaptive Yee Spitzer diffusion requires reference and maximum values"))
    discretization = get(spec, :discretization, :cell_resistance)
    discretization === :cell_resistance ||
        discretization === :face_temperature ||
        throw(
            ArgumentError(
                "adaptive Yee Spitzer discretization must be :cell_resistance or :face_temperature",
            ),
        )
    law = _ayhym_spitzer_law(T, spec, discretization === :face_temperature)
    return _ayhym_heat_diffusion(mesh, dt, law, cap)
end

function _ayhym_spitzer_law(::Type{T}, spec, interpolate_face_temperature::Bool) where {T}
    values = map(_AYHYM_SPITZER_COEFFICIENT_KEYS) do key
        value = getproperty(spec, key)
        value isa _AycScalar && isfinite(value) && value > 0 ||
            throw(ArgumentError("adaptive Yee Spitzer $key must be finite and positive"))
        return _exact_rational(value)
    end
    temperature, reference, maximum = values
    reference <= maximum ||
        throw(ArgumentError("adaptive Yee Spitzer maximum diffusivity is below its reference"))
    return _AYHYMHeatSpitzer{T}(temperature, reference, maximum, interpolate_face_temperature)
end

function _ayhym_heat_diffusion(
    mesh::CartesianAMRHierarchy{3,T},
    dt,
    law::_AYHYMHeatSpitzer{T},
    flux_cap;
    substeps::Union{Nothing,_AYHYMHeatSubstepPolicy} = nothing,
) where {T}
    _ayhym_require_no_substeps(substeps)
    # The half-cell series conductance increases in each diffusivity. A face
    # with both leaves at the configured maximum gives its reachable bound.
    diagonal = _ayhym_heat_diagonal(law.maximum_diffusivity)
    return _ayhym_build_heat_diffusion(mesh, dt, law, diagonal, flux_cap)
end

function _ayhym_tensor_heat_input(mesh, dt, spec, cap)
    length(spec) == 2 && haskey(spec, :tensor) && haskey(spec, :displacement) ||
        throw(ArgumentError("adaptive Yee tensor heat requires tensor and displacement"))
    raw = spec.tensor
    raw isa NTuple{3,NTuple{3,_AycScalar}} && all(row -> all(isfinite, row), raw) ||
        throw(ArgumentError("adaptive Yee electron diffusivity tensor requires three finite rows"))
    distance = spec.displacement
    distance isa _AycScalar && isfinite(distance) && distance > 0 ||
        throw(ArgumentError("adaptive Yee tensor heat displacement must be finite and positive"))
    tensor = map(row -> map(_exact_rational, row), raw)
    all(tensor[i][j] == tensor[j][i] for i = 1:3 for j = 1:3) ||
        throw(ArgumentError("adaptive Yee electron diffusivity tensor must be symmetric"))
    return _ayhym_heat_diffusion(mesh, dt, _AYHYMHeatTensor(tensor, _exact_rational(distance)), cap)
end

function _ayhym_aligned_parallel_diffusivity(::Type{T}, spec::NamedTuple) where {T}
    required = _AYHYM_SPITZER_COEFFICIENT_KEYS
    length(spec) == length(required) && all(k -> haskey(spec, k), required) || throw(
        ArgumentError("adaptive Yee aligned Spitzer heat requires reference and maximum values"),
    )
    return _ayhym_spitzer_law(T, spec, false)
end

function _ayhym_aligned_parallel_diffusivity(::Type, value)
    value isa _AycScalar && isfinite(value) && value > 0 ||
        throw(ArgumentError("adaptive Yee parallel diffusivity must be finite and positive"))
    return _exact_rational(value)
end

function _ayhym_aligned_heat_input(mesh::CartesianAMRHierarchy{3,T}, dt, spec, flux_cap) where {T}
    length(spec) == 2 && haskey(spec, :displacement) || throw(
        ArgumentError(
            "adaptive Yee field-aligned heat requires parallel_diffusivity and displacement",
        ),
    )
    parallel = _ayhym_aligned_parallel_diffusivity(T, spec.parallel_diffusivity)
    distance = spec.displacement
    distance isa _AycScalar && isfinite(distance) && distance > 0 || throw(
        ArgumentError("adaptive Yee field-aligned heat displacement must be finite and positive"),
    )
    law = _AYHYMAlignedHeatLaw(parallel, _exact_rational(distance))
    return _ayhym_heat_diffusion(mesh, dt, law, flux_cap)
end

_ayhym_aligned_maximum(value::_CompositeQ) = value
_ayhym_aligned_maximum(law::_AYHYMHeatSpitzer) = law.maximum_diffusivity

function _ayhym_heat_diffusion(
    mesh::CartesianAMRHierarchy{3},
    dt,
    law::_AYHYMAlignedHeatLaw,
    flux_cap;
    substeps::Union{Nothing,_AYHYMHeatSubstepPolicy} = nothing,
)
    _ayhym_require_no_substeps(substeps)
    periods = map(_exact_rational, mesh.L)
    distance = law.displacement
    0 < distance <= minimum(periods) / 2 || throw(
        ArgumentError(
            "adaptive Yee field-aligned heat displacement exceeds half the shortest period",
        ),
    )
    half_step = _exact_rational(dt) / 2
    limit = flux_cap === nothing ? nothing : half_step * flux_cap / distance
    stencil = _AYHYMAlignedHeatStencil(
        law,
        periods,
        half_step * _ayhym_aligned_maximum(law.parallel_diffusivity) / distance^2,
        limit,
    )
    return _AYHYMHeatDiffusion(stencil, map(inv, mesh.volumes), flux_cap, nothing, nothing)
end

function _ayhym_tensor_heat_directions(law::_AYHYMHeatTensor)
    residual = _CompositeQ[law.tensor[i][j] for i = 1:3, j = 1:3]
    directions = Tuple{_CompositeQ,_AYHYMHeatDiagonal}[]
    for axis = 1:3
        pivot = residual[axis, axis]
        if iszero(pivot) && all(i -> iszero(residual[i, axis]), axis:3)
            continue
        end
        pivot > 0 || throw(
            ArgumentError("adaptive Yee electron diffusivity tensor must be positive semidefinite"),
        )
        direction = ntuple(Val(3)) do i
            i < axis ? zero(_CompositeQ) : residual[i, axis] / pivot
        end
        # Exact LDLᵀ rank-one factors. Normalize each displacement by its
        # largest component and compensate that scale in the diffusivity.
        scale = maximum(abs, direction)
        displacement = map(u -> law.displacement * u / scale, direction)
        push!(directions, (pivot * scale^2, displacement))
        for j = (axis+1):3, i = (axis+1):3
            residual[i, j] -= pivot * direction[i] * direction[j]
        end
    end
    return directions
end

function _ayhym_heat_translation_images(periods, displacement)
    correction = map((s, period) -> s > 0 ? -period : period, displacement, periods)
    images = CartesianIndices(map(s -> 0:Int(!iszero(s)), displacement))
    return (ntuple(d -> displacement[d] + image[d] * correction[d], Val(3)) for image in images)
end

function _ayhym_foreach_translated_heat_overlap(visit, mesh, periods, shifts, left::Int)
    z = zero(_CompositeQ)
    coverage = z
    for shift in shifts
        lo = ntuple(d -> max(z, mesh.lower[left][d] + shift[d]), Val(3))
        hi = ntuple(d -> min(periods[d], mesh.upper[left][d] + shift[d]), Val(3))
        all(d -> lo[d] < hi[d], 1:3) || continue
        for right in _camr_query(mesh, lo, hi)
            overlap = prod(
                min(hi[d], mesh.upper[right][d]) - max(lo[d], mesh.lower[right][d]) for d = 1:3
            )
            coverage += overlap
            left == right || visit(right, overlap)
        end
    end
    coverage == mesh.volumes[left] ||
        throw(ArgumentError("adaptive Yee translated heat overlaps do not cover a leaf"))
    return nothing
end

function _ayhym_tensor_heat_overlaps!(
    links::Vector{_AYHYMHeatLink},
    outgoing::Vector{_CompositeQ},
    limits::Union{Nothing,Vector{_CompositeQ}},
    mesh,
    periods::_AYHYMHeatDiagonal,
    displacement::_AYHYMHeatDiagonal,
    coefficient::_CompositeQ,
    limit_per_volume::_CompositeQ,
)
    shifts = _ayhym_heat_translation_images(periods, displacement)
    for left in eachindex(mesh.volumes)
        _ayhym_foreach_translated_heat_overlap(mesh, periods, shifts, left) do right, overlap
            exchange = coefficient * overlap
            push!(links, (; left, right, exchange))
            outgoing[left] += exchange
            outgoing[right] += exchange
            limits === nothing || push!(limits, limit_per_volume * overlap)
        end
    end
    return nothing
end

function _ayhym_heat_diffusion(
    mesh::CartesianAMRHierarchy{3},
    dt,
    law::_AYHYMHeatTensor,
    flux_cap;
    substeps::Union{Nothing,_AYHYMHeatSubstepPolicy} = nothing,
)
    _ayhym_require_no_substeps(substeps)
    periods = map(_exact_rational, mesh.L)
    0 < law.displacement <= minimum(periods) / 2 || throw(
        ArgumentError("adaptive Yee tensor heat displacement exceeds half the shortest period"),
    )
    directions = _ayhym_tensor_heat_directions(law)
    isempty(directions) && return _ayhym_heat_diffusion(mesh, dt, nothing, flux_cap)
    step = _exact_rational(dt)
    scale = step / law.displacement^2
    z = zero(_CompositeQ)
    limit_per_volume = flux_cap === nothing ? z : step * flux_cap / law.displacement
    limits = flux_cap === nothing ? nothing : _CompositeQ[]
    stencil = _AYHYMFixedHeatStencil(law, _AYHYMHeatLink[])
    outgoing = fill(z, length(mesh.volumes))
    for (diffusivity, displacement) in directions
        _ayhym_tensor_heat_overlaps!(
            stencil.links,
            outgoing,
            limits,
            mesh,
            periods,
            displacement,
            scale * diffusivity,
            limit_per_volume,
        )
    end
    return _ayhym_finish_heat_diffusion(mesh.volumes, stencil, outgoing, flux_cap, limits)
end

_ayhym_heat_series_exchange(scale, wl, wr, left, right) = scale / (wl / left + wr / right)

function _ayhym_each_heat_face(visit, mesh)
    for face in Iterators.flatten((mesh.faces, mesh.seams))
        l, r = face.left, face.right
        # Physical boundary records are paired by the separate seam inventory.
        (iszero(l) || iszero(r) || l == r) && continue
        d = face.axis
        wleft = mesh.upper[l][d] - mesh.lower[l][d]
        wright = mesh.upper[r][d] - mesh.lower[r][d]
        visit(face, wleft, wright)
    end
    return nothing
end

function _ayhym_build_heat_diffusion(
    mesh,
    dt,
    coefficient::_AYHYMHeatDiffusivity,
    diagonals,
    flux_cap;
    substeps::Union{Nothing,_AYHYMHeatSubstepPolicy} = nothing,
)
    step = _exact_rational(dt)
    double_step = 2 * step
    maximum_transfer = flux_cap === nothing ? nothing : _CompositeQ[]
    maximum_per_area = flux_cap === nothing ? zero(_CompositeQ) : step * flux_cap
    uniform_scale =
        diagonals isa _AYHYMHeatDiagonal ? map(k -> double_step * k, diagonals) : nothing
    stencil = if coefficient isa _AYHYMHeatSpitzer
        _AYHYMSpitzerHeatStencil(coefficient, _AYHYMSpitzerHeatLink[])
    elseif coefficient isa _AYHYMLimitedHeatLaw
        _AYHYMLimitedHeatStencil(coefficient)
    else
        _AYHYMFixedHeatStencil(coefficient, _AYHYMHeatLink[])
    end
    links = stencil.links
    outgoing = fill(zero(_CompositeQ), length(mesh.volumes))
    _ayhym_each_heat_face(mesh) do face, wleft, wright
        l, r, d = face.left, face.right, face.axis
        exchange = if uniform_scale !== nothing
            scale = uniform_scale[d]
            iszero(scale) && return nothing
            scale * face.area / (wleft + wright)
        else
            left, right = diagonals[l][d], diagonals[r][d]
            (iszero(left) || iszero(right)) && return nothing
            # The two half-cell thermal resistances are in series.
            _ayhym_heat_series_exchange(double_step * face.area, wleft, wright, left, right)
        end
        if links isa Vector{_AYHYMSpitzerHeatLink}
            width = wleft + wright
            push!(
                links,
                (
                    left = l,
                    right = r,
                    scale = double_step * face.area / width,
                    left_fraction = wleft / width,
                    right_fraction = wright / width,
                ),
            )
        else
            push!(links, (left = l, right = r, exchange = exchange))
            if stencil isa _AYHYMLimitedHeatStencil
                push!(stencil.tiles, _ayhym_heat_tile(mesh, face, wleft, wright))
            end
        end
        if maximum_transfer !== nothing
            push!(maximum_transfer, maximum_per_area * face.area)
        end
        outgoing[l] += exchange
        outgoing[r] += exchange
    end
    schedule = substeps === nothing ? nothing : _ayhym_heat_substeps(mesh, links, substeps)
    return _ayhym_finish_heat_diffusion(
        mesh.volumes,
        stencil,
        outgoing,
        flux_cap,
        maximum_transfer,
        schedule,
    )
end

function _ayhym_finish_heat_diffusion(
    volumes,
    stencil,
    outgoing,
    flux_cap,
    maximum_transfer,
    substeps::Union{Nothing,_AYHYMHeatSubsteps} = nothing,
)
    if substeps === nothing
        all(i -> outgoing[i] <= volumes[i], eachindex(outgoing)) || throw(
            ArgumentError("adaptive Yee fixed dt exceeds the electron diffusion positivity limit"),
        )
    else
        # A leaf with m substeps sees each incident face exchange divided by
        # its face count, applied face-count/m times per leaf substep.
        counts = substeps.counts
        all(i -> outgoing[i] <= counts[i] * volumes[i], eachindex(outgoing)) || throw(
            ArgumentError(
                "adaptive Yee fixed dt exceeds the electron diffusion positivity limit per substep",
            ),
        )
    end
    return _AYHYMHeatDiffusion(stencil, map(inv, volumes), flux_cap, maximum_transfer, substeps)
end

_ayhym_stationary_diffusion(::Nothing) = nothing
_ayhym_stationary_diffusion(diffusion::_AYHYMHeatDiffusion) =
    fill(zero(_CompositeQ), length(diffusion.inverse_volume))

_ayhym_spitzer_cap_squared(law::_AYHYMHeatSpitzer) =
    (law.maximum_diffusivity / law.reference_diffusivity)^2

function _ayhym_spitzer_diffusivity(
    temperature::_CompositeQ,
    law::_AYHYMHeatSpitzer{T},
    cap_squared::_CompositeQ,
) where {T}
    iszero(temperature) && return zero(_CompositeQ)
    scale_squared = (temperature / law.reference_temperature)^5
    scale_squared >= cap_squared && return law.maximum_diffusivity
    # Retain a grid-precision mantissa and rational scale even when the
    # coefficient would underflow an ordinary mesh-precision scalar.
    return law.reference_diffusivity * _scaled_positive_rational_root(T, scale_squared, RoundDown)
end

function _ayhym_spitzer_heat_link(link::_AYHYMSpitzerHeatLink, coefficients::Vector{_CompositeQ})
    l, r = link.left, link.right
    left, right = coefficients[l], coefficients[r]
    exchange = if iszero(left) || iszero(right)
        zero(_CompositeQ)
    else
        _ayhym_heat_series_exchange(link.scale, link.left_fraction, link.right_fraction, left, right)
    end
    return (left = l, right = r, exchange = exchange)
end

function _ayhym_spitzer_temperature_link(
    link::_AYHYMSpitzerHeatLink,
    density::Vector{_CompositeQ},
    law::_AYHYMHeatSpitzer,
    cap_squared::_CompositeQ,
)
    l, r = link.left, link.right
    left, right = density[l], density[r]
    exchange = if left == right
        zero(_CompositeQ)
    else
        # Interpolate from the two centers to the common face segment. The
        # opposite half-width supplies each center's interpolation weight.
        temperature = link.right_fraction * left + link.left_fraction * right
        link.scale * _ayhym_spitzer_diffusivity(temperature, law, cap_squared)
    end
    return (left = l, right = r, exchange = exchange)
end

_ayhym_heat_links(stencil::_AYHYMFixedHeatStencil, density::Vector{_CompositeQ}) = stencil.links

function _ayhym_heat_links(stencil::_AYHYMSpitzerHeatStencil, density::Vector{_CompositeQ})
    law = stencil.diffusivity
    cap_squared = _ayhym_spitzer_cap_squared(law)
    if law.interpolate_face_temperature
        return (
            _ayhym_spitzer_temperature_link(link, density, law, cap_squared) for
            link in stencil.links
        )
    end
    coefficients =
        map(temperature -> _ayhym_spitzer_diffusivity(temperature, law, cap_squared), density)
    return (_ayhym_spitzer_heat_link(link, coefficients) for link in stencil.links)
end

function _ayhym_exchange_heat!(transfer, density, left, right, exchange, limit)
    amount = exchange * (density[left] - density[right])
    _ayhym_record_heat!(transfer, left, right, amount, limit)
    return nothing
end

function _ayhym_record_heat!(transfer, left, right, amount, limit)
    # Each projected segment has a single signed transfer for both leaves.
    limit === nothing || (amount = clamp(amount, -limit, limit))
    transfer[left] -= amount
    transfer[right] += amount
    return amount
end

function _ayhym_finish_heat_transfer!(energy, transfer)
    z = zero(_CompositeQ)
    map!(+, energy, energy, transfer)
    all(>=(z), energy) && sum(transfer; init = z) == z ||
        throw(ArgumentError("adaptive Yee electron diffusion does not conserve positive energy"))
    return transfer
end

function _ayhym_subcycle_heat!(
    energy::Vector{_CompositeQ},
    stencil::_AYHYMFixedHeatStencil,
    diffusion::_AYHYMHeatDiffusion,
    substeps::_AYHYMHeatSubsteps,
)
    links, limits = stencil.links, diffusion.maximum_transfer
    inverse_volume = diffusion.inverse_volume
    z = zero(_CompositeQ)
    current = copy(energy)
    # Each leaf holds its density from the start of its own substep. A face
    # acts at the finer leaf's substep starts with 1/m_face of its full-step
    # exchange and cap. The coarser leaf accumulates those transfers and
    # applies them at the end of its substep, which is the flux register.
    held = map(*, current, inverse_volume)
    pending = fill(z, length(energy))
    transfer = fill(z, length(energy))
    ticks = substeps.ticks
    for tick = 0:(ticks-1)
        for (count, members) in substeps.link_groups
            iszero(tick % (ticks ÷ count)) || continue
            for index in members
                link = links[index]
                limit = limits === nothing ? nothing : limits[index] / count
                exchange = link.exchange / count
                _ayhym_exchange_heat!(pending, held, link.left, link.right, exchange, limit)
            end
        end
        for (count, members) in substeps.leaf_groups
            iszero((tick + 1) % (ticks ÷ count)) || continue
            for index in members
                increment = pending[index]
                current[index] += increment
                transfer[index] += increment
                pending[index] = z
                current[index] >= z ||
                    throw(ArgumentError("adaptive Yee diffusion substep produced negative energy"))
                held[index] = current[index] * inverse_volume[index]
            end
        end
    end
    all(iszero, pending) ||
        throw(ArgumentError("adaptive Yee subcycled electron diffusion left an unapplied transfer"))
    return _ayhym_finish_heat_transfer!(energy, transfer)
end

function _ayhym_subcycle_heat!(
    energy::Vector{_CompositeQ},
    ::_AYHYMSpitzerHeatStencil,
    diffusion::_AYHYMHeatDiffusion,
    substeps::_AYHYMHeatSubsteps,
)
    throw(ArgumentError("adaptive Yee diffusion substeps require a fixed face diffusivity"))
end

function _ayhym_diffuse_heat!(
    energy::Vector{_CompositeQ},
    diffusion::_AYHYMHeatDiffusion{S},
    coupling,
    magnetic,
) where {S<:Union{_AYHYMFixedHeatStencil,_AYHYMSpitzerHeatStencil}}
    substeps = diffusion.substeps
    substeps === nothing ||
        return _ayhym_subcycle_heat!(energy, diffusion.stencil, diffusion, substeps)
    density = map(*, energy, diffusion.inverse_volume)
    transfer = fill(zero(_CompositeQ), length(energy))
    limits = diffusion.maximum_transfer
    for (i, link) in enumerate(_ayhym_heat_links(diffusion.stencil, density))
        limit = limits === nothing ? nothing : limits[i]
        _ayhym_exchange_heat!(transfer, density, link.left, link.right, link.exchange, limit)
    end
    return _ayhym_finish_heat_transfer!(energy, transfer)
end

function _ayhym_heat_magnetic_direction(fan, magnetic)
    z = zero(_CompositeQ)
    integral = (z, z, z)
    for tet in fan
        centroid = ntuple(d -> sum(point -> point[d], tet.points) / 4, Val(3))
        flux = map(row -> _ayt_incidence_sum(row, magnetic), tet.magnetic)
        # The affine RT basis integrates at the centroid. The tetrahedron
        # volume cancels its factor in the pointwise reconstruction.
        contribution = ntuple(d -> _ayc_magnetic_numerator(tet, centroid, flux, d), Val(3))
        integral = map(+, integral, contribution)
    end
    # The shared factor 1/3 and the leaf volume cancel on normalization.
    magnitude = maximum(abs, integral)
    iszero(magnitude) && return nothing
    return map(value -> value / magnitude, integral)
end

_ayhym_aligned_exchange(::_CompositeQ, bound, cap_squared, left, right) = bound

function _ayhym_aligned_exchange(law::_AYHYMHeatSpitzer, bound, cap_squared, left, right)
    left == right && return zero(_CompositeQ)
    # Translated overlaps join two cell averages without a shared Cartesian
    # face. Each endpoint supplies half the temperature sample for the link.
    temperature = (left + right) / 2
    coefficient = _ayhym_spitzer_diffusivity(temperature, law, cap_squared)
    return coefficient == law.maximum_diffusivity ? bound :
           bound * coefficient / law.maximum_diffusivity
end

function _ayhym_diffuse_heat!(
    energy::Vector{_CompositeQ},
    diffusion::_AYHYMHeatDiffusion{S},
    coupling,
    magnetic,
) where {S<:_AYHYMAlignedHeatStencil}
    stencil = diffusion.stencil
    parallel = stencil.diffusivity.parallel_diffusivity
    cap_squared = parallel isa _AYHYMHeatSpitzer ? _ayhym_spitzer_cap_squared(parallel) : nothing
    mesh = coupling.mesh
    density = map(*, energy, diffusion.inverse_volume)
    z = zero(_CompositeQ)
    transfer = fill(z, length(energy))
    incident = fill(z, length(energy))
    for left in eachindex(energy)
        direction = _ayhym_heat_magnetic_direction(coupling.tetrahedra[left], magnetic)
        direction === nothing && continue
        displacement = map(value -> stencil.diffusivity.displacement * value, direction)
        maximum_exchange_per_volume =
            stencil.maximum_exchange_per_volume / _ayc_dot(direction, direction)
        limit_per_volume = stencil.limit_per_volume
        # Each sign owns half the area and conductance, including when the
        # positive and negative images coincide on the periodic domain.
        for translation in (displacement, map(-, displacement))
            shifts = _ayhym_heat_translation_images(stencil.periods, translation)
            _ayhym_foreach_translated_heat_overlap(
                mesh,
                stencil.periods,
                shifts,
                left,
            ) do right, overlap
                bound = maximum_exchange_per_volume * overlap
                incident[left] += bound
                incident[right] += bound
                incident[left] <= mesh.volumes[left] && incident[right] <= mesh.volumes[right] ||
                    throw(
                        ArgumentError(
                            "adaptive Yee fixed dt exceeds the field-aligned electron diffusion positivity limit",
                        ),
                    )
                exchange = _ayhym_aligned_exchange(
                    parallel,
                    bound,
                    cap_squared,
                    density[left],
                    density[right],
                )
                iszero(exchange) && return nothing
                limit = limit_per_volume === nothing ? nothing : limit_per_volume * overlap
                _ayhym_exchange_heat!(transfer, density, left, right, exchange, limit)
            end
        end
    end
    return _ayhym_finish_heat_transfer!(energy, transfer)
end

function _ayhym_advance_heat(
    energy::Vector{_CompositeQ},
    solved,
    coupling,
    diffusion,
    resistive::Bool,
    external_heat::Union{Nothing,_AYHYMExternalHeat},
    dt,
    step::Int,
)
    accepted, updated = if resistive
        deposited = get(solved, :leaf_joule_work, nothing)
        deposited isa Vector{_CompositeQ} && length(deposited) == length(energy) ||
            throw(ArgumentError("adaptive Yee hybrid accepted step lacks its leaf Joule work"))
        joule = deposited::Vector{_CompositeQ}
        joule, map(+, energy, joule)
    else
        fill(zero(_CompositeQ), length(energy)), copy(energy)
    end
    _ayhym_add_external_heat!(updated, external_heat, dt, step)
    transfer =
        diffusion === nothing ? nothing :
        _ayhym_diffuse_heat!(updated, diffusion, coupling, solved.magnetic)
    transfer === nothing || _ayhym_shorten_heat!(updated, transfer, 2 * precision(typeof(dt)))
    return (energy = updated, deposited = accepted, previous = energy), transfer
end

# Every diffusion law multiplies exact energies by new rational factors. Store
# bounded energies and report the transfers that lead to them.
function _ayhym_shorten_heat!(energy, transfer, bits)
    opening = map(-, energy, transfer)
    _shorten_conservatively!(energy, map(!iszero, transfer), bits)
    map!(-, transfer, energy, opening)
    return transfer
end

function _ayhym_adiabatic_heating(solved, coupling::AdaptiveYeeCoupling{T}, source, step) where {T}
    adiabatic = get(solved, :electron_adiabatic, nothing)
    adiabatic === nothing && return nothing
    ohmic = get(solved, :ohmic, nothing)
    source === nothing && ohmic === nothing && return nothing
    z = zero(_CompositeQ)
    leaf_external = fill(z, length(coupling.mesh.volumes))
    if source !== nothing && step !== nothing
        _ayhym_add_external_heat!(leaf_external, source, solved.receipt.dt, step)
    end
    joule = if ohmic === nothing
        nothing
    else
        ledger = get(solved, :leaf_joule_work, nothing)
        ledger isa Vector{_CompositeQ} &&
            length(ledger) == length(leaf_external) &&
            all(x -> isfinite(x) && x >= z, ledger) &&
            sum(ledger) == ohmic.joule_work || throw(
            ArgumentError("adaptive Yee adiabatic heater lacks its accepted leaf Joule work"),
        )
        ledger
    end
    leaf_heat = joule === nothing ? leaf_external : map(+, joule, leaf_external)
    nodal_heat = fill(z, length(adiabatic.nodal_volume))
    entropy_after = copy(adiabatic.entropy_after)
    deposited = sum(leaf_heat; init = z)
    if !iszero(deposited)
        heat_density = map(/, leaf_heat, coupling.mesh.volumes)
        _ayhy_each_nodal_volume(coupling) do leaf, node, weight
            density = heat_density[leaf]
            iszero(density) || (nodal_heat[node] += density * weight)
        end
    end
    all(>=(z), nodal_heat) && sum(nodal_heat; init = z) == deposited ||
        throw(ArgumentError("adaptive Yee Whitney heater projection does not conserve heat"))
    stored_gain = z
    for i in eachindex(nodal_heat)
        heat = nodal_heat[i]
        iszero(heat) && continue
        original, volume = adiabatic.entropy_after[i], adiabatic.nodal_volume[i]
        old_square = original^2
        # Mesh precision would lose a weak source or round it up at every step.
        stored = _rational_sqrt(old_square + 2 * volume * heat, 2 * precision(T))
        isfinite(_from_exact(T, stored)) ||
            throw(ArgumentError("adaptive Yee heated electron tracer exceeds finite grid range"))
        # A source below this resolution keeps the exact opening tracer.
        updated = max(original, stored)
        updated == original && continue
        entropy_after[i] = updated
        stored_gain += (updated^2 - old_square) / (2 * volume)
    end
    receipt = (
        leaf_heat,
        nodal_heat,
        entropy_after,
        adiabatic.energy_after,
        adiabatic.energy_after + stored_gain,
        stored_gain - deposited,
    )
    return joule === nothing ? _AYHYMAdiabaticHeatReceipt(receipt) :
           _AYHYMAdiabaticJouleReceipt((receipt..., joule, leaf_external))
end

function _ayhym_accepted_entropy(phase::_AdaptiveYeeHybridPhase)
    conduction = phase.electron_adiabatic_conduction
    conduction === nothing || return conduction.entropy_after
    heat = phase.electron_adiabatic_heat
    return heat === nothing ? phase.electron_adiabatic.entropy_after : heat.entropy_after
end

function _ayhym_phase(
    time::T,
    step::Int,
    solved,
    previous,
    electron_heat = nothing,
    electron_diffusion = nothing,
    electron_adiabatic_heat = nothing,
    electron_adiabatic_conduction = nothing,
) where {T}
    paths = Vector{_AYHYMPath}(undef, length(solved.orbits))
    for (i, orbit) in enumerate(solved.orbits)
        paths[i] = (;
            start = orbit.trajectory.start,
            finish = orbit.trajectory.finish,
            charge = orbit.trajectory.charge,
        )
    end
    deposited = solved.current
    current = (; deposited.charge_before, deposited.charge_after, deposited.impulse)
    charge_density = get(solved, :ion_charge_density, nothing)
    density = if charge_density === nothing
        nothing
    else
        live_charge = get(solved, :live_leaf_charge, nothing)
        charge_density isa Vector{_CompositeQ} && live_charge isa Vector{_CompositeQ} || throw(
            ArgumentError("adaptive Yee hybrid solution has invalid path density storage"),
        )
        (ion_charge_density = charge_density, live_leaf_charge = live_charge)
    end
    return _AdaptiveYeeHybridPhase{T}(
        time,
        step,
        solved.magnetic,
        solved.electric,
        solved.ions,
        paths,
        current,
        iszero(solved.receipt.dt) ? nothing : solved.receipt,
        previous,
        density,
        get(solved, :ohmic, nothing),
        electron_heat,
        electron_diffusion,
        get(solved, :electron_pressure, nothing),
        get(solved, :electron_adiabatic, nothing),
        electron_adiabatic_heat,
        electron_adiabatic_conduction,
        get(solved, :ion_substeps, nothing),
        get(solved, :ion_exchange, nothing),
    )
end

function AdaptiveYeeHybridPIC(
    mesh::CartesianAMRHierarchy{3,T},
    magnetic::AbstractVector,
    ions::AbstractVector,
    ion_charge_density;
    dt::_AycScalar,
    edge_atol::_AycScalar,
    face_atol::_AycScalar,
    position_atol::_AycScalar,
    velocity_atol::_AycScalar,
    max_iterations::Integer,
    max_orbit_iterations::Integer,
    resistivity = nothing,
    electron_heat = nothing,
    electron_diffusivity::Union{Nothing,_AYHYMHeatDiffusivityInput,AbstractVector,NamedTuple} = nothing,
    electron_heat_flux_cap::Union{Nothing,_AycScalar} = nothing,
    electron_heat_power_density::Union{Nothing,_AycScalar,AbstractArray{<:Real,3}} = nothing,
    electron_heat_envelope = nothing,
    electron_heat_sources = nothing,
    electron_pressure = nothing,
    electron_entropy::Union{Nothing,AbstractVector} = nothing,
    electron_diffusion_substeps = nothing,
    ion_substeps::Union{Nothing,Integer} = nothing,
    legacy_numbering::Bool = false,
) where {T}
    _amv_mode(T)
    all(mesh.periodic_axes) ||
        throw(ArgumentError("adaptive Yee hybrid model requires all axes to be periodic"))
    stored_dt = _ayhym_duration(T, dt)
    stored_dt > 0 || throw(ArgumentError("adaptive Yee hybrid model requires positive fixed dt"))
    substeps = _ayhym_heat_substep_policy(electron_diffusion_substeps)
    substeps !== nothing &&
        electron_diffusivity isa NamedTuple &&
        throw(ArgumentError("adaptive Yee diffusion substeps require a fixed face diffusivity"))
    coupling = AdaptiveYeeCoupling(mesh; legacy_numbering)
    operator = AdaptiveYeeHallInduction{T}(coupling; resistivity)
    heat = _ayhym_initial_heat(operator, electron_heat)
    flux_cap = _ayhym_heat_flux_cap(electron_heat_flux_cap)
    diffusion = if electron_entropy !== nothing
        nothing
    elseif substeps === nothing
        _ayhym_heat_diffusion(coupling.mesh, stored_dt, electron_diffusivity, flux_cap)
    else
        _ayhym_heat_diffusion(coupling.mesh, stored_dt, electron_diffusivity, flux_cap; substeps)
    end
    conduction = if electron_entropy === nothing
        nothing
    else
        _ayhym_adiabatic_conduction(coupling, stored_dt, electron_diffusivity, flux_cap, substeps)
    end
    external_heat = if electron_heat_sources === nothing
        heat_envelope = _ayhym_heat_envelope(electron_heat_envelope, T)
        _ayhym_external_heating(
            coupling.mesh,
            stored_dt,
            electron_heat_power_density,
            heat_envelope,
        )
    else
        electron_heat_power_density === nothing && electron_heat_envelope === nothing || throw(
            ArgumentError("adaptive Yee heat sources and single-source keywords are exclusive"),
        )
        _ayhym_heat_source_schedule(coupling.mesh, stored_dt, T, electron_heat_sources)
    end
    diffusion !== nothing &&
        heat === nothing &&
        throw(ArgumentError("adaptive Yee electron diffusion requires an electron heat reservoir"))
    external_heat !== nothing &&
        heat === nothing &&
        electron_entropy === nothing &&
        throw(ArgumentError("adaptive Yee external power requires an electron heat reservoir"))
    heat !== nothing &&
        diffusion === nothing &&
        external_heat === nothing &&
        operator._resistivity === nothing &&
        throw(ArgumentError("adaptive Yee heat requires resistivity, diffusion or external power"))
    density = _ayhym_density(ion_charge_density, length(operator.topology.addresses))
    coefficient = _ayhy_pressure_coefficient(electron_pressure)
    coefficient === nothing ||
        heat === nothing ||
        throw(ArgumentError("adaptive Yee barotropic pressure uses its own electron energy"))
    if electron_entropy !== nothing
        coefficient === nothing && heat === nothing || throw(
            ArgumentError("adaptive Yee adiabatic pressure requires its own electron reservoir"),
        )
    end
    pressure = _ayhym_build_pressure(operator, coupling, density, coefficient)
    pressure_input = electron_entropy === nothing ? pressure : electron_entropy
    ion_cap = if ion_substeps === nothing
        nothing
    else
        density isa AdaptiveYeePathIonDensity ||
            throw(ArgumentError("adaptive Yee local ions require path ion density"))
        cap = _require_positive_intlike("adaptive Yee ion_substeps", ion_substeps)
        _ayhy_local_ion_schedule(coupling, stored_dt, cap)
        cap
    end
    initial = _ayhy_step(
        operator,
        coupling,
        magnetic,
        ions,
        density,
        zero(T),
        pressure_input;
        edge_atol,
        face_atol,
        position_atol,
        velocity_atol,
        max_iterations,
        max_orbit_iterations,
        leaf_joule_work = electron_entropy !== nothing && operator._resistivity !== nothing,
        ion_substeps = ion_cap,
    )
    controls = (;
        edge_atol = _exact_rational(edge_atol),
        face_atol = _exact_rational(face_atol),
        position_atol = _exact_rational(position_atol),
        velocity_atol = _exact_rational(velocity_atol),
        max_iterations = Int(max_iterations),
        max_orbit_iterations = Int(max_orbit_iterations),
    )
    ion_cap === nothing || (controls = (; controls..., ion_substeps = ion_cap))
    adiabatic_heat = _ayhym_adiabatic_heating(initial, coupling, external_heat, nothing)
    conductive = _ayhym_conduct_adiabatic(initial, adiabatic_heat, conduction, false)
    phase = _ayhym_phase(
        zero(T),
        0,
        initial,
        nothing,
        heat,
        _ayhym_stationary_diffusion(diffusion),
        adiabatic_heat,
        conductive,
    )
    context = _AdaptiveYeeHybridContext(
        operator,
        coupling,
        density,
        phase,
        nothing,
        diffusion,
        external_heat,
        pressure,
        conduction,
    )
    return AdaptiveYeeHybridPIC{T,typeof(density)}(
        controls,
        stored_dt,
        Ref{_AdaptiveYeeHybridContext{T,typeof(density)}}(context),
        Threads.Atomic{Bool}(false),
    )
end

function _ayhym_acquire(model)
    Threads.atomic_cas!(model._busy, false, true) == false ||
        throw(ArgumentError("adaptive Yee hybrid model already has an active operation"))
    try
        _ayhym_validate_heat(model._state[].external_heat)
    catch
        _ayhym_release(model)
        rethrow()
    end
    return nothing
end

_ayhym_release(model) = (Threads.atomic_xchg!(model._busy, false); nothing)

_ayhym_build_pressure(operator, coupling, density, ::Nothing) = nothing
function _ayhym_build_pressure(operator, coupling, density, coefficient::_CompositeQ)
    operator._resistivity === nothing ||
        throw(ArgumentError("adaptive Yee barotropic pressure requires ideal Hall"))
    background = _ayhy_prepare_density(operator, density)
    return _ayhy_pressure_form(coupling, background, coefficient)
end

function _ayhym_solve(
    operator,
    coupling,
    density,
    controls,
    magnetic,
    ions,
    dt;
    heating = false,
    pressure = nothing,
)
    leaf_joule_work = (heating || pressure isa AbstractVector) && operator._resistivity !== nothing
    return _ayhy_step(
        operator,
        coupling,
        magnetic,
        ions,
        density,
        dt,
        pressure;
        controls...,
        leaf_joule_work,
    )
end

function _ayhym_advance(context::_AdaptiveYeeHybridContext, controls, stored_dt)
    old = context.phase
    next_time, next_step = _validated_step_clock(old.time, old.step, stored_dt)
    operator, coupling, density = context.operator, context.coupling, context.density
    heat, adiabatic = old.electron_heat, old.electron_adiabatic
    pressure_input = adiabatic === nothing ? context.pressure : _ayhym_accepted_entropy(old)
    solved = _ayhym_solve(
        operator,
        coupling,
        density,
        controls,
        old.magnetic,
        old.ions,
        stored_dt;
        heating = heat !== nothing,
        pressure = pressure_input,
    )
    solved.current.charge_before == old.current.charge_after ||
        throw(ArgumentError("adaptive Yee hybrid step does not start at its accepted charge"))
    if old.electron_pressure !== nothing
        pressure = get(solved, :electron_pressure, nothing)
        pressure isa _AdaptiveYeePressureReceipt &&
            pressure.energy_before == old.electron_pressure.energy_after ||
            throw(ArgumentError("adaptive Yee pressure step does not start at its accepted energy"))
    end
    if adiabatic !== nothing
        next = solved.electron_adiabatic
        next.entropy_before == pressure_input &&
            next.number_before == adiabatic.number_after &&
            next.energy_before == _ayhym_pressure_energy(old) ||
            throw(ArgumentError("adaptive Yee step does not start at its accepted adiabatic state"))
    end
    previous = (; old.magnetic, old.ions)
    diffusion, external_heat = context.diffusion, context.external_heat
    resistive = operator._resistivity !== nothing
    candidate_heat, transfer =
        heat === nothing ? (nothing, nothing) :
        _ayhym_advance_heat(
            heat.energy,
            solved,
            coupling,
            diffusion,
            resistive,
            external_heat,
            stored_dt,
            next_step,
        )
    adiabatic_heat = _ayhym_adiabatic_heating(solved, coupling, external_heat, next_step)
    conduction = context.adiabatic_conduction
    conductive = _ayhym_conduct_adiabatic(solved, adiabatic_heat, conduction, true)
    candidate = _ayhym_phase(
        next_time,
        next_step,
        solved,
        previous,
        candidate_heat,
        transfer,
        adiabatic_heat,
        conductive,
    )
    return _AdaptiveYeeHybridContext(
        operator,
        coupling,
        density,
        candidate,
        nothing,
        diffusion,
        external_heat,
        context.pressure,
        conduction,
    )
end

function step!(model::AdaptiveYeeHybridPIC{T}, dt::_AycScalar = model.dt) where {T}
    _ayhym_acquire(model)
    try
        _amv_mode(T)
        stored_dt = _ayhym_duration(T, dt)
        iszero(stored_dt) && return model
        isequal(stored_dt, model.dt) ||
            throw(ArgumentError("adaptive Yee hybrid model requires its configured fixed dt"))
        candidate = _ayhym_advance(model._state[], model._controls, stored_dt)
        model._state[] = candidate
        return model
    finally
        _ayhym_release(model)
    end
end

function _ayhym_phase_data(s)
    state = (; s.time, s.step, s.magnetic, s.electric, s.ions, s.paths, s.current, s.receipt)
    s.ion_substeps === nothing || (state = (; state..., s.ion_substeps))
    density = s.density
    density === nothing || (state = (; state..., density...))
    s.ohmic === nothing || (state = (; state..., s.ohmic))
    s.ion_exchange === nothing || (state = (; state..., s.ion_exchange))
    s.electron_heat === nothing || (state = (; state..., s.electron_heat))
    s.electron_diffusion === nothing || (state = (; state..., s.electron_diffusion))
    s.electron_pressure === nothing || (state = (; state..., s.electron_pressure))
    s.electron_adiabatic === nothing || (state = (; state..., s.electron_adiabatic))
    s.electron_adiabatic_heat === nothing || (state = (; state..., s.electron_adiabatic_heat))
    conduction = s.electron_adiabatic_conduction
    return conduction === nothing ? state : (; state..., s.electron_adiabatic_conduction)
end

function _ayhym_step_electron_flow(operator, coupling, density, phase, work_field)
    phase.receipt === nothing && return nothing
    electric = work_field === nothing ? phase.electric : work_field
    return _ayhy_electron_flow(
        operator,
        coupling,
        density,
        phase.previous.magnetic,
        phase.magnetic,
        phase.current,
        phase.receipt.dt,
        electric,
    )
end

function _ayhym_origin_electron_flow(mesh::CartesianAMRHierarchy{3,T}, origin, work_field) where {T}
    origin.phase.receipt === nothing && return nothing
    config = origin.configuration
    coupling = AdaptiveYeeCoupling(
        _camr_rebuild(mesh, config.refinements);
        legacy_numbering = _ayt_legacy_record(config),
    )
    operator =
        AdaptiveYeeHallInduction{T}(coupling; resistivity = get(config, :resistivity, nothing))
    density = AdaptiveYeePathIonDensity(config.background_charge_density)
    return _ayhym_step_electron_flow(operator, coupling, density, origin.phase, work_field)
end

"""
    adaptive_yee_hybrid_state(model; electron_flow=false, electron_work_field=nothing)

Return a detached snapshot of the accepted fields, ions, charge and signed work.
With path ion density, `electron_flow=true` includes the accepted electron
number transport. At a remesh boundary the physical interval belongs to
`last_physical_electron_flow` on the original mesh. Supply an optional
`electron_work_field` on that physical interval's mesh to evaluate its exact
ion, magnetic and electron work. An unstepped state has no flow interval.
"""
function adaptive_yee_hybrid_state(
    model::AdaptiveYeeHybridPIC;
    electron_flow::Bool = false,
    electron_work_field::Union{Nothing,AbstractVector} = nothing,
)
    _ayhym_acquire(model)
    try
        context = model._state[]
        state = (; model.dt, _ayhym_phase_data(context.phase)...)
        flow_requested = electron_flow || electron_work_field !== nothing
        if flow_requested
            context.density isa AdaptiveYeePathIonDensity ||
                throw(ArgumentError("adaptive Yee electron flow requires path ion density"))
            flow = _ayhym_step_electron_flow(
                context.operator,
                context.coupling,
                context.density,
                context.phase,
                electron_work_field,
            )
            state = (; state..., electron_flow = flow)
        end
        source = context.external_heat
        if source !== nothing
            external = _ayhym_external_heat_state(source, model.dt, state.step)
            state = (; state..., electron_external_heat = external)
        end
        diffusion = context.diffusion
        schedule = diffusion === nothing ? nothing : diffusion.substeps
        if schedule !== nothing
            state = (; state..., electron_diffusion_substeps = copy(schedule.counts))
        end
        remesh = context.remesh
        remesh === nothing && return deepcopy(state)
        pending = (;
            state...,
            remesh.mesh_work,
            last_regrid = _ayhym_regrid_report(remesh.last),
            last_physical_receipt = remesh.origin.phase.receipt,
            physical_refinements = remesh.origin.configuration.refinements,
        )
        if flow_requested
            flow = _ayhym_origin_electron_flow(
                context.coupling.mesh,
                remesh.origin,
                electron_work_field,
            )
            pending = (; pending..., last_physical_electron_flow = flow)
        end
        local_ions = get(remesh.origin.phase, :ion_substeps, nothing)
        if local_ions !== nothing && remesh.origin.phase.receipt !== nothing
            pending = (;
                pending...,
                last_physical_ion_substeps = local_ions,
                last_physical_ion_paths = remesh.origin.phase.paths,
            )
        end
        ohmic = get(remesh.origin.phase, :ohmic, nothing)
        ohmic === nothing || (pending = (; pending..., last_physical_ohmic = ohmic))
        exchange = get(remesh.origin.phase, :ion_exchange, nothing)
        exchange === nothing || (pending = (; pending..., last_physical_ion_exchange = exchange))
        heat = get(remesh.origin.phase, :electron_heat, nothing)
        heat === nothing || (pending = (; pending..., last_physical_electron_heat = heat))
        pressure_work = remesh.pressure_mesh_work
        if pressure_work !== nothing
            pending = (;
                pending...,
                remesh.pressure_mesh_work,
                coupled_mesh_work = remesh.mesh_work + pressure_work,
            )
            if context.phase.electron_adiabatic === nothing
                old_pressure = remesh.origin.phase.electron_pressure
                pending = (; pending..., last_physical_electron_pressure = old_pressure)
            else
                old_adiabatic = remesh.origin.phase.electron_adiabatic
                pending = (; pending..., last_physical_electron_adiabatic = old_adiabatic)
                old_heater = get(remesh.origin.phase, :electron_adiabatic_heat, nothing)
                if old_heater !== nothing
                    pending = (; pending..., last_physical_electron_adiabatic_heat = old_heater)
                end
                old_conduction = get(remesh.origin.phase, :electron_adiabatic_conduction, nothing)
                if old_conduction !== nothing
                    pending =
                        (; pending..., last_physical_electron_adiabatic_conduction = old_conduction)
                end
            end
        end
        transfer = get(remesh.origin.phase, :electron_diffusion, nothing)
        return deepcopy(
            transfer === nothing ? pending :
            (; pending..., last_physical_electron_diffusion = transfer),
        )
    finally
        _ayhym_release(model)
    end
end

include("adaptive_yee_hybrid_regrid.jl")
