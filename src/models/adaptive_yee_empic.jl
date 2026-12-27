struct _AdaptiveYeeWallEvent{T<:Union{Float32,Float64}}
    population::Int
    particle::Int
    parameter::_CompositeQ
    sides::NTuple{3,Int8}
    incoming_normal::NTuple{3,T}
end

struct _AdaptiveYeeRestitutionEvent
    population::Int
    particle::Int
    parameter::_CompositeQ
    sides::NTuple{3,Int8}
    incoming_normal::_AdaptiveYeePoint
end

struct _AdaptiveYeeThermalEvent{T<:Union{Float32,Float64}}
    population::Int
    particle::Int
    parameter::_CompositeQ
    sides::NTuple{3,Int8}
    point::_AdaptiveYeePoint
    incoming::NTuple{3,T}
    outgoing::NTuple{3,T}
end

struct _AdaptiveYeeMixedWallEvent
    population::Int
    particle::Int
    parameter::_CompositeQ
    sides::NTuple{3,Int8}
    point::_AdaptiveYeePoint
    incoming::_AdaptiveYeePoint
    outgoing::_AdaptiveYeePoint

    function _AdaptiveYeeMixedWallEvent(
        population::Int,
        particle::Int,
        parameter::_CompositeQ,
        sides::NTuple{3,Int8},
        point::_AdaptiveYeePoint,
        incoming::_AdaptiveYeePoint,
        outgoing::_AdaptiveYeePoint,
    )
        return new(population, particle, parameter, sides, point, incoming, outgoing)
    end
end

const _AdaptiveYeeRestitutionFace = @NamedTuple{law::Symbol, coefficient::_CompositeQ}
const _AdaptiveYeeRoughFace =
    @NamedTuple{law::Symbol, coefficient::_CompositeQ, tangential::_CompositeQ}
const _AdaptiveYeeThermalFace = @NamedTuple{law::Symbol, temperature::_AdaptiveYeePoint}
const _AdaptiveYeeSheathFace =
    @NamedTuple{law::Symbol, temperature::_AdaptiveYeePoint, wall_potential::_CompositeQ}
const _AdaptiveYeeMixedWallFace = Union{
    Nothing,
    Symbol,
    _AdaptiveYeeRestitutionFace,
    _AdaptiveYeeRoughFace,
    _AdaptiveYeeThermalFace,
    _AdaptiveYeeSheathFace,
}
const _AdaptiveYeeMixedWalls = NTuple{3,NTuple{2,_AdaptiveYeeMixedWallFace}}

struct _AdaptiveYeeCaptureEvent{T<:Union{Float32,Float64}}
    population::Int
    particle::Int
    parameter::_CompositeQ
    sides::NTuple{3,Int8}
    start::NTuple{3,T}
    point::_AdaptiveYeePoint
    incoming::NTuple{3,T}
    id::UInt64
    tag::UInt32
    weight::T
end

struct _AdaptiveYeeCaptureAmounts
    charge::_CompositeQ
    momentum::_AdaptiveYeePoint
    energy::_CompositeQ
end

function _aep_zero_capture_amounts()
    z = zero(_CompositeQ)
    return _AdaptiveYeeCaptureAmounts(z, (z, z, z), z)
end

struct _AdaptiveYeeCaptureState
    sites::Dict{_AdaptiveYeePoint,_CompositeQ}
    charge::Vector{_CompositeQ}
    initial_counts::Vector{Int}
    initial_charge::Vector{_CompositeQ}
    counts::Vector{Int}
    population_charge::Vector{_CompositeQ}
    faces::Matrix{_AdaptiveYeeCaptureAmounts}
end

struct _AdaptiveYeeEmissionEvent{T<:Union{Float32,Float64}}
    population::Int
    id::UInt64
    tag::UInt32
    weight::T
    point::NTuple{3,T}
    velocity::NTuple{3,T}
end

struct _AdaptiveYeeEmissionState{T<:Union{Float32,Float64}}
    seed_last_id::UInt64
    last_id::UInt64
    counts::Vector{Int}
    charge::Vector{_CompositeQ}
    faces::Matrix{_AdaptiveYeeCaptureAmounts}
    opening_step::Int
    opening::Vector{_AdaptiveYeeEmissionEvent{T}}
end

struct _AdaptiveYeeThermalPatch{T}
    bounds::NTuple{2,NTuple{2,_CompositeQ}}
    widths::NTuple{2,_CompositeQ}
    interior::NTuple{2,NTuple{2,T}}
    area::_CompositeQ
end

const _AEP_THERMAL_SOURCE_KEYS =
    (:population, :axis, :side, :flux, :weight, :temperature, :drift, :tag)
const _AdaptiveYeeInflowFlux = Union{_CompositeQ,_YeeLinearThermalFlux}
const _AdaptiveYeeInflowValues{T,N} = Union{NTuple{N,T},_YeeThermalOpeningProfile{T,N}}
const _AdaptiveYeeThermalSource{T} = NamedTuple{
    _AEP_THERMAL_SOURCE_KEYS,
    <:Tuple{
        Int,
        Int,
        Int,
        _AdaptiveYeeInflowFlux,
        T,
        _AdaptiveYeeInflowValues{T,3},
        _AdaptiveYeeInflowValues{T,2},
        UInt32,
    },
}
const _AdaptiveYeePatchedThermalSource{T} = NamedTuple{
    (_AEP_THERMAL_SOURCE_KEYS..., :patch),
    <:Tuple{
        Int,
        Int,
        Int,
        _AdaptiveYeeInflowFlux,
        T,
        _AdaptiveYeeInflowValues{T,3},
        _AdaptiveYeeInflowValues{T,2},
        UInt32,
        _AdaptiveYeeThermalPatch{T},
    },
}
const _AdaptiveYeeThermalChannel{T} =
    Union{_AdaptiveYeeThermalSource{T},_AdaptiveYeePatchedThermalSource{T}}

struct _AdaptiveYeeThermalInflow{T}
    seed::UInt64
    max_births::Int
    sources::Tuple{Vararg{_AdaptiveYeeThermalChannel{T}}}
    capacities::Union{Nothing,Tuple{Vararg{Union{Nothing,Int}}}}
end

struct _AdaptiveYeeOpeningBatch{T<:Union{Float32,Float64}}
    prescribed::Int
    rows::Vector{_AdaptiveYeeEmissionEvent{T}}
end

struct _AdaptiveYeeOpeningTrace{T<:Union{Float32,Float64}}
    first_step::Int
    batches::Vector{_AdaptiveYeeOpeningBatch{T}}
end

const _AdaptiveYeeWallEvents{T<:Union{Float32,Float64}} = Union{
    Vector{_AdaptiveYeeWallEvent{T}},
    Vector{_AdaptiveYeeRestitutionEvent},
    Vector{_AdaptiveYeeThermalEvent{T}},
    Vector{_AdaptiveYeeMixedWallEvent},
    Vector{_AdaptiveYeeCaptureEvent{T}},
}
const _AdaptiveYeeFaceVectors = NTuple{3,NTuple{2,_AdaptiveYeePoint}}

struct _AdaptiveYeeRegridReport{T<:Union{Float32,Float64}}
    time::T
    step::Int
    before_refinements::Tuple
    after_refinements::Tuple
    field_before::_CompositeQ
    field_transferred::_CompositeQ
    field_corrected::_CompositeQ
    field_after::_CompositeQ
end

struct _AdaptiveYeeSubstepReport{T<:Union{Float32,Float64}}
    current_work::_CompositeQ
    roundoff_work::_CompositeQ
    kinetic_change::_CompositeQ
    wall_events::_AdaptiveYeeWallEvents{T}
    wall_endpoints::Vector{T}
end

struct _AdaptiveYeeSubcycleReport{T<:Union{Float32,Float64}}
    field::_AdaptiveMaxwellSubcycleReport{T}
    kinetic_before::_CompositeQ
    kinetic_after::_CompositeQ
    regrid_count::Int
    mesh_work::_CompositeQ
    inner::Vector{_AdaptiveYeeSubstepReport{T}}
end

struct _AdaptiveYeeOhmicRemesh
    physical::NamedTuple
    meshes::Vector{Tuple}

    _AdaptiveYeeOhmicRemesh(physical::NamedTuple, meshes::Vector{Tuple}) = new(physical, meshes)
end

const _AdaptiveYeeMultirateInterval =
    @NamedTuple{current_work::_CompositeQ, kinetic_change::_CompositeQ}

const _AdaptiveYeeMultirateLedger =
    @NamedTuple{splitting::_CompositeQ, rounding::_CompositeQ, current::_CompositeQ}

const _AdaptiveYeeWallFaceValues = NTuple{3,NTuple{2,_CompositeQ}}
const _AdaptiveYeeReflectingWallWork = @NamedTuple{
    wall_contact_count::Int,
    wall_impulse::_AdaptiveYeeWallFaceValues,
    wall_work::_CompositeQ,
    wall_work_by_face::_AdaptiveYeeWallFaceValues,
    wall_velocity_roundoff_work::_CompositeQ,
}

struct _AdaptiveYeeMultirateWallInterval{T<:Union{Float32,Float64}}
    events::Union{Vector{_AdaptiveYeeWallEvent{T}},Vector{_AdaptiveYeeRestitutionEvent}}
    work::_AdaptiveYeeReflectingWallWork
end

const _AdaptiveYeeDiffuseWallWork = @NamedTuple{
    wall_contact_count::Int,
    wall_vector_impulse::_AdaptiveYeeFaceVectors,
    wall_heat_by_face::_AdaptiveYeeWallFaceValues,
    wall_mechanical_energy_by_face::_AdaptiveYeeWallFaceValues,
    wall_work::_CompositeQ,
    wall_work_by_face::_AdaptiveYeeWallFaceValues,
    wall_velocity_roundoff_work::_CompositeQ,
}

struct _AdaptiveYeeMultirateDiffuseInterval{T<:Union{Float32,Float64}}
    events::Union{Vector{_AdaptiveYeeThermalEvent{T}},Vector{_AdaptiveYeeMixedWallEvent}}
    work::_AdaptiveYeeDiffuseWallWork
end

struct _AdaptiveYeeMultirateOpening{T<:Union{Float32,Float64}}
    electric::Vector{T}
    magnetic::Vector{T}
    particles::Vector{_ElectrostaticHostParticle{3,T}}
    intervals::Vector{_AdaptiveYeeMultirateInterval}
    work::_AdaptiveMaxwellMultirateWork
    ledger::_AdaptiveYeeMultirateLedger
    wall_intervals::Union{
        Nothing,
        Vector{_AdaptiveYeeMultirateWallInterval{T}},
        Vector{_AdaptiveYeeMultirateDiffuseInterval{T}},
    }

    function _AdaptiveYeeMultirateOpening(
        electric::Vector{T},
        magnetic::Vector{T},
        particles::Vector{_ElectrostaticHostParticle{3,T}},
        intervals::Vector{_AdaptiveYeeMultirateInterval},
        work::_AdaptiveMaxwellMultirateWork,
        ledger::_AdaptiveYeeMultirateLedger,
        wall_intervals::Union{
            Nothing,
            Vector{_AdaptiveYeeMultirateWallInterval{T}},
            Vector{_AdaptiveYeeMultirateDiffuseInterval{T}},
        },
    ) where {T<:Union{Float32,Float64}}
        return new{T}(electric, magnetic, particles, intervals, work, ledger, wall_intervals)
    end
end

# Keep the last physical macro before a sequence of transfers once, even
# when adapt! changes the mesh repeatedly without advancing time.
struct _AdaptiveYeeMultirateRemesh{T}
    origin::NamedTuple
    entries::Vector{_AdaptiveMaxwellRetiming{T}}
    first_transfer::Int
    opening::NamedTuple
end

mutable struct _AdaptiveYeeMultirate{T<:Union{Float32,Float64}}
    const levels::Vector{_AdaptiveMaxwellLevel}
    const dt::T
    const fast_dt::T
    const substeps::Int
    const limit::Int
    remesh::Union{Nothing,_AdaptiveYeeMultirateRemesh{T}}
    initial_energy::_CompositeQ
    splitting_work::_CompositeQ
    rounding_work::_CompositeQ
    current_work::_CompositeQ
    latest::Union{Nothing,_AdaptiveYeeMultirateOpening{T}}

    function _AdaptiveYeeMultirate(
        levels::Vector{_AdaptiveMaxwellLevel},
        dt::T,
        fast_dt::Union{Float32,Float64},
        substeps::Int,
        limit::Int,
    ) where {T<:Union{Float32,Float64}}
        fast_dt isa T || throw(ArgumentError("adaptive EMPIC clock precisions differ"))
        z = zero(_CompositeQ)
        return new{T}(levels, dt, fast_dt, substeps, limit, nothing, z, z, z, z, nothing)
    end
end

"""
    AdaptiveYeeEMPIC(coupling, species; c=1, background_density=0,
                    permittivity=nothing, permeability=nothing, conductivity=nothing,
                    electric=nothing, magnetic=nothing, particle_boundary=:reject,
                    max_wall_contacts=4096, normal_restitution=((1, 1), (1, 1), (1, 1)),
                    wall_temperature=nothing, wall_seed=nothing, wall_velocity=nothing,
                    thermal_inflow=nothing, wall_laws=nothing, collector_faces=nothing,
                    multirate_dt=nothing, max_multirate_substeps=1024)

Own a CPU 3D3V nonrelativistic particle and electromagnetic state on an
adaptive Yee hierarchy. Positive relative permittivity and permeability take
scalars, Cartesian diagonal triples, or vectors of these in canonical leaf
order. Genuine diagonal media use the Whitney/RT fan mass and require zero
conductivity. Particles gather the physical E and B cochains. In isotropic
media, nonnegative conductivity drives separate material charge and midpoint
Joule work.
Periodic paths wind explicitly. The default requires strictly interior
PEC particle trajectories. The specular and restitution policies admit
closed-wall endpoints. Restitution coefficients give the lower and upper
face values for each axis. The thermal policy also admits wall endpoints
and samples a flux-weighted outgoing distribution. Set three temperature
components for each PEC face in lower/upper axis order and pass a wall seed.
Optional tangential wall velocities use the same face order and keep the
PEC planes fixed.
The mixed policy selects each face law with `wall_laws`. A restitution
face can include `tangential` in [0,1] for passive slip in the wall frame.
Rough and diffuse faces can prescribe tangential `wall_velocity`.
Use `(law=:sheath, temperature=(Tx, Ty, Tz), wall_potential=V)` to reflect
normal energies at or below `qV` and diffusely re-emit transmitted particles.
Periodic entries use `nothing`. At a grouped contact only the diffuse
faces supply thermal samples, and every touched normal stays constrained.
The capture policy stops drift at the first PEC contact, removes the particle,
and retains its signed charge on the collector surface. For capture or
open boundaries, `collector_faces` can select the collecting PEC faces with
lower/upper Boolean pairs in axis order. A flight that reaches any other
face in its first contact group rejects the step.
The open policy accepts prescribed emissions and optional thermal inflow
from the collector. Each thermal flux is constant or a piecewise-linear
profile `flux=(times=..., values=...)` that is zero outside its knots.
Set `patch=((a_lo,a_hi),(b_lo,b_hi))` on a source to restrict it to a
rectangle in ascending Cartesian tangential-axis order. The exact supplied
count uses the source area and launches as one cohort at each inner opening.
A source may set a nonnegative `capacity` in markers. Once a finite source
is configured, scheduled sources alone own the emission inventory.
The contact budget counts faces per step.
The field and particles commit at one synchronized phase that admits `regrid!`.
Set `multirate_dt` to use fine-interval particle trajectories and a dyadic
leaf-level Maxwell split with zero conductivity and synchronized regridding for
`:reject`, `:specular`, `:restitution`, `:thermal` or `:mixed` particle boundaries.
"""
mutable struct AdaptiveYeeEMPIC{T<:Union{Float32,Float64}}
    coupling::AdaptiveYeeCoupling{T}
    _sourced::AdaptiveMaxwellSourced{T}
    const background_density::_CompositeQ
    _background::Vector{_CompositeQ}
    const particle_boundary::Symbol
    const max_wall_contacts::Int
    const normal_restitution::NTuple{3,NTuple{2,_CompositeQ}}
    const wall_temperature::Union{Nothing,_AdaptiveYeeFaceVectors}
    const wall_seed::Union{Nothing,UInt64}
    const wall_velocity::Union{Nothing,_AdaptiveYeeFaceVectors}
    const wall_laws::Union{Nothing,_AdaptiveYeeMixedWalls}
    const collector_faces::Union{Nothing,NTuple{3,NTuple{2,Bool}}}
    const _thermal_inflow::Union{Nothing,_AdaptiveYeeThermalInflow{T}}
    _particles::Vector{_ElectrostaticHostParticle{3,T}}
    _candidate::Vector{_ElectrostaticHostParticle{3,T}}
    _wall_events::_AdaptiveYeeWallEvents{T}
    _candidate_wall_events::_AdaptiveYeeWallEvents{T}
    _capture::Union{Nothing,_AdaptiveYeeCaptureState}
    _emission::Union{Nothing,_AdaptiveYeeEmissionState{T}}
    _thermal_openings::Union{Nothing,_AdaptiveYeeOpeningTrace{T}}
    last_kinetic_change::_CompositeQ
    _regrid_count::Int
    _mesh_work::_CompositeQ
    _last_regrid::Union{Nothing,_AdaptiveYeeRegridReport{T}}
    _last_subcycle::Union{Nothing,_AdaptiveYeeSubcycleReport{T}}
    _ohmic_remesh::Union{Nothing,_AdaptiveYeeOhmicRemesh}
    _subcycle_stage::Union{Nothing,Vector{_ElectrostaticHostParticle{3,T}}}
    _multirate::Union{Nothing,_AdaptiveYeeMultirate{T}}
    const _busy::Threads.Atomic{Bool}

    function AdaptiveYeeEMPIC(
        coupling::AdaptiveYeeCoupling{T},
        species::AbstractVector;
        c = 1,
        background_density::_AycScalar = 0,
        permittivity = nothing,
        permeability = nothing,
        conductivity = nothing,
        electric = nothing,
        magnetic = nothing,
        particle_boundary::Symbol = :reject,
        max_wall_contacts::Integer = 4096,
        normal_restitution::NTuple{3,NTuple{2,_AycScalar}} = ((1, 1), (1, 1), (1, 1)),
        wall_temperature = nothing,
        wall_seed::Union{Nothing,Integer} = nothing,
        wall_velocity = nothing,
        thermal_inflow = nothing,
        wall_laws = nothing,
        collector_faces = nothing,
        multirate_dt = nothing,
        max_multirate_substeps::Integer = 1024,
    ) where {T}
        isfinite(background_density) ||
            throw(ArgumentError("adaptive EMPIC background density must be finite"))
        particle_boundary in
        (:reject, :specular, :restitution, :thermal, :mixed, :capture, :open) ||
            throw(ArgumentError("unsupported adaptive EMPIC particle boundary"))
        particle_boundary in (:capture, :open) &&
            all(coupling.topology.periodic_axes) &&
            throw(ArgumentError("adaptive EMPIC collection or emission requires a PEC face"))
        collector = _aep_collector_configuration(
            collector_faces,
            particle_boundary,
            coupling.topology.periodic_axes,
        )
        mixed_walls, mixed_seed = _aep_mixed_wall_configuration(
            wall_laws,
            wall_seed,
            particle_boundary,
            coupling.topology.periodic_axes,
        )
        temperatures, seed = if mixed_walls === nothing
            _aep_thermal_configuration(
                wall_temperature,
                wall_seed,
                particle_boundary,
                coupling.topology.periodic_axes,
            )
        else
            wall_temperature === nothing || throw(
                ArgumentError("adaptive EMPIC mixed wall temperatures belong to wall_laws"),
            )
            nothing, mixed_seed
        end
        velocities = _aep_wall_velocities(
            wall_velocity,
            particle_boundary,
            coupling.topology.periodic_axes,
            T,
        )
        mixed_walls === nothing || _aep_check_mixed_drift(mixed_walls, velocities)
        coefficients = _aep_wall_coefficients(
            normal_restitution,
            particle_boundary,
            coupling.topology.periodic_axes,
        )
        0 <= max_wall_contacts <= typemax(Int) ||
            throw(ArgumentError("adaptive EMPIC wall contact budget must be a nonnegative Int"))
        thermal = _aep_thermal_inflow_configuration(
            T,
            thermal_inflow,
            particle_boundary,
            coupling.topology,
        )
        density = _exact_rational(background_density)
        events = if particle_boundary === :thermal
            _AdaptiveYeeThermalEvent{T}[]
        elseif particle_boundary === :mixed
            _AdaptiveYeeMixedWallEvent[]
        elseif particle_boundary === :restitution
            _AdaptiveYeeRestitutionEvent[]
        elseif particle_boundary in (:capture, :open)
            _AdaptiveYeeCaptureEvent{T}[]
        else
            _AdaptiveYeeWallEvent{T}[]
        end
        sourced =
            AdaptiveMaxwellSourced(coupling.topology; c, permittivity, permeability, conductivity)
        multirate = _aep_multirate_configuration(
            sourced,
            particle_boundary,
            multirate_dt,
            max_multirate_substeps,
        )
        model = new{T}(
            coupling,
            sourced,
            density,
            _aep_background(coupling, density),
            particle_boundary,
            Int(max_wall_contacts),
            coefficients,
            temperatures,
            seed,
            velocities,
            mixed_walls,
            collector,
            thermal,
            _ElectrostaticHostParticle{3,T}[],
            _ElectrostaticHostParticle{3,T}[],
            events,
            similar(events),
            nothing,
            nothing,
            nothing,
            zero(_CompositeQ),
            0,
            zero(_CompositeQ),
            nothing,
            nothing,
            nothing,
            nothing,
            multirate,
            Threads.Atomic{Bool}(false),
        )
        return init!(model, species; electric, magnetic)
    end

    # A detached replay owner must use the saved mesh and the destination's
    # wall law. It receives the saved field phase directly, without invoking
    # an unrelated Poisson initialization on empty or nonneutral populations.
    function AdaptiveYeeEMPIC(
        template::AdaptiveYeeEMPIC{T},
        coupling::AdaptiveYeeCoupling{T},
        sourced::AdaptiveMaxwellSourced{T},
        mode::_AdaptiveYeeMultirate{T},
    ) where {T}
        z = zero(_CompositeQ)
        particles = _ElectrostaticHostParticle{3,T}[]
        return new{T}(
            coupling,
            sourced,
            template.background_density,
            _aep_background(coupling, template.background_density),
            template.particle_boundary,
            template.max_wall_contacts,
            template.normal_restitution,
            template.wall_temperature,
            template.wall_seed,
            template.wall_velocity,
            template.wall_laws,
            nothing,
            nothing,
            particles,
            similar(particles),
            similar(template._wall_events, 0),
            similar(template._wall_events, 0),
            nothing,
            nothing,
            nothing,
            z,
            0,
            z,
            nothing,
            nothing,
            nothing,
            nothing,
            mode,
            Threads.Atomic{Bool}(false),
        )
    end
end

function _aep_acquire(model)
    Threads.atomic_cas!(model._busy, false, true) == false ||
        throw(ArgumentError("adaptive EMPIC already has an active operation"))
    return nothing
end

_aep_release(model) = (Threads.atomic_xchg!(model._busy, false); nothing)

function maxwell_cfl(model::AdaptiveYeeEMPIC)
    _aep_acquire(model)
    try
        return maxwell_cfl(model._sourced)
    finally
        _aep_release(model)
    end
end

_aep_specular(model) = model.particle_boundary === :specular
_aep_restitution(model) = model.particle_boundary === :restitution
_aep_thermal(model) = model.particle_boundary === :thermal
_aep_mixed(model) = model.particle_boundary === :mixed
_aep_drifting_wall(model) = model.wall_velocity !== nothing
_aep_capture(model) = model.particle_boundary in (:capture, :open)
_aep_open(model) = model.particle_boundary === :open
_aep_wall_trace(model) = model.particle_boundary !== :reject
_aep_resident_wall_trace(model) = _aep_wall_trace(model) && !_aep_capture(model)
_aep_face_index(side) = side < 0 ? 1 : 2

function _aep_collector_configuration(faces, policy, periodic)
    faces === nothing && return nothing
    policy in (:capture, :open) ||
        throw(ArgumentError("collector_faces requires capture or open adaptive EMPIC"))
    faces isa NTuple{3,NTuple{2,Bool}} ||
        throw(ArgumentError("collector_faces requires Boolean lower/upper pairs in axis order"))
    for d = 1:3
        periodic[d] &&
            any(faces[d]) &&
            throw(ArgumentError("adaptive EMPIC periodic faces cannot collect particles"))
    end
    default = map(p -> (!p, !p), periodic)
    return faces == default ? nothing : faces
end

@inline function _aep_collecting_face(model, d, face)
    selection = model.collector_faces
    return selection === nothing ? !model.coupling.topology.periodic_axes[d] : selection[d][face]
end

function _aep_require_collecting_faces(model, sides)
    model.collector_faces === nothing && return nothing
    for d in eachindex(sides)
        side = sides[d]
        iszero(side) ||
            _aep_collecting_face(model, d, _aep_face_index(side)) ||
            throw(ArgumentError("adaptive EMPIC flight reached a PEC face outside collector_faces"))
    end
    return nothing
end

function _aep_wall_coefficients(coefficients, policy, periodic)
    return ntuple(3) do d
        map(coefficients[d]) do coefficient
            isfinite(coefficient) && 0 <= coefficient <= 1 ||
                throw(ArgumentError("adaptive EMPIC restitution coefficient is outside [0, 1]"))
            (policy === :restitution && !periodic[d]) ||
                isone(coefficient) ||
                throw(
                    ArgumentError(
                        "adaptive EMPIC nonunit restitution requires a conducting restitution face",
                    ),
                )
            _exact_rational(coefficient)
        end
    end
end

_aep_outgoing_normal(model, d, side, incoming) =
    -model.normal_restitution[d][_aep_face_index(side)] * incoming

function _aep_thermal_configuration(temperatures, seed, policy, periodic)
    if policy !== :thermal
        temperatures === nothing && seed === nothing ||
            throw(ArgumentError("wall temperature and seed require the thermal particle boundary"))
        return nothing, nothing
    end
    !all(periodic) || throw(ArgumentError("thermal particle boundaries require a PEC face"))
    temperatures isa NTuple{3,NTuple{2,NTuple{3,_AycScalar}}} || throw(
        ArgumentError(
            "wall_temperature requires three diagonal components per lower/upper axis face",
        ),
    )
    seed !== nothing || throw(ArgumentError("thermal particle boundaries require wall_seed"))
    profile = ntuple(3) do d
        map(temperatures[d]) do face
            valid_sign =
                periodic[d] ? all(_particle_stored_zero, face) : all(_stored_positive, face)
            all(isfinite, face) && valid_sign || throw(
                ArgumentError(
                    "wall temperatures must be finite, positive on PEC faces and zero on periodic faces",
                ),
            )
            return map(_exact_rational, face)
        end
    end
    return profile, _nonnegative_uint64("wall_seed", seed)
end

function _aep_wall_velocities(velocities, policy, periodic, ::Type{T}) where {T}
    velocities === nothing && return nothing
    policy in (:thermal, :mixed) ||
        throw(ArgumentError("wall_velocity requires a thermal or mixed particle boundary"))
    velocities isa NTuple{3,NTuple{2,NTuple{3,_AycScalar}}} ||
        throw(ArgumentError("wall_velocity requires three components per lower/upper axis face"))
    profile = ntuple(3) do d
        map(velocities[d]) do face
            all(isfinite, face) && iszero(face[d]) && (!periodic[d] || all(iszero, face)) ||
                throw(
                    ArgumentError(
                        "wall velocities must be finite and tangent to PEC faces, and zero on periodic faces",
                    ),
                )
            map(face) do value
                represented = _require_finite_real("thermal wall velocity", value, T)
                iszero(value) == iszero(represented) ||
                    throw(ArgumentError("nonzero wall velocity must survive conversion"))
                _exact_rational(represented)
            end
        end
    end
    return all(axis -> all(face -> all(iszero, face), axis), profile) ? nothing : profile
end

function _aep_background(coupling, density)
    values = fill(zero(_CompositeQ), length(coupling.topology.vertices))
    if !iszero(density)
        for leaf in coupling.tetrahedra, tet in leaf, row in tet.nodal, (id, weight) in row
            values[id] += density * tet.volume * weight / 4
        end
        sum(values; init = zero(_CompositeQ)) ==
        density * sum(coupling.topology.cell_volumes; init = zero(_CompositeQ)) ||
            throw(ArgumentError("adaptive EMPIC uniform background lost nodal charge"))
    end
    return values
end

function _aep_copy(species, ::Type{T}) where {T}
    result = _ElectrostaticHostParticle{3,T}[]
    return _pic_prepare_species_stages!(result, species)
end

_aep_arrays(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)

function _aep_validate_particles(
    coupling::AdaptiveYeeCoupling{T},
    species;
    wall_trace = false,
) where {T}
    Base.require_one_based_indexing(species)
    arrays = Any[]
    for ps in species
        ps isa _ElectrostaticHostParticle{3,T} || throw(
            ArgumentError("adaptive EMPIC requires ordinary 3D particle vectors at mesh precision"),
        )
        _check_particle_storage_axes(ps)
        _validated_boris_factor(ps)
        for a in ps.v
            all(isfinite, a) || throw(ArgumentError("adaptive EMPIC velocity must be finite"))
        end
        all(w -> isfinite(w) && w >= 0, ps.weight) ||
            throw(ArgumentError("adaptive EMPIC weights must be finite and nonnegative"))
        for p in eachindex(ps.weight)
            x = ntuple(d -> ps.x[d][p], 3)
            all(isfinite, x) || throw(ArgumentError("adaptive EMPIC position must be finite"))
            _ayc_locate(coupling, map(_exact_rational, x), wall_trace)
        end
        append!(arrays, _aep_arrays(ps))
    end
    _yee_check_independent_arrays(arrays)
    return nothing
end

function _aep_charge(
    coupling::AdaptiveYeeCoupling,
    background::Vector{_CompositeQ},
    species,
    wall_trace::Bool,
    capture = nothing,
)
    charge = _aep_background_and_capture(background, capture)
    for ps in species, p in eachindex(ps.weight)
        q = _yee_macrocharge(ps, p, Val(true))
        iszero(q) && continue
        point = ntuple(d -> _exact_rational(ps.x[d][p]), 3)
        _ayc_nodal_charge!(charge, coupling, point, q; wall_trace)
    end
    return _ams_charge(coupling.topology, charge)
end

_aep_charge(model, species) = _aep_charge(
    model.coupling,
    model._background,
    species,
    _aep_resident_wall_trace(model),
    model._capture,
)

_aep_background_and_capture(background::Vector{_CompositeQ}, ::Nothing) = copy(background)
_aep_background_and_capture(background::Vector{_CompositeQ}, capture::_AdaptiveYeeCaptureState) =
    background + capture.charge

_aep_population_charge(ps) =
    _exact_rational(ps.q) * sum(_exact_rational, ps.weight; init = zero(_CompositeQ))

function _aep_initial_capture(coupling, particles)
    z = zero(_CompositeQ)
    return _AdaptiveYeeCaptureState(
        Dict{_AdaptiveYeePoint,_CompositeQ}(),
        fill(z, length(coupling.topology.vertices)),
        Int[length(ps.weight) for ps in particles],
        _CompositeQ[_aep_population_charge(ps) for ps in particles],
        zeros(Int, length(particles)),
        fill(z, length(particles)),
        fill(_aep_zero_capture_amounts(), 2, 3),
    )
end

function _aep_initial_fields(field, charge, electric, magnetic)
    topology = field.topology
    b =
        magnetic === nothing ? fill(zero(_CompositeQ), length(topology.faces)) :
        _ayt_values(magnetic, length(topology.faces))
    if electric === nothing
        e = _ams_gauss_electric(field, charge)
    else
        e = _ayt_values(electric, length(topology.edges))
        measured = _amv_electric_charge(field, _ayh_apply(field._hodge.electric, e))
        free = field._hodge.free_vertices
        all(i -> !free[i] || measured[i] == charge[i], eachindex(free)) ||
            throw(ArgumentError("adaptive EMPIC initial electric field violates bulk Gauss"))
    end
    _amv_pec(field._hodge, e, b)
    return e, b
end

"""Replace the owned particle state and initialize its synchronized fields."""
function init!(
    model::AdaptiveYeeEMPIC{T},
    species::AbstractVector;
    electric = nothing,
    magnetic = nothing,
) where {T}
    _aep_acquire(model)
    try
        sourced = model._sourced
        field = sourced._field
        _ams_storage(sourced)
        _aep_validate_particles(
            model.coupling,
            species;
            wall_trace = _aep_resident_wall_trace(model),
        )
        _aep_thermal_inflow_populations(model._thermal_inflow, species)
        particles = _aep_copy(species, T)
        candidate = _aep_copy(particles, T)
        capture = _aep_capture(model) ? _aep_initial_capture(model.coupling, particles) : nothing
        emission = _aep_open(model) ? _aep_initial_emission(T, particles) : nothing
        charge = _aep_charge(
            model.coupling,
            model._background,
            particles,
            _aep_resident_wall_trace(model),
            capture,
        )
        e, b = _aep_initial_fields(field, charge, electric, magnetic)
        initial = _aep_multirate_initial_energy(model._multirate, field, e, b)
        _ams_initialize!(sourced, e, b, charge)
        _aep_multirate_reset!(model._multirate, initial)
        model._particles, model._candidate = particles, candidate
        model._capture = capture
        model._emission = emission
        model._thermal_openings = nothing
        empty!(model._wall_events)
        empty!(model._candidate_wall_events)
        model.last_kinetic_change = zero(_CompositeQ)
        model._regrid_count = 0
        model._mesh_work = zero(_CompositeQ)
        model._last_regrid = nothing
        model._last_subcycle = nothing
        model._ohmic_remesh = nothing
        model._subcycle_stage = nothing
        return model
    finally
        _aep_release(model)
    end
end

function _aep_clock(model)
    step = model._sourced._field.step
    _ams_work(step, model._sourced.last_current_work)
    _ams_material_phase(model._sourced)
    _aep_kinetic_phase(step, model.last_kinetic_change)
    return nothing
end

function _aep_kinetic_phase(step, delta)
    delta isa _CompositeQ && isfinite(delta) && (!iszero(step) || iszero(delta)) ||
        throw(ArgumentError("adaptive EMPIC kinetic receipt differs from its clock"))
    return nothing
end

# The fields of a kick, also with bounds of their errors where those numbers may be used.
_aep_kick_fields(e, b) =
    (; exact = (e, b), certified = _boris_accuracy_mode() ? map.(_bounded, (e, b)) : nothing)

function _aep_kick(coupling, fields, point, velocity, factor, half, wall_trace)
    iszero(factor) && return velocity
    leaf, place = _ayc_point_place(coupling, point, wall_trace)
    if fields.certified !== nothing
        tet = coupling.certified[leaf][place]
        electric, magnetic = _ayc_point_fields(tet, map(_bounded, point), fields.certified...)
        kicked =
            _boris_certified_kick(velocity, electric, magnetic, _bounded(factor), _bounded(half))
        kicked === nothing || return kicked
    end
    gathered = _ayc_point_fields(coupling.tetrahedra[leaf][place], point, fields.exact...)
    result = _yee_particle_half_kick(velocity, gathered..., factor, half)
    all(isfinite, result) ||
        throw(ArgumentError("adaptive EMPIC Boris kick exceeds represented range"))
    return result
end

function _aep_wall_schedule(point, displacement, lengths, periodic, remaining)
    bounds = ntuple(3) do d
        x, delta, L = point[d], displacement[d], lengths[d]
        (periodic[d] || iszero(delta)) && return (one(BigInt), zero(BigInt))
        finish = x + delta
        0 < finish < L && return (one(BigInt), zero(BigInt))
        lo, hi = minmax(x, finish)
        lower, upper = ceil(BigInt, lo / L), floor(BigInt, hi / L)
        # A start on a wall counts only if its first motion points outward.
        iszero(x) && delta > 0 && (lower += 1)
        x == L && delta < 0 && (upper -= 1)
        return lower, upper
    end
    contacts = sum(range -> max(zero(BigInt), range[2] - range[1] + 1), bounds)
    contacts <= remaining ||
        throw(ArgumentError("adaptive EMPIC step exceeds its PEC wall contact budget"))
    iszero(contacts) && return Pair{_CompositeQ,NTuple{3,Int8}}[], 0
    schedule = Dict{_CompositeQ,NTuple{3,Int8}}()
    empty_sides = ntuple(_ -> Int8(0), 3)
    for d = 1:3
        for wall = bounds[d][1]:bounds[d][2]
            parameter = (wall * lengths[d] - point[d]) / displacement[d]
            side = iseven(wall) ? Int8(-1) : Int8(1)
            schedule[parameter] = Base.setindex(get(schedule, parameter, empty_sides), side, d)
        end
    end
    return sort!(collect(schedule); by = first), Int(contacts)
end

function _aep_fold(x, length)
    period = 2 * length
    position = mod(x, period)
    return position > length ? period - position : position
end

function _aep_wall_endpoint(::Type{T}, exact, length) where {T}
    0 <= exact <= length ||
        throw(ArgumentError("adaptive EMPIC reflected endpoint lies outside its PEC interval"))
    position = _from_exact(T, exact)
    if 0 < exact < length
        0 < _exact_rational(position) < length ||
            throw(ArgumentError("adaptive EMPIC interior endpoint rounds onto a PEC wall"))
    end
    return position
end

function _aep_wall_endpoint_match(position, expected)
    isequal(position, expected) ||
        throw(ArgumentError("adaptive EMPIC wall history differs from its ending position"))
    return nothing
end

function _aep_verify_last_contacts(
    ::AdaptiveYeeEMPIC{T},
    verify_endpoint,
    key,
    recent,
    h,
    lengths,
) where {T}
    iszero(key[1]) && return nothing
    for d = 1:3
        last = recent[d]
        last === nothing && continue
        parameter, side, outgoing = last
        wall = side < 0 ? zero(_CompositeQ) : lengths[d]
        exact = wall + (1 - parameter) * h * outgoing
        (isone(parameter) || iszero(outgoing) || 0 < exact < lengths[d]) ||
            throw(ArgumentError("adaptive EMPIC wall history misses the terminal contact"))
        position = _aep_wall_endpoint(T, exact, lengths[d])
        verify_endpoint(key, d, position)
    end
    return nothing
end

function _aep_validate_wall_events(
    model::AdaptiveYeeEMPIC{T},
    events,
    species,
    step,
    dt;
    verify_endpoint = (key, d, x) -> _aep_wall_endpoint_match(species[key[1]].x[d][key[2]], x),
    later_population_loss = nothing,
    opening = nothing,
) where {T}
    if _aep_capture(model)
        events isa Vector{_AdaptiveYeeCaptureEvent{T}} ||
            throw(ArgumentError("adaptive EMPIC requires canonical capture wall records"))
        return _aep_validate_capture_events(
            model,
            events,
            species,
            step,
            dt,
            later_population_loss,
            opening,
        )
    end
    if _aep_thermal(model)
        events isa Vector{_AdaptiveYeeThermalEvent{T}} ||
            throw(ArgumentError("adaptive EMPIC requires canonical thermal wall records"))
        return _aep_validate_contact_events(model, events, species, step, dt, verify_endpoint)
    end
    if _aep_mixed(model)
        events isa Vector{_AdaptiveYeeMixedWallEvent} ||
            throw(ArgumentError("adaptive EMPIC requires canonical mixed wall records"))
        return _aep_validate_contact_events(model, events, species, step, dt, verify_endpoint)
    end
    restitution = _aep_restitution(model)
    expected = restitution ? Vector{_AdaptiveYeeRestitutionEvent} : Vector{_AdaptiveYeeWallEvent{T}}
    events isa expected ||
        throw(ArgumentError("adaptive EMPIC wall history requires canonical event records"))
    isempty(events) && return nothing
    _aep_wall_trace(model) && step > 0 && dt > 0 ||
        throw(ArgumentError("adaptive EMPIC wall history does not match the completed phase"))
    lengths = map(_exact_rational, model.coupling.topology.L)
    periodic = model.coupling.topology.periodic_axes
    h = _exact_rational(dt)
    key = (0, 0)
    latest = zero(_CompositeQ)
    recent = ntuple(_ -> nothing, 3)
    remaining = model.max_wall_contacts
    for event in events
        s, p = event.population, event.particle
        1 <= s <= length(species) && 1 <= p <= length(species[s].weight) ||
            throw(ArgumentError("adaptive EMPIC wall history particle index is invalid"))
        parameter = event.parameter
        isfinite(parameter) && 0 <= parameter <= 1 ||
            throw(ArgumentError("adaptive EMPIC wall history parameter is invalid"))
        if (s, p) == key
            parameter > latest ||
                throw(ArgumentError("adaptive EMPIC wall history did not group simultaneous faces"))
        else
            isless(key, (s, p)) ||
                throw(ArgumentError("adaptive EMPIC wall history particle order changed"))
            _aep_verify_last_contacts(model, verify_endpoint, key, recent, h, lengths)
            key = (s, p)
            recent = ntuple(_ -> nothing, 3)
        end
        latest = parameter
        contacts = count(side -> !iszero(side), event.sides)
        0 < contacts <= remaining ||
            throw(ArgumentError("adaptive EMPIC wall history exceeds its contact budget"))
        remaining -= contacts
        for d = 1:3
            side, incoming = event.sides[d], event.incoming_normal[d]
            if iszero(side)
                isequal(incoming, zero(typeof(incoming))) ||
                    throw(ArgumentError("adaptive EMPIC noncontact normal receipt must be zero"))
                continue
            end
            side in (-1, 1) && !periodic[d] && isfinite(incoming) && side * incoming > 0 ||
                throw(ArgumentError("adaptive EMPIC wall history incoming direction is invalid"))
            normal = _exact_rational(incoming)
            previous = recent[d]
            if previous === nothing
                if restitution
                    represented = _from_exact(T, normal)
                    isfinite(represented) && _exact_rational(represented) == normal || throw(
                        ArgumentError(
                            "adaptive EMPIC wall history has no represented starting velocity",
                        ),
                    )
                end
                wall = side < 0 ? zero(_CompositeQ) : lengths[d]
                start = wall - parameter * h * normal
                0 <= start <= lengths[d] && _exact_rational(_from_exact(T, start)) == start ||
                    throw(
                        ArgumentError(
                            "adaptive EMPIC wall history has no represented starting point",
                        ),
                    )
            else
                prior_time, prior_side, prior_outgoing = previous
                side == -prior_side &&
                    normal == prior_outgoing &&
                    (parameter - prior_time) * h * abs(normal) == lengths[d] ||
                    throw(ArgumentError("adaptive EMPIC repeated contacts differ from the drift"))
            end
            outgoing = restitution ? _aep_outgoing_normal(model, d, side, normal) : -normal
            recent = Base.setindex(recent, (parameter, side, outgoing), d)
        end
    end
    _aep_verify_last_contacts(model, verify_endpoint, key, recent, h, lengths)
    return nothing
end

function _aep_contact_terminal!(
    model::AdaptiveYeeEMPIC{T},
    key,
    point,
    velocity,
    remaining,
    lengths,
    periodic,
    verify_endpoint,
) where {T}
    interval, sides =
        _aep_next_contact(point, map(_exact_rational, velocity), lengths, periodic, remaining)
    all(iszero, sides) ||
        throw(ArgumentError("adaptive EMPIC wall history omits a terminal contact"))
    for d = 1:3
        exact = point[d] + interval * _exact_rational(velocity[d])
        stored = if periodic[d]
            _periodic_represented_lift(exact, model.coupling.topology.L[d]).wrapped
        else
            _aep_wall_endpoint(T, exact, lengths[d])
        end
        verify_endpoint(key, d, stored)
    end
    return nothing
end

function _aep_validate_contact_events(
    model::AdaptiveYeeEMPIC{T},
    events::Vector{E},
    species,
    step,
    dt,
    verify_endpoint,
) where {T,E}
    isempty(events) && return nothing
    step > 0 && dt > 0 ||
        throw(ArgumentError("adaptive EMPIC contact history requires an accepted step"))
    topology = model.coupling.topology
    lengths, periodic = map(_exact_rational, topology.L), topology.periodic_axes
    h = _exact_rational(dt)
    key = (0, 0)
    remaining = model.max_wall_contacts
    point = ntuple(_ -> zero(_CompositeQ), 3)
    mixed = E === _AdaptiveYeeMixedWallEvent
    velocity = ntuple(_ -> mixed ? zero(_CompositeQ) : zero(T), 3)
    elapsed = zero(h)
    ordinal = 0
    for event in events
        s, p = event.population, event.particle
        1 <= s <= length(species) && 1 <= p <= length(species[s].weight) ||
            throw(ArgumentError("adaptive EMPIC contact particle index is invalid"))
        parameter = event.parameter
        isfinite(parameter) &&
            0 <= parameter <= 1 &&
            all(isfinite, event.point) &&
            all(isfinite, event.incoming) &&
            all(isfinite, event.outgoing) ||
            throw(ArgumentError("adaptive EMPIC contact receipt contains invalid values"))
        duration = parameter * h
        incoming = map(_exact_rational, event.incoming)
        if (s, p) != key
            isless(key, (s, p)) ||
                throw(ArgumentError("adaptive EMPIC contact particle order changed"))
            if !iszero(ordinal)
                _aep_contact_terminal!(
                    model,
                    key,
                    point,
                    velocity,
                    h - elapsed,
                    lengths,
                    periodic,
                    verify_endpoint,
                )
            end
            key, elapsed, ordinal = (s, p), zero(h), 0
            point = map((x, v) -> x - duration * v, event.point, incoming)
            for d = 1:3
                x = point[d]
                in_domain = periodic[d] ? 0 <= x < lengths[d] : 0 <= x <= lengths[d]
                in_domain && _exact_rational(_from_exact(T, x)) == x || throw(
                    ArgumentError("adaptive EMPIC contact trace has no represented starting point"),
                )
            end
        else
            duration > elapsed && isequal(event.incoming, velocity) || throw(
                ArgumentError("adaptive EMPIC contact flight lost its previous outgoing velocity"),
            )
        end
        interval, triggering = _aep_next_contact(point, incoming, lengths, periodic, h - elapsed)
        expected_point = map((x, v) -> x + interval * v, point, incoming)
        any(!iszero, triggering) &&
            elapsed + interval == duration &&
            event.point == expected_point ||
            throw(ArgumentError("adaptive EMPIC wall event differs from its first exact contact"))
        sides = if mixed
            _aep_mixed_contact_faces(model, expected_point, lengths, periodic, triggering)
        else
            _aep_touching_pec_faces(expected_point, lengths, periodic)
        end
        contacts = count(!iszero, sides)
        sides == event.sides && 0 < contacts <= remaining ||
            throw(ArgumentError("adaptive EMPIC wall faces or contact budget differ"))
        remaining -= contacts
        ordinal += 1
        expected = if mixed
            _aep_mixed_wall_velocity(
                model,
                species[s],
                p,
                step,
                s,
                ordinal,
                sides,
                event.point,
                incoming,
            )
        else
            _aep_thermal_velocity(model, species[s], p, step, s, ordinal, sides)
        end
        isequal(expected, event.outgoing) ||
            throw(ArgumentError("adaptive EMPIC outgoing wall velocity differs from replay"))
        point, velocity, elapsed = event.point, event.outgoing, duration
    end
    return _aep_contact_terminal!(
        model,
        key,
        point,
        velocity,
        h - elapsed,
        lengths,
        periodic,
        verify_endpoint,
    )
end

function _aep_wall_receipts(model)
    if _aep_capture(model)
        capture = model._capture
        capture === nothing &&
            throw(ArgumentError("adaptive EMPIC capture diagnostics lack the collector inventory"))
        return _aep_capture_receipts(model._wall_events, model._particles, capture)
    end
    _aep_thermal(model) && return _aep_thermal_receipts(model, model._wall_events, model._particles)
    _aep_mixed(model) &&
        return _aep_mixed_wall_receipts(model, model._wall_events, model._particles)
    wall = _aep_reflecting_wall_work(model, model._wall_events, model._particles)
    report = (
        wall_contact_count = wall.wall_contact_count,
        wall_impulse = wall.wall_impulse,
        wall_work = wall.wall_work,
        wall_events = deepcopy(model._wall_events),
    )
    return _aep_restitution(model) ?
           merge(report, (; wall_velocity_roundoff_work = wall.wall_velocity_roundoff_work)) :
           report
end

function _aep_reflecting_wall_work(model, events, particles)
    z = zero(_CompositeQ)
    impulse = fill(z, 2, 3)
    work = fill(z, 2, 3)
    roundoff = z
    contacts = 0
    restitution = _aep_restitution(model)
    # In reverse order, the first receipt for an axis supplies its exact
    # terminal velocity before the single rounding at the end of the drift.
    key = (0, 0)
    seen = (false, false, false)
    for event in Iterators.reverse(events)
        if (event.population, event.particle) != key
            key = (event.population, event.particle)
            seen = (false, false, false)
        end
        ps = particles[event.population]
        mass = _exact_rational(ps.m) * _exact_rational(ps.weight[event.particle])
        for d = 1:3
            side = event.sides[d]
            iszero(side) && continue
            contacts += 1
            incoming = _exact_rational(event.incoming_normal[d])
            outgoing = restitution ? _aep_outgoing_normal(model, d, side, incoming) : -incoming
            face = _aep_face_index(side)
            impulse[face, d] += mass * (incoming - outgoing)
            work[face, d] += mass * (outgoing - incoming) * (outgoing + incoming) / 2
            if restitution && !seen[d]
                represented = _exact_rational(_from_exact(eltype(ps.v[d]), outgoing))
                roundoff += mass * (represented - outgoing) * (represented + outgoing) / 2
                seen = Base.setindex(seen, true, d)
            end
        end
    end
    return (
        wall_contact_count = contacts,
        wall_impulse = ntuple(d -> (impulse[1, d], impulse[2, d]), 3),
        wall_work = sum(work),
        wall_work_by_face = ntuple(d -> (work[1, d], work[2, d]), 3),
        wall_velocity_roundoff_work = roundoff,
    )
end

function _aep_thermal_ledger(model, events, particles)
    impulse = fill(zero(_CompositeQ), 3, 2, 3)
    heat = fill(zero(_CompositeQ), 2, 3)
    velocities = model.wall_velocity
    drive = if velocities !== nothing
        (velocity = velocities, work = fill(zero(_CompositeQ), 2, 3))
    end
    contacts = 0
    for event in events
        ps = particles[event.population]
        mass = _exact_rational(ps.m) * _exact_rational(ps.weight[event.particle])
        incoming, outgoing =
            map(_exact_rational, event.incoming), map(_exact_rational, event.outgoing)
        count_faces = count(!iszero, event.sides)
        contacts += count_faces
        reaction = map((u, v) -> mass * (u - v), incoming, outgoing)
        energy = map((Δp, u, v) -> Δp * (u + v) / 2, reaction, incoming, outgoing)
        for d = 1:3
            side = event.sides[d]
            iszero(side) && continue
            face = _aep_face_index(side)
            for c = 1:3
                # Each constrained component belongs to its own face.
                # Split tangential components evenly across the grouped faces.
                divisor = iszero(event.sides[c]) ? count_faces : (d == c ? 1 : 0)
                iszero(divisor) && continue
                part = reaction[c] / divisor
                impulse[c, face, d] += part
                heat[face, d] += energy[c] / divisor
                if drive !== nothing
                    driven = drive.velocity[d][face][c] * part
                    drive.work[face, d] += driven
                    heat[face, d] -= driven
                end
            end
        end
    end
    ledger = (
        wall_contact_count = contacts,
        wall_vector_impulse = ntuple(d -> ntuple(f -> ntuple(c -> impulse[c, f, d], 3), 2), 3),
        wall_heat_by_face = ntuple(d -> (heat[1, d], heat[2, d]), 3),
    )
    drive === nothing && return ledger
    mechanical = drive.work
    return merge(
        ledger,
        (wall_mechanical_energy_by_face = ntuple(d -> (mechanical[1, d], mechanical[2, d]), 3),),
    )
end

function _aep_thermal_totals(model, ledger)
    heat = sum(sum, ledger.wall_heat_by_face)
    _aep_drifting_wall(model) || return (wall_heat = heat,)
    faces = get(ledger, :wall_mechanical_energy_by_face, nothing)
    faces isa NTuple{3,NTuple{2,_CompositeQ}} ||
        throw(ArgumentError("adaptive EMPIC drifting wall requires its face work"))
    mechanical = sum(sum, faces)
    return (wall_heat = heat, wall_mechanical_energy = mechanical)
end

function _aep_thermal_receipts(model, events, particles)
    ledger = _aep_thermal_ledger(model, events, particles)
    totals = _aep_thermal_totals(model, ledger)
    impulse = ledger.wall_vector_impulse
    energy = totals.wall_heat + get(totals, :wall_mechanical_energy, zero(_CompositeQ))
    return merge(
        ledger,
        (wall_impulse = ntuple(d -> (impulse[d][1][d], impulse[d][2][d]), 3), wall_work = -energy),
        totals,
        (wall_velocity_roundoff_work = zero(_CompositeQ), wall_events = deepcopy(events)),
    )
end

function _aep_reflected_endpoint!(
    model::AdaptiveYeeEMPIC{T},
    output,
    p,
    exact,
    lengths,
    periodic,
) where {T}
    return ntuple(3) do d
        if periodic[d]
            endpoint = _periodic_represented_lift(exact[d], model.coupling.topology.L[d])
            output.x[d][p] = endpoint.wrapped
            return endpoint.lifted
        end
        stored = _aep_wall_endpoint(T, exact[d], lengths[d])
        output.x[d][p] = stored
        return _exact_rational(stored)
    end
end

function _aep_specular_drift!(
    model::AdaptiveYeeEMPIC{T},
    events,
    output,
    population,
    p,
    point,
    velocity,
    h,
    impulse,
    charge,
    lengths,
    periodic,
    remaining,
) where {T}
    wall_events = events::Vector{_AdaptiveYeeWallEvent{T}}
    reflected = velocity::NTuple{3,T}
    displacement = map(v -> _exact_rational(v) * h, reflected)
    schedule, used = _aep_wall_schedule(point, displacement, lengths, periodic, remaining)
    function position(parameter)
        return ntuple(3) do d
            unfolded = point[d] + parameter * displacement[d]
            return periodic[d] ? unfolded : _aep_fold(unfolded, lengths[d])
        end
    end
    exact = position(one(_CompositeQ))
    finish = _aep_reflected_endpoint!(model, output, p, exact, lengths, periodic)

    start = point
    for (parameter, sides) in schedule
        contact = isone(parameter) ? finish : position(parameter)
        if !iszero(charge)
            _ayc_lifted_segment_current!(
                impulse,
                model.coupling,
                start,
                contact,
                charge,
                lengths,
                periodic,
            )
        end
        incoming = map((side, value) -> iszero(side) ? zero(T) : value, sides, reflected)
        push!(wall_events, _AdaptiveYeeWallEvent{T}(population, p, parameter, sides, incoming))
        reflected = map((side, value) -> iszero(side) ? value : -value, sides, reflected)
        start = contact
    end
    if !iszero(charge)
        _ayc_lifted_segment_current!(
            impulse,
            model.coupling,
            start,
            finish,
            charge,
            lengths,
            periodic,
        )
    end
    return reflected, used
end

function _aep_next_contact(point, velocity, lengths, periodic, remaining_time)
    interval = remaining_time
    empty_sides = (Int8(0), Int8(0), Int8(0))
    sides = empty_sides
    for d = 1:3
        v = velocity[d]
        (periodic[d] || iszero(v)) && continue
        at_lower = v < 0
        wall = at_lower ? zero(_CompositeQ) : lengths[d]
        hit = (wall - point[d]) / v
        hit >= 0 || throw(ArgumentError("adaptive EMPIC reflected drift leaves its PEC interval"))
        if hit <= interval
            if hit < interval
                sides = empty_sides
                interval = hit
            end
            sides = Base.setindex(sides, at_lower ? Int8(-1) : Int8(1), d)
        end
    end
    return interval, sides
end

function _aep_touching_pec_faces(point, lengths, periodic)
    return ntuple(3) do d
        periodic[d] && return Int8(0)
        iszero(point[d]) && return Int8(-1)
        return point[d] == lengths[d] ? Int8(1) : Int8(0)
    end
end

function _aep_canonical_wall_point(point, lengths, periodic)
    return ntuple(d -> periodic[d] ? mod(point[d], lengths[d]) : point[d], 3)
end

function _aep_capture_amount(event, ps)
    return _aep_wall_amount(ps, event.weight, event.incoming)
end

function _aep_wall_amount(ps, weight, velocity)
    Q = _exact_rational
    w = Q(weight)
    v = map(Q, velocity)
    mass = w * Q(ps.m)
    return _AdaptiveYeeCaptureAmounts(w * Q(ps.q), map(u -> mass * u, v), mass * sum(abs2, v) / 2)
end

function _aep_add_capture_faces!(faces, sides, amount)
    share = count(!iszero, sides)
    for (d, side) in enumerate(sides)
        iszero(side) && continue
        f = _aep_face_index(side)
        old = faces[f, d]
        faces[f, d] = _AdaptiveYeeCaptureAmounts(
            old.charge + amount.charge / share,
            map((a, b) -> a + b / share, old.momentum, amount.momentum),
            old.energy + amount.energy / share,
        )
    end
    return nothing
end

function _aep_stage_capture(capture::_AdaptiveYeeCaptureState)
    # Exact rows and initial inventory are read-only. Only the collections
    # that receive new impacts must be detached for an attempted step.
    return _AdaptiveYeeCaptureState(
        copy(capture.sites),
        copy(capture.charge),
        capture.initial_counts,
        capture.initial_charge,
        copy(capture.counts),
        copy(capture.population_charge),
        copy(capture.faces),
    )
end

# `surface` collects the nodal charge of one step, so that the cumulative exact
# collector charge takes one addition per vertex and step instead of per impact.
function _aep_record_capture!(model, capture, surface, event, ps, coupling)
    _aep_require_collecting_faces(model, event.sides)
    amount = _aep_capture_amount(event, ps)
    s = event.population
    capture.counts[s] = Base.checked_add(capture.counts[s], 1)
    capture.population_charge[s] += amount.charge
    _aep_add_capture_faces!(capture.faces, event.sides, amount)
    return _aep_collect_surface!(capture, surface, coupling, event.point, amount.charge)
end

function _aep_collect_surface!(capture, surface, coupling, point, transfer)
    iszero(transfer) && return nothing
    _aep_surface_site!(capture.sites, point, transfer)
    _ayc_nodal_charge!(surface, coupling, point, transfer; wall_trace = true)
    return nothing
end

function _aep_surface_site!(sites, point, transfer)
    charge = get(sites, point, zero(_CompositeQ)) + transfer
    if iszero(charge)
        delete!(sites, point)
    else
        sites[point] = charge
    end
    return nothing
end

include("adaptive_yee_emission.jl")
include("adaptive_yee_emission_thermal.jl")

function _aep_capture_surface(coupling, field, sites)
    z = zero(_CompositeQ)
    totals = _AycTotals(length(coupling.topology.vertices))
    lengths = map(_exact_rational, coupling.topology.L)
    periodic = coupling.topology.periodic_axes
    for (point, amount) in sites
        all(isfinite, point) &&
            isfinite(amount) &&
            !iszero(amount) &&
            point == _aep_canonical_wall_point(point, lengths, periodic) &&
            any(!iszero, _aep_touching_pec_faces(point, lengths, periodic)) ||
            throw(ArgumentError("adaptive EMPIC capture site is not a canonical PEC point"))
        _ayc_nodal_charge!(totals, coupling, point, amount; wall_trace = true)
    end
    charge = _ayc_totals(totals)
    _aep_capture_support(field, charge)
    sum(charge; init = z) == sum(values(sites); init = z) ||
        throw(ArgumentError("adaptive EMPIC capture projection changed the deposited charge"))
    return charge
end

function _aep_capture_support(field, charge)
    free = field._hodge.free_vertices
    all(i -> !free[i] || iszero(charge[i]), eachindex(free)) ||
        throw(ArgumentError("adaptive EMPIC collector charge has bulk nodal support"))
    return nothing
end

function _aep_validate_capture_state(
    model,
    capture,
    species,
    step;
    coupling = model.coupling,
    field = model._sourced._field,
    emission = model._emission,
)
    if !_aep_capture(model)
        capture === nothing ||
            throw(ArgumentError("adaptive EMPIC boundary does not own a collector"))
        return nothing
    end
    capture isa _AdaptiveYeeCaptureState ||
        throw(ArgumentError("adaptive EMPIC capture ledger is missing"))
    length(capture.initial_counts) ==
    length(capture.initial_charge) ==
    length(capture.counts) ==
    length(capture.population_charge) ==
    length(species) || throw(ArgumentError("adaptive EMPIC capture population dimensions differ"))
    emission === nothing ||
        length(emission.counts) == length(emission.charge) == length(species) ||
        throw(ArgumentError("adaptive EMPIC emission population dimensions differ"))
    for (s, ps) in enumerate(species)
        count = capture.counts[s]
        lost = capture.population_charge[s]
        supplied_count = emission === nothing ? 0 : emission.counts[s]
        supplied_charge = emission === nothing ? zero(_CompositeQ) : emission.charge[s]
        count >= 0 &&
            BigInt(count) + length(ps.weight) ==
            BigInt(capture.initial_counts[s]) + supplied_count &&
            isfinite(lost) &&
            (iszero(lost) || (count > 0 && sign(lost) == sign(ps.q))) &&
            capture.initial_charge[s] + supplied_charge == _aep_population_charge(ps) + lost ||
            throw(ArgumentError("adaptive EMPIC live and captured population inventories differ"))
    end
    total_count = sum(BigInt, capture.counts; init = BigInt(0))
    total_count <= BigInt(step) * model.max_wall_contacts ||
        throw(ArgumentError("adaptive EMPIC captured inventory exceeds its phase budget"))
    size(capture.faces) == (2, 3) ||
        throw(ArgumentError("adaptive EMPIC capture face ledger has the wrong shape"))
    for d = 1:3, f = 1:2
        a = capture.faces[f, d]
        isfinite(a.charge) &&
            all(isfinite, a.momentum) &&
            isfinite(a.energy) &&
            a.energy >= 0 &&
            (f == 1 ? a.momentum[d] <= 0 : a.momentum[d] >= 0) ||
            throw(ArgumentError("adaptive EMPIC capture face amounts are invalid"))
        if iszero(total_count) || !_aep_collecting_face(model, d, f)
            iszero(a.charge) && all(iszero, a.momentum) && iszero(a.energy) ||
                throw(ArgumentError("adaptive EMPIC capture has a receipt on an inactive face"))
        end
    end
    emitted_count = emission === nothing ? 0 : sum(BigInt, emission.counts; init = BigInt(0))
    total_count + emitted_count <= BigInt(step) * model.max_wall_contacts &&
        (total_count + emitted_count > 0 || isempty(capture.sites)) ||
        throw(ArgumentError("adaptive EMPIC collector sites or combined contact budget differ"))
    z = zero(_CompositeQ)
    supplied = emission === nothing ? z : sum(emission.charge; init = z)
    collected = sum(capture.population_charge; init = z)
    sum(a -> a.charge, capture.faces) == collected &&
        sum(values(capture.sites); init = z) == collected - supplied ||
        throw(ArgumentError("adaptive EMPIC capture surface, face and population charges differ"))
    isequal(_aep_capture_surface(coupling, field, capture.sites), capture.charge) || throw(
        ArgumentError("adaptive EMPIC collector cochain differs from the exact surface sites"),
    )
    return nothing
end

function _aep_capture_step_amounts(events, particles)
    faces = fill(_aep_zero_capture_amounts(), 2, 3)
    count_by_population = zeros(Int, length(particles))
    charge_by_population = zeros(_CompositeQ, length(particles))
    contact_count = 0
    for event in events
        s = event.population
        amount = _aep_capture_amount(event, particles[s])
        contact_count = Base.checked_add(contact_count, count(!iszero, event.sides))
        count_by_population[s] = Base.checked_add(count_by_population[s], 1)
        charge_by_population[s] += amount.charge
        _aep_add_capture_faces!(faces, event.sides, amount)
    end
    return (; faces, contact_count, count_by_population, charge_by_population)
end

_aep_report_events(::Nothing, events) = events
_aep_report_events(report::_AdaptiveYeeSubcycleReport, events) =
    Iterators.flatten(entry.wall_events for entry in report.inner)

function _aep_validate_capture_history(
    capture,
    events,
    particles;
    emission = nothing,
    trace = nothing,
)
    capture === nothing && return nothing
    recent = _aep_capture_step_amounts(events, particles)
    for (s, ps) in enumerate(particles)
        older_count = capture.counts[s] - recent.count_by_population[s]
        older_charge = capture.population_charge[s] - recent.charge_by_population[s]
        older_count >= 0 &&
            (iszero(older_charge) || (older_count > 0 && sign(older_charge) == sign(ps.q))) ||
            throw(ArgumentError("adaptive EMPIC recent captures exceed the population history"))
    end
    for (latest, total) in zip(recent.faces, capture.faces)
        latest.energy <= total.energy || throw(
            ArgumentError("adaptive EMPIC recent capture energy exceeds its collector history"),
        )
    end
    if recent.count_by_population == capture.counts
        for (latest, total) in zip(recent.faces, capture.faces)
            latest.charge == total.charge &&
                latest.momentum == total.momentum &&
                latest.energy == total.energy || throw(
                ArgumentError("adaptive EMPIC collector receipts differ from complete captures"),
            )
        end
        sites = Dict{_AdaptiveYeePoint,_CompositeQ}()
        for event in events
            _aep_surface_site!(
                sites,
                event.point,
                _aep_capture_amount(event, particles[event.population]).charge,
            )
        end
        if emission === nothing ||
           sum(BigInt, emission.counts; init = BigInt(0)) ==
           _aep_recent_emission_count(emission, trace)
            if emission !== nothing
                for event in _aep_recent_opening_rows(emission, trace)
                    amount =
                        _aep_wall_amount(particles[event.population], event.weight, event.velocity)
                    _aep_surface_site!(sites, map(_exact_rational, event.point), -amount.charge)
                end
            end
            isequal(sites, capture.sites) || throw(
                ArgumentError("adaptive EMPIC collector sites differ from complete wall exchanges"),
            )
        end
    end
    return nothing
end

function _aep_capture_receipts(events, particles, capture::_AdaptiveYeeCaptureState)
    amounts = _aep_capture_step_amounts(events, particles)
    faces = amounts.faces
    energy = sum(a -> a.energy, faces)
    impulse = ntuple(d -> ntuple(f -> faces[f, d].momentum, 2), 3)
    return (
        wall_contact_count = amounts.contact_count,
        wall_vector_impulse = impulse,
        wall_impulse = ntuple(d -> ntuple(f -> impulse[d][f][d], 2), 3),
        wall_energy = energy,
        wall_work = -energy,
        wall_velocity_roundoff_work = zero(_CompositeQ),
        wall_events = deepcopy(events),
        collected = (
            count = length(events),
            cumulative_count = deepcopy(capture.counts),
            cumulative_population_charge = deepcopy(capture.population_charge),
            surface_charge = deepcopy(capture.charge),
            last_faces = deepcopy(faces),
            cumulative_faces = deepcopy(capture.faces),
        ),
    )
end

function _aep_validate_capture_events(model, events, particles, step, dt, later, opening)
    isempty(events) && return nothing
    step > 0 && dt > 0 ||
        throw(ArgumentError("adaptive EMPIC capture history needs an accepted step"))
    h = _exact_rational(dt)
    topology = model.coupling.topology
    lengths, periodic = map(_exact_rational, topology.L), topology.periodic_axes
    counts = zeros(Int, length(particles))
    seen = Set{Tuple{Int,Int}}()
    previous = (zero(_CompositeQ), 0, 0)
    budget = model.max_wall_contacts - (opening === nothing ? 0 : opening.contact_count)
    for event in events
        s, p = event.population, event.particle
        1 <= s <= length(particles) && p > 0 && !((s, p) in seen) ||
            throw(ArgumentError("adaptive EMPIC capture source slot is invalid or repeated"))
        key = (event.parameter, s, p)
        isfinite(event.parameter) &&
            0 < event.parameter <= 1 &&
            isless(previous, key) &&
            all(isfinite, event.start) &&
            all(isfinite, event.incoming) &&
            isfinite(event.weight) &&
            event.weight >= 0 ||
            throw(ArgumentError("adaptive EMPIC capture event ordering or inputs are invalid"))
        birth = opening === nothing ? nothing : get(opening.births, event.id, nothing)
        contact = if birth === nothing
            start, velocity =
                map(_exact_rational, event.start), map(_exact_rational, event.incoming)
            all(d -> periodic[d] ? 0 <= start[d] < lengths[d] : 0 < start[d] < lengths[d], 1:3) || throw(
                ArgumentError(
                    "adaptive EMPIC resident capture start leaves the strict particle domain",
                ),
            )
            interval, sides = _aep_next_contact(start, velocity, lengths, periodic, h)
            point = _aep_canonical_wall_point(
                map((x, u) -> x + interval * u, start, velocity),
                lengths,
                periodic,
            )
            (parameter = interval / h, sides = sides, point = point)
        else
            launch = birth.launch
            launch.population == s &&
                launch.tag == event.tag &&
                isequal(launch.weight, event.weight) &&
                isequal(launch.point, event.start) &&
                isequal(launch.velocity, event.incoming) || throw(
                ArgumentError("adaptive EMPIC newborn capture differs from its opening row"),
            )
            _aep_emission_flight(launch, h, topology).contact
        end
        contact === nothing &&
            throw(ArgumentError("adaptive EMPIC newborn capture has no exact PEC intersection"))
        _aep_require_collecting_faces(model, contact.sides)
        contacts = count(!iszero, contact.sides)
        0 < contacts <= budget &&
            event.parameter == contact.parameter &&
            event.sides == contact.sides &&
            event.point == contact.point || throw(
            ArgumentError("adaptive EMPIC capture differs from the first exact PEC intersection"),
        )
        budget -= contacts
        counts[s] += 1
        push!(seen, (s, p))
        previous = key
    end
    for event in events
        s, p = event.population, event.particle
        later_loss = later === nothing ? 0 : later[s]
        supply = opening === nothing ? 0 : opening.counts[s]
        residents = BigInt(length(particles[s].weight)) + counts[s] + later_loss - supply
        birth = opening === nothing ? nothing : get(opening.births, event.id, nothing)
        valid_slot =
            birth === nothing ? p <= residents : residents >= 0 && p == residents + birth.ordinal
        valid_slot || throw(
            ArgumentError(
                "adaptive EMPIC capture source slot differs from its starting population",
            ),
        )
    end
    return nothing
end

function _aep_wall_rng(model, ps, p, step, population, ordinal, slot = p)
    # Namespace these keys separately from rank, collision and reservoir draws.
    seed = _combine_seed(model.wall_seed::UInt64, 0x6165705f74686572)
    for key in (UInt64(step), UInt64(population), UInt64(slot), ps.id[p], UInt64(ordinal))
        seed = _combine_seed(seed, key)
    end
    return Random.Xoshiro(seed)
end

function _aep_draw_wall_tangent(::Type{T}, rng, temperature, mass) where {T}
    unit = Random.randn(rng, Float64)
    v = _sqrt_from_exact(T, _exact_rational(unit)^2 * temperature / mass)
    isfinite(v) || throw(ArgumentError("adaptive EMPIC thermal wall velocity is unrepresentable"))
    return signbit(unit) ? -v : v
end

function _aep_draw_wall_normal(
    ::Type{T},
    rng,
    temperature,
    mass,
    side,
    barrier = zero(_CompositeQ),
) where {T}
    v = _ye_sheath_normal(T, _ye_thermal_open_uniform(rng), temperature, mass, barrier)
    return side < 0 ? v : -v
end

include("adaptive_yee_mixed_walls.jl")

function _aep_thermal_velocity(
    model::AdaptiveYeeEMPIC{T},
    ps,
    p,
    step,
    population,
    ordinal,
    sides,
) where {T}
    rng = _aep_wall_rng(model, ps, p, step, population, ordinal)
    profile = model.wall_temperature::_AdaptiveYeeFaceVectors
    velocities = model.wall_velocity
    mass = _exact_rational(ps.m)
    contacts = count(!iszero, sides)
    return ntuple(3) do d
        side = sides[d]
        if iszero(side)
            temperature =
                sum(
                    j ->
                        iszero(sides[j]) ? zero(_CompositeQ) :
                        profile[j][_aep_face_index(sides[j])][d],
                    1:3,
                ) / contacts
            centered = _aep_draw_wall_tangent(T, rng, temperature, mass)
            velocities === nothing && return centered
            drift =
                sum(
                    j ->
                        iszero(sides[j]) ? zero(_CompositeQ) :
                        velocities[j][_aep_face_index(sides[j])][d],
                    1:3,
                ) / contacts
            iszero(drift) && return centered
            outgoing = _from_exact(T, drift + _exact_rational(centered))
            isfinite(outgoing) || throw(
                ArgumentError("adaptive EMPIC drifted thermal wall velocity is unrepresentable"),
            )
            return outgoing
        end
        temperature = profile[d][_aep_face_index(side)][d]
        return _aep_draw_wall_normal(T, rng, temperature, mass, side)
    end
end

function _aep_apply_wall_contact!(
    model,
    events::Vector{_AdaptiveYeeRestitutionEvent},
    _,
    population,
    p,
    _step,
    _ordinal,
    parameter,
    sides,
    _point,
    normal,
    _represented,
)
    incoming = map((side, v) -> iszero(side) ? zero(_CompositeQ) : v, sides, normal)
    push!(events, _AdaptiveYeeRestitutionEvent(population, p, parameter, sides, incoming))
    return ntuple(3) do d
        return iszero(sides[d]) ? normal[d] : _aep_outgoing_normal(model, d, sides[d], normal[d])
    end
end

function _aep_apply_wall_contact!(
    model,
    events::Vector{_AdaptiveYeeThermalEvent{T}},
    output,
    population,
    p,
    step,
    ordinal,
    parameter,
    sides,
    point,
    _normal,
    represented,
) where {T}
    outgoing = _aep_thermal_velocity(model, output, p, step, population, ordinal, sides)
    push!(
        events,
        _AdaptiveYeeThermalEvent(population, p, parameter, sides, point, represented, outgoing),
    )
    return map(_exact_rational, outgoing)
end

function _aep_apply_wall_contact!(
    model,
    events::Vector{_AdaptiveYeeMixedWallEvent},
    output,
    population,
    p,
    step,
    ordinal,
    parameter,
    sides,
    point,
    normal,
    _represented,
)
    outgoing =
        _aep_mixed_wall_velocity(model, output, p, step, population, ordinal, sides, point, normal)
    push!(
        events,
        _AdaptiveYeeMixedWallEvent(population, p, parameter, sides, point, normal, outgoing),
    )
    return outgoing
end

function _aep_contact_drift!(
    model::AdaptiveYeeEMPIC{T},
    events::Vector{E},
    output,
    population,
    p,
    point,
    velocity,
    h,
    impulse,
    charge,
    lengths,
    periodic,
    remaining,
    step,
) where {T,E}
    thermal = E === _AdaptiveYeeThermalEvent{T}
    mixed = E === _AdaptiveYeeMixedWallEvent
    initial_velocity = map(_exact_rational, velocity)
    normal, represented = initial_velocity, velocity
    elapsed = zero(_CompositeQ)
    used = 0
    ordinal = 0
    while elapsed < h
        interval, sides = _aep_next_contact(point, normal, lengths, periodic, h - elapsed)
        contact_point = map((x, v) -> x + interval * v, point, normal)
        if any(!iszero, sides)
            if thermal
                sides = _aep_touching_pec_faces(contact_point, lengths, periodic)
            elseif mixed
                sides = _aep_mixed_contact_faces(model, contact_point, lengths, periodic, sides)
            end
        end
        contacts = count(!iszero, sides)
        contacts <= remaining - used ||
            throw(ArgumentError("adaptive EMPIC step exceeds its PEC wall contact budget"))
        used += contacts
        elapsed += interval
        next =
            elapsed == h ?
            _aep_reflected_endpoint!(model, output, p, contact_point, lengths, periodic) :
            contact_point
        if !iszero(charge)
            _ayc_lifted_segment_current!(
                impulse,
                model.coupling,
                point,
                next,
                charge,
                lengths,
                periodic,
            )
        end
        if !iszero(contacts)
            ordinal += 1
            normal = _aep_apply_wall_contact!(
                model,
                events,
                output,
                population,
                p,
                step,
                ordinal,
                elapsed / h,
                sides,
                contact_point,
                normal,
                represented,
            )
            if thermal
                event = events[end]
                event isa _AdaptiveYeeThermalEvent{T} || throw(
                    ArgumentError("adaptive EMPIC thermal contact lacks its outgoing velocity"),
                )
                represented = event.outgoing
            end
        end
        point = next
    end
    thermal && return represented, used
    # Retain the represented velocity of axes with no numerical change,
    # including their original signed zero.
    reflected = map(normal, initial_velocity, velocity) do after, before, stored
        return after == before ? stored : _from_exact(T, after)
    end
    return reflected, used
end

function _aep_drift!(output, p, before, velocity, tau, h, lengths, periodic)
    exact = map(_exact_rational, before)
    return ntuple(3) do d
        ideal = _particle_coordinate(exact[d], _exact_rational(velocity[d]), h)
        if periodic[d]
            endpoint = _periodic_represented_lift(ideal, lengths[d])
            output.x[d][p] = endpoint.wrapped
            return endpoint.lifted
        end
        0 < ideal < _exact_rational(lengths[d]) ||
            throw(ArgumentError("adaptive EMPIC ideal drift touches or crosses a PEC wall"))
        position = _particle_coordinate(before[d], velocity[d], tau)
        0 < position < lengths[d] ||
            throw(ArgumentError("adaptive EMPIC represented drift touches or crosses a PEC wall"))
        output.x[d][p] = position
        return _exact_rational(position)
    end
end

function _aep_begin_particles!(
    model,
    source,
    destination,
    events,
    e,
    b,
    tau,
    h,
    factors,
    step,
    capture,
    rows,
    opening,
)
    coupling = model.coupling
    lengths, periodic = coupling.topology.L, coupling.topology.periodic_axes
    exact_lengths = map(_exact_rational, lengths)
    wall_trace = _aep_wall_trace(model)
    event_driven = _aep_restitution(model) || _aep_thermal(model) || _aep_mixed(model)
    remaining = model.max_wall_contacts - (opening === nothing ? 0 : opening.contact_count)
    empty!(events)
    before_charge = _aep_background_and_capture(model._background, capture)
    after_charge = copy(model._background)
    removed = if capture === nothing
        nothing
    else
        _pic_prepare_species_stages!(destination, source)
        [Int[] for _ in source]
    end
    fields = _aep_kick_fields(e, b)
    impulse = _AycTotals(length(coupling.topology.edges))
    surface = _AycTotals(capture === nothing ? 0 : length(coupling.topology.vertices))
    half = h / 2
    for (s, (old, next, factor)) in enumerate(zip(source, destination, factors))
        for p in eachindex(old.weight)
            x = ntuple(d -> old.x[d][p], 3)
            point = map(_exact_rational, x)
            velocity = ntuple(d -> old.v[d][p], 3)
            kicked = _aep_kick(coupling, fields, point, velocity, factor, half, wall_trace)
            charge = _yee_macrocharge(old, p, Val(true))
            if removed !== nothing
                capture === nothing &&
                    throw(ArgumentError("adaptive EMPIC capture lost its collector inventory"))
                velocity_q = map(_exact_rational, kicked)
                interval, sides = _aep_next_contact(point, velocity_q, exact_lengths, periodic, h)
                finish = map((a, u) -> a + interval * u, point, velocity_q)
                if any(!iszero, sides)
                    contacts = count(!iszero, sides)
                    interval > 0 && contacts <= remaining || throw(
                        ArgumentError(
                            "adaptive EMPIC capture exceeds its contact budget or starts on a wall",
                        ),
                    )
                    remaining -= contacts
                    site = _aep_canonical_wall_point(finish, exact_lengths, periodic)
                    event = _AdaptiveYeeCaptureEvent(
                        s,
                        p,
                        interval / h,
                        sides,
                        x,
                        site,
                        kicked,
                        old.id[p],
                        old.tag[p],
                        old.weight[p],
                    )
                    capture === model._capture && (capture = _aep_stage_capture(capture))
                    _aep_record_capture!(model, capture, surface, event, old, coupling)
                    push!(events, event)
                    push!(removed[s], p)
                    if !iszero(charge)
                        _ayc_nodal_charge!(before_charge, coupling, point, charge)
                        _ayc_lifted_segment_current!(
                            impulse,
                            coupling,
                            point,
                            finish,
                            charge,
                            exact_lengths,
                            periodic,
                        )
                    end
                    continue
                end
                finish = _aep_reflected_endpoint!(model, next, p, finish, exact_lengths, periodic)
                if !iszero(charge)
                    _ayc_lifted_segment_current!(
                        impulse,
                        coupling,
                        point,
                        finish,
                        charge,
                        exact_lengths,
                        periodic,
                    )
                end
            elseif event_driven
                kicked, used = _aep_contact_drift!(
                    model,
                    events,
                    next,
                    s,
                    p,
                    point,
                    kicked,
                    h,
                    impulse,
                    charge,
                    exact_lengths,
                    periodic,
                    remaining,
                    step,
                )
                remaining -= used
            elseif wall_trace
                kicked, used = _aep_specular_drift!(
                    model,
                    events,
                    next,
                    s,
                    p,
                    point,
                    kicked,
                    h,
                    impulse,
                    charge,
                    exact_lengths,
                    periodic,
                    remaining,
                )
                remaining -= used
            else
                finish = _aep_drift!(next, p, x, kicked, tau, h, lengths, periodic)
                if !iszero(charge)
                    _ayc_lifted_segment_current!(
                        impulse,
                        coupling,
                        point,
                        finish,
                        charge,
                        exact_lengths,
                        periodic,
                    )
                end
            end
            for d = 1:3
                next.v[d][p] = kicked[d]
            end
            if !iszero(charge)
                endpoint = ntuple(d -> _exact_rational(next.x[d][p]), 3)
                _ayc_nodal_charge!(before_charge, coupling, point, charge; wall_trace)
                _ayc_nodal_charge!(after_charge, coupling, endpoint, charge; wall_trace)
            end
        end
    end
    if !isempty(rows)
        capture === nothing &&
            throw(ArgumentError("adaptive EMPIC emission requires its collector inventory"))
        capture === model._capture && (capture = _aep_stage_capture(capture))
        # The launch shape and its opposite collector debit cancel at opening.
        # Only the newborn's actual drift contributes an edge current.
        _aep_emit_particles!(
            model,
            source,
            destination,
            capture,
            surface,
            after_charge,
            impulse,
            rows,
            opening,
            h,
            events,
            remaining,
        )
    end
    if capture !== nothing
        # Without an impact or launch this may still be the published collector.
        capture === model._capture || _ayc_add_totals!(capture.charge, surface)
        _aep_capture_support(model._sourced._field, capture.charge)
        after_charge += capture.charge
        sort!(events; by = event -> (event.parameter, event.population, event.particle))
    end
    current =
        AdaptiveYeeCurrent(coupling.topology, before_charge, after_charge, _ayc_totals(impulse))
    return current, capture, removed
end

function _aep_finish_particles!(model, source, destination, e, b, half, factors, removed)
    Q = _exact_rational
    change = zero(_CompositeQ)
    fields = _aep_kick_fields(e, b)
    wall_trace = _aep_wall_trace(model)
    for (s, (old, next, factor)) in enumerate(zip(source, destination, factors))
        half_mass = Q(old.m) / 2
        absorbed = removed === nothing ? nothing : removed[s]
        capture_index = 1
        for p in eachindex(old.weight)
            if absorbed !== nothing &&
               capture_index <= length(absorbed) &&
               p == absorbed[capture_index]
                change -= half_mass * Q(old.weight[p]) * sum(v -> abs2(Q(v[p])), old.v)
                capture_index += 1
                continue
            end
            point = ntuple(d -> Q(next.x[d][p]), 3)
            velocity = ntuple(d -> next.v[d][p], 3)
            kicked = _aep_kick(model.coupling, fields, point, velocity, factor, half, wall_trace)
            delta_speed_squared = zero(_CompositeQ)
            for d = 1:3
                before, after = old.v[d][p], kicked[d]
                next.v[d][p] = after
                if !iszero(old.weight[p]) && before != after
                    u, v = Q(before), Q(after)
                    delta_speed_squared += (v - u) * (v + u)
                end
            end
            iszero(delta_speed_squared) ||
                (change += half_mass * Q(old.weight[p]) * delta_speed_squared)
        end
        for p = (length(old.weight)+1):length(next.weight)
            point = ntuple(d -> Q(next.x[d][p]), 3)
            velocity = ntuple(d -> next.v[d][p], 3)
            kicked = _aep_kick(model.coupling, fields, point, velocity, factor, half, wall_trace)
            for d = 1:3
                next.v[d][p] = kicked[d]
            end
            change += half_mass * Q(next.weight[p]) * sum(v -> abs2(Q(v)), kicked)
        end
        if absorbed !== nothing && !isempty(absorbed)
            for array in _aep_arrays(next)
                deleteat!(array, absorbed)
            end
        end
    end
    return change
end

function _aep_substep!(
    model,
    source,
    destination,
    events,
    e,
    b,
    charge,
    dt,
    h,
    factors,
    clock,
    ends = nothing,
    capture = model._capture;
    emission = model._emission,
    material_charge = _ams_material_charge(model._sourced._material),
    retain_material = true,
)
    rows = _aep_opening_rows(emission, clock[2])
    opening = isempty(rows) ? nothing : _aep_opening_account(rows, source, model.coupling.topology)
    current, capture, removed = _aep_begin_particles!(
        model,
        source,
        destination,
        events,
        e,
        b,
        dt,
        h,
        factors,
        clock[2],
        capture,
        rows,
        opening,
    )
    sourced = model._sourced
    after, impulse = _ams_transition(sourced, charge, current)
    candidate, material_after, material_step = _ams_field_candidate(
        sourced,
        dt,
        e,
        b,
        charge,
        after,
        impulse,
        material_charge,
        clock;
        retain_material,
    )
    delta = _aep_finish_particles!(
        model,
        source,
        destination,
        candidate.electric_stored,
        candidate.magnetic_stored,
        h / 2,
        factors,
        removed,
    )
    if ends === nothing
        _aep_validate_wall_events(model, events, destination, candidate.step, dt; opening)
    else
        function verify_endpoint(key, d, expected)
            position = destination[key[1]].x[d][key[2]]
            _aep_wall_endpoint_match(position, expected)
            push!(ends, position)
            return nothing
        end
        _aep_validate_wall_events(
            model,
            events,
            destination,
            candidate.step,
            dt;
            verify_endpoint,
            opening,
        )
    end
    return (;
        charge = after,
        field = candidate,
        kinetic_change = delta,
        capture,
        material_after,
        material_step,
    )
end

function _aep_publish_step!(
    model,
    particles,
    result,
    dt,
    report = nothing;
    emission = model._emission,
    trace = nothing,
    material_work = nothing,
)
    sourced = model._sourced
    candidate = result.field
    if emission !== nothing
        _aep_validate_emission(
            model,
            emission,
            particles,
            model._candidate_wall_events,
            report,
            candidate.step,
            dt;
            trace,
        )
    end
    field_group = sourced._material === nothing || report === nothing ? nothing : report.field
    if sourced._material !== nothing
        _ams_material_phase(
            candidate.step,
            field_group,
            result.material_after,
            result.material_step,
            material_work,
        )
    end
    _amv_publish!(
        sourced._field,
        candidate.electric,
        candidate.magnetic,
        candidate.time,
        candidate.step,
        dt,
        candidate.roundoff_work,
    )
    _ams_publish_charge!(sourced, result.charge, candidate.current_work, field_group)
    _ams_publish_material!(
        sourced._material,
        result.material_after,
        result.material_step,
        material_work,
    )
    model._ohmic_remesh = nothing
    model._capture = result.capture
    model._emission = emission
    model._thermal_openings = trace
    model._particles, model._candidate = particles, model._particles
    model._wall_events, model._candidate_wall_events =
        model._candidate_wall_events, model._wall_events
    model.last_kinetic_change, model._last_subcycle = result.kinetic_change, report
    return model
end

function _aep_inner_receipt(result, events, positions::Vector{T}) where {T}
    field = result.field
    return _AdaptiveYeeSubstepReport{T}(
        field.current_work,
        field.roundoff_work,
        result.kinetic_change,
        copy(events),
        positions,
    )
end

function _aep_subcycle_locked!(
    model::AdaptiveYeeEMPIC{T},
    duration,
    dt,
    count,
    clock,
    e,
    b,
    charge,
    factors,
    emission,
    trace,
) where {T}
    owned, first = model._particles, model._candidate
    alternate = model._subcycle_stage
    alternate === nothing && (alternate = _aep_copy(owned, T))
    events = model._candidate_wall_events
    inner = Vector{_AdaptiveYeeSubstepReport{T}}(undef, count)
    h = _exact_rational(dt)
    ends = T[]
    material_work =
        model._sourced._material === nothing ? nothing : Vector{_CompositeQ}(undef, count)
    result = _aep_substep!(
        model,
        owned,
        first,
        events,
        e,
        b,
        charge,
        dt,
        h,
        factors,
        clock,
        ends;
        emission,
        retain_material = false,
    )
    material_work === nothing || (material_work[1] = result.field.joule_work)
    inner[1] = _aep_inner_receipt(result, events, ends)
    modified_before = result.field.modified_before
    source = first
    for i = 2:count
        destination = source === first ? alternate : first
        candidate = result.field
        clock = _validated_step_clock(candidate.time::T, candidate.step, dt::T)
        if trace !== nothing
            emission =
                _aep_prepare_emission(model, source, nothing, clock[2], h; old = emission, trace)
        end
        ends = T[]
        result = _aep_substep!(
            model,
            source,
            destination,
            events,
            candidate.electric_stored,
            candidate.magnetic_stored,
            result.charge,
            dt,
            h,
            factors,
            clock,
            ends,
            result.capture;
            emission,
            material_charge = result.material_after,
            retain_material = i == count,
        )
        material_work === nothing || (material_work[i] = result.field.joule_work)
        inner[i] = _aep_inner_receipt(result, events, ends)
        source = destination
    end

    kinetic_before = _kinetic_energy_rational(owned)
    kinetic_after = _kinetic_energy_rational(source)
    kinetic_after - kinetic_before == sum(receipt -> receipt.kinetic_change, inner) ||
        throw(ArgumentError("adaptive EMPIC subcycle kinetic change does not telescope"))
    candidate = result.field
    field = _ams_subcycle_report(
        model._sourced._field,
        duration,
        count,
        sum(receipt -> receipt.current_work, inner),
        sum(receipt -> receipt.roundoff_work, inner),
        modified_before,
        candidate.modified_after,
    )
    _ams_validate_subcycle(field, candidate.time, candidate.step, dt, candidate.modified_after)
    report = _AdaptiveYeeSubcycleReport(
        field,
        kinetic_before,
        kinetic_after,
        model._regrid_count,
        model._mesh_work,
        inner,
    )
    _aep_publish_step!(model, source, result, dt, report; emission, trace, material_work)
    model._subcycle_stage = source === first ? alternate : first
    return model
end

"""
    step!(model::AdaptiveYeeEMPIC, dt; substeps=1, emissions=nothing)

Advance the owned particles and Maxwell cochains together. The represented
drift supplies the exact Whitney current for each synchronized field step.
For multiple global substeps, the represented full duration must split exactly
into equal positive inner steps that agree with the fixed field step. Every
inner step recomputes its particle path and current and the group publishes once.
For `:open`, prescribed emissions join the first inner flight when all
configured thermal sources are unlimited. Thermal inflow accrues and
launches at each inner opening, with any finite stock applied before
the combined birth budget.
"""
function step!(
    model::AdaptiveYeeEMPIC{T},
    dt::Real;
    substeps::Integer = 1,
    emissions = nothing,
) where {T}
    _aep_acquire(model)
    try
        1 <= substeps <= typemax(Int) ||
            throw(ArgumentError("adaptive EMPIC substeps must be a positive Int"))
        count = Int(substeps)
        if model._multirate !== nothing
            return _aep_multirate_step!(model, dt, count, emissions)
        end
        sourced = model._sourced
        field = sourced._field
        _ams_storage(sourced)
        duration, tau, group_clock = if count == 1
            single = _amv_duration(field, dt)
            (single, single, nothing)
        else
            _amv_subcycle_phase(field, dt, count)
        end
        _aep_clock(model)
        e, b = _amv_fields(field, field.electric, field.magnetic)
        charge = _ams_charge(field.topology, sourced._charge)
        if iszero(tau)
            _aep_prepare_emission(model, model._particles, emissions, field.step, zero(_CompositeQ))
            isequal(_aep_charge(model, model._particles), charge) || throw(
                ArgumentError("adaptive EMPIC particle source and prescribed nodal charge differ"),
            )
            return model
        end

        factors = [_boris_exact_factor(_validated_boris_factor(ps)) for ps in model._particles]
        h = _exact_rational(tau)
        clock = group_clock === nothing ? _amv_positive_clock(field, tau::T) : group_clock
        trace = _aep_new_opening_trace(model, clock[2], count)
        emission = _aep_prepare_emission(model, model._particles, emissions, clock[2], h; trace)
        if count != 1
            return _aep_subcycle_locked!(
                model,
                duration,
                tau,
                count,
                clock,
                e,
                b,
                charge,
                factors,
                emission,
                trace,
            )
        end
        result = _aep_substep!(
            model,
            model._particles,
            model._candidate,
            model._candidate_wall_events,
            e,
            b,
            charge,
            tau,
            h,
            factors,
            clock;
            emission,
        )
        return _aep_publish_step!(model, model._candidate, result, tau; emission, trace)
    finally
        _aep_release(model)
    end
end

function _aep_same_wall_event(a, b)
    return typeof(a) === typeof(b) &&
           a.population == b.population &&
           a.particle == b.particle &&
           isequal(a.parameter, b.parameter) &&
           a.sides == b.sides &&
           isequal(a.incoming_normal, b.incoming_normal)
end

function _aep_same_wall_event(a::_AdaptiveYeeThermalEvent, b::_AdaptiveYeeThermalEvent)
    return typeof(a) === typeof(b) &&
           a.population == b.population &&
           a.particle == b.particle &&
           isequal(a.parameter, b.parameter) &&
           a.sides == b.sides &&
           isequal(a.point, b.point) &&
           isequal(a.incoming, b.incoming) &&
           isequal(a.outgoing, b.outgoing)
end

function _aep_same_wall_event(a::_AdaptiveYeeCaptureEvent, b::_AdaptiveYeeCaptureEvent)
    return typeof(a) === typeof(b) &&
           all(name -> isequal(getfield(a, name), getfield(b, name)), fieldnames(typeof(a)))
end

function _aep_same_wall_event(a::_AdaptiveYeeMixedWallEvent, b::_AdaptiveYeeMixedWallEvent)
    return all(name -> isequal(getfield(a, name), getfield(b, name)), fieldnames(typeof(a)))
end

function _aep_validate_inner_wall(
    model,
    entry,
    particles,
    step,
    dt,
    latest,
    later_population_loss,
    opening,
)
    positions = entry.wall_endpoints
    position_index = Ref(0)
    function verify_endpoint(key, d, expected)
        index = position_index[] + 1
        index <= length(positions) ||
            throw(ArgumentError("adaptive EMPIC substep wall endpoint history is incomplete"))
        position_index[] = index
        _aep_wall_endpoint_match(positions[index], expected)
        latest && _aep_wall_endpoint_match(particles[key[1]].x[d][key[2]], expected)
        return nothing
    end
    _aep_validate_wall_events(
        model,
        entry.wall_events,
        particles,
        step,
        dt;
        verify_endpoint,
        later_population_loss,
        opening,
    )
    position_index[] == length(positions) ||
        throw(ArgumentError("adaptive EMPIC substep has extra wall endpoint history"))
    return nothing
end

_aep_mesh_ledger(model) =
    (count = model._regrid_count, work = model._mesh_work, last = model._last_regrid)

function _aep_validate_subcycle_field(report, phase, modified, mesh)
    0 <= report.regrid_count <= mesh.count && isfinite(report.mesh_work) ||
        throw(ArgumentError("adaptive EMPIC subcycle has an invalid mesh receipt"))
    if mesh.count == report.regrid_count
        mesh.work == report.mesh_work ||
            throw(ArgumentError("adaptive EMPIC subcycle mesh work changed without a regrid"))
    else
        mesh.last !== nothing && mesh.last.step == phase.step ||
            throw(ArgumentError("adaptive EMPIC subcycle mesh work differs from its end phase"))
    end
    physical_end = modified - (mesh.work - report.mesh_work)
    _ams_validate_subcycle(report.field, phase.time, phase.step, phase.last_dt, physical_end)
    return nothing
end

function _aep_validate_subcycle(
    model::AdaptiveYeeEMPIC{T},
    report,
    particles,
    events,
    phase,
    kinetic_change,
    current_work,
    modified,
    mesh;
    kinetic = _kinetic_energy_rational(particles),
    emission = model._emission,
    trace = model._thermal_openings,
) where {T}
    report isa _AdaptiveYeeSubcycleReport{T} ||
        throw(ArgumentError("adaptive EMPIC subcycle report has the wrong precision"))
    _aep_validate_subcycle_field(report, phase, modified, mesh)
    length(report.inner) == report.field.substeps ||
        throw(ArgumentError("adaptive EMPIC subcycle is missing inner receipts"))
    last = report.inner[end]
    last.current_work == current_work &&
        last.roundoff_work == phase.last_roundoff_work &&
        last.kinetic_change == kinetic_change &&
        length(last.wall_events) == length(events) &&
        all(pair -> _aep_same_wall_event(pair...), zip(last.wall_events, events)) ||
        throw(ArgumentError("adaptive EMPIC final inner receipt differs from its published phase"))

    later_population_loss = _aep_capture(model) ? zeros(Int, length(particles)) : nothing
    for i in reverse(eachindex(report.inner))
        entry = report.inner[i]
        all(isfinite, (entry.current_work, entry.roundoff_work, entry.kinetic_change)) ||
            throw(ArgumentError("adaptive EMPIC inner work receipt must be finite"))
        step = report.field.start_step + i
        opening = _aep_opening_context(model, emission, step, particles; trace)
        _aep_validate_inner_wall(
            model,
            entry,
            particles,
            step,
            phase.last_dt,
            i == report.field.substeps,
            later_population_loss,
            opening,
        )
        if later_population_loss !== nothing
            for event in entry.wall_events
                s = event.population
                later_population_loss[s] = Base.checked_add(later_population_loss[s], 1)
            end
            if opening !== nothing
                later_population_loss .-= opening.counts
            end
        end
    end
    sum(entry -> entry.current_work, report.inner) == report.field.current_work &&
        sum(entry -> entry.roundoff_work, report.inner) == report.field.roundoff_work &&
        isfinite(report.kinetic_before) &&
        report.kinetic_before >= 0 &&
        report.kinetic_after == kinetic &&
        sum(entry -> entry.kinetic_change, report.inner) == kinetic - report.kinetic_before ||
        throw(ArgumentError("adaptive EMPIC subcycle work or kinetic receipt does not telescope"))
    return nothing
end

function _aep_regrid_phase(
    coupling,
    field::AdaptiveMaxwellVacuum{T},
    count,
    work,
    last,
    time,
    step,
    dt,
    e,
    b,
) where {T}
    count isa Int && count >= 0 && work isa _CompositeQ && isfinite(work) ||
        throw(ArgumentError("adaptive EMPIC regrid ledger has invalid values"))
    if iszero(count)
        last === nothing && iszero(work) ||
            throw(ArgumentError("adaptive EMPIC unmodified mesh has a regrid receipt"))
        return nothing
    end
    mesh = coupling.mesh
    last isa _AdaptiveYeeRegridReport{T} &&
        0 <= last.step <= step &&
        0 <= last.time <= time &&
        isequal(last.time, _fixed_step_replayed_time(dt, last.step)) &&
        isequal(last.after_refinements, mesh.refinements) &&
        !isequal(last.before_refinements, last.after_refinements) ||
        throw(ArgumentError("adaptive EMPIC regrid receipt differs from its phase or topology"))
    before = CartesianAMRHierarchy(
        mesh.nbase,
        mesh.L,
        last.before_refinements;
        periodic = mesh.periodic_axes,
    )
    isequal(before.refinements, last.before_refinements) ||
        throw(ArgumentError("adaptive EMPIC prior regrid topology is not canonical"))
    energies = (last.field_before, last.field_transferred, last.field_corrected, last.field_after)
    all(x -> isfinite(x) && x >= 0, energies) &&
        (count != 1 || work == last.field_after - last.field_before) ||
        throw(ArgumentError("adaptive EMPIC regrid field-energy receipt differs"))
    if last.step == step
        electric, magnetic = _amv_fields(field, e, b)
        curl = adaptive_yee_curl(field.topology, electric)
        energy = _amv_energies(field, electric, magnetic, curl, _exact_rational(dt)).modified
        last.field_after == energy ||
            throw(ArgumentError("adaptive EMPIC regrid receipt differs from the current field"))
    end
    return nothing
end

"""
    regrid!(model::AdaptiveYeeEMPIC, mesh::CartesianAMRHierarchy)

Replace the hierarchy at a synchronized boundary, retaining particles,
background density, global clock and previous physical-step receipts. Transfer
oriented fields by geometric integration and correct bulk electric Gauss with
an exact gradient through the new permittivity-weighted Hodge. Conducting
charge transfers separately from fresh particle deposition. New leaves must
preserve the material profiles, and the stored positive step must fit the
new field bound. In multirate mode the macro duration remains fixed. The new
hierarchy selects its own admissible fine cadence and keeps the global clock.
"""
function regrid!(model::AdaptiveYeeEMPIC{T}, mesh::CartesianAMRHierarchy{3,T}) where {T}
    _aep_acquire(model)
    try
        return _aep_regrid_locked!(model, mesh, _aep_regrid_inputs(model))
    finally
        _aep_release(model)
    end
end

function _aep_regrid_inputs(model)
    if model._multirate !== nothing
        phase = _aep_multirate_boundary(model)
        return phase.e, phase.b
    end
    sourced = model._sourced
    field = sourced._field
    _ams_storage(sourced)
    _amv_phase(field, field.time, field.step, field.last_dt, field.last_roundoff_work)
    electric, magnetic = _amv_fields(field, field.electric, field.magnetic)
    _aep_clock(model)
    opening = _aep_opening_context(model, model._emission, field.step, model._particles)
    _aep_validate_wall_events(
        model,
        model._wall_events,
        model._particles,
        field.step,
        field.last_dt;
        opening,
    )
    isequal(_aep_charge(model, model._particles), sourced._charge) ||
        throw(ArgumentError("adaptive EMPIC regrid requires its original endpoint charge"))
    return electric, magnetic
end

function _aep_regrid_capture(capture, coupling, field)
    capture === nothing && return nothing
    surface = _aep_capture_surface(coupling, field, capture.sites)
    return _AdaptiveYeeCaptureState(
        capture.sites,
        surface,
        capture.initial_counts,
        capture.initial_charge,
        capture.counts,
        capture.population_charge,
        capture.faces,
    )
end

function _aep_transfer_state(
    old_coupling,
    old_sourced::AdaptiveMaxwellSourced{T},
    fields,
    particles,
    capture,
    background_density,
    wall_trace,
    mesh;
    retime = nothing,
) where {T}
    old_mesh = old_coupling.mesh
    field = old_sourced._field
    old_e, old_b = fields
    next = AdaptiveYeeCoupling(mesh; legacy_numbering = old_coupling.topology.legacy_numbering)
    next_sourced = _ams_regrid_model(old_sourced, old_mesh, mesh, next.topology)
    next_field = next_sourced._field
    if retime === nothing
        _amv_phase(next_field, field.time, field.step, field.last_dt, field.last_roundoff_work)
    else
        next_sourced._material === nothing ||
            throw(ArgumentError("adaptive EMPIC multirate transfer requires zero conductivity"))
    end
    background = _aep_background(next, background_density)
    capture = _aep_regrid_capture(capture, next, next_field)
    charge = _aep_charge(next, background, particles, wall_trace, capture)
    material = next_sourced._material
    if material !== nothing
        _ams_regrid_charge!(next_sourced, next, old_sourced; transfer_prescribed = false)
        # The physical receipt retains its original field arrays and mesh.
        # The pending replay also retains any grouped Joule work.
        material.last_step = old_sourced._material.last_step
    end
    sum(charge; init = zero(_CompositeQ)) == sum(old_sourced._charge; init = zero(_CompositeQ)) ||
        throw(ArgumentError("adaptive EMPIC regrid changed the physical charge inventory"))

    old_curl = adaptive_yee_curl(field.topology, old_e)
    # Dyadic kicks account physical energy. Only the single-rate stencil
    # carries a timestep-dependent correction to its field invariant.
    h = retime === nothing ? _exact_rational(field.last_dt) : zero(_CompositeQ)
    old_modified = _amv_energies(field, old_e, old_b, old_curl, h).modified
    e, b, transferred_curl = _ayc_transfer_fields(old_coupling, next, old_e, old_b, old_curl)
    adaptive_yee_curl(next.topology, e) == transferred_curl ||
        throw(ArgumentError("adaptive Yee field transfer does not commute with curl"))
    _amv_magnetic_periods(next.topology, b) == _amv_magnetic_periods(field.topology, old_b) ||
        throw(ArgumentError("adaptive Yee field transfer changed a magnetic seam flux"))
    _ayc_verify_divergence_transfer(old_coupling, next, old_b, b)
    _amv_pec(next_field._hodge, e, b)

    represented = _amv_electric_charge(next_field, _ayh_apply(next_field._hodge.electric, e))
    total_charge = material === nothing ? charge : charge + material.charge
    corrected = e + _ams_gauss_electric(next_field, total_charge - represented)
    adaptive_yee_curl(next.topology, corrected) == transferred_curl ||
        throw(ArgumentError("adaptive Yee Gauss correction changed the transferred curl"))
    if retime !== nothing
        actual = _amv_electric_charge(next_field, _ayh_apply(next_field._hodge.electric, corrected))
        free = next_field._hodge.free_vertices
        all(i -> !free[i] || actual[i] == total_charge[i], eachindex(free)) ||
            throw(ArgumentError("adaptive EMPIC multirate transfer violates bulk Gauss"))
    end
    _amv_pec(next_field._hodge, corrected, b)
    electric, magnetic = _amv_materialize(T, corrected), _amv_materialize(T, b)
    stored_e, stored_b = _amv_fields(next_field, electric, magnetic)
    stored_curl = adaptive_yee_curl(next.topology, stored_e)

    transferred = _amv_energies(next_field, e, b, transferred_curl, h)
    corrected_energy =
        transferred.modified - transferred.electric +
        _ayh_square(next_field._hodge.electric, corrected) / 2
    report = _AdaptiveYeeRegridReport(
        retime === nothing ? field.time : retime.time,
        retime === nothing ? field.step : retime.step,
        old_mesh.refinements,
        next.mesh.refinements,
        old_modified,
        transferred.modified,
        corrected_energy,
        _amv_energies(next_field, stored_e, stored_b, stored_curl, h).modified,
    )
    if retime === nothing
        _amv_publish!(
            next_field,
            electric,
            magnetic,
            field.time,
            field.step,
            field.last_dt,
            field.last_roundoff_work,
        )
        _ams_publish_charge!(next_sourced, charge, old_sourced.last_current_work)
    else
        _amv_publish!(next_field, electric, magnetic, zero(T), 0, zero(T), zero(_CompositeQ))
        _ams_publish_charge!(next_sourced, charge, zero(_CompositeQ))
    end
    return (; coupling = next, sourced = next_sourced, background, capture, report)
end

function _aep_ohmic_remesh(model, refinements)
    sourced = model._sourced
    sourced._material === nothing && return nothing
    prior = model._ohmic_remesh
    if prior === nothing
        return _AdaptiveYeeOhmicRemesh(_ams_fixed_checkpoint_snapshot(sourced), Tuple[refinements])
    end
    return _AdaptiveYeeOhmicRemesh(prior.physical, Tuple[prior.meshes..., refinements])
end

function _aep_regrid_locked!(
    model::AdaptiveYeeEMPIC{T},
    mesh::CartesianAMRHierarchy{3,T},
    fields,
) where {T}
    old_coupling = model.coupling
    old_mesh = old_coupling.mesh
    old_sourced = model._sourced
    field = old_sourced._field
    mesh.nbase == old_mesh.nbase &&
        isequal(mesh.L, old_mesh.L) &&
        mesh.periodic_axes == old_mesh.periodic_axes &&
        mesh.neumann_axes == old_mesh.neumann_axes ||
        throw(ArgumentError("adaptive EMPIC regrid must preserve base/domain and boundaries"))
    if isequal(mesh.refinements, old_mesh.refinements)
        _camr_validate(mesh)
        return model
    end
    model._multirate === nothing || return _aep_multirate_regrid!(model, mesh, fields)
    count = Base.checked_add(model._regrid_count, 1)
    staged = _aep_transfer_state(
        old_coupling,
        old_sourced,
        fields,
        model._particles,
        model._capture,
        model.background_density,
        _aep_resident_wall_trace(model),
        mesh,
    )
    report = staged.report
    work = model._mesh_work + (report.field_after - report.field_before)
    subcycle = model._last_subcycle
    if subcycle !== nothing
        _aep_validate_subcycle_field(subcycle, field, report.field_before, _aep_mesh_ledger(model))
        _aep_validate_subcycle_field(
            subcycle,
            field,
            report.field_after,
            (; count, work, last = report),
        )
    end
    remesh = _aep_ohmic_remesh(model, mesh.refinements)
    model.coupling, model._sourced, model._background =
        staged.coupling, staged.sourced, staged.background
    model._capture = staged.capture
    model._regrid_count, model._mesh_work, model._last_regrid = count, work, report
    model._ohmic_remesh = remesh
    return model
end

const _AepEnvelope = Tuple{NTuple{6,_CompositeQ},NTuple{6,_CompositeQ}}
_aep_envelope_union(a, b) = (map(min, a[1], b[1]), map(max, a[2], b[2]))
_aep_oscillation(envelope) = maximum(map(-, envelope[2], envelope[1]))

function _aep_leaf_envelope(tetrahedra, e, b, speed)
    zero_q = zero(_CompositeQ)
    electric = fill(zero_q, 3, 4)
    envelope = nothing
    for tet in tetrahedra
        gradients = _ayc_gradients(tet)
        fill!(electric, zero_q)
        # At a tetrahedron vertex one barycentric weight is one and the rest
        # vanish. Compute every electric cochain once for all four traces.
        for ((i, j), row) in zip(_AYC_TETRA_EDGES, tet.edges)
            coefficient = _ayt_incidence_sum(row, e)
            for d = 1:3
                electric[d, i] += coefficient * gradients[j][d]
                electric[d, j] -= coefficient * gradients[i][d]
            end
        end
        flux = map(row -> _ayt_incidence_sum(row, b), tet.magnetic)
        scale = speed / (3 * tet.volume)
        slope = scale * sum(flux)
        origin = ntuple(d -> -scale * sum(i -> flux[i] * tet.points[i][d], 1:4), 3)
        for (i, point) in enumerate(tet.points)
            values = (
                electric[1, i],
                electric[2, i],
                electric[3, i],
                (slope * point[1] + origin[1]),
                (slope * point[2] + origin[2]),
                (slope * point[3] + origin[3]),
            )
            sample = (values, values)
            envelope = envelope === nothing ? sample : _aep_envelope_union(envelope, sample)
        end
    end
    return envelope::_AepEnvelope
end

function _aep_field_envelopes(coupling::AdaptiveYeeCoupling, e, b, speed)
    mesh = coupling.mesh
    leaf_ranges = [_aep_leaf_envelope(tets, e, b, speed) for tets in coupling.tetrahedra]
    neighbors = copy(leaf_ranges)
    for face in coupling.topology.faces
        left, right = face.cells
        (iszero(left) || iszero(right)) && continue
        # Always read the original leaf envelopes. A face traversal must not
        # propagate one neighbor's range through a second face.
        neighbors[left] = _aep_envelope_union(neighbors[left], leaf_ranges[right])
        neighbors[right] = _aep_envelope_union(neighbors[right], leaf_ranges[left])
    end
    envelopes = Dict{Tuple{Int,NTuple{3,Int}},_AepEnvelope}()
    for i in eachindex(mesh.addresses, neighbors)
        envelopes[mesh.addresses[i]] = neighbors[i]
    end
    for refinement in sort!(collect(mesh.refinements); rev = true)
        address = refinement::Tuple{Int,NTuple{3,Int}}
        children = _camr_children(address)
        envelopes[address] = reduce(_aep_envelope_union, (envelopes[child] for child in children))
    end
    return envelopes
end

function _aep_refinement_cap(mesh, max_leaves)
    base = prod(BigInt, mesh.nbase)
    max_leaves >= base ||
        throw(ArgumentError("adaptive EMPIC leaf budget cannot fit the base mesh"))
    # A refinement replaces one leaf by eight, adding seven valid leaves.
    return Int(fld(BigInt(max_leaves) - base, 7))
end

function _aep_adaptation(model::AdaptiveYeeEMPIC, fields, hi, lo, maximum_level, margin, max_leaves)
    coupling = model.coupling
    mesh = coupling.mesh
    maximum_level >= maximum(first, mesh.addresses) ||
        throw(ArgumentError("adaptive EMPIC max_level is below the current deepest leaf"))
    cap = _aep_refinement_cap(mesh, max_leaves)
    denominators = _aca_denominators(mesh.nbase, maximum_level)
    e, b = fields
    speed = _exact_rational(model._sourced._field.c)
    envelopes = _aep_field_envelopes(coupling, e, b, speed)
    score(address) = _aep_oscillation(envelopes[address])

    refined = Set{Tuple{Int,NTuple{3,Int}}}()
    for address in mesh.refinements
        push!(refined, address::Tuple{Int,NTuple{3,Int}})
    end
    for address in sort!(collect(refined); rev = true)
        any(child -> child in refined, _camr_children(address)) && continue
        score(address) <= lo && delete!(refined, address)
    end
    tags = [
        address for address in _aca_leaves(mesh.nbase, refined) if
        address[1] < maximum_level && score(address) > hi
    ]
    _aca_check_refinement_cap(refined, cap)
    _aca_buffer_tags!(refined, mesh, tags, denominators, margin; cap)
    _aca_balance!(refined, mesh, denominators, maximum_level; cap)
    return Tuple(sort!(collect(refined)))
end

"""
    adapt!(model::AdaptiveYeeEMPIC; refine_threshold, coarsen_threshold,
           max_level, buffer=0, max_leaves=typemax(Int))

Select refinement and coarsening from the exact oscillation of Whitney E and
speed-scaled Raviart–Thomas B over each leaf and its face neighbors. Complete
low-oscillation families may coarsen. High leaves, their buffer, and Cartesian
2:1 balance must fit the depth and leaf budgets. Accept the result through the
same synchronized field and particle transfer as `regrid!`.
"""
function adapt!(
    model::AdaptiveYeeEMPIC;
    refine_threshold::_AycScalar,
    coarsen_threshold::_AycScalar,
    max_level::Integer,
    buffer::Integer = 0,
    max_leaves::Integer = typemax(Int),
)
    isfinite(refine_threshold) && isfinite(coarsen_threshold) ||
        throw(ArgumentError("adaptive EMPIC oscillation thresholds must be finite"))
    hi, lo = _exact_rational(refine_threshold), _exact_rational(coarsen_threshold)
    0 <= lo <= hi && (iszero(hi) || lo < hi) ||
        throw(ArgumentError("adaptive EMPIC requires separate nonnegative oscillation thresholds"))
    0 <= max_level <= typemax(Int) &&
        0 <= buffer <= typemax(Int) &&
        0 < max_leaves <= typemax(Int) ||
        throw(ArgumentError("adaptive EMPIC adaptation sizes must fit supported Int bounds"))

    _aep_acquire(model)
    try
        fields = _aep_regrid_inputs(model)
        mesh = model.coupling.mesh
        refinements =
            _aep_adaptation(model, fields, hi, lo, Int(max_level), Int(buffer), Int(max_leaves))
        isequal(refinements, mesh.refinements) && return model
        next = CartesianAMRHierarchy(mesh.nbase, mesh.L, refinements; periodic = mesh.periodic_axes)
        return _aep_regrid_locked!(model, next, fields)
    finally
        _aep_release(model)
    end
end

"""Return detached snapshots of the owned particle populations."""
function adaptive_yee_particles(model::AdaptiveYeeEMPIC{T}) where {T}
    _aep_acquire(model)
    try
        return _aep_copy(model._particles, T)
    finally
        _aep_release(model)
    end
end

"""Return the represented field, charge and signed particle/field work ledger."""
function adaptive_maxwell_diagnostics(model::AdaptiveYeeEMPIC)
    _aep_acquire(model)
    try
        model._multirate === nothing || return _aep_multirate_diagnostics(model)
        field = model._sourced._field
        _aep_clock(model)
        emission, subcycle = model._emission, model._last_subcycle
        trace = model._thermal_openings
        opening = _aep_opening_context(model, emission, field.step, model._particles)
        _aep_validate_wall_events(
            model,
            model._wall_events,
            model._particles,
            field.step,
            field.last_dt;
            opening,
        )
        material = model._sourced._material
        if material !== nothing
            isequal(_aep_charge(model, model._particles), model._sourced._charge) || throw(
                ArgumentError("adaptive EMPIC particle source and prescribed nodal charge differ"),
            )
        end
        diagnostics = _ams_diagnostics_locked(model._sourced)
        particle_current = get(diagnostics, :last_prescribed_work, diagnostics.last_current_work)
        kinetic = _kinetic_energy_rational(model._particles)
        particle_work_defect = model.last_kinetic_change - particle_current
        accounted_defect = particle_work_defect + diagnostics.last_roundoff_work
        joule_work = get(diagnostics, :last_joule_work, zero(_CompositeQ))
        account = merge(
            diagnostics,
            (
                kinetic_energy = kinetic,
                last_kinetic_change = model.last_kinetic_change,
                particle_work_defect = particle_work_defect,
                last_modified_total_energy_defect = accounted_defect - joule_work,
            ),
        )
        if material !== nothing
            account = merge(
                account,
                (
                    last_particle_current_work = particle_current,
                    last_modified_total_energy_defect_after_joule = accounted_defect,
                ),
            )
        end
        launch_energy = zero(_CompositeQ)
        if _aep_wall_trace(model)
            launch_energy = _aep_validate_emission(
                model,
                emission,
                model._particles,
                model._wall_events,
                subcycle,
                field.step,
                field.last_dt,
            )
            _aep_validate_capture_state(model, model._capture, model._particles, field.step)
            events = _aep_report_events(subcycle, model._wall_events)
            _aep_validate_capture_history(model._capture, events, model._particles; emission, trace)
            wall = _aep_wall_receipts(model)
            emission === nothing ||
                (wall = _aep_emission_diagnostics(model, wall, emission, field.step))
            thermal = _aep_thermal_inflow_diagnostics(model, trace, field.step, field.last_dt)
            thermal === nothing || (wall = merge(wall, (thermal_inflow = thermal,)))
            account = merge(account, wall)
            if _aep_restitution(model) ||
               _aep_thermal(model) ||
               _aep_mixed(model) ||
               _aep_capture(model)
                account = merge(
                    account,
                    (;
                        particle_work_defect_after_wall = particle_work_defect - wall.wall_work -
                                                          wall.wall_velocity_roundoff_work
                    ),
                )
            end
        end
        if subcycle !== nothing
            _aep_validate_subcycle(
                model,
                subcycle,
                model._particles,
                model._wall_events,
                field,
                model.last_kinetic_change,
                diagnostics.last_current_work,
                diagnostics.modified_energy,
                _aep_mesh_ledger(model);
                kinetic,
            )
            account = merge(account, (; last_subcycle = deepcopy(subcycle)))
            if material !== nothing
                remesh = model._ohmic_remesh
                by_interval =
                    remesh === nothing ? material.subcycle_work :
                    remesh.physical.material.subcycle_work
                by_interval !== nothing &&
                    length(by_interval) == subcycle.field.substeps &&
                    all(value -> isfinite(value) && value >= 0, by_interval) &&
                    last(by_interval) == joule_work || throw(
                    ArgumentError(
                        "adaptive EMPIC grouped Joule work differs from the particle phase",
                    ),
                )
                joule = sum(by_interval)
                account = merge(
                    account,
                    (
                        subcycle_joule_work = joule,
                        subcycle_joule_work_by_interval = deepcopy(by_interval),
                        subcycle_particle_current_work = subcycle.field.current_work - joule,
                    ),
                )
            end
            events = _aep_report_events(subcycle, model._wall_events)
            if _aep_thermal(model)
                ledger = _aep_thermal_ledger(model, events, model._particles)
                account = merge(
                    account,
                    (subcycle_thermal_wall = merge(ledger, _aep_thermal_totals(model, ledger)),),
                )
            elseif _aep_mixed(model)
                ledger = _aep_mixed_wall_ledger(
                    model,
                    (entry.wall_events for entry in subcycle.inner),
                    model._particles,
                )
                account = merge(account, (subcycle_mixed_wall = ledger,))
            elseif _aep_capture(model)
                amounts = _aep_capture_step_amounts(events, model._particles)
                account = merge(
                    account,
                    (
                        subcycle_capture = (
                            count = amounts.count_by_population,
                            charge = amounts.charge_by_population,
                            faces = amounts.faces,
                            wall_energy = sum(a -> a.energy, amounts.faces),
                        ),
                    ),
                )
                if emission !== nothing
                    account = merge(
                        account,
                        (
                            subcycle_wall_work = launch_energy -
                                                 account.subcycle_capture.wall_energy,
                        ),
                    )
                end
            end
        end
        iszero(model._regrid_count) && return account
        return merge(
            account,
            (
                regrid_count = model._regrid_count,
                mesh_work = deepcopy(model._mesh_work),
                last_regrid = deepcopy(model._last_regrid),
            ),
        )
    finally
        _aep_release(model)
    end
end

include("adaptive_yee_empic_multirate.jl")
