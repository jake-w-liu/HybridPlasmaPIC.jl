struct _YeeEMLayerLedger
    initial_energy::_YeeLayerQ
    last_face_loss::NTuple{2,_YeeLayerQ}
    total_face_loss::NTuple{2,_YeeLayerQ}
    last_work::_YeeLayerQ
    total_work::_YeeLayerQ
    last_defect::_YeeLayerQ
    total_defect::_YeeLayerQ
end

const _YeeEMDamping = NTuple{2,Vector{_YeeLayerQ}}

const _YeeEMDriftOpening{T} = @NamedTuple{
    time::T,
    fields::YeeFields{1,T},
    positions::Vector{Vector{T}},
    velocities::Vector{NTuple{3,Vector{T}}},
}

struct _YeeEMLayer{T}
    cells::NTuple{1,NTuple{2,Int}}
    peak_rate::NTuple{1,NTuple{2,T}}
    profile::Symbol
    before::YeeFields{1,T}
    damping::Base.RefValue{Union{Nothing,Tuple{T,_YeeEMDamping}}}
    ledger::Base.RefValue{_YeeEMLayerLedger}
    free_opening::Base.RefValue{Union{Nothing,_YeeEMDriftOpening{T}}}
end

function _ye_empty_layer_ledger(energy)
    z = zero(_YeeLayerQ)
    return _YeeEMLayerLedger(energy, (z, z), (z, z), z, z, z, z)
end

_ye_make_layer(g::YeeGrid{1}, ::Nothing) = nothing
function _ye_make_layer(g::YeeGrid{1,T}, options) where {T}
    options isa NamedTuple &&
        haskey(options, :cells) &&
        haskey(options, :peak_rate) &&
        all(name -> name in (:cells, :peak_rate, :profile), keys(options)) ||
        throw(ArgumentError("conductive_layer requires cells and peak_rate, with optional profile"))
    profile = get(options, :profile, :quadratic)
    cells, rates = _yee_profile_config(g, options.cells, options.peak_rate, profile)
    all(iszero, only(cells)) && return nothing
    return _YeeEMLayer{T}(
        cells,
        rates,
        profile,
        YeeFields(g),
        Ref{Union{Nothing,Tuple{T,_YeeEMDamping}}}(nothing),
        Ref(_ye_empty_layer_ledger(zero(_YeeLayerQ))),
        Ref{Union{Nothing,_YeeEMDriftOpening{T}}}(nothing),
    )
end

struct _YeeEMCaptureEvent{T}
    population::Int
    id::UInt64
    tag::UInt32
    q::T
    m::T
    weight::T
    velocity::NTuple{3,T}
    side::Int
    death_work::_YeeLayerQ
    death_field_defect::_YeeLayerQ
    death_row_residual::_YeeLayerQ
end

struct _YeeEMDriftContact{T}
    start::T
    elapsed::_YeeLayerQ
    live_work::NTuple{2,_YeeLayerQ}
end

struct _YeeEMClusterArrival{T}
    population::Int
    slot::Int
    id::UInt64
    tag::UInt32
    q::T
    m::T
    weight::T
    velocity::NTuple{3,T}
    side::Int
    start::T
end

struct _YeeEMDriftCluster{T}
    elapsed::_YeeLayerQ
    arrivals::Vector{_YeeEMClusterArrival{T}}
    live_work::_YeeLayerQ
    death_work_per_charge::NTuple{2,_YeeLayerQ}
    death_energy_change::_YeeLayerQ
    death_field_defect::_YeeLayerQ
    death_row_residual::_YeeLayerQ
end

struct _YeeEMClusterFlight{T}
    clusters::Vector{_YeeEMDriftCluster{T}}
    final_live_work::_YeeLayerQ
end

struct _YeeEMCaptureLedger{T}
    initial_counts::Tuple{Vararg{Int}}
    initial_charges::Tuple{Vararg{_YeeLayerQ}}
    total_count::NTuple{2,Int}
    total_charge::NTuple{2,_YeeLayerQ}
    total_impulse::NTuple{2,NTuple{3,_YeeLayerQ}}
    total_kinetic::NTuple{2,_YeeLayerQ}
    total_death_work::NTuple{2,_YeeLayerQ}
    last_event::Union{Nothing,_YeeEMCaptureEvent{T}}
    last_transport_work::_YeeLayerQ
    last_field_before::_YeeLayerQ
    last_field_defect::_YeeLayerQ
    last_total_defect::_YeeLayerQ

    function _YeeEMCaptureLedger{T}(
        initial_counts::Tuple{Vararg{Int}},
        initial_charges::Tuple{Vararg{_YeeLayerQ}},
        total_count::NTuple{2,Int},
        total_charge::NTuple{2,_YeeLayerQ},
        total_impulse::NTuple{2,NTuple{3,_YeeLayerQ}},
        total_kinetic::NTuple{2,_YeeLayerQ},
        total_death_work::NTuple{2,_YeeLayerQ},
        last_event::Union{Nothing,_YeeEMCaptureEvent{T}},
        last_transport_work::_YeeLayerQ,
        last_field_before::_YeeLayerQ,
        last_field_defect::_YeeLayerQ,
        last_total_defect::_YeeLayerQ,
    ) where {T}
        return new{T}(
            initial_counts,
            initial_charges,
            total_count,
            total_charge,
            total_impulse,
            total_kinetic,
            total_death_work,
            last_event,
            last_transport_work,
            last_field_before,
            last_field_defect,
            last_total_defect,
        )
    end
end

struct _YeeEMRelativisticCaptureOpening{T}
    time::T
    fields::YeeFields{1,T}
    species::Vector{_ElectrostaticHostParticle{1,T}}
    capture::_YeeEMCaptureLedger{T}
    layer::Union{Nothing,_YeeEMLayerLedger}
    work::T
    physical::T
end

struct _YeeEMOpeningParticle{T}
    population::Int
    side::Int
    id::UInt64
    tag::UInt32
    weight::T
    velocity::NTuple{3,T}
end

struct _YeeEMPlateTransfer
    work_per_charge::NTuple{2,_YeeLayerQ}
    energy_change::_YeeLayerQ
    defect::_YeeLayerQ
    residual::_YeeLayerQ
end

struct _YeeEMOpeningTransfer{T}
    step::Int
    particles::Vector{_YeeEMOpeningParticle{T}}
    electric_before::Vector{T}
    transfer::_YeeEMPlateTransfer
end

struct _YeeEMOpeningAmounts
    count::NTuple{2,Int}
    charge::NTuple{2,_YeeLayerQ}
    impulse::NTuple{2,NTuple{3,_YeeLayerQ}}
    kinetic::NTuple{2,_YeeLayerQ}
    work::NTuple{2,_YeeLayerQ}

    function _YeeEMOpeningAmounts(
        count::NTuple{2,Int},
        charge::NTuple{2,_YeeLayerQ},
        impulse::NTuple{2,NTuple{3,_YeeLayerQ}},
        kinetic::NTuple{2,_YeeLayerQ},
        work::NTuple{2,_YeeLayerQ},
    )
        return new(count, charge, impulse, kinetic, work)
    end
end

struct _YeeEMOpeningLedger{T}
    initial_last_id::UInt64
    last_id::UInt64
    population_counts::Vector{Int}
    population_charges::Vector{_YeeLayerQ}
    total::_YeeEMOpeningAmounts
    last::Union{Nothing,_YeeEMOpeningTransfer{T}}
end

const _YeeEMSpecularContact = @NamedTuple{
    population::Int,
    slot::Int,
    id::UInt64,
    tag::UInt32,
    side::Symbol,
    elapsed::_YeeLayerQ,
    wall_momentum::_YeeLayerQ,
    position_rounding::_YeeLayerQ,
}

struct _YeeEMSpecularReceipt{T}
    time::T
    fields::YeeFields{1,T}
    positions::Vector{Vector{T}}
    velocities::Vector{NTuple{3,Vector{T}}}
    contacts::Vector{_YeeEMSpecularContact}

    function _YeeEMSpecularReceipt{T}(
        time::T,
        fields::YeeFields{1,T},
        positions::Vector{Vector{T}},
        velocities::Vector{NTuple{3,Vector{T}}},
        contacts::Vector{_YeeEMSpecularContact},
    ) where {T}
        return new{T}(time, fields, positions, velocities, contacts)
    end
end

# Physical wall impulse is momentum_coefficient * sqrt(gamma_squared).
const _YeeEMRelativisticSpecularContact = @NamedTuple{
    population::Int,
    slot::Int,
    id::UInt64,
    tag::UInt32,
    side::Symbol,
    elapsed::_YeeLayerQ,
    momentum_coefficient::_YeeLayerQ,
    gamma_squared::_YeeLayerQ,
    position_rounding::_YeeLayerQ,
}

struct _YeeEMRelativisticSpecularReceipt{T}
    time::T
    fields::YeeFields{1,T}
    positions::Vector{Vector{T}}
    velocities::Vector{NTuple{3,Vector{T}}}
    contacts::Vector{_YeeEMRelativisticSpecularContact}
    wall_momentum::NTuple{2,T}

    function _YeeEMRelativisticSpecularReceipt{T}(
        time::T,
        fields::YeeFields{1,T},
        positions::Vector{Vector{T}},
        velocities::Vector{NTuple{3,Vector{T}}},
        contacts::Vector{_YeeEMRelativisticSpecularContact},
        wall_momentum::NTuple{2,T},
    ) where {T}
        return new{T}(time, fields, positions, velocities, contacts, wall_momentum)
    end
end

const _YeeEMRelativisticRestitutionContact = @NamedTuple{
    population::Int,
    slot::Int,
    id::UInt64,
    tag::UInt32,
    side::Symbol,
    elapsed::_YeeLayerQ,
    coefficient::_YeeLayerQ,
    incoming::NTuple{3,_YeeLayerQ},
    outgoing::NTuple{3,_YeeLayerQ},
    gamma_squared::NTuple{3,_YeeLayerQ},
    weighted_mass::_YeeLayerQ,
    position_rounding::_YeeLayerQ,
}

const _YeeEMRelativisticRestitutionBalance{T} = @NamedTuple{
    wall_impulse::NTuple{2,NTuple{3,T}},
    wall_heat::NTuple{2,T},
    velocity_rounding_work::NTuple{2,T},
    wall_energy_transfer::NTuple{2,T},
}

struct _YeeEMRelativisticRestitutionReceipt{T}
    time::T
    fields::YeeFields{1,T}
    positions::Vector{Vector{T}}
    velocities::Vector{NTuple{3,Vector{T}}}
    contacts::Vector{_YeeEMRelativisticRestitutionContact}
    balance::_YeeEMRelativisticRestitutionBalance{T}

    function _YeeEMRelativisticRestitutionReceipt{T}(
        time::T,
        fields::YeeFields{1,T},
        positions::Vector{Vector{T}},
        velocities::Vector{NTuple{3,Vector{T}}},
        contacts::Vector{_YeeEMRelativisticRestitutionContact},
        balance::_YeeEMRelativisticRestitutionBalance{T},
    ) where {T}
        return new{T}(time, fields, positions, velocities, contacts, balance)
    end
end

const _YeeEMRelativisticThermalContact = @NamedTuple{
    population::Int,
    slot::Int,
    id::UInt64,
    tag::UInt32,
    side::Symbol,
    law::Symbol,
    elapsed::_YeeLayerQ,
    incoming::NTuple{3,_YeeLayerQ},
    outgoing::NTuple{3,_YeeLayerQ},
    gamma_squared::NTuple{3,_YeeLayerQ},
    weighted_mass::_YeeLayerQ,
    position_rounding::_YeeLayerQ,
}

struct _YeeEMRelativisticThermalReceipt{T}
    time::T
    fields::YeeFields{1,T}
    positions::Vector{Vector{T}}
    velocities::Vector{NTuple{3,Vector{T}}}
    contacts::Vector{_YeeEMRelativisticThermalContact}
    balance::_YeeEMRelativisticRestitutionBalance{T}

    function _YeeEMRelativisticThermalReceipt{T}(
        time::T,
        fields::YeeFields{1,T},
        positions::Vector{Vector{T}},
        velocities::Vector{NTuple{3,Vector{T}}},
        contacts::Vector{_YeeEMRelativisticThermalContact},
        balance::_YeeEMRelativisticRestitutionBalance{T},
    ) where {T}
        return new{T}(time, fields, positions, velocities, contacts, balance)
    end
end

const _YeeEMRestitutionContact = @NamedTuple{
    contact::_YeeEMSpecularContact,
    incoming_normal::_YeeLayerQ,
    ideal_outgoing_normal::_YeeLayerQ,
    stored_outgoing_normal::_YeeLayerQ,
    wall_heat::_YeeLayerQ,
    velocity_rounding_work::_YeeLayerQ,
}

struct _YeeEMRestitutionReceipt{T}
    time::T
    fields::YeeFields{1,T}
    positions::Vector{Vector{T}}
    velocities::Vector{NTuple{3,Vector{T}}}
    contacts::Vector{_YeeEMRestitutionContact}

    function _YeeEMRestitutionReceipt{T}(
        time::T,
        fields::YeeFields{1,T},
        positions::Vector{Vector{T}},
        velocities::Vector{NTuple{3,Vector{T}}},
        contacts::Vector{_YeeEMRestitutionContact},
    ) where {T}
        return new{T}(time, fields, positions, velocities, contacts)
    end
end

const _YeeEMMultiReflectionContact = @NamedTuple{
    contact::_YeeEMSpecularContact,
    incoming_normal::_YeeLayerQ,
    ideal_outgoing_normal::_YeeLayerQ,
    stored_outgoing_normal::Union{Nothing,_YeeLayerQ},
    wall_heat::_YeeLayerQ,
    velocity_rounding_work::_YeeLayerQ,
}

const _YeeEMReflectionLeg = @NamedTuple{
    population::Int,
    slot::Int,
    opened::_YeeLayerQ,
    closed::_YeeLayerQ,
    start::_YeeLayerQ,
    ideal_finish::_YeeLayerQ,
    deposited_finish::_YeeLayerQ,
    normal::_YeeLayerQ,
}

const _YeeEMMultiReflectionTrace =
    @NamedTuple{contacts::Vector{_YeeEMMultiReflectionContact}, legs::Vector{_YeeEMReflectionLeg}}

struct _YeeEMMultiReflectionReceipt{T}
    time::T
    fields::YeeFields{1,T}
    positions::Vector{Vector{T}}
    velocities::Vector{NTuple{3,Vector{T}}}
    contacts::Vector{_YeeEMMultiReflectionContact}
    legs::Vector{_YeeEMReflectionLeg}

    function _YeeEMMultiReflectionReceipt{T}(
        time::T,
        fields::YeeFields{1,T},
        positions::Vector{Vector{T}},
        velocities::Vector{NTuple{3,Vector{T}}},
        contacts::Vector{_YeeEMMultiReflectionContact},
        legs::Vector{_YeeEMReflectionLeg},
    ) where {T}
        return new{T}(time, fields, positions, velocities, contacts, legs)
    end
end

const _YeeEMMixedReflectionContact = @NamedTuple{
    contact::_YeeEMSpecularContact,
    ordinal::Int,
    incoming::NTuple{3,_YeeLayerQ},
    ideal_outgoing::NTuple{3,_YeeLayerQ},
    stored_outgoing::Union{Nothing,NTuple{3,_YeeLayerQ}},
    wall_impulse::NTuple{3,_YeeLayerQ},
    wall_heat::_YeeLayerQ,
    velocity_rounding_work::_YeeLayerQ,
}

const _YeeEMMixedReflectionLeg = @NamedTuple{
    population::Int,
    slot::Int,
    opened::_YeeLayerQ,
    closed::_YeeLayerQ,
    start::_YeeLayerQ,
    ideal_finish::_YeeLayerQ,
    deposited_finish::_YeeLayerQ,
    velocity::NTuple{3,_YeeLayerQ},
}

const _YeeEMMixedReflectionTrace = @NamedTuple{
    contacts::Vector{_YeeEMMixedReflectionContact},
    legs::Vector{_YeeEMMixedReflectionLeg},
}

struct _YeeEMMixedReflectionReceipt{T}
    time::T
    fields::YeeFields{1,T}
    positions::Vector{Vector{T}}
    velocities::Vector{NTuple{3,Vector{T}}}
    contacts::Vector{_YeeEMMixedReflectionContact}
    legs::Vector{_YeeEMMixedReflectionLeg}

    function _YeeEMMixedReflectionReceipt{T}(
        time::T,
        fields::YeeFields{1,T},
        positions::Vector{Vector{T}},
        velocities::Vector{NTuple{3,Vector{T}}},
        contacts::Vector{_YeeEMMixedReflectionContact},
        legs::Vector{_YeeEMMixedReflectionLeg},
    ) where {T}
        return new{T}(time, fields, positions, velocities, contacts, legs)
    end
end

struct _YeeEMReflectingWall{C,R,M}
    coefficients::C
    history::Base.RefValue{Union{Nothing,R}}
    max_contacts::Int
    mixed::M
end

function _YeeEMReflectingWall(coefficients, ::Type{R}, max_contacts::Int, mixed = nothing) where {R}
    return _YeeEMReflectingWall{typeof(coefficients),R,typeof(mixed)}(
        coefficients,
        Ref{Union{Nothing,R}}(nothing),
        max_contacts,
        mixed,
    )
end

# A rough passive plate scales each stored tangent by `tangential` and rounds
# it once to grid precision. A coefficient that is one after rounding keeps the
# smooth law, so smooth models retain their existing schema and receipts.
function _ye_tangential_restitution(value, ::Type{T}) where {T}
    value isa Real && !(value isa Bool) && isfinite(value) && 0 <= value <= 1 ||
        throw(ArgumentError("tangential restitution coefficient must be a real number in [0, 1]"))
    # The admitted value is nonnegative; abs drops the sign of a zero.
    stored = abs(_require_finite_real("electromagnetic tangential restitution", value, T))
    (value == 1 || stored < one(T)) || throw(
        ArgumentError(
            "partial tangential restitution must remain distinct from one at grid precision",
        ),
    )
    iszero(value) == iszero(stored) ||
        throw(ArgumentError("nonzero tangential restitution must remain nonzero at grid precision"))
    return stored
end

function _ye_mixed_plate_law(law, ::Type{T}) where {T}
    law === :specular && return :specular
    law isa NamedTuple ||
        throw(ArgumentError("mixed electromagnetic plates require one stationary law per face"))
    kind = get(law, :law, nothing)
    rough = length(law) == 3 && haskey(law, :tangential)
    if kind === :restitution &&
       (length(law) == 2 || rough) &&
       haskey(law, :coefficient) &&
       law.coefficient isa Real
        coefficient = first(_yi_restitution_values((law.coefficient, law.coefficient), T))
        tangential = rough ? _ye_tangential_restitution(law.tangential, T) : one(T)
        if isone(tangential)
            return isone(coefficient) ? :specular : (law = :restitution, coefficient = coefficient)
        end
        return (law = :restitution, coefficient = coefficient, tangential = tangential)
    elseif (kind === :thermal || kind === :sheath) &&
           haskey(law, :temperature) &&
           law.temperature isa NTuple{3,Real}
        required = kind === :sheath ? 3 : 2
        length(law) == required + Int(haskey(law, :drift)) ||
            throw(ArgumentError("unexpected thermal plate parameters"))
        temperature = map(law.temperature) do value
            _require_finite_positive_real("electromagnetic plate temperature", value, T)
        end
        stored = if kind === :sheath
            voltage = get(law, :wall_potential, nothing)
            voltage isa Real && !(voltage isa Bool) && isfinite(voltage) || throw(
                ArgumentError(
                    "a sheath plate needs a finite wall_potential relative to the plasma",
                ),
            )
            value = _require_finite_real("electromagnetic sheath potential", voltage, T)
            _particle_stored_zero(value) == _particle_stored_zero(voltage) || throw(
                ArgumentError("electromagnetic sheath potential must survive grid conversion"),
            )
            (law = :sheath, temperature = temperature, wall_potential = value)
        else
            (law = :thermal, temperature = temperature)
        end
        haskey(law, :drift) || return stored
        law.drift isa NTuple{2,Real} && all(isfinite, law.drift) || throw(
            ArgumentError("electromagnetic thermal plate drift requires finite y and z velocities"),
        )
        drift = map(law.drift) do value
            speed = _require_finite_real("electromagnetic thermal plate drift", value, T)
            iszero(value) == iszero(speed) || throw(
                ArgumentError("electromagnetic thermal plate drift must survive grid conversion"),
            )
            return speed
        end
        return all(iszero, drift) ? stored : merge(stored, (; drift))
    end
    throw(ArgumentError("mixed electromagnetic plate has an invalid stationary law"))
end

_ye_sheath_plate(law) = law isa NamedTuple && law.law === :sheath
_ye_diffuse_plate(law) = law isa NamedTuple && law.law in (:thermal, :sheath)
function _ye_sheath_mixed(st)
    mixed = _ye_mixed_reflection(st)
    return mixed !== nothing && any(_ye_sheath_plate, mixed.laws)
end

_ye_rough_plate(law) = law isa NamedTuple && haskey(law, :tangential)
_ye_drifting_thermal_plate(law) = _ye_diffuse_plate(law) && haskey(law, :drift)
function _ye_drifting_thermal_mixed(st)
    mixed = _ye_mixed_reflection(st)
    return mixed !== nothing && any(_ye_drifting_thermal_plate, mixed.laws)
end

function _ye_rough_mixed(st)
    mixed = _ye_mixed_reflection(st)
    return mixed !== nothing && any(_ye_rough_plate, mixed.laws)
end

function _ye_mixed_plate_configuration(::Type{T}, wall_laws, wall_seed) where {T}
    wall_laws isa Tuple{Any,Any} ||
        throw(ArgumentError("mixed electromagnetic walls require left and right laws"))
    laws = map(law -> _ye_mixed_plate_law(law, T), wall_laws)
    if any(_ye_diffuse_plate, laws)
        wall_seed isa Integer && !(wall_seed isa Bool) ||
            throw(ArgumentError("a diffuse electromagnetic plate requires integer wall_seed"))
        return (; laws, seed = _nonnegative_uint64("electromagnetic wall_seed", wall_seed))
    end
    wall_seed === nothing ||
        throw(ArgumentError("electromagnetic wall_seed requires a diffuse plate"))
    return (; laws, seed = nothing)
end

function _ye_relativistic_thermal_configuration(::Type{T}, wall_laws, seed) where {T}
    wall_laws isa Tuple{Any,Any} ||
        throw(ArgumentError("relativistic mixed walls require one law per plate"))
    laws = map(wall_laws) do law
        law === :specular && return :specular
        law isa NamedTuple &&
            length(law) == 2 &&
            get(law, :law, nothing) === :thermal &&
            haskey(law, :temperature) &&
            law.temperature isa Real || throw(
            ArgumentError("relativistic mixed plates require :specular or scalar thermal energy"),
        )
        temperature =
            _require_finite_positive_real("relativistic plate temperature", law.temperature, T)
        return (law = :thermal, temperature = temperature)
    end
    any(_ye_diffuse_plate, laws) ||
        throw(ArgumentError("relativistic mixed walls require at least one thermal plate"))
    seed isa Integer && !(seed isa Bool) ||
        throw(ArgumentError("a relativistic thermal plate requires integer wall_seed"))
    return (; laws, seed = _nonnegative_uint64("electromagnetic wall_seed", seed))
end

function _ye_reflecting_configuration(
    ::Type{T},
    boundary,
    normal_restitution,
    max_contacts,
    wall_laws,
    wall_seed,
    relativistic,
) where {T}
    limit = _require_positive_intlike("max_wall_contacts", max_contacts)
    if boundary === :mixed
        normal_restitution === nothing ||
            throw(ArgumentError("supply restitution coefficients in mixed wall_laws"))
        if relativistic
            limit == 1 ||
                throw(ArgumentError("relativistic mixed walls require max_wall_contacts=1"))
            mixed = _ye_relativistic_thermal_configuration(T, wall_laws, wall_seed)
            return _YeeEMReflectingWall(nothing, _YeeEMRelativisticThermalReceipt{T}, limit, mixed)
        end
        mixed = _ye_mixed_plate_configuration(T, wall_laws, wall_seed)
        return _YeeEMReflectingWall(nothing, _YeeEMMixedReflectionReceipt{T}, limit, mixed)
    end
    wall_laws === nothing && wall_seed === nothing ||
        throw(ArgumentError("wall_laws and wall_seed require particle_boundary=:mixed"))
    if boundary !== :specular
        normal_restitution === nothing && limit == 1 || throw(
            ArgumentError(
                "normal_restitution and a higher max_wall_contacts require particle_boundary=:specular",
            ),
        )
        return nothing
    end
    coefficients = if normal_restitution === nothing
        nothing
    else
        values = _yi_restitution_values(normal_restitution, T)
        all(isone, values) ? nothing : values
    end
    if relativistic
        # The downward-rounded Maxwell CFL and |vx| < c constrain the
        # complete drift length to less than one cell and hence less than L.
        limit == 1 || throw(ArgumentError("relativistic bounded Yee requires max_wall_contacts=1"))
        receipt =
            coefficients === nothing ? _YeeEMRelativisticSpecularReceipt{T} :
            _YeeEMRelativisticRestitutionReceipt{T}
        return _YeeEMReflectingWall(coefficients, receipt, limit)
    end
    if limit > 1
        return _YeeEMReflectingWall(coefficients, _YeeEMMultiReflectionReceipt{T}, limit)
    end
    receipt = coefficients === nothing ? _YeeEMSpecularReceipt{T} : _YeeEMRestitutionReceipt{T}
    return _YeeEMReflectingWall(coefficients, receipt, limit)
end

function _ye_restitution_coefficients(st)
    wall = st._specular
    return wall === nothing ? nothing : wall.coefficients
end
_ye_multi_reflection(st) = st._specular !== nothing && st._specular.max_contacts > 1
_ye_mixed_reflection(st) = st._specular === nothing ? nothing : st._specular.mixed

"""
    YeeElectromagneticPIC(g; shape::YeeTriangularCloud, c=1,
                         background_charge=zero(T), left_plate_charge=zero(T),
                         relativistic=false, conductive_layer=nothing, particle_boundary=:reject,
                         max_drift_captures=1, thermal_inflow=nothing, scheduled_inflow=nothing,
                         normal_restitution=nothing, max_wall_contacts=1,
                         wall_laws=nothing, wall_seed=nothing)

Synchronized fixed-step CPU Float32/64 1D3V electromagnetic cloud
PIC on a closed PEC grid. All x/v/E/B are at integer time. Set admissible
transverse E/B before `init!`; Ex is initialized from the existing cloud Gauss
and isolated-plate convention. Bx must be stored zero; tangential E endpoints
must be stored zero. Both transverse polarizations and velocities evolve.

Each half-kick retains complete original-geometry GE/GB, original q/m and the
original resolved full-dt half through canonical Boris. Only its final velocity
components round to grid precision. A gathered component need not fit grid
precision when the completed velocity is finite. Ordinary native velocity bits
are not preserved; other stage quantities still use their existing IEEE owners.

Explicitly select a fixed physical cloud width. Nearest rounding and gradual
underflow, frozen source/provenance/storage identities and strict CFL/rest
guards apply to every particle policy. The default policy also uses a
classical full-speed physical-energy exit tube. Every required candidate
and diagnostic is completed before public publication.

`relativistic=true` admits event-free PEC and stationary specular or passive
restitution walls with synchronized subluminal physical velocities.
Relativistic event-free drift and reflecting walls accept the transverse conductive layer.
Relativistic `:terminal_capture` and `:drift_capture` also accept the layer.
They admit at most one captured marker per interval and use physical
relativistic momentum and kinetic energy for the plate receipts.
Relativistic mixed walls use specular reflection
or a flux-weighted Maxwell–Jüttner law with one scalar thermal energy per
diffuse plate. Both kicks use relativistic Boris. At a passive
plate, `normal_restitution` contracts the reversed **normal proper velocity**
in the stationary wall frame. The ideal tangential proper velocity stays
fixed. Each marker has at most one strictly interior contact time per step.
The represented cloud current follows each drift leg.

With `particle_boundary=:specular`, each marker may reflect up to
`max_wall_contacts` times during the first-kicked drift. The default is one.
The wall reverses only the normal drift velocity. Current integrates the
ordered trajectories before one full Yee field update. Both particle kicks
still use the external half-step. Contacts at either external step boundary
and budget exhaustion reject. This policy keeps all particles and free
plate charges. Supply `normal_restitution=(left, right)` with coefficients
in `(0, 1]` for a passive wall on either side. The outgoing drift uses the exact contracted
normal speed and materializes it once before the final kick.

With `particle_boundary=:mixed`, provide a left/right `wall_laws` pair.
Each stationary plate accepts `:specular`, `(law=:restitution, coefficient=...)`,
`(law=:restitution, coefficient=..., tangential=...)` or
`(law=:thermal, temperature=(Tx,Ty,Tz))`. Nonrelativistic
`(law=:sheath, temperature=(Tx,Ty,Tz), wall_potential=V)` adds a prescribed
thin sheath. V is the material potential minus the plasma-edge potential.
Markers with normal energy at most qV reflect elastically. The others
re-emit diffusely with one escaping marker per incident marker. Diffuse plates require a
keyed `wall_seed`. A nonrelativistic thermal particle reservoir may also
prescribe `drift=(Uy,Uz)`, the mean emitted tangential velocity. The
electric constraints remain those of the stationary PEC planes. A rough restitution plate with `tangential` in `[0, 1]`
also scales each stored tangential drift velocity by that coefficient and
rounds it once to grid precision, so its wall heat is nonnegative. The same
strict contact rules apply.

With `particle_boundary=:terminal_capture`, one live particle may reach a
PEC plate exactly at the end of the represented drift. All three live currents
and the final Boris kick complete before the whole cloud transfers to the
plate. The exact represented kinetic energy plus signed death-current work
must be nonnegative. Earlier or tied contacts reject. Ordinary Vector leaves
are required and retain identity during stable survivor compaction.

With `particle_boundary=:drift_capture`, the first Boris half-kick sets the
linear drift. One unique earliest hit may divide the drift and Maxwell
advance. The wall receives the incoming drift velocity. Only survivors
complete the drift and final half-kick. The two live intervals use exactly
their own durations. The default `max_drift_captures=1` rejects ties and a
second exit. A larger limit groups exact ties and admits successive arrivals
up to the total limit per external step. Each group shares one instantaneous
plate transfer. Only the survivors receive the final Boris kick.

With `particle_boundary=:open`, `step!(state, particles, dt; inflow)` accepts
prescribed `(population, side, weight, velocity, tag)` rows. Each row gives
an inward 3D drift velocity at the opening of the step. Both plates can
supply charge, and incumbent arrivals still use grouped drift capture.
The closing endpoint of every newborn must lie strictly inside the domain.
With `capture_newborns=true`, newborns that reach the opposite plate during
their first drift join the same chronological capture groups and count toward
`max_drift_captures`.
An optional `thermal_inflow` configures a fixed flux or an exact
piecewise-linear flux profile for each source, with flux-weighted thermal
emission at these same openings. Assign `flux=(times=..., values=...)` for
a profile that is zero outside its knots. Thermal energy and tangential
drift profiles use their interpolated value at the opening and hold the
endpoint values outside their knots. The reservoir advances only when
the physical step is accepted.

An optional `scheduled_inflow` supplies independently timed sources with
fixed inward 3V launch velocities. Each source specifies `population`, `side`,
`flux`, `weight`, `velocity`, and optional `tag`. It uses the same exact
flux integral and opening phase as the thermal reservoir.

`last_modified_energy_defect` is rounded-diagnostic DeltaK minus field source
work. `last_physical_energy_change` is the complete original-input change of
physical K+U at the two stored states. Stepping requires finite old/new rounded
kinetic diagnostics, source work and stored histories. Neither defect is forced
to zero.

An optional `conductive_layer=(cells=((left,right),), peak_rate=((left,right),),
profile=:quadratic)` applies matched electric and magnetic attenuation to
both transverse polarizations in a graded layer next to the PEC end faces.
The two damping half-steps surround the complete charged Yee map. Longitudinal
E, magnetic divergence, charge and free plates keep their existing update.
Use `:quadratic` or `:cubic` and require `dt*maximum(peak_rate[1])/4 < 1`.
The layer records actual energy removed per face, exact source work from the
charged map and the field-balance defect. The terminal capture tier also
includes the isolated longitudinal death work in its field budget. The
`:specular` and `:mixed` walls also accept the layer: the reflected drift and
its first kick use the first-damped field, and the final kick uses the sourced
field before the second damping half-step.

This model has a distinct checkpoint schema and one clock; all arrays retain identity.
Supplied particle storage must support ordinary Julia writes and alias detection.
Read-only `Base.Experimental.Const` and atomic-only storage, including standard
wrappers, reject during preflight. The rejection guarantee excludes OS protection
changes, custom setter failures and concurrent mutation or stepping.
"""
struct YeeElectromagneticPIC{T,S<:YeeTriangularCloud,B,P,L,C,F,I,R,W}
    g::YeeGrid{1,T}
    shape::S
    background_charge::B
    left_plate_charge::P
    c::T
    relativistic::Bool
    fields::YeeFields{1,T}
    time::Base.RefValue{T}
    step::Base.RefValue{Int}
    initialized::Base.RefValue{Bool}
    last_dt::Base.RefValue{T}
    right_plate_charge::Base.RefValue{Rational{BigInt}}
    last_impulse::NTuple{3,Vector{T}}
    last_work::Base.RefValue{T}
    last_modified_energy_defect::Base.RefValue{T}
    last_physical_energy_change::Base.RefValue{T}
    _candidate::YeeFields{1,T}
    _impulse::NTuple{3,Vector{T}}
    _charge_workspace::YeeChargeWorkspace{T}
    _stage::Base.RefValue{_YeeLongitudinalStage{T}}
    _cfl::T
    _layer::L
    _capture::C
    _capture_opening::Union{
        Nothing,
        Base.RefValue{Union{Nothing,_YeeEMRelativisticCaptureOpening{T}}},
    }
    _drift_contact::F
    _inflow::I
    _inflow_source::R
    _specular::W
    max_drift_captures::Int
    capture_newborns::Bool
end
function YeeElectromagneticPIC(
    g::YeeGrid{1,T};
    shape::YeeTriangularCloud,
    c = 1,
    background_charge = zero(T),
    left_plate_charge = zero(T),
    relativistic::Bool = false,
    conductive_layer = nothing,
    particle_boundary::Symbol = :reject,
    max_drift_captures = 1,
    capture_newborns::Bool = false,
    thermal_inflow = nothing,
    scheduled_inflow = nothing,
    normal_restitution = nothing,
    max_wall_contacts = 1,
    wall_laws = nothing,
    wall_seed = nothing,
) where {T}
    g.periodic[1] && throw(ArgumentError("electromagnetic cloud PIC requires closed PEC"))
    particle_boundary in (:reject, :terminal_capture, :drift_capture, :open, :specular, :mixed) ||
        throw(ArgumentError("unsupported electromagnetic particle boundary policy"))
    !relativistic ||
        particle_boundary !== :open ||
        throw(ArgumentError("relativistic bounded Yee requires a source-free particle policy"))
    layer = _ye_make_layer(g, conductive_layer)
    capture_limit = _require_positive_intlike("max_drift_captures", max_drift_captures)
    !relativistic ||
        capture_limit == 1 ||
        throw(ArgumentError("relativistic Yee drift capture requires max_drift_captures=1"))
    (particle_boundary in (:drift_capture, :open) || capture_limit == 1) ||
        throw(ArgumentError("a capture limit above one requires :drift_capture or :open"))
    (!capture_newborns || particle_boundary === :open) ||
        throw(ArgumentError("capture_newborns requires particle_boundary=:open"))
    thermal_inflow !== nothing &&
        scheduled_inflow !== nothing &&
        throw(ArgumentError("select one of thermal_inflow and scheduled_inflow"))
    source = if scheduled_inflow === nothing
        _ye_thermal_configuration(T, thermal_inflow, particle_boundary)
    else
        _ye_scheduled_configuration(T, scheduled_inflow, particle_boundary)
    end
    b = _yl_source_scalar("background_charge", background_charge, T)
    sigma = _yl_source_scalar("left_plate_charge", left_plate_charge, T)
    speed = _require_finite_positive_real("c", c, T)
    specular = _ye_reflecting_configuration(
        T,
        particle_boundary,
        normal_restitution,
        max_wall_contacts,
        wall_laws,
        wall_seed,
        relativistic,
    )
    fields, candidate = YeeFields(g), YeeFields(g)
    impulse() = ntuple(c -> zeros(T, length(fields.E[c])), 3)
    stage = _YeeLongitudinalStage{T}(ParticleSet{1,T}[], Tuple[], _ElectrostaticHostParticle{1,T}[])
    capture =
        particle_boundary in (:reject, :specular, :mixed) ? nothing :
        Ref{Union{Nothing,_YeeEMCaptureLedger{T}}}(nothing)
    capture_opening =
        relativistic && capture !== nothing ?
        Ref{Union{Nothing,_YeeEMRelativisticCaptureOpening{T}}}(nothing) : nothing
    inflow =
        particle_boundary === :open ? Ref{Union{Nothing,_YeeEMOpeningLedger{T}}}(nothing) : nothing
    contact = if capture_limit > 1 || inflow !== nothing
        Ref{Union{Nothing,_YeeEMClusterFlight{T}}}(nothing)
    elseif particle_boundary === :drift_capture
        Ref{Union{Nothing,_YeeEMDriftContact{T}}}(nothing)
    else
        nothing
    end
    return YeeElectromagneticPIC{
        T,
        typeof(shape),
        typeof(b),
        typeof(sigma),
        typeof(layer),
        typeof(capture),
        typeof(contact),
        typeof(inflow),
        typeof(source),
        typeof(specular),
    }(
        g,
        shape,
        b,
        sigma,
        speed,
        relativistic,
        fields,
        Ref(zero(T)),
        Ref(0),
        Ref(false),
        Ref(zero(T)),
        Ref(-_exact_rational(sigma) - _exact_rational(b) * _exact_rational(g.L[1])),
        impulse(),
        Ref(zero(T)),
        Ref(zero(T)),
        Ref(zero(T)),
        candidate,
        impulse(),
        YeeChargeWorkspace(g),
        Ref(stage),
        _yee_cfl(g, speed),
        layer,
        capture,
        capture_opening,
        contact,
        inflow,
        source,
        specular,
        capture_limit,
        capture_newborns,
    )
end
YeeElectromagneticPIC(g::YeeGrid; kwargs...) =
    throw(ArgumentError("electromagnetic cloud PIC requires one spatial dimension"))
maxwell_cfl(st::YeeElectromagneticPIC) = st._cfl
_yee_closed_references(st::YeeElectromagneticPIC) = (
    st.time,
    st.last_dt,
    st.last_work,
    st.last_modified_energy_defect,
    st.last_physical_energy_change,
)
function _ye_capture_vectors(st::YeeElectromagneticPIC{T}, species) where {T}
    st._capture === nothing && return nothing
    all(ps -> ps isa _ElectrostaticHostParticle{1,T}, species) ||
        throw(ArgumentError("electromagnetic capture requires ordinary Vector particle leaves"))
    return nothing
end

function _yl_validate_populations(st::YeeElectromagneticPIC, species)
    _ye_capture_vectors(st, species)
    _yee_closed_validate_populations(st, species)
    if st.relativistic
        for ps in species, p in eachindex(ps.weight)
            _subluminal_velocity_exact(ntuple(d -> ps.v[d][p], Val(3)), st.c) ||
                throw(ArgumentError("relativistic bounded Yee particle $p must have |v| < c"))
        end
    end
    return nothing
end

function _ye_free_left(st, history, inflow = _ye_inflow_history(st))
    initial = _exact_rational(st.left_plate_charge)
    history === nothing && return initial
    supplied = inflow === nothing ? zero(initial) : inflow.total.charge[1]
    return initial + history.total_charge[1] - supplied
end

_ye_capture_history(st) = st._capture === nothing ? nothing : st._capture[]
_ye_inflow_history(st) = st._inflow === nothing ? nothing : st._inflow[]
_ye_clustered_capture(st) = st.max_drift_captures > 1 || st._inflow !== nothing

_yee_closed_plate_values(st::YeeElectromagneticPIC) =
    (_ye_free_left(st, _ye_capture_history(st)), st.right_plate_charge[])

function _yl_right_plate(st::YeeElectromagneticPIC, species)
    left = _ye_free_left(st, _ye_capture_history(st))
    return _yee_closed_right_plate(left, st.background_charge, st.g.L[1], species)
end

function _yl_storage_arrays(st::YeeElectromagneticPIC{T,S,B,P,_YeeEMLayer{T}}) where {T,S,B,P}
    arrays = invoke(_yl_storage_arrays, Tuple{Any}, st)
    before = st._layer.before
    _yee_check_shape(before.E, st.g, true)
    _yee_check_shape(before.B, st.g, false)
    append!(arrays, before.E)
    append!(arrays, before.B)
    return arrays
end

function _ye_validate_fields(st::YeeElectromagneticPIC, fields::YeeFields)
    _yee_validate_fields(fields, st.g)
    for a in (fields.E[2], fields.E[3])
        _yl_stored_zero(first(a)) && _yl_stored_zero(last(a)) ||
            throw(ArgumentError("electromagnetic PEC requires stored zero tangential E endpoints"))
    end
    all(_yl_stored_zero, fields.B[1]) ||
        throw(ArgumentError("one-dimensional divergence-free PEC requires stored zero Bx"))
    return nothing
end
function _ye_validate_phase_values(
    initialized,
    time,
    step,
    last_dt,
    work,
    modified,
    physical,
    impulse,
    g,
    cfl,
)
    _yl_validate_phase_values(initialized, time, step, last_dt, work, modified)
    physical isa typeof(time) && isfinite(physical) && (step != 0 || iszero(physical)) ||
        throw(ArgumentError("invalid physical energy-change history"))
    step == 0 ||
        last_dt < cfl ||
        throw(ArgumentError("saved fixed dt must remain below Maxwell CFL"))
    _yee_validate_impulse(impulse, g)
    for c = 2:3
        _yl_stored_zero(first(impulse[c])) && _yl_stored_zero(last(impulse[c])) ||
            throw(ArgumentError("electromagnetic current history requires zero PEC endpoints"))
    end
    step == 0 &&
        !all(a -> all(_yl_stored_zero, a), impulse) &&
        throw(ArgumentError("initial electromagnetic impulse must be zero"))
    return nothing
end
_ye_validate_phase(st::YeeElectromagneticPIC) = _ye_validate_phase_values(
    st.initialized[],
    st.time[],
    st.step[],
    st.last_dt[],
    st.last_work[],
    st.last_modified_energy_defect[],
    st.last_physical_energy_change[],
    st.last_impulse,
    st.g,
    maxwell_cfl(st),
)

function init!(st::YeeElectromagneticPIC{T}, particles) where {T}
    species = _yl_species(particles)
    _yl_validate_populations(st, species)
    _ye_inflow_populations(st._inflow_source, species)
    _ye_validate_fields(st, st.fields)
    stage = _yl_make_stage(species, species, T)
    right = _yee_closed_right_plate(st.left_plate_charge, st.background_charge, st.g.L[1], species)
    _yl_initialize_fields!(st, species)
    layer = st._layer
    capture_store = st._capture
    energy = if layer === nothing && capture_store === nothing
        zero(_YeeLayerQ)
    else
        electric = (st._candidate.E[1], st.fields.E[2], st.fields.E[3])
        _field_energy_rational(electric, st.fields.B, _exact_rational(st.c)^2, st.g.dx)
    end
    ledger = layer === nothing ? nothing : _ye_empty_layer_ledger(energy)
    capture = capture_store === nothing ? nothing : _ye_initial_capture_ledger(T, species, energy)
    inflow = st._inflow === nothing ? nothing : _ye_initial_inflow(T, species)
    copyto!(st.fields.E[1], st._candidate.E[1])
    for a in st.last_impulse
        fill!(a, zero(T))
    end
    st._stage[] = stage
    st.right_plate_charge[] = right
    st.time[], st.step[], st.last_dt[] = zero(T), 0, zero(T)
    st.last_work[], st.last_modified_energy_defect[], st.last_physical_energy_change[] =
        zero(T), zero(T), zero(T)
    if layer !== nothing && ledger !== nothing
        layer.ledger[] = ledger
        layer.free_opening[] = nothing
    end
    if capture_store !== nothing && capture !== nothing
        capture_store[] = capture
    end
    st._capture_opening === nothing || (st._capture_opening[] = nothing)
    st._drift_contact === nothing || (st._drift_contact[] = nothing)
    st._inflow === nothing || (st._inflow[] = inflow)
    st._specular === nothing || (st._specular.history[] = nothing)
    st.initialized[] = true
    return st
end

_ye_physical_energy(st, species, fields) =
    _kinetic_energy_rational(species) +
    _field_energy_rational(fields.E, fields.B, _exact_rational(st.c)^2, st.g.dx)

# Exact dyadic upper enclosure of sqrt(s), with no finite-float bound required.
function _ye_sqrt_upper(s::Rational{BigInt})
    iszero(s) && return s
    n, d = numerator(s), denominator(s)
    k = ndigits(n; base = 2) - ndigits(d; base = 2)
    (k >= 0 ? n < d << k : n << -k < d) && (k -= 1)
    power = cld(k + 1, 2)
    return power >= 0 ? (BigInt(1) << power) // BigInt(1) : BigInt(1) // (BigInt(1) << -power)
end
function _ye_admit_rest(st::YeeElectromagneticPIC, species, dt)
    Q = _exact_rational
    tau, delta, L = Q(dt), Q(st.g.dx[1]), Q(st.g.L[1])
    h, a = L / st.g.n[1], Q(st.shape.half_width)
    stiffness =
        sum((Q(ps.q)^2 * Q(w) / Q(ps.m) for ps in species for w in ps.weight); init = zero(tau))
    tau^2 * delta * min(inv(h), inv(a)) / h * stiffness < 4 ||
        throw(ArgumentError("dt violates longitudinal rest-mode bound"))
    tau^2 * (4 * Q(st.c)^2 / delta^2 + stiffness / delta) < 4 ||
        throw(ArgumentError("dt violates combined transverse Maxwell/plasma rest-mode bound"))
    return nothing
end

function _ye_exclude_exit(st, species, dt, energy, captured = nothing)
    Q = _exact_rational
    tau, delta, L = Q(dt), Q(st.g.dx[1]), Q(st.g.L[1])
    h = L / st.g.n[1]
    fieldbound = max(one(h), delta / h) * _ye_sqrt_upper(2 * energy / delta)
    for (s, ps) in enumerate(species)
        acceleration = abs(Q(ps.q) / Q(ps.m)) * fieldbound
        for p in eachindex(ps.weight)
            arrived = captured isa AbstractSet ? (s, p) in captured : (s, p) == captured
            arrived && continue
            x = Q(ps.x[1][p])
            speed = sum(abs(Q(ps.v[c][p])) for c = 1:3)
            tau * speed + tau^2 * acceleration / 2 < min(x, L - x) || throw(
                ArgumentError("dt fails electromagnetic full-speed physical-energy exit tube"),
            )
        end
    end
    return nothing
end
function _ye_admit_step(st::YeeElectromagneticPIC, species, dt, energy)
    _ye_admit_rest(st, species, dt)
    return _ye_exclude_exit(st, species, dt, energy)
end

function _ye_gather(fields, x, g, shape)
    h = _exact_rational(g.L[1]) / g.n[1]
    a = _exact_rational(shape.half_width)
    twoa2 = 2a^2
    position = _exact_rational(x)
    # E1, B2 and B3 share the stationary cumulative-derivative weights.
    e1 = b2 = b3 = zero(h)
    edges = _yee_cloud_edge_span(position, position, h, a, g.n[1])
    first_edge = first(edges)
    left = _yee_cloud_P(position - first_edge * h, a, twoa2)
    for e in edges
        right = _yee_cloud_P(position - (e + 1) * h, a, twoa2)
        coefficient = (left - right) / h
        e1 += _exact_rational(fields.E[1][e+1]) * coefficient
        b2 += _exact_rational(fields.B[2][e+1]) * coefficient
        b3 += _exact_rational(fields.B[3][e+1]) * coefficient
        left = right
    end
    # E2 and E3 share the nodal second-difference weights.
    e2 = e3 = zero(h)
    nodes = _yee_cloud_node_span(position, position, h, a, g.n[1])
    first_node = first(nodes)
    previous = _yee_cloud_R(position - (first_node - 1) * h, a, twoa2)
    current = _yee_cloud_R(position - first_node * h, a, twoa2)
    for node in nodes
        following = _yee_cloud_R(position - (node + 1) * h, a, twoa2)
        coefficient = (previous - 2 * current + following) / h
        e2 += _exact_rational(fields.E[2][node+1]) * coefficient
        e3 += _exact_rational(fields.E[3][node+1]) * coefficient
        previous, current = current, following
    end
    dx = _exact_rational(g.dx[1])
    return (dx * e1, e2, e3), (zero(e1), dx * b2, dx * b3)
end

function _ye_validate_layer_ledger(st, ledger, field_energy, time, step, dt::T, work) where {T}
    layer = st._layer
    step == 0 || _yee_layer_config(st.g, dt, layer.cells, layer.peak_rate, layer.profile)
    for side = 1:2
        last, total = ledger.last_face_loss[side], ledger.total_face_loss[side]
        denominator(last) > 0 && denominator(total) > 0 && 0 <= last <= total ||
            throw(ArgumentError("transverse layer face energy must be finite and nonnegative"))
        (layer.cells[1][side] > 0 || iszero(total)) ||
            throw(ArgumentError("disabled transverse layer face cannot receive energy"))
        (step != 1 || last == total) ||
            throw(ArgumentError("first-step transverse face losses must match their totals"))
    end
    budget = (
        initialized = true,
        phase = :ready,
        ledger_step = step,
        initial_energy = ledger.initial_energy,
        last_loss = sum(ledger.last_face_loss),
        total_loss = sum(ledger.total_face_loss),
        last_work = ledger.last_work,
        total_work = ledger.total_work,
        last_defect = ledger.last_defect,
        total_defect = ledger.total_defect,
    )
    _yee_layer_validate_budget(budget, field_energy, time, step, dt, T)
    isequal(_from_exact(T, ledger.last_work), work) ||
        throw(ArgumentError("transverse layer source work does not match electromagnetic history"))
    return nothing
end

# Fresh exact Cayley factors; checkpoint replay uses them without the cache.
function _ye_layer_damping_factors(st, dt)
    layer = st._layer
    _yee_layer_config(st.g, dt, layer.cells, layer.peak_rate, layer.profile)
    damping = only(_yee_layer_axis_cache(st.g, dt, layer.cells, layer.peak_rate, layer.profile))
    for factors in damping
        map!(r -> iszero(r) ? one(r) : (1 - r) / (1 + r), factors, factors)
    end
    return damping
end

function _ye_layer_damping(st, dt)
    layer = st._layer
    cache = layer.damping[]
    cache !== nothing && isequal(cache[1], dt) && return cache[2]
    damping = _ye_layer_damping_factors(st, dt)
    layer.damping[] = (dt, damping)
    return damping
end

function _ye_layer_damp!(dest, source, st::YeeElectromagneticPIC{T}, factors) where {T}
    Q = _exact_rational
    electric = Q(st.g.dx[1]) / 2
    magnetic = electric * Q(st.c)^2
    z = zero(_YeeLayerQ)
    loss = (z, z)
    for (out, input, factor, metric) in
        ((dest.E, source.E, factors[1], electric), (dest.B, source.B, factors[2], magnetic))
        # Both damping maps preserve the stored longitudinal components.
        if out !== input
            foreach(copyto!, out, input)
        end
        for i in eachindex(factor)
            isone(factor[i]) && continue
            # Lower and upper graded regions have disjoint support.
            side = i <= st._layer.cells[1][1] ? 1 : 2
            for c = 2:3
                old = input[c][i]
                _particle_stored_zero(old) && continue
                a = Q(old)
                value = _from_exact(T, a * factor[i])
                isfinite(value) ||
                    throw(ArgumentError("transverse layer damping must round finite"))
                b = Q(value)
                drop = metric * (a - b) * (a + b)
                drop >= 0 ||
                    throw(ArgumentError("transverse layer damping amplified a field sample"))
                loss = Base.setindex(loss, loss[side] + drop, side)
                out[c][i] = value
            end
        end
    end
    return loss
end

function _ye_next_layer_ledger(previous, loss, work, oldfield, newfield)
    defect = newfield - oldfield + sum(loss) + work
    return _YeeEMLayerLedger(
        previous.initial_energy,
        loss,
        map(+, previous.total_face_loss, loss),
        work,
        previous.total_work + work,
        defect,
        previous.total_defect + defect,
    )
end

function _ye_initial_capture_ledger(::Type{T}, species, field) where {T}
    z = zero(_YeeLayerQ)
    counts = Tuple(length(ps.weight) for ps in species)
    charges = Tuple(_ye_population_charge(ps) for ps in species)
    return _YeeEMCaptureLedger{T}(
        counts,
        charges,
        (0, 0),
        (z, z),
        ((z, z, z), (z, z, z)),
        (z, z),
        (z, z),
        nothing,
        z,
        field,
        z,
        z,
    )
end

function _ye_population_charge(ps)
    Q = _exact_rational
    return Q(ps.q) * sum(Q, ps.weight; init = zero(_YeeLayerQ))
end

function _ye_capture_physics(event)
    Q = _exact_rational
    mass = Q(event.m) * Q(event.weight)
    v = map(Q, event.velocity)
    return (
        charge = Q(event.q) * Q(event.weight),
        impulse = map(component -> mass * component, v),
        kinetic = mass * sum(abs2, v) / 2,
    )
end

function _ye_zero_opening_amounts()
    z = zero(_YeeLayerQ)
    return _YeeEMOpeningAmounts((0, 0), (z, z), ((z, z, z), (z, z, z)), (z, z), (z, z))
end

include("yee_thermal_inflow.jl")

function _ye_initial_inflow(::Type{T}, species) where {T}
    last_id = maximum((id for ps in species for id in ps.id); init = zero(UInt64))
    return _YeeEMOpeningLedger{T}(
        last_id,
        last_id,
        zeros(Int, length(species)),
        zeros(_YeeLayerQ, length(species)),
        _ye_zero_opening_amounts(),
        nothing,
    )
end

function _ye_opening_path(::Type{T}, side, velocity, duration, limit, capture_newborns) where {T}
    start = side == 1 ? zero(limit) : limit
    normal = _exact_rational(velocity)
    endpoint = start + duration * normal
    if 0 < endpoint < limit
        return (position = _ye_drift_endpoint(T, endpoint, limit), contact = nothing)
    end
    if capture_newborns && (side == 1 ? endpoint >= limit : endpoint <= 0)
        return (position = nothing, contact = limit / abs(normal))
    end
    throw(ArgumentError("electromagnetic newborn must finish its drift strictly in the interior"))
end

function _ye_opening_path(st::YeeElectromagneticPIC{T}, row, duration) where {T}
    return _ye_opening_path(
        T,
        row.side,
        row.velocity[1],
        duration,
        _exact_rational(st.g.L[1]),
        st.capture_newborns,
    )
end

function _ye_admit_inflow(st::YeeElectromagneticPIC{T}, species, inflow, duration) where {T}
    inflow === nothing && return nothing
    st._inflow !== nothing || throw(ArgumentError("inflow requires particle_boundary=:open"))
    inflow isa Union{Tuple,AbstractVector} ||
        throw(ArgumentError("inflow must be an ordered tuple or vector of birth rows"))
    inflow isa AbstractVector && Base.require_one_based_indexing(inflow)
    isempty(inflow) && return nothing
    previous_id = _ye_inflow_history(st).last_id
    rows = _YeeEMOpeningParticle{T}[]
    sizehint!(rows, length(inflow))
    for source in inflow
        keys_required = (:population, :side, :weight, :velocity, :tag)
        source isa NamedTuple &&
            length(source) == length(keys_required) &&
            all(name -> haskey(source, name), keys_required) ||
            throw(ArgumentError("inflow rows require population, side, weight, velocity and tag"))
        source.population isa Integer && 1 <= source.population <= length(species) ||
            throw(ArgumentError("inflow population must name an existing species slot"))
        side = source.side === :left ? 1 : source.side === :right ? 2 : 0
        !iszero(side) || throw(ArgumentError("inflow side must be :left or :right"))
        source.weight isa Real && isfinite(source.weight) && _stored_positive(source.weight) ||
            throw(ArgumentError("inflow weight must be finite and positive"))
        weight = _require_finite_positive_real("inflow weight", source.weight, T)
        velocity = _ye_inward_velocity(T, source.velocity, side)
        source.tag isa Integer && 0 <= source.tag <= typemax(UInt32) ||
            throw(ArgumentError("inflow tag must fit in UInt32"))
        id = Base.checked_add(previous_id, one(UInt64))
        row = _YeeEMOpeningParticle{T}(
            Int(source.population),
            side,
            id,
            UInt32(source.tag),
            weight,
            velocity,
        )
        _ye_opening_path(st, row, duration)
        push!(rows, row)
        previous_id = id
    end
    return rows
end

function _ye_append_opening!(live, start, rows, limit)
    for row in rows
        ps = live[row.population]
        wall = row.side == 1 ? zero(limit) : limit
        push!(start[row.population], wall)
        push!(ps.x[1], _from_exact(eltype(ps.weight), wall))
        foreach(push!, ps.v, row.velocity)
        push!(ps.weight, row.weight)
        push!(ps.id, row.id)
        push!(ps.tag, row.tag)
    end
    return nothing
end

function _ye_opening_amounts(rows, species, work_per_charge)
    Q = _exact_rational
    z = zero(_YeeLayerQ)
    count, charge, impulse, kinetic = (0, 0), (z, z), ((z, z, z), (z, z, z)), (z, z)
    population_counts = zeros(Int, length(species))
    population_charges = zeros(_YeeLayerQ, length(species))
    for row in rows
        s, side = row.population, row.side
        ps = species[s]
        q, mass = Q(ps.q) * Q(row.weight), Q(ps.m) * Q(row.weight)
        v = map(Q, row.velocity)
        count = Base.setindex(count, count[side] + 1, side)
        charge = Base.setindex(charge, charge[side] + q, side)
        momentum = map((old, velocity) -> old + mass * velocity, impulse[side], v)
        impulse = Base.setindex(impulse, momentum, side)
        kinetic = Base.setindex(kinetic, kinetic[side] + mass * sum(abs2, v) / 2, side)
        population_counts[s] += 1
        population_charges[s] += q
    end
    work = map((q, k) -> -q * k, charge, work_per_charge)
    return (
        amounts = _YeeEMOpeningAmounts(count, charge, impulse, kinetic, work),
        population_counts = population_counts,
        population_charges = population_charges,
        last_id = last(rows).id,
    )
end

function _ye_next_inflow(previous::_YeeEMOpeningLedger{T}, transfer, recent) where {T}
    total = previous.total
    transfer === nothing && return _YeeEMOpeningLedger{T}(
        previous.initial_last_id,
        previous.last_id,
        previous.population_counts,
        previous.population_charges,
        total,
        nothing,
    )
    amount = recent.amounts
    combined = _YeeEMOpeningAmounts(
        map(Base.checked_add, total.count, amount.count),
        map(+, total.charge, amount.charge),
        map((a, b) -> map(+, a, b), total.impulse, amount.impulse),
        map(+, total.kinetic, amount.kinetic),
        map(+, total.work, amount.work),
    )
    return _YeeEMOpeningLedger{T}(
        previous.initial_last_id,
        last(transfer.particles).id,
        map(Base.checked_add, previous.population_counts, recent.population_counts),
        map(+, previous.population_charges, recent.population_charges),
        combined,
        transfer,
    )
end

function _ye_replay_opening(
    st::YeeElectromagneticPIC{T},
    ledger,
    species,
    step,
    dt,
    issued,
) where {T}
    last_transfer = ledger.last
    last_transfer === nothing && return nothing
    rows = last_transfer.particles
    !isempty(rows) &&
        length(rows) <= sum(BigInt, ledger.total.count) &&
        last_transfer.step == step &&
        step > 0 &&
        dt > 0 || throw(ArgumentError("electromagnetic inflow receipt has no completed birth step"))
    previous = ledger.last_id - UInt64(length(rows))
    for row in rows
        1 <= row.population <= length(species) &&
            row.side in (1, 2) &&
            row.id == previous + one(UInt64) &&
            isfinite(row.weight) &&
            row.weight > 0 &&
            all(isfinite, row.velocity) &&
            (row.side == 1 ? row.velocity[1] > 0 : row.velocity[1] < 0) ||
            throw(ArgumentError("electromagnetic inflow receipt has invalid particle or ID phase"))
        previous = row.id
    end
    recent = _ye_opening_amounts(rows, species, last_transfer.transfer.work_per_charge)
    duration = _exact_rational(dt)
    remaining = [length(ps.weight) - born for (ps, born) in zip(species, recent.population_counts)]
    newborn_contacts = if st.capture_newborns
        predicted = Dict{UInt64,Tuple{_YeeEMOpeningParticle{T},_YeeLayerQ,Int}}()
        ordinals = zeros(Int, length(species))
        for row in rows
            s = row.population
            ordinals[s] += 1
            hit = _ye_opening_path(st, row, duration).contact
            hit === nothing && continue
            row.id in issued &&
                throw(ArgumentError("electromagnetic newborn captured at a plate remains live"))
            predicted[row.id] = (row, hit, ordinals[s])
            remaining[s] += 1
        end
        isempty(predicted) ? nothing : predicted
    else
        nothing
    end
    all(>=(0), remaining) ||
        throw(ArgumentError("electromagnetic inflow receipt exceeds the ending population"))
    for row in rows
        newborn_contacts !== nothing && haskey(newborn_contacts, row.id) && continue
        s = row.population
        remaining[s] += 1
        p = remaining[s]
        ps = species[s]
        isequal(ps.x[1][p], _ye_opening_path(st, row, duration).position) &&
            ps.id[p] == row.id &&
            ps.tag[p] == row.tag &&
            isequal(ps.weight[p], row.weight) ||
            throw(ArgumentError("electromagnetic newborn differs from its opening receipt"))
    end
    before = last_transfer.electric_before
    length(before) == st.g.n[1] && all(isfinite, before) ||
        throw(ArgumentError("electromagnetic opening electric witness is invalid"))
    transfer = _ye_plate_transfer!(
        st,
        copy(before),
        map(-, recent.amounts.charge),
        _ye_plate_rows(st),
        nothing,
    )
    saved = last_transfer.transfer
    matches = all(fieldnames(_YeeEMPlateTransfer)) do name
        getfield(transfer, name) == getfield(saved, name)
    end
    matches || throw(ArgumentError("electromagnetic birth work differs from plate replay"))
    return (; recent..., newborn_contacts)
end

function _ye_validate_inflow(
    st::YeeElectromagneticPIC{T},
    ledger,
    species,
    step,
    dt;
    source_replay = false,
) where {T}
    if st._inflow === nothing
        ledger === nothing || throw(ArgumentError("electromagnetic closed policy has inflow state"))
        return nothing
    end
    ledger isa _YeeEMOpeningLedger{T} &&
        length(ledger.population_counts) == length(ledger.population_charges) == length(species) ||
        throw(ArgumentError("electromagnetic inflow configuration lacks a typed population ledger"))
    a = ledger.total
    count = sum(BigInt, a.count)
    all(>=(0), a.count) &&
        all(>=(0), ledger.population_counts) &&
        count == sum(BigInt, ledger.population_counts) &&
        BigInt(ledger.initial_last_id) + count == ledger.last_id &&
        all(isfinite, ledger.population_charges) &&
        sum(a.charge) == sum(ledger.population_charges) ||
        throw(ArgumentError("electromagnetic inflow count, charge or ID phase disagrees"))
    issued = Set{UInt64}()
    for (s, ps) in enumerate(species)
        n, q = ledger.population_counts[s], ledger.population_charges[s]
        (iszero(q) || (n > 0 && sign(q) == sign(ps.q))) ||
            throw(ArgumentError("electromagnetic inflow has inconsistent species charge"))
        live_births = 0
        for id in ps.id
            id <= ledger.initial_last_id && continue
            id <= ledger.last_id && !(id in issued) ||
                throw(ArgumentError("electromagnetic inflow has a duplicate or unissued ID"))
            push!(issued, id)
            live_births += 1
        end
        live_births <= n ||
            throw(ArgumentError("electromagnetic live inflow IDs exceed the species birth count"))
    end
    if step == 0
        seed_id = maximum((id for ps in species for id in ps.id); init = zero(UInt64))
        iszero(count) && ledger.last === nothing && ledger.initial_last_id == seed_id ||
            throw(ArgumentError("electromagnetic initial inflow IDs differ from seed particles"))
    end
    recent = _ye_replay_opening(st, ledger, species, step, dt, issued)
    if step == 1
        last_count = recent === nothing ? 0 : sum(BigInt, recent.amounts.count)
        count == last_count ||
            throw(ArgumentError("electromagnetic first-step birth count differs from the ledger"))
    end
    for side = 1:2
        amounts = (a.charge[side], a.impulse[side]..., a.kinetic[side], a.work[side])
        all(isfinite, amounts) &&
            a.kinetic[side] >= 0 &&
            (side == 1 ? a.impulse[side][1] >= 0 : a.impulse[side][1] <= 0) &&
            (!iszero(a.count[side]) || all(iszero, amounts)) ||
            throw(ArgumentError("electromagnetic inflow has invalid signed wall receipts"))
        if recent !== nothing
            b = recent.amounts
            normal = side == 1 ? b.impulse[side][1] : -b.impulse[side][1]
            b.count[side] <= a.count[side] &&
                b.kinetic[side] <= a.kinetic[side] &&
                normal <= abs(a.impulse[side][1]) ||
                throw(ArgumentError("latest electromagnetic inflow exceeds wall receipts"))
            if b.count[side] == a.count[side]
                (b.charge[side], b.impulse[side]..., b.kinetic[side], b.work[side]) == amounts ||
                    throw(ArgumentError("first electromagnetic inflow differs from wall receipts"))
            end
        end
    end
    if recent !== nothing
        for (s, ps) in enumerate(species)
            earlier = ledger.population_counts[s] - recent.population_counts[s]
            older = ledger.population_charges[s] - recent.population_charges[s]
            earlier >= 0 && (iszero(older) || (earlier > 0 && sign(older) == sign(ps.q))) ||
                throw(ArgumentError("latest electromagnetic inflow exceeds species receipts"))
        end
    end
    _ye_validate_inflow_source(st, ledger, species, step, dt; replay = source_replay)
    return recent
end

function _ye_capture_right(st, history, inflow = _ye_inflow_history(st))
    Q = _exact_rational
    initial_right =
        -Q(st.left_plate_charge) - Q(st.background_charge) * Q(st.g.L[1]) -
        sum(history.initial_charges; init = zero(_YeeLayerQ))
    supplied = inflow === nothing ? zero(initial_right) : inflow.total.charge[2]
    return initial_right + history.total_charge[2] - supplied
end

function _ye_cluster_capture_totals(
    st::YeeElectromagneticPIC{T},
    species,
    flight,
    dt,
    opening = nothing,
) where {T}
    _ye_clustered_capture(st) || return nothing
    z = zero(_YeeLayerQ)
    count, charge, impulse, kinetic, work = (0, 0), (z, z), ((z, z, z), (z, z, z)), (z, z), (z, z)
    population_counts = zeros(Int, length(species))
    population_charges = fill(z, length(species))
    transport = z
    newborn_contacts =
        opening === nothing || opening.newborn_contacts === nothing ? nothing :
        copy(opening.newborn_contacts)
    if flight !== nothing
        flight isa _YeeEMClusterFlight{T} &&
            !isempty(flight.clusters) &&
            isfinite(flight.final_live_work) ||
            throw(ArgumentError("electromagnetic grouped capture requires a typed flight receipt"))
        Q = _exact_rational
        limit, duration = Q(st.g.L[1]), Q(dt)
        elapsed = z
        prior_id =
            opening === nothing ? typemax(UInt64) :
            opening.last_id - UInt64(sum(opening.amounts.count))
        seen = Dict{Tuple{Int,Int},Int}()
        for cluster in flight.clusters
            elapsed < cluster.elapsed <= duration &&
                !isempty(cluster.arrivals) &&
                all(
                    isfinite,
                    (
                        cluster.elapsed,
                        cluster.live_work,
                        cluster.death_work_per_charge...,
                        cluster.death_energy_change,
                        cluster.death_field_defect,
                        cluster.death_row_residual,
                    ),
                ) &&
                cluster.death_row_residual >= 0 || throw(
                ArgumentError("electromagnetic capture group time or field receipt is invalid"),
            )
            elapsed = cluster.elapsed
            transport += cluster.live_work
            previous = (0, 0)
            cluster_death_work = z
            for arrival in cluster.arrivals
                s, p, side = arrival.population, arrival.slot, arrival.side
                key = (s, p)
                1 <= s <= length(species) &&
                    p >= 1 &&
                    side in (1, 2) &&
                    isless(previous, key) &&
                    !haskey(seen, key) &&
                    length(seen) < st.max_drift_captures ||
                    throw(ArgumentError("electromagnetic capture group source or count is invalid"))
                ps = species[s]
                isequal(arrival.q, ps.q) &&
                    isequal(arrival.m, ps.m) &&
                    isfinite(arrival.weight) &&
                    arrival.weight >= 0 &&
                    all(isfinite, arrival.velocity) &&
                    isfinite(arrival.start) &&
                    (side == 1 ? arrival.velocity[1] < 0 : arrival.velocity[1] > 0) &&
                    Q(arrival.start) + elapsed * Q(arrival.velocity[1]) == (side == 1 ? z : limit) ||
                    throw(
                        ArgumentError(
                            "electromagnetic grouped arrival differs from its source or exact wall time",
                        ),
                    )
                ordinal = 0
                if arrival.id > prior_id
                    predicted =
                        newborn_contacts === nothing ? nothing :
                        pop!(newborn_contacts, arrival.id, nothing)
                    predicted === nothing &&
                        throw(ArgumentError("electromagnetic newborn capture has no opening row"))
                    row, hit, ordinal = predicted
                    row.population == s &&
                        row.side != side &&
                        hit == elapsed &&
                        row.tag == arrival.tag &&
                        isequal(row.weight, arrival.weight) &&
                        isequal(row.velocity, arrival.velocity) &&
                        Q(arrival.start) == (row.side == 1 ? z : limit) || throw(
                        ArgumentError(
                            "electromagnetic newborn capture differs from its opening row",
                        ),
                    )
                else
                    0 < Q(arrival.start) < limit ||
                        throw(ArgumentError("electromagnetic incumbent capture starts at a plate"))
                end
                physical = _ye_capture_physics(arrival)
                death = physical.charge * cluster.death_work_per_charge[side]
                cluster_death_work += death
                physical.kinetic + death >= 0 || throw(
                    ArgumentError(
                        "electromagnetic grouped arrival would deliver negative wall energy",
                    ),
                )
                count = Base.setindex(count, count[side] + 1, side)
                charge = Base.setindex(charge, charge[side] + physical.charge, side)
                impulse = Base.setindex(impulse, map(+, impulse[side], physical.impulse), side)
                kinetic = Base.setindex(kinetic, kinetic[side] + physical.kinetic, side)
                work = Base.setindex(work, work[side] + death, side)
                population_counts[s] += 1
                population_charges[s] += physical.charge
                seen[key] = ordinal
                previous = key
            end
            cluster.death_field_defect == cluster.death_energy_change + cluster_death_work || throw(
                ArgumentError(
                    "electromagnetic grouped death work and field-energy change disagree",
                ),
            )
        end
        for ((s, p), ordinal) in seen
            born = opening === nothing ? 0 : opening.population_counts[s]
            occupants = Base.checked_add(length(species[s].weight) - born, population_counts[s])
            occupants >= 0 &&
                (iszero(ordinal) ? p <= occupants : p == Base.checked_add(occupants, ordinal)) ||
                throw(ArgumentError("electromagnetic grouped arrival slot differs from its source"))
        end
        (elapsed < duration || iszero(flight.final_live_work)) ||
            throw(ArgumentError("electromagnetic drift has work after an exact endpoint contact"))
        transport += flight.final_live_work
    end
    (newborn_contacts === nothing || isempty(newborn_contacts)) ||
        throw(ArgumentError("electromagnetic opening row is missing its first-drift capture"))
    return (;
        count,
        charge,
        impulse,
        kinetic,
        work,
        population_counts,
        population_charges,
        transport,
    )
end

function _ye_validate_capture_ledger(
    st::YeeElectromagneticPIC{T},
    ledger,
    species,
    right,
    time,
    step,
    dt,
    work,
    physical,
    layer_loss,
    field,
    grouped = nothing;
    inflow = _ye_inflow_history(st),
    opening = nothing,
) where {T}
    ledger isa _YeeEMCaptureLedger{T} ||
        throw(ArgumentError("electromagnetic capture ledger has the wrong precision or phase"))
    isequal(time, _fixed_step_replayed_time(dt, step)) ||
        throw(ArgumentError("electromagnetic capture clock differs from its fixed phase"))
    length(ledger.initial_counts) == length(ledger.initial_charges) == length(species) ||
        throw(ArgumentError("electromagnetic capture population inventory differs"))
    lost_count, lost_charge = BigInt(0), zero(_YeeLayerQ)
    for (s, (count, charge, ps)) in
        enumerate(zip(ledger.initial_counts, ledger.initial_charges, species))
        count >= 0 && isfinite(charge) ||
            throw(ArgumentError("electromagnetic capture initial population is invalid"))
        if inflow !== nothing
            count = Base.checked_add(count, inflow.population_counts[s])
            charge += inflow.population_charges[s]
        end
        count >= length(ps.weight) ||
            throw(ArgumentError("electromagnetic live population exceeds its source history"))
        missing = count - length(ps.weight)
        difference = charge - _ye_population_charge(ps)
        if count == length(ps.weight) || iszero(ps.q)
            iszero(difference) ||
                throw(ArgumentError("capture changes charge without losing a charged particle"))
        else
            iszero(difference) ||
                sign(difference) == sign(ps.q) ||
                throw(ArgumentError("electromagnetic capture loss has the wrong charge sign"))
        end
        if grouped !== nothing
            recent = grouped.population_counts[s]
            older = difference - grouped.population_charges[s]
            recent <= missing &&
                (iszero(older) || (recent < missing && sign(older) == sign(ps.q))) ||
                throw(ArgumentError("electromagnetic grouped capture exceeds the lost population"))
        end
        lost_count += missing
        lost_charge += difference
    end
    capture_bound = BigInt(step) * st.max_drift_captures
    all(>=(0), ledger.total_count) &&
        sum(BigInt, ledger.total_count) == lost_count <= capture_bound &&
        all(isfinite, ledger.total_charge) &&
        sum(ledger.total_charge) == lost_charge ||
        throw(ArgumentError("electromagnetic capture wall and particle inventories differ"))
    left = _ye_free_left(st, ledger, inflow)
    right isa _YeeLayerQ &&
        right == _ye_capture_right(st, ledger, inflow) &&
        right == _yee_closed_right_plate(left, st.background_charge, st.g.L[1], species) ||
        throw(ArgumentError("electromagnetic capture free plate charges differ"))

    event = ledger.last_event
    _ye_clustered_capture(st) == (grouped !== nothing) ||
        throw(ArgumentError("electromagnetic grouped capture policy differs from its history"))
    receipt, received = if grouped !== nothing
        event === nothing || throw(
            ArgumentError("electromagnetic grouped capture cannot contain a single-event ledger"),
        )
        recent_count = sum(BigInt, grouped.count)
        0 <= lost_count - recent_count <= max(step - 1, 0) * BigInt(st.max_drift_captures) &&
            (iszero(recent_count) || grouped.transport == ledger.last_transport_work) || throw(
            ArgumentError(
                "electromagnetic grouped capture disagrees with completed steps or live work",
            ),
        )
        (nothing, sum(grouped.kinetic) + sum(grouped.work))
    elseif event !== nothing
        1 <= event.population <= length(species) && event.side in (1, 2) || throw(
            ArgumentError("electromagnetic terminal event population or plate is invalid"),
        )
        ps = species[event.population]
        ledger.initial_counts[event.population] > length(ps.weight) &&
            isequal(event.m, ps.m) &&
            isequal(event.q, ps.q) &&
            isfinite(event.weight) &&
            event.weight >= 0 &&
            all(isfinite, event.velocity) &&
            (event.side == 1 ? event.velocity[1] < 0 : event.velocity[1] > 0) &&
            all(isfinite, (event.death_work, event.death_field_defect, event.death_row_residual)) &&
            event.death_row_residual >= 0 ||
            throw(ArgumentError("electromagnetic terminal event source or work is invalid"))
        physics = _ye_capture_physics(st, event)
        wall_energy = physics.kinetic + event.death_work
        wall_energy >= 0 && ledger.total_count[event.side] > 0 ||
            throw(ArgumentError("electromagnetic terminal event is not passive"))
        (physics, wall_energy)
    else
        (nothing, zero(_YeeLayerQ))
    end
    for side = 1:2
        impulse, total_kinetic, death_work =
            ledger.total_impulse[side], ledger.total_kinetic[side], ledger.total_death_work[side]
        total_received = total_kinetic + death_work
        all(isfinite, impulse) &&
            isfinite(total_kinetic) &&
            isfinite(death_work) &&
            total_kinetic >= 0 &&
            total_received >= 0 &&
            (side == 1 ? impulse[1] <= 0 : impulse[1] >= 0) ||
            throw(ArgumentError("electromagnetic cumulative wall work or impulse is invalid"))
        if grouped !== nothing && grouped.count[side] > 0
            recent = grouped.count[side]
            recent <= ledger.total_count[side] &&
                grouped.kinetic[side] <= total_kinetic &&
                grouped.kinetic[side] + grouped.work[side] <= total_received &&
                (
                    side == 1 ? grouped.impulse[side][1] >= impulse[1] :
                    grouped.impulse[side][1] <= impulse[1]
                ) || throw(
                ArgumentError("electromagnetic capture group exceeds its cumulative wall receipts"),
            )
            if recent == ledger.total_count[side]
                grouped.charge[side] == ledger.total_charge[side] &&
                    grouped.impulse[side] == impulse &&
                    grouped.kinetic[side] == total_kinetic &&
                    grouped.work[side] == death_work || throw(
                    ArgumentError(
                        "first electromagnetic capture group differs from its wall receipts",
                    ),
                )
            end
        elseif receipt !== nothing && event !== nothing && event.side == side
            kinetic = receipt.kinetic
            kinetic <= total_kinetic && received <= total_received ||
                throw(ArgumentError("terminal event exceeds its cumulative wall receipts"))
            if ledger.total_count[side] == 1
                receipt.charge == ledger.total_charge[side] &&
                    receipt.impulse == impulse &&
                    kinetic == total_kinetic &&
                    event.death_work == death_work ||
                    throw(ArgumentError("first terminal capture differs from its wall receipts"))
            end
        elseif iszero(ledger.total_count[side])
            all(iszero, impulse) &&
                all(iszero, (ledger.total_charge[side], total_kinetic, death_work)) ||
                throw(ArgumentError("electromagnetic wall has receipts without a capture"))
        end
    end
    death_work = if grouped !== nothing
        sum(grouped.work)
    else
        event === nothing ? zero(_YeeLayerQ) : event.death_work
    end
    birth_work = opening === nothing ? zero(_YeeLayerQ) : sum(opening.amounts.work)
    supplied = opening === nothing ? zero(_YeeLayerQ) : sum(opening.amounts.kinetic) - birth_work
    if opening !== nothing
        Q = _exact_rational
        opening_energy =
            Q(st.g.dx[1]) *
            sum(x -> abs2(Q(x)), inflow.last.electric_before; init = zero(_YeeLayerQ)) / 2
        opening_energy <= ledger.last_field_before ||
            throw(ArgumentError("electromagnetic opening Ex exceeds pre-step field energy"))
    end
    exact_work = ledger.last_transport_work + death_work + birth_work
    isfinite(ledger.last_field_before) &&
        ledger.last_field_before >= 0 &&
        ledger.last_field_defect == field - ledger.last_field_before + exact_work + layer_loss ||
        throw(ArgumentError("electromagnetic capture field work differs from stored fields"))
    energy = (ledger.last_transport_work, ledger.last_field_defect, ledger.last_total_defect)
    physical_change = ledger.last_total_defect - received + supplied - layer_loss
    all(isfinite, energy) && isequal(_from_exact(T, exact_work), work) ||
        throw(ArgumentError("electromagnetic capture work differs from completed energy histories"))
    stored_physical_change = _from_exact(T, physical_change)
    # The relativistic physical diagnostic retains the signed zero of its
    # algebraic rounding. The rational wall balance has one exact zero.
    (
        isequal(stored_physical_change, physical) ||
        (st._capture_opening !== nothing && iszero(stored_physical_change) && iszero(physical))
    ) ||
        throw(ArgumentError("electromagnetic capture work differs from completed energy histories"))
    if iszero(step)
        event === nothing && all(iszero, energy) ||
            throw(ArgumentError("electromagnetic initial phase has terminal capture receipts"))
    elseif step == 1 && grouped === nothing
        lost_count == (event === nothing ? 0 : 1) ||
            throw(ArgumentError("first step has inconsistent terminal capture count"))
    end
    return nothing
end

function _ye_death_row!(
    st::YeeElectromagneticPIC{T},
    charge,
    side,
    net = nothing;
    fields = st._candidate,
    impulse = st._impulse,
    workspace = st._charge_workspace,
) where {T}
    Q = _exact_rational
    g = st.g
    exact = _yee_cloud_death_sums(charge, side, g, st.shape)
    _yee_charge_store_exact_candidate!(workspace, exact, g.n[1])
    electric, total = fields.E[1], impulse[1]
    work = field_change = residual = zero(_YeeLayerQ)
    for i in eachindex(electric)
        represented = workspace.candidate[i]
        raw = exact[i]
        if iszero(represented)
            residual = max(residual, abs(raw))
            continue
        end
        before = Q(electric[i])
        after_t = _yee_source_row_exact(before, workspace.candidate, i, T)
        after = Q(after_t)
        transferred = Q(represented)
        if net === nothing
            combined = _from_exact(T, Q(total[i]) + transferred)
            isfinite(combined) ||
                throw(ArgumentError("electromagnetic motion plus death impulse must round finite"))
            total[i] = combined
        else
            net[i] += transferred
        end
        electric[i] = after_t
        work += transferred * (before + after)
        field_change += (after - before) * (after + before)
        residual = max(residual, abs(after - before + raw))
    end
    metric = Q(g.dx[1]) / 2
    return (; work = metric * work, defect = metric * (field_change + work), residual)
end

function _ye_stage_capture!(
    st::YeeElectromagneticPIC{T},
    species,
    stage,
    capture,
    net = nothing;
    fields = st._candidate,
    impulse = st._impulse,
    workspace = st._charge_workspace,
) where {T}
    population, slot, side = capture
    live = stage.candidates[population]
    velocity = ntuple(d -> live.v[d][slot], 3)
    (side == 1 ? velocity[1] < 0 : velocity[1] > 0) ||
        throw(ArgumentError("electromagnetic capture requires an incoming normal velocity"))
    charge = _exact_rational(live.q) * _exact_rational(live.weight[slot])
    death = _ye_death_row!(st, charge, side, net; fields, impulse, workspace)
    event = _YeeEMCaptureEvent(
        population,
        live.id[slot],
        live.tag[slot],
        live.q,
        live.m,
        live.weight[slot],
        velocity,
        side,
        death.work,
        death.defect,
        death.residual,
    )
    physics = _ye_capture_physics(st, event)
    physics.kinetic + death.work >= 0 ||
        throw(ArgumentError("capture would deliver negative represented wall energy"))
    # A separate candidate keeps the existing source binding intact on rejection.
    next = _yl_make_stage(species, stage.candidates, T)
    for a in _yl_particle_arrays(next.candidates[population])
        deleteat!(a, slot)
    end
    return next, event, physics
end

function _ye_next_capture_ledger(
    previous::_YeeEMCaptureLedger{T},
    event,
    physics,
    transport,
    field_before,
    field_defect,
    total_defect,
    grouped = nothing,
) where {T}
    count, charge, impulse, kinetic, work = previous.total_count,
    previous.total_charge,
    previous.total_impulse,
    previous.total_kinetic,
    previous.total_death_work
    if grouped !== nothing
        count = map(Base.checked_add, count, grouped.count)
        charge = map(+, charge, grouped.charge)
        impulse = map((old, delta) -> map(+, old, delta), impulse, grouped.impulse)
        kinetic = map(+, kinetic, grouped.kinetic)
        work = map(+, work, grouped.work)
    elseif event !== nothing
        side = event.side
        count = Base.setindex(count, Base.checked_add(count[side], 1), side)
        charge = Base.setindex(charge, charge[side] + physics.charge, side)
        impulse = Base.setindex(impulse, map(+, impulse[side], physics.impulse), side)
        kinetic = Base.setindex(kinetic, kinetic[side] + physics.kinetic, side)
        work = Base.setindex(work, work[side] + event.death_work, side)
    end
    return _YeeEMCaptureLedger{T}(
        previous.initial_counts,
        previous.initial_charges,
        count,
        charge,
        impulse,
        kinetic,
        work,
        event,
        transport,
        field_before,
        field_defect,
        total_defect,
    )
end

function _ye_validate_drift_contact(st::YeeElectromagneticPIC{T}, contact, ledger, dt) where {T}
    event = ledger.last_event
    if event === nothing
        contact === nothing ||
            throw(ArgumentError("electromagnetic drift has flight history without capture"))
        return nothing
    end
    contact isa _YeeEMDriftContact{T} ||
        throw(ArgumentError("electromagnetic drift capture requires a typed flight receipt"))
    Q = _exact_rational
    limit = Q(st.g.L[1])
    duration = Q(dt)
    wall = event.side == 1 ? zero(limit) : limit
    isfinite(contact.start) &&
        0 < Q(contact.start) < limit &&
        isfinite(contact.elapsed) &&
        0 < contact.elapsed <= duration &&
        Q(contact.start) + contact.elapsed * Q(event.velocity[1]) == wall &&
        all(isfinite, contact.live_work) &&
        sum(contact.live_work) == ledger.last_transport_work &&
        (contact.elapsed < duration || iszero(contact.live_work[2])) ||
        throw(ArgumentError("electromagnetic drift capture time or staged source work differs"))
    return nothing
end

function _ye_first_live_kick(st, fields, ps, p, factor, half)
    if st.relativistic
        velocity = ntuple(d -> ps.v[d][p], Val(3))
        return _ye_relativistic_kick(st, fields, ps.x[1][p], velocity, factor, half)
    end
    E, B = _ye_gather(fields, ps.x[1][p], st.g, st.shape)
    u = _yee_particle_half_kick(ntuple(c -> ps.v[c][p], 3), E, B, factor, half)
    all(isfinite, u) || throw(ArgumentError("electromagnetic first kick does not round finite"))
    return u
end

function _ye_finish_live_kick!(st, candidates, fields, factors, half)
    for (candidate, factor) in zip(candidates, factors), p in eachindex(candidate.weight)
        x = candidate.x[1][p]
        velocity = ntuple(d -> candidate.v[d][p], Val(3))
        v = if st.relativistic
            _ye_relativistic_kick(st, fields, x, velocity, factor, half)
        else
            E, B = _ye_gather(fields, x, st.g, st.shape)
            _yee_particle_half_kick(velocity, E, B, factor, half)
        end
        all(isfinite, v) || throw(ArgumentError("electromagnetic final kick does not round finite"))
        for c = 1:3
            candidate.v[c][p] = v[c]
        end
    end
    return nothing
end

# Event times are exact rational quotients. Each Yee row retains the original
# time coefficient through its stored field boundary, including for a small
# positive remainder that would round to zero as a standalone float.
function _ye_drift_field_stage!(
    out,
    old,
    source,
    g::YeeGrid{1,T},
    forward,
    scale,
    impulse,
) where {T}
    Q = _exact_rational
    for c = 1:3
        current = impulse === nothing ? nothing : impulse[c]
        for i in CartesianIndices(out[c])
            exact = Q(old[c][i]) + scale * _yee_curl_exact(source, i, c, g, forward)
            out[c][i] = _yee_source_row_exact(exact, current, i, T)
        end
    end
    return nothing
end

function _ye_drift_field!(st, output, before, duration, impulse = st._impulse)
    half = -duration / 2
    scale = duration * _exact_rational(st.c)^2
    g = st.g
    _ye_drift_field_stage!(output.B, before.B, before.E, g, true, half, nothing)
    _ye_drift_field_stage!(output.E, before.E, output.B, g, false, scale, impulse)
    _ye_drift_field_stage!(output.B, output.B, output.E, g, true, half, nothing)
    _ye_validate_fields(st, output)
    return _yee_source_work_rational(before.E, output.E, impulse, g.dx[1])
end

function _ye_drift_impulse!(
    st,
    species,
    velocities,
    start,
    finish,
    elapsed,
    impulse = st._impulse,
    work = st._charge_workspace,
)
    g = st.g
    raw = _yee_charge_exact_sums(species, start, finish, g, Val(:impulse), st.shape)
    _yee_charge_store_exact_candidate!(work, raw, g.n[1])
    copyto!(impulse[1], 1, work.candidate, 1, g.n[1])
    _yee_transverse_impulse!(impulse, species, velocities, g, st.shape, elapsed, start, finish)
    return nothing
end

function _ye_live_endpoint(x, velocity, dt, limit)
    stored = _particle_coordinate(x, velocity, dt)
    isfinite(stored) && 0 < _exact_rational(stored) < limit ||
        throw(ArgumentError("electromagnetic drift leaves strict interior"))
    return stored
end

function _ye_drift_endpoint(::Type{T}, exact, limit) where {T}
    0 < exact < limit ||
        throw(ArgumentError("a second electromagnetic exit falls in the same drift"))
    stored = _from_exact(T, exact)
    0 < _exact_rational(stored) < limit ||
        throw(ArgumentError("a surviving electromagnetic endpoint rounds onto a plate"))
    return stored
end

include("yee_specular_drift.jl")

function _ye_drift_capture!(
    st::YeeElectromagneticPIC{T},
    species,
    stage,
    before,
    capture,
    elapsed,
    duration;
    initial_fields = st._candidate,
    impulse = st._impulse,
    workspace = st._charge_workspace,
) where {T}
    Q = _exact_rational
    limit = Q(st.g.L[1])
    0 < elapsed <= duration ||
        throw(ArgumentError("electromagnetic drift capture lies outside the external step"))
    rest = duration - elapsed
    has_remainder = !iszero(rest)
    population, slot, side = capture
    wall = side == 1 ? zero(limit) : limit
    start = [ps.x[1] for ps in species]
    middle = map(stage.candidates, start) do candidate, x
        return [Q(x[p]) + elapsed * Q(candidate.v[1][p]) for p in eachindex(x)]
    end
    middle[population][slot] == wall ||
        throw(ArgumentError("electromagnetic drift does not reach its selected plate"))
    for (s, points) in enumerate(middle), p in eachindex(points)
        (s, p) == (population, slot) && continue
        0 < points[p] < limit ||
            throw(ArgumentError("an electromagnetic drift contact is earlier or tied"))
        if !has_remainder
            points[p] = Q(_ye_drift_endpoint(T, points[p], limit))
        end
    end
    _ye_drift_impulse!(st, species, stage.candidates, start, middle, elapsed, impulse, workspace)
    first_work = _ye_drift_field!(st, initial_fields, before, elapsed, impulse)
    net = map(a -> map(Q, a), impulse)
    next, event, physics = _ye_stage_capture!(
        st,
        species,
        stage,
        capture,
        net[1];
        fields = initial_fields,
        impulse,
        workspace,
    )

    deleteat!(middle[population], slot)
    for (ps, points) in zip(next.candidates, middle), p in eachindex(points)
        end_exact = points[p] + rest * Q(ps.v[1][p])
        ps.x[1][p] = _ye_drift_endpoint(T, end_exact, limit)
    end
    fields, second_work = initial_fields, zero(first_work)
    if has_remainder
        finish = [ps.x[1] for ps in next.candidates]
        _ye_drift_impulse!(
            st,
            next.candidates,
            next.candidates,
            middle,
            finish,
            rest,
            impulse,
            workspace,
        )
        fields = YeeFields(st.g)
        second_work = _ye_drift_field!(st, fields, initial_fields, rest, impulse)
        _ye_add_live_impulse!(net, impulse)
    end
    _ye_store_drift_impulse!(st, net, impulse)
    contact = _YeeEMDriftContact(start[population][slot], elapsed, (first_work, second_work))
    return (; stage = next, event, physics, fields, contact)
end

_ye_plate_rows(st) = ntuple(side -> _yee_cloud_death_sums(one(_YeeLayerQ), side, st.g, st.shape), 2)

# Each face owns its exact row dotted against the common electric midpoint.
# Positive transfer in this row moves signed charge from cloud to plate.
function _ye_plate_transfer!(
    st::YeeElectromagneticPIC{T},
    electric,
    charges,
    face_rows,
    net,
) where {T}
    Q = _exact_rational
    z = zero(_YeeLayerQ)
    work = st._charge_workspace
    left_work = right_work = change = residual = z
    for i in eachindex(electric)
        left, right = face_rows[1][i], face_rows[2][i]
        raw = charges[1] * left + charges[2] * right
        impulse = _from_exact(T, raw)
        isfinite(impulse) ||
            throw(ArgumentError("electromagnetic plate-transfer impulse must round finite"))
        work.candidate[i] = impulse
        before = Q(electric[i])
        if !iszero(impulse)
            electric[i] = _yee_source_row_exact(before, work.candidate, i, T)
            net === nothing || (net[i] += Q(impulse))
        end
        after = Q(electric[i])
        midpoint_sum = before + after
        left_work += left * midpoint_sum
        right_work += right * midpoint_sum
        change += (after - before) * midpoint_sum
        residual = max(residual, abs(after - before + raw))
    end
    metric = Q(st.g.dx[1]) / 2
    work_per_charge = (metric * left_work, metric * right_work)
    energy_change = metric * change
    defect = energy_change + sum(map(*, charges, work_per_charge))
    return _YeeEMPlateTransfer(work_per_charge, energy_change, defect, residual)
end

function _ye_cluster_death!(st, fields, arrivals, face_rows, net)
    Q = _exact_rational
    z = zero(_YeeLayerQ)
    charges = (z, z)
    for arrival in arrivals
        side = arrival.side
        charges = Base.setindex(charges, charges[side] + Q(arrival.q) * Q(arrival.weight), side)
    end
    return _ye_plate_transfer!(st, fields.E[1], charges, face_rows, net)
end

function _ye_add_live_impulse!(net, impulse)
    for c = 1:3, i in eachindex(net[c])
        net[c][i] += _exact_rational(impulse[c][i])
    end
    return nothing
end

function _ye_store_drift_impulse!(
    st::YeeElectromagneticPIC{T},
    net,
    destination = st._impulse,
) where {T}
    for c = 1:3, i in eachindex(net[c])
        impulse = _from_exact(T, net[c][i])
        isfinite(impulse) || throw(ArgumentError("electromagnetic drift impulse must round finite"))
        destination[c][i] = impulse
    end
    return nothing
end

function _ye_stage_cluster(::Type{T}, contacts, candidates, species, slots, points, limit) where {T}
    arrivals = _YeeEMClusterArrival{T}[]
    removed = [Int[] for _ in candidates]
    for (_, s, p, side) in contacts
        j = searchsortedfirst(slots[s], p)
        j <= length(slots[s]) && slots[s][j] == p ||
            throw(ArgumentError("electromagnetic capture cannot remove an inactive particle"))
        wall = side == 1 ? zero(limit) : limit
        points[s][j] == wall ||
            throw(ArgumentError("electromagnetic capture group does not reach its selected plate"))
        ps = candidates[s]
        velocity = ntuple(c -> ps.v[c][j], 3)
        source = species[s].x[1]
        origin = p <= length(source) ? source[p] : (side == 1 ? _from_exact(T, limit) : zero(T))
        push!(
            arrivals,
            _YeeEMClusterArrival(
                s,
                p,
                ps.id[j],
                ps.tag[j],
                ps.q,
                ps.m,
                ps.weight[j],
                velocity,
                side,
                origin,
            ),
        )
        push!(removed[s], j)
    end
    return arrivals, removed
end

function _ye_plan_newborn_captures!(plan, st, species, opening, duration)
    slots = [length(ps.weight) for ps in species]
    for row in opening
        s = row.population
        slots[s] = Base.checked_add(slots[s], 1)
        hit = _ye_opening_path(st, row, duration).contact
        hit === nothing && continue
        length(plan) < st.max_drift_captures ||
            throw(ArgumentError("electromagnetic drift exceeds max_drift_captures"))
        push!(plan, (hit, s, slots[s], 3 - row.side))
    end
    return nothing
end

function _ye_prepare_cluster_endpoints!(::Type{T}, finish, removed, limit, terminal) where {T}
    for (points, arriving_slots) in zip(finish, removed)
        next = 1
        for j in eachindex(points)
            if next <= length(arriving_slots) && arriving_slots[next] == j
                next += 1
                continue
            end
            if terminal
                points[j] = _exact_rational(_ye_drift_endpoint(T, points[j], limit))
            else
                0 < points[j] < limit || throw(
                    ArgumentError("electromagnetic capture group leaves an unresolved contact"),
                )
            end
        end
    end
    return nothing
end

function _ye_cluster_drift!(
    st::YeeElectromagneticPIC{T},
    species,
    stage::_YeeLongitudinalStage{T},
    before::YeeFields{1,T},
    plan::Vector{Tuple{_YeeLayerQ,Int,Int,Int}},
    duration::_YeeLayerQ,
    step::Int;
    inflow = nothing,
) where {T}
    Q = _exact_rational
    z = zero(_YeeLayerQ)
    limit = Q(st.g.L[1])
    next = _yl_make_stage(species, stage.candidates, T)
    live = next.candidates
    start = Vector{_YeeLayerQ}[map(Q, ps.x[1]) for ps in species]
    face_rows = _ye_plate_rows(st)
    net = map(a -> fill(z, length(a)), st._impulse)
    clusters = _YeeEMDriftCluster{T}[]
    elapsed, transport = z, z
    fields, output = before, st._candidate
    transfer = nothing
    if inflow !== nothing
        _ye_append_opening!(live, start, inflow, limit)
        _ye_admit_rest(st, live, _from_exact(T, duration))
        source = _ye_opening_amounts(inflow, live, (z, z))
        electric = copy(before.E[1])
        charges = map(-, source.amounts.charge)
        receipt = _ye_plate_transfer!(st, electric, charges, face_rows, net[1])
        transfer = _YeeEMOpeningTransfer(step, inflow, copy(before.E[1]), receipt)
        fields = YeeFields{1,T}((electric, before.E[2], before.E[3]), before.B)
    end
    slots = [collect(eachindex(ps.weight)) for ps in live]
    spare = isempty(plan) || first(plan)[1] == duration ? nothing : YeeFields(st.g)
    # Earlier positions become the next interval's scratch after each capture.
    finish = isempty(plan) ? start : [_YeeLayerQ[] for _ in live]
    first_hit = firstindex(plan)
    while first_hit <= lastindex(plan)
        contact_time = plan[first_hit][1]
        next_hit = first_hit + 1
        while next_hit <= lastindex(plan) && plan[next_hit][1] == contact_time
            next_hit += 1
        end
        interval = contact_time - elapsed
        interval > 0 && contact_time <= duration ||
            throw(ArgumentError("electromagnetic capture groups must advance within the drift"))
        for s in eachindex(live)
            points, destinations = start[s], finish[s]
            velocity = live[s].v[1]
            resize!(destinations, length(points))
            for j in eachindex(velocity)
                destinations[j] = points[j] + interval * Q(velocity[j])
            end
        end
        arrivals, removed = _ye_stage_cluster(
            T,
            view(plan, first_hit:(next_hit-1)),
            live,
            species,
            slots,
            finish,
            limit,
        )
        _ye_prepare_cluster_endpoints!(T, finish, removed, limit, contact_time == duration)
        _ye_drift_impulse!(st, live, live, start, finish, interval)
        work = _ye_drift_field!(st, output, fields, interval)
        transport += work
        _ye_add_live_impulse!(net, st._impulse)
        death = _ye_cluster_death!(st, output, arrivals, face_rows, net[1])
        push!(
            clusters,
            _YeeEMDriftCluster(
                contact_time,
                arrivals,
                work,
                death.work_per_charge,
                death.energy_change,
                death.defect,
                death.residual,
            ),
        )
        for (ps, points, original, arriving_slots) in zip(live, finish, slots, removed)
            isempty(arriving_slots) && continue
            for array in _yl_particle_arrays(ps)
                deleteat!(array, arriving_slots)
            end
            deleteat!(points, arriving_slots)
            deleteat!(original, arriving_slots)
        end
        start, finish = finish, start
        elapsed, first_hit = contact_time, next_hit
        fields = output
        if contact_time < duration
            if fields === st._candidate
                spare === nothing && throw(
                    ArgumentError(
                        "electromagnetic capture remainder requires detached field storage",
                    ),
                )
                output = spare
            else
                output = st._candidate
            end
        end
    end
    interval = duration - elapsed
    for (ps, points) in zip(live, start), j in eachindex(ps.x[1])
        ps.x[1][j] = _ye_drift_endpoint(T, points[j] + interval * Q(ps.v[1][j]), limit)
    end
    final_live_work = z
    if interval > 0
        endpoint = [ps.x[1] for ps in live]
        _ye_drift_impulse!(st, live, live, start, endpoint, interval)
        final_live_work = _ye_drift_field!(st, output, fields, interval)
        _ye_add_live_impulse!(net, st._impulse)
        fields = output
    end
    _ye_store_drift_impulse!(st, net)
    contact = isempty(clusters) ? nothing : _YeeEMClusterFlight(clusters, final_live_work)
    return (; stage = next, fields, contact, transfer, transport = transport + final_live_work)
end

# The wide Boris owner receives the gathered fields and q/m without first
# narrowing them to grid precision. Only the output velocity is stored as T.
function _ye_relativistic_kick(st, fields, x, v::NTuple{3,T}, factor, half) where {T}
    iszero(factor) && return v
    E, B = _ye_gather(fields, x, st.g, st.shape)
    return _ye_relativistic_kick_fields(v, E, B, factor, half, st.c)
end

function _ye_relativistic_kick_fields(v::NTuple{3,T}, E, B, factor, half, c) where {T}
    all(iszero, E) && all(iszero, B) && return v
    gap = _exact_lorentz_gap(v..., c)
    wide = _kinematics_bigfloat() do
        gamma = inv(sqrt(BigFloat(gap)))
        momentum = map(value -> gamma * BigFloat(value), v)
        field = map(BigFloat, (E..., B...))
        out, _ = _boris_rel_momentum(
            momentum...,
            field...,
            BigFloat(factor),
            BigFloat(half),
            BigFloat(c)^2,
        )
        return out
    end
    out = map(value -> _kinematics_round(T, value), wide)
    all(isfinite, out) && _subluminal_velocity_exact(out, c) ||
        throw(ArgumentError("relativistic bounded Yee kick must round to finite |v| < c"))
    return out
end

_ye_replay_free_drift(st) =
    st.relativistic && st._capture === nothing && st._specular === nothing && st._layer !== nothing

function _ye_relativistic_free_drift!(
    impulse,
    workspace,
    st::YeeElectromagneticPIC{T},
    before,
    species,
    candidates,
    factors,
    tau,
    duration,
) where {T}
    g = st.g
    Q = _exact_rational
    limit, half = Q(g.L[1]), duration / 2
    for (ps, candidate, factor) in zip(species, candidates, factors), p in eachindex(ps.weight)
        x = ps.x[1][p]
        v = _ye_first_live_kick(st, before, ps, p, factor, half)
        # Constant physical vx makes strict interior endpoints sufficient to
        # exclude contact. The represented segment is the one deposited below.
        exact = Q(x) + duration * Q(v[1])
        0 < exact < limit || throw(ArgumentError("relativistic bounded Yee drift reaches a plate"))
        stored = _from_exact(T, exact)
        0 < Q(stored) < limit ||
            throw(ArgumentError("relativistic bounded Yee drift endpoint rounds onto a plate"))
        candidate.x[1][p] = stored
        for d = 1:3
            candidate.v[d][p] = v[d]
        end
    end
    start, finish = map(ps -> ps.x[1], species), map(ps -> ps.x[1], candidates)
    yee_longitudinal_impulse!(impulse[1], species, start, finish, g, workspace; shape = st.shape)
    _yee_transverse_impulse!(impulse, species, candidates, g, st.shape, tau, start, finish)
    return nothing
end

function _ye_relativistic_energy_histories(
    st::YeeElectromagneticPIC{T},
    opening,
    closing,
    field_delta::_YeeLayerQ,
    work,
) where {T}
    Q = _exact_rational
    previous = _relativistic_moment_exact(opening, st.c, Val(0))
    next = _relativistic_moment_exact(closing, st.c, Val(0))
    all(isfinite, (previous, next, work)) ||
        throw(ArgumentError("relativistic bounded Yee work and kinetic energies must round finite"))
    defect = _from_exact(T, Q(next) - Q(previous) - Q(work))
    physical = _relativistic_moment_exact(closing, st.c, Val(0), field_delta, opening)
    all(isfinite, (defect, physical)) ||
        throw(ArgumentError("relativistic bounded Yee energy histories must round finite"))
    return defect, physical
end

function _ye_step_relativistic!(st::YeeElectromagneticPIC{T}, species, tau, time, step) where {T}
    # Linearization about zero velocity has the classical mass/charge response.
    _ye_admit_rest(st, species, tau)
    g, candidates, fields, wall = st.g, st._stage[].candidates, st._candidate, st._specular
    layer = st._layer
    oldfield = _yee_layer_energy(st.fields, st)
    layer_step = if layer === nothing
        nothing
    else
        previous = layer.ledger[]
        _ye_validate_layer_ledger(
            st,
            previous,
            oldfield,
            st.time[],
            st.step[],
            st.last_dt[],
            st.last_work[],
        )
        damping = _ye_layer_damping(st, tau)
        first_loss = _ye_layer_damp!(layer.before, st.fields, st, damping)
        (; previous, damping, first_loss)
    end
    before = layer === nothing ? st.fields : layer.before
    duration = _exact_rational(tau)
    factors = [_boris_exact_factor(_validated_boris_factor(ps)) for ps in species]
    contacts = if wall === nothing
        _ye_relativistic_free_drift!(
            st._impulse,
            st._charge_workspace,
            st,
            before,
            species,
            candidates,
            factors,
            tau,
            duration,
        )
    else
        _ye_specular_drift!(
            st._impulse,
            st._charge_workspace,
            st,
            species,
            candidates,
            before,
            factors,
            duration,
            step,
        )
    end
    _yee_candidate_step!(fields, before, g, tau, st.c, st._impulse)
    _ye_validate_fields(st, fields)
    _ye_finish_live_kick!(st, candidates, fields, factors, duration / 2)

    work, field_delta, next_layer = if layer_step === nothing
        transport = yee_source_work(before.E, fields.E, st._impulse, g)
        transport, _yee_layer_energy(fields, st) - oldfield, nothing
    else
        exact_work = _yee_source_work_rational(before.E, fields.E, st._impulse, g.dx[1])
        transport = _from_exact(T, exact_work)
        final_loss = _ye_layer_damp!(fields, fields, st, layer_step.damping)
        loss = map(+, layer_step.first_loss, final_loss)
        newfield = _yee_layer_energy(fields, st)
        ledger =
            _ye_next_layer_ledger(layer_step.previous, loss, exact_work, oldfield, newfield)
        _ye_validate_layer_ledger(st, ledger, newfield, time, step, tau, transport)
        transport, newfield - oldfield, ledger
    end
    defect, physical = _ye_relativistic_energy_histories(st, species, candidates, field_delta, work)
    receipt =
        wall === nothing ? nothing :
        _ye_specular_snapshot(wall, st.time[], st.fields, species, contacts, st.c)
    free_opening =
        _ye_replay_free_drift(st) ? _ye_drift_opening(st.time[], st.fields, species) : nothing

    for (ps, candidate) in zip(species, candidates)
        copyto!(ps.x[1], candidate.x[1])
        foreach(copyto!, ps.v, candidate.v)
    end
    foreach(copyto!, st.fields.E, fields.E)
    foreach(copyto!, st.fields.B, fields.B)
    foreach(copyto!, st.last_impulse, st._impulse)
    st.time[], st.step[], st.last_dt[] = time, step, tau
    st.last_work[], st.last_modified_energy_defect[], st.last_physical_energy_change[] =
        work, defect, physical
    if layer !== nothing && next_layer !== nothing
        layer.ledger[] = next_layer
        layer.free_opening[] = free_opening
    end
    wall === nothing || (wall.history[] = receipt)
    return st
end

function step!(st::YeeElectromagneticPIC{T}, particles, dt::Real; inflow = nothing) where {T}
    _yl_require_mode()
    species = _yl_species(particles)
    tau = _require_finite_positive_real("dt", dt, T)
    st.initialized[] || throw(ArgumentError("call init! before electromagnetic stepping"))
    _ye_validate_phase(st)
    st.step[] == 0 ||
        isequal(tau, st.last_dt[]) ||
        throw(ArgumentError("electromagnetic dt is fixed after first success"))
    tau < maxwell_cfl(st) || throw(ArgumentError("dt must be strictly below Maxwell CFL"))
    next_time, next_step = _validated_step_clock(st.time[], st.step[], tau)
    next_time > st.time[] || throw(ArgumentError("electromagnetic time must advance finitely"))
    _yl_validate_populations(st, species)
    _yl_validate_bound(st, species)
    _ye_validate_fields(st, st.fields)
    if st.relativistic
        inflow === nothing || throw(ArgumentError("inflow requires particle_boundary=:open"))
        st._capture_opening === nothing ||
            return _ye_step_relativistic_capture!(st, species, tau, next_time, next_step)
        return _ye_step_relativistic!(st, species, tau, next_time, next_step)
    end
    layer, capture_store = st._layer, st._capture
    capture_state =
        capture_store === nothing ? nothing : (owner = capture_store, history = capture_store[])
    capture_enabled = capture_state !== nothing
    drift_capture = st._drift_contact !== nothing
    clustered = _ye_clustered_capture(st)
    z = zero(_YeeLayerQ)
    oldfield = _yee_layer_energy(st.fields, st)
    oldenergy = _kinetic_energy_rational(species) + oldfield
    layer_start = if layer === nothing
        nothing
    else
        previous = layer.ledger[]
        _ye_validate_layer_ledger(
            st,
            previous,
            oldfield,
            st.time[],
            st.step[],
            st.last_dt[],
            st.last_work[],
        )
        (; owner = layer, previous)
    end
    before = layer_start === nothing ? st.fields : layer_start.owner.before
    previous_loss = layer_start === nothing ? z : sum(layer_start.previous.last_face_loss)
    inflow_store = st._inflow
    inflow_history = inflow_store === nothing ? nothing : inflow_store[]
    if capture_state !== nothing
        capture_history = capture_state.history
        opening_before = _ye_validate_inflow(st, inflow_history, species, st.step[], st.last_dt[])
        grouped_before = if clustered
            _ye_cluster_capture_totals(st, species, st._drift_contact[], st.last_dt[], opening_before)
        else
            nothing
        end
        _ye_validate_capture_ledger(
            st,
            capture_history,
            species,
            st.right_plate_charge[],
            st.time[],
            st.step[],
            st.last_dt[],
            st.last_work[],
            st.last_physical_energy_change[],
            previous_loss,
            oldfield,
            grouped_before;
            inflow = inflow_history,
            opening = opening_before,
        )
        if drift_capture && !clustered
            _ye_validate_drift_contact(st, st._drift_contact[], capture_history, st.last_dt[])
        end
    end
    if capture_enabled || st._specular !== nothing
        _ye_admit_rest(st, species, tau)
    else
        _ye_admit_step(st, species, tau, oldenergy)
    end
    layer_step = if layer_start === nothing
        nothing
    else
        damping = _ye_layer_damping(st, tau)
        first_loss = _ye_layer_damp!(before, st.fields, st, damping)
        (; layer_start..., damping, first_loss)
    end
    oldkinetic = _kinetic_energy_checked(species, T, Val(false))
    stage, g = st._stage[], st.g
    Q = _exact_rational
    duration, length_exact = Q(tau), Q(g.L[1])
    source = st._inflow_source
    opening_rows = if source === nothing
        _ye_admit_inflow(st, species, inflow, duration)
    else
        inflow === nothing ||
            throw(ArgumentError("per-step inflow cannot override a configured source"))
        st.step[] == 0 && _ye_inflow_velocity_support(st, source, species, duration)
        phase = _ye_inflow_schedule(source, next_step, duration)
        _ye_source_opening_rows(st, phase, species, next_step, duration, inflow_history.last_id)
    end
    half = duration / 2
    capture = nothing
    plan = clustered ? Tuple{_YeeLayerQ,Int,Int,Int}[] : nothing
    elapsed, tied = duration, false
    factors = [_boris_exact_factor(_validated_boris_factor(ps)) for ps in species]
    specular_contacts = if st._specular === nothing
        for (s, (ps, candidate, factor)) in enumerate(zip(species, stage.candidates, factors)),
            p in eachindex(ps.weight)

            x = ps.x[1][p]
            u = _ye_first_live_kick(st, before, ps, p, factor, half)
            ideal = capture_enabled ? Q(x) + duration * Q(u[1]) : nothing
            if drift_capture
                if ideal <= 0 || ideal >= length_exact
                    side = ideal <= 0 ? 1 : 2
                    wall = side == 1 ? z : length_exact
                    hit = (wall - Q(x)) / Q(u[1])
                    if plan !== nothing
                        length(plan) < st.max_drift_captures || throw(
                            ArgumentError("electromagnetic drift exceeds max_drift_captures"),
                        )
                        push!(plan, (hit, s, p, side))
                    elseif capture === nothing || hit < elapsed
                        capture, elapsed, tied = (s, p, side), hit, false
                    elseif hit == elapsed
                        tied = true
                    end
                end
            elseif capture_enabled && (ideal <= 0 || ideal >= length_exact)
                iszero(ideal) ||
                    ideal == length_exact ||
                    throw(ArgumentError("electromagnetic capture requires exact terminal contact"))
                capture === nothing ||
                    throw(ArgumentError("electromagnetic terminal contact must be unique"))
                side = iszero(ideal) ? 1 : 2
                capture = (s, p, side)
                candidate.x[1][p] = side == 1 ? zero(T) : g.L[1]
            else
                candidate.x[1][p] = _ye_live_endpoint(x, u[1], tau, length_exact)
            end
            for c = 1:3
                candidate.v[c][p] = u[c]
            end
        end
        nothing
    else
        _ye_specular_drift!(
            st._impulse,
            st._charge_workspace,
            st,
            species,
            stage.candidates,
            before,
            factors,
            duration,
            next_step,
        )
    end
    tied && throw(ArgumentError("electromagnetic drift capture requires a unique earliest hit"))
    next_stage, fields = stage, st._candidate
    event, outgoing, contact = nothing, nothing, nothing
    transfer, opening, grouped_transport = nothing, nothing, z
    group_hit = plan !== nothing && !isempty(plan)
    if group_hit || opening_rows !== nothing
        plan === nothing && throw(ArgumentError("electromagnetic opening requires grouped drift"))
        if st.capture_newborns && opening_rows !== nothing
            _ye_plan_newborn_captures!(plan, st, species, opening_rows, duration)
        end
        sort!(plan)
        captured = Set((s, p) for (_, s, p, _) in plan)
        opening_rows === nothing && _ye_exclude_exit(st, species, tau, oldenergy, captured)
        result = _ye_cluster_drift!(
            st,
            species,
            stage,
            before,
            plan,
            duration,
            next_step;
            inflow = opening_rows,
        )
        next_stage, fields, contact = result.stage, result.fields, result.contact
        transfer, grouped_transport = result.transfer, result.transport
        if transfer !== nothing
            opening =
                _ye_opening_amounts(transfer.particles, species, transfer.transfer.work_per_charge)
            supplied_kinetic = sum(opening.amounts.kinetic)
            enlarged_energy = oldenergy + supplied_kinetic + max(z, transfer.transfer.energy_change)
            _ye_exclude_exit(st, species, tau, enlarged_energy, captured)
        end
    elseif drift_capture && capture !== nothing
        result = _ye_drift_capture!(st, species, stage, before, capture, elapsed, duration)
        next_stage, fields, event, outgoing, contact =
            result.stage, result.fields, result.event, result.physics, result.contact
        _ye_exclude_exit(st, species, tau, oldenergy, (capture[1], capture[2]))
    else
        if capture_enabled
            captured = capture === nothing ? nothing : (capture[1], capture[2])
            _ye_exclude_exit(st, species, tau, oldenergy, captured)
        end
        if drift_capture
            for (ps, candidate) in zip(species, stage.candidates), p in eachindex(ps.weight)
                candidate.x[1][p] =
                    _ye_live_endpoint(ps.x[1][p], candidate.v[1][p], tau, length_exact)
            end
        end
        if specular_contacts === nothing
            old, new = [ps.x[1] for ps in species], [ps.x[1] for ps in stage.candidates]
            yee_longitudinal_impulse!(
                st._impulse[1],
                species,
                old,
                new,
                g,
                st._charge_workspace;
                shape = st.shape,
            )
            _yee_transverse_impulse!(
                st._impulse,
                species,
                stage.candidates,
                g,
                st.shape,
                tau,
                old,
                new,
            )
        end
        _yee_candidate_step!(fields, before, g, tau, st.c, st._impulse)
        _ye_validate_fields(st, fields)
    end
    _ye_finish_live_kick!(st, next_stage.candidates, fields, factors, half)

    layer_commit = capture_commit = inflow_commit = nothing
    if layer_step === nothing && capture_state === nothing
        work = yee_source_work(before.E, fields.E, st._impulse, g)
        change = _ye_physical_energy(st, next_stage.candidates, fields) - oldenergy
    else
        # Preserve the endpoint bracket of each live map before any damping.
        next_inflow_history =
            inflow_history === nothing ? nothing :
            _ye_next_inflow(inflow_history, transfer, opening)
        checked_opening =
            _ye_validate_inflow(st, next_inflow_history, next_stage.candidates, next_step, tau)
        grouped =
            _ye_cluster_capture_totals(st, next_stage.candidates, contact, tau, checked_opening)
        transport = if transfer !== nothing
            grouped_transport
        elseif contact === nothing
            _yee_source_work_rational(before.E, fields.E, st._impulse, g.dx[1])
        elseif contact isa _YeeEMDriftContact
            sum(contact.live_work)
        elseif contact isa _YeeEMClusterFlight && grouped !== nothing
            grouped.transport
        else
            throw(ArgumentError("electromagnetic drift contact lacks its matching receipt"))
        end
        losses = if layer_step === nothing
            (z, z)
        else
            final_loss = _ye_layer_damp!(fields, fields, st, layer_step.damping)
            map(+, layer_step.first_loss, final_loss)
        end
        if capture !== nothing && contact === nothing
            next_stage, event, outgoing = _ye_stage_capture!(st, species, stage, capture)
        end
        death_work, wall_energy = if clustered
            death = sum(grouped.work)
            (death, sum(grouped.kinetic) + death)
        elseif event !== nothing
            (event.death_work, outgoing.kinetic + event.death_work)
        else
            (z, z)
        end
        birth_work = opening === nothing ? z : sum(opening.amounts.work)
        supplied = opening === nothing ? z : sum(opening.amounts.kinetic) - birth_work
        exact_work = transport + death_work + birth_work
        newfield = _yee_layer_energy(fields, st)
        work = _from_exact(T, exact_work)
        change = _kinetic_energy_rational(next_stage.candidates) + newfield - oldenergy
        if capture_state !== nothing
            loss = sum(losses)
            next_capture_history = _ye_next_capture_ledger(
                capture_state.history,
                event,
                outgoing,
                transport,
                oldfield,
                newfield - oldfield + exact_work + loss,
                change + wall_energy - supplied + loss,
                grouped,
            )
            right = _ye_capture_right(st, next_capture_history, next_inflow_history)
            _ye_validate_capture_ledger(
                st,
                next_capture_history,
                next_stage.candidates,
                right,
                next_time,
                next_step,
                tau,
                work,
                _from_exact(T, change),
                loss,
                newfield,
                grouped;
                inflow = next_inflow_history,
                opening = checked_opening,
            )
            if drift_capture && !clustered
                _ye_validate_drift_contact(st, contact, next_capture_history, tau)
            end
            capture_commit = (; owner = capture_state.owner, history = next_capture_history, right)
            if inflow_store !== nothing
                next_inflow_history isa _YeeEMOpeningLedger{T} ||
                    throw(ArgumentError("electromagnetic opening ledger is absent"))
                inflow_commit = (; owner = inflow_store, history = next_inflow_history)
            end
        end
        if layer_step !== nothing
            next_ledger =
                _ye_next_layer_ledger(layer_step.previous, losses, exact_work, oldfield, newfield)
            _ye_validate_layer_ledger(st, next_ledger, newfield, next_time, next_step, tau, work)
            layer_commit = (; owner = layer_step.owner, history = next_ledger)
        end
    end
    newkinetic = kinetic_energy(next_stage.candidates)
    all(isfinite, (oldkinetic, newkinetic, work)) ||
        throw(ArgumentError("electromagnetic work/kinetic diagnostics must round finite"))
    defect = _from_exact(
        T,
        _exact_rational(newkinetic) - _exact_rational(oldkinetic) - _exact_rational(work),
    )
    physical = _from_exact(T, change)
    all(isfinite, (defect, physical)) ||
        throw(ArgumentError("electromagnetic energy histories must round finite"))
    wall = st._specular
    specular_receipt = if wall !== nothing && specular_contacts !== nothing
        # Keep the unpublished undamped opening; restore replays the first
        # layer half-step. Without a layer this is the same array as `before`.
        _ye_specular_snapshot(wall, st.time[], st.fields, species, specular_contacts, st.c)
    else
        nothing
    end
    # Every required candidate, diagnostic and clock is complete before publication.
    if capture === nothing && !group_hit && transfer === nothing
        for (ps, candidate) in zip(species, stage.candidates)
            copyto!(ps.x[1], candidate.x[1])
            foreach(copyto!, ps.v, candidate.v)
        end
    else
        # Reserve every growing leaf before changes to any public lengths or values.
        for (ps, candidate) in zip(species, next_stage.candidates)
            for (out, input) in zip(_yl_particle_arrays(ps), _yl_particle_arrays(candidate))
                length(out) < length(input) && sizehint!(out, length(input))
            end
        end
        for (ps, candidate) in zip(species, next_stage.candidates)
            for (out, input) in zip(_yl_particle_arrays(ps), _yl_particle_arrays(candidate))
                resize!(out, length(input))
                copyto!(out, input)
            end
        end
        st._stage[] = next_stage
    end
    foreach(copyto!, st.fields.E, fields.E)
    foreach(copyto!, st.fields.B, fields.B)
    foreach(copyto!, st.last_impulse, st._impulse)
    st.time[], st.step[], st.last_dt[] = next_time, next_step, tau
    st.last_work[], st.last_modified_energy_defect[], st.last_physical_energy_change[] =
        work, defect, physical
    layer_commit === nothing || (layer_commit.owner.ledger[] = layer_commit.history)
    if capture_commit !== nothing
        capture_commit.owner[] = capture_commit.history
        st.right_plate_charge[] = capture_commit.right
    end
    drift_capture && (st._drift_contact[] = contact)
    inflow_commit === nothing || (inflow_commit.owner[] = inflow_commit.history)
    if wall !== nothing && specular_receipt !== nothing
        wall.history[] = specular_receipt
    end
    return st
end

include("yee_relativistic_capture.jl")
