struct _TAHIonRFHeating{T}
    geometry::NamedTuple
    population::Int
    ray_species::Int
    charge::T
    mass::T
    node_power::Matrix{_CompositeQ}
    launch_power::_CompositeQ
    annulus_power::_CompositeQ
    outside_power::_CompositeQ
    calibration::_CompositeQ
    envelope::Union{Nothing,_AntennaLinearEnvelope{_CompositeQ}}
    exposure_limit::Union{Nothing,_CompositeQ}
end

const _TAHIonRFProjection = Vector{Vector{Pair{CartesianIndex{2},_CompositeQ}}}

struct _TAHIonRFFeedback{T}
    geometry::NamedTuple
    population::Int
    ray_species::Int
    charge::T
    mass::T
    launch_power::_CompositeQ
    calibration::_CompositeQ
    envelope::Union{Nothing,_AntennaLinearEnvelope{_CompositeQ}}
    exposure_limit::Union{Nothing,_CompositeQ}
    ray::NamedTuple
    projection::_TAHIonRFProjection
end

struct _TAHIonRFBinding{T}
    ray_species::Int
    population::Int
    charge::T
    mass::T
end

struct _TAHJointIonRFHeating{T}
    geometry::NamedTuple
    receivers::Vector{_TAHIonRFBinding{T}}
    launch_power::_CompositeQ
    calibration::_CompositeQ
    envelope::Union{Nothing,_AntennaLinearEnvelope{_CompositeQ}}
    exposure_limit::Union{Nothing,_CompositeQ}
    ray::NamedTuple
    projection::_TAHIonRFProjection
end

const _TAHIonRFSource{T} = Union{_TAHIonRFHeating{T},_TAHIonRFFeedback{T},_TAHJointIonRFHeating{T}}
const _TAHIonRFTraceSource = Union{_TAHIonRFFeedback,_TAHJointIonRFHeating}

struct _TAHIonRFWork
    ideal::_CompositeQ
    stored::_CompositeQ
    momentum::NTuple{3,_CompositeQ}
end

struct _TAHIonRFPhase{T}
    elapsed::_CompositeQ
    opening::T
    opening_pending::Array{_CompositeQ,3}
    pending::Array{_CompositeQ,3}
    before::Union{Nothing,NTuple{3,Vector{T}}}
    opening_work::_TAHIonRFWork
    last_work::_TAHIonRFWork
end

struct _TAHIonRFFeedbackPhase{T}
    receiver::_TAHIonRFPhase{T}
    moments::Vector{NTuple{3,_CompositeQ}}
    node_power::Union{Nothing,Matrix{_CompositeQ}}
    power::_TAHRFPartition
    opening::_TAHRFPartition
    total::_TAHRFPartition
end

struct _TAHMultiIonRFFeedbackPhase{T}
    receiver::_TAHIonRFPhase{T}
    moments::Matrix{_CompositeQ}
    node_power::Union{Nothing,Matrix{_CompositeQ}}
    power::_TAHRFPartition
    opening::_TAHRFPartition
    total::_TAHRFPartition
    other_power::_CompositeQ
    opening_other::_CompositeQ
    total_other::_CompositeQ
end

const _TAHIonRFLivePhase = Union{_TAHIonRFFeedbackPhase,_TAHMultiIonRFFeedbackPhase}
const _TAHReceiverRFShares = NTuple{2,_CompositeQ}

struct _TAHJointIonRFPartition
    receivers::Vector{_TAHReceiverRFShares}
    other::_CompositeQ
    unallocated::_CompositeQ
end

struct _TAHJointIonRFPhase{T}
    receivers::Vector{_TAHIonRFPhase{T}}
    moments::Matrix{_CompositeQ}
    node_power::Union{Nothing,Vector{Matrix{_CompositeQ}}}
    power::_TAHJointIonRFPartition
    opening::_TAHJointIonRFPartition
    total::_TAHJointIonRFPartition
end

const _TAHIonRFPhaseState{T} = Union{
    _TAHIonRFPhase{T},
    _TAHIonRFFeedbackPhase{T},
    _TAHMultiIonRFFeedbackPhase{T},
    _TAHJointIonRFPhase{T},
}

_tah_ion_rf_multi(heat) =
    heat isa _TAHJointIonRFHeating ||
    (heat isa _TAHIonRFFeedback && haskey(heat.ray, :ion_populations))

_tah_ion_rf_receiver(phase::_TAHIonRFPhase) = phase
_tah_ion_rf_receiver(phase::_TAHIonRFLivePhase) = phase.receiver
_tah_ion_rf_phase_type(::Nothing, ::Type) = Nothing
_tah_ion_rf_phase_type(::_TAHIonRFHeating, ::Type{T}) where {T} = _TAHIonRFPhase{T}
_tah_ion_rf_phase_type(heat::_TAHIonRFFeedback, ::Type{T}) where {T} =
    _tah_ion_rf_multi(heat) ? _TAHMultiIonRFFeedbackPhase{T} : _TAHIonRFFeedbackPhase{T}
_tah_ion_rf_phase_type(::_TAHJointIonRFHeating, ::Type{T}) where {T} = _TAHJointIonRFPhase{T}
_tah_ion_rf_zero_partition() = ntuple(_ -> zero(_CompositeQ), Val(3))

function _tah_ion_rf_phase_arrays!(arrays, history)
    phase = _tah_ion_rf_receiver(history)
    push!(arrays, phase.opening_pending, phase.pending)
    phase.before === nothing || append!(arrays, phase.before)
    if history isa _TAHIonRFLivePhase
        push!(arrays, history.moments)
        history.node_power === nothing || push!(arrays, history.node_power)
    end
    return nothing
end

# The launch balance cannot detect heat moved between grid nodes. Compare
# each accepted receipt, including all receiver grids and kick velocities.
# Arrays of numbers can use isequal directly, but a receiver record can
# contain independent arrays with the same contents.
_tah_same_ion_receipt(a, b) = isequal(a, b)
function _tah_same_ion_receipt(
    a::T,
    b::T,
) where {T<:Union{_TAHIonRFPhaseState,_TAHJointIonRFPartition,_TAHIonRFWork}}
    return all(i -> _tah_same_ion_receipt(getfield(a, i), getfield(b, i)), 1:fieldcount(T))
end
function _tah_same_ion_receipt(a::Vector{T}, b::Vector{T}) where {T<:_TAHIonRFPhase}
    return length(a) == length(b) && all(i -> _tah_same_ion_receipt(a[i], b[i]), eachindex(a))
end

function _tah_ion_rf_zero_work()
    z = zero(_CompositeQ)
    return _TAHIonRFWork(z, z, (z, z, z))
end

function _tah_ion_rf_total(phase::_TAHIonRFPhase)
    a, b = phase.opening_work, phase.last_work
    return _TAHIonRFWork(a.ideal + b.ideal, a.stored + b.stored, map(+, a.momentum, b.momentum))
end

_tah_ion_rf_last_stored(::Nothing) = zero(_CompositeQ)
_tah_ion_rf_last_stored(phase::_TAHIonRFPhase) = phase.last_work.stored
_tah_ion_rf_last_stored(phase::_TAHIonRFLivePhase) = _tah_ion_rf_last_stored(phase.receiver)
_tah_ion_rf_stored(::Nothing) = zero(_CompositeQ)
_tah_ion_rf_stored(phase::_TAHIonRFPhase) = phase.opening_work.stored + phase.last_work.stored
_tah_ion_rf_stored(phase::_TAHIonRFLivePhase) = _tah_ion_rf_stored(phase.receiver)

_tah_ion_rf_initial(mesh, ::Nothing) = nothing
_tah_ion_rf_initial(mesh, ::_TAHIonRFHeating) = _tah_ion_rf_empty_receiver(mesh)

function _tah_ion_rf_empty_receiver(mesh::ToroidalAnnulusGrid{T}) where {T}
    pending = zeros(_CompositeQ, mesh.n)
    work = _tah_ion_rf_zero_work()
    return _TAHIonRFPhase{T}(
        zero(_CompositeQ),
        zero(T),
        copy(pending),
        pending,
        nothing,
        work,
        work,
    )
end

function _tah_ion_rf_initial(mesh, heat::_TAHIonRFFeedback)
    shares = _tah_ion_rf_zero_partition()
    receiver = _tah_ion_rf_empty_receiver(mesh)
    if _tah_ion_rf_multi(heat)
        z = zero(_CompositeQ)
        return _TAHMultiIonRFFeedbackPhase(
            receiver,
            _tah_multi_ion_rf_moment_storage(heat, 0),
            nothing,
            shares,
            shares,
            shares,
            z,
            z,
            z,
        )
    end
    return _TAHIonRFFeedbackPhase(
        receiver,
        NTuple{3,_CompositeQ}[],
        nothing,
        shares,
        shares,
        shares,
    )
end

function _tah_ion_rf_config(heat::_TAHIonRFHeating)
    envelope = heat.envelope
    return (;
        policy = :raycon_cell_ion_thermal_endpoint_v1,
        heat.geometry,
        heat.population,
        heat.ray_species,
        heat.charge,
        heat.mass,
        heat.node_power,
        heat.launch_power,
        heat.annulus_power,
        heat.outside_power,
        heat.calibration,
        envelope = envelope === nothing ? nothing :
                   (times = envelope.times, gains = envelope.gains),
        heat.exposure_limit,
    )
end

function _tah_ion_rf_config(heat::_TAHIonRFFeedback)
    envelope = heat.envelope
    policy =
        _tah_ion_rf_multi(heat) ? :raycon_quasineutral_multi_ion_feedback_v1 :
        :raycon_quasineutral_ion_thermal_feedback_v1
    return (;
        policy,
        heat.geometry,
        heat.population,
        heat.ray_species,
        heat.charge,
        heat.mass,
        heat.launch_power,
        heat.calibration,
        envelope = envelope === nothing ? nothing :
                   (times = envelope.times, gains = envelope.gains),
        heat.exposure_limit,
        heat.ray,
        heat.projection,
    )
end

function _tah_ion_rf_bind(mesh::ToroidalAnnulusGrid{T}, heat, species) where {T}
    heat === nothing && return nothing
    heat isa _TAHIonRFSource{T} &&
        isequal(heat.geometry, _tah_rf_geometry(mesh, _tah_rf_deposition(heat))) ||
        throw(ArgumentError("annular ion RF requires its original geometry and precision"))
    _tah_ion_rf_bind_targets(heat, species)
    all(q -> _sce_q_finite(q) && q > 0, (heat.launch_power, heat.calibration)) ||
        throw(ArgumentError("invalid annular ion RF launch power or calibration"))
    _tah_rf_bind_envelope(heat.envelope)
    limit = heat.exposure_limit
    limit === nothing ||
        (_sce_q_finite(limit) && limit >= 0) ||
        throw(ArgumentError("invalid annular ion RF launch capacity"))
    _tah_ion_rf_bind_power(mesh, heat, species)
    return deepcopy(heat)
end

function _tah_ion_rf_bind_targets(heat, species)
    1 <= heat.population <= length(species) && heat.ray_species > 0 ||
        throw(ArgumentError("annular ion RF requires a selected population"))
    population = species[heat.population]
    isfinite(heat.charge) &&
        isfinite(heat.mass) &&
        heat.charge > 0 &&
        heat.mass > 0 &&
        isequal((population.q, population.m), (heat.charge, heat.mass)) ||
        throw(ArgumentError("annular ion RF receiver charge and mass differ from the ray species"))
    return nothing
end

function _tah_ion_rf_power_map_valid(mesh, power, mapped)
    size(power) == (mesh.n[1], mesh.n[2]) &&
        all(q -> _sce_q_finite(q) && q >= 0, power) &&
        mesh.n[3] * sum(power) == mapped
end

function _tah_ion_rf_bind_power(mesh, heat::_TAHIonRFHeating, species)
    all(q -> _sce_q_finite(q) && q >= 0, (heat.annulus_power, heat.outside_power)) &&
        heat.annulus_power + heat.outside_power <= heat.launch_power &&
        _tah_ion_rf_power_map_valid(mesh, heat.node_power, heat.annulus_power) ||
        throw(ArgumentError("invalid annular ion RF power partition"))
    return nothing
end

function _tah_ion_rf_group!(groups, population, mesh, available)
    indices = LinearIndices(available)
    for i in eachindex(population.weight)
        iszero(population.weight[i]) && continue
        logical = ntuple(d -> population.x[d][i], Val(3))
        # Boundary markers retain the material law's release velocity.
        0 < logical[1] < mesh.L[1] || continue
        node = ntuple(Val(3)) do d
            _tah_material_cic_axis(mesh.op.coordinates[d], logical[d], mesh.L[d], d != 1, Val(:nearest))
        end
        I = CartesianIndex(node)
        if available[I] > 0
            slots = get!(Vector{Int}, groups, indices[I])
            push!(slots, i)
        end
    end
    return nothing
end

# Round an ideal affine velocity a + b*sqrt(factor) exactly once.
_tah_ion_rf_velocity(::Type{T}, a, b, factor) where {T} =
    _tah_thermal_round(T, a, b * factor, factor)

function _tah_ion_rf_warm!(population::ParticleSet{3,T}, slots, bulk, factor) where {T}
    Q = _exact_rational
    for i in slots, d = 1:3
        v = Q(population.v[d][i])
        population.v[d][i] = _tah_ion_rf_velocity(T, bulk[d], v - bulk[d], factor)
    end
    return nothing
end

function _tah_ion_rf_cold!(population::ParticleSet{3,T}, slots, mass, work) where {T}
    Q = _exact_rational
    indices = sort(slots; by = i -> (-population.weight[i], i))
    groups = (Int[], Int[])
    weights = [zero(_CompositeQ), zero(_CompositeQ)]
    for i in indices
        side = weights[1] <= weights[2] ? 1 : 2
        push!(groups[side], i)
        weights[side] += mass * Q(population.weight[i])
    end
    total = sum(weights)
    reduced = prod(weights) / total
    factor = 2 * work / reduced
    for side = 1:2
        coefficient = (side == 1 ? weights[2] : -weights[1]) / total
        for i in groups[side]
            v = Q(population.v[3][i])
            population.v[3][i] = _tah_ion_rf_velocity(T, v, coefficient, factor)
        end
    end
    return nothing
end

function _tah_ion_rf_deposit!(population, slots, work, mass, before)
    Q = _exact_rational
    represented_mass = zero(_CompositeQ)
    momentum = ntuple(_ -> zero(_CompositeQ), Val(3))
    kinetic = zero(_CompositeQ)
    for i in slots
        m = mass * Q(population.weight[i])
        v = ntuple(d -> Q(before[d][i]), Val(3))
        represented_mass += m
        momentum = map((p, u) -> p + m * u, momentum, v)
        kinetic += m * sum(abs2, v) / 2
    end
    bulk = map(p -> p / represented_mass, momentum)
    thermal = kinetic - sum(abs2, momentum) / (2 * represented_mass)
    if iszero(thermal)
        _tah_ion_rf_cold!(population, slots, mass, work)
    else
        _tah_ion_rf_warm!(population, slots, bulk, 1 + work / thermal)
    end
    stored = zero(_CompositeQ)
    impulse = ntuple(_ -> zero(_CompositeQ), Val(3))
    for i in slots
        m = mass * Q(population.weight[i])
        a = ntuple(d -> Q(before[d][i]), Val(3))
        b = ntuple(d -> Q(population.v[d][i]), Val(3))
        impulse = map((p, old, new) -> p + m * (new - old), impulse, a, b)
        stored += m * (sum(abs2, b) - sum(abs2, a)) / 2
    end
    if stored <= 0
        for i in slots, d = 1:3
            population.v[d][i] = before[d][i]
        end
        return _tah_ion_rf_zero_work()
    end
    return _TAHIonRFWork(work, stored, impulse)
end

function _tah_ion_rf_apply!(population, mesh, node_power, pending, exposure)
    available = copy(pending)
    if !iszero(exposure)
        for I in CartesianIndices(available)
            available[I] += exposure * node_power[I[1], I[2]]
        end
    end
    all(iszero, available) && return (available, nothing, _tah_ion_rf_zero_work())
    groups = Dict{Int,Vector{Int}}()
    _tah_ion_rf_group!(groups, population, mesh, available)
    any(slots -> length(slots) >= 2, values(groups)) ||
        return (available, nothing, _tah_ion_rf_zero_work())
    before = map(copy, population.v)
    mass = _exact_rational(population.m)
    work = _tah_ion_rf_zero_work()
    for (i, slots) in groups
        length(slots) >= 2 || continue
        site = _tah_ion_rf_deposit!(population, slots, available[i], mass, before)
        work = _TAHIonRFWork(
            work.ideal + site.ideal,
            work.stored + site.stored,
            map(+, work.momentum, site.momentum),
        )
        iszero(site.ideal) || (available[i] = zero(_CompositeQ))
    end
    return (available, iszero(work.ideal) ? nothing : before, work)
end

function _tah_ion_rf_step!(st, stage, time, h)
    heat = st.ion_rf_heating
    heat === nothing && return nothing
    history = st.ion_rf_phase
    heat isa _TAHJointIonRFHeating &&
        return _tah_joint_ion_rf_step!(st, stage, time, h, heat, history)
    old = _tah_ion_rf_receiver(history)
    elapsed = old.elapsed + _exact_rational(h)
    exposure = _tah_rf_interval_exposure(heat, time, h, elapsed, st.time)
    exposure >= 0 || throw(ArgumentError("annular ion RF exposure cannot decrease"))
    if heat isa _TAHIonRFFeedback
        return _tah_ion_rf_step_feedback!(st, stage, heat, history, old, elapsed, exposure)
    end
    return _tah_ion_rf_receive!(
        st.mesh,
        stage.species[heat.population],
        old,
        elapsed,
        st.time,
        exposure,
        heat.node_power,
    )
end

function _tah_ion_rf_step_feedback!(
    st,
    stage,
    heat::_TAHIonRFFeedback,
    history::_TAHIonRFFeedbackPhase,
    old,
    elapsed,
    exposure,
)
    moments = iszero(exposure) ? NTuple{3,_CompositeQ}[] : _tah_ion_rf_sample_opening(st, heat)
    node_power, power = _tah_ion_rf_trace_feedback(st.mesh, heat, moments)
    receiver = _tah_ion_rf_receive!(
        st.mesh,
        stage.species[heat.population],
        old,
        elapsed,
        st.time,
        exposure,
        node_power,
    )
    ledger = map((previous, share) -> previous + exposure * share, history.total, power)
    return _TAHIonRFFeedbackPhase(receiver, moments, node_power, power, history.total, ledger)
end

function _tah_ion_rf_step_feedback!(
    st,
    stage,
    heat::_TAHIonRFFeedback,
    history::_TAHMultiIonRFFeedbackPhase,
    old,
    elapsed,
    exposure,
)
    moments =
        iszero(exposure) ? _tah_multi_ion_rf_moment_storage(heat, 0) :
        _tah_multi_ion_rf_sample_opening(st, heat)
    node_power, power, other = _tah_ion_rf_trace_feedback(st.mesh, heat, moments)
    receiver = _tah_ion_rf_receive!(
        st.mesh,
        stage.species[heat.population],
        old,
        elapsed,
        st.time,
        exposure,
        node_power,
    )
    ledger = map((previous, share) -> previous + exposure * share, history.total, power)
    return _TAHMultiIonRFFeedbackPhase(
        receiver,
        moments,
        node_power,
        power,
        history.total,
        ledger,
        other,
        history.total_other,
        history.total_other + exposure * other,
    )
end

function _tah_ion_rf_receive!(mesh, population, old, elapsed, opening, exposure, node_power)
    pending, before, work = _tah_ion_rf_apply!(population, mesh, node_power, old.pending, exposure)
    return _TAHIonRFPhase(
        elapsed,
        opening,
        old.pending,
        pending,
        before,
        _tah_ion_rf_total(old),
        work,
    )
end

function _tah_ion_rf_validate(st, history, time, count, h)
    heat = st.ion_rf_heating
    history isa _tah_ion_rf_phase_type(heat, typeof(time)) ||
        throw(ArgumentError("invalid annular ion RF phase type"))
    heat === nothing && return nothing
    heat isa _TAHJointIonRFHeating &&
        return _tah_joint_ion_rf_validate(st, heat, history, time, count, h)
    phase = _tah_ion_rf_receiver(history)
    elapsed = phase.elapsed
    _tah_ion_rf_validate_clock(elapsed, phase.opening, time, count, h)
    exposure = _tah_rf_delivered_exposure(heat, time, elapsed)
    increment = _tah_rf_interval_exposure(heat, time, h, elapsed, phase.opening)
    increment >= 0 || throw(ArgumentError("annular ion RF exposure cannot decrease"))
    opening_mapped, mapped = _tah_ion_rf_mapped(st.mesh, heat, history, exposure, increment)
    return _tah_ion_rf_validate_receiver(st, phase, heat.population, opening_mapped, mapped)
end

function _tah_ion_rf_validate_clock(elapsed, opening, time, count, h)
    _sce_q_finite(elapsed) || throw(ArgumentError("annular ion RF elapsed exposure must be finite"))
    valid_clock = if count == 0
        iszero(elapsed) && isequal(opening, zero(time))
    else
        time > 0 &&
            h > 0 &&
            isfinite(opening) &&
            0 <= opening < time &&
            isequal(opening + h, time) &&
            (count == 1 ? isequal(opening, zero(time)) : opening > 0) &&
            _tah_rf_elapsed_valid(elapsed, opening, time, count, h)
    end
    valid_clock ||
        throw(ArgumentError("annular ion RF delivery differs from the represented clock"))
    return nothing
end

function _tah_ion_rf_validate_receiver(st, phase, population, opening_mapped, mapped)
    for pending in (phase.opening_pending, phase.pending)
        size(pending) == st.mesh.n && all(q -> _sce_q_finite(q) && q >= 0, pending) ||
            throw(ArgumentError("invalid annular ion RF pending grid"))
    end
    for work in (phase.opening_work, phase.last_work)
        _sce_q_finite(work.ideal) &&
            work.ideal >= 0 &&
            _sce_q_finite(work.stored) &&
            work.stored >= 0 &&
            all(_sce_q_finite, work.momentum) &&
            iszero(work.ideal) == iszero(work.stored) &&
            (!iszero(work.ideal) || all(iszero, work.momentum)) ||
            throw(ArgumentError("invalid annular ion RF endpoint work"))
    end
    sum(phase.opening_pending) + phase.opening_work.ideal == opening_mapped &&
        sum(phase.pending) + _tah_ion_rf_total(phase).ideal == mapped || throw(
        ArgumentError("annular ion RF pending and released energy differ from mapped absorption"),
    )
    before = phase.before
    if iszero(phase.last_work.ideal)
        before === nothing || throw(ArgumentError("annular ion RF has an unused opening velocity"))
    else
        before !== nothing &&
            all(v -> length(v) == st._counts[population] && all(isfinite, v), before) ||
            throw(ArgumentError("annular ion RF opening velocity differs from its population"))
    end
    return nothing
end

function _tah_ion_rf_mapped(mesh, heat::_TAHIonRFHeating, phase, exposure, increment)
    return heat.annulus_power * (exposure - increment), heat.annulus_power * exposure
end

function _tah_ion_rf_mapped(mesh, heat::_TAHIonRFFeedback, history, exposure, increment)
    history isa _TAHIonRFLivePhase || throw(ArgumentError("annular ion feedback history missing"))
    power, opening, total = history.power, history.opening, history.total
    all(q -> _sce_q_finite(q) && q >= 0, (power..., opening..., total...)) &&
        sum(opening) == (exposure - increment) * heat.launch_power &&
        sum(total) == exposure * heat.launch_power &&
        map(-, total, opening) == map(q -> increment * q, power) ||
        throw(ArgumentError("annular ion feedback launch partition differs from exposure"))
    if iszero(increment)
        isempty(history.moments) && history.node_power === nothing && all(iszero, power) ||
            throw(ArgumentError("unexposed annular ion feedback has a trace receipt"))
    else
        _tah_ion_rf_check_samples(heat, history.moments)
        sum(power) == heat.launch_power &&
            history.node_power !== nothing &&
            _tah_ion_rf_power_map_valid(mesh, history.node_power, power[1]) ||
            throw(ArgumentError("annular ion feedback map differs from its calibrated ray power"))
    end
    if history isa _TAHMultiIonRFFeedbackPhase
        other, opening_other, total_other =
            history.other_power, history.opening_other, history.total_other
        all(_sce_q_finite, (other, opening_other, total_other)) &&
            0 <= other <= power[3] &&
            0 <= opening_other <= opening[3] &&
            0 <= total_other <= total[3] &&
            total_other - opening_other == increment * other ||
            throw(ArgumentError("multi-ion Raycon absorption differs from its full launch ledger"))
        !iszero(increment) ||
            size(history.moments) == (1 + 2length(heat.ray.ion_populations), 0) ||
            throw(ArgumentError("unexposed multi-ion Raycon feedback has different moment storage"))
    end
    return first(opening), first(total)
end

_tah_ion_rf_replay_power(mesh, heat::_TAHIonRFHeating, phase) = heat.node_power

function _tah_ion_rf_replay_power(mesh, heat::_TAHIonRFFeedback, history)
    history isa _TAHIonRFFeedbackPhase ||
        throw(ArgumentError("annular ion feedback replay needs its recorded moments"))
    return _tah_rf_replay_map(
        () -> _tah_ion_rf_trace_feedback(mesh, heat, history.moments),
        (history.node_power, history.power),
        "annular ion feedback launch or mapped power differs from trace replay",
        _tah_rf_deposition(heat),
    )
end

function _tah_ion_rf_replay_power(
    mesh,
    heat::_TAHIonRFFeedback,
    history::_TAHMultiIonRFFeedbackPhase,
)
    return _tah_rf_replay_map(
        () -> _tah_ion_rf_trace_feedback(mesh, heat, history.moments),
        (history.node_power, history.power, history.other_power),
        "multi-ion Raycon absorption or mapped power differs from trace replay",
        _tah_rf_deposition(heat),
    )
end

# A scheduled release must occur at a representable clock value. On a
# linear ramp the gain there satisfies g² = g₀² + 2 slope * exposure.
# Invert the exact trapezoid, keeping the whole interval of a flat prefix.
function _tah_ion_rf_release_times(::Type{T}, envelope, released) where {T}
    times, gains, prefix = envelope.times, envelope.gains, envelope.prefix
    i = searchsortedlast(prefix, released)
    if prefix[i] == released
        return times[searchsortedfirst(prefix, released)], times[i]
    end
    dose = released - prefix[i]
    slope = (gains[i+1] - gains[i]) / (times[i+1] - times[i])
    square = gains[i]^2 + 2 * slope * dose
    n, d = numerator(square), denominator(square)
    gain = isqrt(n * d) // d
    time = times[i] + 2 * dose / (gains[i] + gain)
    gain^2 == square && _exact_rational(_from_exact(T, time)) == time ||
        throw(ArgumentError("annular ion RF pending heat is off the scheduled clock"))
    return time, time
end

# With two preceding steps a partial balance identifies the first release.
# Both durations must be representable and sum to the known exact elapsed
# time. At a plateau test the largest admissible value of either duration.
# Increasing the larger duration in any valid pair subtracts an integer
# number of spacings from the smaller, preserving its representability.
function _tah_ion_rf_release_pair(::Type{T}, elapsed, low, high) where {T}
    Q = _exact_rational
    high = min(high, Q(prevfloat(_from_exact(T, elapsed))))
    low <= high || return false
    for limit in (high, elapsed - low)
        a = _from_exact(T, limit)
        if !isfinite(a) || Q(a) > limit
            a = prevfloat(a)
        end
        b = elapsed - Q(a)
        if a > 0 && b > 0 && (low <= Q(a) <= high || low <= b <= high)
            Q(_from_exact(T, b)) == b && return true
        end
    end
    return false
end

# If every interior boundary is required by a different balance, no
# additional steps can be hidden between releases. For unscheduled power
# these are the exact elapsed sums, even when the launch is now spent.
function _tah_ion_rf_release_clock(
    ::Type{T},
    ranges,
    elapsed,
    opening,
    scheduled;
    material = false,
) where {T}
    Q = _exact_rational
    times = sort!(collect(ranges))
    if !scheduled
        previous = zero(elapsed)
        clock = zero(T)
        for (stop, _) in push!(times, (elapsed, elapsed))
            h = _from_exact(T, stop - previous)
            isfinite(h) && Q(h) == stop - previous && clock + h > clock || return false
            material && !_tah_even_ticks(h) && return false
            clock += h
            previous = stop
        end
        return opening === nothing || clock == opening
    end

    # The schedule samples rounded times. Bound the duration between
    # consecutive clock ranges by the outer rounding midpoints. A tie
    # can round out of range, so check each represented endpoint.
    opening === nothing && return true
    lower = upper = quantum = zero(elapsed)
    early = late = zero(T)
    for (low, high) in push!(times, (Q(opening), Q(opening)))
        a, b = _from_exact(T, low), _from_exact(T, high)
        late < a || return false
        hmin = _from_exact(T, (Q(prevfloat(a)) + low) / 2 - Q(late))
        late + hmin < a && (hmin = nextfloat(hmin))
        hmax = _from_exact(T, high + Q(eps(b)) / 2 - Q(early))
        early + hmax > b && (hmax = prevfloat(hmax))
        # Projected clocks can both be even while the duration that
        # rounds between them requires an odd number of subnormal ticks.
        if material
            _tah_even_ticks(hmin) || (hmin = nextfloat(hmin))
            _tah_even_ticks(hmax) || (hmax = prevfloat(hmax))
        end
        hmin <= hmax || return false
        lower += Q(hmin)
        upper += Q(hmax)
        if hmin < hmax
            # Any increase over the minimum is a multiple of its spacing.
            spacing = Q(eps(hmin))
            material && (spacing = max(spacing, 2Q(nextfloat(zero(T)))))
            quantum = iszero(quantum) ? spacing : min(quantum, spacing)
        end
        early, late = a, b
    end
    return lower <= elapsed <= upper && (iszero(quantum) || isinteger((elapsed - lower) / quantum))
end

# Each step assigns a weighted marker to at most one site. Each site
# that took any of its dose needed at least two markers on that step.
_tah_ion_rf_pairs(population) = count(!iszero, population.weight) ÷ 2
_tah_ion_rf_site_limit(population, steps) = widemul(_tah_ion_rf_pairs(population), steps)

function _tah_ion_rf_check_sites(sites, limit)
    sites <= limit ||
        throw(ArgumentError("annular ion RF releases need more pairs of weighted markers"))
    return nothing
end

# For a prescribed map, sites with the same partial dose identify
# the same release boundary unless the gain had a flat interval.
# Distinct doses cannot spend the marker pairs from the same step.
function _tah_ion_rf_release_pairs(releases, sites, pairs, steps, heat, exposure, elapsed, opening)
    sites <= pairs && return nothing
    _tah_ion_rf_check_sites(sites, widemul(pairs, steps))
    terminal = sites
    prior = 0
    for ((low, high), count) in values(releases)
        low == high && _tah_ion_rf_check_sites(count, pairs)
        prior += cld(count, pairs)
        terminal -= count
    end
    # Zero balances require the final delivered exposure. It can
    # repeat after depletion or during a plateau. Otherwise all those
    # sites had to release at the very last boundary.
    if terminal > pairs
        unique_end = if heat.envelope === nothing
            exposure == elapsed
        else
            opening !== nothing &&
                _tah_rf_delivered_exposure(heat, prevfloat(opening), elapsed) < exposure
        end
        unique_end && _tah_ion_rf_check_sites(terminal, pairs)
    end
    # At least one interval follows every partial release, including
    # when no site released its final dose.
    return _tah_ion_rf_check_sites(prior, steps - max(1, cld(terminal, pairs)))
end

# A release can only remove energy from a site. Each toroidal sector
# receives the same dose at a given (r, theta), even when retracing changes
# the map. Its largest remaining balance therefore bounds the common dose
# from below. For a prescribed map we know the dose at each site exactly.
function _tah_ion_rf_pending_bounds(
    pending,
    heat::_TAHIonRFHeating{T},
    exposure,
    steps,
    elapsed,
    opening = nothing;
    material = false,
    pairs = typemax(Int),
) where {T}
    # A kick empties a site or leaves the entire dose. A strict partial
    # balance must start after one of the earlier step boundaries. For
    # a fixed map the exposure at that boundary is common to all sites.
    releases = Dict{_CompositeQ,Tuple{NTuple{2,_CompositeQ},Int}}()
    track = steps - 1 <= length(pending) || pairs < length(pending)
    limit = _step_time_denominator(T)
    sites = 0
    for I in CartesianIndices(heat.node_power)
        balances = view(pending, I, :)
        power = heat.node_power[I]
        if all(iszero, balances)
            !iszero(exposure) && !iszero(power) && (sites += length(balances))
            continue
        end
        supply = exposure * power
        for waiting in balances
            waiting == supply && continue
            waiting <= supply ||
                throw(ArgumentError("annular ion RF pending heat exceeds the site's supply"))
            sites += 1
            iszero(waiting) && continue
            released = exposure - waiting / power
            # A positive balance after release rules out an already
            # depleted launch, even if the final exposure hit its cap.
            if heat.envelope === nothing
                _step_time_on_grid(released, limit) ||
                    throw(ArgumentError("annular ion RF pending heat is off the timestep grid"))
            end
            if track
                previous = get(releases, released, nothing)
                if previous !== nothing
                    releases[released] = (first(previous), last(previous) + 1)
                    continue
                end
                length(releases) < steps - 1 ||
                    throw(ArgumentError("annular ion RF pending heat needs more release intervals"))
            end
            low, high =
                heat.envelope === nothing ? (released, released) :
                _tah_ion_rf_release_times(T, heat.envelope, released)
            if material
                # Both elapsed sums and scheduled clock values lie on
                # the grid of two half steps. A zero-gain plateau may
                # still contain a valid release between odd endpoints.
                _step_time_on_grid(low, limit >> 1) || (low += 1 // limit)
                _step_time_on_grid(high, limit >> 1) || (high -= 1 // limit)
                low <= high || throw(
                    ArgumentError("annular ion RF release differs from the material half steps"),
                )
            end
            track && (releases[released] = ((low, high), 1))
            if steps == 2
                _tah_ion_rf_release_pair(T, elapsed, low, high) ||
                    throw(ArgumentError("annular ion RF pending heat cannot fit two durations"))
            end
        end
    end
    _tah_ion_rf_release_pairs(releases, sites, pairs, steps, heat, exposure, elapsed, opening)
    if steps > 2 && length(releases) == steps - 1
        times = (first(group) for group in values(releases))
        _tah_ion_rf_release_clock(
            T,
            times,
            elapsed,
            opening,
            heat.envelope !== nothing;
            material,
        ) || throw(ArgumentError("annular ion RF releases cannot fit the saved clock"))
    end
    return nothing
end

function _tah_ion_rf_pending_bounds(
    pending,
    mapped,
    steps = typemax(Int);
    site_limit = typemax(Int),
)
    sectors = size(pending, 3)
    rings = eachslice(pending; dims = (1, 2))
    sites = 0
    if steps > sectors && site_limit >= length(pending)
        required = sum(maximum, rings)
        extra = 0
    else
        required = zero(mapped)
        extra = typemax(Int)
        balances = steps <= sectors ? Set{_CompositeQ}() : nothing
        for ring in rings
            peak = maximum(ring)
            required += peak
            # Every sector below the peak must have released heat.
            at_peak = count(==(peak), ring)
            sites += sectors - at_peak
            if balances !== nothing
                # A live map changes between steps. Within one ring the
                # positive balances are suffix sums of the same doses.
                empty!(balances)
                for waiting in ring
                    iszero(waiting) || push!(balances, waiting)
                end
                length(balances) <= steps ||
                    throw(ArgumentError("annular ion RF pending heat needs more release intervals"))
                # With every positive suffix accounted for, the largest
                # balance already equals the full dose for this ring.
                length(balances) == steps && continue
            end
            extra = min(extra, at_peak)
        end
    end
    minimum_mapped = sectors * required
    minimum_mapped <= mapped ||
        throw(ArgumentError("annular ion RF pending heat exceeds the toroidal sector supply"))
    # If the total dose exceeds this lower bound, at least one ring
    # released heat at every sector, including those at its peak.
    if minimum_mapped < mapped
        extra != typemax(Int) ||
            throw(ArgumentError("annular ion RF pending heat needs more release intervals"))
        sites += extra
    end
    return _tah_ion_rf_check_sites(sites, site_limit)
end

function _tah_ion_rf_replay(st, history, time, count, h, species)
    heat = st.ion_rf_heating
    heat === nothing && return nothing
    heat isa _TAHJointIonRFHeating &&
        return _tah_joint_ion_rf_replay(st, heat, history, time, count, h, species)
    if heat isa _TAHIonRFFeedback && _tah_ion_rf_multi(heat)
        ray = heat.ray
        _tah_multi_ion_rf_bind_populations(
            typeof(time),
            heat,
            PlasmaUnits(ray.units...),
            _tah_rf_ray_problem(ray.problem),
            species,
        )
    end
    phase = _tah_ion_rf_receiver(history)
    exposure = _tah_rf_interval_exposure(heat, time, h, phase.elapsed, phase.opening)
    steps = max(0, count - 1)
    population = species[heat.population]
    if heat isa _TAHIonRFHeating
        elapsed = phase.elapsed - _exact_rational(h)
        prior = _tah_rf_delivered_exposure(heat, phase.opening, elapsed)
        _tah_ion_rf_pending_bounds(
            phase.opening_pending,
            heat,
            prior,
            steps,
            elapsed,
            phase.opening;
            material = st.material !== nothing,
            pairs = _tah_ion_rf_pairs(population),
        )
    else
        site_limit = _tah_ion_rf_site_limit(population, steps)
        _tah_ion_rf_pending_bounds(phase.opening_pending, history.opening[1], steps; site_limit)
    end
    node_power = _tah_ion_rf_replay_power(st.mesh, heat, history)
    return _tah_ion_rf_replay_receiver(st.mesh, population, phase, exposure, node_power, steps)
end

# Earlier releases have no saved velocities. If g divides every marker
# weight and δ is the velocity spacing at zero, each marker contributes
# integer multiples of m*g*δ to the impulse and m*g*δ²/2 to kinetic work.
# Since n² and n have the same parity, the total kinetic count must also
# have the parity of the sum of all three impulse counts.
function _tah_ion_rf_opening_work(population::ParticleSet{3,T}, work, steps) where {T}
    iszero(work.ideal) && return nothing
    common = zero(_CompositeQ)
    markers = 0
    for weight in population.weight
        iszero(weight) && continue
        markers += 1
        common = gcd(common, _exact_rational(weight))
    end
    markers >= 2 || throw(ArgumentError("annular ion RF release requires two weighted markers"))
    scale = _step_time_denominator(T)
    mass = _exact_rational(population.m)
    unit = mass * common / scale
    impulse = map(p -> p / unit, work.momentum)
    kinetic = 2 * work.stored * scale / unit
    all(isinteger, impulse) && isinteger(kinetic) && iseven(numerator(kinetic - sum(impulse))) ||
        throw(ArgumentError("annular ion RF work differs from the marker velocity grid"))
    # In each thermal kick, ideal momentum is unchanged and the
    # mass-weighted squared velocity change is at most twice the dose.
    # Nearest rounding errs by no more than that change. Cauchy-Schwarz
    # then bounds the squared impulse by twice the ideal work times
    # the total mass participating over all steps. The common weight
    # gives a cheap sufficient check before summing the exact weights.
    square = sum(abs2, work.momentum)
    budget = 2 * work.ideal * steps * mass
    square <= budget * common * markers ||
        square <= budget * sum(_exact_rational, population.weight) ||
        throw(ArgumentError("annular ion RF momentum exceeds the available thermal work"))
    return nothing
end

function _tah_ion_rf_replay_receiver(
    mesh::ToroidalAnnulusGrid{T},
    population,
    phase,
    exposure,
    node_power,
    steps = typemax(Int),
) where {T}
    _tah_ion_rf_opening_work(population, phase.opening_work, steps)
    replica = only(_tah_clone_species([population], T))
    phase.before === nothing || foreach(copyto!, replica.v, phase.before)
    pending, before, work =
        _tah_ion_rf_apply!(replica, mesh, node_power, phase.opening_pending, exposure)
    pending == phase.pending &&
        isequal(before, phase.before) &&
        work.ideal == phase.last_work.ideal &&
        work.stored == phase.last_work.stored &&
        work.momentum == phase.last_work.momentum &&
        isequal(replica.v, population.v) ||
        throw(ArgumentError("annular ion RF endpoint velocities or work differ from replay"))
    return nothing
end

include("toroidal_annulus_joint_ion_rf.jl")
