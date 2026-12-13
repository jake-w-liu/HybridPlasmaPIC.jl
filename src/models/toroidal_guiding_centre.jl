const _TGCQ = Rational{BigInt}
include("toroidal_guiding_centre_turns.jl")

const _TGCEvent = @NamedTuple{population::Int, marker::Int, id::UInt64, turn::_TGCTurn}
const _TGCReport = @NamedTuple{
    energy::_TGCQ,
    energy_change::_TGCQ,
    max_marker_energy_error::_TGCQ,
    max_canonical_residual::_TGCQ,
}

struct _TGCOpening{T}
    coordinates::Vector{NTuple{3,Vector{T}}}
    histories::Vector{Vector{_TGCBounces}}
    elapsed::_TGCQ

    function _TGCOpening(
        coordinates::Vector{NTuple{3,Vector{T}}},
        histories::Vector{Vector{_TGCBounces}},
        elapsed::_TGCQ,
    ) where {T}
        return new{T}(coordinates, histories, elapsed)
    end
end

"""
    ToroidalGuidingCentre(species; R0, a, Z0=0, toroidal_field, poloidal_strength,
                          energy_rtol=nothing)

Advance nonrelativistic gyrocentres in a prescribed, static axisymmetric
tokamak with circular flux surfaces. Position arrays store
`(R-R0, Z-Z0, toroidal_turn)`, with turns in `[0,1)`. The circular wall
rejects an outbound numerical flight. Particles have a fixed magnetic
moment and exact carried axial canonical momentum.

`toroidal_field` is the signed toroidal field at the magnetic axis.
`poloidal_strength` is the signed coefficient κ of the flux
`ψ = κ*((R-R0)^2+(Z-Z0)^2)/2`. Both must be nonzero.
The state owns detached populations and accepts fixed or variable positive
steps in its native precision. An optional `energy_rtol` bounds each
represented marker energy change from initialization.
"""
mutable struct ToroidalGuidingCentre{T,C} <: AbstractIntegrator
    const configuration::C
    populations::Vector{GyrocentreSet{T}}
    momentum::Vector{Vector{_TGCQ}}
    initial_energy::Vector{Vector{_TGCQ}}
    histories::Vector{Vector{_TGCBounces}}
    events::Vector{_TGCEvent}
    report::_TGCReport
    opening::Union{Nothing,_TGCOpening{T}}
    elapsed::_TGCQ
    time::T
    last_dt::T
    step::Int
    const _busy::Threads.Atomic{Bool}

    function ToroidalGuidingCentre(
        configuration::C,
        populations::Vector{GyrocentreSet{T}},
        momentum::Vector{Vector{_TGCQ}},
        initial_energy::Vector{Vector{_TGCQ}},
        histories::Vector{Vector{_TGCBounces}},
        events::Vector{_TGCEvent},
        report::_TGCReport,
        opening::Union{Nothing,_TGCOpening{T}},
        elapsed::_TGCQ,
        time::T,
        last_dt::T,
        step::Int,
        _busy::Threads.Atomic{Bool},
    ) where {T,C}
        return new{T,C}(
            configuration,
            populations,
            momentum,
            initial_energy,
            histories,
            events,
            report,
            opening,
            elapsed,
            time,
            last_dt,
            step,
            _busy,
        )
    end
end

function _tgc_inside(cfg, x, z)
    x^2 + z^2 < cfg.a^2 ||
        throw(ArgumentError("tokamak guiding-centre coordinate is on or outside the circular wall"))
    return nothing
end

function _tgc_geometry(cfg, ::Type{T}, x, z) where {T}
    _tgc_inside(cfg, x, z)
    R = cfg.R0 + x
    κ, I = cfg.poloidal_strength, cfg.toroidal_current
    minor_squared = x^2 + z^2
    norm_squared = I^2 + κ^2 * minor_squared
    norm = _scaled_positive_rational_root(T, norm_squared, RoundNearest)
    field = (-κ * z / R, I / R, κ * x / R)
    B = norm / R
    direction = map(v -> v / B, field)
    ψ = κ * minor_squared / 2
    return (; R, κ, I, norm, norm_squared, field, B, direction, ψ)
end

function _tgc_curl_gradient(data, x, z)
    R, κ, s, B = data.R, data.κ, data.norm, data.B
    ratio_R, ratio_Z = κ^2 * x / data.norm_squared, κ^2 * z / data.norm_squared
    b = data.direction
    # The (R,phi,Z) orthonormal frame rotates with phi.
    dR = (0, 0, κ / s)
    dZ = (-κ / s, 0, 0)
    br = map((v, w) -> v - w * ratio_R, dR, b)
    bz = map((v, w) -> v - w * ratio_Z, dZ, b)
    curl = (-bz[2], bz[1] - br[3], br[2] + b[2] / R)
    gradient = (B * (ratio_R - inv(R)), zero(B), B * ratio_Z)
    return curl, gradient
end

function _tgc_guard_momentum(cfg, momentum, charge)
    p = momentum / charge
    excursion = max(abs(p), abs(p - cfg.poloidal_strength * cfg.a^2 / 2))
    geometry = 1 + cfg.R0 / (cfg.R0 - cfg.a)
    excursion * abs(cfg.poloidal_strength) * geometry < cfg.toroidal_current^2 / 2 || throw(
        ArgumentError("tokamak guiding-centre B* parallel lacks a positive whole-domain margin"),
    )
    return nothing
end

function _tgc_parallel(data, momentum, q, m)
    return (momentum - q * data.ψ) * data.norm / (m * data.R * data.I)
end

function _tgc_rate(cfg, ::Type{T}, x, z, momentum, q, m, mu) where {T}
    field = _tgc_geometry(cfg, T, _exact_rational(x), _exact_rational(z))
    curl, gradient = _tgc_curl_gradient(field, _exact_rational(x), _exact_rational(z))
    v = _tgc_parallel(field, momentum, q, m)
    correction = -(momentum / q - field.ψ) * field.κ * (1 + cfg.R0 / field.R) / field.norm_squared
    parallel = field.B * (1 + correction)
    parallel > field.B / 2 ||
        throw(ArgumentError("tokamak guiding-centre encountered a singular B* parallel"))
    star = map((b, c) -> b + m * v * c / q, field.field, curl)
    drift = _sg_vector_cross(field.direction, gradient)
    spatial = map((b, c) -> (v * b + mu * c / q) / parallel, star, drift)
    rate = (spatial[1], spatial[3], spatial[2] / (cfg.turn * field.R))
    return map(
        value -> _tah_round(T, value, "tokamak guiding-centre rate"; preserve_nonzero = true),
        rate,
    )
end

function _tgc_endpoint(cfg, ::Type{T}, point, momentum, q, m, mu) where {T}
    x, z = _exact_rational(point[1]), _exact_rational(point[2])
    data = _tgc_geometry(cfg, T, x, z)
    v = _tah_round(
        T,
        _tgc_parallel(data, momentum, q, m),
        "tokamak parallel speed";
        preserve_nonzero = true,
    )
    exact = _exact_rational(v)
    energy = m * exact^2 / 2 + mu * data.B
    residual = q * data.ψ + m * exact * data.R * data.I / data.norm - momentum
    return (; v, energy, residual)
end

function _tgc_flight(cfg, point::NTuple{3,T}, h, momentum, q, m, mu) where {T}
    Q = _exact_rational
    x, z, turn = point
    kick(y, k, fraction) =
        _tah_round(T, Q(y) + h * Q(k) / fraction, "tokamak guiding-centre coordinate")
    rate(a, b) = _tgc_rate(cfg, T, a, b, momentum, q, m, mu)
    first = rate(x, z)
    second = rate(kick(x, first[1], 2), kick(z, first[2], 2))
    third = rate(kick(x, second[1], 2), kick(z, second[2], 2))
    fourth = rate(kick(x, third[1], 1), kick(z, third[2], 1))
    increment(a, b, c, d) = h * (Q(a) + 2Q(b) + 2Q(c) + Q(d)) / 6
    changes = map(increment, first, second, third, fourth)
    close_x = _tah_round(T, Q(x) + changes[1], "tokamak guiding-centre radius")
    close_z = _tah_round(T, Q(z) + changes[2], "tokamak guiding-centre height")
    close_turn = _periodic_represented_lift(Q(turn) + changes[3], one(T)).wrapped
    final = rate(close_x, close_z)
    # The convex hull of the Hermite controls encloses the entire dense
    # numerical path and also defines the path used in the turn audit.
    controls = (
        (Q(x), Q(z)),
        (Q(x) + h * Q(first[1]) / 3, Q(z) + h * Q(first[2]) / 3),
        (Q(close_x) - h * Q(final[1]) / 3, Q(close_z) - h * Q(final[2]) / 3),
        (Q(close_x), Q(close_z)),
    )
    for control in controls
        _tgc_inside(cfg, control...)
    end
    point = (close_x, close_z, close_turn)
    endpoint = _tgc_endpoint(cfg, T, point, momentum, q, m, mu)
    turns = _tgc_turn_polynomial(controls, momentum, q * cfg.poloidal_strength)
    return (; point, endpoint, turns)
end

function _tgc_check_particles(populations)
    arrays = Any[]
    for ps in populations
        _sg_population(ps)
        all(x -> 0 <= x < 1, ps.X[3]) ||
            throw(ArgumentError("tokamak guiding-centre turns must be in [0,1)"))
        append!(arrays, _sg_arrays(ps))
    end
    _yee_check_independent_arrays(arrays)
    return nothing
end

function _tgc_report(cfg, populations::Vector{GyrocentreSet{T}}, momentum, references) where {T}
    Q = _exact_rational
    energy = energy_change = drift = defect = zero(_TGCQ)
    for (k, ps) in enumerate(populations)
        q, m = Q(ps.q), Q(ps.m)
        for i in eachindex(ps.weight)
            x = ntuple(d -> ps.X[d][i], 3)
            state = _tgc_endpoint(cfg, T, x, momentum[k][i], q, m, Q(ps.mu[i]))
            isequal(ps.vpar[i], state.v) ||
                throw(ArgumentError("tokamak stored parallel speed differs from carried momentum"))
            difference = state.energy - references[k][i]
            energy += Q(ps.weight[i]) * state.energy
            energy_change += Q(ps.weight[i]) * difference
            drift = max(drift, abs(difference))
            defect = max(defect, abs(state.residual))
            budget = cfg.energy_rtol
            (budget === nothing || abs(difference) <= budget * references[k][i]) ||
                throw(ArgumentError("tokamak guiding-centre exceeded its marker energy budget"))
        end
    end
    return _TGCReport((energy, energy_change, drift, defect))
end

function _tgc_initialize(cfg, populations::Vector{GyrocentreSet{T}}) where {T}
    Q = _exact_rational
    momentum, references = Vector{_TGCQ}[], Vector{_TGCQ}[]
    for ps in populations
        q, m = Q(ps.q), Q(ps.m)
        canonical, energies = _TGCQ[], _TGCQ[]
        sizehint!(canonical, length(ps.weight))
        sizehint!(energies, length(ps.weight))
        for i in eachindex(ps.weight)
            x, z = Q(ps.X[1][i]), Q(ps.X[2][i])
            field = _tgc_geometry(cfg, T, x, z)
            p = q * field.ψ + m * Q(ps.vpar[i]) * field.R * field.I / field.norm
            _tgc_guard_momentum(cfg, p, q)
            phase = _tgc_endpoint(cfg, T, ntuple(d -> ps.X[d][i], 3), p, q, m, Q(ps.mu[i]))
            ps.vpar[i] = phase.v
            push!(canonical, p)
            push!(energies, phase.energy)
        end
        push!(momentum, canonical)
        push!(references, energies)
    end
    return momentum, references, _tgc_report(cfg, populations, momentum, references)
end

function ToroidalGuidingCentre(
    species::AbstractVector;
    R0,
    a,
    Z0 = 0,
    toroidal_field,
    poloidal_strength,
    energy_rtol = nothing,
)
    Base.require_one_based_indexing(species)
    !isempty(species) && first(species) isa GyrocentreSet ||
        throw(ArgumentError("tokamak guiding-centre requires ordered gyrocentre populations"))
    T = eltype(first(species))
    all(ps -> ps isa GyrocentreSet{T}, species) ||
        throw(ArgumentError("tokamak guiding-centre populations must share their native precision"))
    _mixed_mode(T)
    _tgc_check_particles(species)
    Q = _exact_rational
    major = Q(_tah_initial_scalar("tokamak major radius", R0, T; positive = true))
    minor = Q(_tah_initial_scalar("tokamak wall minor radius", a, T; positive = true))
    vertical = Q(_tah_initial_scalar("tokamak axis height", Z0, T))
    toroidal = Q(_tah_initial_scalar("tokamak toroidal field", toroidal_field, T))
    poloidal = Q(_tah_initial_scalar("tokamak poloidal strength", poloidal_strength, T))
    major > minor && !iszero(toroidal) && !iszero(poloidal) || throw(
        ArgumentError("tokamak requires positive major clearance and nonzero equilibrium fields"),
    )
    tolerance =
        energy_rtol === nothing ? nothing :
        Q(
            _tah_initial_scalar(
                "tokamak relative marker energy budget",
                energy_rtol,
                T;
                positive = true,
            ),
        )
    cfg = (
        R0 = major,
        a = minor,
        Z0 = vertical,
        toroidal_current = major * toroidal,
        poloidal_strength = poloidal,
        turn = Q(T(2pi)),
        energy_rtol = tolerance,
        policy = :circular_axisymmetric_canonical_poloidal_rk4_v1,
        orbit = :convex_cubic_turn_brackets_v1,
    )
    populations = deepcopy(GyrocentreSet{T}[ps for ps in species])
    momentum, references, report = _tgc_initialize(cfg, populations)
    histories = [fill(_tgc_empty_bounces(), length(ps.weight)) for ps in populations]
    return ToroidalGuidingCentre(
        cfg,
        populations,
        momentum,
        references,
        histories,
        _TGCEvent[],
        report,
        nothing,
        zero(_TGCQ),
        zero(T),
        zero(T),
        0,
        Threads.Atomic{Bool}(false),
    )
end

ToroidalGuidingCentre(species::GyrocentreSet; kwargs...) =
    ToroidalGuidingCentre([species]; kwargs...)

function _tgc_operation(f, st::ToroidalGuidingCentre{T}) where {T}
    Threads.atomic_cas!(st._busy, false, true) == false ||
        throw(ArgumentError("tokamak guiding-centre already has an active operation"))
    try
        _mixed_mode(T)
        return f()
    finally
        Threads.atomic_xchg!(st._busy, false)
    end
end

function init!(st::ToroidalGuidingCentre{T}) where {T}
    return _tgc_operation(st) do
        populations = deepcopy(st.populations)
        _tgc_check_particles(populations)
        momentum, references, report = _tgc_initialize(st.configuration, populations)
        histories = [fill(_tgc_empty_bounces(), length(ps.weight)) for ps in populations]
        events = _TGCEvent[]
        st.populations, st.momentum, st.initial_energy = populations, momentum, references
        st.histories, st.events, st.report, st.opening = histories, events, report, nothing
        st.elapsed, st.time, st.last_dt, st.step = zero(_TGCQ), zero(T), zero(T), 0
        st
    end
end

function _tgc_advance(
    cfg,
    populations::Vector{GyrocentreSet{T}},
    momentum,
    initial,
    histories::Vector{Vector{_TGCBounces}},
    start,
    h,
) where {T}
    Q = _exact_rational
    state, next_histories, events = GyrocentreSet{T}[], Vector{_TGCBounces}[], _TGCEvent[]
    side = cfg.toroidal_current > 0 ? 1 : -1
    stop = start + h
    energy = energy_change = drift = defect = zero(_TGCQ)
    for (k, ps) in enumerate(populations)
        q, m = Q(ps.q), Q(ps.m)
        count = length(ps.weight)
        X, V = ntuple(_ -> Vector{T}(undef, count), 3), Vector{T}(undef, count)
        updated = copy(histories[k])
        for i = 1:count
            point = ntuple(d -> ps.X[d][i], 3)
            flight = _tgc_flight(cfg, point, h, momentum[k][i], q, m, Q(ps.mu[i]))
            endpoint = flight.endpoint
            for d = 1:3
                X[d][i] = flight.point[d]
            end
            V[i] = endpoint.v
            turns = _tgc_turns(flight.turns, start, stop, precision(T), side)
            (!iszero(ps.mu[i]) || isempty(turns)) || throw(
                ArgumentError("tokamak zero-moment marker cannot reverse its parallel velocity"),
            )
            for turn in turns
                updated[i] = _tgc_record_bounce(updated[i], turn)
                push!(events, (population = k, marker = i, id = ps.id[i], turn = turn))
            end
            difference = endpoint.energy - initial[k][i]
            energy += Q(ps.weight[i]) * endpoint.energy
            energy_change += Q(ps.weight[i]) * difference
            drift = max(drift, abs(difference))
            defect = max(defect, abs(endpoint.residual))
            budget = cfg.energy_rtol
            (budget === nothing || abs(difference) <= budget * initial[k][i]) ||
                throw(ArgumentError("tokamak guiding-centre exceeded its marker energy budget"))
        end
        push!(state, GyrocentreSet{T}(X, V, ps.mu, ps.weight, ps.id, ps.tag, ps.q, ps.m))
        push!(next_histories, updated)
    end
    report = _TGCReport((energy, energy_change, drift, defect))
    return state, next_histories, events, report
end

function step!(st::ToroidalGuidingCentre{T}, dt::Real) where {T}
    return _tgc_operation(st) do
        dt >= 0 || throw(ArgumentError("tokamak guiding-centre timestep must be nonnegative"))
        h = _tah_initial_scalar("tokamak guiding-centre timestep", dt, T)
        iszero(h) && return st
        Q = _exact_rational
        elapsed = st.elapsed + Q(h)
        time = _tah_round(T, elapsed, "tokamak guiding-centre clock")
        time > st.time || throw(ArgumentError("tokamak guiding-centre clock must advance"))
        step = Base.checked_add(st.step, 1)
        state, histories, events, report = _tgc_advance(
            st.configuration,
            st.populations,
            st.momentum,
            st.initial_energy,
            st.histories,
            st.elapsed,
            Q(h),
        )
        opening = _TGCOpening(map(ps -> ps.X, st.populations), st.histories, st.elapsed)
        st.populations, st.histories, st.events, st.report, st.opening =
            state, histories, events, report, opening
        st.elapsed, st.time, st.last_dt, st.step = elapsed, time, h, step
        st
    end
end

"""Return detached gyrophase-averaged particle coordinates, velocities and invariants."""
function toroidal_guiding_centre_snapshot(st::ToroidalGuidingCentre)
    return _tgc_operation(st) do
        deepcopy((
            populations = st.populations,
            canonical_momentum = st.momentum,
            initial_energy = st.initial_energy,
        ))
    end
end

"""Return the accepted clock, energy and momentum defects, and bracketed mirror turns."""
function toroidal_guiding_centre_diagnostics(st::ToroidalGuidingCentre)
    return _tgc_operation(st) do
        deepcopy((
            time = st.time,
            step = st.step,
            elapsed = st.elapsed,
            energy = st.report,
            last_turns = st.events,
            bounce_history = st.histories,
        ))
    end
end

"""Evaluate the prescribed cylindrical magnetic field and its magnitude gradient."""
function toroidal_guiding_centre_field(
    st::ToroidalGuidingCentre{T},
    point::NTuple{3,Real},
) where {T}
    return _tgc_operation(st) do
        pos = map(x -> _tah_initial_scalar("tokamak field coordinate", x, T), point)
        0 <= pos[3] < 1 || throw(ArgumentError("tokamak field turn must be in [0,1)"))
        x, z = _exact_rational(pos[1]), _exact_rational(pos[2])
        data = _tgc_geometry(st.configuration, T, x, z)
        curl, gradient = _tgc_curl_gradient(data, x, z)
        (B = data.field, magnitude = data.B, psi = data.ψ, gradient_B = gradient, curl_b = curl)
    end
end
