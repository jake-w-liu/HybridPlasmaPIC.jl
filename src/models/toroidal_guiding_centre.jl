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

# Keep the accepted values separate from the mutable arrays reachable through
# the model. Comparing them avoids a second five-rate orbit integration on
# every step and observation. The checkpoint reader still replays the orbit.
struct _TGCAccepted{T}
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

    # Acceptance always takes a detached copy. There is no converting
    # constructor that can retain writable arrays from the live model.
    function _TGCAccepted(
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
    ) where {T}
        previous = if opening !== nothing
            _TGCOpening(
                map(x -> map(copy, x), opening.coordinates),
                map(copy, opening.histories),
                opening.elapsed,
            )
        end
        return new{T}(
            deepcopy(populations),
            map(copy, momentum),
            map(copy, initial_energy),
            map(copy, histories),
            copy(events),
            report,
            previous,
            elapsed,
            time,
            last_dt,
            step,
        )
    end
end

function _tgc_require_accepted(st)
    a = st._accepted
    o, p = st.opening, a.opening
    same_opening = if o === nothing || p === nothing
        o === p
    else
        o.elapsed == p.elapsed &&
            isequal(o.coordinates, p.coordinates) &&
            isequal(o.histories, p.histories)
    end
    same_opening &&
        isequal(
            (st.step, st.elapsed, st.time, st.last_dt),
            (a.step, a.elapsed, a.time, a.last_dt),
        ) &&
        isequal(st.report, a.report) &&
        isequal(st.histories, a.histories) &&
        isequal(st.events, a.events) &&
        isequal(st.momentum, a.momentum) &&
        isequal(st.initial_energy, a.initial_energy) &&
        length(st.populations) == length(a.populations) ||
        throw(ArgumentError("tokamak clock, invariants or history changed since acceptance"))
    for (x, y) in zip(st.populations, a.populations)
        isequal((x.q, x.m, _sg_arrays(x)), (y.q, y.m, _sg_arrays(y))) ||
            throw(ArgumentError("tokamak population changed since acceptance"))
    end
    _tgc_check_particles(st.populations)
    return nothing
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
    _accepted::_TGCAccepted{T}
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
            _TGCAccepted(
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
            ),
            _busy,
        )
    end
end

function _tgc_inside(cfg, minor_squared)
    minor_squared < _ExactNumber()(cfg.a)^2 ||
        throw(ArgumentError("tokamak guiding-centre coordinate is on or outside the circular wall"))
    return nothing
end

# The magnitude of the field and its flux function, in the numbers of a formula.
function _tgc_magnitude(cfg, ::Type{T}, x, z, number::N = _ExactNumber()) where {T,N}
    κ, I = number(cfg.poloidal_strength), number(cfg.toroidal_current)
    R, minor_squared = number(cfg.R0) + x, x * x + z * z
    N === _ExactNumber && _tgc_inside(cfg, minor_squared)
    norm_squared = I * I + κ * κ * minor_squared
    norm = _formula_root(number, T, norm_squared)
    return (; R, κ, I, norm, norm_squared, B = norm / R, ψ = κ * minor_squared / number(2.0))
end

function _tgc_geometry(cfg, ::Type{T}, x, z, number::N = _ExactNumber()) where {T,N}
    data = _tgc_magnitude(cfg, T, x, z, number)
    (; R, κ, I, B) = data
    field = (-κ * z / R, I / R, κ * x / R)
    return merge(data, (; field, direction = map(v -> v / B, field)))
end

function _tgc_curl_gradient(data, x, z, number::N = _ExactNumber()) where {N}
    R, κ, s, B = data.R, data.κ, data.norm, data.B
    ratio_R, ratio_Z = κ * κ * x / data.norm_squared, κ * κ * z / data.norm_squared
    zero, one = number(0.0), number(1.0)
    b = data.direction
    # The (R,phi,Z) orthonormal frame rotates with phi.
    dR = (zero, zero, κ / s)
    dZ = (-κ / s, zero, zero)
    br = map((v, w) -> v - w * ratio_R, dR, b)
    bz = map((v, w) -> v - w * ratio_Z, dZ, b)
    curl = (-bz[2], bz[1] - br[3], br[2] + b[2] / R)
    gradient = (B * (ratio_R - one / R), zero, B * ratio_Z)
    return curl, gradient
end

# Only P_phi/q varies between markers. Both the wall flux and the
# strict excursion limit are exact fractions of the fixed equilibrium.
function _tgc_momentum_bounds(cfg)
    wall_flux = cfg.poloidal_strength * cfg.a^2 / 2
    geometry = 1 + cfg.R0 / (cfg.R0 - cfg.a)
    limit = cfg.toroidal_current^2 / (2 * abs(cfg.poloidal_strength) * geometry)
    return (; wall_flux, limit)
end

function _tgc_guard_momentum(bounds, momentum, charge)
    p = momentum / charge
    max(abs(p), abs(p - bounds.wall_flux)) < bounds.limit || throw(
        ArgumentError("tokamak guiding-centre B* parallel lacks a positive whole-domain margin"),
    )
    return nothing
end

function _tgc_parallel(data, momentum, q, m)
    return (momentum - q * data.ψ) * data.norm / (m * data.R * data.I)
end

# The operands of the orbit equations with their certified values.
_tgc_prepare(cfg) =
    map(_PreparedRational, (; cfg.R0, cfg.a, cfg.toroidal_current, cfg.poloidal_strength, cfg.turn))

function _tgc_rate_formula(number::N, cfg, ::Type{T}, stored_x, stored_z, marker) where {N,T}
    x, z, one = number(stored_x), number(stored_z), number(1.0)
    momentum, q, m, mu = map(number, marker)
    field = _tgc_geometry(cfg, T, x, z, number)
    curl, gradient = _tgc_curl_gradient(field, x, z, number)
    v = _tgc_parallel(field, momentum, q, m)
    major = one + number(cfg.R0) / field.R
    correction = -(momentum / q - field.ψ) * field.κ * major / field.norm_squared
    parallel = field.B * (one + correction)
    a = number(cfg.a)
    inside = _formula_less(number, x * x + z * z, a * a)
    regular = _formula_less(number, field.B / number(2.0), parallel)
    N === _ExactNumber &&
        !regular &&
        throw(ArgumentError("tokamak guiding-centre encountered a singular B* parallel"))
    star = map((b, c) -> b + m * v * c / q, field.field, curl)
    drift = _qni_cross(field.direction, gradient)
    spatial = map((b, c) -> (v * b + mu * c / q) / parallel, star, drift)
    rate = (spatial[1], spatial[3], spatial[2] / (number(cfg.turn) * field.R))
    return inside && regular ? rate : map(_formula_doubt, rate)
end
_tgc_rate(cfg, ::Type{T}, x, z, marker) where {T} =
    _tah_settle(T, "tokamak guiding-centre rate"; preserve_nonzero = true) do number
        _tgc_rate_formula(number, cfg, T, x, z, marker)
    end

function _tgc_endpoint(cfg, ::Type{T}, point, momentum, q, m, mu) where {T}
    x, z = _exact_rational(point[1]), _exact_rational(point[2])
    return _tgc_endpoint(T, _tgc_magnitude(cfg, T, x, z), momentum, q, m, mu)
end

function _tgc_speed(::Type{T}, data, momentum, q, m) where {T}
    return _tah_round(
        T,
        _tgc_parallel(data, momentum, q, m),
        "tokamak parallel speed";
        preserve_nonzero = true,
    )
end

function _tgc_endpoint(::Type{T}, data, momentum, q, m, mu) where {T}
    v = _tgc_speed(T, data, momentum, q, m)
    exact = _exact_rational(v)
    energy = m * exact^2 / 2 + mu * data.B
    residual = q * data.ψ + m * exact * data.R * data.I / data.norm - momentum
    return (; v, energy, residual)
end

# The convex hull of the Hermite controls encloses the entire dense numerical path and also
# defines the path used in the turn audit.
function _tgc_controls(number::N, h, start, first, stop, final) where {N}
    third = number(h) / number(3.0)
    from, to = map(number, start), map(number, stop)
    return (
        from,
        map((y, k) -> y + third * number(k), from, first),
        map((y, k) -> y - third * number(k), to, final),
        to,
    )
end

# Whether a path certainly stays inside the wall and keeps the sign of its parallel velocity.
function _tgc_steady(cfg, h, ends, momentum, q_kappa)
    number = _BoundedNumber()
    controls = _tgc_controls(number, h, ends...)
    a, zero = number(cfg.a), number(0.0)
    speeds = _tgc_turn_polynomial(number, controls, momentum, q_kappa)
    return all(((x, z),) -> _formula_less(number, x * x + z * z, a * a), controls) && (
        all(c -> _formula_less(number, zero, c), speeds) ||
        all(c -> _formula_less(number, c, zero), speeds)
    )
end

# The turn polynomial of a path, or nothing if the marker certainly does not turn.
function _tgc_path(cfg, h, start, first, stop, final, momentum, q_kappa)
    ends = (start, first, stop, final)
    _boris_accuracy_mode() && _tgc_steady(cfg, h, ends, momentum, q_kappa) && return nothing
    exact = _ExactNumber()
    controls = _tgc_controls(exact, h, ends...)
    foreach(((x, z),) -> _tgc_inside(cfg, x * x + z * z), controls)
    return _tgc_turn_polynomial(exact, controls, momentum, q_kappa)
end

function _tgc_flight(cfg, point::NTuple{3,T}, h, marker, q_kappa) where {T}
    x, z, turn = point
    kick(y, k, fraction) = only(_tah_settle(T, "tokamak guiding-centre coordinate") do number
        (number(y) + number(h) * number(k) / number(fraction),)
    end)
    rate(a, b) = _tgc_rate(cfg, T, a, b, marker)
    first = rate(x, z)
    second = rate(kick(x, first[1], 2.0), kick(z, first[2], 2.0))
    third = rate(kick(x, second[1], 2.0), kick(z, second[2], 2.0))
    fourth = rate(kick(x, third[1], 1.0), kick(z, third[2], 1.0))
    function close(number::N, d) where {N}
        two = number(2.0)
        slopes = number(first[d]) + two * number(second[d]) + two * number(third[d])
        return number(point[d]) + number(h) * (slopes + number(fourth[d])) / number(6.0)
    end
    close_x = only(_tah_settle(number -> (close(number, 1),), T, "tokamak guiding-centre radius"))
    close_z = only(_tah_settle(number -> (close(number, 2),), T, "tokamak guiding-centre height"))
    # A remainder just below one turn can round up to it.
    nearest = _boris_accuracy_mode()
    wrapped = _round_once(T, nearest) do number
        _formula_mod(number, close(number, 3), number(1.0))
    end
    close_turn = isone(wrapped) ? zero(T) : wrapped
    final = rate(close_x, close_z)
    turns = _tgc_path(
        cfg,
        h,
        (x, z),
        (first[1], first[2]),
        (close_x, close_z),
        (final[1], final[2]),
        marker[1],
        q_kappa,
    )
    return (; point = (close_x, close_z, close_turn), turns)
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

# The magnetic energy contains 1/(R0+x). With unrelated radii a running
# rational sum can carry almost every previous denominator into every add.
# Combine equally sized blocks instead. Slot j holds 2^(j-1) markers or
# nothing, so there are only logarithmically many partial reports.
const _TGCPartialReports = Vector{Union{Nothing,_TGCReport}}

function _tgc_combine(a, b)
    return _TGCReport((
        a.energy + b.energy,
        a.energy_change + b.energy_change,
        max(a.max_marker_energy_error, b.max_marker_energy_error),
        max(a.max_canonical_residual, b.max_canonical_residual),
    ))
end

function _tgc_add_marker!(parts, state, speed, reference, weight, budget)
    isequal(speed, state.v) ||
        throw(ArgumentError("tokamak stored parallel speed differs from carried momentum"))
    difference = state.energy - reference
    drift = abs(difference)
    (budget === nothing || drift <= budget * reference) ||
        throw(ArgumentError("tokamak guiding-centre exceeded its marker energy budget"))
    w = _exact_rational(weight)
    block = _TGCReport((w * state.energy, w * difference, drift, abs(state.residual)))
    for j in eachindex(parts)
        previous = parts[j]
        if previous === nothing
            parts[j] = block
            return nothing
        end
        block = _tgc_combine(previous, block)
        parts[j] = nothing
    end
    push!(parts, block)
    return nothing
end

function _tgc_report(parts::_TGCPartialReports)
    total = nothing
    for block in parts
        block === nothing && continue
        total = total === nothing ? block : _tgc_combine(block, total)
    end
    return total === nothing ? _TGCReport(ntuple(_ -> zero(_TGCQ), 4)) : total
end

function _tgc_report(cfg, populations::Vector{GyrocentreSet{T}}, momentum, references) where {T}
    Q = _exact_rational
    parts = _TGCPartialReports()
    for (k, ps) in enumerate(populations)
        q, m = Q(ps.q), Q(ps.m)
        for i in eachindex(ps.weight)
            x = ntuple(d -> ps.X[d][i], 3)
            state = _tgc_endpoint(cfg, T, x, momentum[k][i], q, m, Q(ps.mu[i]))
            _tgc_add_marker!(
                parts,
                state,
                ps.vpar[i],
                references[k][i],
                ps.weight[i],
                cfg.energy_rtol,
            )
        end
    end
    return _tgc_report(parts)
end

function _tgc_initialize(cfg, populations::Vector{GyrocentreSet{T}}) where {T}
    Q = _exact_rational
    momentum, references = Vector{_TGCQ}[], Vector{_TGCQ}[]
    bounds = _tgc_momentum_bounds(cfg)
    parts = _TGCPartialReports()
    for ps in populations
        q, m = Q(ps.q), Q(ps.m)
        canonical, energies = _TGCQ[], _TGCQ[]
        sizehint!(canonical, length(ps.weight))
        sizehint!(energies, length(ps.weight))
        for i in eachindex(ps.weight)
            x, z = Q(ps.X[1][i]), Q(ps.X[2][i])
            field = _tgc_magnitude(cfg, T, x, z)
            p = q * field.ψ + m * Q(ps.vpar[i]) * field.R * field.I / field.norm
            _tgc_guard_momentum(bounds, p, q)
            phase = _tgc_endpoint(T, field, p, q, m, Q(ps.mu[i]))
            ps.vpar[i] = phase.v
            push!(canonical, p)
            push!(energies, phase.energy)
            _tgc_add_marker!(parts, phase, ps.vpar[i], energies[i], ps.weight[i], cfg.energy_rtol)
        end
        push!(momentum, canonical)
        push!(references, energies)
    end
    return momentum, references, _tgc_report(parts)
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
        accepted = _TGCAccepted(
            populations,
            momentum,
            references,
            histories,
            events,
            report,
            nothing,
            zero(_TGCQ),
            zero(T),
            zero(T),
            0,
        )
        st.populations, st.momentum, st.initial_energy = populations, momentum, references
        st.histories, st.events, st.report, st.opening = histories, events, report, nothing
        st.elapsed, st.time, st.last_dt, st.step = zero(_TGCQ), zero(T), zero(T), 0
        st._accepted = accepted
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
    prepared, step = _tgc_prepare(cfg), _PreparedRational(h)
    parts = _TGCPartialReports()
    for (k, ps) in enumerate(populations)
        q, m = Q(ps.q), Q(ps.m)
        charge, mass = _PreparedRational(q), _PreparedRational(m)
        q_kappa = _PreparedRational(q * cfg.poloidal_strength)
        count = length(ps.weight)
        X, V = ntuple(_ -> Vector{T}(undef, count), 3), Vector{T}(undef, count)
        updated = copy(histories[k])
        for i = 1:count
            point = ntuple(d -> ps.X[d][i], 3)
            carried = _PreparedRational(momentum[k][i])
            marker = (carried, charge, mass, ps.mu[i])
            flight = _tgc_flight(prepared, point, step, marker, q_kappa)
            endpoint = _tgc_endpoint(cfg, T, flight.point, momentum[k][i], q, m, Q(ps.mu[i]))
            for d = 1:3
                X[d][i] = flight.point[d]
            end
            V[i] = endpoint.v
            if flight.turns !== nothing
                turns = _tgc_turns(flight.turns, start, stop, precision(T), side)
                (!iszero(ps.mu[i]) || isempty(turns)) || throw(
                    ArgumentError(
                        "tokamak zero-moment marker cannot reverse its parallel velocity",
                    ),
                )
                for turn in turns
                    updated[i] = _tgc_record_bounce(updated[i], turn)
                    push!(events, (population = k, marker = i, id = ps.id[i], turn = turn))
                end
            end
            _tgc_add_marker!(parts, endpoint, V[i], initial[k][i], ps.weight[i], cfg.energy_rtol)
        end
        push!(state, GyrocentreSet{T}(X, V, ps.mu, ps.weight, ps.id, ps.tag, ps.q, ps.m))
        push!(next_histories, updated)
    end
    return state, next_histories, events, _tgc_report(parts)
end

function step!(st::ToroidalGuidingCentre{T}, dt::Real) where {T}
    return _tgc_operation(st) do
        dt >= 0 || throw(ArgumentError("tokamak guiding-centre timestep must be nonnegative"))
        h = _tah_initial_scalar("tokamak guiding-centre timestep", dt, T)
        _tgc_require_accepted(st)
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
        accepted = _TGCAccepted(
            state,
            st.momentum,
            st.initial_energy,
            histories,
            events,
            report,
            opening,
            elapsed,
            time,
            h,
            step,
        )
        st.populations, st.histories, st.events, st.report, st.opening =
            state, histories, events, report, opening
        st.elapsed, st.time, st.last_dt, st.step = elapsed, time, h, step
        st._accepted = accepted
        st
    end
end

"""Return detached gyrophase-averaged particle coordinates, velocities and invariants."""
function toroidal_guiding_centre_snapshot(st::ToroidalGuidingCentre)
    return _tgc_operation(st) do
        _tgc_require_accepted(st)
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
        _tgc_require_accepted(st)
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
