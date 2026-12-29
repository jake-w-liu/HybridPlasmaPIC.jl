# The source stores power per physical volume, constant along the toroidal turn.
# An optional nonnegative piecewise-linear envelope with exact rational knots
# scales the calibrated power in time. `electron_power` is the gain-one power.
struct _AnnulusRFHeat{T}
    geometry::NamedTuple
    density::Matrix{_CompositeQ}
    electron_species::Int
    electron_power::_CompositeQ
    annulus_power::_CompositeQ
    envelope::Union{Nothing,_AntennaLinearEnvelope{_CompositeQ}}
    exposure_limit::Union{Nothing,_CompositeQ}
end

struct _AnnulusRFFeedback{T}
    geometry::NamedTuple
    electron_species::Int
    electron_power::_CompositeQ
    envelope::Union{Nothing,_AntennaLinearEnvelope{_CompositeQ}}
    exposure_limit::Union{Nothing,_CompositeQ}
    ray::NamedTuple
    projection::Vector{Vector{Pair{CartesianIndex{2},_CompositeQ}}}
end

const _AnnulusRFSource{T} = Union{_AnnulusRFHeat{T},_AnnulusRFFeedback{T}}
const _TAHRFPartition = NTuple{3,_CompositeQ}

# The three entries are in-annulus absorption, outside absorption and
# unabsorbed launch residual. Opening and total contain accumulated energy.
struct _TAHRFFeedbackPhase
    samples::Vector{NTuple{2,Float64}}
    density::Union{Nothing,Matrix{_CompositeQ}}
    power::_TAHRFPartition
    opening::_TAHRFPartition
    total::_TAHRFPartition
end

struct _TAHRFFeedbackLoad
    density::Matrix{_CompositeQ}
    gain::_CompositeQ
end

const _TAH_RF_ENVELOPE_OWNER = "Raycon annulus power envelope"

_tah_rf_envelope(::Nothing, ::Type) = nothing

# Knots first round to the grid precision, like the step clock, then become
# exact rationals. Gain is zero before the first and after the last knot.
function _tah_rf_envelope(profile, ::Type{T}) where {T}
    pulse = _linear_envelope(profile, T, _TAH_RF_ENVELOPE_OWNER)
    all(g -> g >= zero(T), pulse.gains) ||
        throw(ArgumentError("$_TAH_RF_ENVELOPE_OWNER gains must be nonnegative"))
    Q = _exact_rational
    return _AntennaLinearEnvelope(map(Q, pulse.times), map(Q, pulse.gains), pulse.prefix)
end

_tah_rf_launch_energy(::Nothing, ::Type) = nothing

function _tah_rf_launch_energy(energy, ::Type{T}) where {T}
    stored = _tah_initial_scalar("Raycon launch_energy", energy, T)
    stored >= zero(T) || throw(ArgumentError("Raycon launch_energy must be nonnegative"))
    return _exact_rational(stored)
end

function _tah_rf_geometry(mesh, deposition = :midpoint)
    deposition === :midpoint ||
        deposition === :resolved ||
        throw(ArgumentError("Raycon deposition must be :midpoint or :resolved"))
    geometry = (
        n = mesh.n,
        R0 = mesh.R0,
        r_inner = mesh.r_inner,
        r_outer = mesh.r_outer,
        tau = mesh.tau,
        dx = mesh.dx,
    )
    isone(mesh.elongation) || (geometry = merge(geometry, (; elongation = mesh.elongation)))
    if deposition === :resolved
        _tah_shifted(mesh) && throw(
            ArgumentError(
                "resolved Raycon deposition requires unshifted circular or elliptical sections",
            ),
        )
        return merge(geometry, (projection = :resolved_chord_cic_v1,))
    end
    _tah_shifted(mesh) || return geometry
    geometry = merge(geometry, (; Z0 = mesh.Z0, vertical_shift = mesh.vertical_shift))
    _tah_radially_shifted(mesh) &&
        (geometry = merge(geometry, (; radial_shift = mesh.radial_shift)))
    return _tah_triangular(mesh) ? merge(geometry, (; triangularity = mesh.triangularity)) :
           geometry
end

# The absence of this entry is the original midpoint geometry. Keep those
# configurations, diagnostics and saved records unchanged.
_tah_rf_deposition(heat) = haskey(heat.geometry, :projection) ? :resolved : :midpoint

function _tah_rf_projection_record(record, heat)
    _tah_rf_deposition(heat) === :midpoint && return record
    return merge(record, (deposition = heat.geometry.projection,))
end

function _tah_rf_config(heat::_AnnulusRFHeat)
    config = (
        policy = :axisymmetric_raycon_electron_power_v1,
        electron_species = heat.electron_species,
        electron_power = heat.electron_power,
        annulus_power = heat.annulus_power,
        density = heat.density,
    )
    config = _tah_rf_projection_record(config, heat)
    envelope = heat.envelope
    if envelope !== nothing
        config = merge(
            config,
            (
                policy = :axisymmetric_raycon_electron_power_envelope_v1,
                envelope = (times = envelope.times, gains = envelope.gains),
            ),
        )
    end
    limit = heat.exposure_limit
    limit === nothing && return config
    return merge(config, (launch_energy = limit * heat.electron_power,))
end

function _tah_rf_config(heat::_AnnulusRFFeedback)
    config = (
        policy = :raycon_opening_surface_feedback_v1,
        electron_species = heat.electron_species,
        electron_power = heat.electron_power,
        ray = heat.ray,
        projection = heat.projection,
    )
    config = _tah_rf_projection_record(config, heat)
    envelope = heat.envelope
    envelope === nothing ||
        (config = merge(config, (envelope = (times = envelope.times, gains = envelope.gains),)))
    limit = heat.exposure_limit
    return limit === nothing ? config :
           merge(config, (launch_energy = limit * heat.electron_power,))
end

function _tah_rf_integrated_power(mesh, density)
    return mesh.n[3] * sum(
        density[I] * _tah_volume(mesh, CartesianIndex(I[1], I[2], 1)) for
        I in CartesianIndices(density)
    )
end

_tah_rf_bind_envelope(::Nothing) = nothing

function _tah_rf_bind_envelope(envelope::_AntennaLinearEnvelope{_CompositeQ})
    times, gains, prefix = envelope.times, envelope.gains, envelope.prefix
    length(times) == length(gains) == length(prefix) >= 2 &&
        all(t -> _sce_q_finite(t) && t >= 0, times) &&
        all(g -> _sce_q_finite(g) && g >= 0, gains) ||
        throw(ArgumentError("invalid $_TAH_RF_ENVELOPE_OWNER knots or gains"))
    rebuilt = _prepared_linear_envelope(copy(times), copy(gains), _TAH_RF_ENVELOPE_OWNER)
    rebuilt.prefix == prefix ||
        throw(ArgumentError("$_TAH_RF_ENVELOPE_OWNER exposure prefix differs from its knots"))
    _validate_linear_envelope(envelope)
    return nothing
end

function _tah_rf_bind(mesh::ToroidalAnnulusGrid{T}, heat) where {T}
    heat === nothing && return nothing
    if heat isa _AnnulusRFFeedback{T}
        return _tah_rf_bind_feedback(mesh, heat)
    end
    heat isa _AnnulusRFHeat{T} &&
        isequal(heat.geometry, _tah_rf_geometry(mesh, _tah_rf_deposition(heat))) ||
        throw(ArgumentError("RF heating requires its original annular mesh and precision"))
    size(heat.density) == (mesh.n[1], mesh.n[2]) &&
        all(q -> _sce_q_finite(q) && q >= 0, heat.density) &&
        _sce_q_finite(heat.electron_power) &&
        _sce_q_finite(heat.annulus_power) &&
        0 <= heat.annulus_power <= heat.electron_power &&
        heat.electron_species > 0 || throw(ArgumentError("invalid annular RF power profile"))
    actual = _tah_rf_integrated_power(mesh, heat.density)
    actual == heat.annulus_power || throw(ArgumentError("annular RF profile lost power"))
    _tah_rf_bind_envelope(heat.envelope)
    limit = heat.exposure_limit
    if limit !== nothing
        _sce_q_finite(limit) && limit >= 0 && heat.electron_power > 0 ||
            throw(ArgumentError("invalid annular RF launch reservoir"))
    end
    return deepcopy(heat)
end

_tah_rf_feedback(st) = st.rf_heating isa _AnnulusRFFeedback
_tah_rf_zero_partition() = ntuple(_ -> zero(_CompositeQ), 3)
_tah_rf_initial_feedback(heat) = nothing

function _tah_rf_initial_feedback(heat::_AnnulusRFFeedback)
    z = _tah_rf_zero_partition()
    return _TAHRFFeedbackPhase(NTuple{2,Float64}[], nothing, z, z, z)
end

_tah_rf_schedule(st) = st.rf_heating === nothing ? nothing : st.rf_heating.envelope

# Start of the last accepted RF interval; unscheduled heat keeps zero.
_tah_rf_next_opening(st, time) = _tah_rf_schedule(st) === nothing ? zero(time) : time

# Exact exposure I(t), the integral of the gain from zero to the represented time.
_tah_rf_exposure(envelope, time) = _antenna_integral(envelope, _exact_rational(time))

function _tah_rf_delivered_exposure(heat, time, elapsed)
    envelope = heat.envelope
    exposure = envelope === nothing ? elapsed : _tah_rf_exposure(envelope, time)
    limit = heat.exposure_limit
    return limit === nothing ? exposure : min(exposure, limit)
end

function _tah_rf_next_elapsed(st, h)
    return st.rf_heating === nothing ? st.rf_elapsed : st.rf_elapsed + _exact_rational(h)
end

# The envelope uses the published clock. An unscheduled reservoir
# uses the exact sum of accepted durations. Test the same clock as
# the source and also keep the nominal end on this side of the knot.
function _tah_rf_step_bound(heat, time::T, elapsed, h) where {T}
    heat === nothing && return h
    envelope, limit = heat.envelope, heat.exposure_limit
    envelope === nothing && limit === nothing && return h
    Q = _exact_rational
    start = Q(time)
    if limit !== nothing && _tah_rf_delivered_exposure(heat, time, elapsed) == limit
        return h
    end
    knot = if envelope !== nothing
        i = searchsortedlast(envelope.times, start) + 1
        i > length(envelope.times) && return h
        envelope.times[i]
    end
    function within(dt)
        if envelope === nothing
            return elapsed + Q(dt) <= limit
        end
        stop = max(start + Q(dt), Q(time + dt))
        return stop <= knot && (limit === nothing || _antenna_integral(envelope, stop) <= limit)
    end
    within(h) && return h
    # Exposure is monotone. Search the ordered positive floats so an
    # irrational depletion time never needs a rounded quadratic root.
    hi = _fixed_clock_bits(h)
    lo = zero(hi)
    while hi - lo > 1
        mid = lo + ((hi - lo) >> 1)
        if within(reinterpret(T, mid))
            lo = mid
        else
            hi = mid
        end
    end
    cut = reinterpret(T, lo)
    # No representable advance fits before this event. Cross on the
    # next tick and let the existing exact work integral clip the dose.
    return time + cut > time ? cut : min(h, nextfloat(time) - time)
end

# The accepted exposure difference over h is the gain at every RK stage.
# Its exact work includes any partial depletion within the step and
# telescopes across accepted steps.
function _tah_rf_step_gain(st, time, h, elapsed)
    heat = st.rf_heating
    heat === nothing && return nothing
    heat.envelope === nothing && heat.exposure_limit === nothing && return nothing
    before = _tah_rf_delivered_exposure(heat, st.time, st.rf_elapsed)
    after = _tah_rf_delivered_exposure(heat, time, elapsed)
    return (after - before) / _exact_rational(h)
end

# Instantaneous linear gain, with closed ends at the first and last knots.
function _tah_rf_envelope_gain(envelope::_AntennaLinearEnvelope{_CompositeQ}, time)
    t = _exact_rational(time)
    times, gains = envelope.times, envelope.gains
    i = searchsortedlast(times, t)
    i == 0 && return zero(_CompositeQ)
    if i == length(times)
        return t == times[i] ? gains[i] : zero(_CompositeQ)
    end
    return gains[i] + (t - times[i]) * (gains[i+1] - gains[i]) / (times[i+1] - times[i])
end

# Use the candidate's elapsed phase even before publication or during restore.
function _tah_rf_instant_gain(st, time, elapsed)
    heat = st.rf_heating
    heat isa _AnnulusRFHeat || return nothing
    limit = heat.exposure_limit
    if limit !== nothing && _tah_rf_delivered_exposure(heat, time, elapsed) == limit
        return zero(_CompositeQ)
    end
    envelope = heat.envelope
    envelope === nothing && return nothing
    return _tah_rf_envelope_gain(envelope, time)
end

function _tah_rf_interval_exposure(heat, time, h, elapsed, opening)
    opening_elapsed = heat.envelope === nothing ? elapsed - _exact_rational(h) : elapsed
    return _tah_rf_delivered_exposure(heat, time, elapsed) -
           _tah_rf_delivered_exposure(heat, opening, opening_elapsed)
end

function _tah_rf_feedback_validate(st, phase, time, count, h, elapsed, opening)
    if !_tah_rf_feedback(st)
        phase === nothing || throw(ArgumentError("unexpected annular RF feedback phase"))
        return nothing
    end
    phase isa _TAHRFFeedbackPhase ||
        throw(ArgumentError("annular RF feedback phase has incorrect storage"))
    heat = st.rf_heating
    exposure = _tah_rf_interval_exposure(heat, time, h, elapsed, opening)
    launched_energy = heat.electron_power * _tah_rf_delivered_exposure(heat, time, elapsed)
    all(q -> _sce_q_finite(q) && q >= 0, (phase.power..., phase.opening..., phase.total...)) &&
        exposure >= 0 &&
        phase.total ==
        map((before, power) -> before + exposure * power, phase.opening, phase.power) &&
        sum(phase.total) == launched_energy &&
        (count > 1 || all(iszero, phase.opening)) ||
        throw(ArgumentError("annular RF feedback energy partition differs from its launch"))
    if iszero(exposure)
        isempty(phase.samples) && phase.density === nothing && all(iszero, phase.power) ||
            throw(ArgumentError("inactive annular RF feedback phase carries a trace"))
        return nothing
    end
    length(phase.samples) == length(heat.projection) &&
        all(pair -> all(x -> isfinite(x) && x > 0, pair), phase.samples) &&
        sum(phase.power) == heat.electron_power ||
        throw(ArgumentError("annular RF feedback samples or gain-one power differ"))
    density = phase.density
    density !== nothing &&
        size(density) == (st.mesh.n[1], st.mesh.n[2]) &&
        all(q -> _sce_q_finite(q) && q >= 0, density) &&
        _tah_rf_integrated_power(st.mesh, density) == phase.power[1] ||
        throw(ArgumentError("annular RF feedback profile lost absorbed power"))
    return nothing
end

function _tah_rf_step_control(st, time, h, elapsed, opening)
    _tah_rf_feedback(st) || return (_tah_rf_step_gain(st, time, h, elapsed), nothing)
    feedback = st.rf_feedback
    feedback isa _TAHRFFeedbackPhase ||
        throw(ArgumentError("annular RF feedback requires its accepted phase"))
    previous = feedback.total
    exposure = _tah_rf_interval_exposure(st.rf_heating, time, h, elapsed, opening)
    if iszero(exposure)
        inactive = _TAHRFFeedbackPhase(
            NTuple{2,Float64}[],
            nothing,
            _tah_rf_zero_partition(),
            previous,
            previous,
        )
        return nothing, inactive
    end
    exposure > 0 || throw(ArgumentError("annular RF feedback exposure cannot decrease"))
    # The readiness refresh has just rebuilt n from the accepted owners.
    samples = _tah_rf_sample_feedback(st.rf_heating, st.work.fields.n, st._committed.pe)
    density, power = _tah_rf_trace_feedback(st.mesh, st.rf_heating, samples)
    total = map((before, amount) -> before + exposure * amount, previous, power)
    phase = _TAHRFFeedbackPhase(samples, density, power, previous, total)
    load = iszero(power[1]) ? nothing : _TAHRFFeedbackLoad(density, exposure / _exact_rational(h))
    return load, phase
end

function _tah_rf_pressure_source(st, gain, thermal_factor)
    heat = st.rf_heating
    heat isa _AnnulusRFHeat || return (nothing, thermal_factor)
    factor = gain === nothing ? thermal_factor : thermal_factor * gain
    density = iszero(heat.annulus_power) || iszero(factor) ? nothing : heat.density
    return density, factor
end

_tah_rf_pressure_source(st, load::_TAHRFFeedbackLoad, thermal_factor) =
    (load.density, thermal_factor * load.gain)

# On a fully supplied live schedule, use the known first-half exposure
# to construct both RK midpoint pressures. A step cut short by depletion
# retains the prescribed mean-gain pressure coupling. In both cases the
# stage rates and energy ledger use the mean over the whole interval.
function _tah_rf_midpoint_heating(st, time, h, load)
    load isa _TAHRFFeedbackLoad || return nothing
    heat = st.rf_heating
    envelope = heat.envelope
    envelope === nothing && return nothing
    limit = heat.exposure_limit
    limit !== nothing && _tah_rf_exposure(envelope, time) > limit && return nothing
    Q = _exact_rational
    half = Q(h) / 2
    middle = (Q(st.time) + Q(time)) / 2
    before = _tah_rf_exposure(envelope, st.time)
    during = _tah_rf_exposure(envelope, middle)
    gain = (during - before) / half
    gain == load.gain && return nothing
    factor = (Q(st.closure.γ) - 1) * gain
    return map(x -> factor * x, load.density)
end

# A positive binary sum needs at least one duration per group of p
# significant bits. Taking the leading p bits first minimizes this count.
# Indeed, combine any two positive p-bit terms into their sum rounded down
# and the exact remainder. The increment of the larger term is a multiple
# of the smaller term's spacing, so the remainder still fits in p bits.
# In a split with the largest possible first term the other terms cannot
# supply another spacing. Otherwise combine them the same way first.
# The prior is already on the grid of binary timesteps.
function _tah_rf_duration_count(::Type{T}, prior, count) where {T}
    bits = precision(T)
    rest = numerator(prior)
    while !iszero(rest)
        count > 0 || return false
        width = ndigits(rest; base = 2)
        cld(width, bits) <= count && return true
        shift = width - bits
        rest -= (rest >> shift) << shift
        count -= 1
    end
    return true
end

# The first addition is exact. Only the last addition before the
# retained interval can use the spacing at its opening. All earlier
# clocks are strictly smaller. The finest lattice admits no rounding.
function _tah_rf_opening_allowance(latest::T, step) where {T}
    tick = nextfloat(zero(T))
    half(x) = eps(x) == tick ? zero(_CompositeQ) : _exact_rational(eps(x)) / 2
    return half(latest) + (step - 3) * half(prevfloat(latest))
end

# Find the greatest permitted opening using the upper rounding midpoint
# of the final time. At an odd endpoint the tie itself is excluded.
function _tah_rf_possible_opening(prior, time::T, step, h) where {T}
    Q = _exact_rational
    upper = Q(time) - Q(h) + Q(eps(time)) / 2
    latest = min(prevfloat(time), _from_exact(T, upper))
    latest + h > time && (latest = prevfloat(latest))
    latest > 0 || return false
    allowance = _tah_rf_opening_allowance(latest, step)
    low = max((step - 1) * Q(nextfloat(zero(T))), prior - allowance)
    high = min(Q(latest), prior + allowance)
    low <= high || return false
    a, b = _from_exact(T, low), _from_exact(T, high)
    Q(a) < low && (a = nextfloat(a))
    Q(b) > high && (b = prevfloat(b))
    # Attaining a nonzero bound requires a halfway rounding to the opening.
    # An odd last bit cannot receive that tie.
    if !iszero(allowance)
        isodd(_fixed_clock_bits(a)) && Q(a) == prior - allowance && (a = nextfloat(a))
        isodd(_fixed_clock_bits(b)) && Q(b) == prior + allowance && (b = prevfloat(b))
    end
    return a <= b && a + h <= time <= b + h
end

# The RF exposure clock adds the represented timesteps exactly. Check it
# against the opening clock when available, before the latest rounding.
function _tah_rf_elapsed_valid(elapsed, opening, time::T, step, h) where {T}
    duration = _exact_rational(h)
    step == 1 && return elapsed == duration && time == h
    elapsed > duration || return false
    minimum_step = nextfloat(zero(T))
    prior = elapsed - duration
    if opening === nothing
        if step > 3
            _source_elapsed_matches(elapsed, time, step, minimum_step) || return false
            return _tah_rf_duration_count(T, prior, step - 1) &&
                   _tah_rf_possible_opening(prior, time, step, h)
        end
        # One or two earlier durations uniquely determine their public sum,
        # even when the latest addition swallowed a tiny opening time.
        opening = _from_exact(T, prior)
        0 < opening < time && isequal(opening + h, time) || return false
    end
    eps(opening) == minimum_step && prior != _exact_rational(opening) && return false
    _source_elapsed_matches(prior, opening, step - 1, minimum_step) || return false
    step <= 3 && return true
    _tah_rf_duration_count(T, prior, step - 1) || return false
    allowance = _tah_rf_opening_allowance(opening, step)
    gap = abs(prior - _exact_rational(opening))
    return gap < allowance ||
           (gap == allowance && (iszero(gap) || iseven(_fixed_clock_bits(opening))))
end

function _tah_rf_phase(st, time, step, h, elapsed, opening)
    elapsed isa _CompositeQ && _sce_q_finite(elapsed) ||
        throw(ArgumentError("annular RF elapsed exposure must be finite"))
    opening isa typeof(time) || throw(ArgumentError("annular RF opening time precision differs"))
    scheduled = _tah_rf_schedule(st) !== nothing
    if !scheduled || step == 0
        isequal(opening, zero(time)) ||
            throw(ArgumentError("unscheduled or unadvanced annular RF phase has an opening time"))
    else
        # The accepted interval [opening, time] is the one that the global
        # clock added: opening + h rounds to the published time.
        isfinite(opening) &&
            zero(time) <= opening < time &&
            isequal(opening + h, time) &&
            (step == 1 ? iszero(opening) : opening > 0) ||
            throw(ArgumentError("annular RF opening differs from the completed clock interval"))
    end
    if st.rf_heating === nothing || step == 0
        iszero(elapsed) || throw(ArgumentError("inactive or unadvanced annular RF phase has work"))
    else
        _tah_rf_elapsed_valid(elapsed, scheduled ? opening : nothing, time, step, h) ||
            throw(ArgumentError("annular RF exposure differs from the completed clock"))
    end
    return nothing
end
