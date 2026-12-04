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

function _tah_rf_geometry(mesh)
    geometry = (
        n = mesh.n,
        R0 = mesh.R0,
        r_inner = mesh.r_inner,
        r_outer = mesh.r_outer,
        tau = mesh.tau,
        dx = mesh.dx,
    )
    return isone(mesh.elongation) ? geometry : merge(geometry, (; elongation = mesh.elongation))
end

function _tah_rf_config(heat)
    config = (
        policy = :axisymmetric_raycon_electron_power_v1,
        electron_species = heat.electron_species,
        electron_power = heat.electron_power,
        annulus_power = heat.annulus_power,
        density = heat.density,
    )
    envelope = heat.envelope
    envelope === nothing && return config
    return merge(
        config,
        (
            policy = :axisymmetric_raycon_electron_power_envelope_v1,
            envelope = (times = envelope.times, gains = envelope.gains),
        ),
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
    return nothing
end

function _tah_rf_bind(mesh::ToroidalAnnulusGrid{T}, heat) where {T}
    heat === nothing && return nothing
    heat isa _AnnulusRFHeat{T} && isequal(heat.geometry, _tah_rf_geometry(mesh)) ||
        throw(ArgumentError("RF heating requires its original annular mesh and precision"))
    size(heat.density) == (mesh.n[1], mesh.n[2]) &&
        all(q -> _sce_q_finite(q) && q >= 0, heat.density) &&
        _sce_q_finite(heat.electron_power) &&
        _sce_q_finite(heat.annulus_power) &&
        0 <= heat.annulus_power <= heat.electron_power &&
        heat.electron_species > 0 || throw(ArgumentError("invalid annular RF power profile"))
    actual =
        mesh.n[3] * sum(
            heat.density[I] * _tah_volume(mesh, CartesianIndex(I[1], I[2], 1)) for
            I in CartesianIndices(heat.density)
        )
    actual == heat.annulus_power || throw(ArgumentError("annular RF profile lost power"))
    _tah_rf_bind_envelope(heat.envelope)
    return deepcopy(heat)
end

_tah_rf_schedule(st) = st.rf_heating === nothing ? nothing : st.rf_heating.envelope

# Start of the last accepted RF interval; unscheduled heat keeps zero.
_tah_rf_next_opening(st, time) = _tah_rf_schedule(st) === nothing ? zero(time) : time

# Exact exposure I(t), the integral of the gain from zero to the represented time.
_tah_rf_exposure(envelope, time) = _antenna_integral(envelope, _exact_rational(time))

# The step mean gain G = (I(t1) - I(t0)) / h multiplies the source at every
# RK stage. RK weights sum to one, so the stage-integrated source work is
# exactly annulus_power * (I(t1) - I(t0)); cumulative work telescopes to
# annulus_power * I(time). Unscheduled heat returns `nothing` (gain one).
function _tah_rf_step_gain(st, opening, time, h)
    envelope = _tah_rf_schedule(st)
    envelope === nothing && return nothing
    exposure = _tah_rf_exposure(envelope, time) - _tah_rf_exposure(envelope, opening)
    return exposure / _exact_rational(h)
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

# Endpoint observations use the instantaneous gain at the published clock, so
# readiness and restore reproduce the saved endpoint receipt.
function _tah_rf_instant_gain(st, time)
    envelope = _tah_rf_schedule(st)
    envelope === nothing && return nothing
    return _tah_rf_envelope_gain(envelope, time)
end

function _tah_rf_phase(st, time, step, h, elapsed, opening)
    elapsed isa _CompositeQ && _sce_q_finite(elapsed) ||
        throw(ArgumentError("annular RF elapsed exposure must be finite"))
    if st.rf_heating === nothing || step == 0
        iszero(elapsed) || throw(ArgumentError("inactive or unadvanced annular RF phase has work"))
    else
        Q = _exact_rational
        duration = Q(h)
        valid = step == 1 ? elapsed == duration : elapsed > duration
        # The global clock rounds once per positive step. Its spacing has
        # grown monotonically, and one downward ulp bounds each rounding.
        rounding = step * (Q(time) - Q(prevfloat(time)))
        valid && abs(Q(time) - elapsed) <= rounding ||
            throw(ArgumentError("annular RF exposure differs from the completed clock"))
    end
    opening isa typeof(time) || throw(ArgumentError("annular RF opening time precision differs"))
    if _tah_rf_schedule(st) === nothing || step == 0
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
    return nothing
end
