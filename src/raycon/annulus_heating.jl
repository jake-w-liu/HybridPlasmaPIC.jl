function _tah_ray_midpoint_stencil(mesh::ToroidalAnnulusGrid{T}, R, Z) where {T}
    Q = _exact_rational
    # Classify against the original radii without a rounded hypot at a contact.
    if _tah_shifted(mesh)
        view = _tah_radial_view(mesh, R^2, Z)
        view === nothing && return nothing
        offset, _, radius = view
        vertical = _tah_centered_vertical(mesh, Z, radius)
        radial = R - _tah_section_center_at_height(mesh, radius, vertical)
        xi = Q(offset)
        turn = _tah_material_turn(T, vertical, radial)
    else
        radial = R - Q(mesh.R0)
        vertical = Z / Q(mesh.elongation)
        radius_squared = radial^2 + vertical^2
        Q(mesh.r_inner)^2 <= radius_squared <= Q(mesh.r_outer)^2 || return nothing
        r = _sqrt_from_exact(T, radius_squared)
        xi = Q(r) - Q(mesh.r_inner)
        angle = atan(_from_exact(T, vertical), _from_exact(T, radial)) / mesh.tau
        turn = _periodic_coordinate(angle, zero(T), one(T), one(T))
    end
    return (_stencil1d(CIC(), xi / Q(mesh.dx[1])), _stencil1d(CIC(), Q(turn) / Q(mesh.dx[2])))
end

function _tah_ray_scatter_midpoint!(power, stencil, amount)
    for offset in ((1, 1), (2, 1), (1, 2), (2, 2))
        i = _stencil_node_index(stencil, size(power), offset, Val(:fold_x))
        power[i...] += amount * stencil[1][2][offset[1]] * stencil[2][2][offset[2]]
    end
    return nothing
end

function _tah_ray_midpoint!(power, mesh, R, Z, amount)
    stencil = _tah_ray_midpoint_stencil(mesh, R, Z)
    stencil === nothing && return false
    _tah_ray_scatter_midpoint!(power, stencil, amount)
    return true
end

include("annulus_resolved_deposition.jl")

"""
    raycon_annulus_heating(mesh, prob, normalized_trace; electron_species, electron_power,
        power_envelope=nothing, launch_energy=nothing, deposition=:midpoint)
    raycon_annulus_heating(mesh, units, prob; electron_species, electron_power,
        power_envelope=nothing, launch_energy=nothing, deposition=:midpoint, feedback=nothing, launch...)

Prepare a fixed axisymmetric RF source for `ToroidalAnnulusHybridPIC(...; rf_heating)`.
Supply a completed normalized `Raycon.trace_rays(units, prob; amplitude=true, ...)`
result, or trace it with the launch keywords. `electron_power` is the calibrated
power in the selected negative-charge channel, in the hybrid energy per time
unit. Each nonnegative deposition increment is placed at its poloidal midpoint
by default. On unshifted circular or elliptical meshes, `deposition=:resolved`
integrates a monotone cubic absorption profile along each chord, splitting
at both walls and the nodal rings and angles.
Power outside the annulus is reported and does not heat its electrons.

`power_envelope=(times=..., gains=...)` scales the launch power by a
nonnegative piecewise-linear gain of the simulation time. Knots are rounded to
the mesh precision and must be nonnegative and strictly increasing; the gain is
zero outside the knots. `electron_power` remains the power at gain one.

`launch_energy` optionally limits the total energy supplied to this electron
channel, including absorption outside the annulus. A nonnegative capacity
rounds to the mesh precision. Both destinations keep their original share
until the reservoir runs out, after which the source is off.

Pass `feedback=(flux_surfaces=..., blend_span=..., poloidal_samples=...,
deposition_scale=...)` with the units and launch method to trace from
the accepted opening electron profiles. In this mode `electron_power`
is the managed launch power. See `docs/RAYCON_ANNULUS_HEATING.md` for the
calibration, geometric coverage and exact partition.
"""
function raycon_annulus_heating(
    mesh::ToroidalAnnulusGrid{T},
    prob::Raycon.RayconProblem,
    normalized_trace::NamedTuple;
    electron_species::Integer,
    electron_power::Real,
    power_envelope = nothing,
    launch_energy = nothing,
    deposition = :midpoint,
) where {T}
    _tah_geometry(mesh)
    geometry = _tah_rf_geometry(mesh, deposition)
    envelope = _tah_rf_envelope(power_envelope, T)
    1 <= electron_species <= length(prob.acharge) && prob.acharge[electron_species] < 0 ||
        throw(ArgumentError("Raycon electron_species must select a negative-charge channel"))
    calibrated = _tah_initial_scalar("Raycon electron_power", electron_power, T; positive = true)
    capacity = _tah_rf_launch_energy(launch_energy, T)
    power, total, mapped =
        _tah_ray_absorption(mesh, prob, normalized_trace, electron_species, deposition)
    total > 0 || throw(ArgumentError("Raycon electron channel has no positive deposited history"))
    calibrated_power = _exact_rational(calibrated)
    scale = calibrated_power / total
    _tah_ray_power_density!(power, mesh, scale)
    return _AnnulusRFHeat{T}(
        geometry,
        power,
        Int(electron_species),
        calibrated_power,
        mapped * scale,
        envelope,
        capacity === nothing ? nothing : capacity / calibrated_power,
    )
end

function _tah_ray_absorption(mesh, prob, normalized_trace, species, deposition = :midpoint)
    power, total, mapped, _ =
        _tah_ray_absorption_ledger(mesh, prob, normalized_trace, species, false, deposition)
    return power, total, mapped
end

# trace_rays stores a cumulative ledger and absolute log power. A converted
# segment inherits the preceding cumulative dose, but starts with a new
# power. Check the dose of each chord and the running total since the split. Round
# the logs outwards to allow sub-ulp losses in the public absolute logs.
function _tah_ray_dose_limit(wave, start, stop)
    powers = wave.lnP
    dose = wave.dep::Matrix{Float64}
    initial = nextfloat(Float64(powers[start]))
    launch = exp(initial)
    if iszero(launch)
        view(dose, :, stop) == view(dose, :, start) ||
            throw(ArgumentError("Raycon deposited energy exceeds segment tube power loss"))
        return nothing
    end
    issubnormal(launch) && return _tah_ray_small_dose(wave, start, stop, initial, launch)
    # The lost power and the sum of individually representable
    # deposits can both exceed floatmax. In that range compare
    # fractions, scaling each channel before summing.
    scaled = launch > floatmax(Float64) / 2
    scale = scaled ? exp(-initial / 2) : 1.0
    allowance = 8size(dose, 1)
    opening = initial
    for k = (start+1):stop
        current = Float64(powers[k])
        closing = prevfloat(current)
        fraction = -expm1(min(0.0, prevfloat(closing - initial)))
        loss = scaled ? fraction : fraction * launch
        energy = exp(opening)
        large = energy > floatmax(Float64) / 2
        factor = large ? exp(-opening / 2) : 1.0
        absorbed = increment = 0.0
        for j in axes(dose, 1)
            # A species cannot spend another species' rounding allowance.
            final = dose[j, k]
            margin = allowance * eps(final)
            # Even when adding to a large inherited balance, rounding
            # cannot move a channel by more than twice the full launch.
            final - dose[j, start] > 2launch &&
                throw(ArgumentError("Raycon deposited energy exceeds segment tube power loss"))
            amount = final - dose[j, start] - margin
            gain = final - dose[j, k-1] - margin
            amount > 0 && (absorbed += scaled ? (amount * scale) * scale : amount)
            gain > 0 && (increment += large ? (gain * factor) * factor : gain)
        end
        absorbed <= loss + allowance * eps(loss) ||
            throw(ArgumentError("Raycon deposited energy exceeds segment tube power loss"))
        # A channel can omit some absorption, but a later chord
        # cannot spend that unrecorded loss at a different location.
        if k > start + 1 && increment > 0
            change = -expm1(min(0.0, prevfloat(closing - opening)))
            available = large ? change : change * energy
            excess = increment - available
            increment <= available + allowance * eps(available) ||
                _tah_ray_booked_roundoff(wave, start, k, opening, fraction, factor, excess) ||
                throw(ArgumentError("Raycon deposited energy exceeds segment tube power loss"))
        end
        opening = nextfloat(current)
    end
    return nothing
end

# A subnormal launch can contain only a few units of 2^-1074. An
# allowance of several eps per species then exceeds the entire launch.
# Convert to those units before subtracting half a unit for rounding
# each cumulative fraction times the represented launch. Adding a large
# inherited dose can round once more. On the unit grid addition is exact.
function _tah_ray_small_gain(final, before, endpoints)
    final <= before && return 0.0
    gain = ldexp(final - before, 1074)
    isfinite(gain) || return Inf
    gap = ldexp(final - prevfloat(final), 1074)
    error = gap == 1 ? 0.5 : (gap + 1) / 2
    return max(0.0, gain - endpoints * error)
end

function _tah_ray_small_dose(wave, start, stop, initial::Float64, launch::Float64)
    dose = wave.dep::Matrix{Float64}
    units = ldexp(launch, 1074)
    lower = prevfloat(Float64(wave.lnP[start]))
    opening = initial
    for k = (start+1):stop
        closing = prevfloat(Float64(wave.lnP[k]))
        loss = units * -expm1(min(0.0, prevfloat(closing - initial)))
        power = units * exp(min(0.0, nextfloat(opening - lower)))
        available = power * -expm1(min(0.0, prevfloat(closing - opening)))
        absorbed = increment = 0.0
        for j in axes(dose, 1)
            final = dose[j, k]
            absorbed += _tah_ray_small_gain(final, dose[j, start], 1)
            increment += _tah_ray_small_gain(final, dose[j, k-1], 2)
        end
        # The native solver subtracts the preceding sum from cumulative
        # loss. Bound subtraction error in the same units as that loss.
        margin = 8size(dose, 1) * eps(loss)
        absorbed <= loss + margin && increment <= available + margin ||
            throw(ArgumentError("Raycon deposited energy exceeds segment tube power loss"))
        opening = nextfloat(Float64(wave.lnP[k]))
    end
    return nothing
end

# _book_deposition! subtracts the earlier sum from a rounded cumulative
# loss. If a different species takes the next increment, its own small
# cumulative dose need not contain that subtraction's rounding error.
# Allow only segment-scale arithmetic error, and only if the previous
# doses can account for the previous loss. Exclude all pre-split work.
function _tah_ray_booked_roundoff(wave, start, k, opening, fraction, factor, excess)
    dose = wave.dep::Matrix{Float64}
    allowance = 8size(dose, 1)
    initial = Float64(wave.lnP[start])
    launch = exp(initial)
    isfinite(launch) || return false
    margin = allowance * eps(fraction * launch)
    excess <= (margin * factor) * factor || return false
    lower = prevfloat(initial)
    loss = -expm1(min(0.0, nextfloat(opening - lower))) * exp(lower)
    prior = 0.0
    for j in axes(dose, 1)
        held = dose[j, k-1]
        prior += held - dose[j, start] + allowance * eps(held)
    end
    return loss <= prior + allowance * eps(loss)
end

# A transmitted ray can omit its power history while inheriting a
# finite launch bound from a logged ancestor. Subtract only the dose
# since the last split. All species must be nondecreasing, so the final
# dose bounds every earlier one. Split the exponential in two to keep
# the fraction representable even if the power overflows.
function _tah_ray_unlogged_remainder(wave, start, stop, limit)
    (limit === nothing || start == stop || !isfinite(limit)) && return limit
    initial = nextfloat(limit)
    scale = exp(-initial / 2)
    dose = wave.dep::Matrix{Float64}
    launch = exp(initial)
    if iszero(launch)
        view(dose, :, stop) == view(dose, :, start) ||
            throw(ArgumentError("Raycon deposition exceeds inherited split power"))
        return limit
    end
    fraction = 0.0
    for j in axes(dose, 1)
        final, before = dose[j, stop], dose[j, start]
        if issubnormal(launch)
            fraction += _tah_ray_small_gain(final, before, 1) / ldexp(launch, 1074)
            continue
        end
        final - before > 2launch &&
            throw(ArgumentError("Raycon deposition exceeds inherited split power"))
        amount = final - before - 8eps(final)
        amount > 0 && (fraction += (amount * scale) * scale)
    end
    # Round down the share already spent to allow for normalization
    # and summation. Unobserved attenuation can only lower the limit.
    spent = fraction - 8size(dose, 1) * eps(fraction)
    spent <= 1 || throw(ArgumentError("Raycon deposition exceeds inherited split power"))
    spent > 0 || return limit
    return min(limit, nextfloat(initial + nextfloat(log1p(-spent))))
end

# The adaptive solve advances a nonincreasing log power between
# conversions. A Maslov stop counts as absorption only once the
# remaining power fraction of this segment is at most eps().
function _tah_ray_segment_power(wave, start, stop, limit = nothing)
    # Even a prescribed profile without tube powers must advance beyond
    # the launch or latest conversion before it can stop on absorption.
    absorbed = wave.status === :absorbed && stop == length(wave.sigma)
    absorbed &&
        start >= stop &&
        !Raycon._legacy_branches() &&
        throw(ArgumentError("Raycon absorbed branch must advance before stopping"))
    hasproperty(wave, :lnP) || return _tah_ray_unlogged_remainder(wave, start, stop, limit)
    powers = wave.lnP
    # Old feedback receipts can predate the rejection of increasing
    # power. Replay still requires an exact historical map and shares.
    Raycon._legacy_branches() && return powers[stop]
    for k = (start+1):stop
        powers[k] <= powers[k-1] ||
            throw(ArgumentError("Raycon tube power increased between conversions"))
    end
    # A prescribed standalone profile has its own scale.
    limit === nothing || _tah_ray_dose_limit(wave, start, stop)
    if absorbed
        powers[stop] <= powers[start] + log(eps()) ||
            throw(ArgumentError("Raycon absorbed branch retained power above the stop limit"))
    end
    return powers[stop]
end

# All three solver flags can survive an edit to the supplied coefficients.
# Recompute the transmission and the converted power from the same coupling.
function _tah_ray_split_power(split::Raycon.RayconConversion)
    eta2 = split.eta2
    isfinite(eta2) && eta2 >= 0 && split.tau == exp(-π * eta2) && isfinite(split.beta) ||
        throw(ArgumentError("invalid Raycon split power coefficients"))
    # The historical complex gamma quotient had different rounding.
    Raycon._legacy_branches() && return nothing
    # Allow for sqrt, multiplying by a unit phasor and squaring its norm.
    target = -expm1(-2π * eta2)
    abs(abs2(split.beta) - target) <= 8eps(target) ||
        throw(ArgumentError("Raycon split power coefficients do not conserve tube power"))
    return nothing
end

function _tah_ray_zero_child(wave)
    all(iszero, wave.dep::Matrix{Float64}) &&
        (!hasproperty(wave, :lnP) || first(wave.lnP) == -Inf) ||
        throw(ArgumentError("Raycon split power cannot revive an extinguished branch"))
    return nothing
end

# trace_rays queues one transmitted child per conversion, in the same
# order. Losing a child and its matching amplitude leaves the two arrays
# equally long but changes both the deposited power and its calibration.
function _tah_ray_conversion_tree(rays, conversions, amplitude)
    conversions isa AbstractVector && length(conversions) == length(rays) - 1 ||
        throw(ArgumentError("Raycon heating requires one transmitted ray per conversion"))
    Base.require_one_based_indexing(conversions)
    previous, time = 0, 0.0
    restarts = 0
    segments = fill((start = 1, limit = Inf), length(rays))
    for (j, event) in enumerate(conversions)
        child = rays[j+1]
        hasproperty(event, :ray) &&
            event.ray isa Int &&
            1 <= event.ray <= j &&
            hasproperty(child, :parent) &&
            child.parent == event.ray &&
            hasproperty(event, :sigma) &&
            event.sigma isa Float64 &&
            hasproperty(event, :conversion) &&
            event.conversion isa Raycon.RayconConversion &&
            Raycon.is_valid(event.conversion) ||
            throw(ArgumentError("invalid Raycon conversion or transmitted parent"))
        p, t, split = event.ray::Int, event.sigma::Float64, event.conversion
        _tah_ray_split_power(split)
        parent = rays[p]
        hasproperty(parent, :sigma) &&
            hasproperty(child, :sigma) &&
            (p > previous || (p == previous && t > time)) &&
            first(parent.sigma) < t == first(child.sigma) &&
            ntuple(d -> child.y[d, 1], Val(4)) == split.transmitted ||
            throw(ArgumentError("Raycon transmitted ray differs from its conversion"))
        incident = searchsortedfirst(parent.sigma, t)
        incident <= length(parent.sigma) &&
            parent.sigma[incident] == t &&
            ntuple(d -> parent.y[d, incident], Val(4)) == split.incoming ||
            throw(ArgumentError("Raycon incident ray differs from its conversion"))
        # The continuation stays at the incoming phase-space point.
        # Editing both the split and the amplitude restart can otherwise
        # move an absorbing chord. A geometric restart repeats that point.
        continuation = searchsortedlast(parent.sigma, t)
        split.converted == split.incoming &&
            ntuple(d -> parent.y[d, continuation], Val(4)) == split.incoming ||
            throw(ArgumentError("Raycon converted ray differs from its incident point"))
        # The transmitted root lies along incoming + f (saddle - incoming)
        # with f > 1. Normalization and rounding preserve coordinate order.
        if !Raycon._legacy_transmission_replay[] && !Raycon._legacy_branches()
            for d = 1:4
                a, b, c = split.incoming[d], split.saddle[d], split.transmitted[d]
                (a <= b <= c || a >= b >= c) ||
                    throw(ArgumentError("Raycon transmitted ray lies before its saddle"))
            end
        end
        previous, time = p, t
        origin, wave = amplitude[p], amplitude[j+1]
        if wave.status === :parent_absorbed
            origin.status === :parent_absorbed ||
                last(origin.sigma) <= t ||
                throw(ArgumentError("Raycon child was born before parent absorption"))
            continue
        end
        # Earlier drivers stopped exactly at a final split without
        # appending the converted sample. Only replay uses that policy.
        Raycon._old_ray_intervals() && last(parent.sigma) == t && continue
        # Amplitude transport uses its own adaptive grid up to the
        # split, then restarts at the converted point with the old dose.
        dose = origin.dep::Matrix{Float64}
        restart = searchsortedlast(origin.sigma::Vector{Float64}, t)
        restart >= 2 &&
            origin.sigma[restart] == t &&
            t - origin.sigma[restart-1] <= 16eps(t) &&
            ntuple(d -> origin.y[d, restart], Val(4)) == split.converted &&
            view(dose, :, restart) == view(dose, :, restart - 1) ||
            throw(ArgumentError("Raycon converted amplitude differs from its split"))
        restarts += origin.sigma[restart-1] == t
        segment = segments[p]
        # Carry the remaining power bound across omitted histories on
        # both outgoing branches. The initial Inf means unknown.
        incoming = _tah_ray_segment_power(origin, segment.start, restart - 1, segment.limit)
        recorded = hasproperty(origin, :lnP)
        decrement, fraction = 2π * split.eta2, abs2(split.beta)
        transmitted = isinf(decrement) ? -Inf : incoming - decrement
        converted = iszero(fraction) ? -Inf : incoming + log(fraction)
        if recorded
            origin.lnP[restart] == converted &&
                (!hasproperty(wave, :lnP) || first(wave.lnP) == transmitted) ||
                throw(ArgumentError("Raycon split power differs from the incident wave"))
        elseif hasproperty(wave, :lnP) && first(wave.lnP) > transmitted
            throw(ArgumentError("Raycon split power exceeds the available incident power"))
        end
        # A child with zero launch power cannot absorb or transmit energy,
        # even when one or several generations omit their power histories.
        transmitted == -Inf && _tah_ray_zero_child(wave)
        if converted == -Inf
            view(dose, :, restart) == view(dose, :, size(dose, 2)) ||
                throw(ArgumentError("Raycon split power cannot heat a zero converted branch"))
        end
        if !hasproperty(wave, :lnP)
            segments[j+1] = (start = 1, limit = Float64(transmitted, RoundUp))
        end
        limit = recorded ? Inf : Float64(converted, RoundUp)
        segments[p] = (start = restart, limit = limit)
    end
    if !isempty(conversions)
        # All geometric branches target one span. Its exact value is
        # absent from the result. Each end can differ by the solver
        # floor of 16 spacings, including at a power-of-two boundary.
        latest = maximum(ray -> last(ray.sigma), rays)
        for ray in rays
            _tah_ray_span(ray, latest)
        end
    end
    # Even if a child and its conversion record both disappear, the
    # incident transport still has a repeated sample at the split.
    for (i, wave) in enumerate(amplitude)
        wave.status === :parent_absorbed && continue
        segment = segments[i]
        times = wave.sigma::Vector{Float64}
        _tah_ray_segment_power(wave, segment.start, length(times), segment.limit)
        for k = 2:length(times)
            restarts -= times[k-1] == times[k]
        end
    end
    iszero(restarts) || throw(ArgumentError("unmatched amplitude restart in Raycon trace"))
    return nothing
end

function _tah_ray_span(ray, latest, spacings = 32)
    ray.status === :end_of_span &&
        latest - last(ray.sigma) > spacings * eps(latest) &&
        throw(ArgumentError("Raycon geometric branches disagree on the end of span"))
    return nothing
end

# Without a conversion list, the parent indices still identify rays of
# one launch. Collect a lower bound on its geometric endpoint, then
# compare its completed branches. Unlinked launches have separate spans.
function _tah_ray_linked_spans!(latest, rays, amplitude)
    fill!(latest, -Inf)
    for i in reverse(eachindex(rays))
        ray, wave = rays[i], amplitude[i]
        if hasproperty(ray, :sigma)
            latest[i] = max(latest[i], last(ray.sigma))
        elseif wave.status !== :parent_absorbed
            # Without geometry, allow for the amplitude integrator's
            # final step floor. Launch is still a known geometric time.
            times = wave.sigma::Vector{Float64}
            floor = 16eps(max(abs(first(times)), abs(last(times))))
            latest[i] = max(latest[i], first(times), last(times) - floor)
        end
        if i > 1 && hasproperty(ray, :parent)
            p = ray.parent
            latest[p] = max(latest[p], latest[i])
        end
    end
    for (i, ray) in enumerate(rays)
        if i > 1 && hasproperty(ray, :parent)
            latest[i] = latest[ray.parent]
        end
        if hasproperty(ray, :sigma)
            _tah_ray_span(ray, latest[i])
        elseif ray.status === :end_of_span
            # A completed amplitude solve provides the missing endpoint
            # up to one more final step floor.
            _tah_ray_span(amplitude[i], latest[i], 32 + 16)
        end
    end
    return nothing
end

# A child of an absorbed parent has no amplitude launch. Propagate
# the earliest possible birth across any missing geometric histories.
function _tah_ray_unpowered_times!(earliest, rays, amplitude)
    for (i, ray) in enumerate(rays)
        amplitude[i].status === :parent_absorbed || continue
        bound = -Inf
        if hasproperty(ray, :parent)
            p = ray.parent
            source, origin = rays[p], amplitude[p]
            bound = origin.status === :absorbed ? last(origin.sigma) : earliest[p]
            hasproperty(ray, :sigma) &&
                hasproperty(source, :sigma) &&
                first(ray.sigma) > last(source.sigma) &&
                throw(ArgumentError("Raycon unpowered child lies outside its parent span"))
        end
        if hasproperty(ray, :sigma)
            first(ray.sigma) >= bound ||
                throw(ArgumentError("Raycon child was born before parent absorption"))
            bound = first(ray.sigma)
        end
        earliest[i] = bound
    end
    return nothing
end

function _tah_ray_powered_parent(rays, i, amplitude)
    ray = rays[i]
    hasproperty(ray, :parent) || return nothing
    parent = ray.parent
    parent isa Integer && !(parent isa Bool) && (i == 1 ? iszero(parent) : 1 <= parent < i) ||
        throw(ArgumentError("invalid Raycon parent index"))
    i == 1 && return nothing
    origin = amplitude[parent]
    hasproperty(origin, :status) && origin.status !== :parent_absorbed ||
        throw(ArgumentError("Raycon ray carries power after parent absorption"))
    # The amplitude launch gives the child's birth even when the
    # optional geometric sampling grid is absent.
    birth = first(amplitude[i].sigma)
    birth >= first(origin.sigma) || throw(ArgumentError("Raycon child was born before its parent"))
    origin.status === :absorbed &&
        birth > last(origin.sigma) &&
        throw(ArgumentError("Raycon ray carries power after parent absorption"))
    # A conversion has to occur on the parent's geometric trajectory
    # and before the amplitude leaves the plasma. The amplitude can miss
    # the last conversion by the final step floor on earlier traces.
    source = rays[parent]
    stop = last(origin.sigma)
    floor = 16eps(max(abs(first(origin.sigma)), abs(stop), abs(birth)))
    (!hasproperty(source, :sigma) || birth <= last(source.sigma)) && birth - stop <= floor ||
        throw(ArgumentError("Raycon child was born after its parent ended"))
    return nothing
end

# With parent indices alone the transmission fraction is unknown.
# Use the last available power at or before birth as an upper bound,
# taking the incident sample at a repeated time.
function _tah_ray_inherited_power!(limits, ray, i, amplitude)
    i > 1 && hasproperty(ray, :parent) || return nothing
    p = Int(ray.parent)
    origin, wave = amplitude[p], amplitude[i]
    limit = limits[p]
    if hasproperty(origin, :lnP)
        birth = first(wave.sigma::Vector{Float64})
        times = origin.sigma::Vector{Float64}
        k = searchsortedfirst(times, birth)
        if k > length(times) || times[k] > birth
            k -= 1
        end
        limit = origin.lnP[k]
    end
    if limit == -Inf
        _tah_ray_zero_child(wave)
    elseif hasproperty(wave, :lnP) && first(wave.lnP) > limit
        throw(ArgumentError("Raycon split power exceeds the available incident power"))
    end
    limits[i] = Float64(limit, RoundUp)
    return nothing
end

function _tah_ray_absorption_paths(normalized_trace, species_count)
    hasproperty(normalized_trace, :rays) && hasproperty(normalized_trace, :amplitude) ||
        throw(ArgumentError("RF heating requires normalized Raycon rays with amplitude transport"))
    rays = get(normalized_trace, :rays, nothing)
    amplitude = get(normalized_trace, :amplitude, nothing)
    rays isa AbstractVector &&
        amplitude isa AbstractVector &&
        !isempty(rays) &&
        length(rays) == length(amplitude) ||
        throw(ArgumentError("RF heating requires one amplitude trajectory per ray"))
    Base.require_one_based_indexing(rays, amplitude)
    standalone = !hasproperty(normalized_trace, :conversions)
    limits = standalone && length(rays) > 1 ? fill(Inf, length(rays)) : nothing
    # A ray born after its parent was absorbed carries no power and no history.
    first_path = first(amplitude)
    hasproperty(first_path, :status) &&
        first_path.status === :parent_absorbed &&
        throw(ArgumentError("the Raycon launch ray cannot have an absorbed parent"))
    for (i, (ray, transport)) in enumerate(zip(rays, amplitude))
        # The geometric ray and its amplitude solve take independent
        # adaptive steps. Check the geometry on its own sampling grid.
        if hasproperty(ray, :sigma) || hasproperty(ray, :y)
            hasproperty(ray, :sigma) &&
                hasproperty(ray, :y) &&
                ray.sigma isa Vector{Float64} &&
                ray.y isa Matrix{Float64} &&
                !isempty(ray.sigma) &&
                size(ray.y) == (4, length(ray.sigma)) &&
                all(isfinite, ray.sigma) &&
                issorted(ray.sigma) &&
                all(isfinite, ray.y) || throw(ArgumentError("invalid Raycon geometric samples"))
        end
        if !hasproperty(transport, :status) || transport.status !== :parent_absorbed
            _tah_ray_absorption_history(ray, transport, species_count)
            _tah_ray_powered_parent(rays, i, amplitude)
            limits === nothing || _tah_ray_inherited_power!(limits, ray, i, amplitude)
            if standalone && (hasproperty(transport, :lnP) || transport.status === :absorbed)
                # Standalone histories have no event list. A repeated σ
                # separates two segments with independent power scales.
                start = 1
                for k = 2:length(transport.sigma)
                    transport.sigma[k] == transport.sigma[k-1] || continue
                    _tah_ray_segment_power(transport, start, k - 1)
                    start = k
                end
                _tah_ray_segment_power(transport, start, length(transport.sigma))
            end
            continue
        end
        hasproperty(ray, :parent) &&
            ray.parent == 0 &&
            throw(ArgumentError("the Raycon launch ray cannot have an absorbed parent"))
        for key in (:sigma, :y, :W, :lnE2, :lnP, :phase, :dep, :inkspace)
            hasproperty(transport, key) || continue
            history = getproperty(transport, key)
            history isa AbstractArray && isempty(history) ||
                throw(ArgumentError("a Raycon ray with an absorbed parent must have no history"))
        end
        if hasproperty(transport, :nmaslov)
            transport.nmaslov isa Integer && iszero(transport.nmaslov) ||
                throw(ArgumentError("invalid Raycon Maslov switch count on an unpowered ray"))
        end
        # A synthetic status-only entry can mark a zero-power branch
        # without supplying geometry. A geometric trace still has to
        # finish, even if its amplitude history is empty.
        hasproperty(ray, :status) && (
            ray.status in (:end_of_span, :left_domain) ||
            (ray.status === :parent_absorbed && !hasproperty(ray, :sigma))
        ) || throw(ArgumentError("RF heating requires a complete geometric ray"))
        if hasproperty(ray, :parent)
            parent = ray.parent
            parent isa Integer &&
                !(parent isa Bool) &&
                1 <= parent < i &&
                hasproperty(amplitude[parent], :status) &&
                amplitude[parent].status in (:absorbed, :parent_absorbed) ||
                throw(ArgumentError("a Raycon ray names a parent that was not absorbed"))
        end
    end
    if limits !== nothing
        # All parents precede their children. Reuse the power scratch
        # for the two time bounds on standalone histories.
        _tah_ray_unpowered_times!(limits, rays, amplitude)
        _tah_ray_linked_spans!(limits, rays, amplitude)
    end
    hasproperty(normalized_trace, :conversions) &&
        _tah_ray_conversion_tree(rays, normalized_trace.conversions, amplitude)
    return Iterators.filter(wave -> wave.status !== :parent_absorbed, amplitude)
end

function _tah_ray_absorption_history(ray, transport, species_count)
    all(key -> hasproperty(transport, key), (:sigma, :y, :dep, :status)) &&
        hasproperty(ray, :status) &&
        ray.status in (:end_of_span, :left_domain) &&
        transport.status in (:end_of_span, :left_domain, :absorbed) ||
        throw(ArgumentError("RF heating requires a complete ray and amplitude result"))
    sigma, y, dep = transport.sigma, transport.y, transport.dep
    sigma isa Vector{Float64} &&
        y isa Matrix{Float64} &&
        dep isa Matrix{Float64} &&
        !isempty(sigma) &&
        size(y) == (4, length(sigma)) &&
        size(dep) == (species_count, length(sigma)) &&
        all(isfinite, sigma) &&
        all(isfinite, y) &&
        all(isfinite, dep) ||
        throw(ArgumentError("invalid Raycon trajectory or deposition history"))
    # The two adaptive grids coincide at launch, including a transmitted
    # ray's birth. A reordered amplitude array can otherwise pass unnoticed.
    if hasproperty(ray, :sigma)
        first(sigma) == first(ray.sigma) && view(y, :, 1) == view(ray.y, :, 1) ||
            throw(ArgumentError("Raycon amplitude launch differs from its geometric ray"))
        # The second pass targets the geometric endpoint. It may stop
        # earlier at the plasma edge or on absorption. An end-of-span
        # result must be within the integrator's final step floor.
        target = last(ray.sigma)
        gap = target - last(sigma)
        floor = 16eps(max(abs(first(ray.sigma)), abs(target)))
        # Separate single-ray solves can find the plasma edge on either
        # side of one another. A trace_rays pass targets the geometric end.
        independent_edge =
            !hasproperty(ray, :parent) &&
            ray.status === :left_domain &&
            transport.status === :left_domain
        independent_edge ||
            (gap >= -floor && (transport.status !== :end_of_span || gap <= floor)) ||
            throw(ArgumentError("Raycon amplitude span differs from its geometric ray"))
    end
    # Prescribed profiles can supply just the deposition history. When
    # given a full transport record, only the logs of a zero wave may
    # have a nonfinite value.
    for key in (:W, :phase, :lnE2, :lnP)
        hasproperty(transport, key) || continue
        values = getproperty(transport, key)
        shape = key === :W ? (3, length(sigma)) : (length(sigma),)
        logarithm = key in (:lnE2, :lnP)
        values isa AbstractArray{<:Real} &&
            size(values) == shape &&
            all(x -> isfinite(x) || (logarithm && x == -Inf), values) ||
            throw(ArgumentError("invalid Raycon amplitude samples"))
    end
    if hasproperty(transport, :lnP)
        extinct = false
        for (j, power) in enumerate(transport.lnP)
            if extinct
                power == -Inf && view(dep, :, j) == view(dep, :, j - 1) ||
                    throw(ArgumentError("a zero-power Raycon wave cannot regain or deposit power"))
            end
            extinct = power == -Inf
        end
    end
    flags = nothing
    if hasproperty(transport, :inkspace)
        flags = transport.inkspace
        flags isa AbstractVector{Bool} && axes(flags) == axes(sigma) && !first(flags) ||
            throw(ArgumentError("invalid Raycon amplitude representation flags"))
    end
    if flags !== nothing || hasproperty(transport, :nmaslov)
        # Each accepted step can switch once. A converted continuation
        # restarts in position space at the same sigma. That reset does
        # not count toward the sum of the individual segments' switches.
        steps = switches = 0
        for j = 2:length(sigma)
            if sigma[j] == sigma[j-1]
                flags !== nothing &&
                    flags[j] &&
                    throw(ArgumentError("invalid Raycon amplitude representation flags"))
                continue
            end
            steps += 1
            flags === nothing || (switches += flags[j] != flags[j-1])
        end
        if hasproperty(transport, :nmaslov)
            n = transport.nmaslov
            n isa Integer && 0 <= n <= steps && (flags === nothing || switches == n) ||
                throw(ArgumentError("invalid Raycon Maslov switch count"))
        end
    end
    return nothing
end

function _tah_ray_absorption_ledger(
    mesh,
    prob,
    normalized_trace,
    species,
    all_species,
    deposition = :midpoint,
)
    Q = _exact_rational
    power = zeros(_CompositeQ, mesh.n[1], mesh.n[2])
    total = mapped = other = zero(_CompositeQ)
    for transport in _tah_ray_absorption_paths(normalized_trace, length(prob.acharge))
        sigma, y, dep = transport.sigma, transport.y, transport.dep
        iszero(dep[species, 1]) ||
            throw(ArgumentError("invalid Raycon selected deposition history"))
        for k = 2:length(sigma)
            change = Q(dep[species, k]) - Q(dep[species, k-1])
            sigma[k] >= sigma[k-1] && change >= 0 && (sigma[k] > sigma[k-1] || iszero(change)) ||
                throw(ArgumentError("Raycon heating requires ordered, nondecreasing absorption"))
            iszero(change) && continue
            all(j -> y[1, j] > 0, (k - 1, k)) ||
                throw(ArgumentError("Raycon absorbing segment has nonpositive major radius"))
            total += change
            if deposition === :resolved
                mapped += _tah_ray_resolved!(power, mesh, sigma, y, dep, species, k, change)
                continue
            end
            R = (Q(y[1, k-1]) + Q(y[1, k])) / 2
            Z = (Q(y[2, k-1]) + Q(y[2, k])) / 2
            _tah_ray_midpoint!(power, mesh, R, Z, change) && (mapped += change)
        end
        # All channels must be admissible, including those outside this
        # receiver's budget. Only multi-ion launches charge other species.
        amount = _tah_ray_other_absorption(sigma, y, dep, species)
        all_species && (other += amount)
    end
    sum(power) == mapped || throw(ArgumentError("Raycon annular CIC weights lost power"))
    return power, total, mapped, other
end

function _tah_ray_other_absorption(sigma, y, dep, selected)
    Q = _exact_rational
    other = zero(_CompositeQ)
    for species in axes(dep, 1)
        species == selected && continue
        iszero(dep[species, 1]) ||
            throw(ArgumentError("Raycon absorption history must start at zero"))
        for k = 2:length(sigma)
            before, after = dep[species, k-1], dep[species, k]
            after >= before &&
                (after == before || (sigma[k] > sigma[k-1] && min(y[1, k-1], y[1, k]) > 0)) ||
                throw(
                    ArgumentError(
                        "Raycon heating requires an admitted absorption history for every species",
                    ),
                )
        end
        other += Q(dep[species, end])
    end
    return other
end

function _tah_ray_power_density!(power, mesh, scale)
    for I in CartesianIndices(power)
        ring_volume = mesh.n[3] * _tah_volume(mesh, CartesianIndex(I[1], I[2], 1))
        power[I] *= scale / ring_volume
    end
    return power
end

function raycon_annulus_heating(
    mesh::ToroidalAnnulusGrid{T},
    units::PlasmaUnits,
    prob::Raycon.RayconProblem;
    electron_species::Integer,
    electron_power::Real,
    power_envelope = nothing,
    launch_energy = nothing,
    feedback = nothing,
    deposition = :midpoint,
    launch...,
) where {T}
    geometry = _tah_rf_geometry(mesh, deposition)
    if feedback !== nothing
        return _tah_raycon_feedback(
            mesh,
            units,
            prob,
            feedback,
            (; launch...);
            electron_species,
            electron_power,
            power_envelope,
            launch_energy,
            geometry,
        )
    end
    # Validate the prescribed power and reservoir before starting a trace.
    _tah_initial_scalar("Raycon electron_power", electron_power, T; positive = true)
    _tah_rf_envelope(power_envelope, T)
    _tah_rf_launch_energy(launch_energy, T)
    traced = Raycon.trace_rays(units, prob; launch..., amplitude = true)
    return raycon_annulus_heating(
        mesh,
        prob,
        traced;
        electron_species,
        electron_power,
        power_envelope,
        launch_energy,
        deposition,
    )
end

include("annulus_feedback.jl")
include("annulus_ion_heating.jl")
