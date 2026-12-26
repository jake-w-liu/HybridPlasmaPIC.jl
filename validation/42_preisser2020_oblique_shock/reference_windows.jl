#!/usr/bin/env julia
# How much do the published profiles change with shock age and transverse
# averaging width? These controls never enter the gates of cases 42 or 46.
if !isdefined(@__MODULE__, :_oblique_campaign)
    include(joinpath(@__DIR__, "campaign.jl"))
end

# Nine magnetic snapshots at the original ages and another nine centred
# on the single late density output, with a separate front at every time.
function _preisser_field_windows(maps)
    times = _OBLIQUE_TIMES
    late_times = times .+ (maps.late - (first(times) + last(times)) / 2)
    early, late = map((times, late_times)) do ages
        _oblique_means([_preisser_snapshot(maps, t) for t in ages])
    end
    gap = _oblique_difference(:B, late.profiles.B, early.profiles.B)
    return (; early, late, late_times, gap)
end

# Every starting y row contributes one periodic strip. Only the full-width
# magnetic field is available. Hold its front fixed for all strips and the
# full-width density. With that choice interpolation and averaging commute.
function _preisser_strip_errors(name, x, density, front, cells)
    rows = size(density, 2)
    1 <= cells <= rows || throw(ArgumentError("invalid transverse strip width"))
    reference = _oblique_window(x, vec(sum(density; dims = 2)) ./ rows, front)
    aligned = stack(v -> _oblique_window(x, v, front), eachcol(density))
    return map(1:rows) do start
        profile = zeros(length(_OBLIQUE_WINDOW))
        for k = start:start+cells-1
            profile .+= @view aligned[:, mod1(k, rows)]
        end
        _oblique_difference(name, profile ./ cells, reference)
    end
end

function _preisser_windows(cache, output; offline = false)
    fields, profiles, strips, summary = Any[], Any[], Any[], Any[]
    for percent in (1, 10)
        maps = _preisser_maps(percent, cache; offline)
        (; early, late, late_times, gap) = _preisser_field_windows(maps)
        values = (
            percent,
            first(late_times),
            last(late_times),
            early.speed,
            late.speed,
            early.behind,
            late.behind,
            early.peak,
            late.peak,
            gap,
        )
        push!(fields, values)
        for (x, a, b) in zip(_OBLIQUE_WINDOW, early.profiles.B, late.profiles.B)
            push!(profiles, (percent, x, a, b))
        end
        front = _oblique_front(_preisser_snapshot(maps, maps.late))
        for ion in (:protons, :helium),
            width in (_OBLIQUE_RUNS.base.width, _OBLIQUE_RUNS.width.width)

            cells = Int(width / _PREISSER_CELL)
            errors = _preisser_strip_errors(ion, maps.x, maps[ion], front, cells)
            all(isfinite, errors) || error("nonfinite $ion strip difference")
            for (start, gap) in enumerate(errors)
                push!(strips, (percent, ion, width, start, gap))
            end
            limit = _OBLIQUE_LIMITS[ion]
            rms = sqrt(sum(abs2, errors) / length(errors))
            row = (length(errors), rms, maximum(errors), limit, count(>(limit), errors))
            push!(summary, (percent, ion, width, row...))
        end
    end
    save(name, header, data) = _write_csv(joinpath(output, "$name.csv"), header, data)
    sources = [
        ("$key.h5", "$_PREISSER_URL/$key.h5/content", digest) for
        (key, digest) in pairs(_PREISSER_FILES)
    ]
    save("sources", ("file", "url", "sha256"), sources)
    labels = ("He_percent", "late_start", "late_end", "speed_early", "speed_late")
    quantities = ("behind_early", "behind_late", "peak_early", "peak_late", "relative_B_error")
    save("fields", (labels..., quantities...), fields)
    save("profiles", ("He_percent", "x_from_front_di", "B_early", "B_late"), profiles)
    labels = ("He_percent", "species", "width_di")
    save("strips", (labels..., "first_row", "relative_error"), strips)
    save("summary", (labels..., "rows", "rms", "maximum", "limit", "above_limit"), summary)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 ||
        (length(ARGS) == 3 && last(ARGS) == "--offline") ||
        error("Usage: reference_windows.jl CACHE OUTPUT [--offline]")
    _preisser_windows(ARGS[1], ARGS[2]; offline = length(ARGS) == 3)
end
