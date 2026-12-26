#!/usr/bin/env julia
# Reproduce the late profiles of Preisser et al. (2020), Figures 6 and 7
# (CC-BY-4.0, https://doi.org/10.5281/zenodo.3697360), on periodic y strips.
# Keep the original comparison to the full-width front as a control.
if !isdefined(@__MODULE__, :_oblique_campaign)
    include(joinpath(@__DIR__, "campaign.jl"))
end

function _preisser_aligned_maps(percent, directory; offline = false)
    maps = _preisser_maps(percent, directory; offline)
    name = "65deg_$(percent)perc"
    path = _preisser_file(Symbol("Fig6_$name"), directory; offline)
    B = reverse!(h5read(path, "$(name)_B_box"); dims = 1)
    return (;
        maps.x,
        maps.late,
        B,
        maps.protons,
        maps.helium,
        published = _preisser_snapshot(maps, maps.late).B,
    )
end

# Test the orientation and the age of the magnetic map before using its
# local fronts for either density. The full-width profiles all use Figure 1.
function _preisser_aligned_strips((; x, late, B, protons, helium, published), cells)
    size(B) == size(protons) == size(helium) ||
        throw(DimensionMismatch("the three maps must cover the same cells"))
    nodes, rows = size(B)
    length(x) == nodes == length(published) ||
        throw(DimensionMismatch("the coordinate and Figure 1 must span the maps"))
    1 <= cells <= rows || throw(ArgumentError("invalid transverse strip width"))
    average(a) = vec(sum(a; dims = 2)) ./ rows
    # A sequential mean of positive magnitudes incurs at most rows rounding
    # errors. Allow for rounding in both the original and the replayed mean.
    all(isapprox.(average(B), published; rtol = 2rows * eps(Float64))) ||
        error("the Figure 6 mean does not reproduce Figure 1 at time $late")
    front(field) = _oblique_front((; x, time = late, B = field))
    reference_front = front(published)
    maps = (; B, protons, helium)
    reference = map((; B = published, protons = average(protons), helium = average(helium))) do a
        _oblique_window(x, a, reference_front)
    end
    function strip(a, start)
        profile = zeros(nodes)
        for j = start:start+cells-1
            profile .+= @view a[:, mod1(j, rows)]
        end
        return profile ./ cells
    end
    results = map(1:rows) do start
        profiles = map(a -> strip(a, start), maps)
        local_front = front(profiles.B)
        function differences(origin)
            return map((; B = :B, protons = :protons, helium = :helium)) do name
                values = _oblique_window(x, profiles[name], origin)
                gap = _oblique_difference(name, values, reference[name])
                isfinite(gap) || error("nonfinite $name difference in strip $start")
                gap
            end
        end
        return (;
            start,
            local_front,
            fixed = differences(reference_front),
            aligned = differences(local_front),
        )
    end
    return (; reference_front, results)
end

function _preisser_alignment(cache, output; offline = false)
    comparisons, summary = Tuple[], Tuple[]
    for percent in (1, 10)
        maps = _preisser_aligned_maps(percent, cache; offline)
        for width in (_OBLIQUE_RUNS.base.width, _OBLIQUE_RUNS.width.width)
            cells = Int(width / _PREISSER_CELL)
            (; reference_front, results) = _preisser_aligned_strips(maps, cells)
            for row in results, mode in (:fixed, :aligned)
                push!(
                    comparisons,
                    (
                        percent,
                        maps.late,
                        width,
                        row.start,
                        reference_front,
                        row.local_front,
                        mode,
                        row[mode]...,
                    ),
                )
            end
            offsets = [r.local_front - reference_front for r in results]
            shift = sqrt(sum(abs2, offsets) / length(offsets))
            for mode in (:fixed, :aligned), name in (:B, :protons, :helium)
                gaps = [r[mode][name] for r in results]
                rms = sqrt(sum(abs2, gaps) / length(gaps))
                limit = _OBLIQUE_LIMITS[name]
                push!(
                    summary,
                    (
                        percent,
                        maps.late,
                        width,
                        shift,
                        mode,
                        name,
                        length(gaps),
                        rms,
                        maximum(gaps),
                        limit,
                        count(>(limit), gaps),
                    ),
                )
            end
        end
    end
    save(name, header, rows) = _write_csv(joinpath(output, "aligned_$name.csv"), header, rows)
    sources = [
        ("$key.h5", "$_PREISSER_URL/$key.h5/content", digest) for
        (key, digest) in pairs(merge(_PREISSER_FILES, _PREISSER_FIELD_MAPS))
    ]
    save("sources", ("file", "url", "sha256"), sources)
    axes = ("He_percent", "time", "width_di")
    save(
        "strips",
        (axes..., "first_row", "front_di", "strip_front_di", "alignment", "B", "protons", "helium"),
        comparisons,
    )
    save(
        "summary",
        (
            axes...,
            "front_shift_rms_di",
            "alignment",
            "quantity",
            "rows",
            "rms",
            "maximum",
            "limit",
            "above_limit",
        ),
        summary,
    )
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 ||
        (length(ARGS) == 3 && last(ARGS) == "--offline") ||
        error("Usage: aligned_strips.jl CACHE OUTPUT [--offline]")
    _preisser_alignment(ARGS[1], ARGS[2]; offline = length(ARGS) == 3)
end
