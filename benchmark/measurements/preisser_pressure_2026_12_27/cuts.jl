# Derived profiles from Preisser et al. (2020), Figures 1, 6, 7 and 8.
# https://doi.org/10.5281/zenodo.3697360, CC BY 4.0. See README.md for units.
module PreisserCuts

const case42 = joinpath(@__DIR__, "..", "..", "..", "validation", "42_preisser2020_oblique_shock")
include(joinpath(case42, "published.jl"))
include(joinpath(case42, "shock.jl"))

const digests = (
    Fig8_65deg_1perc_Instability_analysis = "c765d919f63a3760028d7c42db91651d384bf828e986013c1ba6a53aa81d3583",
    Fig8_65deg_10perc_Instability_analysis = "55b6deb10aa908bf7265458023a8cb69218c906cbecaf1748e2c4b313271f323",
)

function figure8(name, cache, offline)
    key = Symbol("Fig8_$(name)_Instability_analysis")
    path = joinpath(cache, "$key.h5")
    function check(file)
        bytes2hex(open(sha256, file)) == digests[key] || error("incorrect SHA-256 for $file")
    end
    if !isfile(path)
        offline && error("missing Figure 8 file $path")
        mkpath(cache)
        download() = Downloads.download("$_PREISSER_URL/$key.h5/content"; timeout = 600)
        retryable(_, problem) = problem isa Downloads.RequestError
        partial = retry(download; delays = (10, 30, 60, 120), check = retryable)()
        check(partial)
        mv(partial, path)
    end
    check(path)
    return h5open(path) do file
        function profile(key)
            values = read(file[key])
            size(values) == (1000, 1) || error("unexpected shape for $key")
            all(isfinite, values) || error("nonfinite $key")
            return reverse!(vec(values))
        end
        B = profile("MagneticField/Bmag")
        components = map(c -> profile("MagneticField/B$c"), ("x", "y", "z"))
        M, IC, ratio = map(k -> profile("Instability_analysis/$k"), ("M", "IC", "Tanis_p"))
        (; B, components, M, IC, ratio)
    end
end

function cut(percent, cache, offline)
    name = "65deg_$(percent)perc"
    maps = _preisser_maps(percent, cache; offline)
    snapshot = _preisser_snapshot(maps, maps.late)
    path = _preisser_file(Symbol("Fig6_$name"), cache; offline)
    field = reverse!(h5read(path, "$(name)_B_box"); dims = 1)
    size(field) == size(maps.protons) || error("magnetic and density maps differ in size")
    mean_field = vec(sum(field; dims = 2)) ./ size(field, 2)
    all(isapprox.(mean_field, snapshot.B; rtol = 2size(field, 2) * eps(Float64))) ||
        error("Figure 6 disagrees with Figure 1 at time $(maps.late)")

    (; B, components, M, IC, ratio) = figure8(name, cache, offline)
    row = only(findall(==(B), eachcol(field)))
    row == 400 || error("unexpected transverse cut in Figure 6")
    protons = maps.protons[:, row]
    all(>(0), B) && all(>(0), protons) || error("nonpositive field or proton density")
    all(>(1), M) && all(>(1), IC) || error("invalid Figure 8 threshold")
    norm2 = sum(c -> c .^ 2, components)
    all(isapprox.(norm2, B .^ 2; rtol = 8eps(Float64))) || error("inconsistent B components")

    # Invert the two thresholds printed in the caption of Figure 8.
    # In units of the upstream field pressure B_u²/μ₀, beta = 2p / |B|².
    p_perp = @. B^2 / (2 * (M - 1))
    p_parallel = @. B^2 * (IC - 1)^2 / 2
    all(isapprox.(p_perp ./ p_parallel, ratio; rtol = 32eps(Float64))) ||
        error("reconstructed pressure ratio disagrees with Tanis_p")
    T_perp = p_perp ./ protons
    T_parallel = p_parallel ./ protons
    profiles = (; B, protons, p_perp, p_parallel, T_perp, T_parallel)
    front = _oblique_front(snapshot)
    window = map(v -> _oblique_window(maps.x, v, front), profiles)
    return (; percent, time = maps.late, row, maps.x, front, profiles, window)
end

function save(output, cuts, raw)
    file = raw ? "profiles.csv" : "window.csv"
    axes = raw ? ("source_column", "x_wall_di") : ("front_di", "offset_di")
    mkpath(output)
    open(joinpath(output, file), "w") do io
        columns = ("He_percent", "time", "source_row", axes..., keys(first(cuts).profiles)...)
        println(io, join(columns, ','))
        for entry in cuts
            (; percent, time, row, x, front) = entry
            data = raw ? entry.profiles : entry.window
            for j in eachindex(data.B)
                position = raw ? (length(x) + 1 - j, x[j]) : (front, _OBLIQUE_WINDOW[j])
                line = (percent, time, row, position..., (v[j] for v in data)...)
                println(io, join(line, ','))
            end
        end
    end
end

function extract(cache, output; offline = false)
    cuts = map(percent -> cut(percent, cache, offline), (1, 10))
    save(output, cuts, true)
    save(output, cuts, false)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 ||
        (length(ARGS) == 3 && last(ARGS) == "--offline") ||
        error("Usage: cuts.jl CACHE OUTPUT [--offline]")
    extract(ARGS[1], ARGS[2]; offline = length(ARGS) == 3)
end

end
