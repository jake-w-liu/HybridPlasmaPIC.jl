# Frozen end-of-fall response from this run's own marginals (no pinned-state
# loader). Beam support is nonpositive; in the positive acoustic window the
# real-axis Landau imaginary part vanishes where the weighted ambient slope does.
function make_response(h, d; fine = false)
    sp(k) = (; (Symbol(a) => h[k][a] for a in ("counts", "edges", "count", "mean", "variance"))...)
    s = O.frozen_state(
        h["t"],
        h["ne"],
        h["ni"],
        h["nref"],
        d["bath_proton_mass_ratio"],
        sp("e"),
        sp("i"),
    )
    physical = (
        "rise",
        "cutoff",
        "fall",
        "amplitude",
        "mirror_ratio",
        "length_m",
        "v0_m_s",
        "nu_s_inv",
        "emin_kev",
        "emax_kev",
        "number_flux_index",
    )
    b = O.ReflectedBeam(; (Symbol(k) => d[k] for k in physical)..., nenergy = fine ? 64 : 32)
    return O.prepare_response(s, b; ngauss = fine ? 24 : 16, nvelocity = fine ? 32 : 16)
end
function acoustic_minima(model, perturbed)
    s = model.state
    function slope(g, w)
        sig = g.sigma
        return sum(eachindex(g.weights)) do j
            x = (g.centers[j] - w) / sig
            g.weights[j] * x * exp(-x * x / 2) / (sqrt(2pi) * sig^2)
        end
    end
    total(w) = s.ne * slope(s.electron, w) + (s.ni / s.mass_ratio) * slope(s.ion, w)
    grid = range(O.MIN_PHASE, O.MAX_PHASE; length = 281)
    out = Dict{String,Float64}[]
    lo = first(grid)
    left = total(lo)
    for w in Iterators.drop(grid, 1)
        right = total(w)
        if left < 0 <= right
            a, b = lo, w
            for _ = 1:48
                c = (a + b) / 2
                if total(c) < 0
                    a = c
                else
                    b = c
                end
            end
            x = (a + b) / 2
            val = first(O.response(model, complex(x), perturbed))
            abs(imag(val)) < 1e-9 || error("real-axis Landau jump at purported minimum")
            push!(
                out,
                Dict(
                    "phase" => x,
                    "penrose" => real(val),
                    "penrose_minus_K2" => real(val) - 0.14^2,
                ),
            )
        end
        lo = w
        left = right
    end
    return out
end
function end_response(dir, meta)
    d = meta["physical"]
    t = d["cutoff"] + d["fall"]
    f = joinpath(dir, "histograms", histname(t))
    h = TOML.parsefile(f)
    h["schema"] == "tps_prepare_observer_v1" && h["t"] == t ||
        error("wrong end-of-fall observation")
    model = make_response(h, d)
    results = Dict{String,Any}()
    for (key, perturbed) in (("full", true), ("no_beam", false))
        p = O.pole(model, 0.14; perturbed_beam = perturbed)
        minima = acoustic_minima(model, perturbed)
        results[key] = Dict(
            "K" => p.K,
            "omega_real" => p.omega_real,
            "growth" => p.growth,
            "phase_real" => real(p.phase),
            "phase_imag" => imag(p.phase),
            "residual" => p.residual,
            "dielectric_residual" => p.dielectric_residual,
            "acoustic_minima" => minima,
            "n_acoustic_minima" => length(minima),
        )
        println(
            "$key K=0.14 signed growth=$(p.growth) acoustic Penrose=$([x["penrose"] for x in minima])",
        )
    end
    results["histogram_sha256"] = filehash(f)
    results["t"] = t
    puttoml(joinpath(dir, "response.toml"), results)
end
