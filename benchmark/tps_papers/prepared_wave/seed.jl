#!/usr/bin/env julia
# Build the physical seed on a pair of freshly measured distributions. No
# susceptibility root, saved complex coefficient, late snapshot or wave work.
include("receipts.jl")
include("../nonlinear/load.jl")
const PHASE_SPEED = 0.0385
const BEAM_WIDTH = 2e-5 # prescribed plasma-frequency regularizer; not a measured growth rate
const FIELD_AMP = 5e-9
function affine_modes(v, a, b, dn, dp)
    length(v) == length(a) == length(b) &&
        length(dn) == length(dp) > 0 &&
        all(>=(0), a) &&
        all(>=(0), b) || error("invalid common profiles")
    dv = v[2] - v[1]
    lo, hi = min.(a, b), max.(a, b)
    env = [iszero(hi[j]) ? 0.0 : lo[j] / (1 + lo[j] / hi[j]) for j in eachindex(lo)]
    n = dv * sum(env)
    n > 0 || error("no common measure")
    u = dv * dot(v, env) / n
    var = dv * dot((v .- u) .^ 2, env) / n
    var > 0 || error("zero common variance")
    g = [
        env[l] / n * (dn[j] + (dp[j] - u * dn[j]) * (v[l] - u) / var) for l in eachindex(v),
        j in eachindex(dn)
    ]
    bound = 2vec(sum(abs, g; dims = 2))
    minbounds = [minimum(f .- bound) for f in (a, b)]
    minimum(minbounds) >= 0 || error("seed violates all-phase triangle bound")
    maximum(abs, dv * vec(sum(g; dims = 1)) - dn) < 1e-18 &&
        maximum(abs, dv * vec(transpose(v) * g) - dp) < 1e-18 ||
        error("seed moments not represented")
    return g, minbounds
end
function write_arrays(dir, arrays)
    Base.ENDIAN_BOM == 0x04030201 || error("little endian required")
    desc = Dict{String,Any}()
    for (k, a) in arrays
        eltype(a) in (Float64, ComplexF64) && all(isfinite, a) || error("invalid $k")
        path = joinpath(dir, k * ".bin")
        write(path, a)
        desc[k] = Dict("julia_shape" => collect(size(a)), "sha256" => wfile(path))
    end
    return desc
end
function prepare_pair(root, bound, hsha, rsha, out)
    Threads.nthreads() == 1 && BLAS.get_num_threads() == 1 ||
        error("one Julia and BLAS thread required")
    path = woutside(out, root, bound)
    (ispath(path) || islink(path)) && error("new result directory required")
    legs = [stage_seed(bound, m, sig) for (m, sig) in zip(WBRANCH, (hsha, rsha))]
    lh, lr = getproperty.(legs, :lineage)
    all(lh[k] == lr[k] for k in ("cutoff_sha256", "driver_sha256", "driver_npz_sha256")) ||
        error("branches do not share parent and physical driver")
    python = get(ENV, "PYTHON", "python3")
    geom = TOML.parse(read(`$python -B $(joinpath(@__DIR__,"geometry.py")) $root`, String))
    d = geom["driver"]
    geom["driver_sha256"] == lh["driver_sha256"] &&
        all(all(d[k] == v for (k, v) in l.r["physical"]) for l in legs) || error("driver mismatch")
    states = [wave_background(l.hist, d) for l in legs]
    N = 16385
    ve = collect(range(-12.0, 12.0; length = N))
    vi = collect(range(-0.15, 0.15; length = N))
    f = [(wave_profile(ve, s.electron, s.ne), wave_profile(vi, s.ion, s.ni)) for s in states]
    # Rebuild the beam quadrature/response on every prescribed grid time,
    # retaining precisely the nodes with nonzero physical support at any time.
    bt = geom["times"]
    vb = geom["v"]
    wt = geom["wt"]
    knots = [geom["knots$j"] for j in eachindex(bt)]
    tab = wave_beam_table(wave_mirror(d, 64), d, bt, vb, wt, j -> knots[j])
    keep = vec(any(!iszero, tab; dims = 2))
    vb = vb[keep]
    wt = wt[keep]
    der = tab[keep, 1]
    maximum(abs, vec(sum(tab; dims = 1))) < 1e-12 || error("nonconservative beam derivative")
    k = 0.04 .* collect(1:4)
    E = FIELD_AMP .* cis.(0.7 .* (0:3)) # code uses exp(+im phi)
    s = states[1]
    transform = TPSOnset.gaussian_transform(s.electron, TPSOnset.LegendreRule(24))
    Ie = s.ne * real(first(TPSOnset.value_derivative(transform, PHASE_SPEED + 1e-7im)))
    gb = [
        E[j] * der[l] / (BEAM_WIDTH + im * k[j] * (vb[l] - PHASE_SPEED)) for l in eachindex(vb),
        j in eachindex(k)
    ]
    rb = -vec(sum(gb; dims = 1))
    jb = -vec(transpose(vb) * gb)
    de = @. -im * E * Ie / k
    pe = PHASE_SPEED .* de
    di = @. im * k * E + de - rb
    pi_i = @. PHASE_SPEED * di - (jb - PHASE_SPEED * rb)
    ge, be = affine_modes(ve, f[1][1], f[2][1], de, pe)
    gi, bi = affine_modes(vi, f[1][2], f[2][2], di, pi_i)
    dv, du = ve[2] - ve[1], vi[2] - vi[1]
    rho = du * vec(sum(gi; dims = 1)) - dv * vec(sum(ge; dims = 1)) + rb
    J = du * vec(transpose(vi) * gi) - dv * vec(transpose(ve) * ge) + jb
    gauss = maximum(abs, rho - im .* k .* E)
    cont = maximum(abs, J - PHASE_SPEED .* rho)
    max(gauss, cont) < 1e-18 || error("actual discrete Gauss/current constraints failed")
    arrays = Dict{String,Any}(
        "E" => E,
        "k" => k,
        "b_v" => vb,
        "weights" => wt,
        "times" => bt,
        "b_modes" => gb,
        "e_v" => ve,
        "i_v" => vi,
        "e_modes" => ge,
        "i_modes" => gi,
    )
    for j in eachindex(bt)
        arrays["knots$j"] = knots[j]
    end
    src = Dict(
        f => wfile(joinpath(@__DIR__, f)) for f in (
            "seed.jl",
            "geometry.py",
            "receipts.jl",
            "../nonlinear/load.jl",
            "../nonlinear/primary.py",
            "../../../src/verification/tps_onset.jl",
            "../../../src/verification/tps_nonlinear/source.jl",
        )
    )
    mkdir(path)
    inputs = Dict{String,String}()
    for (leg, m) in zip(legs, WBRANCH)
        dir = mkdir(joinpath(path, m))
        raw = Dict(
            "schema" => "tps-prepared-wave-input-v1",
            "branch" => m,
            "seed" => "fresh_positive",
            "particle_seed" => 744,
            "lineage" => leg.lineage,
            "pair_histograms" => [l.lineage["histogram_sha256"] for l in legs],
            "amplitude" => FIELD_AMP,
            "driver" => d,
            "histogram" => leg.hist,
            "arrays" => write_arrays(dir, arrays),
            "seed_source_sha256" => src,
            "phase_speed" => PHASE_SPEED,
            "beam_width" => BEAM_WIDTH,
            "Ie_retained" => Ie,
            "phase_convention" => "positive modes multiply exp(+i*m*phi); manuscript coefficients are conjugate",
        )
        inputs[m] = wsave(joinpath(dir, "inputs.toml"), raw)
        write(joinpath(dir, "inputs.sha256"), inputs[m] * "\n")
    end
    sig = wsave(
        joinpath(path, "pair.toml"),
        Dict(
            "schema" => "tps-prepared-wave-pair-v1",
            "particle_seed" => 744,
            "t" => WTIME,
            "lineage" => Dict(m => l.lineage for (m, l) in zip(WBRANCH, legs)),
            "inputs" => inputs,
            "gauss_error" => gauss,
            "moving_current_error" => cont,
            "min_e_by_branch" => be,
            "min_i_by_branch" => bi,
            "initial_wave_energy" => sum(abs2, E),
        ),
    )
    println(
        "pair_sha256=$sig; initial Gauss=$gauss moving_current=$cont, electron bounds $be, ion bounds $bi",
    )
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 5 || error(
        "seed.jl PRIORITY3_COMPLETE BOUND_ROOT TRUSTED_HISTORY_COMPLETE_SHA TRUSTED_RESET_COMPLETE_SHA NEW_PAIR",
    )
    prepare_pair(ARGS...)
end
