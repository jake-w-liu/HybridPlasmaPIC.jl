# Postprocess ONLY a newly completed Julia trajectory. No paper figure data
# or fitted phase speed needed to construct the plotted surface/slopes.
using LinearAlgebra, SHA, TOML

function panel_array(p, T, shape)
    filesize(p) == sizeof(T) * prod(shape) || error("wrong byte count: $p")
    x = reshape(reinterpret(T, read(p)), shape...)
    all(isfinite, x) || error("nonfinite array: $p")
    return x
end

# Natural cubic interpolating spline slopes on the full uniform velocity grid.
# End conditions are far outside [-.015,.10]; compare against the independent
# raw full-grid not-a-knot spline on the retained nodes, never smooth/fit them.
function spline_slopes(f, h)
    n = length(f)
    n >= 4 && isfinite(h) && h > 0 || throw(ArgumentError("invalid spline grid"))
    M = [0.0; SymTridiagonal(fill(4.0, n - 2), ones(n - 3)) \ (6 .* diff(diff(f)) ./ h^2); 0.0]
    d = diff(f) ./ h
    return [d .- (2 .* M[1:end-1] .+ M[2:end]) .* (h / 6); d[end] + h * M[end-1] / 6]
end

# Electron zero-mode contributions to the *instantaneous* laboratory-velocity
# slope rate. D1 is the centered first difference and D2 the three-point
# second difference of the actual evolution. D1² is not the D2 stencil.
# Sampling at a prescribed phase speed belongs only in the independent check.
function endpoint_rates(f, ref, g, E, D, h, keep)
    n = length(f)
    size(g) == (n, length(E)) &&
        length(ref) == n &&
        isfinite(D) &&
        D >= 0 &&
        isfinite(h) &&
        h > 0 &&
        !isempty(keep) &&
        all(i -> 3 <= i <= n - 2, keep) ||
        throw(ArgumentError("invalid electron slope-rate stencil"))
    corr = 2real.(g * conj.(E))
    delta = f .- ref
    lap(i) = (delta[i+1] - 2delta[i] + delta[i-1]) / h^2
    wave = [(corr[i+2] - 2corr[i] + corr[i-2]) / (4h^2) for i in keep]
    diffusion = [D * (lap(i + 1) - lap(i - 1)) / (2h) for i in keep]
    return wave, diffusion
end

function make_panels(input, run, out)
    ispath(out) && error("panels require a new destination")
    c = TOML.parsefile(joinpath(run, "run.toml"))
    status = TOML.parsefile(joinpath(run, "status.toml"))
    status["status"] == "completed" &&
        status["code_sha256"] == c["code_sha256"] &&
        status["tau"] == c["stop"] == 160.155 &&
        status["input_sha256"] ==
        c["input_sha256"] ==
        bytes2hex(sha256(read(joinpath(input, "inputs.toml")))) ||
        error("incomplete or mismatched endpoint")
    N = c["velocity_nodes"]
    H = c["harmonics"]
    meta = TOML.parsefile(joinpath(input, "inputs.toml"))
    p = joinpath(input, "e_v.bin")
    bytes2hex(open(sha256, p)) == meta["arrays"]["e_v"]["sha256"] || error("changed velocity nodes")
    v = panel_array(p, Float64, (N,))
    dv = (v[end] - v[1]) / (N - 1)
    f = panel_array(joinpath(run, "species1_f.bin"), Float64, (N,))
    g = panel_array(joinpath(run, "species1_g.bin"), ComplexF64, (N, H))
    ref = panel_array(joinpath(run, "species1_ref.bin"), Float64, (N,))
    df = spline_slopes(f, dv)
    dref = spline_slopes(ref, dv)
    case = c["case"]
    nu = meta["driver"]["nu_s_inv"]
    cut = meta["driver"]["cutoff"]
    mkdir(out)
    lines = readlines(joinpath(run, "history.tsv"))
    header = split(lines[1], '\t')
    pos = Dict(k => i for (i, k) in enumerate(header))
    last_tau = -Inf
    open(joinpath(out, "finite_work.tsv"), "w") do io
        println(
            io,
            "tau\tms_after_cutoff\tpositive_field_norm\tadditional_Ehat_x1e4\tadditional_work_x1e7",
        )
        for l in lines[2:end]
            x = parse.(Float64, split(l, '\t'))
            length(x) == length(header) && all(isfinite, x) || error("incomplete history row")
            t = x[pos["tau"]]
            last_tau < t || error("nonmonotone history")
            last_tau = t
            println(
                io,
                join(
                    (
                        t,
                        1e3 * (t - cut) / nu,
                        sqrt(x[pos["wave_energy"]]),
                        1e4 * x[pos["additional_Ehat"]],
                        1e7 * x[pos["extra"]],
                    ),
                    '\t',
                ),
            )
        end
    end
    last_tau == c["stop"] || error("missing endpoint")
    keep = findall(x -> -0.015 <= x <= 0.10, v)
    show = findall(x -> 0 <= x <= 0.085, v)
    E = panel_array(joinpath(run, "field.bin"), ComplexF64, (H,))
    wave, diffusion = endpoint_rates(f, ref, g, E, c["D"][1], dv, keep)
    open(joinpath(out, "slope_rates.tsv"), "w") do io
        println(io, "w\twave_correlation\tdiffusion")
        for (j, i) in enumerate(keep)
            println(io, join((v[i], wave[j], diffusion[j]), '\t'))
        end
    end
    open(joinpath(out, "slopes.tsv"), "w") do io
        println(io, "w\tf_mean\tf_ref\tslope_mean\tslope_ref")
        for i in keep
            println(io, join((v[i], f[i], ref[i], df[i], dref[i]), '\t'))
        end
    end
    max_relative = 0.0
    open(joinpath(out, "phase_space.tsv"), "w") do io
        println(io, "phi\tw\tdelta_f")
        for p = 0:255
            phi = p * (2pi / 256)
            z = cis.(phi .* (1:H))
            for i in show
                delta = (f[i] - ref[i]) + 2real(sum(g[i, j] * z[j] for j = 1:H))
                max_relative = max(max_relative, abs(delta) / ref[i])
                println(io, join((phi, v[i], delta), '\t'))
            end
        end
    end
    println(
        "$case: $(length(lines)-1) time samples, 256 × $(length(show)) surface, maximum |δf|/Fref=$max_relative",
    )
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error("panels.jl INPUT_DIR COMPLETED_RUN NEW_PANEL_DIR")
    make_panels(ARGS...)
end
