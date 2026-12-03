# Conditional validation, not generation. Recount PINNED ARCHIVED determinant
# samples, then compare DMD of PINNED ARCHIVED direct-pulse snapshots to newly
# solved coarse EM poles. No output of this script can seed the pole generator.
include("generate.jl")

function read_conditional(path, shape = nothing)
    open(path) do io
        a = take_matrix(io, shape)
        eof(io) || error("trailing conditional data")
        a
    end
end

# SHA-256 of the ordered accepted_contour_nodes as little-endian pairs of
# binary64 (gamma, omega) from each pinned release JSON in conditional_inputs.py.
# Bind geometry, not platform-dependent transcendentals of the measured phases.
const ARCHIVED_CONTOURS = Dict(
    "em" => ((4, 267), "7fdb6f12f08063cbcb20ed9e4f423a815538dd9f9d08275c479234f3b186cd0e"),
    "es" => ((4, 209), "f5859b3587c5f90668fe5b456eb2949747171a9531f3017f398c0a84c53874e6"),
    "ratio" => ((7, 77), "2e2ef5fc93aad3da54df5f08d255fe911394be408772fd4279d35bcfd0e35cf6"),
)

function archived_winding(dir, case)
    shape, digest = ARCHIVED_CONTOURS[case]
    a = read_conditional(joinpath(dir, case * "_phases.bin"), shape)
    xy = htol.(reinterpret(UInt64, a[1, :]))
    bytes2hex(sha256(reinterpret(UInt8, xy))) == digest ||
        error("wrong accepted $case contour nodes")
    return winding(a)
end

function winding(a)
    # Verify actual oriented rectangle: monotone forward progress along its
    # perimeter (allow subdivision, no jumping across a corner).
    z = vec(a[1, :])
    bounds = (0.024, 0.075, 0.8, 1.05)
    g0, g1, w0, w1 = bounds
    isapprox(first(z), complex(g0, w0); atol = 2e-13) || error("bad contour start")
    inc = [Float64[] for _ = 2:size(a, 1)]
    for i in eachindex(z)
        j = mod1(i + 1, length(z))
        x, y = z[i], z[j]
        same(p, q) = abs(p - q) < 2e-13
        (
            (same(imag(x), w0) && same(imag(y), w0) && real(y) > real(x)) ||
            (same(real(x), g1) && same(real(y), g1) && imag(y) > imag(x)) ||
            (same(imag(x), w1) && same(imag(y), w1) && real(y) < real(x)) ||
            (same(real(x), g0) && same(real(y), g0) && imag(y) < imag(x))
        ) || error("open/reversed contour arc")
        for k in eachindex(inc)
            abs(abs(a[k+1, i]) - 1) < 2e-12 || error("invalid determinant sign")
            push!(inc[k], angle(a[k+1, j] * conj(a[k+1, i])))
        end
    end
    maximum(v -> maximum(abs, v), inc) < π / 3 || error("under-resolved archived contour phase")
    counts = sum.(inc) ./ (2π)
    maximum(abs, counts - round.(counts)) < 1e-9 || error("noninteger winding")
    return (;
        counts = round.(Int, counts),
        samples = length(z),
        max_increment = maximum(v -> maximum(abs, v), inc),
    )
end

function fold_pulse(a, n, d, sector)
    v = reshape(a, d, n, 6, :)
    signs = (-1.0) .^ (0:d-1) .* reshape([-1, 1, 1, 1, -1, -1], 1, 1, 6, 1)
    return reshape(
        (v[:, 1:n÷2, :, :] + sector .* signs .* v[:, n:-1:n÷2+1, :, :]) / sqrt(2),
        3n * d,
        :,
    )
end

function pulse_modes(field, sector)
    # Blind DMD extraction in t=[300,600], before opening computed mode files.
    x = fold_pulse(field[:, 301:601], 24, 8, sector)
    ts = collect(0.0:300.0)
    center = ts .- 150
    scale = dot(center, [log(norm(v)) for v in eachcol(x)]) / dot(center, center)
    x .*= transpose(exp.(-scale .* ts))
    decomp = svd(x[:, 1:end-1])
    r = min(40, count(>(first(decomp.S) * 1e-12), decomp.S))
    r == 40 || error("unresolved DMD rank")
    cross = (x[:, 2:end] * decomp.V[:, 1:r]) ./ transpose(decomp.S[1:r])
    mu, small = eigen(decomp.U[:, 1:r]' * cross)
    modes = cross * small
    observed = log.(mu) .+ scale
    laplace = 4 .* tanh.(observed ./ 4) # inverse implicit midpoint for dt=1/2
    coeff = pinv(modes; rtol = 1e-10) * x[:, 1]
    amplitude = abs.(coeff) .* norm.(eachcol(modes)) .* exp.(300 .* real.(observed))
    all(isfinite, amplitude) || error("nonfinite DMD spectrum")
    keep = filter(i -> imag(laplace[i]) > 0, sortperm(amplitude; rev = true))[1:8]
    return (; frequencies = laplace[keep], modes = modes[:, keep], scale)
end

function check_history(directory, evidence, sector)
    spectra =
        pulse_modes(read_conditional(joinpath(directory, "pulse_$sector.bin"), (1152, 601)), sector)
    # Only now identify the nearest of the eight high-amplitude positive modes.
    path = joinpath(evidence, "coarse_$(sector)_em", "open")
    s = TOML.parsefile(joinpath(path, "mode.toml"))
    z = complex(s["lambda"]...)
    (s["parity"], s["r_X"], s["electrostatic"]) == (sector, 0.0, false) ||
        error("wrong comparison pole")
    f = reshape(read_conditional(joinpath(path, "field.bin"), (720, 1)), 144, 5)
    six = hcat(f[:, 1:3], (-im * 0.35 / z) .* f[:, 3], f[:, 4:5])
    predicted = vec(fold_pulse(six, 24, 6, sector))
    i = argmin(abs.(spectra.frequencies .- z))
    h = spectra.frequencies[i]
    mode = vec(reshape(spectra.modes[:, i], 8, 12, 6)[1:6, :, :])
    overlap = abs(dot(predicted, mode)) / (norm(predicted) * norm(mode))
    abs(real(h - z)) < 1e-4 && abs(imag(h - z)) < 5e-4 && overlap > 0.999 ||
        error("incoming pulse mode disagrees with fresh pole")
    return Dict(
        "mapped_frequency" => [real(h), imag(h)],
        "global_frequency" => [real(z), imag(z)],
        "field_overlap" => overlap,
        "growth_error" => real(h - z),
        "frequency_error" => imag(h - z),
        "preconditioning_exponent" => spectra.scale,
    )
end

function check_conditional(dir, evidence)
    checks = Dict{String,Any}(
        "scope" => "conditional on archived full trajectories and determinant samples; not a new IVP or contour evaluation",
    )
    for case in ("em", "es", "ratio")
        count = archived_winding(dir, case)
        expected = case == "ratio" ? zeros(Int, 6) : case == "em" ? [0, 2, 1] : [0, 2, 2]
        count.counts == expected || error("wrong conditional spectral count $case $(count.counts)")
        checks[case*"_conditional_count"] = Dict(
            "winding_boundary_minus_plus" => count.counts,
            "accepted_samples" => count.samples,
            "maximum_phase_increment" => count.max_increment,
        )
    end
    for sector in (-1, 1)
        checks["pulse_$sector"] = check_history(dir, evidence, sector)
    end
    zero = read_conditional(joinpath(dir, "pulse_0.bin"), (1152, 501))
    growth = Dict{String,Any}()
    for s in (-1, 1)
        v = reshape(fold_pulse(zero, 24, 8, s), 8, 12, 6, 501)
        initial = norm(v[:, :, 4:6, 1])
        initial > 0 || error("missing magnetic initial pulse")
        growth[string(s)] = norm(v[:, :, 1:3, end]) / initial
    end
    checks["zero_beam_final_electric_norm_over_initial_magnetic"] = growth
    return checks
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 ||
        error("usage: conditional_checks.jl CONDITIONAL_INPUT_DIR NEW_MODE_EVIDENCE")
    TOML.print(stdout, check_conditional(ARGS...); sorted = true)
end
