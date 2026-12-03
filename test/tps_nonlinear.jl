using Test
using HybridPlasmaPIC: TPSNonlinear as NL, TPSOnset

@testset "tps_nonlinear physical source" begin
    b = TPSOnset.ReflectedBeam(
        rise = 1.0,
        cutoff = 160.0,
        fall = 0.15,
        amplitude = 0.41,
        mirror_ratio = 1.64,
        length_m = 2e7,
        v0_m_s = 5.5e6,
        nu_s_inv = 58.0,
        emin_kev = 50.0,
        emax_kev = 200.0,
        number_flux_index = 4.0,
    )
    r = NL.LegendreRule(32)
    @test NL.source_moments(b, 0.0, r).current ≈ b.amplitude * (1 - b.muc^2) rtol = 1e-13
    @test NL.source_moments(b, 0.15, r).current < 0
    @test NL.source_moments(b, 0.155, r).density < NL.source_moments(b, 0.14, r).density
    for x in [-6.0, -2.0, -0.01, 0.01, 1.0]
        @test NL.response_marginal(b, x, b.fall) ≈ TPSOnset.beam_marginal(b, x) atol = 2e-15
    end
    # For isotropic N(0,σ²I), angular average sin²θ=2/3, E[1/r]=√(2/π)/σ.
    for v in [0.001, 1.0, 2.0]
        @test NL.projected_diffusion(v, v, 0.0) ≈ sqrt(2 / (pi * v)) / 3 rtol = 1e-13
    end
    @test_throws ArgumentError NL.projected_diffusion(-1.0, 1.0, 0.0)
    @test_throws ArgumentError NL.source_moments(b, -1.0, r)
end

using LinearAlgebra
@testset "tps_nonlinear coupled Radau against an independent semidiscretization" begin
    # Direct matrix differences and signed Fourier convolution. Picard on the
    # entire independent RHS (including E') is safe only on this small h;
    # unlike the production solver it has no Schur elimination/stage transform.
    v = collect(range(-7.0, 7.0; length = 55))
    dv = v[2] - v[1]
    H = 3
    k0 = 0.35
    wf = 0.13
    vb = [-2.0, -0.4, 0.24, 1.2]
    hd = [0.05, 0.01, -0.02, -0.04]
    f = exp.(-0.8 .* (v .+ 0.05) .^ 2)
    f ./= sum(f) * dv
    g = hcat([f .* (1 .+ 0.1j .* v) .* ((0.003 + 0.001im) * cis(0.4j)) for j = 1:H]...)
    b = [0.0001 * (i - j) * cis(0.3i * j) for i in eachindex(vb), j = 1:H]
    E = (vec(-dv .* sum(g, dims = 1) - sum(b, dims = 1)) ./ (im * k0 .* (1:H)))
    populations = [NL.Population(v, -1.0, 1.0, 0.13, f, g)]
    m = NL.WaveState(populations, k0, wf, E, vb, b)
    @test m.ss === populations
    other = deepcopy(only(populations))
    inventory = [only(populations), other, other]
    from_view = NL.WaveState(view(inventory, 3:-2:1), k0, wf, E, vb, b)
    inventory[3] = only(populations)
    @test from_view.ss isa Vector{NL.Population}
    @test length(from_view.ss) == 2
    @test from_view.ss[1] === other && from_view.ss[2] === only(populations)
    gathered = NL.WaveState(view(inventory, [2, 1, 2]), k0, wf, E, vb, b)
    @test gathered.ss == [other, only(populations), other]
    @test_throws ArgumentError NL.WaveState(view(inventory, 1:0), k0, wf, E, vb, b)
    @test_throws ArgumentError NL.WaveState(view(inventory, 1:1), k0, wf, E[1:2], vb, b[:, 1:2])
    @test_throws MethodError NL.WaveState(trues(1), k0, wf, E, vb, b)
    even = exp.(-1.2 .* v .^ 2)
    # Change shape but not density or current: the subtraction identity
    # requires wave-free and wave-bearing branches with matched old moments.
    m.ss[1].ref .+= 0.01 .* even .* (v .^ 2 .- dot(v .^ 2, even) / sum(even))
    h = 0.015
    addition = 0.0001 .* exp.(-v .^ 2)
    q = -1.0
    α = -1.0
    old = f + addition
    ref = m.ss[1].ref + addition
    target = q * dv * dot(v, old) + 0.00014
    D1 = diagm(1 => ones(length(v) - 1), -1 => -ones(length(v) - 1)) / (2dv)
    D2 = diagm(1 => ones(length(v) - 1), 0 => -2ones(length(v)), -1 => ones(length(v) - 1)) / dv^2
    ref0 = (target - q * dv * dot(v, ref)) / (h * dv * sum(ref))
    rate = (target - q * dv * dot(v, old)) / h
    function advance_ref(ha)
        op = ha * α * ref0 / 2 * D1
        (I + op) \ ((I - op) * ref)
    end
    refs = [advance_ref(h / 3), advance_ref(h)]
    function rhs(F, G, B, Y, R)
        corr = 2real.(G * conj.(Y))
        meanfield = (rate - q * α * dv * sum(corr)) / (q * α * dv * sum(old))
        ff = -α * D1 * (meanfield * F + corr) + 0.13 * D2 * (F - R)
        gg = similar(G)
        bb = similar(B)
        ee = similar(Y)
        coeff(j) = j == 0 ? F : j > 0 ? G[:, j] : conj.(G[:, -j])
        field(p) = p == 0 ? meanfield : p > 0 ? Y[p] : conj(Y[-p])
        for j = 1:H
            force = sum(field(p) .* coeff(j - p) for p = -H:H if abs(j - p) <= H)
            gg[:, j] = -im * k0 * j .* (v .- wf) .* G[:, j] - α * D1 * force + 0.13 * D2 * G[:, j]
            bb[:, j] = -im * k0 * j .* (vb .- wf) .* B[:, j] + Y[j] .* hd
            ee[j] = -q * dv * sum((v .- wf) .* G[:, j]) + sum((vb .- wf) .* B[:, j])
        end
        return (; f = ff, g = gg, b = bb, E = ee, e0 = meanfield)
    end
    init = (; f = old, g, b, E)
    s1 = s2 = init
    function stages(s1, s2)
        k1 = rhs(s1.f, s1.g, s1.b, s1.E, refs[1])
        k2 = rhs(s2.f, s2.g, s2.b, s2.E, refs[2])
        function stage(a, b)
            NamedTuple{keys(init)}(
                Tuple(init[k] + h * a * k1[k] + h * b * k2[k] for k in keys(init)),
            )
        end
        return stage(5 / 12, -1 / 12), stage(3 / 4, 1 / 4), k1, k2
    end
    for _ = 1:15
        s1, s2, _, _ = stages(s1, s2)
    end
    _, _, k1, k2 = stages(s1, s2)
    w = NL.workspace(m)
    fact = NL.factors(m, h)
    @test_throws NL.StepRejected NL.step!(m, w, fact, target, addition, hd; maxiter = 1)
    @test m.ss[1].f == f && m.E == E && m.gb == b && m.ss[1].g == g
    q0 = NL.energy(m)
    r = NL.step!(m, w, fact, target, addition, hd)
    @test m.ss[1].f ≈ s2.f + addition atol = 1e-13
    @test m.ss[1].ref ≈ refs[2] + addition atol = 1e-14
    @test m.ss[1].g ≈ s2.g atol = 1e-13
    @test m.gb ≈ s2.b atol = 1e-14
    @test m.E ≈ s2.E atol = 1e-14
    @test r.field ≈ (3k1.e0 + k2.e0) / 4 atol = 2e-14
    @test r.loss ≈ h^2 / 16 * sum(abs2, k1.E - k2.E) atol = 1e-20
    ws(a, k) = k.e0 * q * dv * dot(v, a.f)
    @test r.work ≈ h * (3ws(s1, k1) + ws(s2, k2)) / 4 atol = 1e-14
    beam_power(s) = -2real(sum(conj.(s.E) .* vec(transpose(vb) * s.b)))
    ambient_power(s) = 2q * dv * real(sum(conj.(s.E) .* vec(transpose(v) * s.g)))
    @test r.beam_work ≈ h * (3beam_power(s1) + beam_power(s2)) / 4 atol = 1e-18
    @test only(r.mode_work) ≈ h * (3ambient_power(s1) + ambient_power(s2)) / 4 atol = 1e-18
    @test r.extra ≈ r.work - r.refwork atol = 1e-14
    @test abs(NL.energy(m) - q0 - r.work + r.beam_work - r.collision - r.source + r.loss) < 2e-13
    @test maximum(abs, NL.gauss(m)) < 1e-13
    @test NL.positivity([0.05], reshape(ComplexF64[0.5], 1, 1)) < 0
    @test NL.positivity([1.51], reshape(ComplexF64[1.0, 0.5], 1, 2)) > 0  # shifted Fejér polynomial; triangle fails
    @test_throws ArgumentError NL.step!(m, w, fact, target, -addition, hd)
    @test_throws ArgumentError NL.step!(m, w, fact, target, circshift(addition, 1), hd)
end

module TPSNonlinearIOChecks
using Test, SHA
include(joinpath(@__DIR__, "..", "benchmark", "tps_papers", "nonlinear", "generate.jl"))
include(joinpath(@__DIR__, "..", "benchmark", "tps_papers", "nonlinear", "panels.jl"))
@testset "tps_nonlinear source integrity, checkpoint recovery, panel slope" begin
    mktempdir() do path
        write(joinpath(path, "inputs.toml"), "schema=\"damaged\"")
        write(joinpath(path, "inputs.sha256"), repeat("0", 64))
        @test_throws ErrorException load_case(path, "reference")
        out = joinpath(path, "locked_run")
        mkdir(out * ".writer-lock")
        @test_throws Base.IOError run_case(path, out, "reference"; resume = true)
        @test isdir(out * ".writer-lock") && !ispath(out)
        # Reference and half-amplitude use the very same primary arrays. Even a
        # matching history prefix cannot authenticate a transplanted wave state.
        cfg = Dict(
            "case" => "reference",
            "code_sha256" => "code",
            "input_sha256" => "inputs",
            "julia_version" => string(VERSION),
        )
        runfile = joinpath(path, "run.toml")
        write_toml(runfile, cfg)
        run_sha = bytes2hex(open(sha256, runfile))
        cp = (; code_sha = "code", input_sha = "inputs", run_sha, status = "step_limit")
        checkpoint = joinpath(path, "checkpoint.jls")
        serialize(checkpoint, cp)
        @test resumable_checkpoint(path, "reference", "code", "inputs") == cp
        cfg["case"] = "half_amplitude"
        write_toml(runfile, cfg)
        @test_throws "different or unbound run" resumable_checkpoint(
            path,
            "half_amplitude",
            "code",
            "inputs",
        )
        write_toml(runfile, merge(cfg, Dict("case" => "reference")))
        serialize(checkpoint, merge(cp, (; status = "inadmissible")))
        @test_throws "not a resumable checkpoint" resumable_checkpoint(
            path,
            "reference",
            "code",
            "inputs",
        )
        file = joinpath(path, "history.tsv")
        prefix = "step\ttau\n1\t160.12\n100\t160.135\n"
        tail = "125\t160.136\n150\tinterrupted"
        write(file, prefix * tail)
        @test_throws ErrorException restore_history!(file, 100, repeat("f", 64))
        @test read(file, String) == prefix * tail
        restore_history!(file, 100, bytes2hex(sha256(prefix)))
        @test read(file, String) == prefix
        @test read(file * ".interrupted-after-100", String) == tail
        @test_throws ErrorException restore_history!(file, 150, bytes2hex(sha256(prefix)))
    end
    v = collect(-1.0:0.25:1.0)
    @test spline_slopes(3v .+ 2.0, 0.25) ≈ fill(3.0, length(v))
    # For a polynomial zero-mode defect and genuinely complex harmonic
    # coefficients the two rates should be D*6 and 4 Re(sum(conj(E) b)).
    E = [0.5 - im, 0.3im]
    b = [im, 2.0 - im]
    g = v .^ 2 .* transpose(b)
    keep = 3:length(v)-2
    wave, diffusive = endpoint_rates(3 .+ v .^ 3, fill(3.0, length(v)), g, E, 0.25, 0.25, keep)
    @test wave ≈ fill(4real(dot(E, b)), length(keep))
    @test diffusive ≈ fill(1.5, length(keep))
    @test_throws ArgumentError endpoint_rates(v, v, g, E, 0.0, 0.25, 1:4)
    grid = collect(-3.0:0.2:3.0)
    values = max.(0.0, 1 .- grid .^ 2)
    rule = NL.LegendreRule(6)
    v = [
        (grid[i] + grid[i+1] + (grid[i+1] - grid[i]) * x) / 2 for x in rule.x, i = 1:length(grid)-1
    ][:]
    w = [(grid[i+1] - grid[i]) * q / 2 for q in rule.w, i = 1:length(grid)-1][:]
    deriv = NL.weighted_derivative(grid, values, v, w)
    @test deriv ≈ -reverse(deriv) atol = 3e-14
    @test sum(deriv) ≈ 0 atol = 1e-15
    @test_throws ArgumentError NL.weighted_derivative(grid, values, v, -w)
end
end
