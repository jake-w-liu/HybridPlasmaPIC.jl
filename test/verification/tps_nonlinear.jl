# The nonlinear wave with prescribed current: source, Radau step and diagnostics.
using Test
using HybridPlasmaPIC: TPSNonlinear as NL, TPSOnset
using LinearAlgebra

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
    @test_throws "invalid covariance" NL.projected_diffusion(-1.0, 1.0, 0.0)
    @test_throws "expected fall or post-fall" NL.source_moments(b, -1.0, r)
end

@testset "tps_nonlinear coupled Radau against an independent semidiscretization" begin
    # Independent Radau IIA by Picard on direct differences and signed Fourier
    # convolution (no Schur elimination); valid only for this small h.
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
    @test from_view.ss[1] === other
    @test from_view.ss[2] === only(populations)
    gathered = NL.WaveState(view(inventory, [2, 1, 2]), k0, wf, E, vb, b)
    @test gathered.ss == [other, only(populations), other]
    @test_throws "invalid modes/beam" NL.WaveState(view(inventory, 1:0), k0, wf, E, vb, b)
    two = (E[1:2], vb, b[:, 1:2])
    @test_throws "inconsistent population harmonics" NL.WaveState(m.ss, k0, wf, two...)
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
    @test (m.ss[1].f, m.ss[1].g, m.E, m.gb) == (f, g, E, b)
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
    beam_push(s) = -2real(sum(conj.(s.E) .* vec(sum(s.b; dims = 1))))
    @test r.beam_impulse ≈ h * (3beam_push(s1) + beam_push(s2)) / 4 atol = 1e-18
    @test only(r.mode_work) ≈ h * (3ambient_power(s1) + ambient_power(s2)) / 4 atol = 1e-18
    @test r.extra ≈ r.work - r.refwork atol = 1e-14
    @test abs(NL.energy(m) - q0 - r.work + r.beam_work - r.collision - r.source + r.loss) < 2e-13
    @test maximum(abs, NL.gauss(m)) < 1e-13
    @test NL.positivity([0.05], reshape(ComplexF64[0.5], 1, 1)) < 0
    @test_throws "invalid step source" NL.step!(m, w, fact, target, -addition, hd)
    @test_throws "zero laboratory momentum" NL.step!(m, w, fact, target, circshift(addition, 1), hd)
end

@testset "The least value of a wave is sampled when the simple bound fails" begin
    # f + cos(x) + 2cos(2x)/2 has the least value f - 3/2 between the first samples.
    least(f) = NL.positivity([f], ComplexF64[1 0.5])
    @test 0 < least(1.5001) <= 1.0001e-4
    @test least(1.4) ≈ -0.1 atol = 0.02
end

@testset "The energy of the flow of a wave with a density ripple" begin
    v = collect(-6:0.25:6.0)
    even = exp.(-v .^ 2)
    density = 0.25 * sum(even)
    # Without momentum of the ripple the mean of p^2/n is p^2/sqrt(n^2 - 4a^2).
    s = NL.Population(v, -1.0, 3.0, 0.1, even .* (1 .+ 0.1 .* v), reshape(0.3im .* even, :, 1))
    s.ref .= even .* (1 .+ 0.05 .* v)
    momentum(slope) = 0.25 * slope * sum(v .^ 2 .* even)
    result = NL.species_diagnostics(s)
    flow = 3 / 2 * (momentum(0.1)^2 / (0.8 * density) - momentum(0.05)^2 / density)
    @test result.drift ≈ momentum(0.05) / density
    @test result.flow ≈ flow
    # The two distributions have the same energy, so heat pays for the flow.
    @test result.gain ≈ 0 atol = 1e-14
    @test result.internal ≈ -flow
end

@testset "The derivative of a tabulated distribution is odd" begin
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
    @test_throws "invalid beam table" NL.weighted_derivative(grid, values, v, -w)
end
