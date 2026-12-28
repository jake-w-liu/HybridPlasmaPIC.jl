using HybridPlasmaPIC, Test, Serialization
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA device and cuFFT required")
CUDA.allowscalar(false)

include("support/cuda_implicit_yee_em.jl")
const PROFILE = [0.125, -0.125, 0.25, 0, -0.25, 0.0625, 0, -0.0625, 0]
const EMPTY = [ParticleSet{1,Float64}(0; q = p.q, m = p.m) for p in signed_case()]

# Cardinal cubic from distances, independent of the solver's chart bins.
function physical_density(state)
    rho = copy(state.fixed_charge)
    for p in state.species, j in eachindex(p.weight), i in eachindex(rho)
        d = abs(p.x[1][j] - (i - 1) * L / N)
        r = min(d, L - d) * N / L
        shape = r <= 1 ? (4 - 6r^2 + 3r^3) / 6 : r <= 2 ? (2 - r)^3 / 6 : 0.0
        rho[i] += p.q * p.weight[j] * shape * (N / L)
    end
    return rho
end

function static_field(density)
    a = cumsum(density) .* (L / N)
    return a .+ (1 / 8 - sum(a) / N)
end

@testset "Stationary nodal charge drives only the longitudinal constraint" begin
    a = device(PROFILE)
    st = coupled(EMPTY; background_charge = a)
    fill!(a, NaN)
    CUDA.synchronize()
    init!(st)
    expected = static_field(PROFILE)
    for i = 0:3
        i == 0 || step!(st)
        s = snapshot(st)
        @test s.step == i
        @test s.fixed_charge == PROFILE
        @test s.fields.rho == PROFILE
        @test maximum(abs, s.fields.E[1] - expected) < 1e-13
        @test all(v -> all(iszero, v), s.impulse)
    end
    @test_throws ArgumentError init!(coupled(EMPTY; background_charge = device(ones(N))))
    @test_throws ArgumentError coupled(; background_charge = copy(PROFILE))
    @test_throws ArgumentError coupled(; background_charge = device(Float32.(PROFILE)))
    @test_throws DimensionMismatch coupled(; background_charge = device(ones(N - 1)))
    for value in (NaN, Inf, nextfloat(0.0))
        bad = copy(PROFILE)
        bad[3] = value
        @test_throws ArgumentError coupled(; background_charge = device(bad))
    end
    p = resident(ParticleSet{1,Float64}(N))
    @test_throws ArgumentError cuda_implicit_yee_em_stepper(
        (N,),
        (L,),
        p;
        dt = H,
        background_charge = p.weight,
    )
end

@testset "Two charged signs and fixed nodes, schema $schema" for schema = 9:16
    varying = iseven(schema)
    long = schema in (11, 12, 15, 16)
    options = (;
        variable_dt = varying,
        max_crossings = long ? N : 0,
        kinematics = schema > 12 ? :relativistic : :nonrelativistic,
    )
    profile(rows) = coupled(rows; background_charge = device(PROFILE), options...)
    st = init!(profile(long ? fast_case() : signed_case()))
    start = snapshot(st)
    @test start.schema == schema
    @test start.fixed_charge == PROFILE
    @test maximum(abs, start.fields.rho - physical_density(start)) < 1e-13
    @test maximum(abs, start.fields.E[1] - static_field(physical_density(start))) < 1e-13
    h = varying ? H / 2 : H
    step!(st; dt = h)
    saved = snapshot(st)
    @test maximum(abs, saved.fields.rho - physical_density(saved)) < 1e-13
    r = cuda_implicit_yee_em_host_diagnostics(st).latest
    @test max(r.gauss, r.continuity) < 1e-13
    @test max(r.velocity_residual, r.faraday_residual, r.ampere_residual) <= 1.1e-12
    @test abs(r.work.assembly_defect) < 1e-14
    @test abs(r.work.energy_defect) < 1e-11
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 12)
        expected = snapshot(step!(st))
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            dest = profile(EMPTY)
            restore!(dest, path)
            @test isequal(snapshot(dest), saved)
            @test isequal(snapshot(step!(dest)), expected)
            other =
                init!(coupled(EMPTY; background_charge = device(circshift(PROFILE, 1)), options...))
            before = snapshot(other)
            @test_throws "fixed nodal charge differs" restore!(other, path)
            @test isequal(snapshot(other), before)
        end
        for damaged in (
            (; saved..., schema = schema - 8),
            (; saved..., fixed_charge = saved.fields.rho),
            (; saved..., fixed_charge = circshift(PROFILE, 1)),
        )
            serialize(raw, damaged)
            save_run(arc, damaged, load_run(arc).meta)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test_throws ArgumentError load_archive!(st, arc)
            @test isequal(snapshot(st), expected)
        end
    end
end

# A marker at an integer coordinate contributes exactly the represented
# 1/6, 4/6, 1/6 times its weight. Matching opposite loads cancel term by term.
@testset "Fixed charge survives cancellation across populations" begin
    n = 8
    function sheet(q, power, empty = false)
        p = ParticleSet{1,Float64}(empty ? 0 : n; q, m = 1)
        if !empty
            p.x[1] .= 0:(n-1)
            p.weight .= 3 * exp2(Float64(power))
        end
        return resident(p)
    end
    function stack(q, fixed, empty = false)
        ps = [
            sheet(q, 120, empty),
            sheet(q, 56, empty),
            sheet(1, 0, true),
            sheet(-q, 120, empty),
            sheet(-q, 56, empty),
            sheet(1, 0, true),
        ]
        return cuda_implicit_yee_em_stepper(
            (n,),
            (Float64(n),),
            ps;
            dt = 0.25,
            background_charge = fixed isa Vector ? device(fixed) : fixed,
        )
    end
    for q in (-1, 1)
        for uniform in (1.0, -ones(n))
            @test_throws "neutral periodic charge" init!(stack(q, uniform))
        end
        background = (-1.0) .^ (0:(n-1))
        st = init!(stack(q, background))
        s = snapshot(st)
        @test s.fields.rho == background
        @test maximum(abs, s.fields.E[1] - background ./ 2) < 1e-14
        mktempdir() do dir
            path = joinpath(dir, "opening")
            save_checkpoint(path, st)
            dest = stack(q, background, true)
            load_checkpoint!(dest, path)
            @test isequal(snapshot(dest), s)
            serialize(path, (; s..., fields = (; s.fields..., rho = zeros(n))))
            @test_throws ArgumentError load_checkpoint!(dest, path)
            @test isequal(snapshot(dest), s)
        end
        neutral = init!(stack(q, 0.0))
        step!(neutral)
        @test all(iszero, snapshot(neutral).fields.rho)
    end
end

@testset "Gauss admission agrees with the normalized restart receipt" begin
    # The Nyquist profile gives Ex = mean ± density/2. Its rounded
    # difference has an error exactly at the rounded local threshold.
    mean, density, atol = 0x1p20, 1.01541, 1e-30
    divergence = (mean + density / 2) - (mean - density / 2)
    residual = abs(divergence - density)
    scale = max(density, divergence)
    ratio = residual / scale
    strict = prevfloat(ratio)
    @test residual == atol + strict * scale
    @test residual > BigFloat(atol) + BigFloat(strict) * scale
    @test ratio > atol + strict
    function model(rtol)
        ps = resident(ParticleSet{1,Float64}(0; q = 1, m = 1))
        return cuda_implicit_yee_em_stepper(
            (8,),
            (8.0,),
            ps;
            dt = 0.125,
            background_charge = device(density .* (-1.0) .^ (0:7)),
            mean_electric_x = mean,
            atol,
            rtol,
        )
    end
    rejected = model(strict)
    @test_throws "normalized Gauss" init!(rejected)
    @test !rejected.initialized
    accepted = step!(init!(model(ratio)))
    saved = snapshot(accepted)
    @test saved.latest.gauss == ratio
    mktempdir() do dir
        path = joinpath(dir, "gauss")
        save_checkpoint(path, accepted)
        dest = model(ratio)
        load_checkpoint!(dest, path)
        @test isequal(snapshot(dest), saved)
    end
end

@testset "Gauss admission includes the discarded charge product" begin
    for (dx, density, bias, atol, rtol) in
        ((0.625, 1.1, 0.0, 1e-23, 1e-23), (0.8125, 1.2307692307816616, 0x1p17, 1e-13, 1e-11))
        # The staggered Nyquist mode has face values bias ± dx*density/2.
        half = dx * density / 2
        div = (bias + half) - (bias - half)
        enclosed = BigFloat(dx) * density
        @test abs(div - dx * density) <= atol + rtol * max(1.0, div, dx * density)
        @test abs(div - enclosed) > BigFloat(atol) + rtol * max(1.0, div, enclosed)
        function build(relative)
            ps = resident(ParticleSet{1,Float64}(0; q = 1, m = 1))
            return cuda_implicit_yee_em_stepper(
                (8,),
                (8dx,),
                ps;
                dt = 0.125,
                background_charge = device(density .* (-1.0) .^ (0:7)),
                mean_electric_x = bias,
                atol,
                rtol = relative,
            )
        end
        st = build(rtol)
        @test_throws "normalized Gauss" init!(st)
        @test !st.initialized
        passed = step!(init!(build(2e-11)))
        @test snapshot(passed).step == 1
    end
end

@testset "Signed charge retry across scales and tile boundaries" begin
    for n in (8, 8194)
        function model(fixed)
            ps = map(((1, 200), (1, 140), (1, 80), (-1, 200), (-1, 140), (-1, 80))) do (q, k)
                p = ParticleSet{1,Float64}(n; q = 2q, m = 1)
                p.x[1] .= 0:(n-1)
                p.weight .= 1.5 * exp2(Float64(k))
                return resident(p)
            end
            return cuda_implicit_yee_em_stepper(
                (n,),
                (Float64(n),),
                collect(ps);
                dt = 0.25,
                background_charge = fixed,
            )
        end
        @test_throws "neutral periodic charge" init!(model(1.0))
        bg = (-1.0) .^ (0:(n-1))
        st = init!(model(device(bg)))
        s = snapshot(st)
        @test s.fields.rho == bg
        @test maximum(abs, s.fields.E[1] - bg ./ 2) < 1e-12
        if n == 8
            mktempdir() do dir
                path = joinpath(dir, "balanced")
                archive_run(path, st; rng_seed = 50)
                dest = model(device(bg))
                load_archive!(dest, path)
                @test isequal(snapshot(dest), s)
            end
            # The second population fails after an earlier valid one.
            # A third population must see defined scratch and cannot
            # publish. Repairing the input recovers the original state.
            original = Array(st.species[2].weight)
            fill!(st.species[2].weight, 0x1p140)
            @test_throws "neutral periodic charge" step!(st)
            # With q = 2 this marker has an unrepresentable amplitude.
            fill!(st.species[2].weight, floatmax())
            @test_throws "implicit Yee charge" step!(st)
            copyto!(st.species[2].weight, original)
            @test isequal(snapshot(st), s)
        end
    end
end

@testset "Gauss alone cannot certify the prescribed initial mean" begin
    for (density, bias) in ((0x1p60, 1.0), (0x1p20, 0x1p-36))
        function state(mean)
            ps = resident(ParticleSet{1,Float64}(0; q = 1, m = 1))
            return cuda_implicit_yee_em_stepper(
                (8,),
                (8.0,),
                ps;
                dt = 0.125,
                background_charge = device(density .* (-1.0) .^ (0:7)),
                mean_electric_x = mean,
            )
        end
        @test bias > 1.01e-11
        @test density / 2 + bias == density / 2
        rejected = state(bias)
        @test_throws "initial mean Ex" init!(rejected)
        @test !rejected.initialized
        # Even a bias below the absolute tolerance must retain its sign.
        small = 0x1p-45
        for tiny in (-small, small)
            @test_throws "initial mean Ex" init!(state(tiny))
        end
        resolved = eps(density)
        good = snapshot(init!(state(resolved)))
        @test sum(BigFloat, good.fields.E[1]) / 8 == resolved
        valid = init!(state(0.0))
        for stage = 0:1
            stage == 0 || step!(valid)
            a = snapshot(valid)
            @test sum(BigFloat, a.fields.E[1]) == 0
            bad = (; a..., configuration = (; a.configuration..., mean_electric_x = bias))
            mktempdir() do dir
                raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
                serialize(raw, bad)
                archive_run(arc, valid; rng_seed = 93)
                save_run(arc, bad, load_run(arc).meta)
                for (reader, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                    @test_throws "initial mean Ex" reader(rejected, path)
                    @test !rejected.initialized
                end
            end
        end
    end
end
