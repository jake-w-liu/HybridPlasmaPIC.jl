using HybridPlasmaPIC, Test
import CUDA
using Serialization: serialize
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical CUDA and cuFFT required")
CUDA.allowscalar(false)
include("support/cuda_implicit_yee_em.jl")

# The midpoint electric field cancels exactly for a uniform beam when
# E0 = -distance/2. In particular exact turns must retain the low position
# bits while continuing to carry the full signed longitudinal current.
function turnbeam(s, turns; limit = turns, speed = s * turns * L / H)
    ps = ParticleSet{1,Float64}(N; q = -1, m = 1)
    ps.x[1] .= (0:(N-1)) .* (L / N) .+ 1 / 8
    ps.weight .= L / N
    ps.v[1] .= speed
    return init!(
        cuda_implicit_yee_em_stepper(
            (N,),
            (L,),
            resident(ps);
            dt = H,
            max_periods = limit,
            background_charge = 1.0,
            mean_electric_x = -s * turns * L / 2,
        ),
    )
end

@testset "Signed full-period currents $turns $s" for turns in (2, 3, 64, 65536), s in (-1, 1)
    st = turnbeam(s, turns)
    a = snapshot(st)
    b = snapshot(step!(st))
    @test b.schema == 19
    @test only(b.species).x == only(a.species).x
    @test only(b.species).v == only(a.species).v
    @test maximum(abs, b.impulse[1] .+ s * turns * L) <= 8eps(turns * L)
    @test maximum(abs, b.fields.E[1] .- s * turns * L / 2) <= 8eps(turns * L)
    @test max(b.latest.gauss, b.latest.continuity) <= 16eps(turns * L)
end

@testset "Multi-period parameter and trial boundaries" begin
    for bad in (0, true, -1, typemax(Int))
        @test_throws ArgumentError coupled(; max_periods = bad)
    end
    @test_throws ArgumentError coupled(; max_periods = 2, max_crossings = N)
    for s in (-1, 1)
        st = turnbeam(s, 2; speed = s * nextfloat(2L / H))
        a = snapshot(st)
        @test_throws ArgumentError step!(st)
        @test isequal(a, snapshot(st))
    end
end

function winding_test(variable, proper, nodal)
    speed = proper ? 96.0 : C
    build(ps = winding_sample(); limit = 4) = winding_model(ps; variable, proper, nodal, limit)
    st = init!(build())
    for h in (variable ? (H, H / 2, H / 8) : (H, H, H))
        a = snapshot(step!(st; dt = h))
        @test a.schema == 19 + Int(variable) + 4Int(proper) + 8Int(nodal)
        @test max(
            a.latest.velocity_residual,
            a.latest.ampere_residual,
            a.latest.faraday_residual,
        ) <= 1.1e-12
        @test max(a.latest.gauss, a.latest.continuity) < 1e-11
        w = cuda_implicit_yee_em_host_diagnostics(st).latest.work
        @test abs(w.assembly_defect) < 1e-11
        @test abs(w.energy_defect) < 1e-8
        # Recompute the signed winding from the accepted endpoint velocities.
        for (p, old) in zip(a.species, a.opening.particles), j in eachindex(p.weight)
            before = ntuple(d -> old[d+1][j], 3)
            after = ntuple(d -> p.v[d][j], 3)
            gamma(v) = proper ? sqrt(1 + sum(abs2, v) / speed^2) : 1.0
            move = h * (before[1] + after[1]) / (gamma(before) + gamma(after))
            @test abs(rem(only(p.x)[j] - old[1][j] - move, L, RoundNearest)) < 1e-12
            if a.step == 1 && j == 1
                @test abs(move) > 2L
            end
        end
    end
    mktempdir() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 24)
        a = snapshot(st)
        next = snapshot(step!(st))
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            reader = build([ParticleSet{1,Float64}(0; q = p.q, m = p.m) for p in winding_sample()])
            restore!(reader, path)
            @test isequal(snapshot(reader), a)
            @test isequal(snapshot(step!(reader)), next)
            @test_throws ArgumentError restore!(build(; limit = 3), path)
        end
        bad = deepcopy(a)
        bad.impulse[1][2] += 0.5
        serialize(raw, bad)
        @test_throws ArgumentError load_checkpoint!(st, raw)
        @test isequal(snapshot(st), next)
    end
end

@testset "Integer and partial turns $variable $proper $nodal" for variable in (false, true),
    proper in (false, true),
    nodal in (false, true)

    winding_test(variable, proper, nodal)
end
