using HybridPlasmaPIC, Test, Serialization
import CUDA

CUDA.functional() || error("The implicit electrostatic restart suite requires an NVIDIA GPU")
CUDA.allowscalar(false)

include("support/cuda_implicit_yee_em.jl")

function electrostatic(mean)
    p = ParticleSet{1,Float64}(1; q = 1, m = 1)
    p.x[1][1], p.v[1][1], p.weight[1] = 1.25, 0.1, 0.25
    return init!(
        cuda_implicit_electrostatic_stepper(
            8,
            8.0,
            [resident(p)];
            dt = 0.125,
            background_charge = -0.25 / 8,
            mean_electric = mean,
        ),
    )
end

@testset "Implicit electrostatic writers replay the accepted trajectory" begin
    snap = cuda_implicit_electrostatic_host_snapshot
    st = electrostatic(0.25)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        for k = 0:2
            saved = snap(st)
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 12)
            original = read(raw), read(arc)
            a = k == 0 ? st.fields.Ex : only(st.species).v[1]
            expected = Array(a)
            copyto!(a, expected .+ 0.125)
            @test_throws "replay" save_checkpoint(raw, st)
            @test_throws "replay" archive_run(arc, st; rng_seed = 12)
            @test (read(raw), read(arc)) == original
            copyto!(a, expected)
            @test isequal(snap(st), saved)
            for (restore!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
                @test isequal(snap(restore!(st, file)), saved)
            end
            @test step!(st) === st
        end
    end
end

@testset "The first implicit electrostatic opening retains its initial mean" begin
    snap = cuda_implicit_electrostatic_host_snapshot
    state = electrostatic(0.25)
    seed = snap(state)
    saved = snap(step!(state))
    @test saved.schema == 1
    @test isequal(saved.opening.fields, seed.fields)
    @test sum(seed.fields.Ex) / 8 == 0.25
    @test sum(saved.fields.Ex) / 8 != 0.25
    @test maximum(abs, saved.opening.fields.rho) > 0
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        save_checkpoint(raw, state)
        archive_run(arc, state; rng_seed = 12)
        expected = snap(step!(state))
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            dest = electrostatic(0.25)
            restore!(dest, path)
            @test isequal(snap(dest), saved)
            @test isequal(snap(step!(dest)), expected)
        end

        # Retain the entire nonlinear witness and change only the prescribed mean.
        bad = (; saved..., configuration = (; saved.configuration..., mean_electric = 0.0))
        serialize(raw, bad)
        save_run(arc, bad, load_run(arc).meta)
        other = electrostatic(0.0)
        control = electrostatic(0.0)
        before = snap(other)
        @test before.configuration == bad.configuration
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            @test_throws "implicit initial Gauss field" restore!(other, path)
            @test isequal(snap(other), before)
        end
        @test isequal(snap(step!(other)), snap(step!(control)))
    end
end

@testset "Implicit electrostatic signed TSC source sums" begin
    n = 8
    function sheet(q, weight; velocity = 0.0, empty = false)
        p = ParticleSet{1,Float64}(empty ? 0 : n; q, m = 0x1p79)
        if !empty
            p.x[1] .= 0:(n-1)
            p.weight .= weight
            p.v[1] .= velocity
        end
        return resident(p)
    end
    snap = cuda_implicit_electrostatic_host_snapshot
    for sign in (-1, 1)
        # Every integer-node TSC deposit is dyadic. The two large
        # sheets cancel exactly and cannot neutralize a unit background.
        function stack(balanced, empty = false)
            rows = [
                sheet(sign, 0x1p65; empty),
                sheet(sign, 0.0; empty = true),
                sheet(-sign, 0x1p65; empty),
                sheet(-sign, balanced ? 1.0 : 0.0; empty),
            ]
            return cuda_implicit_electrostatic_stepper(
                n,
                8.0,
                rows;
                dt = 1,
                background_charge = sign,
            )
        end
        @test_throws "neutrality tolerance" init!(stack(false))
        st = init!(stack(true))
        @test all(iszero, snap(st).fields.rho)
        s = snap(step!(st))
        @test all(iszero, s.fields.rho)
        @test all(iszero, s.impulse)
        mktempdir() do dir
            path = joinpath(dir, "signed")
            save_checkpoint(path, st)
            dest = stack(false, true)
            load_checkpoint!(dest, path)
            @test isequal(snap(dest), s)
            bad = deepcopy(s)
            fill!(bad.species[end].weight, 0.0)
            serialize(path, bad)
            @test_throws ArgumentError load_checkpoint!(dest, path)
            @test isequal(snap(dest), s)
        end

        # The two small sheets carry the same current. The two large
        # sheets cancel. Every face sees the full signed impulse 1/8.
        rows = [
            sheet(sign, 0.5; velocity = 1 / 8),
            sheet(-sign, 0.5; velocity = -1 / 8),
            sheet(sign, 0x1p65; velocity = 1 / 8),
            sheet(-sign, 0x1p65; velocity = 1 / 8),
        ]
        moving = init!(cuda_implicit_electrostatic_stepper(n, 8.0, rows; dt = 1, mean_electric = 1))
        state = snap(step!(moving))
        @test state.impulse == fill(sign / 8, n)
        @test state.fields.Ex == fill(1 - sign / 8, n)
        @test all(iszero, state.fields.rho)
        work = cuda_implicit_electrostatic_host_diagnostics(moving).latest.work
        @test work.path == work.grid == sign * (1 - sign / 16)
        @test work.field == -work.grid

        # Gauss admits the alternating field with either bias, but
        # the smaller prescribed mean disappears in binary64 storage.
        positive = [isodd(i) ? 0x1p65 : 0.0 for i = 1:n]
        function alternating(bias)
            pair = [sheet(sign, positive), sheet(-sign, reverse(positive))]
            return cuda_implicit_electrostatic_stepper(n, 8.0, pair; dt = 1, mean_electric = bias)
        end
        @test_throws "initial mean Ex" init!(alternating(sign))
        bias = sign * 0x1p14
        held = snap(init!(alternating(bias)))
        @test sum(Rational{BigInt}, held.fields.Ex) == n * bias
    end
end

@testset "Electrostatic Gauss uses the stored spacing and density" begin
    n, dx = 8, 17 / 16
    # The alternating TSC sheets give ±(1 + 8ε). The product dx*rho
    # falls halfway between adjacent floats. Its rounded value cancels
    # the face difference, while the exact defect is ε/2.
    function alternating(tol)
        rows = [ParticleSet{1,Float64}(n; q, m = 1) for q in (-1, 1)]
        for (s, p) in enumerate(rows)
            p.x[1] .= (0:(n-1)) .* dx
            p.weight[s:2:n] .= 2dx * (1 + 8eps())
            p.weight[(3-s):2:n] .= 0
        end
        return cuda_implicit_electrostatic_stepper(
            n,
            n * dx,
            resident.(rows);
            dt = 1,
            atol = tol,
            rtol = tol,
        )
    end
    strict = alternating(1e-20)
    @test_throws ArgumentError init!(strict)
    @test !strict.initialized && strict.step == 0
    ok = init!(alternating(1e-15))
    f = cuda_implicit_electrostatic_host_snapshot(step!(ok)).fields
    Q = Rational{BigInt}
    for i = 1:n
        jump = Q(f.Ex[i]) - Q(f.Ex[mod1(i - 1, n)])
        @test jump == Q(dx * f.rho[i])
        @test abs(jump - Q(dx) * Q(f.rho[i])) == Q(eps()) / 2
    end
end
