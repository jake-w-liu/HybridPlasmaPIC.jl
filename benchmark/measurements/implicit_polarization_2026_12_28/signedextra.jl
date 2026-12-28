using HybridPlasmaPIC, Test, Serialization
import CUDA
include(joinpath(@__DIR__, "src/test/device/support/cuda_implicit_yee_em.jl"))
function opposition(order)
    n = 8
    layers = length(order)
    x = repeat(collect(0:n-1); inner = layers)
    weights = repeat([0x1p59, 1.0, 0x1p59][order], n)
    velocity = repeat([0.5, 0.5, -1.5][order], n)
    p = ParticleSet{1,Float64}(length(x); q = 0x1p-30, m = 0x1p-10)
    ions = ParticleSet{1,Float64}(length(x); q = -ldexp(1.0, -30), m = 0x1p100)
    for ps in (p, ions)
        ps.x[1] .= x
        ps.weight .= weights
    end
    p.v[2] .= velocity
    return init!(
        cuda_implicit_yee_em_stepper(
            (8,),
            (8.0,),
            [resident(p), resident(ions)];
            E = map(device, (zeros(n), fill(0x1p20, n), zeros(n))),
            dt = 1.0,
            response_frequency = 32.0,
            c = 2.0,
            max_iterations = 48,
        ),
    )
end
@testset "Kinetic, grid and work row agreement and damaged receipt" begin
    for order in ([1, 2, 3], [1, 3, 2], [2, 3, 1])
        st = opposition(order)
        a = snapshot(step!(st))
        Q = Rational{BigInt}
        truth = (
            ntuple(d -> sum(sum(Q, Array(w.work[d])) for w in st.motion), 3)...,
            map(v -> sum(Q, Array(v)), st.field_work)...,
        )
        old = (
            ntuple(d -> sum(Q(sum(w.work[d])) for w in st.motion), 3)...,
            map(v -> Q(sum(v)), st.field_work)...,
        )
        actual = a.latest.work
        println((;
            order,
            truth = map(Float64, truth),
            legacy = map(Float64, old),
            observed = map(Float64, actual),
        ))
        @test all(
            abs(t - x) <= 16eps() * max(1, abs(t)) && sign(t) == sign(x) for
            (t, x) in zip(truth, actual)
        )
        @test !iszero(actual[1])
        @test max(a.latest.gauss, a.latest.continuity) < 1e-11
        mktempdir() do dir
            arc = joinpath(dir, "arc")
            raw = joinpath(dir, "raw")
            archive_run(arc, st; rng_seed = 93)
            save_checkpoint(raw, st)
            damaged = (; a..., latest = (; a.latest..., work = (zero(Q), Base.tail(actual)...)))
            serialize(raw, damaged)
            save_run(arc, damaged, load_run(arc).meta)
            for (reader, file) in ((load_checkpoint!, raw), (load_archive!, arc))
                @test_throws "solve receipt" reader(st, file)
                @test isequal(snapshot(st), a)
            end
        end
        @test !st.busy[]
    end
end
