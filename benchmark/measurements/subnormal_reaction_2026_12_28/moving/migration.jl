include("startup.jl")
using Test, Serialization, Random
const H = HybridPlasmaPIC
const DEST = joinpath(@__DIR__, "logs", "migration")
mkpath(DEST)
function scenario(T, seed, z)
    v = ldexp(one(T), precision(T) + 5)
    r = Xoshiro(seed)
    ntuple(_ -> randn(r, T), 3)
    rand(r, T)
    m = one(T) - 2rand(r, T)
    sy, cx = sincospi(2BigFloat(rand(r, T)))
    trans = (BigFloat(v) - 1) * sqrt((1 - BigFloat(m)) / (1 + BigFloat(m)))
    target = (T(trans * cx), T(trans * sy), T(z))
    g = FourierGrid((2,), (one(T),))
    ps = map(enumerate((-one(T), one(T)))) do (j, q)
        p = ParticleSet{1,T}(1; q, m = (j == 1 ? m : T(4)))
        p.v[3][1] = j == 1 ? v : 0
        p.x[1][1] = T(1 / 4)
        p.weight[1] = 1
        p.id[1] = j
        p
    end
    elastic_neutral = (; nσ = 1, mass = 1, velocity = (0, 0, 1), rng = Xoshiro(seed))
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 1,
        cross_section = 128,
        E_iz = m / 4,
        neutral_velocity = target,
        elastic_neutral,
        rng = Xoshiro(991),
    )
    return init!(st, ps), ps
end
function replay(T, seed, z; write)
    paths = map(s -> joinpath(DEST, "$(T)-seed$(seed)-z$(z)-$(s).bin"), ("raw", "archive", "next"))
    raw, archive, after = paths
    if write
        run = scenario(T, seed, z)
        step!(run..., one(T))
        @show T seed z run[1].last.events
        save_checkpoint(raw, run...)
        archive_run(archive, run...; rng_seed = 991)
        step!(run..., ldexp(one(T), -precision(T) + 3))
        serialize(after, H._checkpoint_state(run...))
    else
        prior, forward = deserialize(raw), deserialize(after)
        for (loader, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            run = scenario(T, seed, z)
            loader(run..., path)
            @test isequal(H._checkpoint_state(run...), prior)
            step!(run..., zero(T))
            @test isequal(H._checkpoint_state(run...), prior)
            step!(run..., ldexp(one(T), -precision(T) + 3))
            @test isequal(H._checkpoint_state(run...), forward)
        end
    end
end
@testset "Read the earlier release's elastic histories" begin
    for (T, seed) in ((Float32, 25), (Float64, 4)), z in (0, 1)
        replay(T, seed, z; write = get(ENV, "AUDIT_EXPECT_FIXED", "") != "1")
    end
end
