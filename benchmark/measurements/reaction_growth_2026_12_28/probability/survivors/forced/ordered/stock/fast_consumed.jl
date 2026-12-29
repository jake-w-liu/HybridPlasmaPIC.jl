using HybridPlasmaPIC, LinearAlgebra, FFTW, Test, Random, Serialization
const H = HybridPlasmaPIC
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5" && startswith(pathof(H), pwd())
@assert Threads.nthreads() == 1 == BLAS.get_num_threads() == FFTW.get_num_threads()
include(joinpath(pwd(), "benchmark/source_restart.jl"))
function capture(T, policy, dir)
    g = FourierGrid((2,), (one(T),))
    e = ParticleSet{1,T}(3; q = -1, m = 1)
    i = ParticleSet{1,T}(3; q = 1, m = 4)
    e.x[1] .= (1 / 8, 3 / 16, 1 / 8)
    i.x[1] .= (1 / 8, 7 / 8, 7 / 8)
    e.id .= 1:3
    i.id .= 4:6
    e.weight .= i.weight .= 1
    e.v[2] .= (2^20, 2^20, 0)
    i.v[2][1] = 2^20
    ps = [e, i]
    cfg = (
        rate = T(2^20),
        policy = :unequal_weight,
        rng = Xoshiro(17),
        neutral_transport = :ballistic,
    )
    opt = policy === :ballistic_residence ? (; residence_budget = 8) : (;)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 0,
        cross_section = T(1),
        E_iz = T(1 / 8),
        rng = Xoshiro(43),
        recombination = cfg,
        reuse_products = policy,
        opt...,
    )
    init!(st, ps)
    step!(st, ps, T(1 / 16))
    step!(st, ps, T(1 / 16))
    @test st.last.events == 1
    @test st.product_stock.available == [0]
    state = deepcopy(H._checkpoint_state(st, ps))
    edited = deepcopy(state)
    edited.source.inner.species[1].v[2][1] = zero(T)
    @test all(v -> maximum(abs, view(v, 1:2)) < 1 / 1024, edited.source.inner.species[1].v)
    raw = joinpath(dir, "wrong")
    serialize(raw, edited)
    H.save_run(raw * ".arc", edited, H.capture_metadata(rng_seed = 43))
    for (loader, path) in ((load_checkpoint!, raw), (load_archive!, raw * ".arc"))
        @test_throws "survivors require a chance" loader(st, ps, path)
        @test same(state, H._checkpoint_state(st, ps))
        @test !st.busy[]
    end
end
@testset "A hot donor spent on this step still rules out an earlier miss" begin
    mktempdir() do dir
        for T in (Float64, Float32), policy in (true, :cell_local, :ballistic_residence)
            capture(T, policy, dir)
        end
    end
end
