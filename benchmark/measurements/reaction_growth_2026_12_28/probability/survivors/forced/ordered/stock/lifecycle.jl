using HybridPlasmaPIC, LinearAlgebra, FFTW, Serialization, Random, Test
const H = HybridPlasmaPIC
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5" && startswith(pathof(H), pwd())
@assert Threads.nthreads() == 1 == BLAS.get_num_threads() == FFTW.get_num_threads()
include(joinpath(pwd(), "benchmark/source_restart.jl"))
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
function setup(T, policy, tabulated)
    # Two cells have no nonzero derivative mode. The traveling ion reaches
    # x=1/2 on the first step and x=1/8 on the second.
    g = FourierGrid((2,), (one(T),))
    e = ParticleSet{1,T}(5; q = -1, m = 1)
    i = ParticleSet{1,T}(3; q = 1, m = 4)
    e.x[1] .= (1 / 8, 1 / 8, 1 / 4, 1 / 8, 3 / 8)
    i.x[1] .= (1 / 8, 7 / 8, 3 / 4)
    e.weight .= (2, 1, 1, 2, 1)
    i.weight .= (2, 1, 4)
    e.id .= (8, 4, 3, 1, 2)
    i.id .= (7, 5, 6)
    e.v[2] .= (0, 3 / 8, 0, 5 / 8, 5 / 8)
    i.v[1][2] = T(-6)
    ps = [e, i]
    seed = first(
        k for k = 1:512 if begin
            rng = Xoshiro(k)
            P = -expm1(T(-1 / 2))
            p = -expm1(T(-1 / 4))
            rand(rng, T) < P && rand(rng, T) >= p && rand(rng, T) >= p && rand(rng, T) < P
        end
    )
    recombination =
        (rate = T(2), policy = :unequal_weight, rng = Xoshiro(seed), neutral_transport = :ballistic)
    options = policy === :ballistic_residence ? (; residence_budget = 16) : (;)
    area = T(2^20)
    section =
        tabulated ? (energy = (T(0), T(1)), cross_section = (area, area), above_table = :hold) :
        area
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 0,
        cross_section = section,
        E_iz = T(1 / 8),
        rng = Xoshiro(229),
        recombination,
        reuse_products = policy,
        options...,
    )
    return init!(st, ps), ps
end
function inspect(T, policy, tabulated, dir)
    st, ps = setup(T, policy, tabulated)
    step!(st, ps, T(1 / 16))
    @test st.last.events == 0
    @test only(st.recombination.events).ids == (8, 7)
    @test st.product_stock.available == [2]
    step!(st, ps, T(1 / 16))
    @test st.recombination.events[2].ids == (1, 5)
    @test st.recombination.events[2].after == (1, 0)
    @test st.product_stock.available == [0, 1]
    @test ps[1].v[2][1:4] == T[3/8, 0, 3/8, 3/8]
    @test ps[1].id == [4, 3, 1, 2, 9, 11]
    @test ps[2].id == [6, 10, 12]
    @test st.last.recoil == (0, 1 // 2, 0)
    @test st.last.kinetic_loss == 1 // 4
    @test st.last.events == 2
    @test st.nextid == 13
    @test st.recombination.transport.elapsed == 1 // 8
    @test st.step == 2 && st.time == 1 / 8
    @test map(x -> x.product, st.product_stock.uses) == [1, 1]
    saved = deepcopy(H._checkpoint_state(st, ps))
    feedback, forced = H._ionizing_es_replay_products(st, saved.source, saved)
    @test feedback.available == [0, 1]
    @test forced !== nothing
    edited = deepcopy(saved)
    edited.source.inner.species[1].v[2][2] = 1
    check, required = H._ionizing_es_replay_products(st, edited.source, edited)
    for k in (1, 0, 2, 1, 2, 0, 1)
        @test required(2, k) == (k < 2)
        @test check.available == [0, 1] == feedback.available
        @test st.product_stock.available == [0, 1]
    end
    path = joinpath(dir, "lifecycle")
    save_checkpoint(path, st, ps)
    archive_run(path * ".arc", st, ps; rng_seed = 229)
    serialize(path * ".bad", edited)
    H.save_run(path * ".bad.arc", edited, H.capture_metadata(rng_seed = 229))
    step!(st, ps, max(T(2.0^-40), eps(T(1 / 8))))
    next = deepcopy(H._checkpoint_state(st, ps))
    for (loader, suffix) in ((load_checkpoint!, ""), (load_archive!, ".arc"))
        fresh = setup(T, policy, tabulated)
        loader(fresh..., path * suffix)
        @test same(saved, H._checkpoint_state(fresh...))
        for repeat = 1:4
            @test_throws "survivors require a chance" loader(fresh..., path * ".bad" * suffix)
            @test same(saved, H._checkpoint_state(fresh...))
            @test !fresh[1].busy[]
            @test fresh[1].product_stock.available == [0, 1]
        end
        step!(fresh..., zero(T))
        @test same(saved, H._checkpoint_state(fresh...))
        step!(fresh..., max(T(2.0^-40), eps(T(1 / 8))))
        @test same(next, H._checkpoint_state(fresh...))
    end
    @test saved.source.inner.species[1].v[2][2] == 0
    println((; T, policy, tabulated, peak = Sys.maxrss()))
    flush(stdout)
end
@testset "Earlier optional row skipped to fit a later changed residual" begin
    mktempdir() do dir
        for T in (Float64, Float32),
            policy in (:cell_local, true, :ballistic_residence),
            tabulated in (false, true)

            inspect(T, policy, tabulated, dir)
        end
    end
end
