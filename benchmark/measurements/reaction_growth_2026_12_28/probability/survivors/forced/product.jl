include(joinpath(pwd(), "benchmark/measurements/reaction_growth_2026_12_28/begin.jl"))
include(joinpath(pwd(), "benchmark/source_restart.jl"))
function trial(T, policy, loader)
    g = FourierGrid((4,), (one(T),))
    ps = pair(g, 4; speed = 0, q = T(2^-60), charge = false)
    e, i = ps
    e.x[1] .= (1 / 8, 1 / 8, 3 / 16, 1 / 8)
    i.x[1] .= (1 / 8, 1 / 8, 7 / 8, 7 / 8)
    e.v[2][4] = T(5 / 8)
    rec =
        (rate = T(2^20), policy = :unequal_weight, rng = Xoshiro(8), neutral_transport = :ballistic)
    opts = policy == :ballistic_residence ? (residence_budget = 16,) : (;)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 0,
        cross_section = 2^20,
        E_iz = 1 / 8,
        rng = Xoshiro(3),
        recombination = rec,
        reuse_products = policy,
        opts...,
    )
    init!(st, ps)
    step!(st, ps, T(1 / 16))
    @assert st.recombination.last.events == 2
    step!(st, ps, T(1 / 16))
    @assert st.last.events == 1 && e.v[2][2] == T(3 / 8)
    snapshot = deepcopy(H._checkpoint_state(st, ps))
    data = deepcopy(snapshot)
    file = joinpath(TMP, "file")
    data.source.inner.species[1].v[2][1] = one(T)
    if loader === load_checkpoint!
        serialize(file, data)
    else
        archive_run(file, st, ps; rng_seed = 3)
        H.save_run(file, data, H.load_run(file).meta)
    end
    result = try
        loader(st, ps, file)
        "ACCEPTED"
    catch e
        sprint(showerror, e)
    end
    unchanged = same(snapshot, H._checkpoint_state(st, ps))
    println((; T, policy, loader, result, unchanged))
    flush(stdout)
    if "check" in ARGS
        @test occursin("escape ionization", result)
        @test unchanged
    else
        @test result == "ACCEPTED"
        @test !unchanged
    end
end
@testset "Orphaned forced product birth" begin
    for T in (Float32, Float64),
        policy in (true, :cell_local, :ballistic_residence),
        loader in (load_checkpoint!, load_archive!)

        trial(T, policy, loader)
    end
end
envcheck()
