using HybridPlasmaPIC, Random, FFTW, Test, LinearAlgebra, Serialization
FFTW.set_num_threads(1)
const H = HybridPlasmaPIC
@show VERSION Sys.CPU_NAME Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    H,
)
@assert startswith(pathof(H), pwd())
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
function setup(T, budget, cas)
    D = cas === :pair ? 1 : 2
    n = cas === :pair ? 3 : 2
    g = FourierGrid(ntuple(_ -> 4, D), ntuple(_ -> one(T), D))
    ps = [ParticleSet{D,T}(n; q = sign * 2.0^-60, m = sign < 0 ? 1 : 4) for sign in (-1, 1)]
    ps[2].id .+= n
    for p in ps
        p.weight .= 2
        p.weight[end] = 1
        for d = 1:D
            p.x[d][1] = d == 1 || cas === :corner ? 5 / 8 : 11 / 16
            n == 3 && (p.x[d][2] = 7 / 8)
            p.x[d][end] = p.q < 0 ? 7 / 8 : 5 / 8
            p.v[d][1:end-1] .= 1
        end
    end
    ps[1].v[3][end] = 1
    recombination =
        (; rate = 2^20, policy = :unequal_weight, rng = Xoshiro(8), neutral_transport = :ballistic)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 0,
        E_iz = 1 / 8,
        cross_section = 1 / 1024,
        rng = Xoshiro(3),
        recombination,
        reuse_products = :ballistic_residence,
        residence_budget = budget,
    )
    return (init!(st, ps), ps)
end
function compare(T, cas, steps, limit, valid)
    reference = setup(T, 6, cas)
    trial = setup(T, limit, cas)
    for model in (reference, trial)
        step!(model..., 1 / 2)
        @test first(model).recombination.last.events == (cas === :pair ? 2 : 1)
    end
    outcome = true
    for h in steps
        step!(reference..., h)
        @test first(reference).total.events == 0
        outcome || continue
        before = deepcopy(H._checkpoint_state(trial...))
        try
            step!(trial..., h)
        catch ex
            @test ex isa ArgumentError
            @test occursin("segment budget exhausted", sprint(showerror, ex))
            @test isequal(H._checkpoint_state(trial...), before)
            outcome = false
        end
    end
    @test outcome == valid
    target = setup(T, limit, cas)
    before = deepcopy(H._checkpoint_state(target...))
    damaged = merge(H._checkpoint_state(reference...), (residence_budget = limit,))
    accepted = try
        H._restore_checkpoint_state!(target..., damaged)
        true
    catch ex
        @test ex isa ArgumentError
        @test occursin("segment budget exhausted", sprint(showerror, ex))
        @test isequal(H._checkpoint_state(target...), before)
        false
    end
    println((; T, cas, steps, limit, valid, accepted))
    valid &&
        accepted &&
        @test isequal(H._checkpoint_state(target...), H._checkpoint_state(trial...))
    return valid != accepted
end
@testset "Multiple donors, simultaneous and staggered crossings" begin
    bad = 0
    for T in (Float32, Float64),
        (cas, steps, limit, valid) in (
            (:pair, (1 / 2,), 5, false),
            (:pair, ntuple(_ -> 11 / 32, 3), 5, false),
            (:pair, ntuple(_ -> 5 / 16, 3), 4, true),
            (:corner, (1 / 2,), 3, true),
            (:corner, (1 / 2,), 2, false),
            (:stagger, (1 / 2,), 4, false),
            (:stagger, (1 / 2,), 5, true),
        )

        bad += compare(T, cas, steps, limit, valid)
    end
    @show bad Sys.maxrss()
    @test iszero(bad)
end
