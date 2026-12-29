using HybridPlasmaPIC, Random, FFTW, Test, LinearAlgebra, Serialization
FFTW.set_num_threads(1)
const H = HybridPlasmaPIC
@show VERSION Sys.CPU_NAME Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(
    H,
)
@assert startswith(pathof(H), pwd())
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
function model(T, budget, section, cell)
    g = FourierGrid((4,), (one(T),))
    ps = [ParticleSet{1,T}(2; q = sign * 2.0^-60, m = sign < 0 ? 1 : 4) for sign in (-1, 1)]
    ps[2].id .+= 2
    for p in ps
        p.weight .= (2, 1)
        p.x[1] .= (5 / 8, (2 * (p.q < 0 ? cell : (cell == 4 ? 2 : 4)) - 1) / 8)
        p.v[1][1] = 1
    end
    ps[1].v[2][2] = 1
    recombination =
        (; rate = 2^20, policy = :unequal_weight, rng = Xoshiro(8), neutral_transport = :ballistic)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 0,
        E_iz = 1 / 8,
        cross_section = section,
        rng = Xoshiro(3),
        recombination,
        reuse_products = :ballistic_residence,
        residence_budget = budget,
    )
    return (init!(st, ps), ps)
end
function check(T, h, extra, section, cell)
    permitted = section == 0 || h ≤ 1 / 4
    original = model(T, 3, section, cell)
    limited = model(T, 2, section, cell)
    for run in (original, limited)
        step!(run..., 1 / 2)
        @test first(run).recombination.last.events == 1
    end
    if permitted
        step!(limited..., h)
    else
        previous = deepcopy(H._checkpoint_state(limited...))
        @test_throws "segment budget exhausted" step!(limited..., h)
        @test isequal(H._checkpoint_state(limited...), previous)
    end
    step!(original..., h)
    extra && step!(original..., 1 / 16)
    state = H._checkpoint_state(original...)
    @test state.residence_budget == 3
    edited = merge(state, (residence_budget = 2,))
    accepted = try
        H._restore_checkpoint_state!(limited..., edited)
        true
    catch ex
        @assert ex isa ArgumentError
        println(sprint(showerror, ex))
        false
    end
    println((;
        T,
        h,
        extra,
        section,
        cell,
        births = first(original).total.events,
        permitted,
        accepted,
    ))
    return permitted != accepted
end
bad = 0
for T in (Float32, Float64),
    (h, extra, section, cell) in (
        (1 / 2, false, 1 / 1024, 4),
        (1 / 2, true, 1 / 1024, 4),
        (1 / 2, false, 0, 4),
        (1 / 4, false, 1 / 1024, 4),
        (1 / 2, false, 2^20, 3),
    )

    global bad += check(T, h, extra, section, cell)
end
@show bad Sys.maxrss()
@assert iszero(bad)
