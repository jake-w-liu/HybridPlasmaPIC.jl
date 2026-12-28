using LinearAlgebra
BLAS.set_num_threads(1)
using FFTW
FFTW.set_num_threads(1)
@show Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() VERSION
using HybridPlasmaPIC, Random, Test, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function together(T; rec = true, section = 2^20)
    g = FourierGrid((4,), (one(T),))
    p = [ParticleSet{1,T}(1; q, m) for (q, m) in ((-1, 1), (1, 4))]
    for s = 1:2
        p[s].x[1][1] = T(1 / 8)
        p[s].weight[1] = 1
        p[s].id[1] = s
    end
    p[1].v[2][1] = 1
    recombination =
        rec ?
        (;
            rate = 2^20,
            policy = :unequal_weight,
            rng = Xoshiro(8),
            neutral_transport = :ballistic,
        ) : nothing
    st = IonizingElectrostaticPIC(
        g,
        p;
        rng = Xoshiro(3),
        neutral_inventory = 1,
        cross_section = section,
        E_iz = 1 / 8,
        recombination,
    )
    init!(st, p)
    st, p
end
function altered(T, rec)
    r = together(T; rec)
    step!(r..., T(1 / 16))
    raw = H._checkpoint_state(r...)
    if rec
        @test raw.last.events == 1 && raw.last.field_work == 0
        @test all(isempty(ps.id) for ps in r[2])
        bad = (; raw.last..., field_work = Q(-1))
        changed = (; raw..., last = bad, total = bad)
        dest = together(T)
    else
        @test raw.last.events == 1
        rate = nextfloat(zero(T))
        changed = (; raw..., cross_section = rate)
        dest = together(T; rec, section = rate)
        r2 = together(T; rec, section = rate)
        @test H._collision_probability(rate, one(T), T(1 / 16)) == 0
        step!(r2..., T(1 / 16))
        @test r2[1].last.events == 0
    end
    return test_record(dest, changed, rec ? :field : :rate)
end
function alternate(T)
    g = FourierGrid((2,), (T(1),))
    ps = [ParticleSet{1,T}(2; q, m) for (q, m) in ((-1, 1), (1, 4))]
    for (s, p) in enumerate(ps)
        p.id .= (2s - 1, 2s)
        p.weight .= s == 1 ? (1, 2) : (2, 1)
        p.x[1] .= (1 / 8, 5 / 8)
    end
    ps[1].v[2][2] = T(5)
    area = (energy = (0.0, 1.0), cross_section = (2^20, 2^20), above_table = :hold)
    rec =
        (; rate = 2^20, policy = :unequal_weight, rng = Xoshiro(8), neutral_transport = :ballistic)
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 1,
        cross_section = area,
        E_iz = 12,
        rng = Xoshiro(3),
        recombination = rec,
    )
    init!(st, ps)
    step!(st, ps, T(1 / 16))
    s = H._checkpoint_state(st, ps)
    @test s.events[2].electron_velocity[2] == 5
    @test s.source.last.kinetic_loss == 12
    @test s.source.inner.species[1].v[2][1] == 1
    changed = deepcopy(s)
    changed.source.inner.species[1].v[2][1] = T(5)
    alt = (; changed.source.last..., recoil = (Q(0), Q(2), Q(0)))
    changed = (; changed..., source = (; changed.source..., last = alt, total = alt))
    return test_record((st, ps), changed, :residual)
end
function test_record(destination, changed, scenario)
    outcome = mktempdir() do dir
        path = joinpath(dir, "phase.bin")
        serialize(path, changed)
        try
            load_checkpoint!(destination..., path)
            return :accepted
        catch err
            err isa ArgumentError || rethrow()
            println((; scenario, err))
            return :rejected
        end
    end
    println((; scenario, outcome))
    return outcome
end
expected = Dict(
    "before" => (:accepted, :accepted, :accepted),
    "fields" => (:rejected, :accepted, :accepted),
    "after" => (:rejected, :rejected, :rejected),
)
for T in (Float32, Float64)
    @testset "Recombination and primary transitions $T" begin
        @test (altered(T, true), altered(T, false), alternate(T)) == expected[only(ARGS)]
    end
end
