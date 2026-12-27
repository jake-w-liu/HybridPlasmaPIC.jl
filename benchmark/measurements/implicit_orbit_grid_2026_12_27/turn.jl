using HybridPlasmaPIC, Serialization, Test
const H = HybridPlasmaPIC
const dir = mktempdir()
const BASE = only(ARGS) == "original"
@assert BASE || only(ARGS) == "repaired"
println("Julia ", VERSION, " threads ", Threads.nthreads())
function line(T, boundary = :specular; legs = 2, kinematics = :nonrelativistic)
    g = YeeGrid((4,), (T(4),); boundaries = (boundary == :periodic ? :periodic : :pec,))
    p = ParticleSet{1,T}(1; q = 0, m = 1)
    p.x[1][1] = p.weight[1] = one(T)
    p.v[1][1] = -one(T)
    species = [p]
    st = ImplicitYeeEMPICStepper(
        g,
        species;
        shape = YeeTriangularCloud(T(0.5)),
        particle_boundary = boundary,
        subcycles = legs,
        kinematics,
    )
    return init!(st, species), species
end
function probe(T, shift; legs = 2)
    st, species = line(T; legs)
    path = joinpath(dir, "$T-$legs.ser")
    expected = (zero(T), one(T), (1, 0))
    for i = 1:2
        step!(st, species, T(1 / 8))
    end
    save_checkpoint(path, st, species)
    function finish()
        step!(st, species, T(3 / 4))
        p = only(species)
        return (only(p.x[1]), only(p.v[1]), implicit_yee_em_diagnostics(st).specular_wall.counts)
    end
    @assert finish() == expected
    state = deserialize(path)
    phase = state.orbit_phase.orbit
    phase.positions[1] += shift
    phase.interval.opening[1] += shift
    @assert T(phase.positions[1]) == only(state.species[1].x[1])
    serialize(path, state)
    accepted = false
    observed = nothing
    try
        load_checkpoint!(st, species, path)
        accepted = true
        observed = finish()
    catch e
        e isa ArgumentError || rethrow()
        println("Returned ", sprint(showerror, e))
    end
    println((;
        T,
        legs,
        base2_digits = ndigits(denominator(shift); base = 2),
        dyadic = ispow2(denominator(shift)),
        accepted,
        expected,
        observed,
    ))
    if BASE && ispow2(denominator(shift))
        @test accepted && observed == (zero(T), -one(T), (0, 0))
    else
        @test !accepted && isnothing(observed)
    end
end
@testset "Terminal reflection" for T in (Float32, Float64)
    for n in (2, 4)
        q = denominator(Rational{BigInt}(nextfloat(zero(T))))
        probe(T, big(1) // (2q^2); legs = n)
        probe(T, big(1) // (q^2); legs = n)
        probe(T, big(1) // (3q); legs = n)
    end
end
println("peak=", Sys.maxrss())
