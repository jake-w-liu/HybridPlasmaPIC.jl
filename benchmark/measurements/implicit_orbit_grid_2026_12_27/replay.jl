using HybridPlasmaPIC, Test, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const mode, directory = ARGS
@assert mode in ("write", "read")
mkpath(directory)
println((; julia = VERSION, threads = Threads.nthreads(), mode))
function setup(T, kinematics, closed)
    grid = YeeGrid((4,), (T(4),); boundaries = (closed ? :pec : :periodic,))
    p = ParticleSet{1,T}(1; q = 0, m = 1)
    p.x[1][1] = 1
    p.weight[1] = 1
    p.v[1][1] = -one(T)
    species = [p]
    st = ImplicitYeeEMPICStepper(
        grid,
        species;
        shape = YeeTriangularCloud(T(0.5)),
        particle_boundary = closed ? :specular : :periodic,
        subcycles = 4,
        kinematics,
        c = T(2),
    )
    return init!(st, species), species
end
function last_output(st, species)
    p = only(species)
    orbit = H._pyee_orbit_state(st.orbit_phase)
    return (;
        x = only(p.x[1]),
        v = only(p.v[1]),
        exact = only(orbit.positions),
        time = st.time[],
        step = st.step[],
    )
end
function check(T, kinematics, closed)
    st, species = setup(T, kinematics, closed)
    stem = joinpath(directory, "$T-$kinematics-$closed")
    raw = stem * ".ser"
    archive = stem * ".run"
    if mode == "write"
        for h in (T(1 / 8), T(3 / 32), T(1 / 16), T(0.1))
            step!(st, species, h)
        end
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 34)
        a = last_output(st, species)
        step!(st, species, T(7 / 8))
        b = last_output(st, species)
        @test (b.x < 1) == closed
        @test b.v == (closed ? 1 : -1)
        serialize(stem * ".ref", (a, b))
    else
        a, b = deserialize(stem * ".ref")
        for (loader, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            loader(st, species, path)
            @test last_output(st, species) == a
            step!(st, species, T(7 / 8))
            @test last_output(st, species) == b
        end
        # A later record lacks the first interval. Test the universal
        # resolution bound, allowing for the reciprocal Lorentz factor.
        saved = deserialize(raw)
        damaged = H._pyee_orbit_state(saved.orbit_phase)
        shift = Q(nextfloat(zero(T)))^5
        damaged.positions[1] += shift
        damaged.interval.opening[1] += shift
        @test_throws "exact subcycle coordinate" H._restore_checkpoint_state!(st, species, saved)
        @test last_output(st, species) == b
        println((;
            T,
            kinematics,
            closed,
            denominator_bits = ndigits(denominator(b.exact); base = 2) - 1,
            x = b.x,
            v = b.v,
        ))
    end
end
@testset "Variable intervals and raw/archive replay" begin
    for T in (Float32, Float64),
        kinematics in (:nonrelativistic, :relativistic),
        closed in (true, false)

        check(T, kinematics, closed)
    end
end
