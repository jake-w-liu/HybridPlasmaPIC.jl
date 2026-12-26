# Write with the earlier package, then run the checks in another Julia process.
using HybridPlasmaPIC, Serialization, Test

const mode, directory = ARGS
mode in ("write", "check") || error("use write or check, followed by the record directory")
println("Julia ", VERSION, ", threads ", Threads.nthreads(), ", ", mode)

function line(T, boundary, legs)
    periodic = boundary == :periodic
    grid = YeeGrid((4,), (T(4),); boundaries = (periodic ? :periodic : :pec,))
    p = ParticleSet{1,T}(1; q = 0, m = 1)
    p.x[1][1] = p.weight[1] = one(T)
    p.v[1][1] = boundary == :specular ? -one(T) : zero(T)
    species = [p]
    st = ImplicitYeeEMPICStepper(
        grid,
        species;
        shape = YeeTriangularCloud(T(0.5)),
        particle_boundary = boundary,
        subcycles = legs,
    )
    return init!(st, species), species
end

function write_pair(name, st, species)
    save_checkpoint(name, st, species)
    archive_run(name * ".run", st, species; rng_seed = 34)
end

function check_pair(verify, name, st, species)
    for (read!, path) in ((load_checkpoint!, name), (load_archive!, name * ".run"))
        read!(st, species, path)
        implicit_yee_em_diagnostics(st)
        verify()
    end
end

function refused(st, species, record, message)
    path = joinpath(directory, "damaged")
    serialize(path, record)
    try
        load_checkpoint!(st, species, path)
    catch err
        err isa ArgumentError && occursin(message, err.msg) || rethrow()
        return true
    end
    return false
end

function clocks(T, boundary, legs)
    st, species = line(T, boundary, legs)
    name = joinpath(directory, "$T-$boundary-$legs")
    minimum_dt = 2legs * floatmin(T)
    if mode == "write"
        @test_throws ArgumentError step!(st, species, prevfloat(minimum_dt))
        for _ = 1:3
            step!(st, species, minimum_dt)
        end
        step!(st, species, one(T))
        return write_pair(name, st, species)
    end
    opening(phase) = legs == 1 ? phase : phase.interval
    check_pair(name, st, species) do
        @test opening(st.orbit_phase).opening_time === 3minimum_dt
        step!(st, species, T(0.25))
        @test (st.step[], st.time[]) == (5, T(1.25))
    end
    state = deserialize(name)
    o = opening(state.orbit_phase)
    for start in (minimum_dt / 2, prevfloat(3minimum_dt))
        @test start + state.last_dt == state.time
        witness = typeof(o)(start, o.opening, o.velocity, o.fields, o.solution)
        phase = state.orbit_phase
        bad = legs == 1 ? witness : typeof(phase)(phase.positions, witness)
        rejected = refused(st, species, (; state..., orbit_phase = bad), "opening clock")
        println("$T $boundary legs=$legs start=$start rejected=$rejected")
        @test rejected
    end
end

function plates(T)
    st, species = line(T, :specular, 2)
    p = only(species)
    for i = 0:2
        name = joinpath(directory, "$T-plate-$i")
        if mode == "write"
            write_pair(name, st, species)
            step!(st, species, T(1 / 8))
            continue
        end
        function finish()
            step!(st, species, T(1 - i / 8))
            return (
                only(p.x[1]),
                only(p.v[1]),
                implicit_yee_em_diagnostics(st).specular_wall.counts,
            )
        end
        check_pair(name, st, species) do
            @test finish() == (0, 1, (1, 0))
        end
        state = deserialize(name)
        phase = state.orbit_phase.orbit
        shift = 1 // ((i == 2 ? 3 : 1) * big(2)^(precision(T) + 2))
        phase.positions[1] += shift
        i > 0 && (phase.interval.opening[1] += shift)
        @test T(phase.positions[1]) == only(state.species[1].x[1])
        rejected = refused(st, species, state, "subcycle")
        println("$T plate step=$i rejected=$rejected", rejected ? "" : " closing=$(finish())")
        @test rejected
    end
end

@testset "Compatible Yee histories" begin
    for T in (Float32, Float64)
        for (boundary, legs) in ((:reject, 1), (:reject, 4), (:periodic, 2))
            clocks(T, boundary, legs)
        end
        plates(T)
    end
end
