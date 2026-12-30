using HybridPlasmaPIC, Serialization, Test

@testset "The supplied interval resolves the shortest Yee half leg" for T in (Float32, Float64),
    boundary in (:periodic, :pec)

    g = YeeGrid((4,), (T(4),); boundaries = (boundary,))
    particles = [ParticleSet{1,T}(1; q = 0, m = 1) for _ = 1:2]
    for ps in particles
        ps.x[1][1] = ps.v[1][1] = ps.weight[1] = one(T)
    end
    st = ImplicitYeeEMPICStepper(
        g,
        particles;
        shape = YeeTriangularCloud(T(1 / 2)),
        subcycles = (2, 4),
        particle_boundary = boundary === :periodic ? :periodic : :reject,
    )
    init!(st, particles)
    limit = 8floatmin(T)
    short = prevfloat(BigFloat(limit))
    @test short < limit == T(short)
    @test_throws "each particle half interval before conversion" step!(st, particles, short)
    @test iszero(st.time[]) && iszero(st.step[]) && st.last_report === nothing
    @test step!(st, particles, BigFloat(limit)) === st
    @test st.time[] == limit && st.step[] == 1
    @test step!(st, particles, 0) === st
end

@testset "Rounded equal substeps can skip a clock value" for T in (Float32, Float64)
    bounds = (2floatmin(T), floatmax(T))
    accepts(t, n, final = zero(T)) = HybridPlasmaPIC._substep_first_clock(t, n, bounds, final)
    function replay(h, n, t = zero(T))
        for _ = 1:n
            t += h / n
        end
        return t
    end
    first, final = T(1.5), T(3 / 8)
    # Adjacent full durations bracket an unattainable first clock.
    @test replay(first, 3) == first
    @test replay(nextfloat(first), 3) == nextfloat(first, 2)
    @test !accepts(nextfloat(first), 3)
    @test !accepts(nextfloat(first + final), 3, final)
    @test !HybridPlasmaPIC._substep_first_clock(first, 3, (nextfloat(T(0.5)), one(T)))
    for n in (2, 3, 5, 7, 11, 64), h in (2n * floatmin(T), T(1 / 10), first, nextfloat(first))
        t = replay(h, n)
        @test accepts(t, n)
        @test accepts(replay(final, n, t), n, final)
    end
end

# With zero fields and no particles, changing the duration leaves every
# residual and work term unchanged. The clock is the only discriminator.
function change_interval(saved, time, dt)
    r = saved.last_report
    changes = (; time, dt)
    fields = map(name -> get(changes, name, getfield(r, name)), fieldnames(typeof(r)))
    return merge(saved, (; time, last_dt = dt, last_report = typeof(r)(fields...)))
end

@testset "Two resolved implicit intervals require two resolved half steps each" for T in (
    Float32,
    Float64,
)
    particles = [ParticleSet{1,T}(0; q = -1, m = 1)]
    st =
        ImplicitEMPICStepper(FourierGrid((5,), (T(5),)), CIC(), particles; c = T(2), max_newton = 0)
    init!(st, particles)
    for _ = 1:2
        step!(st, particles, T(1 / 8))
    end
    mktempdir() do directory
        path = joinpath(directory, "state")
        save_checkpoint(path, st, particles)
        saved = deserialize(path)
        tiny = floatmin(T)
        before = st.last_report
        serialize(path, change_interval(saved, 3tiny, 2tiny))
        @test_throws "clock cannot follow" load_checkpoint!(st, particles, path)
        @test st.time[] == T(1 / 4)
        @test st.last_dt[] == T(1 / 8)
        @test st.last_report === before
        for name in fieldnames(typeof(before))
            @test isequal(getfield(st.last_report, name), getfield(saved.last_report, name))
        end
        serialize(path, change_interval(saved, 4tiny, 2tiny))
        load_checkpoint!(st, particles, path)
        @test st.time[] == 4tiny
        @test step!(st, particles, zero(T)) === st
    end
end
