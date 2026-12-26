using HybridPlasmaPIC, Serialization, Test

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
