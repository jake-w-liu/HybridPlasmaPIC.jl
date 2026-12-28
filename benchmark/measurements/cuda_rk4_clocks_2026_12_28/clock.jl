include("../cuda_principal_pressure_2026_12_28/setup.jl")
import MPI
@assert !MPI.Initialized()
snapshot(st) = cuda_hybrid_host_snapshot(st)

function phase(T, shape, nb, diagonal)
    n = (4,)
    tiny = floatmin(T)
    dt = 12nb * tiny
    ps = ParticleSet{1,T}(4)
    ps.x[1] .= 0:3
    function make()
        cuda_hybrid_stepper(
            n,
            T.(n),
            HybridModel(IsothermalElectrons(zero(T))),
            resident(ps);
            shape,
            dt,
            NB = nb,
        )
    end
    st = init!(make())
    for i = 1:2
        step!(st)
    end
    valid = snapshot(st)
    @test valid.time == 2dt && valid.step == 2
    # With two completed intervals, the opening time must be a legal
    # first RK4 interval. 2floatmin cannot support even one RK4 stage.
    opening = (diagonal ? 6 : 2) * tiny
    @test opening / nb / 6 < tiny
    bad = (; valid..., time = dt + opening)
    mktempdir() do tmp
        raw = joinpath(tmp, "raw")
        save_checkpoint(raw, st)
        reader = make()
        load_checkpoint!(reader, raw)
        @test isequal(snapshot(reader), valid)
        invalid = joinpath(tmp, "invalid")
        serialize(invalid, bad)
        @test_throws ArgumentError load_checkpoint!(reader, invalid)
        @test snapshot(reader).time === valid.time
        old = read(raw)
        st.time = bad.time
        @test_throws ArgumentError save_checkpoint(raw, st)
        @test read(raw) == old
        @test_throws ArgumentError step!(st)
        st.time = valid.time
        @test isequal(snapshot(st), valid)
    end
    println((; T, shape, nb, opening, dt))
    flush(stdout)
end

@testset "Inferred opening of a completed RK4 interval" begin
    for (T, shape) in ((Float64, CIC()), (Float32, NGP()), (Float64, NGP())), nb in (1, 3)
        phase(T, shape, nb, nb == 3)
    end
end
