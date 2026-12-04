using HybridPlasmaPIC, Test, Serialization

function io_clock_run(State, ::Type{T}, variant; target = false) where {T}
    g = FourierGrid((3,), (T(2π),))
    closure = IsothermalElectrons(T(target ? 0.2 : 0.1))
    if State === HallMHDState
        st = State(g, HallMHDModel(closure))
        fill!(st.fields.n, one(T))
        fill!(st.fields.B[1], one(T))
        return st, ()
    end
    count = target ? 1 : 3
    hybrid = State in (HybridStepper, CAMCLStepper)
    function population(q, m, density)
        ps = ParticleSet{1,T}(count; q, m)
        load_lattice!(ps, (zero(T),), g.L, (count,))
        set_density_weight!(ps, T(density), g)
        foreach(a -> fill!(a, T(0.001)), ps.v)
        return ps
    end
    if hybrid
        st = State(g, HybridModel(closure), CIC(), count)
        fill!(st.fields.B[1], one(T))
        first = population(one(T), one(T), variant ? 0.5 : 1)
        particles = variant ? [first, population(T(2), T(4), 0.25)] : first
        State === HybridStepper ? init!(st, particles) : init_camcl!(st, particles)
        return st, (particles,)
    end
    st = State(g, count; mobile = variant, mi = T(16), c = T(target ? 4 : 3), n_sub = 2)
    electrons = population(-one(T), one(T), 1)
    ions = variant ? population(one(T), T(16), 1) : nothing
    init_empic!(st, electrons, ions)
    return st, (electrons, ions)
end

io_clock_step!(st::HybridStepper, args, dt) = step!(st, args..., dt; NB = 2)
io_clock_step!(st::CAMCLStepper, args, dt) = step_camcl!(st, args..., dt; NB = 2)
io_clock_step!(st::Union{EMPIC1D,EMPIC}, args, dt) = step_empic!(st, args..., dt)
io_clock_step!(st::HallMHDState, args, dt) = step_hall_mhd!(st, dt)

io_clock_buffers(st::Union{HybridStepper,CAMCLStepper}) =
    (st.Ep..., st.Bp..., st.vpred..., st.xmid..., st.work)
io_clock_buffers(st::EMPIC1D) = (st.Exp, st.Eyp, st.Bzp, st.work, st.Exi, st.Eyi, st.Bzi, st.worki)
io_clock_buffers(st::EMPIC) =
    (st.Ep..., st.Bp..., st.mide..., st.worke, st.Epi..., st.Bpi..., st.midi..., st.worki)
io_clock_buffers(st::HallMHDState) = ()

function io_clock_bytes(value)
    io = IOBuffer()
    serialize(io, value)
    return take!(io)
end

io_clock_state(st, args) = HybridPlasmaPIC._checkpoint_state(st, args...)
io_clock_snapshot(st, args) = io_clock_bytes((io_clock_state(st, args), io_clock_buffers(st)))

# Every solver clock validator, with both population layouts (single/collection,
# immobile/mobile) represented once; the clock path does not depend on the layout.
const IO_CLOCK_FAMILIES = (
    (HybridStepper, false),
    (CAMCLStepper, true),
    (EMPIC1D, true),
    (EMPIC, false),
    (HallMHDState, false),
)

@testset "Checkpoint clocks keep exact origins and reject invalid times" begin
    # Clock handling is generic in T. A signed-zero origin is only observable
    # before stepping; a positive origin is accepted at step 0 (legacy contract)
    # and also checked after a live step.
    T = Float64
    for (State, variant) in IO_CLOCK_FAMILIES,
        (origin, live) in ((T(-0.0), false), (T(2), false), (T(2), true))

        source, args = io_clock_run(State, T, variant)
        source.time[] = origin
        live && io_clock_step!(source, args, T(0.001))
        target, destination = io_clock_run(State, T, variant; target = true)
        mktempdir() do dir
            checkpoint = joinpath(dir, "checkpoint.bin")
            archive = joinpath(dir, "archive.bin")
            malformed = joinpath(dir, "malformed.bin")
            save_checkpoint(checkpoint, source, args...)
            archive_run(archive, source, args...; rng_seed = 9)
            checkpoint_bytes, archive_bytes = read(checkpoint), read(archive)
            @test io_clock_bytes(load_archive(archive).state) == checkpoint_bytes

            # Non-finite and negative clocks reject before writing or restoring.
            valid, saved_time = deserialize(checkpoint), source.time[]
            before, buffers = io_clock_snapshot(target, destination), io_clock_buffers(target)
            for time in T[NaN, -1]
                source.time[] = time
                @test_throws ArgumentError save_checkpoint(checkpoint, source, args...)
                @test read(checkpoint) == checkpoint_bytes
                @test_throws ArgumentError archive_run(archive, source, args...; rng_seed = 9)
                @test read(archive) == archive_bytes
                serialize(malformed, merge(valid, (; time)))
                @test_throws ArgumentError load_checkpoint!(target, destination..., malformed)
                @test io_clock_snapshot(target, destination) == before
                @test all(map(===, buffers, io_clock_buffers(target)))
            end
            source.time[] = saved_time

            @test load_checkpoint!(target, destination..., checkpoint) === target
            @test isequal(target.time[], source.time[])
            @test io_clock_bytes(io_clock_state(target, destination)) ==
                  io_clock_bytes(io_clock_state(source, args))
            for dt in T[0.001, 0.0007]
                io_clock_step!(source, args, dt)
                io_clock_step!(target, destination, dt)
                @test target.time[] === source.time[]
                @test io_clock_bytes(io_clock_state(target, destination)) ==
                      io_clock_bytes(io_clock_state(source, args))
            end
        end
    end
end

@testset "Checkpoint clock boundary contract" begin
    T = Float64
    # A saved terminal state need not be able to advance its counter.
    @test HybridPlasmaPIC._validate_checkpoint_clock_state(
        (time = floatmax(T), step = typemax(Int)),
        T,
    ) === nothing
    @test_throws ArgumentError HybridPlasmaPIC._validate_checkpoint_clock_state(
        (time = one(T), step = -1),
        T,
    )
    @test_throws ArgumentError HybridPlasmaPIC._validate_checkpoint_clock_state(
        (time = 1, step = 0),
        T,
    )
end
