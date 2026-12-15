using HybridPlasmaPIC, Test, Serialization
import MPI

function clock_snapshot(st, ps)
    # Include particle buffers and every solver workspace; omit the FFT plan,
    # whose foreign pointers are unrelated to the simulation clock.
    fields = (; (name => getfield(st, name) for name in fieldnames(typeof(st)) if name != :g)...)
    io = IOBuffer()
    serialize(io, (fields, ps))
    return take!(io)
end

function clock_case(family, D, T; n_sub = 1, populated = false)
    g = FourierGrid(ntuple(_ -> 4, D), ntuple(_ -> T(2π), D))
    if family === HallMHDState
        st = HallMHDState(g, HallMHDModel(IsothermalElectrons(zero(T))))
        st.fields.n .= one(T)
        if populated
            for I in CartesianIndices(g.n)
                st.fields.n[I] += T(0.1) * cos(T(I[1] - 1) * g.dx[1])
            end
            st.fields.ui[1] .= T(0.2)
        end
        return st, nothing, dt -> step_hall_mhd!(st, dt)
    end
    electron = family === EMPIC1D || family === EMPIC
    np = populated ? prod(g.n) : 0
    ps = ParticleSet{D,T}(np; q = electron ? -one(T) : one(T))
    if populated
        load_lattice!(ps, ntuple(_ -> zero(T), D), g.L, g.n)
        set_density_weight!(ps, one(T), g)
        ps.v[1] .= T(0.2)
    end
    if electron
        st = family(g, np; n0 = populated ? one(T) : zero(T), n_sub)
        init_empic!(st, ps)
        return st, ps, dt -> step_empic!(st, ps, dt)
    end
    st = family(g, HybridModel(IsothermalElectrons(zero(T))), CIC(), np)
    initialize, advance = family === HybridStepper ? (init!, step!) : (init_camcl!, step_camcl!)
    initialize(st, ps)
    return st, ps, dt -> advance(st, ps, dt; NB = 2)
end

# Every rejected advance must leave the full solver state byte-identical.
function clock_rejects_unchanged(advance, st, ps, dt)
    before = clock_snapshot(st, ps)
    @test_throws ArgumentError advance(dt)
    @test clock_snapshot(st, ps) == before
end

# The clock preflight is generic in T, so Float64 covers it for every family.
# The Float32 HallMHD pass is the suite's only Float32 step_hall_mhd! run.
@testset "Clock rejection preserves moving populations and evolving fields" begin
    for (family, D, T) in (
        (HybridStepper, 2, Float64),
        (CAMCLStepper, 2, Float64),
        (HallMHDState, 2, Float64),
        (EMPIC1D, 1, Float64),
        (EMPIC, 2, Float64),
        (HallMHDState, 2, Float32),
    )
        st, ps, advance = clock_case(family, D, T; populated = true)
        st.step[] = typemax(Int)
        clock_rejects_unchanged(advance, st, ps, T(0.01))
        st.step[] = 0
        st.time[] = one(T)
        clock_rejects_unchanged(advance, st, ps, eps(T) / 4)
        st.time[] = floatmax(T)
        clock_rejects_unchanged(advance, st, ps, floatmax(T))
        st.time[] = zero(T)
        before = clock_snapshot(st, ps)
        advance(T(0.01))
        @test clock_snapshot(st, ps) != before
        @test st.time[] == T(0.01)
    end
end

@testset "Solver clocks reject overflow and invalid history before state mutation" begin
    T = Float64
    # D = 2 runs populated above; these empty cases cover the other dimensions.
    for family in (HybridStepper, CAMCLStepper, HallMHDState, EMPIC), D in (1, 3)
        st, ps, advance = clock_case(family, D, T)
        @test advance(floatmax(T)) === st
        @test st.time[] == floatmax(T)
        @test st.step[] == 1
        clock_rejects_unchanged(advance, st, ps, floatmax(T))

        st, ps, advance = clock_case(family, D, T)
        advance(T(0.01))
        st.step[] = typemax(Int) - 1
        @test advance(T(0.01)) === st
        @test st.step[] == typemax(Int)
        clock_rejects_unchanged(advance, st, ps, T(0.01))
        # dt = 0 is a no-op ahead of clock validation, even at a saturated step
        before = clock_snapshot(st, ps)
        @test advance(zero(T)) === st
        @test clock_snapshot(st, ps) == before

        for (time, step) in ((T(NaN), 1), (-one(T), 1), (zero(T), -1))
            st.time[] = time
            st.step[] = step
            clock_rejects_unchanged(advance, st, ps, T(0.01))
        end
    end
end

@testset "Completed histories use the duration actually added" begin
    H = HybridPlasmaPIC
    T = Float64
    h = T(0.25)
    @test H._validate_hybrid_clock_phase(h, 1, h) === nothing
    @test_throws ArgumentError H._validate_hybrid_clock_phase(h / 2, 1, h)
    @test H._validate_hybrid_clock_phase(T(2), 0, zero(T)) === nothing
    @test H._validate_empic_clock_phase(T(2), 0, zero(T), zero(T)) === nothing
    # Repeated rounded fast additions can leave time below the full interval.
    fast = ldexp(one(T), -precision(T))
    @test H._validate_empic_clock_phase(one(T), 1, T(4), fast) === nothing
    @test_throws ArgumentError H._validate_empic_clock_phase(fast / 2, 1, T(4), fast)
end

@testset "EM clocks preflight the actual sequence of substep additions" begin
    T = Float64
    for family in (EMPIC1D, EMPIC)
        st, ps, advance = clock_case(family, 1, T; n_sub = 3)
        st.time[] = prevfloat(floatmax(T), 2)
        # Three separately rounded increments overflow, even though the single
        # full-step addition rounds to floatmax(T). Checking only time+dt misses it.
        dt = T(2.4) * eps(floatmax(T))
        @test isfinite(st.time[] + dt)
        clock_rejects_unchanged(advance, st, ps, dt)

        # First half-step reaches 1. The second is exactly half an ulp at
        # 1 and rounds back to 1, although adding the full step would advance.
        st, ps, advance = clock_case(family, 1, T; n_sub = 2, populated = true)
        st.time[] = prevfloat(one(T))
        clock_rejects_unchanged(advance, st, ps, eps(T))

        # The public clock retains the established fast-step rounding.
        st, ps, advance = clock_case(family, 1, T; n_sub = 3)
        expected = zero(T)
        for dt in T.((0.1, 0.03, 0.27, 0.005))
            for _ = 1:3
                expected += dt / 3
            end
            advance(dt)
            @test st.time[] === expected
        end
        @test st.step[] == 4
        # Saturated step count is rejected once a real history exists.
        st.step[] = typemax(Int)
        clock_rejects_unchanged(advance, st, ps, T(0.01))
    end
end

@testset "MPI clock rejects invalid advancement before moment reduction or mutation" begin
    ensure_mpi_initialized!()
    ctx = create_cartesian_communicator(LogicalRankLayout((1,)); comm = MPI.COMM_SELF)
    status = GPUAwareMPIStatus(false, false, false, :test, "CPU clock test")
    try
        T = Float64
        st, ps, _ = clock_case(HybridStepper, 1, T)
        mpi_init!(st, ps, ctx; gpu_status = status)
        advance = dt -> mpi_step!(st, ps, ctx, dt; NB = 2, gpu_status = status)
        advance(floatmax(T))
        clock_rejects_unchanged(advance, st, ps, floatmax(T))
        st.time[] = zero(T)
        st.step[] = typemax(Int)
        clock_rejects_unchanged(advance, st, ps, T(0.01))
    finally
        free_mpi_communicator!(ctx)
    end
end
