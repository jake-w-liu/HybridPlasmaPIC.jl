using HybridPlasmaPIC, Random, Statistics, Serialization
const H = HybridPlasmaPIC
function setup(n, dt, rng = Xoshiro(42))
    g = FourierGrid((2,), (2.0,))
    p = ParticleSet{1,Float64}(n; q = 1.0, m = 1.0)
    p.x[1] .= repeat([0.25, 0.50, 1.25, 1.50], n ÷ 4)
    p.v[2] .= repeat([1.0, -1.0, 1.0, -1.0], n ÷ 4)
    fill!(p.weight, 2 / n)
    P = [p]
    inner = HybridStepper(g, HybridModel(IsothermalElectrons(0.1)), CIC(), 0)
    fill!(inner.fields.B[1], 1.0)
    s = CollisionalHybridStepper(
        inner,
        P;
        dt,
        rng,
        coulomb_log = 1.0,
        epsilon0 = 1.0,
        weight_to_number = 1.0,
        u_floor = 1.0,
    )
    init!(s, P)
    return s, P
end
function pulse!(s, P, k)
    for _ = 1:k
        step!(s, P, s.dt)
    end
    return nothing
end
function guard!(s, k)
    for _ = 1:k
        H._validate_collisional_boundary(s)
    end
    return nothing
end
function clock!(s, count)
    s.source_time = s.inner.time[] = H._fixed_step_replayed_time(s.dt, count)
    s.source_count = s.inner.step[] = count
end
function controls(path, n, mode)
    h = 0.1
    s, P = setup(n, h)
    pulse!(s, P, 6)
    @assert s.source_time == 0.6
    t = s.source_time
    s.inner.time[] = s.source_time = 6h
    before = copy(s.rng)
    try
        save_checkpoint(path, s, P)
        error("bad save")
    catch e
        e isa ArgumentError || rethrow()
        println((; n, writer = sprint(showerror, e)))
    end
    try
        step!(s, P, h)
        println((; n, correct = t + h, actual = s.source_time, advanced = s.rng != before))
        @assert mode == "before" && s.source_time != t + h && s.rng != before
    catch e
        e isa ArgumentError || rethrow()
        println((; n, live = sprint(showerror, e), advanced = s.rng != before))
        @assert mode != "before" && s.source_time == 6h && s.rng == before
    end
end
function profile(path, n, rng)
    # dt is small enough for 128 warm steps. Use identical saved inputs for each trial.
    h, batch = 1 / 128, 64
    s, P = setup(n, h, rng)
    pulse!(s, P, 6)
    for count in (6, 1 << 50)
        clock!(s, count)
        save_checkpoint(path, s, P)
        source = deserialize(path)
        reset!() = H._restore_checkpoint_state!(s, P, deepcopy(source))
        warm = @timed pulse!(s, P, batch)
        expected = H._checkpoint_state(s, P)
        @assert s.source_count == count + batch && s.source_time == h * (count + batch)
        guard!(s, 4096)
        reset!()
        GC.gc()
        samples = map(1:11) do i
            reset!()
            guard = @timed guard!(s, 4096)
            cost = @timed pulse!(s, P, batch)
            @assert s.source_time == expected.source_time && s.rng == expected.rng
            @assert s.inner.fields.B == expected.fields.B && P[1].v == expected.inner.species[1].v
            (;
                guard_ns = guard.time * 1e9 / 4096,
                guard_bytes = guard.bytes,
                step_us = cost.time * 1e6 / batch,
                step_bytes = cost.bytes / batch,
            )
        end
        println((; n, count, batch, samples))
        println((;
            n,
            count,
            median_guard_ns = median(getproperty.(samples, :guard_ns)),
            guard_bytes = maximum(getproperty.(samples, :guard_bytes)),
            median_step_us = median(getproperty.(samples, :step_us)),
            step_bytes = median(getproperty.(samples, :step_bytes)),
            final_time = s.source_time,
            peak = Sys.maxrss(),
        ))
        flush(stdout)
    end
end
function main()
    mode = only(ARGS)
    println((; mode, julia = VERSION, threads = Threads.nthreads(), cpu = Sys.CPU_NAME))
    mktempdir() do d
        path = joinpath(d, "state.bin")
        controls(path, 4, mode)
        for generator in (Xoshiro, MersenneTwister), n in (4, 1024)
            println((; generator, n))
            profile(path, n, generator(42))
        end
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
