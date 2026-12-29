using HybridPlasmaPIC, LinearAlgebra
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads()
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
using Random, Test, Serialization
include(joinpath(pwd(), "test/models/support/radiating_empic.jl"))
include(joinpath(pwd(), "test/models/support/saved_states.jl"))
function exactcounts()
    rng = Xoshiro(226)
    count = 0
    for T in (Float32, Float64), n in (1, 2, 3, 5, 13, 127)
        for j = 1:600
            v = zero(Q)
            for k = 1:12
                h = ldexp(
                    T(1) + rand(rng, T),
                    rand(rng, exponent(floatmin(T))+9:exponent(floatmax(T))-5),
                )
                v += Q(h / n)
                q = H._empic_receiver_min_intervals(v, T, n)
                @assert q <= k (T, n, k, v, q)
                count += 1
            end
        end
    end
    println(count, " admissible sums retained")
    for T in (Float32, Float64), n in (1, 2, 3, 5)
        p = precision(T)
        threshold = Q(1) + Q(2)^-(p + 2) + Q(2)^-(2p + 3)
        @assert H._empic_receiver_min_intervals(threshold, T, n) == 3
        @assert H._empic_receiver_min_intervals(Q(0), T, n) == 0
    end
    @assert H._empic_receiver_min_intervals(Q(nextfloat(1 / 8 / 3)), Float64, 3) == 2
end
function calendar()
    n = 0
    # Enumerate exact deposits and the following cooling histories
    # independently of the validator and production update routine.
    for cap in (0, 3, 7), p in (0, 1, 2, 3, 8), dt in (1 // 4, 1 // 2), steps = 1:6
        for arrivals in Iterators.product(ntuple(_ -> (0, 1, 4, 10), steps)...)
            stored = absorbed = released = 0 // 1
            last = 0
            for (i, a) in enumerate(arrivals)
                loss = min(stored, p * dt)
                take = min(cap - (stored - loss), a)
                stored += take - loss
                absorbed += take
                released += loss
                a > 0 && (last = i - 1)
            end
            config = (; capacity = Q(cap), fraction = Q(1), cooling_power = Q(p))
            before = (
                absorbed = (energy = Q(absorbed), momentum = (Q(0), Q(0), Q(0))),
                released = Q(released),
            )
            st = (
                coefficients = (1.0, 1.0),
                identities = ((nothing, 1), (nothing, 0)),
                variable_dt = false,
            )
            event = (report = (initial = (last = (Q(last * dt), Q((steps - 1) * dt)),),),)
            H._empic_receiver_calendar(
                st,
                config,
                event,
                before,
                steps + 1,
                Q(sum(arrivals)),
                Q(dt),
                nothing,
            )
            n += 1
        end
    end
    println(n, " finite receiver histories retained")
end
function archive_probe()
    capacity = Q(2)^-20
    make() = beam(
        (; species_dt = [3 / 8, 0], event_budget = 16);
        variable_dt = false,
        receiver = (; capacity, cooling_power = 3capacity),
    )
    run = make()
    step!(run...)
    set_empic_schedule!(first(run); species_dt = [1.0, 0])
    for i = 2:5
        step!(run...)
    end
    s = H._checkpoint_state(run...)
    forged = deepcopy(s)
    for endpoint in (:before, :after), path in ((:released,), (:absorbed, :energy))
        forged = put(x -> x + capacity / 4, :receiver_history, endpoint, path...)(forged)
    end
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        archive = joinpath(dir, "archive")
        archive_run(archive, run...; rng_seed = 1)
        meta = H.load_run(archive).meta
        dest = make()
        step!(dest...)
        for data in (forged, s)
            H.save_run(archive, data, meta)
            serialize(raw, data)
            for (read, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                if data === forged
                    @test_throws "collection differs from its kick calendar" read(dest..., path)
                    @assert first(dest).source_clock == (1 / 4, 1)
                else
                    read(dest..., path)
                    @assert first(dest).source_clock == (5 / 4, 5)
                end
            end
        end
    end
    println("rejected coordinated changes in both formats, clean continuations restored")
end
median(xs) = sort!(collect(xs))[11]
function perfprobe()
    capacity = Q(2)^-20
    for calendar in (false, true), variable_dt in (false, true)
        opts = calendar ? (; species_dt = [8.0, 0], event_budget = 16) : (;)
        run = beam(opts; variable_dt, receiver = (; capacity, cooling_power = capacity / 16))
        for i = 1:8
            step!(run...)
        end
        st = first(run)
        radiation_ledger(st)
        vals = [@timed radiation_ledger(st) for _ = 1:21]
        println(
            "ledger calendar=",
            calendar,
            " variable_dt=",
            variable_dt,
            " median(us)=",
            round(median(t.time for t in vals) * 1e6, digits = 2),
            " bytes=",
            median(t.bytes for t in vals),
        )
    end
end
exactcounts();
calendar();
flush(stdout);
archive_probe();
perfprobe();
