include("base.jl")
# Report cumulative cycles alongside elapsed time because this workstation is shared.
function cycles()
    thread = ccall((:GetCurrentThread, "kernel32"), stdcall, Ptr{Cvoid}, ())
    count = Ref{UInt64}(0)
    ok = ccall(
        (:QueryThreadCycleTime, "kernel32"),
        stdcall,
        Cint,
        (Ptr{Cvoid}, Ref{UInt64}),
        thread,
        count,
    )
    ok != 0 || error("Current-thread cycle counter failed")
    count[]
end
function sample(f, g, y, steps)
    GC.gc(false)
    id = Threads.threadid()
    before = cycles()
    timing = @timed f(g, y, 0.5, steps)
    elapsed = cycles() - before
    @assert Threads.threadid() == id
    (;
        value = timing.value,
        ms = 1e3 * timing.time,
        bytes = timing.bytes,
        gc = 1e3 * timing.gctime,
        elapsed,
    )
end
function time_row(io, name, g, y)
    methods = (Old._continuous_motion, Fix._continuous_motion, Candidate._continuous_motion)
    for f in methods
        sample(f, g, y, 128)
    end
    rounds = ((1, 2, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1), (2, 1, 3), (1, 3, 2))
    cr = Float64[]
    cf = Float64[]
    wr = Float64[]
    wf = Float64[]
    for j = 1:12
        k = mod1(j, length(rounds))
        steps = length(g.n) == 1 ? 1024 : 512
        runs = Dict(i => sample(methods[i], g, y, steps) for i in rounds[k])
        a, b, c = map(i -> runs[i], 1:3)
        @assert isequal(a.value, b.value) && isequal(b.value, c.value)
        push!(cr, c.elapsed / a.elapsed)
        push!(cf, c.elapsed / b.elapsed)
        push!(wr, c.ms / a.ms)
        push!(wf, c.ms / b.ms)
        println(
            io,
            join(
                (
                    name,
                    j,
                    steps,
                    a.ms,
                    b.ms,
                    c.ms,
                    a.elapsed,
                    b.elapsed,
                    c.elapsed,
                    a.bytes,
                    b.bytes,
                    c.bytes,
                    a.gc,
                    b.gc,
                    c.gc,
                ),
                '	',
            ),
        )
    end
    println((;
        name,
        median_cycles = median(cr),
        cycles_wrap = median(cf),
        median_time = median(wr),
        time_wrap = median(wf),
        fewer_cycles = count(<(1), cr),
        faster = count(<(1), wr),
    ))
    flush(io)
    flush(stdout)
end
function main()
    println((;
        VERSION,
        thread = Threads.threadid(),
        cores = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
        cycles = cycles(),
    ))
    open(joinpath(folder, "timed_tensor.tsv"), "w") do io
        println(
            io,
            "name	pair	steps	old_ms	wrap_ms	tensor_ms	old_cycles	wrap_cycles	tensor_cycles	old_bytes	wrap_bytes	tensor_bytes	old_gc	wrap_gc	tensor_gc",
        )
        for name in (
            "line_cic",
            "line_tsc",
            "line_pcs",
            "plane_cic",
            "plane_tsc",
            "plane_pcs",
            "box_pcs",
            "line_ngp",
        )
            g, y = problem(name)
            time_row(io, name, g, y)
        end
    end
end
@time main()
