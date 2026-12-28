using HybridPlasmaPIC, LinearAlgebra
println((;
    VERSION,
    path = pathof(HybridPlasmaPIC),
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
))
function state()
    ps = [ParticleSet{1,Float64}(3; q, m = 1) for q in (-1, 1)]
    for p in ps
        p.x[1] .= 0:2
        fill!(p.weight, 1.0)
        fill!(p.v[2], p.q)
    end
    st = ImplicitEMPICStepper(
        FourierGrid((3,), (3.0,)),
        CIC(),
        ps;
        c = 2,
        nonlinear_atol = 1e-10,
        nonlinear_rtol = 0,
    )
    init!(st, ps)
    step!(st, ps, 1 / 4)
    @assert maximum(abs, st.fields.E[2] .+ 0.5 / (1 + 1 / 32)) < 128e-10
    @assert st.last_report.delta_field > 0
    return st
end
function trial(st)
    times = Float64[]
    bytes = Int[]
    for i = 1:31
        a = @timed implicit_em_diagnostics(st)
        @assert all(
            n -> isequal(getfield(a.value.last_report, n), getfield(st.last_report, n)),
            fieldnames(typeof(st.last_report)),
        ) && st.step[] == 1
        push!(times, 1000 * a.time)
        push!(bytes, a.bytes)
    end
    return sort(times)[16], sort(bytes)[16]
end
function main()
    st = state()
    trial(st)
    GC.gc()
    rows = [trial(st) for i = 1:11]
    ms = first.(rows)
    println((;
        median = sort(ms)[6],
        allocated = sort(last.(rows))[6],
        ms,
        peak = Int(Sys.maxrss()),
    ))
end
main()
