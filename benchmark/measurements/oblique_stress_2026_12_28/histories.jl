using HybridPlasmaPIC, LinearAlgebra, FFTW, SHA, Test
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
println((;
    VERSION,
    pkg = pathof(HybridPlasmaPIC),
    n = Threads.nthreads(),
    f = FFTW.get_num_threads(),
    b = BLAS.get_num_threads(),
))
flush(stdout)
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert samefile(pkgdir(HybridPlasmaPIC), pwd())
const SHORT = joinpath(pwd(), "benchmark", "measurements", "oblique_upstream_2026_12_28")
length(ARGS) >= 2 || error("Use histories.jl OUTPUT long or OUTPUT SETTINGS...")
include(joinpath(@__DIR__, "..", "oblique_upstream_2026_12_28", "setup.jl"))
include("moments.jl")
function sample(io, st, h)
    f = st.fields
    for v in (f.B..., f.n, f.ui..., f.J..., f.E..., f.pe, h.B, h.protons, h.helium)
        @assert all(isfinite, v)
        write(io, v)
    end
    flush(io)
end
function scalars(io, st, i)
    c = st.cumulative
    r = st.last_report
    t = r === nothing ? 0.0 : r.time
    println(
        io,
        join(
            (
                i,
                t,
                Float64.(c.kick_momentum)...,
                Float64.((
                    c.kick_energy,
                    c.event_energy,
                    c.field.outward_poynting,
                    c.field.current_work,
                    c.field.sat_work,
                    c.field.delta_magnetic,
                    c.electron_enthalpy[1],
                    c.energy_residual[1],
                ))...,
            ),
            '\t',
        ),
    )
    flush(io)
end
function run(dir, params, seed, reflect, eta; full = false)
    id = "s$(seed)_h$(params[1])_p$(params[2])_r$(Int(reflect))_e$(eta)"
    if full
        st, ions = _oblique_shock_model(
            (; _OBLIQUE_BASE..., width = WIDTH),
            seed;
            pressure_force = :enthalpy_gradient,
        )
        steps = 4000
        id *= "_full"
    else
        st, ions = initial(params..., seed, reflect, eta)
        steps = STOP
    end
    println((; id, initial = Base.summarysize((st, ions)), steps))
    flush(stdout)
    history = Any[]
    base = joinpath(dir, id)
    start = time_ns()
    elapsed = 0.0
    bytes = 0
    open(base * ".mom", "w") do mom
        open(base * ".bin", "w") do io
            open(base * ".fields", "w") do out
                open(base * ".txt", "w") do sc
                    for i = 0:steps
                        if i > 0
                            s = @timed step!(st, ions, DT)
                            if i > 1
                                elapsed += s.time
                                bytes += s.bytes
                            end
                        end
                        if iszero(i % SKIP)
                            emit(io, st, ions, i)
                            h = _oblique_shock_profile(i * DT, st, ions)
                            h.time in _OBLIQUE_TIMES && push!(history, h)
                            sample(out, st, h)
                            scalars(sc, st, i)
                            recordmoments(mom, st, ions)
                        end
                        if iszero(i % 200) || i == 1
                            println((;
                                id,
                                i,
                                loop = (time_ns() - start) / 1e9,
                                elapsed,
                                bytes,
                                rss = Sys.maxrss(),
                            ))
                            flush(stdout)
                        end
                    end
                end
            end
        end
    end
    hash = bytes2hex(open(sha256, base * ".bin"))
    println((; id, elapsed, bytes, hash, final = Base.summarysize((st, ions)), rss = Sys.maxrss()))
    if full
        @assert length(history) == 9
        m = _oblique_means(identity.(history))
        println(m)
    else
        line =
            only(filter(s -> first(split(s, '\t')) == id, readlines(joinpath(SHORT, "runs.tsv"))))
        @test last(split(line, '\t')) == hash
    end
    flush(stdout)
    return nothing
end
mkpath(ROOT)
@testset "oblique controlled histories" begin
    for a in ARGS[2:end]
        if a == "long"
            run(ROOT, CASES[1], 1, true, 0.0; full = true)
        else
            k, seed, i = parse.(Int, split(a, ','))
            run(ROOT, CASES[k], seed, PARAMS[i]...)
        end
        GC.gc(true)
    end
end
