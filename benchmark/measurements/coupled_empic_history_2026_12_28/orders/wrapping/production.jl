using LinearAlgebra, FFTW, Serialization
@assert VERSION == v"1.13.5"
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const base = abspath(ENV["HPIC_ORDER_OUTPUT"])
include(joinpath(pwd(), "validation", "50_coupled_error_control", "run.jl"))
@assert startswith(normpath(pathof(HybridPlasmaPIC)), joinpath(pwd(), "src"))
println((
    VERSION,
    Threads.nthreads(),
    pathof(HybridPlasmaPIC),
    BLAS.get_num_threads(),
    FFTW.get_num_threads(),
    Sys.maxrss(),
))
flush(stdout)

module Run
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
using HybridPlasmaPIC, Serialization
using Main:
    _COUPLED_SETTING,
    _COUPLED_PROFILES,
    _coupled_model,
    _coupled_fields,
    _coupled_state,
    _state_bits,
    _coupled_difference,
    base

function timed(f, profile, h, op)
    t = @timed f()
    open(joinpath(base, "cost.tsv"), "a") do io
        println(
            io,
            join((profile, h, op, t.time, t.bytes, t.gctime, t.compile_time, Sys.maxrss()), "\t"),
        )
    end
    return t.value
end

function width_rows(model, particles)
    diagnostics = electromagnetic_diagnostics(model, particles)
    if model isa PlanarNGPEMPICStepper
        r = diagnostics.last_ngp_macro
        rows = [
            (;
                dt = row.duration,
                norm = Float64(row.smooth.norm),
                jumps = length(row.crossings),
                horizon = row.horizon,
                cuts = [(t.population, t.particle, t.direction) for t in row.crossings],
            ) for row in r.accepted
        ]
        @assert r.source_finish == 1 // 2
        return (; rows, rejects = length(r.rejected), cost = r.costs)
    end
    r = diagnostics.last_error_control_report
    rows = [
        (;
            dt = row.dt,
            norm = Float64(row.norm),
            jumps = 0,
            J0 = stack(vec, row.low.fields.J),
            Jbar = stack(vec, row.high.fields.J),
            charge_split = maximum(abs, row.low.fields.rho_np1 - row.high.fields.rho_np1),
            lowE = stack(vec, row.low.fields.E),
            lowB = stack(vec, row.low.fields.B),
            highE = stack(vec, row.high.fields.E),
            highB = stack(vec, row.high.fields.B),
        ) for row in r.intervals
    ]
    @assert r.finish == 1 // 2
    return (; rows, rejects = length(r.rejections), cost = r.costs)
end

function collect_sweep(profile, h)
    case = _COUPLED_PROFILES[profile]
    t = _COUPLED_SETTING.duration
    phase = () -> _coupled_model(case, t; h_max = h)
    model, particles = timed(phase, profile, h, "build_init")
    opening = _coupled_state(particles, _coupled_fields(model))
    timed(() -> step_empic!(model, particles, t), profile, h, "step")
    endpoint = _coupled_state(particles, _coupled_fields(model))
    details = timed(() -> width_rows(model, particles), profile, h, "diagnostics")
    @assert details.rejects == 0
    @assert abs(sum(x.dt for x in details.rows) - t) < 2e-15
    serialize(joinpath(base, "$(profile)-$(h).bin"), (; opening, endpoint, details))
    println((
        profile,
        h,
        length(details.rows),
        sum(x.jumps for x in details.rows),
        maximum(x.norm for x in details.rows),
        details.cost,
        Sys.maxrss(),
    ))
    flush(stdout)
    return
end

function main()
    for name in Symbol.(ARGS)
        for h in _COUPLED_SETTING.steps
            collect_sweep(name, h)
            GC.gc()
        end
    end
end
main()
end
