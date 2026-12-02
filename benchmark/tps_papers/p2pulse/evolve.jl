# Run with fresh output directory. Only physical parameters and discretization
# enter this process. Independent pole files are accepted by compare.jl ONLY.
using HybridPlasmaPIC: TPSOpenPulse as P
using LinearAlgebra, TOML, SHA
function settings(name)
    pilot = (;
        n = 8,
        degree = 2,
        maxwell_degree = 3,
        orbit_degree = 2,
        energy_order = 4,
        energy_panel_width = 15.0,
        orbit_subcells = 1,
        geometry_order = 12,
        exterior_nx = 8,
        cold_nx = 8,
        perpendicular_degree = 1,
        phase_subdivisions = 1,
    )
    lean = (;
        n = 24,
        degree = 3,
        maxwell_degree = 7,
        orbit_degree = 3,
        energy_order = 6,
        energy_panel_width = 8.0,
        orbit_subcells = 2,
        geometry_order = 24,
        exterior_nx = 12,
        cold_nx = 16,
        perpendicular_degree = 2,
        phase_subdivisions = 2,
    )
    paper = (;
        n = 24,
        degree = 5,
        maxwell_degree = 7,
        orbit_degree = 5,
        energy_order = 10,
        energy_panel_width = 5.0,
        orbit_subcells = 2,
        geometry_order = 32,
        exterior_nx = 24,
        cold_nx = 32,
        perpendicular_degree = 2,
        phase_subdivisions = 4,
    )
    name == "pilot" && return pilot
    name == "lean" && return lean
    name == "phase1" && return merge(paper, (; phase_subdivisions = 1))
    name == "field5" && return merge(paper, (; maxwell_degree = 5))
    name == "paper" && return paper
    throw(ArgumentError("unknown resolution $name"))
end
function run(args)
    length(args) == 5 || error("usage: evolve.jl GRID on|off DT TMAX NEW_OUTPUT")
    grid, pop, dtarg, targ, out = args
    opt = settings(grid)
    pop in ("on", "off") || throw(ArgumentError("expected on or off"))
    dt = parse(Float64, dtarg)
    T = parse(Float64, targ)
    0 < dt <= 1 && isfinite(T) && T >= 1 || throw(ArgumentError("invalid times"))
    steps = round(Int, T / dt)
    stride = round(Int, 1 / dt)
    steps * dt ≈ T && stride * dt ≈ 1 && steps % stride == 0 ||
        error("run must reach integral snapshot times")
    mkdir(out)
    start = time()
    m = P.pulse_model(; opt..., energetic = pop == "on", dt)
    build = time() - start
    nst = sum(o -> length(o.state), m.os)
    h = m.mesh
    println("BUILD seconds=$build phase_states=$nst cold_states=$(length(m.a.state))")
    flush(stdout)
    meta = Dict{String,Any}(string(k) => v for (k, v) in pairs(opt))
    merge!(
        meta,
        Dict(
            "grid" => grid,
            "energetic" => m.energetic,
            "dt" => dt,
            "snapshot_dt" => 1.0,
            "parity" => 0,
            "count" => steps ÷ stride + 1,
            "tmax" => T,
            "lead" => 60.0,
            "damping" => 0.5,
            "buffer" => 24.0,
            "ramp" => 32.0,
            "source_length" => 32.0,
            "omega_c" => 1.5,
            "ky" => 0.35,
            "thermal" => P.T.VT,
            "core_density" => m.src.core_density,
            "beam_amplitude" => m.src.beam_amplitude,
            "complete" => false,
            "phase_states" => nst,
            "cold_states" => length(m.a.state),
            "orbits" => length(m.os),
            "phase_cells" => sum(o -> length(o.geo.width), m.os),
            "maxwell_cells" => h.nt,
            "source_ion_min" => P.K.audit_open_source(m.src).minimum_ion_density,
            "build_seconds" => build,
            "threads" => Threads.nthreads(),
            "blas_threads" => BLAS.get_num_threads(),
            "julia" => string(VERSION),
            "seed" => "none: deterministic analytic Bz; other fields and all particle states zero",
            "git" => readchomp(`git rev-parse HEAD`),
        ),
    )
    md = joinpath(out, "run.toml")
    open(io -> TOML.print(io, meta), md, "w")
    snapshot = joinpath(out, "fields.c128")
    clock = time()
    open(snapshot, "w") do data
        open(joinpath(out, "audits.csv"), "w") do audit
            write(data, m.field[m.inner])
            flush(data)
            println(
                audit,
                "time,maxwell_relative,work,loss,change,energy_relative,continuity_abs,continuity_rel,gauss_abs,gauss_rel,magnetic_abs,magnetic_rel",
            )
            for i = 1:steps
                check = i <= 2 || i % round(Int, 10 / dt) == 0 || i == steps
                report = P.step!(m; audit = check)
                if check
                    w = P.weak_constraints(m, report)
                    all(isfinite, report.defects) && all(isfinite, w) || error("nonfinite balance")
                    println(audit, join((i * dt, values(report.defects)..., values(w)...), ','))
                    flush(audit)
                    report.defects.maxwell_relative < 1e-8 ||
                        error("failed six-field evolution at step $i: $(report.defects)")
                end
                if i % stride == 0
                    all(isfinite, m.field) || error("nonfinite fields")
                    write(data, m.field[m.inner])
                    flush(data)
                end
                if i <= 2 || i % round(Int, 25 / dt) == 0
                    println("STEP $i t=$(i*dt) elapsed=$(time()-clock) norm=$(norm(m.field))")
                    flush(stdout)
                end
            end
        end
    end
    meta["evolution_seconds"] = time() - clock
    meta["total_seconds"] = time() - start
    meta["maxrss_bytes"] = Sys.maxrss()
    meta["field_sha256"] = open(io -> bytes2hex(sha256(io)), snapshot)
    meta["complete"] = true
    open(io -> TOML.print(io, meta), md * ".tmp", "w")
    mv(md * ".tmp", md; force = true)
    println(
        "DONE ",
        meta["total_seconds"],
        "s RSS ",
        meta["maxrss_bytes"],
        " SHA256 ",
        meta["field_sha256"],
    )
end
if abspath(PROGRAM_FILE) == @__FILE__
    run(ARGS)
end
