# Generate physical trajectories from primary observations. This program has
# no argument for archived final states/reports and never invokes a Python solver.
include("load.jl")
using Serialization
const TOTALS = (:work, :refwork, :extra, :loss, :collision, :source, :beam_work, :beam_impulse)
const COLUMNS = [
    "step",
    "tau",
    "h",
    "iterations",
    "iteration_error",
    "J",
    "field",
    "reference_field",
    "additional_Ehat",
    "wave_energy",
    "tail",
    "energy_error",
    "current_error",
    "gauss_error",
    "min_e",
    "min_i",
    String.(TOTALS)...,
    "mode_work_e",
    "mode_work_i",
    "gain_e",
    "gain_i",
    "flow_e",
    "flow_i",
    "internal_e",
    "internal_i",
    "wave_exposure",
]
function write_toml(path, d)
    open(path * ".new", "w") do io
        TOML.print(io, d; sorted = true)
    end
    mv(path * ".new", path; force = true)
end
function snapshot(
    out,
    c,
    step,
    now,
    status,
    tot,
    modes,
    exposure,
    maxerr,
    code_sha,
    run_sha,
    last_field,
)
    # One local rolling full state, written atomically; comparison consumes
    # non-executable numerical arrays, not Serialization or inferred endpoints.
    path = joinpath(out, "checkpoint.jls")
    history_sha = bytes2hex(open(sha256, joinpath(out, "history.tsv")))
    serialize(
        path * ".new",
        (;
            step,
            now,
            m = c.m,
            tot,
            modes,
            exposure,
            maxerr,
            code_sha,
            run_sha,
            status,
            input_sha = c.input_sha,
            last_field,
            history_sha,
        ),
    )
    mv(path * ".new", path; force = true)
    write_toml(
        joinpath(out, "status.toml"),
        Dict(
            "status" => status,
            "step" => step,
            "tau" => now,
            "endpoint" => c.stop,
            "code_sha256" => code_sha,
            "input_sha256" => c.input_sha,
            "max_energy_error" => maxerr[1],
            "max_current_error" => maxerr[2],
            "max_gauss_error" => maxerr[3],
            "additional_work" => tot[:extra],
            "work_difference" => tot[:work] - tot[:refwork] - tot[:extra],
        ),
    )
end
# A crash can leave flushed diagnostic rows ahead of the atomic full state.
# Keep that tail as adverse/interrupted evidence; restore only the prefix whose
# *bytes* were committed alongside this checkpoint. Never synthesize rows.
function restore_history!(path, step, digest)
    lines = readlines(path; keep = true)
    at = findfirst(l -> startswith(l, string(step, "\t")), lines)
    isnothing(at) && error("checkpoint row missing")
    prefix = join(lines[1:at])
    bytes2hex(sha256(prefix)) == digest || error("checkpoint history prefix changed")
    if at < length(lines)
        ahead = path * ".interrupted-after-$step"
        ispath(ahead) && error("unreviewed interrupted tail already exists: $ahead")
        write(ahead, join(lines[at+1:end]))
        write(path * ".new", prefix)
        mv(path * ".new", path; force = true)
    end
end
# Several physical controls share identical decoded inputs and solver code.
# Bind the serialized state to the run that actually selected the case, not
# just the case label at the destination. Read only trusted local checkpoints.
function resumable_checkpoint(out, case, code_sha, input_sha)
    cp = deserialize(joinpath(out, "checkpoint.jls"))
    (cp.code_sha, cp.input_sha) == (code_sha, input_sha) || error("checkpoint provenance mismatch")
    bytes = read(joinpath(out, "run.toml"))
    hasproperty(cp, :run_sha) && cp.run_sha == bytes2hex(sha256(bytes)) ||
        error("checkpoint belongs to a different or unbound run")
    cfg = TOML.parse(String(bytes))
    (cfg["case"], cfg["code_sha256"], cfg["input_sha256"], cfg["julia_version"]) ==
    (case, code_sha, input_sha, string(VERSION)) || error("wrong checkpoint run configuration")
    # status.toml can lag after a crash between atomic renames. An inadmissible
    # state must not be resumed merely because the old status was running.
    cp.status in ("running", "step_limit") || error("not a resumable checkpoint")
    return cp
end

function run_case(input, out, case; max_steps = 0, resume = false, expected_input_sha = nothing)
    # Atomically exclude a second writer, including concurrent resume of a
    # running checkpoint. Never reclaim another process's lock or signal it.
    lockdir = abspath(out) * ".writer-lock"
    mkdir(lockdir)
    try
        return run_owned_case(input, out, case; max_steps, resume, expected_input_sha)
    finally
        rm(lockdir)
    end
end

function run_owned_case(
    input,
    out,
    case;
    max_steps = 0,
    resume = false,
    expected_input_sha = nothing,
)
    Threads.nthreads() == 1 && BLAS.get_num_threads() == 1 ||
        error("one Julia and BLAS thread required")
    max_steps >= 0 || error("negative step limit")
    code = vcat(
        sort(
            filter(
                p -> endswith(p, ".jl"),
                readdir(joinpath(@__DIR__, "../../../src/verification/tps_nonlinear"); join = true),
            ),
        ),
        [
            @__FILE__,
            joinpath(@__DIR__, "load.jl"),
            joinpath(@__DIR__, "primary.py"),
            joinpath(@__DIR__, "../../../src/verification/tps_onset.jl"),
        ],
    )
    code_sha = bytes2hex(sha256(reduce(vcat, read.(code))))
    (!ispath(out) || resume) || error("choose a new output directory")
    c = load_case(input, case; expected_input_sha)
    m = c.m
    step = 0
    now = c.seed_time
    last_field = 0.0
    tot = Dict(k => 0.0 for k in TOTALS)
    mw = zeros(2)
    exposure = 0.0
    maxerr = zeros(3)
    initial = NL.energy(m)
    if resume
        cp = resumable_checkpoint(out, case, code_sha, c.input_sha)
        run_sha = cp.run_sha
        st = TOML.parsefile(joinpath(out, "status.toml"))
        st["status"] in ("running", "step_limit") && cp.now < c.stop ||
            error("not a resumable result")
        max_steps == 0 || max_steps > cp.step || error("step limit must extend checkpoint")
        restore_history!(joinpath(out, "history.tsv"), cp.step, cp.history_sha)
        m = cp.m
        c = merge(c, (; m))
        step = cp.step
        now = cp.now
        tot = cp.tot
        mw = cp.modes
        maxerr = cp.maxerr
        exposure = cp.exposure
        last_field = cp.last_field
    else
        mkdir(out)
        write_toml(
            joinpath(out, "run.toml"),
            Dict(
                "case" => case,
                "input_sha256" => c.input_sha,
                "code_sha256" => code_sha,
                "schema" => "tps-nonlinear-radau-v1",
                "julia_version" => string(VERSION),
                "harmonics" => length(m.E),
                "velocity_nodes" => length(m.ss[1].v),
                "beam_nodes" => length(m.vb),
                "start" => c.seed_time,
                "stop" => c.stop,
                "corner" => c.corner,
                "nu_ratio" => c.nu,
                "D" => c.D,
                "source_theta" => c.θ,
                "initial_energy" => initial,
                "initial_wave_energy" => sum(abs2, m.E),
                "initial_bounds" => c.initial_bounds,
                "work_unit_J_m3" => c.work_unit,
                "field_unit_V_m" => c.field_unit,
                "dtmax" => c.dt,
                "cfl" => c.cfl,
            ),
        )
        run_sha = bytes2hex(open(sha256, joinpath(out, "run.toml")))
    end
    w = NL.workspace(m)
    factors = NL.factors(m, c.dt)
    a = similar(m.ss[1].f)
    bder = similar(m.vb)
    function output_state()
        for (i, s) in enumerate(m.ss), k in (:f, :ref, :g)
            write(joinpath(out, "species$(i)_$(k).bin"), getproperty(s, k))
        end
        write(joinpath(out, "beam.bin"), m.gb)
        write(joinpath(out, "field.bin"), m.E)
    end
    open(joinpath(out, "history.tsv"), resume ? "a" : "w") do io
        resume || println(io, join(COLUMNS, '\t'))
        for right in (c.corner, c.stop)
            while now < right
                peak = 2sum(abs, m.E) + abs(last_field)
                lim = minimum(c.cfl * s.dv * s.mass / (abs(s.q) * max(peak, 1e-30)) for s in m.ss)
                h = min(
                    c.dt / 2^max(0, ceil(Int, log2(c.dt / max(lim, 1e-12)))),
                    (right - now) / c.nu,
                )
                local result, target, nxt
                for retry = 0:8
                    nxt = min(right, now + h * c.nu)
                    nxt > now || error("nonadvancing step")
                    target = interpolate(c.ts, c.current, nxt)
                    dn = interpolate(c.ts, c.density, nxt) - interpolate(c.ts, c.density, now)
                    dn >= 0 || error("density outflow outside source model: $dn")
                    @. a = dn / 2 * c.thermal
                    j, u = bracket(c.bt, (now + nxt) / 2)
                    @views @. bder = (1 - u) * c.table[:, j] + u * c.table[:, j+1]
                    if h != factors.h
                        factors = NL.factors(m, h)
                    end
                    try
                        result = NL.step!(m, w, factors, target, a, bder)
                        break
                    catch e
                        e isa NL.StepRejected || rethrow()
                        open(joinpath(out, "rejected.tsv"), "a") do log
                            println(log, "$step\t$now\t$h\t", sprint(showerror, e))
                        end
                        if retry == 8
                            output_state()
                            snapshot(
                                out,
                                c,
                                step,
                                now,
                                "iteration_limit",
                                tot,
                                mw,
                                exposure,
                                maxerr,
                                code_sha,
                                run_sha,
                                last_field,
                            )
                            rethrow()
                        end
                        h /= 2
                    end
                end
                now = nxt
                step += 1
                last_field = result.field
                for k in TOTALS
                    tot[k] += getproperty(result, k)
                end
                mw .+= result.mode_work
                Ew = sum(abs2, m.E)
                exposure += h * Ew
                tail = sum(abs2, @view(m.E[end-1:end])) / max(Ew, 1e-300)
                J = sum(NL.current, m.ss)
                eerr =
                    NL.energy(m) - initial - tot[:work] + tot[:beam_work] - tot[:source] -
                    tot[:collision] + tot[:loss]
                cerr = J - target
                perr = maximum(abs, NL.gauss(m))
                maxerr .= max.(maxerr, (abs(eerr), abs(cerr), perr))
                bounds = [NL.positivity(s.f, s.g) for s in m.ss]
                save = step == 1 || step % 25 == 0 || now == right || step == max_steps
                adverse = !(
                    all(isfinite, (eerr, cerr, perr, Ew)) &&
                    all(>=(-2e-12), bounds) &&
                    (Ew <= 1e-14 || tail <= 0.05) &&
                    maximum(abs, m.E) < 1e-4 &&
                    abs(eerr) < 1e-10 &&
                    abs(cerr) < 1e-10 &&
                    perr < 1e-10
                )
                if save || adverse
                    dg = NL.species_diagnostics.(m.ss)
                    row = (
                        step,
                        now,
                        h,
                        result.iterations,
                        result.err,
                        J,
                        last_field,
                        result.reference_field,
                        (last_field - result.reference_field) / c.nu,
                        Ew,
                        tail,
                        eerr,
                        cerr,
                        perr,
                        bounds...,
                        (tot[k] for k in TOTALS)...,
                        mw...,
                        (d.gain for d in dg)...,
                        (d.flow for d in dg)...,
                        (d.internal for d in dg)...,
                        exposure,
                    )
                    println(io, join(row, '\t'))
                    flush(io)
                    println(
                        "case=$case step=$step tau=$now h=$h wave=$Ew work=$(tot[:extra]) energy_err=$eerr",
                    )
                    flush(stdout)
                    if step % 100 == 0 || now == right || step == max_steps || adverse
                        status =
                            adverse ? "inadmissible" :
                            now == c.stop ? "completed" :
                            step == max_steps ? "step_limit" : "running"
                        (now == c.stop || step == max_steps || adverse) && output_state()
                        snapshot(
                            out,
                            c,
                            step,
                            now,
                            status,
                            tot,
                            mw,
                            exposure,
                            maxerr,
                            code_sha,
                            run_sha,
                            last_field,
                        )
                    end
                end
                adverse && error("rejected physical/ledger diagnostic at step $step; state saved")
                step == max_steps && return
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    3 <= length(ARGS) <= 5 ||
        error("generate.jl INPUT_DIR NEW_RESULT_DIR CASE [max_steps=0] [resume=false]")
    run_case(
        ARGS[1],
        ARGS[2],
        ARGS[3];
        max_steps = length(ARGS) > 3 ? parse(Int, ARGS[4]) : 0,
        resume = length(ARGS) > 4 && parse(Bool, ARGS[5]),
    )
end
