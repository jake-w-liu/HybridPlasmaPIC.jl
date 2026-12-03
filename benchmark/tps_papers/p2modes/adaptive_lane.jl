# Disjoint persistent Julia evaluators for the independent base-level experiment.
# The coordinator selects only coordinates; every response is a fresh native
# physical determinant, never an interpolant, reference pole or fitted count.
using LinearAlgebra, SHA, TOML

# Execute the same model bytes as the inherited first mesh, not whichever
# HybridPlasmaPIC happens to be active. Verify before any include (including
# nested includes) and load a private copy of the bytes that were hashed.
function load_contour_model(experiment)
    src = joinpath(experiment, "model-source")
    pins = TOML.parsefile(joinpath(@__DIR__, "adaptive-source.toml"))["source_sha256"]
    isdir(src) && !islink(src) && Set(readdir(src)) == Set(keys(pins)) ||
        error("incomplete or unexpected physical model inventory")
    return mktempdir() do temp
        for (name, digest) in pins
            path = joinpath(src, name)
            isfile(path) && !islink(path) || error("not a regular physical source: $name")
            bytes = read(path)
            bytes2hex(sha256(bytes)) == digest || error("different physical implementation: $name")
            write(joinpath(temp, name), bytes)
        end
        boot = joinpath(temp, "adaptive_physics.jl")
        cp(joinpath(@__DIR__, "adaptive_physics.jl"), boot)
        return Base.include(Module(), boot)
    end
end
const ADAPT_Q = 3^9
function adaptive_coordinate(t)
    n = 6ADAPT_Q
    if t < n
        complex(0.024 + (0.075 - 0.024) * (t / n), 0.8)
    elseif t < 5n
        complex(0.075, 0.8 + (1.05 - 0.8) * ((t - n) / (4n)))
    elseif t < 6n
        complex(0.075 + (0.024 - 0.075) * ((t - 5n) / n), 1.05)
    else
        complex(0.024, 1.05 + (0.8 - 1.05) * ((t - 6n) / (4n)))
    end
end

function adaptive_bytes(t, z, logs)
    io = IOBuffer()
    write(io, codeunits("TPSACN01"), Int64(t), Float64(real(z)), Float64(imag(z)))
    for m in ("em", "es", "mirror", "delayed"), s in ("boundary", "-1", "1")
        v = logs[m][s]
        p = v["phase"]
        x = v["logabs"]
        abs(p) <= π + 2e-15 && isfinite(x) || error("invalid physical determinant")
        write(io, Float64(p), Float64(x))
        if s != "boundary"
            a = v["action_error"]
            b = v["parity_leak"]
            0 <= a < 1e-9 && 0 <= b < 1e-9 || error("action or parity gate")
            write(io, Float64(a), Float64(b))
        end
    end
    b = take!(io)
    length(b) == 352 || error("bad adaptive wire record")
    return b
end

function adaptive_lane_main(K, args; model_factory)
    length(args) == 2 || error("usage: adaptive_lane.jl EXPERIMENT_DIR 1|2")
    root = abspath(args[1])
    lane = parse(Int, args[2])
    lane in (1, 2) || error("lane must be 1 or 2")
    Base.ENDIAN_BOM == 0x04030201 || error("wire format requires little endian host")
    BLAS.set_num_threads(1)
    Threads.nthreads() == 1 && BLAS.get_num_threads() == 1 || error("single thread required")
    isfile(joinpath(root, "model-provenance.json")) ||
        error("seal the base physical identity first")
    out = mkdir(joinpath(root, "lane_$lane")) # exclusive ownership before any point evaluation
    try
        return adaptive_evaluate_lane(K, root, out, lane, model_factory)
    catch err
        write(joinpath(out, "failed"), sprint(showerror, err) * "\n")
        rethrow()
    end
end

function adaptive_evaluate_lane(K, root, out, lane, model_factory)
    seen = Set{Int}()
    witness = joinpath(out, "points-sha256.tsv")
    write(witness, "")
    metadata = Dict(
        "lane" => lane,
        "julia" => string(VERSION),
        "blas_threads" => BLAS.get_num_threads(),
        "julia_threads" => Threads.nthreads(),
        "pid" => getpid(),
        "physical_input_sha256" => bytes2hex(open(sha256, joinpath(root, "frozen-input.bin"))),
        "base_identity_sha256" => bytes2hex(open(sha256, joinpath(root, "seed-identity.json"))),
    )
    open(io -> TOML.print(io, metadata), joinpath(out, "lane.toml"), "w")
    evaluate = model_factory(K, joinpath(root, "frozen-input.bin"))
    println("ready lane=$lane pid=$(getpid())")
    flush(stdout)
    for round = 0:10
        plan = joinpath(root, "plans", "plan_$round.txt")
        while !isfile(plan)
            if isfile(joinpath(root, "halt"))
                read(joinpath(root, "halt"), String) == "complete\n" || error("experiment refused")
                return nothing
            end
            sleep(3)
        end
        buf = read(plan)
        ticks = parse.(Int, split(String(copy(buf))))
        issorted(ticks) && allunique(ticks) && !isempty(ticks) || error("invalid plan")
        for t in ticks
            0 < t < 60ADAPT_Q && (960t) % (60ADAPT_Q) != 0 || error("reserved/original coordinate")
            1 + t % 2 == lane || continue
            t in seen && error("duplicate coordinate in plans")
            isfile(joinpath(root, "halt")) && error("experiment terminated before planned sample")
            push!(seen, t)
            z = adaptive_coordinate(t)
            t0 = time_ns()
            v = evaluate(z)
            b = adaptive_bytes(t, z, v)
            dt = (time_ns() - t0) / 1e9
            f = joinpath(out, "p_$t.bin")
            ispath(f) && error("collision")
            tmp = f * ".partial"
            write(tmp, b)
            mv(tmp, f)
            open(io -> println(io, t, '\t', bytes2hex(sha256(b))), witness, "a")
            println("point lane=$lane round=$round tick=$t z=$z elapsed=$dt")
            flush(stdout)
        end
        done = joinpath(out, "done_$round.sha256")
        write(done * ".partial", bytes2hex(sha256(buf)) * "\n")
        mv(done * ".partial", done)
    end
    error("too many coordinator rounds")
end

function physical_lane(physics, args)
    return adaptive_lane_main(
        physics.TPSOpenKinetics,
        args;
        model_factory = physics.census_evaluator,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: adaptive_lane.jl EXPERIMENT_DIR 1|2")
    # The verified modules were just included. Cross the world-age boundary
    # once at launch, never from within the physical evaluation loop.
    Base.invokelatest(physical_lane, load_contour_model(ARGS[1]), ARGS)
end
