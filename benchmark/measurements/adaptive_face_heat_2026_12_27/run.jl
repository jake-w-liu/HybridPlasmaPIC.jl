# Use a separate Julia process for each command in README.md.
module AdaptiveFaceHeat
using HybridPlasmaPIC, SHA, Serialization
include("../../source_restart.jl")
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const DT = 1 / 64
const LEGACY = (1, 0, 0)
const LIMITED = (coefficient = LEGACY, reconstruction = :limited_linear)
const LINE = (1.0, 1.0, 1.0)
const MARKS = Tuple((0, (1, j, k)) for j = 1:2 for k = 1:2)

function build(limited, refined)
    mesh = CartesianAMRHierarchy((2, 2, 2), LINE, refined ? MARKS : (); periodic = true)
    density = map(mesh.lower, mesh.upper) do lo, hi
        y = (lo[2] + hi[2]) / 2
        return 1 + min(y, 1 - y) + (lo[1] >= 1 // 2 ? 1 // 32 : 0)
    end
    return AdaptiveYeeHybridPIC(
        mesh,
        zeros(Float64, length(AdaptiveYeeTopology(mesh).faces)),
        [],
        AdaptiveYeePathIonDensity(1);
        dt = DT,
        electron_heat = density,
        electron_diffusivity = limited ? LIMITED : LEGACY,
        edge_atol = 0,
        face_atol = 0,
        position_atol = 0,
        velocity_atol = 0,
        max_iterations = 2,
        max_orbit_iterations = 1,
    )
end

cost(x) = (; x.time, x.bytes, x.compile_time, x.gctime)

function write_run(prefix, limited, remesh)
    setup = @timed build(limited, true)
    model = setup.value
    step!(model)
    first = adaptive_yee_hybrid_state(model)
    # Uniform coarse offset of 1/32. The four tiles have width 1/4.
    # Each refined leaf receives from exactly one coarse neighbour.
    # The limited pair has jumps 0 and 1/16. The two-point jumps are
    # -3/32 and 5/32. Storage shortens the final energies to 106 bits.
    opening = first.electron_heat.previous
    @assert sum(opening) == sum(first.electron_heat.energy)
    @assert sum(first.electron_diffusion) == 0
    scale = Q(DT) / 16 / (3 // 8)
    peak = maximum(abs, first.electron_diffusion)
    # Coarse cells discharge through two entire x-normal faces.
    @assert abs(peak - 8 * scale / 32) < 128 // big(2)^106
    sample = @timed foreach(_ -> step!(model), 1:4)
    if remesh
        new = CartesianAMRHierarchy((2, 2, 2), LINE; periodic = true)
        regrid!(model, new)
    end
    report = @timed adaptive_yee_hybrid_state(model)
    raw = @timed save_checkpoint(prefix, model)
    archive = @timed archive_run(prefix * ".archive", model; rng_seed = 0)
    serialize(prefix * ".diagnostics", report.value)
    step!(model)
    serialize(prefix * ".next", H._checkpoint_state(model))
    println((;
        limited,
        remesh,
        setup = cost(setup),
        four_steps = cost(sample),
        report = cost(report),
        raw = cost(raw),
        archive = cost(archive),
        sizes = (filesize(prefix), filesize(prefix * ".archive")),
        peak_bytes = Int(Sys.maxrss()),
    ))
    flush(stdout)
end

function read_run(prefix, limited, remesh)
    saved = deserialize(prefix)
    report = deserialize(prefix * ".diagnostics")
    after = deserialize(prefix * ".next")
    for (restore!, file) in ((load_checkpoint!, prefix), (load_archive!, prefix * ".archive"))
        model = build(limited, !remesh)
        load = @timed restore!(model, file)
        @assert same(saved, H._checkpoint_state(model))
        @assert same(report, adaptive_yee_hybrid_state(model))
        step!(model)
        @assert same(after, H._checkpoint_state(model))
        println((;
            limited,
            remesh,
            loader = nameof(restore!),
            load = cost(load),
            schema = saved.schema_version,
            peak_bytes = Int(Sys.maxrss()),
        ))
        flush(stdout)
    end
end

function main()
    mode, directory = ARGS
    root = pkgdir(H)
    owners = (
        "models/adaptive_yee_hybrid_pic.jl",
        "models/adaptive_yee_limited_heat.jl",
        "io/adaptive_yee_hybrid_checkpoint.jl",
    )
    files = [joinpath(root, "src", owner) for owner in owners]
    digest = bytes2hex(
        sha256(join(replace(read(f, String), "\r\n" => "\n") for f in files if isfile(f))),
    )
    println((;
        mode,
        revision = readchomp(`git -C $root rev-parse HEAD`),
        digest,
        VERSION,
        threads = Threads.nthreads(),
        cpu = Sys.CPU_NAME,
    ))
    flush(stdout)
    mode in ("parent", "write", "read") || error("Expected parent, write or read")
    for law in (
        mode == "parent" ? ("old",) :
        mode == "write" ? ("default", "limited") : ("old", "default", "limited")
    )
        for remesh in (false, true)
            prefix = joinpath(directory, string(law, "-", remesh))
            if mode == "read"
                read_run(prefix, law == "limited", remesh)
            else
                write_run(prefix, law == "limited", remesh)
                if law == "default"
                    old = joinpath(directory, string("old-", remesh))
                    for suffix in ("", ".diagnostics", ".next")
                        @assert same(deserialize(old * suffix), deserialize(prefix * suffix))
                    end
                    println((; remesh, unchanged = true))
                end
            end
        end
    end
end
main()
end
