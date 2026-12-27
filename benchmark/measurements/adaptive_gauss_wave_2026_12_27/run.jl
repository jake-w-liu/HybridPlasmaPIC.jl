using HybridPlasmaPIC, SHA, LinearAlgebra
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const Z = Q(0)

# Identify the physics and checkpoint code even with other changes in the worktree.
function stamp(mode)
    root = dirname(dirname(pathof(H)))
    sources = sort([
        joinpath(dir, file) for (dir, _, files) in walkdir(joinpath(root, "src")) for
        file in files if occursin(r"^adaptive_(maxwell|yee).*\.jl$", file)
    ])
    digest = bytes2hex(sha256(join(replace(read(f, String), "\r\n" => "\n") for f in sources)))
    revision = ispath(joinpath(root, ".git")) ? readchomp(`git -C $root rev-parse HEAD`) : "archive"
    files = sort(
        filter(path -> endswith(path, ".jl") || endswith(path, "contract.md"), readdir(@__DIR__)),
    )
    code = bytes2hex(
        sha256(
            join(replace(read(joinpath(@__DIR__, file), String), "\r\n" => "\n") for file in files),
        ),
    )
    println((;
        mode,
        code,
        revision,
        digest,
        VERSION,
        cpu = Sys.CPU_NAME,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
    ))
    flush(stdout)
end

include("operators.jl")
include("projection.jl")
include("evolution.jl")
include("spatial.jl")

mode = only(ARGS)
stamp(mode)
if mode == "static"
    static()
elseif mode == "spatial"
    spatial()
elseif mode == "wave"
    wave()
else
    error("expected static, spatial or wave")
end
