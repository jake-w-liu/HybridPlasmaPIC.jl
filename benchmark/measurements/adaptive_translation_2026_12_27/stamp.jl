using HybridPlasmaPIC, SHA
const H = HybridPlasmaPIC

# Identify the physics and checkpoint code even with other changes in the worktree.
function stamp(mode)
    root = dirname(dirname(pathof(H)))
    sources = sort([
        joinpath(dir, file) for (dir, _, files) in walkdir(joinpath(root, "src")) for
        file in files if occursin(r"^adaptive_(maxwell|yee).*\.jl$", file)
    ])
    digest = bytes2hex(sha256(join(replace(read(f, String), "\r\n" => "\n") for f in sources)))
    revision = ispath(joinpath(root, ".git")) ? readchomp(`git -C $root rev-parse HEAD`) : "archive"
    println((; mode, revision, digest, VERSION, cpu = Sys.CPU_NAME, threads = Threads.nthreads()))
    flush(stdout)
end
