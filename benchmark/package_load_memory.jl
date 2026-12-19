# P02/M013 attribution: memory of loading the package at evenly spaced revisions, or at
# the revisions named after WORKDIR.
# This locates an increase that collision_peak_memory.jl finds. It sets no gate.
# Run on Linux from a clean checkout with full history and an instantiated project:
#
#   julia --startup-file=no --threads=1 --project=. \
#       benchmark/package_load_memory.jl WORKDIR [REVISION...]

include("shared_environment.jl")

const BASELINE_SHA = "143f28926f9b5af657e14da39eff2a1489f6a4c5"
const ROOT = realpath(joinpath(@__DIR__, ".."))
# Julia keeps ten precompiled images of one package by default. Stay below that,
# so that no revision evicts the image of another.
const REVISIONS = 8
const ROUNDS = 7

const CHILD = raw"""
using HybridPlasmaPIC
# Linux reports these counters in units of 1024 bytes.
function status_bytes(key)
    line = only(filter(startswith(key), readlines("/proc/self/status")))
    return 1024 * parse(Int, split(line)[2])
end
peak, resident = status_bytes("VmHWM:"), status_bytes("VmRSS:")
cache = Base.pkgorigins[Base.PkgId(HybridPlasmaPIC)].cachepath
image = Base.ocachefile_from_cachefile(cache)
println("LOAD ", join((peak, resident, filesize(cache), filesize(image)), ' '))
"""

git(args...) = readchomp(`git -C $ROOT $(collect(String, args))`)

function selected_revisions()
    range = "$BASELINE_SHA..HEAD"
    changes = split(git("rev-list", "--first-parent", "--reverse", range, "--", "src", "ext"))
    length(changes) >= REVISIONS || error("Expected at least $REVISIONS source revisions")
    picks = round.(Int, LinRange(0, length(changes), REVISIONS))
    return [pick == 0 ? BASELINE_SHA : String(changes[pick]) for pick in picks]
end

function named_revisions(names)
    picks = [git("rev-parse", "--verify", "--end-of-options", "$name^{commit}") for name in names]
    2 <= length(picks) <= REVISIONS && allunique(picks) ||
        error("Expected 2 to $REVISIONS different revisions")
    return picks
end

# Every revision uses the candidate's environment, as in the paired comparison.
function prepare(revision, directory)
    path = joinpath(directory, revision)
    git("worktree", "add", "--detach", path, revision)
    share_environment(path)
    code = "using Pkg; Pkg.instantiate(); using HybridPlasmaPIC"
    run(`$(Base.julia_cmd()) --startup-file=no --project=$path -e $code`)
    return path
end

# `strict` fails when the precompiled image is missing instead of rebuilding it.
function observe(path)
    flags = `--startup-file=no --threads=1 --compiled-modules=strict --project=$path`
    lines = split(read(`$(Base.julia_cmd()) $flags -e $CHILD`, String), '\n')
    values = parse.(Int, split(only(filter(startswith("LOAD "), lines)))[2:end])
    return NamedTuple{(:peak, :resident, :cache, :image)}(values)
end

middle(values) = sort(values)[(end+1)÷2]

function campaign(directory, names)
    Sys.islinux() || error("Process memory counters require Linux")
    revisions = isempty(names) ? selected_revisions() : named_revisions(names)
    paths = [prepare(revision, directory) for revision in revisions]
    # Discard one process per revision so that file caches are settled.
    foreach(observe, paths)
    rows = [NamedTuple[] for _ in paths]
    for round = 1:ROUNDS
        order = isodd(round) ? eachindex(paths) : reverse(eachindex(paths))
        foreach(i -> push!(rows[i], observe(paths[i])), order)
    end
    mb(value) = value / 1e6
    for (revision, samples) in zip(revisions, rows)
        peaks = getproperty.(samples, :peak)
        println((;
            revision = first(revision, 8),
            peak_mb = mb(middle(peaks)),
            peak_range_mb = mb.(extrema(peaks)),
            resident_mb = mb(middle(getproperty.(samples, :resident))),
            cache_mb = mb(first(samples).cache),
            image_mb = mb(first(samples).image),
            subject = git("log", "-1", "--format=%s", revision),
        ))
    end
    return nothing
end

isempty(ARGS) && error("Usage: package_load_memory.jl WORKDIR [REVISION...]")
campaign(mkpath(abspath(first(ARGS))), ARGS[2:end])
