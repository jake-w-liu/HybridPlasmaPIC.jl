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

# Linux reports these counters in units of 1024 bytes.
const STATUS = raw"""
function status_bytes(key)
    line = only(filter(startswith(key), readlines("/proc/self/status")))
    return 1024 * parse(Int, split(line)[2])
end
"""

const CHILD = STATUS * raw"""
using HybridPlasmaPIC
peak, resident = status_bytes("VmHWM:"), status_bytes("VmRSS:")
cache = Base.pkgorigins[Base.PkgId(HybridPlasmaPIC)].cachepath
image = Base.ocachefile_from_cachefile(cache)
println("LOAD ", join((peak, resident, filesize(cache), filesize(image)), ' '))
"""

# Load the direct dependencies one at a time and the package last. A dependency that
# several others share counts toward the first of them.
const DEPENDENCIES = STATUS * raw"""
import TOML
names = sort!(collect(keys(TOML.parsefile(Base.active_project())["deps"])))
Base.cumulative_compile_timing(true)
row(name) = (name, status_bytes("VmRSS:"), time_ns(), first(Base.cumulative_compile_time_ns()))
rows = [row("julia")]
for name in [names; "HybridPlasmaPIC"]
    Base.require(Main, Symbol(name))
    push!(rows, row(name))
end
foreach(values -> println("DEPENDENCY ", join(values, ' ')), rows)
"""

# What the image of the package holds: the sections of the file, then the size of the lowered
# code and of compiled specializations, by source file.
const CONTENTS = raw"""
using HybridPlasmaPIC
const PACKAGE = HybridPlasmaPIC
const SHARED = Union{DataType,Core.TypeName,Core.MethodInstance,Core.CodeInstance,Module,Method}
bytes(x) = Base.summarysize(x; exclude = SHARED)
cache = Base.pkgorigins[Base.PkgId(PACKAGE)].cachepath
println(read(`size -A -d $(Base.ocachefile_from_cachefile(cache))`, String))
lowered, compiled = Dict{Symbol,Vector{Int}}(), Dict{Symbol,Vector{Int}}()
add!(table, key, size) = (row = get!(() -> [0, 0], table, key); row[1] += 1; row[2] += size)
# A generated method has no source, and some entries have no other part either.
held(x, parts) = sum(bytes(getfield(x, part)) for part in parts if isdefined(x, part); init = 0)
# All global methods are in one table.
Base.visit(Base.get_methodtable(first(methods(sin)))) do method
    Base.moduleroot(method.module) === PACKAGE || return
    add!(lowered, method.file, held(method, (:source, :debuginfo, :roots)))
    for instance in Base.specializations(method)
        instance === nothing && continue
        code = isdefined(instance, :cache) ? instance.cache : nothing
        while code !== nothing
            add!(compiled, method.file, held(code, (:inferred, :debuginfo)))
            code = isdefined(code, :next) ? code.next : nothing
        end
    end
end
function report(name, table)
    total = sum(values(table); init = [0, 0])
    println((; name, entries = total[1], megabytes = total[2] / 1e6))
    for (key, (count, size)) in Iterators.take(sort!(collect(table); by = row -> -row[2][2]), 25)
        println("  ", basename(String(key)), " ", count, " ", size / 1e6)
    end
end
report("lowered code", lowered)
report("compiled specializations", compiled)
"""

# Resident memory that loading the package adds to each mapping of the process, after its
# dependencies. Then the objects in the image by type, found by walking from the module and its
# methods. Objects of the image refer to each other and to older images only.
const OBJECTS = raw"""
function mappings()
    table, name = Dict{String,Int}(), ""
    for line in eachline("/proc/self/smaps")
        parts = split(line)
        if occursin(r"^[0-9a-f]+-[0-9a-f]+ ", line)
            name = length(parts) >= 6 ? basename(parts[6]) : "anonymous"
        elseif parts[1] == "Rss:"
            table[name] = get(table, name, 0) + 1024 * parse(Int, parts[2])
        end
    end
    return table
end
import Dates, FFTW, Krylov, LinearAlgebra, MPI, Random, SHA, Serialization, SpectralOperators
mappings()
before = mappings()
using HybridPlasmaPIC
after = mappings()
for (name, size) in sort!(collect(after); by = row -> get(before, row[1], 0) - row[2])
    added = size - get(before, name, 0)
    abs(added) >= 100_000 && println((; mapping = name, added_mb = added / 1e6))
end

const PACKAGE = HybridPlasmaPIC
const IMAGE = let
    cache = Base.pkgorigins[Base.PkgId(PACKAGE)].cachepath
    file = realpath(Base.ocachefile_from_cachefile(cache))
    rows = [split(line) for line in eachline("/proc/self/maps") if endswith(line, file)]
    ends = [parse.(UInt, split(row[1], '-'); base = 16) for row in rows]
    minimum(first, ends):(maximum(last, ends)-1)
end
address(@nospecialize(x)) = UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x))
size_of(@nospecialize(x)) = 8 + (x isa Type ? Core.sizeof(typeof(x)) : Core.sizeof(x))
kind(@nospecialize(x)) = x isa Memory ? "Memory" : string(nameof(typeof(x)))
function children!(stack, @nospecialize(x))
    if x isa Module
        for name in names(x; all = true, imported = true)
            isdefined(x, name) && push!(stack, getglobal(x, name))
        end
        push!(stack, Base.Docs.meta(x; autoinit = false))
    elseif x isa Core.SimpleVector || x isa Memory
        x isa Memory && isbitstype(eltype(x)) && return
        for i in eachindex(x)
            isassigned(x, i) && push!(stack, x[i])
        end
    elseif !(x isa Union{String,Symbol})
        T = typeof(x)
        for i = 1:fieldcount(T)
            isdefined(x, i) || continue
            field = Base.isfieldatomic(T, i) ? getfield(x, i, :monotonic) : getfield(x, i)
            isbits(field) && Base.allocatedinline(fieldtype(T, i)) || push!(stack, field)
        end
    end
    return
end
function walk(roots)
    seen, table, stack = Set{UInt}(), Dict{String,Vector{Int}}(), roots
    while !isempty(stack)
        x = pop!(stack)
        place = address(x)
        if place in IMAGE
            place in seen && continue
            push!(seen, place)
            row = get!(() -> [0, 0], table, kind(x))
            row .+= (1, size_of(x))
        elseif ismutable(x) || x isa Union{Type,Module,Core.SimpleVector,String,Symbol}
            continue
        end
        children!(stack, x)
    end
    return table
end
roots = Any[PACKAGE]
Base.visit(Base.get_methodtable(first(methods(sin)))) do method
    Base.moduleroot(method.module) === PACKAGE && push!(roots, method)
end
table = walk(roots)
println((; image_mb = length(IMAGE) / 1e6, found_mb = sum(last, values(table)) / 1e6))
for (name, (count, size)) in Iterators.take(sort!(collect(table); by = row -> -row[2][2]), 30)
    println("  ", name, " ", count, " ", size / 1e6)
end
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
function child_lines(path, code)
    flags = `--startup-file=no --threads=1 --compiled-modules=strict --project=$path`
    return split(read(`$(Base.julia_cmd()) $flags -e $code`, String), '\n')
end

function observe(path)
    lines = child_lines(path, CHILD)
    values = parse.(Int, split(only(filter(startswith("LOAD "), lines)))[2:end])
    return NamedTuple{(:peak, :resident, :cache, :image)}(values)
end

middle(values) = sort(values)[(end+1)÷2]

# Median resident memory, wall time and compilation time that each dependency adds.
function dependency_costs(path)
    samples = map(1:ROUNDS) do _
        rows = split.(filter(startswith("DEPENDENCY "), child_lines(path, DEPENDENCIES)))
        [(name = row[2], values = parse.(Int, row[3:5])) for row in rows]
    end
    println((; baseline = "julia", resident_mb = middle([s[1].values[1] for s in samples]) / 1e6))
    for i = 2:length(first(samples))
        added = [middle([s[i].values[k] - s[i-1].values[k] for s in samples]) for k = 1:3]
        resident_mb, load_ms, compile_ms = added ./ 1e6
        println((; dependency = first(samples)[i].name, resident_mb, load_ms, compile_ms))
    end
    return nothing
end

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
    for (revision, path) in unique(first, zip(revisions[[1, end]], paths[[1, end]]))
        println((; dependencies_of = first(revision, 8)))
        dependency_costs(path)
        # The full text, because the table of sections has lines of its own.
        println(join(child_lines(path, CONTENTS), '\n'))
        println(join(child_lines(path, OBJECTS), '\n'))
    end
    return nothing
end

isempty(ARGS) && error("Usage: package_load_memory.jl WORKDIR [REVISION...]")
campaign(mkpath(abspath(first(ARGS))), ARGS[2:end])
