# Checks shared by the package tests. test/README.md explains when to use them.
module TestSupport

using HybridPlasmaPIC, Serialization, Test
using HybridPlasmaPIC.SHA: sha256
import MPI

export ReportedTestSet
export allocations, check_inputs, check_rejected, check_restart
export change_manifest, contents, differences, saved_manifest, saved_state
export faulty, in_directory, on_rank, viewed, without_subnormals

include("testset_report.jl")

# Collect every number, string and array below a value together with its path.
Base.@nospecializeinfer function _collect!(found, path, @nospecialize(x))
    if x isa AbstractDict
        for key in sort!(collect(keys(x)); by = string)
            _collect!(found, "$path[$key]", x[key])
        end
    elseif x isa AbstractArray && !(eltype(x) <: Union{Number,AbstractString,Symbol})
        push!(found, "size($path)" => size(x))
        for i in eachindex(x)
            _collect!(found, "$path[$i]", x[i])
        end
    elseif x isa Union{Number,AbstractString,Symbol,AbstractArray,Type} || nfields(x) == 0
        push!(found, path => x)
    else
        for i = 1:nfields(x)
            isdefined(x, i) && _collect!(found, "$path.$(fieldname(typeof(x), i))", getfield(x, i))
        end
    end
    return found
end

const ON_RANKS = haskey(ENV, "PMI_RANK") # Set by the MPICH launcher.
_rank() = ON_RANKS ? MPI.Comm_rank(MPI.COMM_WORLD) : 0
_barrier() = ON_RANKS && MPI.Barrier(MPI.COMM_WORLD)

"Call `f(directory)` with a new directory that every rank sees."
function in_directory(@nospecialize(f))
    directory = _rank() == 0 ? mktempdir() : ""
    ON_RANKS && (directory = MPI.bcast(directory, 0, MPI.COMM_WORLD))
    try
        return f(directory)
    finally
        # Another rank can still read it when this one is done. It then goes when rank 0 ends.
        ON_RANKS || rm(directory; recursive = true)
    end
end

"""
    on_rank(origin, message)

Return what each rank must report when only rank `origin` finds an error. That rank keeps its
own `message`. The others learn that another rank failed instead of waiting for it.
"""
on_rank(origin, message) = _rank() == origin ? message : "another"

"Return `value` on rank 1 and `usual` on every other rank."
faulty(value, usual) = _rank() == 1 ? value : usual

"Return the same particles in arrays of another type, for models that need ordinary arrays."
function viewed(ps::ParticleSet{D,T}) where {D,T}
    arrays = map(a -> view(a, :), (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    return ParticleSet{D,T}(arrays[1:D], arrays[D+1:D+3], arrays[D+4:end]..., ps.q, ps.m)
end

"""
    without_subnormals(f)

Call `f()` while the processor replaces subnormal numbers by zero, which the exact arithmetic of
the package cannot use. In a distributed test only rank 1 does so.
"""
function without_subnormals(@nospecialize(f))
    set_zero_subnormals(!ON_RANKS || _rank() == 1)
    try
        return f()
    finally
        set_zero_subnormals(false)
    end
end

# Write a checkpoint and return the file with the state of this rank. A serial model writes
# one file, and so does a distributed model that collects its state on one rank. The others
# write a file for each rank into a directory with a new name.
function _save(directory, @nospecialize(run...))
    path = joinpath(directory, "raw")
    if applicable(save_checkpoint, path, run...)
        save_checkpoint(path, run...)
        return path
    end
    save_mpi_checkpoint(directory, run...)
    generation = only(filter(isdir, readdir(directory; join = true)))
    return joinpath(generation, "rank_$(lpad(_rank() + 1, 6, '0')).ser")
end

_load_ranks!(model, directory) = load_mpi_checkpoint!(model, directory)
_load_ranks!(model, particles, ctx, directory) =
    load_mpi_checkpoint!(model, particles, directory, ctx)

"""
    saved_state(model, particles...)

Return the content of the raw checkpoint, which is the complete state of the model, as
pairs of a path and a value. A distributed model gives the part of this rank.
"""
function saved_state(@nospecialize(run...))
    return in_directory() do directory
        state = _collect!(Pair{String,Any}[], "state", deserialize(_save(directory, run...)))
        # The name of the directory differs from one checkpoint to the next.
        filter!(entry -> first(entry) != "state.generation", state)
    end
end

"""
    contents(values...)

Copy all that the values hold, in the form of [`saved_state`](@ref). This also serves a
model whose state is so damaged that no checkpoint can be written.
"""
contents(@nospecialize(values...)) = _collect!(Pair{String,Any}[], "value", deepcopy(values))

"List the paths at which two saved states differ. Equal states give an empty list."
function differences(a, b)
    first.(a) == first.(b) || return symdiff(first.(a), first.(b))
    return [path for ((path, x), (_, y)) in zip(a, b) if !isequal(x, y)]
end

"Return the record in the manifest of a distributed checkpoint, which all ranks read."
saved_manifest(path) = deserialize(IOBuffer(deserialize(path).payload))

"""
    change_manifest(change, path)

Replace the record in the manifest of a distributed checkpoint by `change(record)`. The
manifest stores the bytes of the record with their digest, which stays valid.
"""
function change_manifest(@nospecialize(change), path)
    manifest, bytes = deserialize(path), IOBuffer()
    serialize(bytes, change(saved_manifest(path)))
    payload = take!(bytes)
    serialize(path, merge(manifest, (; payload, sha256 = bytes2hex(sha256(payload)))))
    return nothing
end

"""
    check_restart(fresh, advance!; refused = [], refused_manifests = [])

Every restart format must bring a new model to the saved state, and the next step must
then repeat the original one bit for bit. `fresh()` returns the model, or a tuple of the
model and its particles, ready to step. A replicated MPI run adds its communicator to the
tuple. `advance!` receives the same values.

Each pair `message => change` in `refused` describes a damaged file. `change` receives the
saved state and returns the damaged one. Loading it must fail with an error that contains
`message` and leave the model as it was. If each rank has its own file, the file of rank 1 is
damaged, and [`on_rank`](@ref) tells what the other ranks report. The pairs in
`refused_manifests` change the record that describes the files of all ranks instead.
"""
function check_restart(
    @nospecialize(fresh),
    @nospecialize(advance!);
    refused = Pair[],
    refused_manifests = Pair[],
)
    build() = (run = fresh(); run isa Tuple ? run : (run,))
    in_directory() do directory
        _check_restart(directory, build, advance!, refused, refused_manifests)
    end
    return nothing
end

# This body is compiled once and serves all models.
Base.@nospecializeinfer function _check_restart(
    directory,
    @nospecialize(build),
    @nospecialize(advance!),
    @nospecialize(refused),
    @nospecialize(refused_manifests),
)
    original = build()
    advance!(original...)
    saved = saved_state(original...)
    file, archive = _save(directory, original...), joinpath(directory, "archive")
    single = dirname(file) == directory
    single && archive_run(archive, original...; rng_seed = 1)
    advance!(original...)
    next = saved_state(original...)
    @test !isempty(differences(saved, next))
    formats = [(load_checkpoint!, file), (load_archive!, archive)]
    single || (formats = [(_load_ranks!, directory)])
    for (load!, name) in formats
        restored = build()
        load!(restored..., name)
        @test isempty(differences(saved_state(restored...), saved))
        advance!(restored...)
        @test isempty(differences(saved_state(restored...), next))
    end
    restore!, path = first(formats)
    origin = single ? 0 : 1
    manifest = single ? file : only(filter(isfile, readdir(directory; join = true)))
    guarded = !single && haskey(deserialize(manifest), :payload)
    intact = [name => read(name) for name in (file, manifest)]
    for (damage!, cases) in (_damage_file! => refused, _damage_manifest! => refused_manifests),
        (message, change) in cases

        _barrier()
        _rank() == origin && damage!(change, file, manifest, guarded)
        _barrier()
        check_rejected(() -> restore!(original..., path), message, original...)
        _rank() == origin && foreach(((name, bytes),) -> write(name, bytes), intact)
        _barrier()
    end
    return nothing
end

# Change the file of this rank. A guarded manifest then also needs its new digest.
function _damage_file!(@nospecialize(change), file, manifest, guarded)
    serialize(file, change(deserialize(file)))
    guarded || return nothing
    digest = bytes2hex(sha256(read(file)))
    change_manifest(manifest) do record
        merge(record, (; rank_sha256 = Base.setindex(record.rank_sha256, digest, _rank() + 1)))
    end
    return nothing
end

_damage_manifest!(@nospecialize(change), file, manifest, guarded) =
    change_manifest(change, manifest)

"""
    check_rejected(operation, message, model, particles...)

`operation()` must throw an error that contains `message` and leave the model unchanged.
"""
function check_rejected(@nospecialize(operation), message, @nospecialize(run...))
    before = saved_state(run...)
    @test_throws message operation()
    @test isempty(differences(saved_state(run...), before))
    return nothing
end

"""
    allocations(f, arguments...; options...)

Return the bytes that a call allocates after an earlier call has compiled it.
"""
function allocations(f::F, arguments::Vararg{Any,N}; options...) where {F,N}
    f(arguments...; options...)
    return @allocated f(arguments...; options...)
end

"""
    check_inputs(message => operation, ...)

Each operation must throw an error that contains its message.
"""
function check_inputs(@nospecialize(cases::Pair...))
    for (message, operation) in cases
        @test_throws message operation()
    end
    return nothing
end

end
