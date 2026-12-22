# Checks shared by the package tests. test/README.md explains when to use them.
module TestSupport

using HybridPlasmaPIC, Serialization, Test

export ReportedTestSet
export allocations, check_inputs, check_rejected, check_restart, differences, saved_state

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

"""
    saved_state(model, particles...)

Return the content of the raw checkpoint, which is the complete state of the model, as
pairs of a path and a value.
"""
function saved_state(@nospecialize(run...))
    return mktempdir() do directory
        path = joinpath(directory, "state")
        save_checkpoint(path, run...)
        _collect!(Pair{String,Any}[], "state", deserialize(path))
    end
end

"List the paths at which two saved states differ. Equal states give an empty list."
function differences(a, b)
    first.(a) == first.(b) || return symdiff(first.(a), first.(b))
    return [path for ((path, x), (_, y)) in zip(a, b) if !isequal(x, y)]
end

"""
    check_restart(fresh, advance!; refused = [])

Both restart formats must bring a new model to the saved state, and the next step must
then repeat the original one bit for bit. `fresh()` returns the model, or a tuple of the
model and its particles, ready to step. `advance!` receives the same values.

Each pair `message => change` in `refused` describes a damaged file. `change` receives the
saved state and returns the damaged one. Loading it must fail with an error that contains
`message` and leave the model as it was.
"""
function check_restart(@nospecialize(fresh), @nospecialize(advance!); refused = Pair[])
    build() = (run = fresh(); run isa Tuple ? run : (run,))
    original = build()
    advance!(original...)
    saved = saved_state(original...)
    mktempdir() do directory
        raw, archive = joinpath(directory, "raw"), joinpath(directory, "archive")
        save_checkpoint(raw, original...)
        archive_run(archive, original...; rng_seed = 1)
        advance!(original...)
        next = saved_state(original...)
        @test !isempty(differences(saved, next))
        for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            restored = build()
            restore!(restored..., path)
            @test isempty(differences(saved_state(restored...), saved))
            advance!(restored...)
            @test isempty(differences(saved_state(restored...), next))
        end
        for (message, change) in refused
            damaged = joinpath(directory, "damaged")
            serialize(damaged, change(deserialize(raw)))
            check_rejected(message, original...) do
                load_checkpoint!(original..., damaged)
            end
        end
    end
    return nothing
end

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
