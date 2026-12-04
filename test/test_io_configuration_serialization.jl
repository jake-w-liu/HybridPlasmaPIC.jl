using HybridPlasmaPIC, Test, Serialization

# Uses the io_ownership_* fixtures and helpers from test_io_configuration_ownership.jl,
# whose continuation test also covers value codecs and disjoint parameter views.
# The validator is generic in precision and dimension, so these cases run Float64 in 1D.

# This wrapper's iteration and stored dictionary expose the same objects. Only
# stored edges count as repeated serialization of an immutable view.
struct IOSerializationDict{T} <: AbstractDict{Symbol,T}
    data::Dict{Symbol,T}
end
Base.length(d::IOSerializationDict) = length(d.data)
Base.iterate(d::IOSerializationDict, state...) = iterate(d.data, state...)
Base.getindex(d::IOSerializationDict, key) = d.data[key]

struct IOSerializationPointer
    pointer::Ptr{Cvoid}
end

io_serialization_copy_value(value::BigInt) = deepcopy(value)
io_serialization_copy_value(value::Regex) =
    Regex(value.pattern, value.compile_options, value.match_options)

function io_serialization_invalid(::Type{T}) where {T}
    a = T[0.1, 0.2, 0.3, 0.4]
    v = view(a, 2:3)
    index = [2, 3]
    indexed = view(a, index)
    wrapper = IOOwnershipArray(v, Ref(zero(T)), nothing)
    dictionary = Dict(:temperature => T(0.1))
    identity_dictionary = IdDict{Any,Any}(:temperature => T(0.1))
    members = Set(T[0.1])
    expression = Expr(:tuple, copy(a))
    sibling = Expr(:tuple)
    sibling.args = expression.args
    integer = big(12)
    pattern = Regex("parameter")
    pointer = Ptr{Cvoid}(UInt(0x1234)) # Inspected only, never dereferenced.
    return (
        (v, v),
        (a, v),
        (v, a),
        (view(a, 1:2), view(a, 2:3)),
        (a, reshape(a, 2, 2)),
        (index, indexed),
        (indexed, index),
        (indexed, view(copy(a), index)),
        view(reshape(T.(1:16), 4, 4), index, index),
        (wrapper, wrapper),
        (Ref(wrapper), wrapper),
        ((view = v,), (view = v,)),
        (dictionary, dictionary.slots),
        (dictionary.keys, dictionary),
        (dictionary, view(dictionary.vals, :)),
        (identity_dictionary, identity_dictionary.ht),
        (members, members.dict.vals),
        (expression, expression.args),
        (expression.args, expression),
        (expression, view(expression.args, :)),
        (expression, sibling),
        (sibling, expression),
        (integer, integer),
        (pattern, pattern),
        pointer,
        Ref(pointer),
        [pointer],
        IOSerializationPointer(pointer),
        [IOSerializationPointer(pointer)],
        view([pointer, C_NULL], 1:1),
    )
end

@testset "Mutable value codecs preserve shared containing objects" begin
    source, args, config = io_ownership_run(HybridStepper, Float64, Val(1), false)
    getvalue(c) = c isa Ref ? c[] : c isa AbstractDict ? c[:parameter] : c[1]
    for value in (big(12), Regex("parameter"))
        for extra in (
            Any[value, value],
            (Ref(value), Ref(value)),
            ((parameter = value,), (parameter = value,)),
            Dict(:first => value, :second => value),
            Expr(:tuple, value, value),
        )
            config.extra = extra
            @test_throws ArgumentError io_ownership_validate(source, args)
        end
        for container in (
            Ref(io_serialization_copy_value(value)),
            [io_serialization_copy_value(value)],
            Dict(:parameter => io_serialization_copy_value(value)),
        )
            config.extra = (container, container)
            mktempdir() do directory
                checkpoint, archive =
                    joinpath(directory, "checkpoint"), joinpath(directory, "archive")
                save_checkpoint(checkpoint, source, args...)
                archive_run(archive, source, args...; rng_seed = 12)
                for state in (deserialize(checkpoint), load_archive(archive).state)
                    first, second = io_ownership_config(state).extra
                    @test first === second
                    @test first !== container
                    if value isa BigInt
                        Base.GMP.MPZ.add!(getvalue(first), big(1))
                        @test getvalue(second) == 13
                    else
                        getvalue(first).match_options |= Base.PCRE.ANCHORED
                        @test match(getvalue(second), "xparameter") === nothing
                    end
                    @test getvalue(container) == value
                end
            end
        end
        config.extra = (io_serialization_copy_value(value), io_serialization_copy_value(value))
        @test config.extra[1] !== config.extra[2]
        @test isnothing(io_ownership_validate(source, args))
    end
end

@testset "Independent view indices retain logical mutation behavior" begin
    T = Float64
    for mutable_indices in (false, true)
        source, args, config = io_ownership_run(HybridStepper, T, Val(1), false)
        indices = mutable_indices ? [1, 2] : 1:2
        original = view(reshape(T.(1:16), 4, 4), copy(indices), copy(indices))
        config.extra = original
        mktempdir() do directory
            checkpoint, archive = joinpath(directory, "checkpoint"), joinpath(directory, "archive")
            save_checkpoint(checkpoint, source, args...)
            archive_run(archive, source, args...; rng_seed = 13)
            restored = map((deserialize(checkpoint), load_archive(archive).state)) do state
                value = io_ownership_config(state).extra
                @test value == original
                value
            end
            if mutable_indices
                for value in (original, restored...)
                    @test parentindices(value)[1] !== parentindices(value)[2]
                    parentindices(value)[1][1] = 2
                end
                @test all(value -> value == original, restored)
            end
            for value in (original, restored...)
                value[1, 2] = T(99)
            end
            @test all(value -> value == original, restored)
        end
    end
end

@testset "Configuration serialization rejects detached storage before publication or restore" begin
    for (State, variant) in IO_OWNERSHIP_FAMILIES
        source, args, config = io_ownership_run(State, Float64, Val(1), variant)
        target, destination, _ = io_ownership_run(State, Float64, Val(1), variant)
        incoming = deepcopy(io_ownership_state(source, args))
        io_ownership_rejects_publication(source, args, io_serialization_invalid(Float64)) do bad
            config.extra = bad
            io_ownership_config(incoming).extra = bad
            io_ownership_rejects_unchanged(target, destination) do
                HybridPlasmaPIC._restore_checkpoint_state!(target, destination..., incoming)
            end
        end
        # Pointer arrays retain their addresses in Julia's raw array encoding;
        # public restore must reject such incoming storage before mutation.
        io_ownership_config(incoming).extra = [Ptr{Cvoid}(UInt(0x1234))]
        io_ownership_load_rejects(target, destination, incoming)
    end
end

@testset "Serialization edge counts distinguish wrappers, cycles and disjoint storage" begin
    T = Float64
    source, args, config = io_ownership_run(HybridStepper, T, Val(1), false)
    a = T[0.1, 0.2, 0.3, 0.4]
    v = view(a, 2:3)
    wrapper = IOOwnershipArray(v, Ref(zero(T)), nothing)
    mutable_wrapper = Ref(wrapper)
    cycle = Any[]
    push!(cycle, cycle, a, a)
    bits = BitArray([true, false, true, false])
    members = Set(T[0.1])
    expression = Expr(:tuple, a)
    positive = (
        (a, a),
        v,
        view(a, [2, 3]),
        view(reshape(T.(1:16), 4, 4), [1, 2], [1, 2]),
        view(reshape(T.(1:16), 4, 4), 1:2, 1:2),
        (view(a, 1:2), view(a, 3:4)),
        (view(T[], :), view(T[], :)),
        wrapper,
        IOSerializationDict(Dict(:parameters => v)),
        (mutable_wrapper, mutable_wrapper),
        cycle,
        (view(bits, 1:2), view(bits, 3:4), bits.chunks),
        (members, members.dict),
        expression,
        (expression, expression),
        (expression, a),
        (expression, Expr(:tuple, a)),
        Expr(:tuple, v),
        (C_NULL, Ref(C_NULL), [C_NULL], IOSerializationPointer(C_NULL)),
        view([Ptr{Cvoid}(UInt(0x1234)), C_NULL], 2:2),
        (big(12), BigFloat(0.125), r"parameter"),
    )
    mktempdir() do directory
        checkpoint = joinpath(directory, "checkpoint")
        for extra in positive
            config.extra = extra
            @test isnothing(io_ownership_validate(source, args))
            save_checkpoint(checkpoint, source, args...)
            saved = deserialize(checkpoint)
            @test isnothing(HybridPlasmaPIC._validate_checkpoint_state(saved, source))
        end
    end
    # Metadata-first and logical-first visits must give the same result.
    for extra in (
        (wrapper, v),
        (v, wrapper),
        (a, v),
        (v, a),
        IOSerializationDict(Dict(:first => v, :second => v)),
    )
        config.extra = extra
        @test_throws ArgumentError io_ownership_validate(source, args)
    end
    # Unused table capacity is not serialized and cannot introduce a native
    # resource or an array relationship into the logical configuration.
    dictionary = Dict{Symbol,Any}(:old => Ref(1))
    empty!(dictionary)
    dictionary.vals[1] = Ptr{Cvoid}(UInt(0x1234))
    config.extra = dictionary
    @test isnothing(io_ownership_validate(source, args))
    # Immutable fan-out is counted up to two, not expanded exponentially.
    nested = (a,)
    for _ = 1:12
        nested = (nested, nested)
    end
    config.extra = nested
    @test isnothing(io_ownership_validate(source, args))
end

@testset "Independent native plans reject before publication or public restore" begin
    for State in (HybridStepper, CAMCLStepper, EMPIC1D, EMPIC, HallMHDState)
        source, args, config = io_ownership_run(State, Float64, Val(1), false)
        target, destination, _ = io_ownership_run(State, Float64, Val(1), false)
        independent = FourierGrid((4,), (2π,))
        io_ownership_rejects_publication(source, args, (independent.plan, independent.iplan)) do p
            config.extra = p
            # Legacy serialized plans retain their type but lose the handle.
            # Reject that identifiable invalid resource too; never execute it.
            io_ownership_load_rejects(target, destination, io_ownership_state(source, args))
        end
    end
end

@testset "Reconstructed configuration buffers cannot own evolving particle storage" begin
    T = Float64
    for (State, variant) in IO_OWNERSHIP_FAMILIES
        State === HallMHDState && continue
        dictionary = Dict(:parameter => T(0.1))
        source, args, config =
            io_ownership_run(State, T, Val(1), variant; count = length(dictionary.vals))
        particles = first(io_ownership_particles(args))
        dictionary.vals .= particles.x[1]
        replacement = io_ownership_with_x(particles, dictionary.vals)
        if first(args) isa AbstractVector
            populations = ParticleSet{1,T}[ps for ps in first(args)]
            populations[1] = replacement
            args = (populations,)
        else
            args = (replacement, Base.tail(args)...)
        end
        # Dict uses Memory on supported Julia versions. An Array assignment to
        # this field would convert/copy and would not reproduce the lost link.
        @test dictionary.vals === first(io_ownership_particles(args)).x[1]
        slot = only(findall(!iszero, dictionary.slots))
        original = dictionary[:parameter]
        replacement.x[1][slot] += one(T)
        @test dictionary[:parameter] == original + one(T)
        replacement.x[1][slot] = original
        target, destination, _ = io_ownership_run(State, T, Val(1), variant)
        io_ownership_rejects_publication(source, args, (dictionary,)) do value
            config.extra = value
        end
        incoming = io_ownership_state(source, args)
        before = io_ownership_bytes(incoming)
        io_ownership_rejects_unchanged(target, destination) do
            HybridPlasmaPIC._restore_checkpoint_state!(target, destination..., incoming)
        end
        @test io_ownership_bytes(incoming) == before
    end
end
