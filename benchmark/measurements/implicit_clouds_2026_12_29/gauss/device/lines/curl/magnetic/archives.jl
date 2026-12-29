# Use a real previous writer, then the current reader, in separate processes.
include("../setup.jl")
using Serialization

const operation, root = ARGS
@assert operation in ("old", "read")
operation == "old" && mkpath(root)
device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)

function build(T, variable_dt, n_sub)
    p = ParticleSet{2,T}(0; q = 0, m = 1)
    ions = ParticleSet{2,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    E = ntuple(_ -> zeros(T, 3, 3), 3)
    if n_sub == 1
        E[3][:, 1] .= eps(T) / 64
        E[3][1, :] .= eps(T) / eps(Float64)
    else
        E[3] .= 1
        E[3][1, :] .= 2
    end
    return init!(
        cuda_implicit_empic(
            (3, 3),
            (T(3 * 0x1p58), T(3 * 0x1p-7)),
            ions;
            c = T(T === Float32 ? 0x1p-20 : 0x1p-32),
            E = map(device, E),
            dt = n_sub,
            n_sub,
            variable_dt,
        ),
    )
end

function roundtrip(T, variable, cycles)
    new() = build(T, variable, cycles)
    raw = joinpath(root, string(T, "-", variable, "-", cycles))
    arc = raw * ".arc"
    schema = cycles == 1 ? (variable ? 3 : 4) : (variable ? 6 : 5)
    snapshot = cuda_implicit_em_host_snapshot
    if operation == "old"
        st = step!(new())
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 18)
        @test snapshot(st).schema === schema
        @test isequal(deserialize(raw), load_run(arc).state)
        println((; T, variable, cycles, schema, max_B = maximum(abs, Array(st.fields.B[1]))))
        return
    end
    earlier = deserialize(raw)
    @test earlier.schema === schema
    reference = nothing
    for (load!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
        st = new()
        load!(st, file)
        restored = snapshot(st)
        @test isequal(restored, (; earlier..., runtime = restored.runtime))
        mktempdir() do dir
            path = joinpath(dir, "current")
            save_checkpoint(path, st)
            @test isequal(deserialize(path), restored)
            step!(st)
            first = snapshot(st)
            @test first.schema === 7 && first.vacuum_solver === :line_curls
            @test isequal(snapshot(step!(st; dt = 0)), first)
            if reference !== nothing
                @test isequal(first, reference)
            end
            reference = first
            save_checkpoint(path, st)
            archive_run(path * ".arc", st; rng_seed = 19)
            continued = snapshot(step!(st))
            for (reader, src) in ((load_checkpoint!, path), (load_archive!, path * ".arc"))
                fresh = new()
                reader(fresh, src)
                @test isequal(snapshot(fresh), first)
                @test isequal(snapshot(step!(fresh)), continued)
            end
            for bad in (
                (; first..., vacuum_solver = :different),
                (; first..., schema = schema),
                (;
                    first...,
                    latest = (; first.latest..., faraday = nextfloat(first.latest.faraday)),
                ),
            )
                serialize(path, bad)
                @test_throws ArgumentError load_checkpoint!(st, path)
                @test isequal(snapshot(st), continued)
            end
        end
    end
    println((; T, variable, cycles, schema, new_schema = reference.schema))
end

@testset "Vacuum restart on $operation" begin
    for T in (Float32, Float64), variable in (false, true), cycles in (1, 2)
        @testset "$T $variable $cycles" roundtrip(T, variable, cycles)
        flush(stdout)
    end
end
