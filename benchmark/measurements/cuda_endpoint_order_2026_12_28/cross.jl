using HybridPlasmaPIC, Test
using Serialization: serialize, deserialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)

resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
resident(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, ps.x),
    map(resident, ps.v),
    resident(ps.weight),
    resident(ps.id),
    resident(ps.tag),
    ps.q,
    ps.m,
)
snapshot(st) = cuda_electrostatic_host_snapshot(st)

const H = 1 / 64
const WARM = (frequency = (4, 0), temperature = 3 / 8, seed = 871)
const SELF = (gcoeff = (0.5, 0.0), u_floor = 1 / 8, seed = 871)
const BOTH = (; SELF..., cross = (; species = (1, 2), gcoeff = 0.25, pairing = :reuse))
const ORDER = :bath_then_coulomb

function packet(D, T; charged = true, empty = false, weighted = false)
    return map(1:2) do s
        ps = ParticleSet{D,T}(empty ? 0 : 6 - s; q = charged ? T(2s - 3) : zero(T), m = T(s))
        for j in eachindex(ps.weight)
            ps.weight[j] = weighted ? T(j) / 8 : T(1 / 8)
            ps.id[j] = 10s + j
            for d = 1:D
                ps.x[d][j] = T(j > 3) + T(0.375) + T(d - 1) / 32
            end
            for d = 1:3
                ps.v[d][j] = T(mod(j + 2d + s, 9) - 4) / 8
            end
        end
        ps
    end
end

function solver(
    rows::Vector{<:ParticleSet{D,T}};
    shape = NGP(),
    signed = false,
    cells = 5,
    kwargs...,
) where {D,T}
    return cuda_electrostatic_stepper(
        ntuple(_ -> cells, D),
        ntuple(_ -> T(cells), D),
        map(resident, rows);
        shape,
        dt = H,
        charge_sum = signed ? :signed_bins : nothing,
        kwargs...,
    )
end

const action, directory = ARGS
@assert action in ("write", "read")
action == "write" && mkdir(directory)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)

function launch(D, T, shape, order; empty = false)
    solver(
        packet(D, T; empty, weighted = true);
        shape,
        signed = true,
        velocity_bath = WARM,
        coulomb = (; BOTH..., weight_policy = :stochastic),
        source_order = order,
    )
end

function write_states(path, D, T, shape, order)
    st = init!(launch(D, T, shape, order))
    writer = map(Base.pkgversion, (CUDA, CUDA.cuFFT))
    for phase = 0:2
        before = snapshot(st)
        @test before.schema === (order === ORDER ? 11 : 13)
        @test before.step === phase
        @test before.runtime.cuda == string(writer[1])
        @test before.runtime.cufft == string(writer[2])
        @test any(!iszero, before.fields.E[1])
        key = path * string(phase)
        save_checkpoint(key * ".raw", st)
        archive_run(key * ".archive", st; rng_seed = 871)
        after = snapshot(step!(st))
        @test after.coulomb_source.phase.cross.pair_events > 0
        @test after.runtime == before.runtime
        serialize(key * ".reference", (writer, before, after))
    end
end

function expected_state(s, writer)
    @test s.runtime.cuda == string(writer[1])
    @test s.runtime.cufft == string(writer[2])
    runtime = (;
        s.runtime...,
        cuda = string(Base.pkgversion(CUDA)),
        cufft = string(Base.pkgversion(CUDA.cuFFT)),
    )
    return (; s..., runtime)
end

function read_states(path, D, T, shape, order)
    for phase = 0:2
        key = path * string(phase)
        writer, before, after = deserialize(key * ".reference")
        @test writer[1] != Base.pkgversion(CUDA)
        old, new = expected_state(before, writer), expected_state(after, writer)
        for (ext, restore!) in ((".raw", load_checkpoint!), (".archive", load_archive!))
            st = launch(D, T, shape, order; empty = true)
            @test restore!(st, key * ext) === st
            @test isequal(snapshot(st), old)
            @test isequal(snapshot(step!(st; dt = 0)), old)
            @test isequal(snapshot(step!(st)), new)
        end
    end
end

@testset "Ordered stochastic endpoint continuation, $action" begin
    for T in (Float32, Float64), D = 1:3, order in (ORDER, :coulomb_then_bath)
        shape = (CIC(), TSC(), PCS())[D]
        label = string(T, "-", D, "-", order)
        @show label
        flush(stdout)
        @testset "$label" begin
            work = action == "write" ? write_states : read_states
            work(joinpath(directory, label), D, T, shape, order)
        end
        GC.gc()
        CUDA.reclaim()
    end
end
