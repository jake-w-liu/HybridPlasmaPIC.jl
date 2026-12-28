# Run the writer and reader as independent Julia processes with different
# CUDA.jl environments pointing at the same checkout.
using HybridPlasmaPIC, Test
using Serialization: serialize, deserialize
import CUDA

@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
const action = ARGS[1]
const directory = ARGS[2]
@assert action in ("write", "read")
action == "write" && mkdir(directory)
resident(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
const snapshot = cuda_camcl_host_snapshot

function launch(T, D, shape; empty = false)
    n = ntuple(_ -> 4, D)
    wave = shape isa NGP
    p = ParticleSet{D,T}(empty ? 0 : prod(n))
    for i in eachindex(p.id)
        for j = 1:D
            p.x[j][i] = T(CartesianIndices(n)[i][j] - 1)
        end
        p.v[1][i] = T(1 / 4)
        p.weight[i] = one(T)
        p.id[i] = i
    end
    ions = ParticleSet{D,T}(
        map(resident, p.x),
        map(resident, p.v),
        resident(p.weight),
        resident(p.id),
        resident(p.tag),
        p.q,
        p.m,
    )
    B = (ones(T, n), zeros(T, n), zeros(T, n))
    if wave
        a = T[1/8, 0, -1/8, 0]
        for I in CartesianIndices(n)
            B[2][I] = a[I[1]]
            B[3][I] = a[mod1(I[1] + 1, 4)]
        end
    end
    law = D == 2 ? PolytropicElectrons(T(1 / 8), one(T), T(2)) : IsothermalElectrons(T(1 / 8))
    cuda_camcl_stepper(
        n,
        T.(n),
        HybridModel(law),
        [ions];
        B = map(resident, B),
        dt = T(1 / 32),
        NB = 4,
        shape,
        cartesian = true,
        particle_coordinates = T === Float32 ? :compensated : nothing,
    )
end

function step_once(st, T, phase)
    step!(st; dt = T(1 / 64), NB = 2)
    next = snapshot(st)
    @test next.receipt.bootstrap === (:initial, :persistent, :magnetic_edit)[phase]
    @test next.core.step === phase
    @test next.core.time === T(phase / 64)
    @test next.pair.output == next.core.fields.B
    next
end

function write_states(T, D, shape, prefix)
    st = init_camcl!(launch(T, D, shape))
    for phase = 1:3
        if phase == 3
            fill!(st.fields.B[1], T(3 / 2))
            @test cuda_camcl_host_diagnostics(st).magnetic_edit_pending
        end
        path = prefix * string(phase)
        old = snapshot(st)
        if phase == 2 && shape isa NGP
            @test old.pair.lead != old.pair.lag
            @test !all(iszero, old.core.fields.E[2])
        end
        save_checkpoint(path * ".raw", st)
        archive_run(path * ".archive", st; rng_seed = 183)
        new = step_once(st, T, phase)
        writer = map(Base.pkgversion, (CUDA, CUDA.cuFFT))
        @test old.core.runtime.cuda == string(writer[1])
        @test old.core.runtime.cufft == string(writer[2])
        @test old.core.runtime == new.core.runtime
        serialize(path * ".reference", (writer, old, new))
    end
end

# A new host snapshot records the current runtime. Compute the expected
# package versions from the loaded modules before reading either file.
# Keep the device, Julia, spectral operators and all solver data intact.
function expected_state(s, writer)
    @test s.core.runtime.cuda == string(writer[1])
    @test s.core.runtime.cufft == string(writer[2])
    runtime = (;
        s.core.runtime...,
        cuda = string(Base.pkgversion(CUDA)),
        cufft = string(Base.pkgversion(CUDA.cuFFT)),
    )
    return (; s..., core = (; s.core..., runtime))
end

function read_states(T, D, shape, prefix)
    for phase = 1:3
        path = prefix * string(phase)
        writer, before, after = deserialize(path * ".reference")
        @test writer[1] != Base.pkgversion(CUDA)
        old, new = expected_state(before, writer), expected_state(after, writer)
        for (ext, restore!) in ((".raw", load_checkpoint!), (".archive", load_archive!))
            st = launch(T, D, shape; empty = true)
            @test restore!(st, path * ext) === st
            @test isequal(snapshot(st), old)
            @test isequal(step_once(st, T, phase), new)
        end
    end
end

@testset "Cartesian CAM-CL in a separate process, $action" begin
    for T in (Float32, Float64), D = 1:3, shape in (NGP(), CIC())
        label = string(T, "-", D, "-", nameof(typeof(shape)))
        @show label
        flush(stdout)
        @testset "$label" begin
            work = action == "write" ? write_states : read_states
            work(T, D, shape, joinpath(directory, label))
        end
        GC.gc()
        CUDA.reclaim()
    end
end
