module CUDAExplicitOwnerTests

using Test, HybridPlasmaPIC
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA hardware is required")
CUDA.allowscalar(false)

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)

function moving_lattice(T)
    row = ParticleSet{1,T}(8)
    row.id .= 1:8
    only(row.x) .= 0:7
    row.v[1] .= T(1 / 4)
    return ParticleSet{1,T}(
        map(device, row.x),
        map(device, row.v),
        device(row.weight),
        device(row.id),
        device(row.tag),
        row.q,
        row.m,
    )
end

function build(row, method, T)
    n, L = (8,), (T(8),)
    dt = T(1 / 8)
    model = HybridModel(IsothermalElectrons(zero(T)))
    if method === :hybrid
        return init!(cuda_hybrid_stepper(n, L, model, row; dt)), cuda_hybrid_host_snapshot
    elseif method === :camcl
        return init!(cuda_camcl_stepper(n, L, model, row; dt)), cuda_camcl_host_snapshot
    end
    relativistic_c = method === :proper ? T(2) : nothing
    charge_sum = method === :proper && T === Float32 ? :signed_bins : nothing
    st = cuda_electrostatic_stepper(n, L, row; dt, relativistic_c, charge_sum)
    return init!(st), cuda_electrostatic_host_snapshot
end

@testset "Explicit resident population identity $method $T" for T in (Float64, Float32),
    method in (:hybrid, :camcl, :electrostatic, :proper)

    p = moving_lattice(T)
    st, snapshot = build(p, method, T)
    s = snapshot(st)
    clone = ParticleSet{1,T}(p.x, p.v, p.weight, p.id, p.tag, p.q, p.m)
    @test clone !== p && only(clone.x) === only(p.x)
    core = method === :camcl ? st.core : st
    @test core.owners isa Tuple && only(core.owners) === p
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 0)
        bytes = read(raw), read(arc)
        ctx, stream = CUDA.context(), CUDA.stream()
        st.species[1] = clone
        @test_throws "population" step!(st; dt = 0)
        @test_throws "population" step!(st)
        @test_throws "population" init!(st)
        @test_throws "population" snapshot(st)
        @test_throws "population" save_checkpoint(raw, st)
        @test_throws "population" archive_run(arc, st; rng_seed = 1)
        @test_throws "population" load_checkpoint!(st, raw)
        @test_throws "population" load_archive!(st, arc)
        @test (read(raw), read(arc)) == bytes
        @test CUDA.context() == ctx && CUDA.stream() === stream
        st.species[1] = p
        @test isequal(snapshot(st), s)
        for (load!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            @test load!(st, file) === st
            @test isequal(snapshot(st), s)
            @test step!(st) === st
            @test first(Array(only(p.x))) ≈ T(1 / 32) rtol = 8eps(T)
        end
        @test CUDA.context() == ctx && CUDA.stream() === stream
    end
end

end
