using Test, HybridPlasmaPIC, Main.TestSupport
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)

device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function device(ps::ParticleSet{D,T}) where {D,T}
    return ParticleSet{D,T}(
        map(device, ps.x),
        map(device, ps.v),
        device(ps.weight),
        device(ps.id),
        device(ps.tag),
        ps.q,
        ps.m,
    )
end

@testset "Midstage CGL singularity leaves the accepted state intact" begin
    # With three nodes and NGP, u = (2/k) sin(kx) moves each nonzero
    # marker less than half a cell by h/2.  The midpoint moments therefore
    # still give d_x(u By) = 2 at x = 0. There By vanishes in RK4 stage 2.
    p = ParticleSet{1,Float64}(3)
    p.x[1] .= 0:2
    p.v[1] .= [0, sqrt(3) / (2pi / 3), -sqrt(3) / (2pi / 3)]
    B = map(device, (zeros(3), ones(3), zeros(3)))
    ions = device(p)
    c = CGLElectrons(1 / 4, 1 / 8, 1.0, 1.0)
    model = HybridModel(c)
    make(m = model; kwargs...) =
        cuda_hybrid_stepper((3,), (3.0,), m, ions; shape = NGP(), dt = 1.0, kwargs...)
    @test_throws ArgumentError make()
    @test_throws ArgumentError make(HybridModel(c; η = 0.1); B)
    @test_throws ArgumentError make(HybridModel(c; ηH = 0.1); B)
    @test_throws ArgumentError make(HybridModel(c; de2 = 0.1); B)
    @test_throws ArgumentError make(; B, pe = device(ones(3)))
    @test_throws ArgumentError init!(make(; B = map(device, (zeros(3), fill(1e-13, 3), zeros(3)))))
    st = init!(make(; B))
    initial = cuda_hybrid_host_snapshot(st)
    @test_throws "Cartesian CGL stress" step!(st)
    @test isequal(cuda_hybrid_host_snapshot(st), initial)
    in_directory() do dir
        for field in (:n, :ui, :B)
            wrong = deepcopy(initial)
            a = getproperty(wrong.gyrotropic.opening, field)
            (field === :n ? a : a[2])[1] += 1 / 8
            path = joinpath(dir, "raw")
            serialize(path, wrong)
            @test_throws ArgumentError load_checkpoint!(st, path)
            @test isequal(cuda_hybrid_host_snapshot(st), initial)
        end
    end
    @test step!(st; dt = 1 / 128) === st
end

@testset "Principal stress range and device ownership $T" for T in (Float32, Float64)
    n = (4, 3)
    p = ParticleSet{2,T}(prod(n))
    for (j, I) in enumerate(CartesianIndices(n)), d = 1:2
        p.x[d][j] = I[d] - 1
    end
    B = map(device, (ones(T, n), ones(T, n), zeros(T, n)))
    function build(perp, par)
        model = HybridModel(CGLElectrons{T}(perp, par))
        return init!(cuda_hybrid_stepper(n, T.(n), model, device(p); dt = T(1 / 128), B))
    end
    @test_throws ArgumentError build(-one(T), one(T))
    @test_throws ArgumentError build(nextfloat(zero(T)), one(T))
    @test_throws ArgumentError build(floatmax(T), one(T))
    @test_throws ArgumentError build(one(T), floatmin(T))
    @test_throws ArgumentError build(one(T), T(NaN))
    st = build(zero(T), zero(T))
    s = cuda_hybrid_host_snapshot(step!(st))
    @test all(iszero, s.fields.pe)
    @test all(iszero, s.gyrotropic.fields.parallel)
    @test all(v -> all(iszero, v), s.fields.gradp)
    @test all(
        a -> a isa CUDA.CuArray{T,2,CUDA.DeviceMemory},
        (st.fields.gyrotropic.fields..., st.work.gyrotropic.stress..., st.fields.gradp...),
    )
end

@testset "Sub-ulp CGL drift and the periodic seam $direction" for direction in (-1, 1)
    p = ParticleSet{1,Float32}(8)
    p.x[1] .= 0:7
    p.v[1] .= direction * 2.0f0^(-24)
    B = map(device, (ones(Float32, 8), zeros(Float32, 8), zeros(Float32, 8)))
    model = HybridModel(CGLElectrons(0.0f0, 0.0f0, 1.0f0, 1.0f0))
    make() = cuda_hybrid_stepper((8,), (8.0f0,), model, device(p); dt = 1.0f0, B, shape = NGP())
    st = init!(make())
    initial = cuda_hybrid_host_snapshot(st)
    saved = cuda_hybrid_host_snapshot(step!(st))
    @test only(saved.species).x[1][5] === 4.0f0
    @test only(saved.gyrotropic.offsets)[1][5] == direction * 2.0^-24
    if direction == -1
        @test only(saved.species).x[1][1] === 0.0f0
        @test only(saved.gyrotropic.offsets)[1][1] == -2.0^-24
    end
    in_directory() do dir
        raw = joinpath(dir, "raw")
        for (record, change) in ((initial, 2.0^-24), (saved, 1.0), (saved, NaN))
            bad = deepcopy(record)
            only(bad.gyrotropic.offsets)[1][5] = change
            serialize(raw, bad)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(cuda_hybrid_host_snapshot(st), saved)
        end
        save_checkpoint(raw, st)
        reader = make()
        load_checkpoint!(reader, raw)
        for _ = 2:8
            step!(st)
            step!(reader)
        end
        final = cuda_hybrid_host_snapshot(reader)
        @test isequal(cuda_hybrid_host_snapshot(st), final)
        @test only(final.species).x[1] == Float32.(mod.((0:7) .+ direction * 2.0^-21, 8))
        @test all(iszero, only(final.gyrotropic.offsets)[1])
    end
end

@testset "Independent CGL scales for extreme represented pressure $T" for T in (Float32, Float64)
    n = (4, 4)
    p = ParticleSet{2,T}(16)
    for (j, I) in enumerate(CartesianIndices(n)), d = 1:2
        p.x[d][j] = I[d] - 1
    end
    B = map(device, (ones(T, n), zeros(T, n), zeros(T, n)))
    pressure = floatmax(T) / T(16)
    model = HybridModel(CGLElectrons{T}(pressure, pressure))
    st = init!(cuda_hybrid_stepper(n, T.(n), model, device(p); dt = T(1 / 128), B))
    a = cuda_hybrid_host_snapshot(step!(st))
    @test all(==(pressure), a.fields.pe)
    @test all(==(pressure), a.gyrotropic.fields.parallel)
    @test all(v -> all(iszero, v), a.fields.gradp)
    @test all(v -> all(iszero, v), a.fields.E)
end
