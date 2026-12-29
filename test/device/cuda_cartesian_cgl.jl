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

# With p_perp = 0 and no field in the direction of the density gradient,
# every nonzero stress is constant along every axis that differentiates
# it. For p_parallel = 0 the same holds for a gradient along an axial B.
@testset "CGL pressure constant on derivative lines, $T" for T in (Float32, Float64)
    for (n, b, perp) in (
        ((53, 7), (1, 0, 0), false),
        ((7, 53), (1, 0, 0), true),
        ((53, 7), (1, 0, 1 / 8), false),
        ((53, 7, 3), (1, 1 / 8, 0), false),
        ((53, 7, 3), (1, 1, 0), false),
    )
        D = length(n)
        ps = ParticleSet{D,T}(prod(n))
        for (i, I) in enumerate(CartesianIndices(n))
            for d = 1:D
                ps.x[d][i] = I[d] - 1
            end
            ps.weight[i] = iseven(I[perp ? 1 : D]) ? 1 / 2 : 1
        end
        scale = maxintfloat(T) / 2
        law = perp ? CGLElectrons{T}(scale, zero(T)) : CGLElectrons{T}(zero(T), scale)
        st = cuda_hybrid_stepper(
            n,
            T.(n),
            HybridModel(law),
            device(ps);
            B = map(v -> device(fill(T(v), n)), b),
            dt = T(1 / 1024),
            shape = NGP(),
        )
        seed = cuda_hybrid_host_snapshot(init!(st))
        @test all(a -> all(iszero, a), (seed.fields.gradp..., seed.fields.E...))
        advanced = cuda_hybrid_host_snapshot(step!(st))
        @test advanced.species == seed.species
        @test advanced.fields == seed.fields
    end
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

# With a single axial field, Pdd equals p_parallel exactly, even when
# p_parallel rounds away in p_parallel - p_perp. On the four-node axis
# n = (1,2,1,1) gives p_parallel = (1,8,1,1) and D p_parallel at the
# origin is 7π/4. NGP keeps the density fixed during these short steps.
@testset "Axial CGL pressure $T $axis" for T in (Float32, Float64), axis = 1:3

    D = max(2, axis)
    n = ntuple(d -> d == axis ? 4 : 2, D)
    ps = ParticleSet{D,T}(prod(n))
    for (i, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            ps.x[d][i] = I[d] - 1
        end
        ps.weight[i] = I[axis] == 2 ? 2 : 1
    end
    law = CGLElectrons{T}(ldexp(one(T), 60), one(T))
    B = ntuple(d -> device(fill(T(d == axis), n)), 3)
    make(ions) = cuda_hybrid_stepper(
        n,
        T.(n),
        HybridModel(law),
        device(ions);
        dt = T(1 / 64),
        B,
        shape = NGP(),
    )
    st = init!(make(ps))
    initial = cuda_hybrid_host_snapshot(st)
    @test initial.policy === 3
    @test initial.gyrotropic.fields.parallel == initial.fields.n .^ 3
    grad = T(7π / 4)
    @test initial.fields.gradp[axis][1] ≈ grad rtol = 8eps(T) atol = 0
    for d in setdiff(1:3, axis)
        @test all(iszero, initial.fields.gradp[d])
    end
    @test initial.fields.E[axis][1] ≈ -grad rtol = 8eps(T) atol = 0
    s = cuda_hybrid_host_snapshot(step!(st))
    @test only(s.species).v[axis][1] ≈ -grad / 128 rtol = 16eps(T) atol = 0
    @test iszero(sum(Rational{BigInt}, s.fields.n .* s.fields.E[axis]))
    in_directory() do dir
        raw = joinpath(dir, "raw")
        serialize(raw, (; s..., policy = 1))
        @test_throws "constitutive replay" load_checkpoint!(st, raw)
        @test isequal(cuda_hybrid_host_snapshot(st), s)
        save_checkpoint(raw, st)
        reader = make(ParticleSet{D,T}(1))
        load_checkpoint!(reader, raw)
        @test isequal(cuda_hybrid_host_snapshot(reader), s)
        for state in (reader, st)
            step!(state; dt = T(1 / 128))
        end
        result = cuda_hybrid_host_snapshot(reader)
        @test isequal(result, cuda_hybrid_host_snapshot(st))
        @test only(result.species).v[axis][1] ≈ -grad * T(5 / 256) rtol = 16eps(T) atol = 0
    end
end

# A tilt of 2^-30 is enough to put one unit of transverse pressure
# back into the longitudinal stress. The neighbors of the origin have
# n = 2 and 1. Their diagonal pressure difference is 7 + (1 + r^2)
# up to terms below the resolution of both grid types.
@testset "Inclined CGL pressure $T $axis" for T in (Float32, Float64), axis = 1:3
    D = axis
    n = ntuple(d -> d == axis ? 4 : 2, D)
    ps = ParticleSet{D,T}(prod(n))
    for (i, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            ps.x[d][i] = I[d] - 1
        end
        ps.weight[i] = I[axis] == 2 ? 2 : 1
    end
    law = CGLElectrons{T}(ldexp(one(T), 60), one(T))
    for r in (0, -2)
        b = ldexp(one(T), -30)
        B = ntuple(d -> device(fill((one(T), b, r * b)[mod1(d - axis + 1, 3)], n)), 3)
        make(p) = cuda_hybrid_stepper(
            n,
            T.(n),
            HybridModel(law),
            device(p);
            dt = T(1 / 64),
            B,
            shape = NGP(),
        )
        st = init!(make(ps))
        initial = cuda_hybrid_host_snapshot(st)
        @test initial.policy === 3
        grad = T((8 + r^2) * π / 4)
        @test initial.fields.gradp[axis][1] ≈ grad rtol = 16eps(T) atol = 0
        @test initial.fields.E[axis][1] ≈ -grad rtol = 16eps(T) atol = 0
        in_directory() do dir
            path = joinpath(dir, "raw")
            save_checkpoint(path, st)
            reader = make(ParticleSet{D,T}(1))
            load_checkpoint!(reader, path)
            @test isequal(cuda_hybrid_host_snapshot(reader), initial)
            for policy in (1, 2)
                serialize(path, (; initial..., policy))
                @test_throws "constitutive replay" load_checkpoint!(reader, path)
                @test isequal(cuda_hybrid_host_snapshot(reader), initial)
            end
        end
    end
end
