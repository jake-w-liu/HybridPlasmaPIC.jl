using HybridPlasmaPIC, Test, Serialization
import CUDA, MPI
@assert !MPI.Initialized() && VERSION >= v"1.13"
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
@show VERSION pkgversion(CUDA) pathof(HybridPlasmaPIC) CUDA.name(CUDA.device())
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const H = HybridPlasmaPIC
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
dev(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
const snap = cuda_hybrid_host_snapshot
# Ignore process provenance only when comparing across writers.
state(s) = Base.structdiff(s, (; runtime = nothing))
function make(T, n::NTuple{D}, mode, compensated, eta, hyper) where {D}
    p = ParticleSet{D,T}(prod(n))
    B = ntuple(_ -> zeros(T, n), 3)
    for (j, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            p.x[d][j] = I[d] - 1
        end
        x = I[1] - 1
        if mode === :historical
            p.weight[j] = 2 + sinpi(T(x) / 2)
            B[3][I] = sinpi(T(I[2] - 1) / 2) / 2
        else
            B[2][I] = cospi(T(x) / 2) / 16
            B[3][I] = sinpi(T(x) / 2) / 16
        end
    end
    a = ldexp(one(T), T === Float32 ? -30 : -60)
    closure, extras =
        mode === :historical ? (IsothermalElectrons(a), (;)) :
        (TransportElectrons(T(1.5)), (; pe = dev(fill(T(1 / 64), n))))
    m = HybridModel(closure; η = eta, ηH = hyper)
    init!(
        cuda_hybrid_stepper(
            n,
            T.(n),
            m,
            dev(p);
            dt = T(1 / 64),
            NB = 2,
            B = map(dev, B),
            shape = NGP(),
            particle_coordinates = compensated ? :compensated : nothing,
            extras...,
        ),
    )
end
function exercise(path, action, mode, T, n, compensated, eta, hyper)
    build() = make(T, n, mode, compensated, eta, hyper)
    st = build()
    id = join((mode, T, length(n), compensated, eta, hyper), "-")
    prefix = joinpath(path, id)
    raw, arc = prefix * ".raw", prefix * ".arc"
    if action === :write
        step!(st)
        step!(st; dt = T(1 / 128))
        s = snap(st)
        if mode === :historical
            @test !haskey(s.configuration, :recoil)
            @test !haskey(s, :Eforce)
        else
            @test s.schema == 39 + (eta > 0) + 2compensated
            @test haskey(s, :Eforce) == haskey(s, :pressure_error) == (eta > 0)
        end
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 276)
        @test isequal(deserialize(raw), s)
        @test isequal(HybridPlasmaPIC.load_run(arc).state, s)
        expected = snap(step!(st; dt = T(3 / 256)))
        serialize(prefix * ".expected", expected)
    else
        s, expected = deserialize(raw), deserialize(prefix * ".expected")
        if mode === :historical
            @test snap(st).configuration.recoil === :direct_ideal
            @test haskey(snap(st), :Eforce)
        end
        for (load, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            receiver = build()
            load(receiver, file)
            @test isequal(state(snap(receiver)), state(s))
            step!(receiver; dt = T(3 / 256))
            @test isequal(state(snap(receiver)), state(expected))
        end
    end
    println((; id, action, s.schema, writer = s.runtime))
end
action, mode = Symbol.(ARGS[1:2])
@assert action in (:read, :write) && mode in (:historical, :transport)
path = ARGS[3]
action === :write && mkpath(path)
@testset "Cartesian migration $mode $action" begin
    if mode === :historical
        for T in (Float32, Float64), (eta, hyper) in ((1 / 4, 0), (0, 1 / 256), (1 / 4, 1 / 256))
            exercise(path, action, mode, T, (4, 4), false, eta, hyper)
        end
    else
        for (T, compensated) in ((Float32, false), (Float32, true), (Float64, false)),
            eta in (0, 1 / 4),
            n in ((4,), (4, 2), (4, 2, 2))

            exercise(path, action, mode, T, n, compensated, eta, 0)
        end
    end
end
