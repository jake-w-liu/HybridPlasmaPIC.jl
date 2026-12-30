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
const before = only(ARGS) == "before"
@assert before || only(ARGS) == "after"
function carry!(p, low)
    a, b = 1.0, 0.0
    for _ = 1:4
        a, b, ok = K._cx_pressure_sum(
            a,
            b,
            (1.0, -0.5, 0x1p-52, 0.0),
            H._RK4Affine{Float64}(0.75, 0.125, 6, true),
        )
        if !ok
            a = NaN
        end
    end
    @inbounds p[1], low[1] = a, b
    return nothing
end
@testset "Weak fields" begin
    @testset "Signed pressure carry" begin
        p, low = dev([1.0]), dev([0.0])
        CUDA.@cuda fastmath = false threads = 1 carry!(p, low)
        @show Array(p) Array(low)
        @test only(Array(p)) == (before ? 1.0 : nextfloat(1.0))
        @test iszero(only(Array(low)))
    end
    function helix(T, flow, replay)
        p = ParticleSet{1,T}(4)
        p.x[1] .= 0:3
        fill!(p.v[2], T(flow))
        fill!(p.v[3], T(flow))
        A = replay ? one(T) : ldexp(one(T), T === Float32 ? -30 : -60)
        C, S = T[1, 0, -1, 0], T[0, 1, 0, -1]
        B = replay ? (zeros(T, 4), C - S, C + S) : (ones(T, 4), A * C, A * S)
        m = HybridModel(TransportElectrons(T(1.5)); η = 1 / 4)
        st = init!(
            cuda_hybrid_stepper(
                (4,),
                (T(4),),
                m,
                dev(p);
                shape = NGP(),
                NB = replay ? 1 : 2,
                B = map(dev, B),
                pe = dev(fill(A^2 / 32, 4)),
                dt = T(1 / 16),
            ),
        )
        step!(st)
        return st, A
    end
    @testset "Magnetic mode beneath uniform flow $T" for T in (Float32, Float64)
        for flow in (0, 1)
            st, A = helix(T, flow, false)
            s = snap(st)
            b = complex.(s.fields.B[2], s.fields.B[3]) ./ A
            p = Float64.(s.fields.pe) ./ Float64(A)^2 .- 1 / 32
            v = only(s.species).v
            z = (im - 1 / 4) * (pi / 2)^2 / 32
            amp, heat = 1.0 + 0im, 0.0
            # A moving cold ion responds to the guide field. With no bulk
            # flow the first staggered kick gives u/A = i*k*h/2. At unit
            # flow that increment is below the grid precision in each cell.
            u = iszero(flow) ? im * (pi / 2) / 32 : 0im
            source = im * (pi / 2) * u / 32
            measured =
                complex.(Float64.(s.opening.ui[2]) .- flow, Float64.(s.opening.ui[3]) .- flow) ./ A
            @test maximum(abs, measured .- u .* [1, im, -1, -im]) < 64eps(T)
            for _ = 1:2
                r = amp + (z * amp + source) / 2
                q = amp + (z * r + source) / 2
                t = amp + z * q + source
                heat += -real(z) * (abs2(amp) + 2abs2(r) + 2abs2(q) + abs2(t)) / 12
                amp += z * (amp + 2r + 2q + t) / 6 + source
            end
            observed = maximum(abs, b .- amp .* [1, im, -1, -im])
            gain = sum(abs2, b) / 4 - 1 + sum(p)
            println((; T, flow, b, p, amp, heat, observed, gain))
            @test all(isone, s.opening.n)
            @test maximum(abs, s.opening.ui[2] .- flow) <= A
            if before && flow == 1
                @test b == [1, im, -1, -im]
                @test gain > 0.07
            else
                @test observed < 64eps(T)
                @test maximum(abs, p .- heat) < 64eps(T)
            end
        end
    end
    @testset "Primed restart needs the ideal force $T" for T in (Float32, Float64)
        st, _ = helix(T, 0, true)
        legal = snap(st)
        edit = deepcopy(legal)
        edit.fields.ui[1][1] = ldexp(one(T), T === Float32 ? -30 : -60)
        @test iszero(legal.fields.ui[1][1])
        mktempdir() do dir
            raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
            serialize(raw, edit)
            archive_run(arc, st; rng_seed = 275)
            H.save_run(arc, edit, H.load_run(arc).meta)
            for (reader, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                dest, _ = helix(T, 0, true)
                if before
                    reader(dest, path)
                    @test isequal(snap(dest), edit)
                    step!(dest)
                    @test !all(a -> all(iszero, a), only(snap(dest).species).v)
                else
                    @test_throws ArgumentError reader(dest, path)
                    @test isequal(snap(dest), legal)
                end
                println((; T, reader, accepted = before))
            end
        end
    end
    @testset "Weak prescribed force $T" for T in (Float32, Float64)
        p = ParticleSet{2,T}(16)
        a = ldexp(one(T), T === Float32 ? -30 : -60)
        wave = T[0, 1, 0, -1]
        n = (4, 4)
        B = ntuple(_ -> zeros(T, n), 3)
        for (j, I) in enumerate(CartesianIndices(n))
            x, y = Tuple(I)
            p.x[1][j], p.x[2][j] = x - 1, y - 1
            p.weight[j] = 2 + wave[x]
            B[3][I] = wave[y] / 2
        end
        h = T(1 / 64)
        for eta in (0.0, 1 / 4)
            m = HybridModel(IsothermalElectrons(a); η = eta)
            st = init!(
                cuda_hybrid_stepper(n, T.(n), m, dev(p); dt = h, shape = NGP(), B = map(dev, B)),
            )
            step!(st)
            speed = only(snap(st).species).v[1][3]
            expected = h * T(pi / 2) * a / 4
            println((; T, eta, speed, expected))
            @test speed == (before && eta > 0 ? 0 : expected)
        end
    end
end
