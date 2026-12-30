using HybridPlasmaPIC, Test, Serialization
import CUDA, MPI
@assert !MPI.Initialized() && VERSION >= v"1.13"
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
@show VERSION pkgversion(CUDA) pathof(HybridPlasmaPIC) CUDA.name(CUDA.device())
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const H = HybridPlasmaPIC
device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
device(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(device, p.x),
    map(device, p.v),
    device(p.weight),
    device(p.id),
    device(p.tag),
    p.q,
    p.m,
)
const snap = cuda_hybrid_host_snapshot
@testset "Carry and force policy" begin
    # Three weighted updates with h=1 total exactly one ulp. Each separate
    # increment is 2^-52/3, which no finite pair of binary numbers can equal.
    function carry_nondyadic!(p, low, h, n)
        i = Int(CUDA.threadIdx().x)
        sign = i == 1 ? 1.0 : -1.0
        a, b = 1.5, 0.0
        for _ = 1:n
            a, b, ok = K._cx_pressure_sum(
                a,
                b,
                (1.0, -0.5, sign * 0x1p-52, 0.0),
                HybridPlasmaPIC._RK4Affine{Float64}(h, h / 6, 6, true),
            )
            if !ok
                a = NaN
            end
        end
        @inbounds p[i], low[i] = a, b
        return nothing
    end
    @testset "Signed pressure carry h=$h" for (h, n) in ((0.75, 4), (1.0, 3), (1 / 64, 192))
        p, low = device(zeros(2)), device(zeros(2))
        CUDA.@cuda fastmath = false threads = 2 carry_nondyadic!(p, low, h, n)
        @test Array(p) == [nextfloat(1.5), prevfloat(1.5)]
        @test maximum(abs, Array(low)) < 0x1p-100
    end

    # The receiving stepper's previously accepted bank becomes the scratch
    # bank during restore. Reinitializing a historical state must fill it
    # using the new policy before advertising a fresh direct-force snapshot.
    @testset "Reinitialize a pre-recoil record $T" for T in (Float32, Float64)
        function make_recoil_case(speed, guide)
            p = ParticleSet{1,T}(4)
            p.x[1] .= 0:3
            fill!(p.v[1], T(speed))
            B = (zeros(T, 4), zeros(T, 4), fill(T(guide), 4))
            return init!(
                cuda_hybrid_stepper(
                    (4,),
                    (T(4),),
                    HybridModel(IsothermalElectrons(zero(T)); η = 1 / 4),
                    device(p);
                    shape = NGP(),
                    B = map(device, B),
                    dt = T(1 / 64),
                ),
            )
        end
        cold = cuda_hybrid_host_snapshot(make_recoil_case(0, 0))
        legacy = Base.structdiff(cold, (; Eforce = nothing))
        config = Base.structdiff(cold.configuration, (; recoil = nothing))
        legacy = (; legacy..., configuration = config)
        mktempdir() do dir
            path = joinpath(dir, "old")
            serialize(path, legacy)
            receiver = make_recoil_case(1 / 4, 1)
            @test all(==(T(1 / 4)), cuda_hybrid_host_snapshot(receiver).Eforce[2])
            load_checkpoint!(receiver, path)
            @test isequal(cuda_hybrid_host_snapshot(receiver), legacy)
            init!(receiver)
            @test all(iszero, Array(receiver.fields.Eforce[2]))
            @test isequal(cuda_hybrid_host_snapshot(receiver), cold)
            @test step!(receiver) === receiver
        end
    end

    # The second ideal component has a signed zero. The Laplacian belongs
    # only to the induction field and must not change the ideal zero sign.
    @testset "Opening force replay with negative Laplacian $T" for T in (Float32, Float64)
        vec(x, y, z) = map(a -> device(T[a]), (x, y, z))
        U, B, J = vec(0, 0, 0), vec(0, 0, 2), vec(0, -0.5, -1)
        grad, inverse, z = (device(T[0]),), device(T[1]), zero(T)
        E, F, opening = vec(0, 0, 0), vec(0, 0, 0), vec(0, 0, 0)
        status = device(zeros(Int64, 3))
        lap = vec(0, -1, 1)
        CUDA.@cuda fastmath = false threads = 1 K._ch_ohm!(
            status,
            E,
            U,
            B,
            J,
            grad,
            inverse,
            z,
            T(1 / 128),
            lap,
            nothing,
            F,
            Val(true),
            1,
        )
        CUDA.@cuda fastmath = false threads = 1 K._ch_ohm!(
            status,
            opening,
            U,
            B,
            J,
            grad,
            inverse,
            z,
            z,
            nothing,
            nothing,
            nothing,
            Val(true),
            1,
        )
        @test all(iszero, Array(status))
        @test only(Array(E[2])) == T(1 / 128)
        @test iszero(only(Array(F[2])))
        @test isequal(map(Array, F), map(Array, opening))
    end
end
