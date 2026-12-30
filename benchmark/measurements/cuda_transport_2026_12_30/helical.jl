using LinearAlgebra
BLAS.set_num_threads(1)
using HybridPlasmaPIC, Test
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
@show VERSION Threads.nthreads() pathof(HybridPlasmaPIC)
const backend = only(ARGS)
backend in ("cpu", "cuda") || error("choose cpu or cuda")
if backend == "cuda"
    import CUDA, MPI
    @assert !MPI.Initialized()
    @show pkgversion(CUDA) CUDA.name(CUDA.device())
    CUDA.functional() && CUDA.cuFFT.functional() || error("CUDA and cuFFT required")
    CUDA.allowscalar(false)
end
device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function launch(T, n::NTuple{D}, L, h, model, p, B, pe) where {D}
    if backend == "cpu"
        s = HybridStepper(FourierGrid(n, L), model, NGP(), prod(n))
        foreach(copyto!, s.fields.B, B)
        copyto!(s.fields.pe, pe)
        init!(s, p)
        for j = 1:round(Int, 1 / h)
            step!(s, p, h; NB = 2)
        end
        @test s.time[] == one(T)
        @test s.last_dt[] == h
        return s.fields, p
    end
    ions = ParticleSet{D,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    s = cuda_hybrid_stepper(
        n,
        L,
        model,
        ions;
        dt = h,
        NB = 2,
        shape = NGP(),
        B = map(device, B),
        pe = device(pe),
    )
    init!(s)
    for j = 1:round(Int, 1 / h)
        step!(s)
    end
    state = cuda_hybrid_host_snapshot(s)
    @test state.time == one(T)
    @test state.velocity_offset == -h / 2
    return state.fields, only(state.species)
end

function runmode(T, D, sign, h)
    n = ntuple(i -> i == 1 ? 8 : 3, D)
    L = ntuple(i -> i == 1 ? T(8) : T(6), D)
    spacing = L ./ n
    k, eta, gamma, b0, p0 = π / 4, 1 / 4, 3 / 2, 1 / 16, 1 / 64
    sigma = (im - eta) * k^2
    λ = (sigma + sign * sqrt(sigma^2 - 4k^2)) / 2
    u0 = im * k * b0 / λ
    phase = [cis(k * (I[1] - 1)) for I in CartesianIndices(n)]
    b = b0 .* phase
    B = (ones(T, n), T.(real.(b)), T.(imag.(b)))
    pe = fill(T(p0), n)
    p = ParticleSet{D,T}(prod(n))
    for (j, I) in enumerate(CartesianIndices(n))
        for i = 1:D
            p.x[i][j] = (I[i] - 1) * spacing[i]
        end
        p.weight[j] = prod(spacing)
        p.v[2][j] = real(u0 * phase[I])
        p.v[3][j] = imag(u0 * phase[I])
    end
    model = HybridModel(TransportElectrons(T(gamma)); η = eta)
    f, rows = launch(T, n, L, T(h), model, p, B, pe)
    @test all(isone, f.n)
    v = complex.(Float64.(rows.v[2]), Float64.(rows.v[3]))
    b1 = complex.(Float64.(f.B[2]), Float64.(f.B[3]))
    u1 = complex.(Float64.(f.ui[2]), Float64.(f.ui[3]))
    @test maximum(abs, rows.v[1]) < 256eps(T)
    @test maximum(abs, f.B[1] .- 1) < 256eps(T)
    @test maximum(abs, u1 .- reshape(v, n) .- (im * h * k / 2) .* b1) < 256eps(T)
    b_error = maximum(abs, b1 .- exp(λ) .* b) / b0
    u_error = maximum(abs, v .- (u0 * exp(λ * (1 - h / 2))) .* vec(phase)) / abs(u0)
    initial = (b0^2 + abs2(u0)) / 2
    heat = sum(Float64, f.pe) / prod(n) - p0
    heat_exact = -(gamma - 1) * initial * expm1(2real(λ))
    heat_error = abs(heat / heat_exact - 1)
    final = (sum(abs2, b1) + sum(abs2, u1)) / (2prod(n)) + heat / (gamma - 1)
    drift = abs(final / initial - 1)
    println((; backend, T, D, sign, h, b_error, u_error, heat_error, drift))
    return (b_error, u_error, heat_error), drift
end

@testset "Coupled helical transport" begin
    @testset "Coupled transport branch $sign $D $T" for T in (Float32, Float64),
        D = 1:3,
        sign in (-1, 1)

        values = [runmode(T, D, sign, h) for h in (1 / 4, 1 / 8, 1 / 16)]
        for j = 1:2, d = 1:3
            @test 1.8 <= log2(values[j][1][d] / values[j+1][1][d]) <= 2.2
        end
        @test maximum(values[3][1]) < 0.002
        @test values[3][2] < 0.002
    end

end
