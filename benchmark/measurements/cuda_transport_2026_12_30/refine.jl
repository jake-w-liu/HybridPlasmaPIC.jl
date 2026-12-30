# Held-out phase and particle controls. Mesh and sampling refine independently.
using HybridPlasmaPIC, Random, Test, LinearAlgebra
import CUDA, MPI
BLAS.set_num_threads(1)
@assert VERSION >= v"1.13" && Threads.nthreads() == 1 && !MPI.Initialized()
CUDA.functional() && CUDA.cuFFT.functional() || error("An NVIDIA GPU and cuFFT are required")
CUDA.allowscalar(false)
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
@show VERSION pathof(HybridPlasmaPIC) pkgversion(CUDA) CUDA.name(CUDA.device())
const A = 1 / 16
const P0 = 1 / 64
const K = pi / 4
const ETA = 1 / 4
const GAMMA = 3 / 2
const SIGMA = (im - ETA) * K^2
const STOP = 1 / 4
const PRIMARY = 26701:26712
const HELD = 26713:26716
const COUNTS = (8, 32, 128, 512)
dev(v::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(v)
rms(v) = sqrt(sum(abs2, v) / length(v))
function solve(T, shape, n, count, h, sign, seed)
    dx = 8 / n
    λ = (SIGMA + sign * sqrt(SIGMA^2 - 4K^2)) / 2
    u0 = im * K * A / λ
    p = ParticleSet{1,T}(n * count; q = 1, m = 1)
    rng = Xoshiro(seed)
    for i = 0:n-1, j = 1:count
        a = iszero(seed) ? (j - (shape isa CIC ? 0.5 : 1)) / count : rand(rng)
        r = i * count + j
        x = min(prevfloat(T(8)), T(dx * (i + a)))
        p.x[1][r] = x
        v = u0 * cis(K * Float64(x))
        p.v[2][r], p.v[3][r] = real(v), imag(v)
        p.weight[r] = T(dx / count)
    end
    row = ParticleSet{1,T}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
    mode = cispi.(2 .* (0:n-1) ./ n)
    B = map(dev, (ones(T, n), T.(A .* real.(mode)), T.(A .* imag.(mode))))
    model = HybridModel(TransportElectrons(T(GAMMA)); η = ETA)
    st = init!(
        cuda_hybrid_stepper(
            (n,),
            (T(8),),
            model,
            row;
            shape,
            dt = T(h),
            NB = 2,
            B,
            pe = dev(fill(T(P0), n)),
        ),
    )
    opening = cuda_hybrid_host_snapshot(st)
    for _ = 1:Int(STOP / h)
        step!(st)
    end
    s = cuda_hybrid_host_snapshot(st)
    @test s.time == STOP && s.velocity_offset == -h / 2
    @test maximum(abs, s.fields.B[1] .- 1) <= 16eps(T)
    @test abs(sum(Float64, s.fields.n) * dx - 8) < (T === Float64 ? 1e-12 : 8eps(T))
    @test all(>=(0), s.fields.pe)
    v = only(s.species).v
    ions = complex.(Float64.(v[2]), Float64.(v[3])) ./ u0
    u = complex.(Float64.(s.fields.ui[2]), Float64.(s.fields.ui[3])) ./ u0
    b = complex.(Float64.(s.fields.B[2]), Float64.(s.fields.B[3])) ./ A
    pchange = -(GAMMA - 1) * (A^2 + abs2(u0)) / 2 * expm1(2real(λ) * STOP)
    heat = (Float64.(s.fields.pe) .- P0) ./ pchange
    err_b = rms(b .- exp(λ * STOP) .* mode)
    err_v = rms(ions .- exp(λ * (STOP - h / 2)) .* cis.(K .* Float64.(p.x[1])))
    err_p = rms(heat .- 1)
    resolved_heat =
        haskey(s, :pressure_error) ?
        ((Float64.(s.fields.pe) .- P0) .+ s.pressure_error) ./ pchange : heat
    if haskey(s, :pressure_error)
        @test T.(s.fields.pe .+ s.pressure_error) == s.fields.pe
    end
    err_integrated = rms(resolved_heat .- 1)
    noise = rms(Float64.(opening.fields.n) .- 1)
    return (; b, u, heat, err_b, err_v, err_p, err_integrated, noise)
end

function mesh(T, shape, sign)
    trials = map((8, 16, 32)) do n
        r = solve(T, shape, n, 1, 1 / 512, sign, 0)
        println((; T, shape, sign, n, r.err_b, r.err_v, r.err_p, r.noise))
        @test r.noise <= 2eps(T)
        r
    end
    for key in (:err_b, :err_v, :err_p)
        values = map(x -> getproperty(x, key), trials)
        orders = log2.((values[1] / values[2], values[2] / values[3]))
        println((; T, shape, sign, key, orders))
        @test all(p -> 1.8 < p < 2.2, orders)
        @test last(values) < 0.01
    end
    flush(stdout)
end
# For a translated uniform lattice the scatter and gather of a helical
# mode both have real gain g. The force also contains the unsmoothed
# gyro term -i v. Use the exact semidiscrete system to separate mesh
# effects from time integration and pressure accumulation.
function lattice(shape, sign, n)
    c = cospi(2 / n)
    g = shape isa CIC ? cospi(1 / n) : shape isa TSC ? (3 + c) / 4 : (2 + c) / 3
    λ = (SIGMA + sign * sqrt(SIGMA^2 - 4K^2)) / 2
    u = im * K * A / λ
    matrix = [SIGMA im*K*g; im*K*g im*(g^2-1)]
    initial = A^2 + abs2(u)
    b1, v1 = exp(STOP * matrix) * [A, u]
    exact = -initial * expm1(2real(λ) * STOP)
    return abs((initial - abs2(b1) - abs2(v1)) / exact - 1)
end

function resolved(T, shape, sign)
    trials = map((8, 16, 32, 64)) do n
        r = solve(T, shape, n, 1, 1 / 512, sign, 0)
        limit = lattice(shape, sign, n)
        println((; T, shape, sign, n, r.err_b, r.err_v, r.err_p, r.err_integrated, limit))
        @test abs(r.err_integrated - limit) < (T === Float32 ? 3e-6 : 6e-7)
        @test r.err_p < 0.01
        @test r.noise <= 2eps(T)
        r
    end
    for key in (:err_b, :err_v, :err_integrated)
        e = map(r -> getproperty(r, key), trials)
        orders = ntuple(i -> log2(e[i] / e[i+1]), 3)
        println((; T, shape, sign, key, orders))
        @test all(p -> 1.8 < p < 2.2, orders[2:3])
        @test e[4] < 0.002
    end
    flush(stdout)
end

function sampling(T)
    reference = solve(T, CIC(), 16, 2048, 1 / 64, -1, 0)
    values = map(COUNTS) do count
        trials = map(first(PRIMARY):last(HELD)) do seed
            r = solve(T, CIC(), 16, count, 1 / 64, -1, seed)
            row = (
                density = r.noise,
                field = rms(r.b - reference.b),
                velocity = rms(r.u - reference.u),
                heat = rms(r.heat - reference.heat),
            )
            println((; T, count, seed, row...))
            row
        end
        flush(stdout)
        trials
    end
    for key in (:density, :field, :velocity, :heat), seeds in (PRIMARY, HELD)
        errors = map(values) do trials
            rms([getproperty(trials[i-26700], key) for i in seeds])
        end
        order = log(first(errors) / last(errors)) / log(last(COUNTS) / first(COUNTS))
        println((; T, key, seeds, errors, order))
        @test all(diff(collect(errors)) .< 0)
        if seeds == PRIMARY
            @test 0.35 < order < 0.65
        else
            @test 0.25 < order < 0.75
        end
        if key === :density
            @test all(x -> 0.65 < x < 1.35, errors .* sqrt.(6 .* COUNTS))
        end
    end
end
@testset "Resistive helical refinement" begin
    if only(ARGS) == "mesh"
        @testset "mesh $T $shape $sign" for T in (Float64, Float32),
            shape in (CIC(), TSC(), PCS()),
            sign in (-1, 1)

            mesh(T, shape, sign)
        end
    elseif only(ARGS) == "resolved"
        @testset "resolved $T $shape $sign" for T in (Float32, Float64),
            shape in (CIC(), TSC(), PCS()),
            sign in (-1, 1)

            resolved(T, shape, sign)
        end
    elseif only(ARGS) == "noise"
        @testset "sampling $T" for T in (Float64, Float32)
            sampling(T)
        end
    else
        error("expected mesh, resolved or noise")
    end
end
