# Single-device counterpart of pencil_implicit_wave.jl. The transverse
# box widths and marker weight preserve unit density in each dimension.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)

const LIGHT = 2.0
const AMPLITUDE = 1 / 16
const K = 2π / 9
const W = sqrt(1 + (LIGHT * K)^2)
mode(x, t) = AMPLITUDE * cis(K * x - t)
resident(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
resident(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, p.x),
    map(resident, p.v),
    resident(p.weight),
    resident(p.id),
    resident(p.tag),
    p.q,
    p.m,
)
snapshot(st) = cuda_implicit_em_host_snapshot(st)

function wave(n::NTuple{D}, T, h; empty = false, variable_dt = false, n_sub = 1) where {D}
    dx = ntuple(d -> d == 1 ? one(T) : T(1 / 2), D)
    L = n .* dx
    species = [ParticleSet{D,T}(empty ? 0 : prod(n); q, m = 1) for q in (-1, 1)]
    E, B = ntuple(_ -> ntuple(_ -> zeros(T, n), 3), 2)
    if !empty
        for (p, I) in enumerate(CartesianIndices(n))
            field = mode(I[1] - 1, 0)
            b = im * K / W * field
            v = -im / W * field
            E[2][I], E[3][I] = real(field), imag(field)
            B[2][I], B[3][I] = real(b), imag(b)
            for (j, ps) in enumerate(species)
                ps.weight[p] = prod(dx)
                ps.id[p] = p + (j - 1) * prod(n)
                for d = 1:D
                    ps.x[d][p] = (I[d] - 1) * dx[d]
                end
            end
            species[1].v[2][p], species[1].v[3][p] = real(v), imag(v)
        end
    end
    return cuda_implicit_empic(
        n,
        L,
        map(resident, species);
        dt = T(h),
        variable_dt,
        n_sub,
        c = LIGHT,
        mobile = (true, false),
        E = map(resident, E),
        B = map(resident, B),
        nonlinear_atol = T === Float32 ? eps(T) / 8 : 64eps(T),
    )
end

function errors(s, t)
    e = b = u = 0.0
    f = s.fields
    for I in CartesianIndices(f.rho)
        field = mode(I[1] - 1, t)
        e = max(e, abs(complex(f.E[2][I], f.E[3][I]) - field) / AMPLITUDE)
        b = max(b, abs(complex(f.B[2][I], f.B[3][I]) - im * K / W * field) / (AMPLITUDE * K / W))
    end
    ps = s.species[1]
    for i in eachindex(ps.id)
        v = complex(ps.v[2][i], ps.v[3][i])
        u = max(u, abs(v + im / W * mode(Float64(ps.x[1][i]), t)) / (AMPLITUDE / W))
    end
    return e, b, u
end

# Evaluate energy from the represented states independently of the
# device work sums, including the longitudinal components.
function energy(s)
    f = s.fields
    squares(a) = sum(x -> Float64(x)^2, a)
    volume = Float64(prod(s.configuration.dx))
    ps = s.species[1]
    kinetic = sum(i -> Float64(ps.weight[i]) * sum(a -> Float64(a[i])^2, ps.v), eachindex(ps.id))
    return (kinetic + volume * (sum(squares, f.E) + LIGHT^2 * sum(squares, f.B))) / 2
end

function runwave(n, T, h)
    steps = Int(inv(h))
    st = init!(wave(n, T, h))
    start = snapshot(st)
    balance = zero(Rational{BigInt})
    iterations = 0
    for _ = 1:steps
        step!(st)
        report = st.latest
        balance += report.work[1] + report.work[5]
        iterations += report.iterations
    end
    finish = snapshot(st)
    continuum = errors(finish, W)
    cayley = errors(finish, 2steps * atan(W * h / 2))
    drift = abs(energy(finish) / energy(start) - 1)
    println((; n, T, h, steps, iterations, continuum, cayley, drift, transfer = Float64(balance)))
    flush(stdout)
    @test st.time == 1 && st.step == steps
    @test isequal(start.species[2], finish.species[2])
    @test maximum(cayley) <= (T === Float64 ? 2e-7 : 64eps(T))
    @test drift <= (T === Float64 ? 2e-8 : 32eps(T))
    @test abs((energy(finish) - energy(start)) - Float64(balance)) <= 1e-12 * energy(start)
    @test errors(finish, LIGHT * K)[1] > 0.1
    @test errors(finish, 1.0)[3] > 0.4
    @test errors(finish, W + π)[2] > 1.8
    return continuum
end

if abspath(PROGRAM_FILE) == @__FILE__
    @show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
    @testset "Coupled charged circular waves" begin
        @testset "$T $n" for T in (Float32, Float64), n in ((9,), (9, 9), (9, 9, 9))
            results = map(h -> runwave(n, T, h), (1 / 2, 1 / 4, 1 / 8))
            for (j, component) in enumerate((:electric, :magnetic, :velocity))
                e = map(x -> x[j], results)
                orders = log2.((e[1] / e[2], e[2] / e[3]))
                println((; n, T, component, orders))
                @test all(x -> 1.8 < x < 2.2, orders)
                @test e[end] < 0.01
            end
        end
    end
end
