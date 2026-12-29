# Follow the charged markers through every intermediate solve by an
# independent sequence of single calls. All spatial checks below operate
# on host snapshots of accepted states. The solver runs entirely on CUDA.
include("setup.jl")

module Turns
using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA

const n = (3, 5, 3)
const cells = CartesianIndices(n)
const axes3 = (1, 2, 3)
Q(x) = Rational{BigInt}(x)
snap(s) = cuda_implicit_em_host_snapshot(s)
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
device(p::ParticleSet{3,T}) where {T} = ParticleSet{3,T}(
    map(device, p.x),
    map(device, p.v),
    device(p.weight),
    device(p.id),
    device(p.tag),
    p.q,
    p.m,
)

function make(T, variable_dt, n_sub)
    a = ParticleSet{3,T}(2; q = -1, m = 256)
    b = ParticleSet{3,T}(2; q = 1, m = 1)
    for i = 1:2
        a.id[i], b.id[i] = i, i + 2
        a.weight[i] = b.weight[i] = 1 / 64
        for d = 1:3
            a.x[d][i] = i == 1 ? 1 / 16 : n[d] - 1 / 8
            b.x[d][i] = (2i + d) / 4
            speed = (12.25, 15.75, 20.125)[d] - (i - 1) / 8
            a.v[d][i] = (-1)^(i + d) * speed
        end
    end
    return init!(
        cuda_implicit_empic(
            n,
            T.(n),
            [device(a), device(b)];
            dt = T(n_sub / 2),
            n_sub,
            variable_dt,
            mobile = (true, false),
            c = 2,
        ),
    )
end

function derivative(a, d)
    map(cells) do I
        sum(1:n[d]) do j
            k = I[d] - j
            iszero(k) && return 0.0
            J = Base.setindex(Tuple(I), j, d)
            factor = pi * (-1)^abs(k) / (n[d] * sinpi(k / n[d]))
            factor * (a[J...] - a[I])
        end
    end
end
divergence(a) = sum(d -> derivative(a[d], d), axes3)
function rotation(a)
    ntuple(3) do d
        j, k = mod1(d + 1, 3), mod1(d + 2, 3)
        derivative(a[k], j) - derivative(a[j], k)
    end
end
triple(a) = map(v -> Float64.(v), a)
peak(a) = maximum(x -> maximum(abs, x), a)
position(s, j, i) = ntuple(d -> mod(Q(s.species[j].x[d][i]) + Q(s.offsets[j][d][i]), n[d]), 3)

function weights(x)
    map(cells) do I
        prod(axes3) do d
            r = abs(x[d] - (I[d] - 1))
            Float64(max(0, 1 - min(r, n[d] - r)))
        end
    end
end

function balances(state, h)
    old = state.opening
    p, p0 = first(state.species), first(old.species)
    T = eltype(p.weight)
    f, f0 = state.fields, old.fields
    E, B, J = triple(f.E), triple(f.B), triple(f.J)
    E0, B0 = triple(f0.E), triple(f0.B)
    em, bm = map((a, b) -> (a + b) / 2, E, E0), map((a, b) -> (a + b) / 2, B, B0)
    rho = Float64.(f.rho)
    gauss = maximum(abs, divergence(E) - rho)
    mag = maximum(abs, divergence(B))
    continuity = maximum(abs, rho - Float64.(f0.rho) + h * divergence(J))
    ampere = peak(map((e, e0, j, k) -> e - e0 + h * (j - 4k), E, E0, J, rotation(bm)))
    faraday = peak(map((b, b0, k) -> b - b0 + h * k, B, B0, rotation(em)))
    density = zeros(n)
    raw = ntuple(_ -> zeros(n), 3)
    force = 0.0
    for i = 1:2
        v = [Float64(c[i]) for c in p.v]
        v0 = [Float64(c[i]) for c in p0.v]
        u = T.((v + v0) / 2)
        x = position(old, 1, i)
        move = Q(h) .* Q.(Tuple(u))
        @test all(d -> abs(move[d]) > n[d] && sign(move[d]) == (-1)^(i + d), axes3)
        @test position(state, 1, i) == mod.(x .+ move, n)
        w = weights(mod.(x .+ move ./ 2, n))
        eg = [dot(w, a) for a in em]
        bg = [dot(w, a) for a in bm]
        force = max(force, maximum(abs, v - v0 + h / 256 * (eg + cross((v + v0) / 2, bg))))
        density .+= (weights(position(state, 2, i)) - weights(position(state, 1, i))) / 64
        for d = 1:3
            raw[d] .-= Float64(u[d]) / 64 * w
        end
    end
    charge = maximum(abs, density - rho)
    current = peak(map(-, raw, triple(f.Jraw)))
    @test maximum(abs, rho - Float64.(f0.rho)) > 1 / 4096
    @test peak(map(-, J, triple(f.Jraw))) > 1 / 4096
    @test max(gauss, mag, continuity) <= 256eps(T)
    @test max(ampere, faraday, force, charge, current) <= 64eps(T)
    return (gauss, mag, continuity, ampere, faraday, force, charge, current) ./ eps(T)
end

@testset "Charged turns and represented endpoint balances" begin
    for T in (Float32, Float64), variable in (false, true)
        st, single = make(T, variable, 3), make(T, variable, 1)
        peak_errors = ntuple(_ -> 0.0, 8)
        for dt in (T(3 / 2), variable ? T(9 / 8) : T(3 / 2))
            coupled = snap(step!(st; dt))
            for trial = 1:3
                current = snap(step!(single; dt = dt / 3))
                peak_errors = max.(peak_errors, balances(current, Float64(dt / 3)))
                if trial == 3
                    for k in (:species, :offsets, :fields, :opening, :latest, :time)
                        @test isequal(coupled[k], current[k])
                    end
                elseif trial == 2
                    @test isequal(coupled.opening.species, current.species)
                end
            end
        end
        println((; T, variable, peak_errors))
        flush(stdout)
    end
end
end
