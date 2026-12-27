# Run this unchanged on parent and candidate in separate Julia processes.
using HybridPlasmaPIC, Random, Statistics, LinearAlgebra, Test
const H = HybridPlasmaPIC
H.FFTW.set_num_threads(1)
BLAS.set_num_threads(1)
@assert Threads.nthreads() == 1

function sample!(f)
    for k = 1:3
        f()
    end
    GC.gc()
    bytes = @allocated f()
    trials = map(1:7) do _
        t = @elapsed for _ = 1:5
            f()
        end
        t * 2e5
    end
    return (; bytes, us = median(trials), trials)
end

function measure(::Type{T}, dims::NTuple{D,Int}, mode) where {T,D}
    g = FourierGrid(dims, T.(dims))
    count = 32768
    rng = Xoshiro(918)
    populations = map((-1, 1)) do q
        p = ParticleSet{D,T}(count; q, m = 1)
        p.weight .= T(prod(dims) / count)
        for d = 1:D
            p.x[d] .= T(dims[d]) .* rand(rng, T, count)
        end
        return p
    end
    neg, pos = populations
    if mode === :cold
        foreach(copyto!, pos.x, neg.x)
    elseif mode === :extreme
        large = ldexp(one(T), precision(T) + 9)
        pos.weight[1] = neg.weight[1] = large
        for d = 1:D
            pos.x[d][1] = neg.x[d][1] = 0
        end
    end
    rho = zeros(T, dims)
    density = similar(rho)
    run!() = H._charge_density_sum!(rho, density, populations, g, CIC())
    result = sample!(run!)
    println((; T, D, count, mode, result..., occupied = first(rho), norm = norm(rho)))
    flush(stdout)
    @test all(isfinite, rho)
    if mode === :cold
        @test iszero(rho)
    elseif mode === :extreme
        # At the first node, the unit-volume grid gives one product of
        # linear shape values per marker. The two large terms cancel.
        Q = Rational{BigInt}
        exact = sum(populations) do p
            sum(2:count) do i
                width = ntuple(d -> min(p.x[d][i], dims[d] - p.x[d][i]), D)
                if any(>=(1), width)
                    zero(Q)
                else
                    Q(p.q) * Q(p.weight[i]) * prod(x -> Q(one(T) - x), width)
                end
            end
        end
        println((; T, D, reference = T(exact), observed = first(rho)))
        @test first(rho) == T(exact)
    end
end

function field(::Type{T}, implicit) where {T}
    g = FourierGrid((3,), (T(3),))
    e = ParticleSet{1,T}(3; q = -1, m = 1)
    i = ParticleSet{1,T}(3; q = 1, m = 1)
    probe = ParticleSet{1,T}(1; q = 1, m = 1)
    e.id .= 1:3
    i.id .= 4:6
    probe.id .= 7
    e.weight .= T[ldexp(one(T), precision(T)), 1, 1]
    i.weight .= reverse(e.weight)
    probe.weight .= 0
    ps = [e, i, probe]
    for p in ps, a in (p.x..., p.v...)
        fill!(a, zero(T))
    end
    probe.x[1][1] = one(T)
    mobile = [false, false, true]
    st = if implicit
        init!(ImplicitEMPICStepper(g, CIC(), ps; c = 1, mobile), ps)
    else
        init_empic!(EMPIC(g, ps; c = 1, mobile), ps)
    end
    a = implicit ? st.fields : st
    h = T(1 / 32)
    implicit ? step!(st, ps, h) : step_empic!(st, ps, h)
    force = only(probe.v[1])
    println((; T, implicit, charge = a.rho_np1, electric = a.E[1], probe_vx = force))
    @test all(iszero, a.E)
    @test iszero(a.rho_np1)
    @test iszero(force)
end

println((; VERSION, cpu = Sys.CPU_NAME))
@testset "Signed charge in a cold or warm plasma" begin
    for T in (Float32, Float64),
        dims in ((128,), (16, 16), (8, 8, 8)),
        mode in (:warm, :cold, :extreme)

        measure(T, dims, mode)
    end
    for T in (Float32, Float64), implicit in (false, true)
        field(T, implicit)
    end
end
