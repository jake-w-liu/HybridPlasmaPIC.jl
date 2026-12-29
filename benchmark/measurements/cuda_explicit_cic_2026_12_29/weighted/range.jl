module Range
include("common.jl")
function configuration(T, n::NTuple{D}, charge_sum, phase, proper) where {D}
    Q = T === Float32 ? T(2)^(-90) : 0x1p-550
    x =
        T === Float32 ? T(2)^(phase === :control ? -28 : -80) :
        2.0^(phase === :control ? -460 : -540)
    probe = ParticleSet{D,T}(1; q = one(T), m = Q)
    probe.weight[1] = phase === :control ? 0 : T === Float32 ? T(2)^(-12) : 0x1p-250
    probe.x[1][1], probe.v[1][1] = phase === :late ? (zero(T), x) : (x, zero(T))
    probe.id[1] = 1
    partner = deepcopy(probe)
    partner.q = -one(T)
    partner.id[1] = 2
    spike = ParticleSet{D,T}(prod(n) ÷ 4)
    spike.weight .= Q
    for (i, I) in enumerate(CartesianIndices(Base.tail(n)))
        spike.id[i] = 2 + i
        for d = 2:D
            spike.x[d][i] = I[d-1] - 1
        end
    end
    rows = map(to_gpu, [probe, partner, spike])
    opts = proper ? (; relativistic_c = one(T)) : (;)
    s = init!(cuda_electrostatic_stepper(n, T.(n), rows; dt = one(T), charge_sum, opts...))
    r = cuda_electrostatic_host_snapshot(s)
    a = hasproperty(r.fields, :Ex) ? r.fields.Ex : r.fields.E[1]
    @test iszero(a[1])
    @test a[2] ≈ Q / π rtol = 4eps(T)
    before = cuda_electrostatic_host_snapshot(s)
    stream, ctx = CUDA.stream(), CUDA.context()
    if phase === :control
        @test x * a[2] >= floatmin(T)
        @test step!(s) === s
        after = cuda_electrostatic_host_snapshot(s)
        for i in (1, 2)
            factor = i == 1 ? 1.0 : -1.0
            vh = factor * x / (2π)
            y = x + vh
            v = vh + factor * y / (2π)
            @test after.species[i].x[1][1] ≈ y rtol = 8eps(T)
            @test after.species[i].v[1][1] ≈ v rtol = 8eps(T)
        end
        @test after.fields.rho == before.fields.rho
        @test after.step == 1
    else
        @test iszero(x * a[2]) && x / (2π) > floatmin(T)
        @test_throws ArgumentError step!(s)
        @test isequal(before, cuda_electrostatic_host_snapshot(s))
        @test step!(s; dt = zero(T)) === s
    end
    @test (CUDA.stream(), CUDA.context()) == (stream, ctx)
end
@testset "Opening and closing loss checks and normal controls" begin
    @testset "$T $D $policy $proper" for T in (Float32, Float64),
        D = 1:3,
        (policy, proper) in ((nothing, false), (:signed_bins, false), (:signed_bins, true))

        for phase in (:early, :late, :control)
            configuration(T, ntuple(d -> d == 1 ? 4 : 2, D), policy, phase, proper)
        end
    end
end
end
