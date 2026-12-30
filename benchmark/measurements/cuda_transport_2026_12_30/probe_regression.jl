# Proposed standalone probes. Require Julia 1.13+ and CUDA.
using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
@assert VERSION >= v"1.13"
CUDA.functional() && CUDA.cuFFT.functional() || error("Require CUDA and cuFFT")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const snap = cuda_hybrid_host_snapshot
device(x::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(x)
device(p::ParticleSet{1,T}) where {T} = ParticleSet{1,T}(
    map(device, p.x),
    map(device, p.v),
    device(p.weight),
    device(p.id),
    device(p.tag),
    p.q,
    p.m,
)
function fixture(T, shape, mixed, wave, guide, drift)
    S = T[0, 1, 0, -1] .* T(wave)
    C = T[1, 0, -1, 0]
    function row(weight, speed)
        p = ParticleSet{1,T}(4; q = 1, m = 1)
        p.x[1] .= 0:3
        fill!(p.weight, T(weight))
        p.v[3] .= T(speed) .* C
        return device(p)
    end
    ions = mixed ? [row(0.5, drift), row(0.5, -drift)] : [row(1, 0)]
    B = map(device, (fill(T(guide), 4), S, iszero(guide) ? zeros(T, 4) : copy(S)))
    return init!(
        cuda_hybrid_stepper(
            (4,),
            (T(4),),
            HybridModel(IsothermalElectrons(zero(T)); η = 1),
            ions;
            dt = T(0.5),
            B,
            shape,
            species_drag = mixed ? :charge_weighted : nothing,
        ),
    )
end
function probe_accumulation!(p, low)
    i = Int(CUDA.threadIdx().x)
    sign = i == 1 ? 1.0 : -1.0
    rates = (sign, sign * 0x1p-54, sign * (-0.5 + 0x1p-54), 0.0)
    op = HybridPlasmaPIC._RK4Affine{Float64}(0.75, 0.125, 6, true)
    a, b = 1.5, 0.0
    for _ = 1:8
        a, b, ok = K._cx_pressure_sum(a, b, rates, op)
        ok || (a = NaN)
    end
    @inbounds p[i], low[i] = a, b
    return nothing
end
@testset "CUDA Cartesian and specialized D1 numerical controls" begin
    @testset "Small species friction beneath a common current $T $shape $wave" for T in (
            Float32,
            Float64,
        ),
        shape in (NGP(), CIC()),
        wave in (false, true)

        d = T === Float32 ? T(2.0^-26) : T(2.0^-55)
        st = fixture(T, shape, true, wave, 0, d)
        first = snap(st)
        @test all(isone, first.fields.n)
        @test all(iszero, first.fields.ui[3])
        @test all(iszero, first.friction.field[3])
        @test first.fields.J[3][1] == (wave ? T(pi / 2) : zero(T))
        @test all(x -> all(isone, x), first.friction.parts)
        @test first.friction.slips[1][3][1] == d
        @test first.friction.slips[2][3][1] == -d
        settled = snap(step!(st))
        for (i, v) in enumerate((d, -d))
            target = (1 - T(0.5) / 2) * v
            @test settled.species[i].v[3][1] == target
            @test settled.species[i].v[3][3] == -target
        end
    end

    @testset "Weak transverse Hall kick in a one-ion resistive run $shape" for shape in
                                                                               (NGP(), CIC())
        T = Float64
        d = 2.0^-55
        st = fixture(T, shape, false, true, d, 0.0)
        s = snap(st)
        @test s.fields.J[2][1] == -pi / 2
        @test s.fields.J[3][1] == pi / 2
        for c = 2:3
            @test s.fields.E[c][1] == s.fields.J[c][1]
        end
        v = only(snap(step!(st)).species).v
        for c = 2:3
            @test v[c][1] == (pi / 2) * d / 4
        end
    end

    @testset "A direct-force record requires its original arithmetic tags $T" for T in
                                                                                  (Float32, Float64)
        st = fixture(T, NGP(), false, false, 0, 0)
        legal = snap(st)
        @test legal.configuration.recoil === :direct_ideal
        @test legal.configuration.ngp === :physical_midpoint
        @test legal.configuration.fourier === :derivative_null_v1
        mktempdir() do dir
            path = joinpath(dir, "checkpoint")
            for discard in ((; ngp = nothing), (; fourier = nothing))
                configuration = Base.structdiff(legal.configuration, discard)
                bad = (; legal..., configuration)
                serialize(path, bad)
                @test_throws ArgumentError load_checkpoint!(st, path)
                @test isequal(snap(st), legal)
                init!(st)
            end
        end
    end

    @testset "Nonzero cancellation in a pressure increment" begin
        p, low = device(zeros(2)), device(zeros(2))
        CUDA.@cuda fastmath = false threads = 2 probe_accumulation!(p, low)
        @test Array(p) == [nextfloat(1.5), prevfloat(1.5)]
        @test all(iszero, Array(low))
    end

end
