module CUDAImplicitEMPairs
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
cu(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
cu(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(cu, p.x), map(cu, p.v), cu(p.weight), cu(p.id), cu(p.tag), p.q, p.m)
const snap = cuda_implicit_em_host_snapshot
mag(a) = maximum(abs, a) / eps()
function derivative(a, k, d)
    z = BigFloat.(a)
    shift = ntuple(i -> Int(i == d), ndims(a))
    return (circshift(z, map(-, shift)) .- circshift(z, shift)) .*
           (BigFloat(Array(k[d])[2]) / sqrt(BigFloat(3)))
end
function line(j, offset)
    # Starting (+3j,-3j,0), then the opposite. A full-turn negative
    # marker cancels the other midpoint currents, leaving Jraw=0.
    p = ParticleSet{1,Float64}(2; q = 1, m = 0x1p79)
    m = ParticleSet{1,Float64}(2; q = -1, m = 0x1p79)
    p.weight .= m.weight .= [3j, 2j]
    p.x[1] .= mod.([0, 2] .+ offset, 3)
    m.x[1] .= mod.([1, 2] .+ offset, 3)
    p.v[1] .= [1.0, 0.0]
    m.v[1] .= [-1.0, 3.0]
    st = cuda_implicit_empic((3,), (3.0,), [cu(p), cu(m)]; dt = 1, max_iterations = 2)
    return st
end

@testset "Gauss and continuity on one Fourier pair" begin
    @test_throws "constraint residual" init!(line(96, 0))
    for j in (1, 69)
        st = init!(line(j, 0))
        a = snap(st)
        rho = a.fields.rho
        @test rho == [3j, -3j, 0]
        d(x) = derivative(x, st.g.k, 1)
        @test mag(d(a.fields.E[1]) .- rho) <= 256
        if j == 69
            @test_throws "constraint residual" step!(st)
            @test isequal(snap(st), a)
            @test isequal(snap(step!(st; dt = 0)), a)
        else
            b = snap(step!(st))
            @test b.fields.rho == -rho
            @test all(iszero, b.fields.Jraw[1])
            @test mag(d(b.fields.E[1]) .+ rho) <= 256
            @test mag(d(b.fields.J[1]) .- 2 .* rho) <= 256
            @test isequal(snap(step!(st; dt = 0)), b)
        end
    end
end

@testset "Maxwell bounds with and without a neutral tracer" begin
    for tracers in (0, 1), power in (0, 24, 48, 64), amplitude in (256.0, 2048.0)
        n = (3, 3)
        L = (3.0, ldexp(3.0, power))
        E = ntuple(_ -> zeros(n), 3)
        E[3][1, 2] = amplitude
        p = ParticleSet{2,Float64}(tracers; q = 0, m = 1)
        build() = init!(
            cuda_implicit_empic(
                n,
                L,
                cu(p);
                E = map(cu, E),
                dt = 1,
                c = 0x1p-44,
                max_iterations = 2,
            ),
        )
        st = build()
        before = snap(st)
        @test before.fields.E == E
        if amplitude == 2048.0
            @test_throws ArgumentError step!(st)
            @test isequal(snap(st), before)
            continue
        end
        state = snap(step!(st))
        bx, by = state.fields.B
        mid = (BigFloat.(E[3]) .+ state.fields.E[3]) ./ 2
        fx = BigFloat.(bx) .+ derivative(mid, st.g.k, 2)
        fy = BigFloat.(by) .- derivative(mid, st.g.k, 1)
        div = derivative(bx, st.g.k, 1) .+ derivative(by, st.g.k, 2)
        @test max(maximum(abs, fx), maximum(abs, fy)) <= 64eps()
        @test maximum(abs, div) <= 256eps()
        @test isequal(state, snap(step!(st; dt = 0)))
        if tracers == 1 && power == 48
            mktempdir() do dir
                path = joinpath(dir, "state")
                save_checkpoint(path, st)
                other = build()
                @test load_checkpoint!(other, path) === other
                @test isequal(snap(other), state)
                @test isequal(snap(step!(st)), snap(step!(other)))
            end
        end
    end
end

end
