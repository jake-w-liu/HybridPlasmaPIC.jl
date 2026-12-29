module CUDAHybridDerivativeTests

using Test, HybridPlasmaPIC
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA hardware is required")
CUDA.allowscalar(false)

const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)

function lattice(n::NTuple{D}, T; pulse = false, copies = 1, hyper = false) where {D}
    p = ParticleSet{D,T}(copies * prod(n))
    p.id .= eachindex(p.id)
    scale = pulse ? maxintfloat(T) / 2 : T(1.25)
    B = (ones(T, n), fill(scale, n), fill(T(0.75), n))
    for (i, I) in enumerate(CartesianIndices(n))
        # On an even last axis, the two parity classes have independent
        # constants. The pressure gradient and both curls must ignore them.
        v = iseven(n[D]) && iseven(I[D]) ? scale / 2 : scale
        pulse && I[1] == 1 && (v += one(T))
        B[2][i] = v
        for c = 1:copies
            index = (i - 1) * copies + c
            p.weight[index] = v / copies
            for d = 1:D
                p.x[d][index] = I[d] - 1
            end
        end
    end
    row = ParticleSet{D,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    model = HybridModel(IsothermalElectrons(one(T)); ηH = hyper ? T(1 / 512) : zero(T))
    st = cuda_hybrid_stepper(n, T.(n), model, row; B = map(device, B), dt = T(1 / 64))
    return init!(st)
end

# Fourier-series derivative of a unit impulse at x = 0 with unit
# spacing. Pair positive and negative frequencies, omitting Nyquist.
function derivative(n)
    return setprecision(160) do
        k = 1:((n-1)÷2)
        Float64[-4 * big(π) * sum(j -> j * sinpi(2big(j) * big(x) / n), k) / n^2 for x = 0:n-1]
    end
end

function exercise(n, T)
    steady = lattice(n, T)
    initial = cuda_hybrid_host_snapshot(steady)
    @test initial.configuration.fourier === :derivative_null_v1
    # An older record uses uncentered FFT inputs. Neither a forged
    # policy nor a bad force under that policy may switch the solver.
    mktempdir() do dir
        path = joinpath(dir, "policy")
        configured = initial.configuration
        for configuration in (
            (; configured..., fourier = :unknown),
            Base.structdiff(configured, (; fourier = nothing)),
        )
            record = deepcopy((; initial..., configuration))
            haskey(configuration, :fourier) || (record.fields.J[3][end] = one(T))
            serialize(path, record)
            @test_throws ArgumentError load_checkpoint!(steady, path)
            @test isequal(cuda_hybrid_host_snapshot(steady), initial)
        end
    end
    for h in T[0, 1/64, 1/128]
        step!(steady; dt = h)
        s = cuda_hybrid_host_snapshot(steady)
        f = s.fields
        @test all(a -> all(iszero, a), (f.gradp..., f.J..., f.E..., f.ui...))
        @test f.B == initial.fields.B && f.n == initial.fields.n
        @test s.species == initial.species
    end
    expected = derivative(first(n))
    @test maximum(abs, expected) > 0.9
    wave = lattice(n, T; pulse = true)
    state = cuda_hybrid_host_snapshot(wave)
    f = state.fields
    reference = [expected[I[1]] for I in CartesianIndices(n)]
    for a in (f.gradp[1], f.J[3])
        @test maximum(abs, a .- reference) <= 64eps(T)
    end
    @test all(a -> maximum(abs, a) <= 64eps(T), (Base.tail(f.gradp)..., f.J[1], f.J[2]))
    @test maximum(abs, f.E[1] .+ reference .* (1 .+ 1 ./ f.n)) <= 128eps(T)
    @test maximum(abs, f.E[2] .- reference ./ f.n) <= 128eps(T) / minimum(f.n)
    @test cuda_hybrid_host_diagnostics(wave).divergence_max == 0
    if length(n) > 1
        # Only the detached host copy is changed. A true longitudinal
        # variation at the same scale must survive diagnostic centering.
        copyto!(f.B[1], f.B[2])
        report = K._ch_snapshot_diagnostics(state)
        @test abs(report.divergence_max - maximum(abs, expected)) <= 64eps(T)
        @test f.B[1] == f.B[2]
    end
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, steady)
        archive_run(arc, steady; rng_seed = 0)
        before = cuda_hybrid_host_snapshot(steady)
        bad = deepcopy(before)
        bad.fields.J[3][end] = one(T)
        broken = joinpath(dir, "corrupt")
        serialize(broken, bad)
        next = cuda_hybrid_host_snapshot(step!(steady))
        target = lattice(n, T; copies = 2)
        for (load!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            original = cuda_hybrid_host_snapshot(target)
            @test_throws ArgumentError load_checkpoint!(target, broken)
            @test isequal(cuda_hybrid_host_snapshot(target), original)
            @test load!(target, file) === target
            @test isequal(cuda_hybrid_host_snapshot(target), before)
            @test isequal(cuda_hybrid_host_snapshot(step!(target)), next)
        end
    end
end

@testset "Hybrid derivative on a large background $n $T" for (n, T) in (
    ((53,), Float64),
    ((53, 7), Float32),
    ((53, 3, 2), Float64),
)
    exercise(n, T)
end

@testset "Component-wise derivative nullspaces $T" for T in (Float32, Float64)
    n = (11, 13, 2)
    st = lattice(n, T; hyper = true)
    scaled = maxintfloat(T) / 2
    # An axial component may vary arbitrarily along its own axis without
    # contributing to a curl. A divergence has the complementary property.
    for op in (Val(:first), Val(:divergence))
        field = ntuple(3) do j
            d = op === Val(:first) ? j : mod1(j + 1, 3)
            T[scaled / (iseven(I[d]) ? 2 : 1) for I in CartesianIndices(n)]
        end
        out = op === Val(:first) ? st.work.J : (first(st.work.J),)
        K._ch_scope(st) do
            K._cx_spectral!(st, out, map(device, field), op)
        end
        @test all(a -> all(iszero, Array(a)), out)
    end
    # The full Laplacian retains Nyquist even on a two-cell axis.
    parity = T[iseven(I[3]) ? 1 : -1 for I in CartesianIndices(n)]
    K._ch_scope(st) do
        inputs = map(device, (scaled .+ parity, scaled .- parity, fill(scaled, n)))
        K._cx_spectral!(st, st.work.lap, inputs, Val(:laplacian))
    end
    a, b, c = map(Array, st.work.lap)
    @test maximum(abs, a .+ π^2 .* parity) <= 256eps(T)
    @test maximum(abs, b .- π^2 .* parity) <= 256eps(T)
    @test all(iszero, c)
end

end
