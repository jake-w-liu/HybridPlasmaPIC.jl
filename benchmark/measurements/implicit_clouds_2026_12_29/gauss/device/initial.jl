# One physical NVIDIA card, outside MPI. The periodic oscillation has omega=1,
# E = -sin(theta)/8 and v = -cos(theta)/8. The unwrapped displacement equals E.
using HybridPlasmaPIC, Test, LinearAlgebra
import CUDA, MPI
@assert !MPI.Initialized() && !haskey(ENV, "PMI_RANK")
@assert startswith(pathof(HybridPlasmaPIC), pwd()) && VERSION == v"1.13.5"
@show VERSION pathof(HybridPlasmaPIC) Base.pkgversion(CUDA) CUDA.name(CUDA.device())
CUDA.functional() && CUDA.cuFFT.functional() ||
    error("A working CUDA device with cuFFT is required")
CUDA.allowscalar(false)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function resident(p::ParticleSet{D,T}) where {D,T}
    return ParticleSet{D,T}(
        map(dev, p.x),
        map(dev, p.v),
        dev(p.weight),
        dev(p.id),
        dev(p.tag),
        p.q,
        p.m,
    )
end
println((;
    VERSION,
    source = pathof(HybridPlasmaPIC),
    cuda = pkgversion(CUDA),
    device = CUDA.name(CUDA.device()),
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
))
function run(T)
    n = (7, 11, 3)
    L = T.(n)
    h = T(1 / 4)
    for magnetic in (false, true)
        p = ParticleSet{3,T}(0; q = -1, m = 1)

        level = T(T === Float32 ? 4608 : 2304) / (magnetic ? 4 : 1)
        seed = ntuple(d -> dev(fill(d == 3 ? level : zero(T), n)), 3)
        CUDA.synchronize()
        st = cuda_implicit_empic(
            n,
            L,
            resident(p);
            dt = h,
            c = 2,
            nonlinear_atol = 128eps(T),
            E = magnetic ? nothing : seed,
            B = magnetic ? seed : nothing,
        )
        init!(st)
        before = cuda_implicit_em_host_snapshot(st)
        step!(st)
        after = cuda_implicit_em_host_snapshot(st)
        @test before.fields == after.fields
        @test iszero(after.latest.ampere)
        @test iszero(after.latest.faraday)
    end
    p = ParticleSet{3,T}(prod(n); q = -1, m = 1)
    for (i, I) in enumerate(CartesianIndices(n))
        for d = 1:3
            p.x[d][i] = I[d] - 1
        end
        p.weight[i] = 1
        p.v[2][i] = T(-1 / 8)
        p.id[i] = i
    end
    function build(rows)
        return cuda_implicit_empic(
            n,
            L,
            resident(rows);
            dt = T(1 / 8),
            variable_dt = true,
            c = 2,
            shape = CIC(),
            background_charge = 1,
        )
    end
    st = build(p)
    init!(st)
    theta = 0.0
    for dt in (1 / 8, 3 / 16, 1 / 16)
        step!(st; dt)
        theta += 2atan(dt / 2)
        d = cuda_implicit_em_host_snapshot(st)
        displacement = -sin(theta) / 8
        v = -cos(theta) / 8
        @test maximum(abs, d.fields.E[2] .- displacement) <= 256eps(T)
        @test maximum(abs, only(d.species).v[2] .- v) <= 256eps(T)
        x = Float64.(only(d.species).x[2]) .+ only(d.offsets)[2]
        position_error = @. mod(x - p.x[2] - displacement + L[2] / 2, L[2]) - L[2] / 2
        @test maximum(abs, position_error) <= 256eps(T)
        @test maximum(abs, d.fields.J[2] .- d.fields.Jraw[2]) <= 256eps(T)
        @test max(d.latest.gauss, d.latest.continuity, d.latest.magnetic_divergence) <= 256eps(T)
    end
    mktempdir() do dir
        checkpoint = joinpath(dir, "s.chk")
        archive = joinpath(dir, "s.run")
        save_checkpoint(checkpoint, st)
        archive_run(archive, st; rng_seed = 7)
        step!(st; dt = 1 / 16)
        expected = cuda_implicit_em_host_snapshot(st)
        for (file, load) in ((checkpoint, load_checkpoint!), (archive, load_archive!))
            next = build(ParticleSet{3,T}(0; q = -1, m = 1))
            load(next, file)
            step!(next; dt = 1 / 16)
            @test isequal(expected, cuda_implicit_em_host_snapshot(next))
        end
    end
end
@testset "Physical CUDA uniform controls and negative seam" for T in (Float32, Float64)
    run(T)
end

using Serialization: serialize
function pulse_search(T, axis)
    n = (7, 11, 3)
    make() = cuda_implicit_empic(
        n,
        T.(n),
        resident(ParticleSet{3,T}(0; q = -1, m = 1));
        dt = 1 / 4,
        c = 2,
    )
    st = init!(make())
    cached = cuda_implicit_em_host_snapshot(st)
    tol = 256eps(T)
    seen = 0
    for level in T.(64:127), k in (-5, 5)
        value = nextfloat(level, k)
        expected =
            abs(BigFloat(value) - BigFloat(level)) * big(pi) / (n[axis] * sinpi(1 / big(n[axis])))
        expected > 1.1tol || continue
        seen += 1
        data = cached.fields.E[axis]
        fill!(data, level)
        fill!(selectdim(data, axis, 1), value)
        copyto!(st.fields.E[axis], data)
        CUDA.synchronize()
        admitted = true
        try
            step!(st; dt = 0)
        catch e
            e isa ArgumentError && occursin("constraint residual", sprint(showerror, e)) ||
                rethrow()
            admitted = false
        end
        admitted || continue
        mktempdir() do dir
            path = joinpath(dir, "tampered.chk")
            serialize(path, cached)
            prior = init!(make())
            load_checkpoint!(prior, path)
            restored = cuda_implicit_em_host_snapshot(prior)
            println((;
                T,
                axis,
                level,
                k,
                tol,
                expected = Float64(expected),
                ratio = Float64(expected / tol),
                admitted,
                restored = restored.fields.E[axis] == data,
                seen,
            ))
        end
        flush(stdout)
        return false
    end
    println((; T, axis, seen, admitted = false))
    flush(stdout)
    return true
end
for T in (Float32, Float64), axis = 1:2
    @test pulse_search(T, axis)
end
