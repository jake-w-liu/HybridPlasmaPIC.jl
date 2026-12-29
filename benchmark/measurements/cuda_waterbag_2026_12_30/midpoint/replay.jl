using HybridPlasmaPIC, Test, LinearAlgebra
using Serialization
import CUDA
@assert CUDA.functional() && CUDA.cuFFT.functional() && VERSION >= v"1.13"
CUDA.allowscalar(false)
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
@show VERSION pkgversion(CUDA) pathof(HybridPlasmaPIC) CUDA.name(CUDA.device())
cu(x::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(x)
cu(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(cu, p.x), map(cu, p.v), cu(p.weight), cu(p.id), cu(p.tag), p.q, p.m)
function construct(T, model)
    h = nextfloat(one(T))
    x = T(2.5) + 2eps(T)
    @assert x / h == T(2.5) && 2Rational{BigInt}(x) < 5Rational{BigInt}(h)
    n, L = (8,), (8h,)
    if model in (:hybrid, :camcl)
        p = ParticleSet{1,T}(9; q = 1, m = 1)
        p.x[1] .= [T.(0:7) .* h; x]
        p.weight .= h
        p.id .= 1:9
        B = map(cu, (ones(T, n), zeros(T, n), zeros(T, n)))
        m = HybridModel(IsothermalElectrons(zero(T)))
        if model == :hybrid
            st = cuda_hybrid_stepper(n, L, m, cu(p); B, dt = T(1 / 16), shape = NGP())
            return init!(st),
            cuda_hybrid_host_snapshot,
            init!,
            step!,
            s -> s.fields.n .- 1,
            identity
        end
        st = cuda_camcl_stepper(
            n,
            L,
            m,
            [cu(p)];
            B,
            dt = T(1 / 16),
            NB = 2,
            shape = NGP(),
            cartesian = true,
        )
        return init_camcl!(st),
        cuda_camcl_host_snapshot,
        init_camcl!,
        step_camcl!,
        s -> s.core.fields.n .- 1,
        s -> s.core
    end
    p = ParticleSet{1,T}(1; q = 1, m = 1)
    p.x[1][1] = x
    p.weight[1] = h
    p.id[1] = 1
    st = cuda_electrostatic_stepper(
        n,
        L,
        [cu(p)];
        dt = T(1 / 16),
        shape = NGP(),
        charge_sum = model == :classical ? nothing : :signed_bins,
        relativistic_c = model == :proper ? 2 : nothing,
    )
    return init!(st), cuda_electrostatic_host_snapshot, init!, step!, s -> s.fields.rho, identity
end
mode, path = ARGS
@assert mode in ("write", "read")
mkpath(path)
@testset "NGP prior openings, both formats and continuations" begin
    for T in (Float32, Float64), model in (:classical, :signed, :proper, :hybrid, :camcl)
        st, snap, start, advance, excess, core = construct(T, model)
        prior = T[0, 0, 0, 1, 0, 0, 0, 0]
        current = circshift(prior, -1)
        head = snap(st)
        @test excess(head) == (mode == "write" ? prior : current)
        p = joinpath(path, string(T, "-", model))
        if mode == "write"
            for i = 0:1
                save_checkpoint(p * "$i.raw", st)
                archive_run(p * "$i.arc", st; rng_seed = 260)
                @test excess(snap(st)) == prior
                advance(st)
            end
            serialize(p * "2.expected", snap(st))
        else
            @test core(head).configuration.ngp === :physical_midpoint
            for i = 0:1, (reader, ext) in ((load_checkpoint!, "raw"), (load_archive!, "arc"))
                @test reader(st, p * "$i.$ext") === st
                old = deserialize(p * "$i.raw")
                @test isequal(snap(st), old)
                mktempdir() do dir
                    save_checkpoint(joinpath(dir, "republish"), st)
                    @test isequal(deserialize(joinpath(dir, "republish")), old)
                end
                advance(st)
                @test isequal(snap(st), deserialize(p * (i == 0 ? "1.raw" : "2.expected")))
            end
            if model != :camcl
                start(st)
                @test core(snap(st)).configuration.ngp === :physical_midpoint
                @test excess(snap(st)) == current
            end
        end
        println((; T, model, mode))
        flush(stdout)
    end
end
