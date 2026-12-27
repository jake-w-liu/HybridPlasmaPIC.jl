module ChargeProbe
using HybridPlasmaPIC, Serialization, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical CUDA needed")
CUDA.allowscalar(false)
println("Julia ", VERSION, " CUDA ", pkgversion(CUDA), " ", CUDA.name(CUDA.device()))
move(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
move(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(move, ps.x),
    map(move, ps.v),
    move(ps.weight),
    move(ps.id),
    move(ps.tag),
    ps.q,
    ps.m,
)
function run(n, T, drag, mode, threshold)
    D = length(n)
    model = HybridModel(IsothermalElectrons(zero(T)); η = T(drag ? 1 / 16 : 0))
    q = threshold ? T(1 / 8) : ldexp(one(T), -70)
    tiny = mode == :ratio ? 8floatmin(T) : threshold ? floatmin(T) : ldexp(floatmin(T), 65)
    function build(w)
        p = ParticleSet{D,T}(prod(n); q = one(T), m = one(T))
        for (i, I) in enumerate(CartesianIndices(n)), d = 1:D
            p.x[d][i] = I[d] - 1
            p.weight[i] = one(T)
        end
        z = ParticleSet{D,T}(1; q = q, m = one(T))
        if mode != :flux
            z.weight[1] = w
        else
            fill!(p.v[3], one(T))
            z.weight[1] = one(T)
            z.v[3][1] = w
        end
        cuda_hybrid_stepper(
            n,
            map(T, n),
            model,
            [move(p), move(z)];
            dt = T(1 / 32),
            species_drag = drag ? :charge_weighted : nothing,
        )
    end
    function attempt(f)
        try
            f()
            "accepted"
        catch e
            e isa ArgumentError || rethrow()
            sprint(showerror, e)
        end
    end
    st = init!(build(zero(T)))
    mktempdir() do dir
        file = joinpath(dir, "raw")
        s = cuda_hybrid_host_snapshot(st)
        if mode != :flux
            s.species[2].weight[1] = tiny
        else
            s.species[2].v[3][1] = tiny
        end
        serialize(file, s)
        direct = attempt(() -> init!(build(tiny)))
        r = build(zero(T))
        loaded = attempt(() -> load_checkpoint!(r, file))
        resave = loaded == "accepted" ? attempt(() -> save_checkpoint(file, r)) : "n/a"
        advance = loaded == "accepted" ? attempt(() -> step!(r)) : "n/a"
        @test occursin("category 5", direct)
        if loaded == "accepted"
            @test resave == "accepted"
            @test occursin("rejected category", advance)
        else
            @test occursin("replay rejected category 5", loaded)
        end
        println(
            n,
            " ",
            T,
            " mode=",
            mode,
            " q=",
            q,
            " drag=",
            drag,
            " init=",
            direct,
            " load=",
            loaded,
            " resave=",
            resave,
            " advance=",
            advance,
        )
        flush(stdout)
        return loaded == "accepted"
    end
end
@testset "Reject unsupported species moments" begin
    for (n, T) in (((4, 4), Float32), ((4,), Float64), ((4, 4), Float64)),
        drag in (false, true),
        mode in (:charge, :flux, :ratio),
        threshold in (true, false)

        mode === :flux && drag && continue
        mode === :ratio && (!drag || !threshold) && continue
        @test !run(n, T, drag, mode, threshold)
    end
end
end
