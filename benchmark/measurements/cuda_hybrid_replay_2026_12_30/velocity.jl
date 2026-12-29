using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
import MPI
@assert !MPI.Initialized()
@assert only(ARGS) in ("before", "after")
const fixed = only(ARGS) == "after"
println((;
    VERSION,
    source = pathof(HybridPlasmaPIC),
    cuda = pkgversion(CUDA),
    device = CUDA.name(CUDA.device()),
    fixed,
    mpi = MPI.Initialized(),
))

resident(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
resident(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, ps.x),
    map(resident, ps.v),
    resident(ps.weight),
    resident(ps.id),
    resident(ps.tag),
    ps.q,
    ps.m,
)

@testset "Loss of normalized ion flux" begin
    @testset "Replay checks the final flux normalization $n $T" for (n, T) in (
            ((4,), Float64),
            ((4, 2), Float32),
            ((4, 2, 2), Float64),
        ),
        cyclic in (false, true)

        # A stationary ion at each node supplies the entire rounded density.
        # Unit-weight tracers at the origin carry a normal signed flux. Only
        # the final multiplication by the inverse density can lose that flux.
        e = T === Float32 ? 100 : 600
        density = ldexp(one(T), e)
        lost = inv(density)
        edge = ldexp(floatmin(T), e)
        constructor = cyclic ? cuda_camcl_stepper : cuda_hybrid_stepper
        snapshot = cyclic ? cuda_camcl_host_snapshot : cuda_hybrid_host_snapshot
        core(s) = cyclic ? s.core : s
        function prepare(left, right)
            ps = ParticleSet{length(n),T}(prod(n) + 2; q = one(T), m = one(T))
            for (j, I) in enumerate(CartesianIndices(n)), d in eachindex(n)
                ps.x[d][j] = I[d] - 1
            end
            fill!(ps.weight, density)
            ps.weight[end-1:end] .= one(T)
            ps.v[3][end-1:end] .= (left, right)
            model = HybridModel(IsothermalElectrons(zero(T)))
            return constructor(n, T.(n), model, resident(ps); dt = T(1 / 32), NB = 2)
        end
        @test iszero(lost / density)
        s = init!(prepare(lost, -lost))
        saved = snapshot(s)
        @test all(==(density), core(saved).fields.n)
        @test all(iszero, core(saved).fields.ui[3])
        mktempdir() do dir
            raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
            save_checkpoint(raw, s)
            archive_run(arc, s; rng_seed = 0)
            previous = read(arc)
            reader = load_checkpoint!(prepare(zero(T), zero(T)), raw)
            @test isequal(snapshot(reader), saved)
            for sign in (-one(T), one(T))
                @test_throws "category 5" init!(prepare(sign * lost, zero(T)))
                bad = deepcopy(saved)
                v = only(core(bad).species).v[3]
                v[end-1:end] .= (sign * lost, zero(T))
                serialize(raw, bad)
                if fixed
                    @test_throws "initial velocity replay" load_checkpoint!(reader, raw)
                    @test isequal(snapshot(reader), saved)
                else
                    load_checkpoint!(reader, raw)
                    @test isequal(snapshot(reader), bad)
                end
                copyto!(only(s.species).v[3], v)
                CUDA.synchronize()
                if fixed
                    @test_throws "initial velocity replay" archive_run(arc, s; rng_seed = 0)
                    @test read(arc) == previous
                else
                    archive_run(arc, s; rng_seed = 0)
                    @test read(arc) != previous
                    load_archive!(reader, arc)
                    @test isequal(snapshot(reader), bad)
                    write(arc, previous)
                end
                println((; n, T, cyclic, sign, rejected = fixed))
                load_archive!(s, arc)
                @test isequal(snapshot(s), saved)
                valid = init!(prepare(sign * edge, zero(T)))
                original = snapshot(valid)
                @test core(original).fields.ui[3][1] == sign * floatmin(T)
                save_checkpoint(raw, valid)
                load_checkpoint!(reader, raw)
                @test isequal(snapshot(reader), original)
                load_archive!(reader, arc)
            end
        end
    end
end
