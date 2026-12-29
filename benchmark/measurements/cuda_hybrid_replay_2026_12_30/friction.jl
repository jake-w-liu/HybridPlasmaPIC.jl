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

@testset "Friction shares in an empty population" begin
    @testset "Empty species still needs a normal share numerator $n $T" for (n, T) in (
        ((4,), Float64),
        ((4, 2), Float32),
        ((4, 2, 2), Float64),
    )
        e = T === Float32 ? 40 : 400
        ratio = ldexp(one(T), -e)
        edge = ldexp(floatmin(T), e)
        # The exact numerator is 1.5 units of the subnormal spacing. Rounding
        # it to two units, then dividing, overstates the normal share by 1/3.
        tie = T(1.5) * ldexp(nextfloat(zero(T)), e)
        function build(density)
            main = ParticleSet{length(n),T}(prod(n))
            for (i, I) in enumerate(CartesianIndices(n)), d in eachindex(n)
                main.x[d][i] = I[d] - 1
            end
            fill!(main.weight, density)
            empty = ParticleSet{length(n),T}(0; q = ratio, m = ratio)
            law = HybridModel(IsothermalElectrons(zero(T)); η = 1 / 16, nfloor = tie / 8)
            return cuda_hybrid_stepper(
                n,
                T.(n),
                law,
                [resident(main), resident(empty)];
                dt = T(1 / 32),
                species_drag = :charge_weighted,
            )
        end
        st = init!(build(edge))
        snap = cuda_hybrid_host_snapshot
        saved = snap(st)
        @test all(==(ratio), saved.friction.parts[2])
        mktempdir() do dir
            raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 0)
            previous = read(arc)
            reader = load_checkpoint!(build(edge), raw)
            @test isequal(snap(reader), saved)
            for density in (edge / 2, tie)
                numerator = ratio * density
                @test issubnormal(numerator)
                @test_throws "friction rejected category 5" init!(build(density))
                part = numerator / density
                @test density == tie ? part > T(1.3) * ratio : part == ratio
                bad = deepcopy(saved)
                for s in (st, bad)
                    fill!(s.species[1].weight, density)
                    fill!(s.fields.n, density)
                    fill!(s.fields.ninv, inv(density))
                    f = s === st ? st.fields.friction : bad.friction
                    fill!(f.parts[2], part)
                end
                CUDA.synchronize()
                serialize(raw, bad)
                if fixed
                    @test_throws "friction replay" load_checkpoint!(reader, raw)
                    @test isequal(snap(reader), saved)
                    @test_throws "friction replay" archive_run(arc, st; rng_seed = 0)
                    @test read(arc) == previous
                else
                    load_checkpoint!(reader, raw)
                    @test isequal(snap(reader), bad)
                    archive_run(arc, st; rng_seed = 0)
                    @test read(arc) != previous
                    load_archive!(reader, arc)
                    @test isequal(snap(reader), bad)
                    write(arc, previous)
                end
                println((; n, T, density, part, ratio, rejected = fixed))
                load_archive!(st, arc)
                @test isequal(snap(st), saved)
            end
        end
    end
end
