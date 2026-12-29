# Run from each package root in separate physical CUDA projects.
using HybridPlasmaPIC, Serialization, Test, LinearAlgebra
import CUDA
@assert CUDA.functional() && CUDA.cuFFT.functional()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
CUDA.allowscalar(false)
@show VERSION pathof(HybridPlasmaPIC) pkgversion(CUDA) CUDA.name(CUDA.device())
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
snap(x) = cuda_yee_em_host_snapshot(x)

function make(shape, proof, steps, correction; empty = false)
    p = ParticleSet{1,Float32}(empty ? 0 : 1; q = 1, m = 1)
    only(p.x) .= 7.875f0
    p.v[1] .= 0.75f0
    p.v[2] .= 0.05f0
    p.v[3] .= -0.035f0
    p.weight .= 0.25f0
    owner = ParticleSet{1,Float32}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    st = cuda_yee_em_stepper(
        (8,),
        (8.0f0,),
        owner;
        dt = 0.125,
        background_charge = -1 / 32,
        mean_electric_x = 0.25,
        shape,
        subcycles = steps,
        current_correction = correction,
        boris_certificate = proof,
    )
    return st, owner
end

# The two version strings on a live snapshot identify the reader.
# Check the actual writer separately, then predict the complete reader
# snapshot. Every other field, including the device, must be identical.
function on_reader(s)
    active = string(pkgversion(CUDA))
    source = active == "6.4.1" ? "6.6.0" : "6.4.1"
    @test s.runtime.cuda == s.runtime.cufft == source
    runtime = merge(s.runtime, (; cuda = active, cufft = string(pkgversion(CUDA.cuFFT))))
    return merge(s, (; runtime))
end

function exercise(mode, root)
    @assert mode in ("read", "write")
    write = mode == "write"
    write && mkpath(root)
    files, advances = 0, 0
    ids = Set{Int}()
    for (j, shape) in enumerate((CIC(), TSC(), PCS())),
        proof in (:batch, :particle),
        steps in (1, 2),
        correction in (:none, :longitudinal)

        schema =
            48 +
            j +
            3 * (steps > 1) +
            12 * (correction === :longitudinal) +
            24 * (proof === :particle)
        push!(ids, schema)
        stream = (shape, proof, steps, correction)
        if write
            st = init!(first(make(stream...)))
        end
        for k = 0:2
            base = joinpath(root, string(schema, "-", k))
            if write
                before = snap(st)
                @test before.schema == schema && before.step == k
                save_checkpoint(base * ".raw", st)
                archive_run(base * ".arc", st; rng_seed = 11)
                after = snap(step!(st))
                serialize(base * ".ref", (before, after))
            else
                before, after = deserialize(base * ".ref")
                @test before.schema == schema && before.step == k
                for (load!, ext) in ((load_checkpoint!, ".raw"), (load_archive!, ".arc"))
                    dest, owner = make(stream...; empty = true)
                    @test load!(dest, base * ext) === dest
                    @test only(dest.species) === owner
                    @test isequal(snap(dest), on_reader(before))
                    files += 1
                    @test isequal(snap(step!(dest)), on_reader(after))
                    advances += 1
                end
            end
        end
        println((; mode, schema, files, advances))
        flush(stdout)
    end
    @test length(ids) == 24
    @test files == advances == (write ? 0 : 144)
end

@testset "Yee two-runtime continuation" begin
    for i = 1:2:length(ARGS)
        exercise(ARGS[i], ARGS[i+1])
    end
end
