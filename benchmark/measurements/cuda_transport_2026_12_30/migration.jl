# From the package root, in standalone CUDA.jl environments, run
#   julia --startup-file=no --threads=1,0 -O1 migration.jl write legacy <directory>
# at b69cd4b2. Run "read legacy" at the candidate. For a two-way
# comparison between candidate CUDA releases use "write/read direct".
using HybridPlasmaPIC, Serialization, Test
import CUDA, MPI
@assert VERSION >= v"1.13" && !MPI.Initialized()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
CUDA.functional() && CUDA.cuFFT.functional() || error("CUDA and cuFFT required")
CUDA.allowscalar(false)
@show VERSION pkgversion(CUDA) pathof(HybridPlasmaPIC) CUDA.name(CUDA.device())
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
dev(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
const snap = cuda_hybrid_host_snapshot
physical(s) = Base.structdiff(s, (; runtime = nothing))

function setup(T, n::NTuple{D}, shape, mixed, chart, eta, hyper, copies) where {D}
    d = ldexp(one(T), T === Float32 ? -26 : -55)
    S = [T(sinpi((I[1] - 1) / 2)) for I in CartesianIndices(n)]
    C = [T(cospi((I[1] - 1) / 2)) for I in CartesianIndices(n)]
    function row(v, weight)
        p = ParticleSet{D,T}(prod(n) * copies)
        for (j, I) in enumerate(CartesianIndices(n)), c = 1:copies
            a = (j - 1) * copies + c
            for k = 1:D
                p.x[k][a] = I[k] - 1
            end
            p.weight[a] = weight / copies
            p.v[3][a] = v * C[I]
        end
        return dev(p)
    end
    rows = mixed ? [row(d, 0.5), row(-d, 0.5)] : [row(zero(T), 1)]
    B = mixed ? (zeros(T, n), S, zeros(T, n)) : (fill(d, n), S, copy(S))
    return init!(
        cuda_hybrid_stepper(
            n,
            T.(n),
            HybridModel(IsothermalElectrons(zero(T)); η = eta, ηH = hyper),
            rows;
            dt = T(1 / 8),
            B = map(dev, B),
            shape,
            species_drag = mixed ? :charge_weighted : nothing,
            particle_coordinates = chart,
        ),
    )
end

function check_policy(s, direct)
    @test haskey(s.configuration, :recoil) == direct
    @test haskey(s, :Eforce) == direct
    if direct
        @test s.configuration.recoil === :direct_ideal
        @test s.configuration.fourier === :derivative_null_v1
    end
end

function exercise(path, action, direct, label, T, args...)
    st = setup(T, args..., action === :write ? 1 : 2)
    check_policy(snap(st), action === :read || direct)
    for primed in (false, true)
        prefix = joinpath(path, "$(label)-$(T)-$(primed)")
        raw, arc = prefix * ".raw", prefix * ".arc"
        if action === :write
            if primed
                # Reload the physical seed independently of the first case.
                st = setup(T, args..., 1)
                step!(st)
                step!(st; dt = T(1 / 16))
            end
            source = snap(st)
            check_policy(source, direct)
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 285)
            @test isequal(deserialize(raw), source)
            @test isequal(load_archive(arc).state, source)
            expected = snap(step!(st; dt = T(3 / 32)))
            check_policy(expected, direct)
            serialize(prefix * ".expected", expected)
        else
            source, expected = deserialize(raw), deserialize(prefix * ".expected")
            check_policy(source, direct)
            for (loader, file) in ((load_checkpoint!, raw), (load_archive!, arc))
                receiver = setup(T, args..., 2)
                loader(receiver, file)
                @test isequal(physical(snap(receiver)), physical(source))
                step!(receiver; dt = zero(T))
                @test isequal(physical(snap(receiver)), physical(source))
                mktempdir() do scratch
                    second = joinpath(scratch, "again")
                    save_checkpoint(second, receiver)
                    check_policy(deserialize(second), direct)
                    load_checkpoint!(receiver, second)
                end
                step!(receiver; dt = T(3 / 32))
                @test isequal(physical(snap(receiver)), physical(expected))
                check_policy(snap(init!(receiver)), true)
            end
        end
        println((; label, T, action, primed, direct, source.schema, writer = source.runtime))
        flush(stdout)
    end
end

action, mode = Symbol.(ARGS[1:2])
@assert action in (:write, :read) && mode in (:legacy, :direct)
path = ARGS[3]
action === :write && mkpath(path)
@testset "D1 and mixture recovery $action $mode" begin
    for (label, args) in (
        (:line, (Float64, (4,), CIC(), false, nothing, 1.0, 0.0)),
        (:line_mix, (Float64, (4,), TSC(), true, nothing, 1 / 4, 1 / 128)),
        (:cart, (Float32, (4, 2), NGP(), true, nothing, 1.0, 0.0)),
        (:offsets, (Float32, (4,), CIC(), true, :compensated, 1.0, 0.0)),
        (:volume, (Float64, (4, 2, 2), NGP(), true, nothing, 1 / 4, 1 / 128)),
    )
        length(ARGS) < 4 || String(label) in ARGS[4:end] || continue
        @testset "$label" begin
            exercise(path, action, mode === :direct, label, args...)
        end
    end
end
