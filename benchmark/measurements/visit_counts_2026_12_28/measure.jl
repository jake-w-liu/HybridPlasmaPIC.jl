using HybridPlasmaPIC, Test, Random, Serialization, Statistics, LinearAlgebra
const H = HybridPlasmaPIC
const output = ARGS[1]
const writer = ARGS[2] == "write"
BLAS.set_num_threads(1)
H.FFTW.set_num_threads(1)
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads()
function study(T, dims, shape; dense = false)
    g = FourierGrid(dims, T.(dims))
    D = length(dims)
    n = dense ? 16385 : 65536
    rng = Xoshiro(971)
    ps = [ParticleSet{D,T}(n; q, m = 1) for q in (1, -1)]
    last(ps).id .+= n
    for p in ps
        if dense
            fill!(p.weight, one(T))
            p.weight[p.q == 1 ? 1 : n] = T(2)^24
            fill!(p.v[2], one(T))
        else
            for (x, l) in zip(p.x, dims)
                rand!(rng, x)
                x .*= T(l)
            end
            for v in p.v
                randn!(rng, v)
            end
            p.weight .= T(prod(dims) / n)
        end
    end
    rho, density = zeros(T, dims), zeros(T, dims)
    vector() = ntuple(_ -> similar(rho), 3)
    J, raw, magnitude = vector(), vector(), vector()
    id = string(T, "_", D, "_", nameof(typeof(shape)), "_", dense)
    trial(Val(:charge), () -> H._charge_density_sum!(rho, density, ps, g, shape), rho, id, dense)
    trial(
        Val(:current),
        () -> H._empic_signed_current!(J, raw, magnitude, ps, g, shape, (1, 2, 3)),
        J,
        id,
        dense,
    )
end
function trial(::Val{kind}, f, result, id, dense) where {kind}
    f()
    dest = joinpath(output, id * "_" * String(kind))
    writer && serialize(dest, result)
    target = deserialize(dest)
    @test isequal(result, target)
    dense && @test all(iszero, result)
    GC.gc()
    samples = map(1:9) do _
        s = @timed f()
        @test isequal(result, target)
        return (s.time, s.bytes)
    end
    println((;
        id,
        kind,
        seconds = first.(samples),
        bytes = last.(samples),
        median_s = median(first.(samples)),
        median_B = median(last.(samples)),
        peak = Sys.maxrss(),
    ))
    flush(stdout)
end
@testset "Charge and current grids" begin
    mkpath(output)
    for T in (Float32, Float64), (dims, shape) in (((4096,), CIC()), ((64, 64), TSC()))
        study(T, dims, shape)
    end
    study(Float32, (3,), CIC(); dense = true)
end
