# A separate process on the chosen package revision, outside MPI.
using HybridPlasmaPIC, LinearAlgebra, SHA, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical CUDA with cuFFT required")
CUDA.allowscalar(false)
@assert !haskey(ENV, "PMI_RANK")
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
const steps = 16
upload(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)

function species(n, q, phase)
    p = ParticleSet{1,Float64}(n ÷ 16; q, m = 2)
    for j in eachindex(p.weight)
        # The two populations scatter into separate scratch. Within one
        # population the supports are disjoint for the entire experiment.
        p.x[1][j] = 16(j - 1) + phase
        p.v[1][j] = 0.125 * q
        p.weight[j] = 1 / 2
    end
    return ParticleSet{1,Float64}(
        map(upload, p.x),
        map(upload, p.v),
        upload(p.weight),
        upload(p.id),
        upload(p.tag),
        p.q,
        p.m,
    )
end

function advance(st)
    for i = 1:steps
        step!(st)
    end
    return nothing
end

function measure(n, shape, proper)
    particles = [species(n, -1, 3.25), species(n, 1, 10.25)]
    st = init!(
        cuda_electrostatic_stepper(
            (n,),
            (Float64(n),),
            particles;
            dt = 2.0^-11,
            shape,
            relativistic_c = proper ? 2.0 : nothing,
        ),
    )
    @test hasproperty(st.fields, :Ex)
    advance(st)
    for trial = 0:9
        CUDA.synchronize()
        row = CUDA.@timed advance(st)
        CUDA.synchronize()
        println(
            join(
                (
                    "batch",
                    n,
                    nameof(typeof(shape)),
                    proper,
                    trial,
                    steps,
                    row.time,
                    row.cpu_bytes,
                    row.gpu_bytes,
                ),
                ",",
            ),
        )
    end
    snapshot = cuda_electrostatic_host_snapshot(st)
    @test snapshot.time == 11steps * 2.0^-11 && snapshot.step == 11steps
    @test all(isfinite, snapshot.fields.Ex)
    @test maximum(abs, snapshot.fields.Ex) > 0
    io = IOBuffer()
    for field in (snapshot.fields.Ex, snapshot.fields.rho)
        write(io, field)
    end
    for (i, ps) in enumerate(snapshot.species)
        shift = i == 1 ? 3.25 : 10.25
        @test all(j -> abs(ps.x[1][j] - 16(j - 1) - shift) < 1, eachindex(ps.weight))
        for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
            write(io, a)
        end
    end
    if proper
        for u in snapshot.proper, a in u
            write(io, a)
        end
    end
    println(join(("sha256", n, nameof(typeof(shape)), proper, bytes2hex(sha256(take!(io)))), ","))
    flush(stdout)
end

@testset "D1 synchronous scatter and solve" begin
    for (n, shape) in ((256, CIC()), (257, TSC()), (16384, TSC()), (65537, CIC())),
        proper in (false, true)

        measure(n, shape, proper)
    end
end
