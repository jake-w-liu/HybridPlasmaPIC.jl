using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
import CUDA, MPI
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA GPU required")
CUDA.allowscalar(false)
@assert !MPI.Initialized() && Threads.nthreads() == BLAS.get_num_threads() == 1
println((; julia = VERSION, cuda = pkgversion(CUDA), device = CUDA.name(CUDA.device())))
include(joinpath(@__DIR__, "..", "cuda_polytropic_power_2026_12_27", "wave.jl"))
const speed = -2.0f0^(-24)
const h = 0.125f0

function make(n::NTuple{D}, count, scheme) where {D}
    p = ParticleSet{D,Float32}(prod(n) * count)
    for row in eachindex(p.weight)
        node = CartesianIndices(n)[mod1(row, prod(n))]
        for d = 1:D
            p.x[d][row] = node[d] - 1
        end
        p.v[1][row] = speed
        p.weight[row] = 1 / count
        p.id[row] = row
    end
    return init!(
        cuda_hybrid_stepper(
            n,
            Float32.(n),
            HybridModel(IsothermalElectrons(0.0f0)),
            device(p);
            shape = TSC(),
            dt = h,
            particle_coordinates = scheme,
        ),
    )
end
snapshot(st) = cuda_hybrid_host_snapshot(st)
function trace_step(st)
    trace = (CUDA.@profile external = false step!(st)).device
    copies = Dict{Tuple{String,Int},Int}()
    for i in eachindex(trace.name)
        name = String(strip(trace.name[i]))
        startswith(name, "[copy ") || continue
        key = (name, Int(trace.size[i]))
        copies[key] = get(copies, key, 0) + 1
    end
    external =
        [bytes for ((name, bytes), k) in copies if !occursin("device to device", lowercase(name))]
    @test !isempty(external) && maximum(external) <= 24
    println((; copies))
end

function measure(n, scheme, dir)
    init = make(n, 16, scheme)
    step!(init)
    snapshot(init)
    setup = @timed make(n, 16, scheme)
    st = setup.value
    step!(st)
    costs = [CUDA.@timed step!(st) for j = 1:31]
    call = @timed snapshot(st)
    s = call.value
    @test s.step == 32
    @test all(isone, s.fields.n)
    @test all(==(speed), only(s.species).v[1])
    delta = Float64(h) * speed * s.step
    x = only(s.species).x[1]
    expected = [mod(mod1(i, n[1]) - 1 + delta, Float64(n[1])) for i in eachindex(x)]
    public_x = Float32.(expected)
    replace!(public_x, Float32(n[1]) => 0.0f0)
    missed = count(!iszero, x .- public_x)
    if scheme !== nothing
        @test x == public_x
        r = only(s.offsets)[1]
        @test mod.(Float64.(x) .+ r, Float64(n[1])) == expected
    end
    med(y) = sort(y)[16]
    stats(a) = (ms = a.time * 1000, bytes = a.bytes)
    times = [c.time * 1000 for c in costs]
    println((;
        n,
        scheme,
        markers = length(x),
        missed,
        setup = stats(setup),
        snapshot = stats(call),
        median_ms = med(times),
        cpu_bytes = med([c.cpu_bytes for c in costs]),
        gpu_bytes = med([c.gpu_bytes for c in costs]),
        times,
    ))
    path = joinpath(dir, "$(length(n))-$scheme")
    archive = path * ".run"
    target = make(n, 1, scheme)
    record() = save_checkpoint(path, st)
    bundle() = archive_run(archive, st; rng_seed = 0)
    raw() = load_checkpoint!(target, path)
    load() = load_archive!(target, archive)
    record()
    bundle()
    raw()
    load()
    saves = stats(@timed record())
    archives = stats(@timed bundle())
    loads = stats(@timed raw())
    restores = stats(@timed load())
    @test isequal(snapshot(target), s)
    println((;
        n,
        scheme,
        saves,
        archives,
        loads,
        restores,
        raw_bytes = filesize(path),
        archive_bytes = filesize(archive),
        peak = Sys.maxrss(),
    ))
    trace_step(st)
    serialize(path * ".expected", (s, snapshot(st)))
    flush(stdout)
end

function replay(n, scheme, dir)
    file = joinpath(dir, "$(length(n))-$scheme")
    x, y = deserialize(file * ".expected")
    change(s) = (;
        s...,
        runtime = (;
            s.runtime...,
            cuda = string(pkgversion(CUDA)),
            cufft = string(pkgversion(CUDA.cuFFT)),
        ),
    )
    @test x.runtime != change(x).runtime
    for (load, path) in ((load_checkpoint!, file), (load_archive!, file * ".run"))
        st = make(n, 1, scheme)
        load(st, path)
        @test isequal(snapshot(st), change(x))
        @test isequal(snapshot(step!(st)), change(y))
    end
    println((; n, scheme, original = x.runtime, reader = change(x).runtime))
    flush(stdout)
end

operation, directory = ARGS
@assert operation in ("write", "read")
operation == "write" && mkpath(directory)
@testset "Periodic coordinate transport" begin
    for n in ((256,), (16, 8, 8)), scheme in (nothing, :compensated)
        operation == "write" ? measure(n, scheme, directory) : replay(n, scheme, directory)
    end
end
