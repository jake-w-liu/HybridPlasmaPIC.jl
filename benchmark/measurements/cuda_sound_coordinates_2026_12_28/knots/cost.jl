function ordinary(n = 64)
    p = ParticleSet{1,Float32}(4n)
    p.id .= eachindex(p.weight)
    for j = 1:4n
        p.x[1][j] = Float32((j - 0.5) / 4)
        p.v[1][j] = Float32(1 / 13)
    end
    return cuda_hybrid_stepper(
        (n,),
        (Float32(n),),
        HybridModel(IsothermalElectrons(0.0f0)),
        device(p);
        dt = 0.125f0,
        shape = CIC(),
        particle_coordinates = :compensated,
    )
end
function performance(write_mode)
    label = string(Base.pkgversion(CUDA))
    st = init!(ordinary())
    scoped = occursin(
        "rounded_quotient",
        read(joinpath(pwd(), "ext", "cuda_hybrid", "cartesian_kernels.jl"), String),
    )
    prefix = write_mode ? "pre-" : scoped ? "scoped-" : "post-"
    dir = joinpath(only(ARGS), prefix * label)
    mkpath(dir)
    raw = joinpath(dir, "raw")
    archive = joinpath(dir, "archive")
    for j = 1:3
        step!(st)
    end
    snapshot(st)
    save_checkpoint(raw, st)
    archive_run(archive, st; rng_seed = 0)
    saved = snapshot(st)
    step!(st)
    nxt = snapshot(st)
    serialize(joinpath(dir, "reference"), (; saved, nxt))
    load_checkpoint!(st, raw)
    for (label, operation) in (
        ("init", s -> init!(s)),
        ("step", s -> step!(s)),
        ("snapshot", s -> snapshot(s)),
        ("save", s -> save_checkpoint(raw, s)),
        ("load", s -> load_checkpoint!(s, raw)),
    )
        operation(st)
        CUDA.synchronize()
        trials = map(1:7) do _
            z = CUDA.@timed begin
                operation(st)
                CUDA.synchronize()
            end
            (; t = z.time, cpu = z.cpu_bytes, gpu = z.gpu_bytes)
        end
        median(key) = sort(getproperty.(trials, key))[4]
        println((; label, ms = 1e3median(:t), cpu = median(:cpu), gpu = median(:gpu)))
    end
    # Recreate the reference raw file after the timing loop.
    replay = init!(ordinary())
    load_archive!(replay, archive)
    save_checkpoint(raw, replay)
    @test isequal(snapshot(replay), saved)
    for prior in
        ("pre-6.4.1", "pre-6.6.0", "post-6.4.1", "post-6.6.0", "scoped-6.4.1", "scoped-6.6.0")
        home = joinpath(only(ARGS), prior)
        isfile(joinpath(home, "reference")) || continue
        ref = deserialize(joinpath(home, "reference"))
        for (reader, file) in ((load_checkpoint!, "raw"), (load_archive!, "archive"))
            dest = init!(ordinary(64))
            reader(dest, joinpath(home, file))
            first = snapshot(dest)
            @test isequal((; first..., runtime = ref.saved.runtime), ref.saved)
            second = snapshot(step!(dest))
            @test isequal((; second..., runtime = ref.nxt.runtime), ref.nxt)
        end
    end
    println((; maxrss = Sys.maxrss()))
end
@testset "Small benchmark and historical files" begin
    performance(
        !occursin(
            "_cx_knot_weights",
            read(joinpath(pwd(), "ext", "cuda_hybrid", "cartesian_kernels.jl"), String),
        ),
    )
end
