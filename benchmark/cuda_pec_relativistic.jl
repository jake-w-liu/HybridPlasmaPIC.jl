# Outside MPI, one CUDA device. Run without arguments for science,
# or pass --cost for warmed services and transfer traces.
using HybridPlasmaPIC, Test, Serialization
import CUDA
CUDA.functional() || error("a physical CUDA device is required")
CUDA.allowscalar(false)

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function beam(n, markers, sign, speed)
    p = ParticleSet{1,Float64}(n * markers; q = sign, m = 1)
    p.x[1] .= repeat((0:(n-1)) .+ 0.5; inner = markers)
    p.weight .= inv(markers)
    p.v[1] .= sign * speed
    return ParticleSet{1,Float64}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end
function capacitor(n, markers, h, rel; speed = 0.75, options...)
    p = [beam(n, markers, sign, speed) for sign in (1, -1)]
    return cuda_yee_pec_em_stepper(
        (n,),
        (Float64(n),),
        p;
        dt = h,
        c = 1.0,
        left_electric = 0.25,
        relativistic = rel,
        options...,
    )
end

# Uniform equal-mass counterflow. Opposite particle displacements cancel
# the interior charge. The surface charges and every face carry the
# displacement current. Both beams stay in their original cells.
function reference(count; speed = 0.75, rel = true, duration = 0.25)
    v(p) = rel ? p / hypot(1, p) : p
    f(s) = [s[2], -2v(s[1]), v(s[1])]
    s = [rel ? speed / sqrt(1 - speed^2) : speed, 0.25, 0.0]
    h = duration / count
    for _ = 1:count
        a = f(s)
        b = f(s + h / 2 * a)
        c = f(s + h / 2 * b)
        d = f(s + h * c)
        s += h / 6 * (a + 2b + 2c + d)
    end
    return [v(s[1]), s[2], s[3]]
end

function check(st, target; n, markers, rel = true)
    a = cuda_yee_em_host_snapshot(st)
    v, e, x = target
    initial = repeat((0:(n-1)) .+ 0.5; inner = markers)
    dv = dx = 0.0
    for p in a.species
        dv = max(dv, maximum(abs, p.v[1] .- p.q * v))
        dx = max(dx, maximum(abs, only(p.x) .- initial .- p.q * x))
        @test iszero(p.v[2]) && iszero(p.v[3])
    end
    de = maximum(abs, a.fields.E[1] .- e)
    r = a.ledger
    @test r.contacts == (0, 0)
    @test r.wall_impulse == (0.0, 0.0)
    @test r.wall_work == 0
    @test max(r.gauss_residual, r.continuity_residual) < 1e-11
    @test abs(r.left_plate_charge + r.right_plate_charge) < 1e-11
    @test abs(r.field_work_defect) < 1e-11 * n
    energy = sum(a.species) do p
        sum(eachindex(p.weight)) do i
            u = p.v[1][i]
            g = inv(sqrt(1 - u^2))
            p.weight[i] * (rel ? g^2 / (1 + g) : 0.5) * u^2
        end
    end
    @test abs(energy - r.kinetic) < 5e-13 * n
    @test abs(sum(abs2, a.fields.E[1]) / 2 - r.field_energy) < 5e-13 * n
    error = max(dx, dv, de)
    println((;
        n,
        markers,
        rel,
        step = a.step,
        dv,
        de,
        dx,
        error,
        r.continuity_residual,
        r.gauss_residual,
        energy_error = abs(
            (r.kinetic + r.field_energy) / n - (rel ? 2 * (inv(sqrt(1 - 0.75^2)) - 1) : 0.75^2) -
            0.25^2 / 2,
        ),
    ))
    return error
end

function convergence()
    target = reference(2048)
    @test maximum(abs, target - reference(1024)) < 2e-14
    @test abs(reference(2048; rel = false)[1] - target[1]) > 1e-3
    @test abs(target[2] - 0.25) > 0.35
    errors = map((2, 4, 8, 16)) do count
        st = capacitor(8, 1, 0.25 / count, true)
        for _ = 1:count
            step!(st)
        end
        check(st, target; n = 8, markers = 1)
    end
    orders = log2.(errors[1:end-1] ./ errors[2:end])
    println((; orders))
    @test all(1.94 .< orders .< 2.06)
    @test last(errors) < 2e-5
end

function histories(mode, root; subcycles = 1, implicit = nothing)
    n = 8
    for rel in (false, true)
        make() = capacitor(n, 1, 1 / 16, rel; subcycles, implicit)
        st = make()
        for k = 0:2
            path = joinpath(root, "$rel-$k")
            if mode == "write"
                serialize(path * ".host", cuda_yee_em_host_snapshot(st))
                save_checkpoint(path, st)
                archive_run(path * ".archive", st; rng_seed = 98)
                step!(st)
                serialize(path * ".next", cuda_yee_em_host_snapshot(st))
            else
                saved = deserialize(path * ".host")
                target = deserialize(path * ".next")
                @test saved.step == k
                @test saved.schema ==
                      (rel ? 2 : 1) + (subcycles > 1 ? 2 : 0) + (implicit === nothing ? 0 : 4)
                for (reader, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
                    dest = make()
                    @test reader(dest, file) === dest
                    a = cuda_yee_em_host_snapshot(dest)
                    @test isequal((; a..., runtime = saved.runtime), saved)
                    b = cuda_yee_em_host_snapshot(step!(dest))
                    @test isequal((; b..., runtime = target.runtime), target)
                    larger = capacitor(n, 3, 1 / 16, rel; subcycles, implicit)
                    @test_throws ArgumentError reader(larger, file)
                    @test reader(larger, file; resize = true) === larger
                    c = cuda_yee_em_host_snapshot(larger)
                    @test isequal((; c..., runtime = saved.runtime), saved)
                    d = cuda_yee_em_host_snapshot(step!(larger))
                    @test isequal((; d..., runtime = target.runtime), target)
                end
            end
        end
    end
end

function costs(n, policy, pair, dir; implicit = nothing)
    # Both policies start from the same velocities and charges. Check
    # their distinct equations of motion after the timed steps.
    rel = policy === :relativistic
    h = 1 / 128
    setup() = capacitor(n, 8, h, rel; implicit)
    function sample(f, op, trial)
        r = CUDA.@timed f()
        println((;
            n,
            policy,
            midpoint = implicit !== nothing,
            pair,
            op,
            trial,
            r.time,
            r.cpu_bytes,
            r.gpu_bytes,
            peak = Sys.maxrss(),
        ))
        return r.value
    end
    st = setup()
    for trial = 1:3
        st = sample(setup, :setup, trial)
    end
    run!() = step!(st)
    foreach(_ -> run!(), 1:3)
    GC.gc(true)
    CUDA.synchronize()
    for i = 1:27
        sample(run!, :step, i)
    end
    truth = reference(2048; rel, duration = 30h)
    @test check(st, truth; n, markers = 8, rel) < 2e-5
    saved = cuda_yee_em_host_snapshot(st)
    target = setup()
    raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
    for (op, f) in (
        (:diagnose, () -> cuda_yee_em_host_diagnostics(st)),
        (:save, () -> save_checkpoint(raw, st)),
        (:load, () -> load_checkpoint!(target, raw)),
        (:archive, () -> archive_run(archive, st; rng_seed = 99)),
        (:resume, () -> load_archive!(target, archive)),
    )
        for i = 0:3
            sample(f, op, i)
        end
        op in (:load, :resume) && @test isequal(cuda_yee_em_host_snapshot(target), saved)
    end
    if pair == 1
        trace = (CUDA.@profile external = false step!(st)).device
        counts = Dict{Tuple{String,Int},Int}()
        for i in eachindex(trace.name)
            name = strip(trace.name[i])
            startswith(name, "[copy ") || continue
            key = (name, Int(trace.size[i]))
            counts[key] = get(counts, key, 0) + 1
        end
        isempty(counts) && error("CUPTI recorded no copies")
        for ((direction, bytes), calls) in sort!(collect(counts); by = first)
            println((; n, policy, midpoint = implicit !== nothing, direction, bytes, calls))
        end
    end
    flush(stdout)
end

println((; julia = VERSION, cuda = Base.pkgversion(CUDA), gpu = CUDA.name(CUDA.device())))
function main()
    if isempty(ARGS)
        @testset "Relativistic PEC capacitor" convergence()
    elseif length(ARGS) == 2 && ARGS[1] in ("write", "read")
        ARGS[1] == "write" && mkdir(ARGS[2])
        @testset "PEC fresh process" histories(ARGS...)
    elseif ARGS == ["--cost"]
        @testset "PEC services and transfers" begin
            policies = (:classical, :relativistic)
            for pair = 0:2
                for policy in (isodd(pair) ? reverse(policies) : policies), n in (8, 256)
                    mktempdir(dir -> costs(n, policy, pair, dir))
                end
            end
        end
    else
        error("pass --cost, write DIR, read DIR or no arguments")
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
