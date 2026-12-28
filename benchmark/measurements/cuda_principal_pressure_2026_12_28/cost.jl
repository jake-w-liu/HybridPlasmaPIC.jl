function timed(f, label)
    f()
    samples = NamedTuple[]
    for j = 1:7
        CUDA.synchronize()
        m = CUDA.@timed f()
        CUDA.synchronize()
        push!(samples, (ms = m.time * 1e3, cpu = m.cpu_bytes, gpu = m.gpu_bytes))
    end
    println((
        label = label,
        median_ms = sort([m.ms for m in samples])[4],
        host_bytes = minimum(m.cpu for m in samples),
        device_bytes = minimum(m.gpu for m in samples),
        rss = Sys.maxrss(),
    ))
    flush(stdout)
end
function benchmark(T)
    n = (4, 4)
    dx = (one(T), one(T))
    ps = ParticleSet{2,T}(prod(n))
    for (i, I) in enumerate(CartesianIndices(n))
        ps.x[1][i] = I[1] - 1
        ps.x[2][i] = I[2] - 1
        ps.weight[i] = I[1] == 2 ? 2 : 1
    end
    axial = (ones(T, n), zeros(T, n), zeros(T, n))
    B = (ones(T, n), ones(T, n), ones(T, n))
    law = CGLElectrons{T}(T(2)^60, one(T))
    st = init!(
        cuda_hybrid_stepper(
            n,
            T.(n),
            HybridModel(law),
            resident(ps);
            shape = NGP(),
            dt = T(1 / 128),
            B = map(resident, axial),
        ),
    )
    cu._ch_scope(st) do
        for policy in (1, 2)
            timed(
                () -> cu._cx_cgl_force!(st, st.work, st.fields.n, st.fields.B, policy),
                (T, :force, policy),
            )
        end
    end
    mktempdir() do dir
        previous = init!(
            cuda_hybrid_stepper(
                n,
                T.(n),
                HybridModel(law),
                resident(ps);
                shape = NGP(),
                dt = T(1 / 128),
                B = map(resident, axial),
            ),
        )
        cu._ch_scope(previous) do
            f = previous.fields
            cu._cx_cgl_force!(previous, f, f.n, f.B, 1)
            cu._cx_ohm!(previous, f, f.B, f.ui)
        end
        previous.last_policy = 1
        raw = joinpath(dir, "legacy")
        old = cuda_hybrid_host_snapshot(previous)
        @test all(iszero, old.fields.E[1])
        early = (;
            old...,
            step = 1,
            time = previous.dt,
            last_dt = previous.dt,
            primed = true,
            velocity_phase = :integer_fields_half_velocity,
            velocity_offset = -previous.dt / 2,
        )
        for record in (old, early)
            serialize(raw, record)
            load_checkpoint!(previous, raw)
            @test isequal(cuda_hybrid_host_snapshot(step!(previous; dt = zero(T))), record)
            @test_throws ArgumentError step!(previous; dt = -previous.dt)
            @test isequal(cuda_hybrid_host_snapshot(previous), record)
            save_checkpoint(raw, previous)
            load_checkpoint!(previous, raw)
            @test isequal(cuda_hybrid_host_snapshot(previous), record)
            @test cuda_hybrid_host_snapshot(step!(previous)).policy == 3
        end
        println((historical = :cgl, T = T, initial_and_advanced = :pass))
        flush(stdout)
    end
    timed(() -> step!(st), (T, :cgl, :step))
    timed(() -> cuda_hybrid_host_snapshot(st), (T, :cgl, :snapshot))
    law2 = FieldAlignedConductingElectrons{T}(2; κ_parallel = 1 / 8, κ_perpendicular = 1 / 32)
    temp = [T(1 + sinpi((i + j) / 2) / 16) for i = 0:3, j = 0:3]
    p = temp .* reshape(ps.weight, n)
    foreach(a -> fill!(a, T(1 / 4)), ps.v)
    ht = init!(
        cuda_hybrid_stepper(
            n,
            T.(n),
            HybridModel(law2),
            resident(ps);
            shape = NGP(),
            dt = T(1 / 128),
            B = map(resident, B),
            pe = resident(p),
            heat_operator = :paired_faces,
        ),
    )
    cu._ch_scope(ht) do
        for pol in (T === Float32 ? 1 : 2, 4)
            f = ht.fields
            a = ht.work.adiabatic.rates[1]
            timed(() -> cu._cx_heat!(ht, a, f.pe, f.n, f.B, ht.dt, pol), (T, :heat, pol))
        end
    end
    timed(() -> step!(ht), (T, :heat, :step))
    timed(() -> cuda_hybrid_host_snapshot(ht), (T, :heat, :snapshot))
    mktempdir() do dir
        for (label, target) in ((:cgl, st), (:heat, ht))
            save = joinpath(dir, string(label))
            a = cuda_hybrid_host_snapshot(target)
            archive_run(save, target; rng_seed = 0)
            load_archive!(target, save)
            @test isequal(a, cuda_hybrid_host_snapshot(target))
            println((archive = label, T = T, step = a.step, policy = a.policy, check = :pass))
            trace = (CUDA.@profile external = false step!(target)).device
            counts = Dict{Tuple{String,Int},Int}()
            for j in eachindex(trace.name)
                name = strip(trace.name[j])
                startswith(name, "[copy ") || continue
                key = (name, Int(trace.size[j]))
                counts[key] = get(counts, key, 0) + 1
            end
            @test !isempty(counts)
            host = [
                m for ((name, m), count) in counts if !occursin("device to device", lowercase(name))
            ]
            println((transfers = label, T = T, counts = counts, host = host))
            flush(stdout)
        end
    end
end
for T in (Float32, Float64)
    benchmark(T)
end
