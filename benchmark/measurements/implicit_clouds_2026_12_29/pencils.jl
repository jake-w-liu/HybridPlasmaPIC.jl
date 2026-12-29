# Run "write DIR" on two ranks, then four. Run "check DIR" on two fresh ranks.
using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs, SHA, Test

ensure_mpi_initialized!()
const comm = MPI.COMM_WORLD
const ranks = MPI.Comm_size(comm)
const root = MPI.Comm_rank(comm) == 0
const mode, base = ARGS
const h = 1 / 8
tolerance(T) = max(T(1e-10), 128eps(T))
function paths(T, shape)
    folder = joinpath(base, string(T), string(nameof(typeof(shape))))
    return map(k -> joinpath(folder, k), ("step_1", "step_2", "check-4"))
end

function build(T, shape, seed)
    grid = distributed_fourier_grid(
        (5, 5, 5),
        T.((2.5, 2.5, 2.5));
        process_grid = ranks == 2 ? (2, 1) : (1, 4),
    )
    n = seed && root ? 3 : 0
    species = [ParticleSet{3,T}(n; q, m = 1) for q in (1, -1)]
    if n > 0
        for (i, ps) in enumerate(species)
            ps.weight .= (1 / 8, 1 / 16, 1 / 16)
            ps.tag .= i
            ps.id .= 10i .+ (1:3)
            for d = 1:3
                ps.x[d] .= (0.01d, 0.33d, 0.8d)
            end
        end
        species[1].v[2] .= (-1, 0.25, 1.125)
        species[1].v[3] .= (1.5, 0.1, -0.75)
    end
    st = distributed_implicit_empic(
        grid,
        species;
        c = 2,
        mobile = [true, false],
        shape,
        reduce_turns = true,
        component_forcing = true,
        nonlinear_atol = tolerance(T),
        nonlinear_rtol = 0,
    )
    fill!(parent(st.fields.E[3]), 0.1)
    return st
end

function write_records(T, shape)
    first_step, second_step, alternate = paths(T, shape)
    st = build(T, shape, ranks == 2)
    if ranks == 2
        init!(st, st.owners)
        step!(st, st.owners, 3 / 8)
        save_mpi_checkpoint(first_step, st)
    else
        load_mpi_checkpoint!(st, first_step; repartition = true)
    end
    step!(st, st.owners, h)
    save_mpi_checkpoint(ranks == 2 ? second_step : alternate, st)
end

arrays(f) = (f.E..., f.B..., f.J..., f.Jraw..., f.rho_n, f.rho_np1)
function compare(a, b, label; exact)
    @test (a.time[], a.step[], a.last_dt[]) == (b.time[], b.step[], b.last_dt[])
    if exact
        for k in fieldnames(typeof(a.last_report))
            @test isequal(getfield(a.last_report, k), getfield(b.last_report, k))
        end
    end
    T = typeof(a.time[])
    for st in (a, b)
        r = st.last_report
        @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <= tolerance(T)
        @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
        @test sum(r.defects) == r.energy_change
    end
    field = particle = 0.0
    for (u, v) in zip(arrays(a.fields), arrays(b.fields))
        exact && @test isequal(parent(u), parent(v))
        field = max(field, maximum(abs, parent(u) .- parent(v)))
    end
    for (p, q) in zip(a.owners, b.owners)
        @test (p.q, p.m) == (q.q, q.m)
        @test (exact ? p.id == q.id : sort(p.id) == sort(q.id))
        for (i, id) in enumerate(p.id)
            j = only(findall(==(id), q.id))
            @test p.tag[i] == q.tag[j] && p.weight[i] === q.weight[j]
            for (x, y) in zip((p.x..., p.v...), (q.x..., q.v...))
                exact && @test x[i] === y[j]
                particle = max(particle, abs(x[i] - y[j]))
            end
        end
    end
    errors = MPI.Allreduce([field, particle], max, comm)
    root && println(label, " max_field=", errors[1], " max_particle=", errors[2])
    @test maximum(errors) <= (exact ? 0.0 : (T === Float32 ? 256eps(T) : 128tolerance(T)))
end

function measure(f, label)
    MPI.Barrier(comm)
    m = @timed f()
    data = MPI.Allreduce([m.time, m.bytes, Sys.maxrss()], max, comm)
    root && println(label, " seconds=", data[1], " bytes=", Int(data[2]), " peak=", Int(data[3]))
    return m.value
end

function check_records(T, shape)
    first_step, second_step, alternate = paths(T, shape)
    a = measure(() -> build(T, shape, false), "setup")
    b = build(T, shape, false)
    load_mpi_checkpoint!(b, second_step)
    @test (b.time[], b.step[], b.last_dt[]) == (0.5, 2, h)
    scratch = MPI.bcast(root ? mktempdir() : "", 0, comm)
    for trial = 0:5
        measure(() -> load_mpi_checkpoint!(a, first_step), "load-$trial")
        @test (a.time[], a.step[], a.last_dt[]) == (0.375, 1, 0.375)
        measure(() -> step!(a, a.owners, h), "step-$trial")
        compare(a, b, "two ranks"; exact = true)
        measure(() -> implicit_em_diagnostics(a), "diagnostics-$trial")
        measure(() -> save_mpi_checkpoint(scratch, a), "save-$trial")
    end
    c = build(T, shape, false)
    load_mpi_checkpoint!(c, scratch)
    compare(a, c, "new checkpoint"; exact = true)
    load_mpi_checkpoint!(c, alternate; repartition = true)
    compare(a, c, "four to two"; exact = false)
    for st in (a, c)
        step!(st, st.owners, h / 2)
        implicit_em_diagnostics(st)
    end
    compare(a, c, "four to two after 1/16"; exact = false)
end

@testset failfast = true "Implicit EM pencil history" begin
    root && println("Julia ", VERSION, ", threads ", Threads.nthreads(), ", ranks ", ranks)
    for T in (Float32, Float64), shape in (CIC(), TSC(), PCS())
        root && println("Case ", T, " ", shape)
        if mode == "write" && ranks in (2, 4)
            write_records(T, shape)
        elseif mode == "check" && ranks == 2
            if root
                for dir in paths(T, shape)
                    name = joinpath(dir, "pencil_implicit_empic_manifest.ser")
                    println(basename(dir), " manifest SHA256 ", bytes2hex(sha256(read(name))))
                end
            end
            check_records(T, shape)
        else
            error("write needs two or four ranks, check needs two")
        end
    end
end
