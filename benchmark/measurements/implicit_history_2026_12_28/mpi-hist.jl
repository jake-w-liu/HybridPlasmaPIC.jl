using HybridPlasmaPIC, Test, PencilArrays, PencilFFTs, MPI, Serialization
ensure_mpi_initialized!()
const comm = MPI.COMM_WORLD
const root = MPI.Comm_rank(comm) == 0
const writer = ARGS[1] == "write"
const out = joinpath(@__DIR__, "mpi-hist90")
const N = (5, 5, 5)
const h = 3 / 8
const h2 = 1 / 8
function build(T, layout, load)
    grid = distributed_fourier_grid(N, T.(N ./ 2); process_grid = layout)
    ps = [ParticleSet{3,T}(load && root ? 4 : 0; q, m = 1) for q in (-1, 1)]
    if load && root
        for (j, p) in enumerate(ps)
            p.weight .= (1 / 8, 1 / 16, 1 / 16, 1 / 4)
            p.id .= (1:4) .+ 10j
            p.tag .= j
            for d = 1:3
                p.x[d] .= mod.(T.((0.01d, 0.33d, 0.8d, 1.2d)), T(2.5))
            end
        end
        ps[1].v[2] .= (-1, 0.25, 1.125, -3.25)
        ps[1].v[3] .= (1.5, 0.1, -0.75, 0.25)
    end
    opts = (
        c = 2,
        mobile = [true, false],
        reduce_turns = true,
        component_forcing = true,
        nonlinear_rtol = 0,
        nonlinear_atol = max(1e-10, 128eps(T)),
    )
    st = distributed_implicit_empic(grid, ps; opts...)
    fill!(parent(st.fields.E[3]), T(0.1))
    st
end
function digest(st)
    f = st.fields
    fields = map(copy, map(parent, (f.E..., f.B..., f.J..., f.Jraw..., f.rho_n, f.rho_np1)))
    particles =
        [(copy.(p.x), copy.(p.v), copy(p.weight), copy(p.id), copy(p.tag)) for p in st.owners]
    report = ntuple(i -> getfield(st.last_report, i), fieldcount(typeof(st.last_report)))
    return (; fields, particles, report, time = st.time[], step = st.step[], h = st.last_dt[])
end
function compare!(T, st, expected)
    d = digest(st)
    @test isequal(d, expected)
    @test d.step == 2 && d.time == h + h2
    implicit_em_diagnostics(st)
end
function recipe(T)
    dir = joinpath(out, string(T))
    path = joinpath(dir, "first")
    file = joinpath(dir, "expected-$(MPI.Comm_rank(comm))")
    st = build(T, (2, 1), writer)
    alt = build(T, (1, 2), false)
    if writer
        init!(st, st.owners)
        step!(st, st.owners, h)
        save_mpi_checkpoint(path, st)
        step!(st, st.owners, h2)
        serialize(file, digest(st))
        @test st.step[] == 2
    else
        expected = deserialize(file)
        load_mpi_checkpoint!(st, path)
        step!(st, st.owners, h2)
        compare!(T, st, expected)
        @test_throws "owned_ranges" load_mpi_checkpoint!(alt, path)
        load_mpi_checkpoint!(alt, path; repartition = true)
        step!(alt, alt.owners, h2)
        scratch = joinpath(dir, "alternate")
        save_mpi_checkpoint(scratch, alt)
        load_mpi_checkpoint!(st, scratch; repartition = true)
        d = digest(st)
        err = maximum(maximum(abs, a .- b) for (a, b) in zip(d.fields, expected.fields))
        for (a, b) in zip(d.particles, expected.particles)
            @test sort(a[4]) == sort(b[4])
            for (i, id) in enumerate(a[4])
                j = only(findall(==(id), b[4]))
                @test a[3][i] == b[3][j] && a[5][i] == b[5][j]
                for (x, y) in zip((a[1]..., a[2]...), (b[1]..., b[2]...))
                    err = max(err, abs(x[i] - y[j]))
                end
            end
        end
        err = MPI.Allreduce(err, max, comm)
        @test err <= 128max(1e-10, 128eps(T))
        root && println((; T, exact = true, alternate_error = err))
    end
    root && println((; writer, T, peak = Int(Sys.maxrss())))
    flush(stdout)
end
root && println((; VERSION, path = pathof(HybridPlasmaPIC), threads = Threads.nthreads(), writer))
@testset "Two fresh pencil layouts" begin
    for T in (Float64, Float32)
        recipe(T)
    end
end
