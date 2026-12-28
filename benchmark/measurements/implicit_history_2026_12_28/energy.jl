using HybridPlasmaPIC, Test, LinearAlgebra
const H = HybridPlasmaPIC
const check_mpi = !isempty(ARGS) && ARGS[1] == "mpi"
const label = ARGS[2]
if check_mpi
    using MPI, PencilArrays, PencilFFTs
    ensure_mpi_initialized!()
    const comm = MPI.COMM_WORLD
end
const root = !check_mpi || MPI.Comm_rank(comm) == 0
const shape = check_mpi ? (3, 3, 3) : (3,)
const directory = check_mpi ? MPI.bcast(root ? mktempdir() : "", 0, comm) : mktempdir()
function note(x)
    if root
        println(x)
        flush(stdout)
    end
end
note((;
    VERSION,
    path = pathof(HybridPlasmaPIC),
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    check_mpi,
    label,
))
function build(kind; cold = true)
    n = shape
    ps = [ParticleSet{length(n),Float64}(cold && root ? prod(n) : 0; q, m = 1) for q in (-1, 1)]
    for p in ps
        for (i, I) in enumerate(CartesianIndices(n)), d in eachindex(n)
            cold && root && (p.x[d][i] = I[d] - 1)
        end
        fill!(p.weight, 1.0)
        fill!(p.v[2], p.q)
    end
    options = (c = 2, nonlinear_atol = 1e-10, nonlinear_rtol = 0)
    if kind == :spectral
        if check_mpi
            grid = distributed_fourier_grid(n, Float64.(n); process_grid = (1, 2))
            return distributed_implicit_empic(grid, ps; options...)
        end
        return ImplicitEMPICStepper(FourierGrid(n, Float64.(n)), CIC(), ps; options...)
    end
    g = YeeGrid(n, Float64.(n); boundaries = (:periodic,))
    return ImplicitYeeEMPICStepper(
        g,
        ps;
        kinematics = kind,
        shape = YeeTriangularCloud(0.5),
        options...,
    )
end
diagnose(st, kind) =
    kind == :spectral ? implicit_em_diagnostics(st) : implicit_yee_em_diagnostics(st)
save(st, dir) = check_mpi ? save_mpi_checkpoint(dir, st) : save_checkpoint(dir, st, st.owners)
load(st, dir) = check_mpi ? load_mpi_checkpoint!(st, dir) : load_checkpoint!(st, st.owners, dir)
function attempt(f)
    try
        f()
        return "accepted"
    catch e
        return sprint(showerror, e)
    end
end
function exercise(kind)
    dir = joinpath(directory, string(kind))
    st = build(kind)
    init!(st, st.owners)
    h = 1 / 4
    step!(st, st.owners, h)
    rep = kind == :relativistic ? st.last_report.solve : st.last_report
    @assert rep.delta_field > 0
    if kind != :relativistic
        # Unit-pair cold plasma with frequency sqrt(2).
        expected = -2h / (1 + h^2 / 2)
        @assert maximum(abs, parent(st.fields.E[2]) .- expected) < 128e-10
    end
    other = build(kind; cold = false)
    save(st, dir)
    load(other, dir)
    @assert all(isequal(parent(x), parent(y)) for (x, y) in zip(st.fields.E, other.fields.E))
    @assert isequal(other.time[], st.time[])
    note((;
        kind,
        field = Float64(rep.delta_field),
        iterations = rep.newton_iterations,
        residual = rep.initial_residual,
    ))
    if !check_mpi || MPI.Comm_rank(comm) == 1
        fill!(parent(st.fields.E[2]), 0)
    end
    check = attempt(() -> diagnose(st, kind))
    zero = attempt(() -> step!(st, st.owners, 0))
    savebad = attempt(() -> save(st, dir))
    loadbad = savebad == "accepted" ? attempt(() -> load(other, dir)) : "no publication"
    note((; kind, check, zero, savebad, loadbad))
    probe = build(kind)
    samples = zeros(12, 11)
    for idx = 1:11
        for p in probe.owners
            fill!(p.v[2], p.q)
        end
        foreach(a -> fill!(parent(a), 0), probe.fields.E)
        trial = @timed init!(probe, probe.owners)
        trial2 = @timed step!(probe, probe.owners, h)
        trial3 = @timed diagnose(probe, kind)
        trial4 = @timed save(probe, dir)
        trial5 = @timed load(other, dir)
        trial6 = @timed step!(other, other.owners, h / 2)
        samples[:, idx] =
            vcat([[t.time, t.bytes] for t in (trial, trial2, trial3, trial4, trial5, trial6)]...)
        @assert other.step[] == 2 && other.time[] == 3 / 8
    end
    data = check_mpi ? MPI.Allreduce(samples, max, comm) : samples
    for (k, name) in enumerate((:init, :step, :diagnostics, :save, :restore, :continue))
        seconds = sort(data[2k-1, 3:end])
        bytes = sort(data[2k, 3:end])
        note((;
            kind,
            name,
            milliseconds = seconds[5] * 1e3,
            allocated = Int(bytes[5]),
            samples = seconds,
        ))
    end
    peak = check_mpi ? MPI.Allreduce(Sys.maxrss(), max, comm) : Sys.maxrss()
    note((; kind, peak))
end
function tie(T)
    n = shape
    g =
        check_mpi ? distributed_fourier_grid(n, T.(n); process_grid = (2, 1)) :
        FourierGrid(n, T.(n))
    ps = [ParticleSet{length(n),T}(root ? 1 : 0; q = 1, m = 1)]
    fill!(only(ps).weight, 0)
    e = T(64) * eps(T)
    for x in only(ps).x
        fill!(x, one(T) / 2)
    end
    st =
        check_mpi ? distributed_implicit_empic(g, ps; nonlinear_rtol = 0) :
        ImplicitEMPICStepper(g, CIC(), ps; nonlinear_rtol = 0)
    fill!(parent(st.fields.E[2]), e)
    for sign in (1, 0, -1)
        fill!(only(ps).v[2], sign * eps(e) / 4)
        init!(st, ps)
        outcome = attempt(() -> step!(st, ps, one(T)))
        note((;
            T,
            sign,
            outcome,
            tol = e,
            step = st.step[],
            velocity = isempty(only(ps).v[2]) ? nothing : only(ps).v[2][1],
        ))
    end
end
for T in (Float64, Float32)
    tie(T)
end
for kind in (check_mpi ? (:spectral,) : (:spectral, :nonrelativistic, :relativistic))
    exercise(kind)
end
