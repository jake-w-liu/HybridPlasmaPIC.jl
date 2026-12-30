# From the active HybridPlasmaPIC checkout, use Julia >=1.13, --threads=1,0,
# OPENBLAS_NUM_THREADS=1 and a prepared CPU, MPI or NVIDIA project.
# ARGS = cpu|mpi|cuda  n_sub  shape_order       (shape_order 0 selects all)
# MPI uses 2, 4 or 8 single-host ranks and the same local temporary directory.
module ImplicitSheetCost3D
using HybridPlasmaPIC, LinearAlgebra, Test

@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert length(ARGS) == 3
const BACKEND, COUNT, ORDER = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3])
@assert BACKEND in ("cpu", "mpi", "cuda") && ORDER in 0:3
const PENCILS = BACKEND == "mpi"
const GPU = BACKEND == "cuda"
@assert COUNT in (1, 2, 4) && (BACKEND != "cpu" || COUNT == 1)
if PENCILS
    import MPI, PencilArrays, PencilFFTs
    ensure_mpi_initialized!()
    const COMM = MPI.COMM_WORLD
    const RANK, RANKS = Int(MPI.Comm_rank(COMM)), Int(MPI.Comm_size(COMM))
    @assert RANKS in (2, 4, 8)
    largest(x) = MPI.Allreduce(x, max, COMM)
    total(x) = MPI.Allreduce(x, +, COMM)
    barrier() = MPI.Barrier(COMM)
    tempfolder() = MPI.bcast(RANK == 0 ? mktempdir() : "", 0, COMM)
    function fullfield(x)
        g = PencilArrays.global_view(x)
        out = zeros(CELLS)
        for I in CartesianIndices(g)
            out[I] = g[I]
        end
        total(out)
    end
else
    @assert !any(m.Initialized() for (k, m) in Base.loaded_modules if k.name == "MPI")
    const RANK, RANKS = 0, 1
    largest(x) = x
    total(x) = x
    barrier() = nothing
    tempfolder() = mktempdir()
    fullfield(x) = x
end
if GPU
    import CUDA
    CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA hardware and cuFFT required")
    CUDA.allowscalar(false)
    @show CUDA.name(CUDA.device()) pkgversion(CUDA)
    finish() = CUDA.synchronize()
    resident(x::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(x)
    resident(p::ParticleSet{3,T}) where {T} = ParticleSet{3,T}(
        map(resident, p.x),
        map(resident, p.v),
        resident(p.weight),
        resident(p.id),
        resident(p.tag),
        p.q,
        p.m,
    )
else
    finish() = nothing
end
function record(row)
    RANK == 0 && println(row)
    flush(stdout)
end
const REPO = dirname(dirname(pathof(HybridPlasmaPIC)))
@assert realpath(REPO) == realpath(pwd())
include(joinpath(REPO, "benchmark", "support", "implicit_spectral_sheet.jl"))
const CELLS, BOX = (3, 33, 5), (1.5, L, 2.5)
const N, P = CELLS[2], 64 * CELLS[2]
const RAILS, AREA = CELLS[1] * CELLS[3], BOX[1] * BOX[3]
const SOLVES, H = 16, 1 / 16
const DT, MACROS = H * COUNT, SOLVES ÷ COUNT
const ATOL = GPU ? 64eps() : 1e-12
const LABELS = centers(P)

function setup(order)
    count = RAILS * P
    mine = (RANK+1):RANKS:count
    rows = [ParticleSet{3,Float64}(length(mine); q, m = 1) for q in (-1, 1)]
    for (j, ps) in enumerate(rows), (i, id) in enumerate(mine)
        rail, layer = fldmod1(id, P)
        z, x = fldmod1(rail, CELLS[1])
        ps.x[1][i] = (x - 0.5) / 2
        ps.x[2][i] = LABELS[layer]
        ps.x[3][i] = (z - 0.5) / 2
        j == 1 && (ps.v[2][i] = velocity(LABELS[layer]))
        ps.weight[i] = L / (4P)
        ps.id[i] = id + (j - 1) * count
        ps.tag[i] = layer
    end
    shape = SHAPES[order]
    if GPU
        return init!(
            cuda_implicit_empic(
                CELLS,
                BOX,
                map(resident, rows);
                dt = DT,
                n_sub = COUNT,
                shape,
                c = 2,
                mobile = (true, false),
                nonlinear_atol = ATOL,
            ),
        )
    end
    args = (; mobile = [true, false], c = 2, nonlinear_rtol = 0, nonlinear_atol = ATOL, memory = 5)
    if PENCILS
        g = distributed_fourier_grid(CELLS, BOX; process_grid = (2, RANKS ÷ 2))
        st = distributed_implicit_empic(g, rows; shape, n_sub = COUNT, args...)
    else
        st = ImplicitEMPICStepper(FourierGrid(CELLS, BOX), shape, rows; args...)
    end
    init!(st, rows)
end
advance(st) = GPU ? step!(st; dt = DT) : step!(st, st.owners, DT)
diagnose(st) = GPU ? cuda_implicit_em_host_diagnostics(st) : implicit_em_diagnostics(st, st.owners)
function write_state(st, path)
    PENCILS && return save_mpi_checkpoint(path, st)
    GPU ? save_checkpoint(path, st) : save_checkpoint(path, st, st.owners)
end
function read_state(st, path)
    PENCILS && return load_mpi_checkpoint!(st, path)
    GPU ? load_checkpoint!(st, path) : load_checkpoint!(st, st.owners, path)
end
function history(st)
    GPU && return cuda_implicit_em_host_snapshot(st)
    f, r = st.fields, st.last_report
    return (
        map(parent, (f.E..., f.B..., f.J..., f.Jraw..., f.rho_np1, f.rho_n)),
        map(p -> (p.x, p.v, p.weight, p.id, p.tag, p.q, p.m), st.owners),
        st.time[],
        st.step[],
        st.last_dt[],
        ntuple(i -> getfield(r, i), fieldcount(typeof(r))),
    )
end

function endpoint(st, d, i)
    if GPU
        s, r = history(st), d.latest
        @test d.step == s.step == i && d.time == s.time == i * DT
        @test sum(d.defects) == r.work[1] + r.work[5]
        if COUNT > 1
            @test d.n_sub == COUNT && d.substep_dt == H
            @test d.interval === (start = (i - 1) * DT, prior = i - 1, dt = DT)
        end
        @test maximum((r.gauss, r.magnetic_divergence, r.continuity)) <= 256eps()
        @test maximum((r.velocity, r.ampere, r.faraday)) <= ATOL
        return s.fields, s.fields.rho, s.opening.fields.rho, s.species, r.work
    end
    r = d.last_report
    @test st.time[] == i * DT && st.step[] == i && st.last_dt[] == DT
    @test d.current_time_offset == -H / 2 && r.dt == H
    @test d.particle_charge == 0 && r.energy_change == sum(r.defects)
    @test maximum((r.gauss, r.magnetic_divergence, r.continuity)) <= 256eps()
    @test maximum((r.velocity_residual, r.electric_residual, r.magnetic_residual)) <= ATOL
    work = (r.delta_kinetic, r.particle_work, r.raw_work, r.current_work, r.delta_field)
    return st.fields, st.fields.rho_np1, st.fields.rho_n, st.owners, work
end

# The independent one-dimensional line solution has zero transverse fields,
# but the constraint checks retain numerical transverse derivatives everywhere.
function derivative(n, side)
    [i == j ? 0.0 : (π / side) * cospi(i - j) / sinpi((i - j) / n) for i = 1:n, j = 1:n]
end
const D = map(derivative, CELLS, BOX)
function divergence(F)
    out = zeros(CELLS)
    for I in CartesianIndices(out), axis = 1:3, j = 1:CELLS[axis]
        J = CartesianIndex(ntuple(k -> k == axis ? j : I[k], 3))
        out[I] += D[axis][I[axis], j] * F[axis][J]
    end
    out
end
function check(st, d, i, ref, prior, goal)
    f, rho0, before0, rows, work0 = endpoint(st, d, i)
    work = Float64.(work0) ./ AREA
    @test maximum(abs, work .- ref.work) <= 256 * ATOL
    projection = work[3] - work[4]
    @test sign(projection) == sign(ref.work[3] - ref.work[4])
    E, B, J, raw = map(x -> map(fullfield, x), (f.E, f.B, f.J, f.Jraw))
    rho, before = fullfield(rho0), fullfield(before0)
    err = maximum(x -> maximum(abs, x), (E[1], E[3], B..., J[1], J[3], raw[1], raw[3]))
    line(x) = reshape(x, 1, N, 1)
    for (field, target) in
        zip((E[2], rho, before, J[2], raw[2]), (ref.e, ref.rho, prior, ref.j, ref.raw))
        err = max(err, maximum(abs, field .- line(target)))
    end
    gauss = maximum(abs, divergence(E) - rho)
    continuity = maximum(abs, rho - before + H * divergence(J))
    raw_error = maximum(abs, rho - before + H * divergence(raw))
    @test max(gauss, maximum(abs, divergence(B)), continuity) <= 256eps()
    count = P * RAILS
    ids = zeros(Int, 2count)
    selected = zeros(count, 2)
    for (j, ps) in enumerate(rows), k in eachindex(ps.id)
        id = Int(ps.id[k])
        label = id - (j - 1) * count
        if !(1 <= label <= count)
            err = Inf
            continue
        end
        ids[id] += 1
        rail, layer = fldmod1(label, P)
        z, x = fldmod1(rail, CELLS[1])
        initial = LABELS[layer]
        y = initial + rem(ps.x[2][k] - initial, L, RoundNearest)
        u = ps.v[2][k]
        0 <= ps.x[2][k] < L || (err = Inf)
        err = max(
            err,
            abs(ps.x[1][k] - (x - 0.5) / 2),
            abs(ps.x[3][k] - (z - 0.5) / 2),
            abs(ps.v[1][k]),
            abs(ps.v[3][k]),
            abs(ps.weight[k] - L / (4P)),
            abs(Int(ps.tag[k]) - layer),
            abs(y - (j == 1 ? ref.x[layer] : initial)),
            abs(u - (j == 1 ? ref.v[layer] : 0.0)),
        )
        if j == 1
            selected[id, 1] = y
            selected[id, 2] = u
        end
    end
    @test all(==(1), total(ids))
    err = largest(err)
    @test err <= 256 * ATOL
    selected = total(selected)
    x, v = selected[:, 1], selected[:, 2]
    @test abs(sum(E[2]) / length(E[2]) - sum(x - repeat(LABELS, RAILS)) / count) < 256 * ATOL
    errs = if i == MACROS
        @test maximum(x) > L
        @test raw_error > 1e-6
        values = (
            rms(x - repeat(goal[1], RAILS)),
            rms(v - repeat(goal[2], RAILS)),
            rms(E[2] .- line(goal[3])),
            rms(rho .- line(goal[4])),
        )
        @test maximum(values) < 0.002
        values
    end
    (; errs, err, gauss, continuity, raw_error, projection)
end

# Reference, snapshots and all correctness checks remain outside timed blocks.
# Per-rank clocks bracket the operation and device synchronization only.
function measured(f)
    finish()
    barrier()
    cost = @timed begin
        result = f()
        finish()
        result
    end
    return cost.value,
    (;
        wall = largest(cost.time),
        max_host_bytes = largest(cost.bytes),
        sum_host_bytes = total(cost.bytes),
    )
end
function references(order)
    op = operators(N, order, LABELS)
    solution = (; x = LABELS, v = velocity.(LABELS), rho = op.rho(LABELS))
    refs = map(1:SOLVES) do t
        prior = solution.rho
        solution = discrete(op, solution.x, solution.v, H)
        (; solution, prior)
    end
    refs, continuum(N, LABELS)
end
function trial(order, rep, folder, refs, goal)
    path = joinpath(folder, "order-$order-run-$rep")
    GC.gc()
    st, build = measured(() -> setup(order))
    _, solve = measured() do
        for _ = 1:MACROS
            advance(st)
        end
    end
    d, diagnostics = measured(() -> diagnose(st))
    ref = last(refs)
    metrics = check(st, d, MACROS, ref.solution, ref.prior, goal)
    _, write_cost = measured(() -> write_state(st, path))
    other = setup(order)
    _, read_cost = measured(() -> read_state(other, path))
    @test isequal(history(other), history(st))
    advance(st)
    advance(other)
    @test isequal(history(other), history(st))
    peak_rank_rss = largest(Int(Sys.maxrss()))
    barrier()
    if rep > 0
        record((;
            BACKEND,
            RANKS,
            COUNT,
            order,
            rep,
            metrics,
            build,
            solve,
            diagnostics,
            write_cost,
            read_cost,
            peak_rank_rss,
        ))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    record((;
        VERSION,
        REPO,
        cpu = Sys.CPU_NAME,
        BACKEND,
        RANKS,
        COUNT,
        CELLS,
        BOX,
        load = P * RAILS,
        DT,
        SOLVES,
        ATOL,
        hardware_threads = Sys.CPU_THREADS,
    ))
    @testset "Three-dimensional nonlinear cold sheet" begin
        folder = tempfolder()
        for order in (ORDER == 0 ? (1, 2, 3) : (ORDER,))
            @testset "cardinal order $order" begin
                record((; order, phase = :reference))
                refs, goal = references(order)
                st = setup(order)
                record((; order, phase = :initial, peak = Sys.maxrss()))
                for i = 1:MACROS
                    advance(st)
                    r = refs[i*COUNT]
                    metrics = check(st, diagnose(st), i, r.solution, r.prior, goal)
                    record((; order, i, metrics, peak = Sys.maxrss()))
                end
                for rep = 0:3
                    trial(order, rep, folder, refs, goal)
                end
            end
        end
        barrier()
    end
end
end
