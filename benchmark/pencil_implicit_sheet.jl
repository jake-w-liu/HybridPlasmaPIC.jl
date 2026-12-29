# Run with 2, 4 or 8 CPU ranks. The optional argument serial3d selects
# the Cartesian serial reference with the same three-dimensional loading.
module PencilSheet
using HybridPlasmaPIC, LinearAlgebra, Test
const SERIAL = ARGS == ["serial3d"]
const ATOL = 1e-12
SERIAL || isempty(ARGS) || error("choose serial3d or launch with 2, 4 or 8 ranks")
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
if SERIAL
    const RANK, RANKS = 0, 1
    largest(x) = x
    total(x) = x
    view_global(x) = x
else
    import MPI, PencilArrays, PencilFFTs
    ensure_mpi_initialized!()
    const COMM = MPI.COMM_WORLD
    const RANK = Int(MPI.Comm_rank(COMM))
    const RANKS = Int(MPI.Comm_size(COMM))
    @assert RANKS in (2, 4, 8)
    largest(x) = MPI.Allreduce(x, max, COMM)
    total(x) = MPI.Allreduce(x, +, COMM)
    view_global(x) = PencilArrays.global_view(x)
end

function record(row)
    RANK == 0 && println(row)
    flush(stdout)
end
include("support/implicit_spectral_sheet.jl")

const NX = 3
const NZ = 5
const AREA = NX * NZ / 4
function make(n, order, a, tol)
    cells = (NX, n, NZ)
    box = (NX / 2, L, NZ / 2)
    count = length(a) * NX * NZ
    mine = (RANK+1):RANKS:count
    rows = [ParticleSet{3,Float64}(length(mine); q, m = 1) for q in (-1, 1)]
    for (j, ps) in enumerate(rows), (i, id) in enumerate(mine)
        line, layer = fldmod1(id, length(a))
        z, x = fldmod1(line, NX)
        ps.x[1][i] = (x - 0.5) / 2
        ps.x[2][i] = a[layer]
        ps.x[3][i] = (z - 0.5) / 2
        j == 1 && (ps.v[2][i] = velocity(a[layer]))
        ps.weight[i] = L / (4length(a))
        ps.id[i] = id + (j - 1) * count
        ps.tag[i] = layer
    end
    args = (; mobile = [true, false], c = 2, nonlinear_rtol = 0, nonlinear_atol = tol, memory = 5)
    if SERIAL
        st = ImplicitEMPICStepper(FourierGrid(cells, box), SHAPES[order], rows; args...)
    else
        grid = distributed_fourier_grid(cells, box; process_grid = (2, RANKS ÷ 2))
        st = distributed_implicit_empic(grid, rows; shape = SHAPES[order], args...)
    end
    return init!(st, rows)
end

# Compare each local field and each routed marker to the independent line
# solution. Extract the first transverse line by ID only for the RMS study.
function check(st, op, ref, step, h, tol)
    d = implicit_em_diagnostics(st, st.owners)
    r = d.last_report
    @test st.time[] == step * h && st.step[] == step && d.current_time_offset == -h / 2
    @test d.particle_charge == 0 && r.energy_change == sum(r.defects)
    @test maximum((r.gauss, r.magnetic_divergence, r.continuity)) <= 256eps()
    @test maximum((r.velocity_residual, r.electric_residual, r.magnetic_residual)) <= tol
    work =
        Float64.((r.delta_kinetic, r.particle_work, r.raw_work, r.current_work, r.delta_field)) ./
        AREA
    @test maximum(abs, work .- ref.work) <= 256tol
    @test sign(work[3] - work[4]) == sign(ref.work[3] - ref.work[4])
    n, p = op.n, length(op.a)
    f = st.fields
    inactive = (f.E[1], f.E[3], f.B..., f.J[1], f.J[3], f.Jraw[1], f.Jraw[3])
    err = maximum(x -> maximum(abs, parent(x)), inactive)
    line = zeros(n, 10)
    for (k, b) in enumerate((f.E[2], f.rho_np1, f.J[2], f.Jraw[2]))
        data = view_global(b)
        target = (ref.e, ref.rho, ref.j, ref.raw)[k]
        for I in CartesianIndices(data)
            err = max(err, abs(data[I] - target[I[2]]))
            I[1] == I[3] == 1 && (line[I[2], k] = data[I])
        end
    end
    # Even a tiny transverse component can have a derivative large enough
    # to matter at the absolute Gauss limit. Differentiate in all three
    # directions at the first line, using the physical Fourier lengths.
    for (k, b) in enumerate((f.B[2], f.rho_n))
        data = view_global(b)
        for I in CartesianIndices(data)
            I[1] == I[3] == 1 && (line[I[2], 4+k] = data[I])
        end
    end
    for (axis, side) in ((1, NX), (3, NZ)), (k, fields) in enumerate((f.E, f.B, f.J, f.Jraw))
        data = view_global(fields[axis])
        for I in CartesianIndices(data)
            I[4-axis] == 1 && I[axis] != 1 || continue
            delta = 1 - I[axis]
            weight = (2π / side) * cospi(delta) / sinpi(delta / side)
            line[I[2], 6+k] += weight * data[I]
        end
    end
    line = total(line)
    divE = op.D * line[:, 1] + line[:, 7]
    divB = op.D * line[:, 5] + line[:, 8]
    divJ = op.D * line[:, 3] + line[:, 9]
    divraw = op.D * line[:, 4] + line[:, 10]
    change = line[:, 2] - line[:, 6]
    gauss = maximum(abs, divE - line[:, 2])
    @test gauss <= 256eps()
    @test maximum(abs, divB) <= 256eps()
    @test maximum(abs, change + h * divJ) <= 256eps()
    raw_error = maximum(abs, change + h * divraw)
    transverse = maximum(abs, line[:, 7])
    count = p * NX * NZ
    ids = zeros(Int, 2count)
    selected = zeros(p, 2)
    for (j, ps) in enumerate(st.owners), i in eachindex(ps.id)
        id = Int(ps.id[i])
        ids[id] += 1
        rail, layer = fldmod1(id - (j - 1) * count, p)
        z, x = fldmod1(rail, NX)
        initial = op.a[layer]
        y = initial + rem(ps.x[2][i] - initial, L, RoundNearest)
        u = ps.v[2][i]
        err = max(
            err,
            abs(ps.x[1][i] - (x - 0.5) / 2),
            abs(ps.x[3][i] - (z - 0.5) / 2),
            abs(ps.v[1][i]),
            abs(ps.v[3][i]),
            abs(ps.weight[i] - L / (4p)),
            abs(Int(ps.tag[i]) - layer),
            abs(y - (j == 1 ? ref.x[layer] : initial)),
            abs(u - (j == 1 ? ref.v[layer] : 0.0)),
        )
        if j == 1 && rail == 1
            selected[layer, 1] = y
            selected[layer, 2] = u
        end
    end
    @test all(==(1), total(ids))
    selected = total(selected)
    discrepancy = largest(err)
    @test discrepancy <= 256tol
    return (;
        x = selected[:, 1],
        v = selected[:, 2],
        e = line[:, 1],
        rho = line[:, 2],
        j = line[:, 3],
        raw = line[:, 4],
        work,
        discrepancy,
        gauss,
        transverse,
        raw_error,
    )
end

function run(n, order, a, steps; op, tol = ATOL)
    st = make(n, order, a, tol)
    h = 1 / steps
    ref = (; x = a, v = velocity.(a))
    error = raw_error = seconds = gauss = transverse = 0.0
    bytes = 0
    local final
    for i = 1:steps
        cost = @timed step!(st, st.owners, h)
        seconds += cost.time
        bytes += cost.bytes
        before = ref
        ref = discrete(op, before.x, before.v, h)
        final = check(st, op, ref, i, h, tol)
        error = max(error, final.discrepancy)
        if i == 1 && steps == 4
            @test maximum(abs, final.v + ref.v - 2before.v) > 0.01
            @test abs(sum(final.e) / n) > 0.01
        end
        raw_error = max(raw_error, final.raw_error)
        gauss = max(gauss, final.gauss)
        transverse = max(transverse, final.transverse)
    end
    @test maximum(final.x) > L && raw_error > 1e-5
    @test abs(sum(final.e) / n - sum(final.x - a) / length(a)) < 256tol
    record((;
        order,
        steps,
        tol,
        raw_error,
        gauss,
        transverse,
        defect = final.work[3] - final.work[4],
        error,
        seconds = largest(seconds),
        bytes = largest(bytes),
        peak = largest(Int(Sys.maxrss())),
    ))
    return final
end

record((; VERSION, RANKS, path = pathof(HybridPlasmaPIC)))
@testset "Cold sheets on $RANKS CPU ranks" begin
    for order = 1:3
        @testset "order $order" begin
            time_study(order)
        end
    end
end
end
