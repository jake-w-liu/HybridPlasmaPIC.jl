# The helical wave of Case 48 on 2, 4 or 8 MPI ranks. The transverse
# dimensions hold separate collision cells and independent Philox streams.
# Eight ranks require a 4×4×2 mesh. Append ywide after the marker count
# to repeat this same grid on two or four ranks.
#   mpiexec -n 2 julia -t1 --project=ENV benchmark/pencil_hybrid_collision_order.jl direct
#   mpiexec -n 2 julia -t1 --project=ENV benchmark/pencil_hybrid_collision_order.jl joined
#   mpiexec -n 2 julia -t1 --project=ENV benchmark/pencil_hybrid_collision_order.jl opening 8192
# Optionally append the number of markers of each species per x slice.
# Each seed's eight complex observations and whole-run costs go to stdout.
using HybridPlasmaPIC, PencilFFTs
include("pencil_ranks.jl")
include("../validation/48_collision_split_order/run.jl")

const WAVE = _SPLIT_FAMILIES.hybrid
const CELLS = (_SPLIT_SETTING.cells, 2, 4)
const LENGTHS = (2π / WAVE.k, 2π, 2π)
const PER_SLICE = 4096

function wave_ions(grid, per_slice)
    comm = grid.fft.comm
    rank, ranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    per_cell = per_slice ÷ prod(Base.tail(grid.n))
    per_cell > 0 && per_cell * prod(Base.tail(grid.n)) == per_slice ||
        error("each transverse cell must get the same positive marker count")
    # Interleave owners before init! so that initialization has to collect
    # the markers of each physical collision cell from several ranks.
    ids = (rank+1):ranks:(per_cell*prod(grid.n))
    (; q, m, density) = _SPLIT_IONS
    return map(1:2) do a
        ps = ParticleSet{3,Float64}(length(ids); q = q[a], m = m[a])
        for (i, j) in enumerate(ids)
            cell = CartesianIndices(grid.n)[cld(j, per_cell)]
            for d = 1:3
                ps.x[d][i] = (cell[d] - 0.5) * grid.dx[d]
            end
            if a == 1
                angle = WAVE.k * ps.x[1][i]
                ps.v[2][i] = _SPLIT_SETTING.amplitude * cos(angle)
                ps.v[3][i] = _SPLIT_SETTING.amplitude * sin(angle)
            end
            ps.weight[i] = density * prod(grid.dx) / per_cell
            ps.id[i] = global_particle_id(j; species = a)
        end
        ps
    end
end

function wave_model(grid, per_slice, run, intervals, seed, policy)
    ions = wave_ions(grid, per_slice)
    inner = distributed_hybrid(grid, ions, HybridModel(IsothermalElectrons(0.1)); shape = CIC())
    fill!(parent(inner.fields.B[1]), 1.0)
    return distributed_collisional_hybrid(
        inner,
        ions;
        dt = maximum(intervals),
        step_policy = run.two_sided ? :variable : :fixed,
        split = run.two_sided ? policy : :field_then_coulomb,
        collision_seed = seed,
        coulomb_log = _split_logarithm(:hybrid, _SPLIT_SETTING.rate, 1.0),
        epsilon0 = 1,
        weight_to_number = 1,
        u_floor = 1.0,
        run.angle_law,
    )
end

# Project only the (k,0,0) wave. In the linearized problem the two
# transverse CIC factors are one for this mode. Its generator is exactly
# the one in Case 48. The simulation retains transverse particle motion.
function wave_amplitude(model)
    grid = model.g
    _, y, z = map(PencilArrays.global_view, model.inner.fields.B)
    sample = sum(CartesianIndices(y)) do cell
        (y[cell] + im * z[cell]) * cis(-WAVE.k * (cell[1] - 1) * grid.dx[1])
    end
    total = MPI.Allreduce(sample, +, grid.fft.comm)
    return total / prod(grid.n) / _SPLIT_SETTING.amplitude
end

function wave_history(grid, per_slice, run, step, seed, policy)
    intervals = step .* run.pattern
    model = wave_model(grid, per_slice, run, intervals, seed, policy)
    init!(model, model.species)
    return map(_SPLIT_SETTING.times) do time
        total = round(Int, time / step)
        total * step == time && total % length(intervals) == 0 || error("partial pattern")
        for i = (model.source_count+1):total
            step!(model, model.species, intervals[mod1(i, length(intervals))]; NB = 4)
        end
        model.source_count == model.inner.step[] == total &&
            model.source_time == model.inner.time[] &&
            model.source_time ≈ time || error("wave and source clocks differ")
        wave_amplitude(model)
    end
end

# Seed indices follow the original four serial families, even when this job
# measures only the hybrid split. The Philox draws differ from serial Xoshiro.
function wave_ensemble(grid, per_slice, policy, name, run, step, seeds)
    comm = grid.fft.comm
    trajectories = map(seeds) do seed
        MPI.Barrier(comm)
        sample = @timed wave_history(grid, per_slice, run, step, seed, policy)
        seconds, gc, bytes = slowest_sample(sample, comm)
        peak = MPI.Allreduce(Int(Sys.maxrss()), max, comm)
        show_row(comm; name, step, seed, seconds, gc, bytes, peak, history = sample.value)
        sample.value
    end
    return stack(trajectories)
end

function wave_order(grid, per_slice, policy)
    comm = grid.fft.comm
    model = if policy === :coulomb_boris_coulomb
        :pencil_boris
    elseif policy === :coulomb_joined_boris_coulomb
        :pencil_joined_boris
    else
        :pencil_joined
    end
    (; rate, times, seeds) = _SPLIT_SETTING
    reference = _split_reference(:hybrid, WAVE.k, grid.dx[1], rate, times)
    rows, table = Any[], Any[]
    offset = 0
    for family in keys(_SPLIT_FAMILIES), name in _SPLIT_FAMILIES[family].runs
        run = _SPLIT_RUNS[name]
        start = offset
        offset += seeds * length(run.steps)
        family === :hybrid || continue
        histories = map(eachindex(run.steps)) do index
            first = start + (index - 1) * seeds
            ids = (first+1):(first+seeds)
            wave_ensemble(grid, per_slice, policy, name, run, run.steps[index], ids)
        end
        metrics, errors = _split_rows(:hybrid, name, run, histories, reference; model)
        append!(rows, metrics)
        append!(table, errors)
    end
    for (family, name, step, error, standard_error) in table
        show_row(comm; family, name, step, error, standard_error)
    end
    passed = 0
    for (metric, value, expected, kind, delta, limit) in rows
        pass = isfinite(delta) && delta <= limit
        show_row(comm; metric, value, expected, kind, delta, limit, pass)
        passed += pass
    end
    length(table) == 11 && passed == length(rows) == 10 ||
        error("distributed hybrid wave passed $passed of 10 checks")
end

function main(args)
    1 <= length(args) <= 3 &&
        args[1] in ("direct", "joined", "opening") &&
        (length(args) < 3 || args[3] == "ywide") ||
        error("expected direct, joined or opening, then optional markers per x slice and ywide")
    policy = if args[1] == "opening"
        :coulomb_joined_boris_coulomb
    elseif args[1] == "direct"
        :coulomb_boris_coulomb
    else
        :coulomb_field_coulomb
    end
    per_slice = length(args) >= 2 ? parse(Int, args[2]) : PER_SLICE
    comm = MPI.COMM_WORLD
    ranks = MPI.Comm_size(comm)
    ranks in (2, 4, 8) || error("launch 2, 4 or 8 MPI ranks")
    # Pencil transposes require both process-grid dimensions to fit y.
    # Keep the same x mode, volume and eight collision cells per slice.
    wide = ranks == 8 || length(args) == 3
    cells = wide ? (CELLS[1], CELLS[3], CELLS[2]) : CELLS
    process_grid = ranks == 8 ? (4, 2) : (2, ranks ÷ 2)
    show_row(
        comm;
        julia = VERSION,
        threads = Threads.nthreads(),
        mpi = pkgversion(MPI),
        pencils = pkgversion(PencilArrays),
        fft = pkgversion(PencilFFTs),
        ranks,
        process_grid,
        cells,
        per_slice,
        policy,
    )
    grid = distributed_fourier_grid(cells, LENGTHS; comm, process_grid)
    wave_order(grid, per_slice, policy)
end

if abspath(PROGRAM_FILE) == @__FILE__
    MPI.Init()
    main(ARGS)
end
