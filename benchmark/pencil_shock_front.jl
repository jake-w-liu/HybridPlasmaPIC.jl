# mpiexec -n 4 julia --threads=1 --project=ENV benchmark/pencil_shock_front.jl
# Early wall compression in the plane of case 41. Compare one pencil with
# direct and restarted runs on 2, 4 or 8 pencils. Pass "refined" to
# require the evolving field to trigger step doubling beyond level zero.
using HybridPlasmaPIC
import PencilArrays, PencilFFTs
using Random: Xoshiro
include("pencil_ranks.jl")

const H = HybridPlasmaPIC
const CELLS, BOX = (16, 8), (8.0, 4.0)
const INITIAL = 32 * prod(CELLS) # 32 upstream markers per cell on average.
const WEIGHT = prod(BOX) / INITIAL
const SEED = 20261226
const DT = 1 / 128
const SAVE, LAST = 8, 16 # The upstream drift travels one x cell in 16 steps.
const LIMIT = 1e-10 # Scaled pointwise error including every node and marker.
isempty(ARGS) || ARGS == ["refined"] || error("expected no arguments or refined")
const REFINED = !isempty(ARGS)
const FIELD_RTOL = REFINED ? 1e-9 : 1e-5 # The production case uses 1e-5.

stage(f, comm, name) = H._mpi_collective_stage(f, comm, "Hall front", name)

function plasma(comm)
    op = distributed_mixed_shock_operators((CELLS[1] + 1, CELLS[2]), BOX; comm)
    ps = ParticleSet{2,Float64}(MPI.Comm_rank(comm) == 0 ? INITIAL : 0)
    heat, drift = sqrt(0.5), 4.0 # Unit ion and electron beta, transverse upstream field.
    rng = Xoshiro(SEED)
    for i in eachindex(ps.id)
        ps.x[1][i], ps.x[2][i] = BOX[1] * rand(rng), BOX[2] * rand(rng)
        ps.v[1][i] = -drift + heat * randn(rng)
        ps.v[2][i], ps.v[3][i] = heat * randn(rng), heat * randn(rng)
        ps.weight[i] = WEIGHT
    end
    closed = OpenHallReservoir(0.0, 0.0, 0.0)
    inflow = OpenHallReservoir(1.0, drift, heat; tangent_spread = (heat, heat), weight = WEIGHT)
    B = ntuple(_ -> distributed_field(op), 3)
    fill!(parent(B[2]), 1.0)
    # Twice the cold-beam flux leaves room for finite temperature and carry.
    batch = ceil(Int, 2drift * DT * BOX[2] / WEIGHT)
    return distributed_mixed_hall_pic(
        op,
        HybridModel(IsothermalElectrons(0.5)),
        [ps],
        B;
        sources = ((closed, inflow),),
        targets = ((1.0, 0.0), (1.0, 0.0)),
        ion_boundary = (:specular, :absorbing),
        field_rtol = FIELD_RTOL,
        max_levels = 12,
        reservoir_seed = SEED + 1000,
        max_births = batch,
        max_particles = INITIAL + LAST * batch,
        max_draws = 100batch,
    )
end

# Only the observer reconstructs global arrays. Each value has a single
# owner. A separate integer count detects duplicate IDs.
function observe_state(sim, comm, k)
    st = mixed_hall_pic_state(sim)
    f, phase = st.fields, st.reservoir_phase
    fields = (f.n, f.pe, f.B..., f.E..., f.J..., f.ui...)
    issued = Int(only(phase.next_index)) - 1
    nodes = zeros(CELLS[1] + 1, CELLS[2], length(fields))
    slots, ions = zeros(Int, issued, 2), zeros(6, issued)
    stage(comm, "owners") do
        st.step == k && st.time == phase.elapsed == k * DT || error("clock at step $k")
        for (j, field) in enumerate(fields)
            tile = PencilArrays.global_view(field)
            for I in CartesianIndices(tile)
                nodes[I, j] = tile[I]
            end
        end
        ps = only(st.species)
        for (p, id) in enumerate(ps.id)
            i = Int(id)
            1 <= i <= issued && id == global_particle_id(i) || error("unexpected ID")
            iszero(ps.tag[p]) && ps.weight[p] == WEIGHT || error("unexpected tag or weight")
            slots[i, 1] += 1
            slots[i, 2] += Int(MPI.Comm_rank(comm))
            for (j, a) in enumerate((ps.x..., ps.v..., ps.weight))
                ions[j, i] = a[p]
            end
        end
    end
    MPI.Allreduce!(slots, +, comm)
    MPI.Allreduce!(ions, +, comm)
    MPI.Allreduce!(nodes, +, comm)
    live, owner = slots[:, 1], slots[:, 2]
    maximum(live) == 1 && sum(live) == st.totals.count || error("ion ownership at step $k")
    sum(live) * WEIGHT == st.totals.charge == st.totals.mass || error("inventory at step $k")
    # Independent trapezoidal x integral of the deposited density (periodic y).
    n = view(nodes, :, :, 1)
    integral = (sum(n) - (sum(n[1, :]) + sum(n[end, :])) / 2) * prod(BOX) / prod(CELLS)
    abs(integral - st.totals.charge) <= 64eps(integral) || error("charge at step $k")
    return (; phase, nodes, ions, live, owner)
end

function exchange(st, previous, current)
    r = st.report
    born, lost = last(r.born), last(r.exits)
    low, high = r.ion_wall
    iszero(first(r.born).count) && iszero(first(r.exits).count) || error("closed wall flux")
    iszero(high.contacts) && low.normal_impulse <= 0 || error("wall impulse")
    born.count == length(current.live) - length(previous.live) > 0 || error("issued IDs")
    sum(previous.live) + born.count == sum(current.live) + lost.count || error("ion balance")
    r.ion_before.kinetic + born.kinetic + r.kick_energy == st.totals.kinetic + lost.kinetic ||
        error("ion energy balance")
    for j = 1:3
        wall = j == 1 ? low.normal_impulse : 0
        supply = r.ion_before.momentum[j] + born.momentum[j] + r.kick_momentum[j]
        supply == st.totals.momentum[j] + lost.momentum[j] + wall || error("ion impulse")
    end
    moves = count(eachindex(previous.live)) do i
        previous.live[i] == current.live[i] == 1 && previous.owner[i] != current.owner[i]
    end
    flux(a) = (a.mass, a.charge, a.kinetic, a.momentum...)
    values = (flux(born)..., flux(lost)..., low.normal_impulse, r.kick_energy, r.kick_momentum...)
    discrete = (born.count, lost.count, low.contacts, r.reservoir_draws, r.field.controller.level)
    return (; discrete, values = collect(Float64, values), moves)
end

function scaled(a, b)
    axes(a) == axes(b) || error("array size changed")
    return maximum(i -> abs(a[i] - b[i]) / max(1.0, abs(b[i])), eachindex(b))
end

function compare(current, reference, k)
    current.live == reference.live && current.phase == reference.phase ||
        error("IDs or injection phase at step $k")
    return (scaled(current.nodes, reference.nodes), scaled(current.ions, reference.ions))
end

function evolve(comm, dir, path, reference = nothing)
    sim = plasma(comm)
    start = path == :restart ? SAVE : 0
    start > 0 && load_mpi_checkpoint!(sim, dir; repartition = true)
    previous = observe_state(sim, comm, start)
    rows = NamedTuple[(; state = previous, ledger = nothing)]
    errors = (0.0, 0.0, 0.0)
    if reference !== nothing
        errors = (compare(previous, reference[start+1].state, start)..., 0.0)
    end
    moves = contacts = births = 0
    levels, timings, allocated = Int[], Float64[], Float64[]
    for k = (start+1):LAST
        sample = observe(() -> step!(sim, DT), comm; samples = 1, warmup = false)
        current = observe_state(sim, comm, k)
        ledger = exchange(mixed_hall_pic_state(sim), previous, current)
        if reference === nothing
            k == SAVE && save_mpi_checkpoint(dir, sim)
            push!(rows, (; state = current, ledger))
        else
            expected = reference[k+1]
            ledger.discrete == expected.ledger.discrete || error("event counts at step $k")
            nodal, ion = compare(current, expected.state, k)
            flux = scaled(ledger.values, expected.ledger.values)
            errors = map(max, errors, (nodal, ion, flux))
        end
        moves += ledger.moves
        births += ledger.discrete[1]
        contacts += ledger.discrete[3]
        push!(levels, ledger.discrete[5])
        if k > SAVE + 1 # Same seven steps for all layouts, after the first resumed step.
            push!(timings, sample.ms)
            push!(allocated, sample.kb)
        end
        previous = current
    end
    ranks = Int(MPI.Comm_size(comm))
    nodes = previous.nodes
    wall_n = sum(nodes[1, :, 1]) / CELLS[2]
    wall_by = sum(nodes[1, :, 4]) / CELLS[2]
    show_row(
        comm;
        path,
        ranks,
        steps = (start + 1, LAST),
        births,
        contacts,
        moves,
        field_rtol = FIELD_RTOL,
        levels = extrema(levels),
        wall_n,
        wall_by,
        errors,
        median_ms = sort(timings)[cld(end, 2)],
        max_kb = maximum(allocated),
        peak_rss_bytes = MPI.Allreduce(Int(Sys.maxrss()), max, comm),
    )
    contacts > 0 && wall_n > 1 && wall_by > 1 || error("no wall compression")
    REFINED && maximum(levels) == 0 && error("no field refinement")
    ranks == 1 || moves > 0 || error("no surviving ion changed owner")
    maximum(errors) <= LIMIT || error("rank-dependent evolution")
    return rows
end

MPI.Init()
world = MPI.COMM_WORLD
MPI.Comm_size(world) in (2, 4, 8) || error("launch on 2, 4 or 8 ranks")
root = MPI.Comm_rank(world) == 0
directory = MPI.bcast(root ? mktempdir() : nothing, world)
try
    # The one-rank run uses a separate communicator. Propagate a local
    # error before the other ranks begin the distributed trajectory.
    reference = stage(world, "one-rank reference") do
        root ? evolve(MPI.COMM_SELF, directory, :baseline) : nothing
    end
    trajectory = MPI.bcast(reference, world)
    evolve(world, directory, :direct, trajectory)
    evolve(world, directory, :restart, trajectory)
finally
    root && rm(directory; recursive = true)
end
