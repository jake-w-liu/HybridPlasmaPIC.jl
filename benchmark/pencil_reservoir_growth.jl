# Run on 2, 4 or 8 ranks on one host. BATCH is a power of two, by default 256.
#   mpiexec -n 4 julia --threads=1 --project=ENV benchmark/pencil_reservoir_growth.jl [BATCH]
# Time the native mixed Hall source, its rejected steps and a checkpoint trip through half
# the ranks. See docs/DISTRIBUTED_MIXED_HALL_PIC.md for the measured byte counts.
using HybridPlasmaPIC
import PencilArrays, PencilFFTs
using Random: Xoshiro
include("pencil_ranks.jl")

const H = HybridPlasmaPIC
const PENCIL = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
const BATCH = isempty(ARGS) ? 256 : parse(Int, only(ARGS))
const SEED = UInt64(20261226)
const DT = 1 / 64
const SAVE_STEP, LAST_STEP = 4, 8
const SAMPLES = 3
const NX = 8 # Eight cells give nine x nodes, enough for the eight-rank FFT transpose.

# Unit normal drift in a unit box keeps even the first birth inside throughout the run.
# One ion in the first interval, then BATCH + 1/2 per interval. The saved carry is 1/2.
issued(k) = iszero(k) ? 0 : 1 + (k - 1) * BATCH + (k - 1) ÷ 2
beam_id(i) = global_particle_id(i; species = 7)
columns(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
row_bytes(ps) = sum(sizeof ∘ eltype, columns(ps))
stage(f, comm, name) = H._mpi_collective_stage(f, comm, "Pencil reservoir benchmark", name)

function build(comm, ny; max_draws = typemax(Int))
    # Each stationary ion deposits at both y nodes of its pair. Half the original ranks
    # have no particles, while all nodes have unit density even at the SBP endpoints.
    op = distributed_mixed_shock_operators((NX + 1, ny), (1.0, 1.0); comm)
    n = NX * (ny ÷ 2)
    background = ParticleSet{2,Float64}(MPI.Comm_rank(comm) == 0 ? n : 0)
    for i in eachindex(background.id)
        pair, cell = divrem(i - 1, NX)
        background.x[1][i] = (cell + 0.5) / NX
        background.x[2][i] = (2pair + 0.5) / ny
        background.weight[i] = 1 / n
    end
    beam = ParticleSet{2,Float64}(0; q = 2, m = 4)
    off = OpenHallReservoir(0.0, 0.0, 0.0)
    source = OpenHallReservoir(
        1.0,
        1.0,
        0.0;
        tangent_spread = (1 / 4, 1 / 8),
        weight = DT / BATCH,
        tag = UInt32(7),
    )
    gains = (1 // BATCH, 1 + 1 // (2BATCH))
    pulse = (times = (0, DT, LAST_STEP * DT), multipliers = gains)
    return distributed_mixed_hall_pic(
        op,
        HybridModel(IsothermalElectrons(0.0); nfloor = 1 / 2),
        [background, beam],
        ntuple(_ -> distributed_field(op), 3);
        sources = ((off, off), (source, off)),
        source_flux_profiles = ((nothing, nothing), (pulse, nothing)),
        sat_speeds = (0.0, 0.0),
        namespaces = (0, 7),
        reservoir_seed = SEED,
        max_particles = n + issued(LAST_STEP),
        max_births = BATCH + 1,
        max_draws,
    )
end

# A plain copy of every published value, independent of PencilArray storage and object
# identity. Only a change of ownership permits a different local row order.
function snapshot(sim; ordered = true)
    state = mixed_hall_pic_state(sim)
    f = state.fields
    fields = map(a -> copy(parent(a)), (f.B..., f.E..., f.J..., f.n, f.pe, f.ui...))
    particles = map(state.species) do ps
        rows = ordered ? eachindex(ps.id) : sortperm(ps.id)
        (ps.q, ps.m, map(a -> a[rows], columns(ps)))
    end
    ledger = PENCIL._mixed_pic_checkpoint_wire((state.totals, state.report))
    return (; state.step, state.time, state.reservoir_phase, ledger, fields, particles)
end

# Independently draw the age and tangential velocities in the documented order. The
# 64-bit domain is the mixed Hall birth stream, also used in the reservoir law test.
stream(id) = H._combine_seed(H._combine_seed(SEED, 0x4850494342495254), id)
function check_birth(ps, p)
    rng = H._ReservoirDrawView(Xoshiro(stream(ps.id[p])), typemax(Int), 0)
    age = DT * rand(rng, Float64)
    rand(rng, Float64) # transverse starting position
    velocity = (1.0, randn(rng, Float64) / 4, randn(rng, Float64) / 8)
    ps.x[1][p] == age && getindex.(ps.v, p) == velocity ||
        error("wrong age or velocity for ID $(ps.id[p])")
    return rng.used
end

# One slot per expected ID, with the stationary ions first. Count copies separately so
# neither a missing ion nor a repeated one can be masked by the rank sum.
function inventory(sim, k, comm)
    state = mixed_hall_pic_state(sim)
    phase = state.reservoir_phase
    n, total = NX * (sim.op.n[2] ÷ 2), issued(k)
    previous = k == 0 ? 0 : issued(k - 1)
    rank = Int(MPI.Comm_rank(comm))
    slots, draws = stage(comm, "local source checks") do
        state.step == k && state.time == k * DT == phase.elapsed || error("incorrect clock")
        phase.initial_next_index == (n + 1, 1) || error("incorrect seed IDs")
        carry = iseven(k) && k > 0 ? 1 // 2 : 0 // 1
        phase.alpha == (0, 0, carry, 0) && phase.next_index == (n + 1, total + 1) ||
            error("incorrect fractional carry or next ID")
        state.totals.count == n + total || error("incorrect ion count")
        weight = total * DT / BATCH
        state.totals.charge == 1 + 2weight && state.totals.mass == 1 + 4weight ||
            error("incorrect mass or charge")
        if k > 0
            report = state.report
            map(row -> row.count, report.born) == [0, 0, total - previous, 0] ||
                error("incorrect face counts")
            all(row -> iszero(row.count), report.exits) || error("unexpected exit")
            iszero(report.kick_energy) || error("unexpected field work")
        end
        seen, used = zeros(Int, n + total, 2), 0
        for (s, ps) in enumerate(state.species), (p, id) in enumerate(ps.id)
            i = Int(id & H._PARTICLE_ID_MAX_INDEX)
            if s == 1
                1 <= i <= n && id == global_particle_id(i) || error("invalid background ID")
            else
                1 <= i <= total && id == beam_id(i) || error("invalid beam ID")
                ps.tag[p] == 7 && ps.weight[p] == DT / BATCH ||
                    error("wrong beam tag or weight")
                i > previous && (used += check_birth(ps, p))
                i += n
            end
            seen[i, 1] += 1
            seen[i, 2] += rank
        end
        seen, used
    end
    MPI.Allreduce!(slots, +, comm)
    all(isone, view(slots, :, 1)) || error("lost or duplicate ion")
    used = MPI.Allreduce(draws, +, comm)
    k == 0 || used == state.report.reservoir_draws || error("incorrect uniform draw count")
    loads = MPI.Allgather(sum(nparticles, state.species), comm)
    return (; owners = slots[:, 2], loads, draws = used, width = row_bytes(first(state.species)))
end

function advance!(sim, previous, k, comm)
    # The first two steps warm up the single-birth and the distributed sampling paths.
    timing = observe(() -> step!(sim, DT), comm; samples = 1, warmup = false)
    current = inventory(sim, k, comm)
    ranks = Int(MPI.Comm_size(comm))
    # New ordinals on the only active face start on rank zero in each interval.
    old = length(previous.owners)
    moves = count(eachindex(current.owners)) do i
        sender = i <= old ? previous.owners[i] : mod(i - old - 1, ranks)
        current.owners[i] != sender
    end
    show_row(
        comm;
        ranks,
        step = k,
        warmup = k <= 2,
        births = length(current.owners) - old,
        current.draws,
        current.loads,
        resident_particle_bytes = current.width .* current.loads,
        migrated_particle_bytes = current.width * moves,
        timing...,
    )
    return current
end

function rollback(comm, ny, limit, single)
    sim = build(comm, ny; max_draws = limit)
    # Two half steps attempt the first birth on rank 0 alone. A separate run fails
    # after the global draw sum on the first distributed batch.
    dt = single ? DT / 2 : DT
    step!(sim, dt)
    before = snapshot(sim)
    function reject()
        try
            step!(sim, dt)
        catch err
            if single && MPI.Comm_rank(comm) != 0
                err isa ErrorException &&
                    occursin("detached birth trajectories failed on another rank", err.msg) ||
                    rethrow()
            else
                err isa H.ReservoirDrawBudgetError && err.limit == limit || rethrow()
            end
            return nothing
        end
        error("over-budget source step succeeded")
    end
    sample = observe(reject, comm; samples = SAMPLES)
    stage(comm, "rollback") do
        isequal(before, snapshot(sim)) || error("a rejected step changed the accepted state")
    end
    show_row(comm; rollback = single ? :one_generator : :global_sum, limit, sample...)
end

function save_generation(dir, sim, comm)
    sample = observe(() -> save_mpi_checkpoint(dir, sim), comm; samples = SAMPLES)
    stage(comm, "checkpoint byte count") do
        if MPI.Comm_rank(comm) == 0
            bytes = sum(filesize(joinpath(p, f)) for (p, _, files) in walkdir(dir) for f in files)
            show_row(comm; save_ranks = MPI.Comm_size(comm), checkpoint_bytes = bytes, sample...)
        end
    end
end

function restore!(sim, dir, k, from, owners, comm)
    ranks = Int(MPI.Comm_size(comm))
    resume() = load_mpi_checkpoint!(sim, dir; repartition = from != ranks)
    sample = observe(resume, comm; samples = SAMPLES)
    current = inventory(sim, k, comm)
    length(owners) == length(current.owners) || error("incorrect restored particle count")
    # Reader r decodes saved shards r, r + ranks, ... and forwards each nonlocal row.
    moves = count(i -> mod(owners[i], ranks) != current.owners[i], eachindex(owners))
    show_row(
        comm;
        restore = (from, ranks),
        current.loads,
        forwarded_particle_bytes = current.width * moves,
        peak_rss_bytes = MPI.Allgather(Int(Sys.maxrss()), comm),
        sample...,
    )
    return current
end

function measure(comm, root)
    ranks, rank = Int(MPI.Comm_size(comm)), Int(MPI.Comm_rank(comm))
    relay = ranks ÷ 2
    original, later = joinpath(root, "original"), joinpath(root, "later")
    sim = build(comm, ranks)
    start = inventory(sim, 0, comm)
    count(iszero, start.loads) == relay || error("expected half the ranks to start empty")
    show_row(comm; ranks, initial_loads = start.loads, seed = SEED, batch = BATCH)
    first = advance!(sim, start, 1, comm)
    second = advance!(sim, first, 2, comm)
    rollback(comm, ranks, 0, true)
    rollback(comm, ranks, second.draws - 1, false)
    saved = second
    for k = 3:SAVE_STEP
        saved = advance!(sim, saved, k, comm)
    end
    save_generation(original, sim, comm)
    resumed = build(comm, ranks)
    restore!(resumed, original, SAVE_STEP, ranks, saved.owners, comm)
    uninterrupted = saved
    for k = SAVE_STEP:LAST_STEP
        if k > SAVE_STEP
            uninterrupted = advance!(sim, uninterrupted, k, comm)
            step!(resumed, DT)
        end
        stage(comm, "same-layout replay") do
            isequal(snapshot(sim), snapshot(resumed)) || error("different state at step $k")
        end
    end

    group = MPI.Comm_split(comm, rank < relay ? 0 : nothing, rank)
    owners = nothing
    try
        if rank < relay
            try
                middle = build(group, ranks)
                current = restore!(middle, original, SAVE_STEP, ranks, saved.owners, group)
                for k = (SAVE_STEP+1):LAST_STEP
                    current = advance!(middle, current, k, group)
                end
                save_generation(later, middle, group)
                owners = current.owners
            finally
                MPI.free(group)
            end
        end
    catch err
        H._mpi_report_failure(err, comm)
        rethrow()
    end
    H._mpi_require_success(comm, "Pencil reservoir benchmark", "changed rank count")
    incoming = MPI.bcast(owners, comm)
    # Leave a stale accepted generation in the destination before the return trip.
    load_mpi_checkpoint!(resumed, original)
    restore!(resumed, later, LAST_STEP, relay, incoming, comm)
    stage(comm, "changed-layout replay") do
        snapshot(sim; ordered = false) == snapshot(resumed; ordered = false) ||
            error("different fields, ions or receipts after the rank change")
    end
    show_row(comm; replay = (ranks, relay, ranks), verified_births = issued(LAST_STEP))
end

MPI.Init()
comm = MPI.COMM_WORLD
ranks = Int(MPI.Comm_size(comm))
ranks in (2, 4, 8) || error("launch on 2, 4 or 8 ranks")
ispow2(BATCH) && ranks <= BATCH < 2^48 ÷ LAST_STEP ||
    error("BATCH must be a power of two large enough for every rank and fit the ID namespace")
allunique(stream(beam_id(i)) for i = 1:issued(LAST_STEP)) || error("repeated source seed")
directory = MPI.bcast(MPI.Comm_rank(comm) == 0 ? mktempdir() : nothing, comm)
try
    measure(comm, directory)
finally
    MPI.Comm_rank(comm) == 0 && rm(directory; recursive = true)
end
