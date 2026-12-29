# MPI worker. See docs/CUDA_MPI_ELECTROSTATIC.md for the launcher.
using HybridPlasmaPIC
import CUDA, MPI, Serialization

include("reference.jl")
include("checks.jl")

const WORLD = MPI.COMM_WORLD

# Restrict this guard to noncollective observations. Even a rank-zero oracle
# or filesystem failure must reach the peers before their next solver call.
function checked(f)
    result = try
        f()
    catch
        MPI.Allreduce(1, max, WORLD)
        rethrow()
    end
    MPI.Allreduce(0, max, WORLD) == 0 || error("Qualification failed on another rank")
    return result
end

on_root(f) = checked(() -> MPI.Comm_rank(WORLD) == 0 ? f() : nothing)

function measured(f, operation)
    context, stream = CUDA.context(), CUDA.stream()
    MPI.Barrier(WORLD)
    trial = @timed f()
    sample = checked() do
        @assert CUDA.context() == context && CUDA.stream() == stream
        (; trial.time, trial.bytes, peak_rss = Sys.maxrss(), device_used = CUDA.used_memory())
    end
    reports = MPI.gather(sample, WORLD)
    on_root() do
        println((; operation, slowest_seconds = maximum(x -> x.time, reports), ranks = reports))
    end
    return trial.value
end

function rejected(f, cause)
    context, stream = CUDA.context(), CUDA.stream()
    message = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end
    local_cause = occursin(cause, message)
    causes = MPI.Allreduce(Int(local_cause), +, WORLD)
    checked() do
        @assert CUDA.context() == context && CUDA.stream() == stream
        @assert causes > 0 && (local_cause || occursin("failed on another rank", message)) (
            cause,
            message,
        )
    end
end

function unchanged(f, st, cause)
    before = cuda_mpi_electrostatic_host_snapshot(st)
    rejected(f, cause)
    after = cuda_mpi_electrostatic_host_snapshot(st)
    checked() do
        @assert isequal(before, after)
    end
end

function observe(st, case, step, layout; moved = false)
    snapshot = measured(:snapshot) do
        cuda_mpi_electrostatic_host_snapshot(st)
    end
    diag = measured(:diagnostics) do
        cuda_mpi_electrostatic_diagnostics(st)
    end
    records = MPI.gather((snapshot, diag), WORLD)
    return on_root() do
        check_snapshot(case, records, step, layout; moved)
    end
end

function with_solver(f, case, rows; extent = LENGTH)
    rank, ranks = Int(MPI.Comm_rank(WORLD)), Int(MPI.Comm_size(WORLD))
    seed = populations(case.T, rows, rank, ranks)
    st = measured(:construct) do
        cuda_mpi_electrostatic_stepper((CELLS,), (case.T(extent),), seed; comm = WORLD, case.options...)
    end
    try
        checked() do
            dev = CUDA.device(st.fields.Ex)
            @assert dev == CUDA.device() && st.device_uuid == string(CUDA.parent_uuid(dev))
            @assert st.stream != CUDA.stream()
        end
        measured(:initialize) do
            init!(st)
        end
        return f(st)
    finally
        close(st)
    end
end

function duplicate_ids(case)
    rank, ranks = Int(MPI.Comm_rank(WORLD)), Int(MPI.Comm_size(WORLD))
    rows = initial_rows(case)
    seed = populations(case.T, rows, rank, ranks)
    if rank == 0
        other = findfirst(p -> owner(p, uniform(ranks)) == ranks - 1, rows)
        seed[1].id[1] = rows[other].id
    end
    rejected("globally unique particle IDs") do
        close(
            cuda_mpi_electrostatic_stepper(
                (CELLS,),
                (case.T(LENGTH),),
                seed;
                comm = WORLD,
                case.options...,
            ),
        )
    end
end

# A single pair travels half a period. Its finite individual charges divided
# by dx overflow, so the neutral pair must cancel before atomic deposition.
function neutral_migration(case)
    extent, x, endpoint = neutral_path(case.T)
    weight = case.T === Float64 ? 0x1p1016 : 0x1p120
    pair_supply = (; PAIRS..., weight, capacity = 1, velocity = (2.0, 0.0, 0.0))
    options = (; case.options..., pair_supply)
    with_solver((; case..., options), Marker[]; extent) do st
        step!(st)
        step!(st)
        state = cuda_mpi_electrostatic_host_snapshot(st)
        d = cuda_mpi_electrostatic_diagnostics(st)
        checked() do
            from = floor(Int, x * st.size / extent)
            to = floor(Int, endpoint * st.size / extent)
            @assert from != to
            @assert state.transfer == (st.rank == from ? 2 : 0, st.rank == to ? 2 : 0)
            @assert all(iszero, state.fields.Ex) && all(==(BACKGROUND), state.fields.rho)
            @assert d.global_counts == [1, 1] && d.kinetic_energy == 10 * pair_supply.weight
            @assert d.last_winding_charge == d.last_mean_current_impulse == 0
            for (s, ps) in enumerate(state.species)
                @assert ps.id == (st.rank == to ? UInt64[s] : UInt64[])
                @assert all(==(endpoint), only(ps.x))
            end
        end
    end
end

# A finite transverse component is invisible to the electrostatic motion.
# In Float64 the work overflows. In a cold Float32 bath the endpoint is
# subnormal. Both failures occur after migration and the field kicks.
function late_rejection(st)
    original = cuda_mpi_electrostatic_host_snapshot(st)
    function replace_velocity(values)
        checked() do
            st.rank == 0 || return
            CUDA.stream!(st.stream) do
                copyto!(st.species[1].v[2], values)
                CUDA.synchronize(st.stream)
            end
        end
    end
    ps = original.species[1]
    changed = checked() do
        v = copy(ps.v[2])
        if st.rank == 0
            v[findfirst(>(0), ps.weight)] = eltype(v) === Float64 ? 0x1p600 : floatmin(Float32)
        end
        v
    end
    replace_velocity(changed)
    try
        unchanged(st, "electrostatic velocity bath rejected category 4") do
            step!(st)
        end
    finally
        replace_velocity(ps.v[2])
    end
end

function changed_bath(st)
    b = st.bath
    delta = b.last_work + 1.0
    # Every rank makes the same edit. Both ledgers have consistent totals.
    for edited in (
        (; b..., epoch = b.epoch + one(UInt64)),
        (; b..., last_work = delta, total_work = b.previous_work + delta),
    )
        for operation in (
            () -> init!(st),
            () -> step!(st; dt = 0.0),
            () -> step!(st),
            () -> cuda_mpi_electrostatic_host_snapshot(st),
            () -> cuda_mpi_electrostatic_rebalance!(st),
        )
            unchanged(st, "bath receipt changed") do
                st.bath = edited
                try
                    operation()
                finally
                    st.bath = b
                end
            end
        end
    end
end

function changed_optical_depth(st)
    original = cuda_mpi_electrostatic_host_snapshot(st).optical_stock
    function replace_stock(edited)
        checked() do
            st.rank == 0 || return
            records = copy(original)
            depth, slot = first(records)
            edited && (records[1] = (nextfloat(depth), slot))
            CUDA.stream!(st.stream) do
                copyto!(st.photo_stock.lifetimes, records)
                CUDA.synchronize(st.stream)
            end
        end
    end
    unchanged(st, "native neutral optical depths") do
        replace_stock(true)
        try
            step!(st)
        finally
            replace_stock(false)
        end
    end
end

function changed_origin(st)
    opening = st.pair_supply
    opening === nothing && return nothing
    # All ranks report the same clock. The original empty and occupied
    # slabs must agree on rejection of either edit.
    count = opening.initial_counts
    for edited in (
        (; opening..., initial_max_id = opening.initial_max_id + one(UInt64)),
        (; opening..., initial_counts = (count[1] + 1, count[2])),
    )
        for operation in (
            () -> step!(st; dt = 0.0),
            () -> step!(st),
            () -> cuda_mpi_electrostatic_host_snapshot(st),
            () -> cuda_mpi_electrostatic_rebalance!(st),
        )
            unchanged(st, "accepted source phase") do
                st.pair_supply = edited
                try
                    operation()
                finally
                    st.pair_supply = opening
                end
            end
        end
    end
    return nothing
end

# At step one, every particle above the original ID maximum belongs to
# the latest batch. An edited transverse component must fail before the
# new generation is created, even when only one rank has that product.
function reject_edited_birth(st, path)
    before = cuda_mpi_electrostatic_host_snapshot(st)
    inventory() = (readdir(path), read(joinpath(path, "cuda-slab-es.manifest")))
    saved = on_root(inventory)
    ps = before.species[1]
    i = findfirst(>(st.pair_supply.initial_max_id), ps.id)
    writer = MPI.Allreduce(i === nothing ? st.size : st.rank, min, WORLD)
    @assert writer < st.size
    function set_velocity(edited)
        checked() do
            st.rank == writer || return
            v = edited ? ps.v[2][i] + one(eltype(ps.v[2])) : ps.v[2][i]
            CUDA.stream!(st.stream) do
                copyto!(st.species[1].v[2], i, [v], 1, 1)
                CUDA.synchronize(st.stream)
            end
        end
    end
    try
        set_velocity(true)
        rejected("latest committed") do
            save_mpi_checkpoint(path, st)
        end
    finally
        set_velocity(false)
    end
    after = cuda_mpi_electrostatic_host_snapshot(st)
    checked() do
        @assert isequal(before, after)
        st.rank == 0 && @assert inventory() == saved
    end
end

function changed_owner(st)
    row = first(st.species)
    T = typeof(row.q)
    clone = ParticleSet{1,T}(row.x, row.v, row.weight, row.id, row.tag, row.q, row.m)
    unchanged(st, "population owner changed") do
        st.rank == 0 && (st.species[1] = clone)
        try
            step!(st)
        finally
            st.species[1] = row
        end
    end
end

function write_case(case, directory, layout)
    with_solver(case, initial_rows(case)) do st
        old = uniform(st.size)
        observe(st, case, 0, old)
        changed_origin(st)
        changed_owner(st)
        case.source == :photoionization && changed_optical_depth(st)
        unchanged(st, "fixed saved dt") do
            step!(st; dt = st.rank == 0 ? DT / 2 : DT)
        end
        measured(:first_step) do
            step!(st)
        end
        moved = observe(st, case, 1, old; moved = true)
        case.source == :velocity_bath && changed_bath(st)
        for previous in (old, layout)
            receipt = measured(:rebalance) do
                cuda_mpi_electrostatic_rebalance!(st)
            end
            receipts = MPI.gather(receipt, WORLD)
            state = observe(st, case, 1, layout)
            on_root() do
                @assert old != layout
                @assert isequal(state, moved)
                check_rebalance(case.T, receipts, moved.rows, previous, layout)
            end
        end
        case.source == :velocity_bath && case.T === Float64 && late_rejection(st)
        path = joinpath(directory, "state")
        measured(:save) do
            save_mpi_checkpoint(path, st)
        end
        case.family in (13, 17) && reject_edited_birth(st, path)
        measured(:next_step) do
            step!(st)
        end
        continued = observe(st, case, 2, layout; moved = true)
        on_root() do
            Serialization.serialize(joinpath(directory, "observations.jls"), (; moved, continued))
        end
        if case.family == 5
            # Corrupt a separate copy, leaving the qualified generation intact.
            damaged = joinpath(directory, "damaged")
            on_root() do
                cp(path, damaged)
                manifest = Serialization.deserialize(joinpath(damaged, "cuda-slab-es.manifest"))
                open(joinpath(damaged, manifest.generation, "rank-1.jls"), "a") do io
                    write(io, 0xff)
                end
            end
            unchanged(st, "rank checkpoint checksum differs") do
                load_mpi_checkpoint!(st, damaged)
            end
        end
    end
end

function read_case(case, directory, saved_layout, repartition)
    golden = on_root() do
        Serialization.deserialize(joinpath(directory, "observations.jls"))
    end
    with_solver(case, Marker[]) do st
        path = joinpath(directory, "state")
        if length(saved_layout) != st.size
            unchanged(st, "exact saved rank count") do
                load_mpi_checkpoint!(st, path)
            end
        end
        layout = repartition ? uniform(st.size) : saved_layout
        measured(repartition ? :repartition : :restore) do
            load_mpi_checkpoint!(st, path; repartition)
        end
        loaded = observe(st, case, 1, layout)
        on_root() do
            @assert isequal(loaded, golden.moved)
        end
        measured(:resumed_step) do
            step!(st)
        end
        resumed = observe(st, case, 2, layout; moved = true)
        on_root() do
            err = check_physics(case.T, resumed, golden.continued)
            println((; repartition, continuation_error = err))
        end
    end
end

function configure_devices()
    node = MPI.Comm_split_type(WORLD, MPI.COMM_TYPE_SHARED, MPI.Comm_rank(WORLD))
    device = try
        checked() do
            CUDA.functional() || error("A functional NVIDIA GPU is required per MPI rank")
            CUDA.allowscalar(false)
            visible = collect(CUDA.devices())
            dev = length(visible) == 1 ? only(visible) : visible[MPI.Comm_rank(node)+1]
            CUDA.device!(dev)
            (
                node = MPI.Get_processor_name(),
                gpu = CUDA.name(dev),
                parent = string(CUDA.parent_uuid(dev)),
                driver_api = CUDA.driver_version(),
                runtime = CUDA.runtime_version(),
            )
        end
    finally
        MPI.free(node)
    end
    devices = MPI.gather(device, WORLD)
    on_root() do
        println((; julia = VERSION, cuda = pkgversion(CUDA), mpi = pkgversion(MPI), devices))
        println(MPI.Get_library_version())
        allunique(d.parent for d in devices) ||
            error("The qualification requires a distinct physical GPU per MPI rank")
    end
end

function main(args)
    length(args) == 3 || error("Usage: run.jl write|read DIR WRITER_RANKS")
    mode, base = args[1], abspath(args[2])
    writers = parse(Int, args[3])
    ranks = Int(MPI.Comm_size(WORLD))
    mode in ("read", "write") || error("Expected write or read")
    ranks in (2, 4, 8) && writers in (2, 4, 8) || error("Use 2, 4 or 8 physical GPU ranks")
    mode == "write" && ranks != writers && error("Wrong writer rank count")
    configure_devices()
    on_root() do
        mode == "write" && mkdir(base)
        println((; mode, writers, ranks, CELLS, LENGTH, DT, BACKGROUND, SEED))
    end
    for schema = 5:36
        case = experiment(schema)
        directory = joinpath(base, "schema-$schema")
        layout = planned_layout(case, reference(case, 1).rows, writers)
        on_root() do
            println((; schema, precision = case.T, case.options))
        end
        if mode == "write"
            case.family == 9 && duplicate_ids(case)
            case.family == 16 && neutral_migration(case)
            if case.source == :velocity_bath && case.T === Float32
                cold = (; BATH..., temperature = 0.0)
                options = (; case.options..., velocity_bath = cold)
                with_solver((; case..., options), initial_rows(case)) do st
                    step!(st)
                    late_rejection(st)
                end
            end
            write_case(case, directory, layout)
        else
            writers == ranks && read_case(case, directory, layout, false)
            read_case(case, directory, layout, true)
        end
    end
    MPI.Barrier(WORLD)
    MPI.Comm_rank(WORLD) == 0 && println("Passed MPI/CUDA slabs ($mode, $writers -> $ranks)")
end

if abspath(PROGRAM_FILE) == @__FILE__
    ensure_mpi_initialized!()
    try
        main(ARGS)
    finally
        MPI.Finalize()
    end
end
