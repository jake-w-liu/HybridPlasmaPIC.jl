# Time and allocation of the mixed Hall projection, of one RK4 advance of the field alone
# and with electron pressure and conduction for prescribed moments, and of one PIC step
# on the smaller grids: with isothermal electrons, and with conducting electrons whose field
# step the error controller accepts. One rank also measures the serial projection and prints
# sampled profiles of the current revision.
#
#   mpiexec -n RANKS julia --threads=1 --project=ENVIRONMENT \
#       benchmark/mixed_hall_projection.jl REVISION
#
# REVISION only labels the output. Times are observations without a gate. An operation that
# the projection rejects is reported as rejected, because older solvers can fail.
import MPI
using HybridPlasmaPIC, PencilArrays, PencilFFTs, Profile, Random

const GRIDS = ((9, 8), (33, 16), (65, 16), (257, 32), (17, 8, 8), (65, 16, 16))
const SAMPLES = 5
# The PIC step runs on grids up to this size, so that older revisions finish in time.
const PIC_CELLS, PER_CELL = 2_000, 8
# A profile of this many seconds shows every source line above one percent.
const PROFILE_SECONDS, PROFILE_INTERVAL = 3.0, 1e-3

# Wall time and allocated bytes of the slowest rank, after one warm-up call.
function observe(operation, comm)
    try
        operation()
        samples = map(1:SAMPLES) do _
            MPI.Barrier(comm)
            sample = @timed operation()
            MPI.Allreduce([sample.time, Float64(sample.bytes)], max, comm)
        end
        sort!(samples; by = first)
        return (
            ms = 1e3 * samples[(end+1)÷2][1],
            range_ms = (1e3 * samples[1][1], 1e3 * samples[end][1]),
            mb = minimum(last, samples) / 1e6,
        )
    catch err
        # The gates use global values, so every rank rejects together.
        err isa HybridPlasmaPIC.MixedHallProjectionError || rethrow()
        return (; rejected = err.reason)
    end
end

# Source lines by inclusive sample count, with their own samples in the second column.
function show_profile(name, operation)
    Profile.init(; n = 10^7, delay = PROFILE_INTERVAL)
    Profile.clear()
    start = time()
    Profile.@profile while time() - start < PROFILE_SECONDS
        operation()
    end
    println("profile of ", name)
    Profile.print(
        IOContext(stdout, :displaysize => (1000, 200));
        C = true,
        format = :flat,
        sortedby = :count,
        mincount = round(Int, PROFILE_SECONDS / PROFILE_INTERVAL / 100),
    )
    show_callers()
    return nothing
end

# Frames that a flat profile shows without their source, by caller: dynamic dispatch,
# checks of the floating-point mode and new big integers.
function show_callers()
    # Without arguments, `Profile.callers` looks up the buffer's metadata as instruction
    # pointers and fails, so it gets the buffer without them.
    data = Profile.fetch(; include_meta = false)
    lines = Profile.getdict(data)
    for name in ("ijl_apply_generic", "_boris_accuracy_mode", "init2!")
        println("callers of ", name)
        for (count, frame) in first(Profile.callers(name, data, lines), 12)
            println("    ", count, " ", frame.file, ":", frame.line, " ", frame.func)
        end
    end
    return nothing
end

# Thermal ions at unit density. Rank 0 creates all of them and the model routes them.
function thermal_ions(n::NTuple{D,Int}, dx, ::Type{T}, comm) where {D,T}
    cells = CartesianIndices(ntuple(d -> d == 1 ? n[d] - 1 : n[d], D))
    count = MPI.Comm_rank(comm) == 0 ? PER_CELL * length(cells) : 0
    ps = ParticleSet{D,T}(count)
    rng = MersenneTwister(5)
    for p = 1:count
        I = cells[(p-1)÷PER_CELL+1]
        offset = ((p - 1) % PER_CELL + T(0.5)) / PER_CELL
        foreach(d -> ps.x[d][p] = dx[d] * (I[d] - 1 + (d == 1 ? offset : T(0.5))), 1:D)
        foreach(c -> ps.v[c][p] = T(0.3) * randn(rng, T), 1:3)
        ps.weight[p] = prod(dx) / PER_CELL
        ps.id[p], ps.tag[p] = UInt64(p), zero(UInt32)
    end
    return [ps]
end

function measure(n, T, revision, comm)
    root = MPI.Comm_rank(comm) == 0
    profiled = MPI.Comm_size(comm) == 1 && revision == "current" && T === Float64
    largest, smallest = n == last(GRIDS), n == GRIDS[end-1]
    report(operation, result) =
        root && println((;
            revision,
            ranks = MPI.Comm_size(comm),
            cells = n,
            precision = T,
            operation,
            result...,
        ))
    L = ntuple(d -> T(d == 1 ? (n[1] - 1) / 4 : n[d] / 4), length(n))
    rng = MersenneTwister(11)
    # Noise on a uniform tangential field excites every mode.
    input = ntuple(c -> T(c == 2) .+ randn(rng, T, n) ./ T(64), 3)
    if MPI.Comm_size(comm) == 1
        op = MixedShockOperators(n, L)
        work, out = MixedHallProjectionWorkspace(op), map(similar, input)
        report(:serial_projection, observe(() -> project_mixed_field!(out, input, op, work), comm))
    end
    op = distributed_mixed_shock_operators(n, L; comm)
    vector() = ntuple(_ -> distributed_field(op), 3)
    function owned(a)
        field = distributed_field(op)
        ranges = PencilArrays.range_local(PencilArrays.pencil(field), PencilArrays.LogicalOrder())
        copyto!(parent(field), view(a, ranges...))
        return field
    end
    work, B, out = distributed_mixed_hall_projection_workspace(op), vector(), vector()
    noisy = map(owned, input)
    result = observe(() -> project_mixed_field!(B, noisy, op, work), comm)
    report(:projection, result)
    if haskey(result, :ms)
        density = fill!(distributed_field(op), one(T))
        velocity, step = vector(), distributed_mixed_hall_step_workspace(op)
        physics = HybridModel(IsothermalElectrons(T(0.5)))
        dt = T(1) / 4096
        advance() = advance_mixed_hall_field!(out, B, density, velocity, physics, op, step, dt)
        report(:rk4_advance, observe(advance, comm))
        profiled && largest && show_profile(:rk4_advance, advance)
        warm = HybridModel(EvolvingElectrons(T(5) / 3))
        # Unequal temperatures, so that heat flows through every face.
        pressure = owned(T(0.5) .* (1 .+ randn(rng, T, n) ./ T(64)))
        pressure_out = distributed_field(op)
        conductivity = ntuple(_ -> T(0.01), length(n))
        aligned = (
            parallel = T(0.01),
            perpendicular = T(0.001),
            reference_temperature = T(0.5),
            magnetic_scale = T(0.1),
        )
        relaxation = (rate = T(1), temperature = T(0.5))
        bath = (coefficient = T(0.1), temperature = T(0.6))
        # Older revisions need seconds for one advance of these laws.
        small = (
            (:aligned_advance, (electron_conductivity = aligned,)),
            (:thermostat_advance, (electron_temperature_relaxation = relaxation,)),
            (:bath_advance, (electron_thermal_bath = (bath, bath),)),
        )
        for (name, options) in (
            (:pressure_advance, NamedTuple()),
            (:conduction_advance, (electron_conductivity = conductivity,)),
            (prod(n) <= PIC_CELLS ? small : ())...,
        )
            inflow = (electron_inflow_pressure = (T(0.5), T(0.5)),)
            thermal = distributed_mixed_hall_step_workspace(op; inflow..., options...)
            fields = (out, pressure_out, B, pressure, density, velocity)
            heat() = advance_mixed_hall_field!(fields..., warm, op, thermal, dt)
            report(name, observe(heat, comm))
            profiled && largest && show_profile(name, heat)
        end
        if prod(n) <= PIC_CELLS
            ions = thermal_ions(n, op.dx, T, comm)
            # Construction projects the field again, which an older solver can reject.
            sim = try
                distributed_mixed_hall_pic(op, physics, ions, B)
            catch err
                err isa HybridPlasmaPIC.MixedHallProjectionError || rethrow()
                report(:pic_step, (; rejected = err.reason))
                nothing
            end
            if sim !== nothing
                advance_ions() = step!(sim, dt)
                report(:pic_step, observe(advance_ions, comm))
                profiled && smallest && show_profile(:pic_step, advance_ions)
                heated = distributed_mixed_hall_pic(
                    op,
                    warm,
                    thermal_ions(n, op.dx, T, comm),
                    B;
                    pressure,
                    electron_inflow_pressure = (T(0.5), T(0.5)),
                    electron_conductivity = conductivity,
                    max_levels = 6,
                    field_rtol = T(1e-3),
                    pressure_rtol = T(1e-3),
                )
                controlled() = step!(heated, dt)
                sample = observe(controlled, comm)
                # The controller has divided the last field step into 2^level parts.
                last_report = mixed_hall_pic_state(heated).report
                level = last_report === nothing ? nothing : last_report.field.controller.level
                report(:controlled_pic_step, (; sample..., level))
                profiled && smallest && show_profile(:controlled_pic_step, controlled)
            end
        end
    end
    root && flush(stdout)
    return nothing
end

length(ARGS) == 1 || error("Usage: mixed_hall_projection.jl REVISION")
MPI.Init()
for n in GRIDS, T in (Float32, Float64)
    measure(n, T, only(ARGS), MPI.COMM_WORLD)
end
