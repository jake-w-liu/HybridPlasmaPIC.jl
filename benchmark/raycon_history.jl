# julia --startup-file=no --threads=1 --project=. benchmark/raycon_history.jl write PATH
# Repeat with read PATH [BASELINE...] in a fresh process with matching packages.
# Use ion-write and ion-read for warm live ion feedback.
using Serialization
include("raycon_coupled.jl")

const DT = 1 / 8192
const BLOCK = 32
const BLOCKS = 4

# Compare the fields of records containing arrays as well as fields of nested
# reports. Serialized bytes need not agree across different object graphs.
function agrees(@nospecialize(a), @nospecialize(b))
    a === b && return true
    typeof(a) === typeof(b) || return false
    if a isa AbstractArray
        return axes(a) == axes(b) && all(i -> agrees(a[i], b[i]), eachindex(a, b))
    end
    if a isa Union{Number,Symbol,Type,AbstractString} || isbitstype(typeof(a))
        return isequal(a, b)
    end
    return all(i -> agrees(getfield(a, i), getfield(b, i)), 1:nfields(a))
end

function advance!(st, steps)
    for _ = 1:steps
        step!(st, st.owners, DT)
    end
    return st
end

function measure(name, trial, sample)
    println((; trial, name, sample.time, sample.bytes, sample.gctime, peak_bytes = Sys.maxrss()))
    flush(stdout)
    return sample.value
end

build(ions = false) = ions ? live(setup(), 2, 2; warm = true) : plasma(setup(), 8e-3)
raw(path, i) = joinpath(path, "history-$i.raw")
archive(path, i) = joinpath(path, "history-$i.arc")

function budget(state, ions)
    if ions
        source = state.ion_rf_heating
        p = source.cumulative_partition
        released = source.cumulative_work
        waiting = source.total_pending
        @test p.launched == POWER * state.time
        @test 0 < released.stored && 0 < released.ideal < p.launched
        @test released.ideal + waiting == p.mapped_absorption
        @test p.mapped_absorption + p.outside_absorption + p.unabsorbed_residual == p.launched
        return (;
            heat = Float64(released.stored),
            pending = Float64(waiting),
            outside = Float64(p.outside_absorption),
            residual = Float64(p.unabsorbed_residual),
        )
    end
    heat = state.rf_heating
    @test heat.cumulative_launch_energy == POWER * state.time
    @test 0 < heat.cumulative_work < heat.cumulative_launch_energy
    return (;
        heat = Float64(heat.cumulative_work),
        outside = Float64(heat.cumulative_outside_absorbed_energy),
        residual = Float64(heat.cumulative_unabsorbed_residual),
    )
end

function cycle(path, blocks, size, ions)
    st = measure(:build, 0, @timed build(ions))
    recorded, allocated = Int[], Int[]
    for i = 1:blocks
        sample = @timed advance!(st, size)
        measure(:advance, i, sample)
        push!(allocated, sample.bytes)
        state = measure(:diagnostic, i, @timed toroidal_annulus_diagnostics(st))
        @test state.step == i * size
        @test state.time == state.step * DT
        @test iszero(state.accounting_defect)
        ledger = budget(state, ions)
        measure(:save, i, @timed save_checkpoint(raw(path, i), st))
        measure(:archive, i, @timed archive_run(archive(path, i), st))
        push!(recorded, filesize(raw(path, i)))
        println((;
            steps = st.step,
            raw_bytes = recorded[end],
            archive_bytes = filesize(archive(path, i)),
            ledger...,
        ))
        expected = deserialize(raw(path, i))
        for (name, reader, file) in
            ((:read, load_checkpoint!, raw(path, i)), (:unarchive, load_archive!, archive(path, i)))
            fresh = build(ions)
            measure(name, i, @timed reader(fresh, file))
            @test agrees(H._checkpoint_state(fresh), expected)
        end
    end
    @test maximum(recorded) <= 1.5 * first(recorded)
    @test maximum(allocated) <= 1.5 * first(allocated)
end

function write_history(path, ions = false)
    mkpath(path)
    println("Warmup")
    mktempdir() do work
        cycle(work, 1, 2, ions)
    end
    # Two controls at equal cost, one with twice the number of steps.
    println("Calibration")
    for i in (4, 8, 4)
        st = build(ions)
        measure(:control, i, @timed advance!(st, i))
    end
    GC.gc()
    println("Timed blocks")
    cycle(path, BLOCKS, BLOCK, ions)
end

function read_history(path, baselines, ions = false)
    # Continue from the penultimate record. The last block of each
    # uninterrupted trajectory is independent of both readers.
    expected = deserialize(raw(path, BLOCKS))
    for baseline in baselines, i = 1:BLOCKS
        @test agrees(deserialize(raw(path, i)), deserialize(raw(baseline, i)))
    end
    for (name, reader, file) in (
        (:raw, load_checkpoint!, raw(path, BLOCKS - 1)),
        (:archive, load_archive!, archive(path, BLOCKS - 1)),
    )
        st = build(ions)
        measure(name, 0, @timed reader(st, file))
        saved = deserialize(raw(path, BLOCKS - 1))
        @test agrees(H._checkpoint_state(st), saved)
        advance = @timed advance!(st, BLOCK)
        measure(:continue, BLOCK, advance)
        @test agrees(H._checkpoint_state(st), expected)
        @test iszero(toroidal_annulus_diagnostics(st).accounting_defect)
    end
end

function history_main()
    length(ARGS) >= 2 || error("Expected write PATH or read PATH [BASELINE...]")
    println((;
        VERSION,
        cpu = Sys.CPU_NAME,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
    ))
    @testset "Raycon feedback history" begin
        if ARGS[1] in ("write", "ion-write") && length(ARGS) == 2
            write_history(ARGS[2], ARGS[1] == "ion-write")
        elseif ARGS[1] in ("read", "ion-read")
            read_history(ARGS[2], ARGS[3:end], ARGS[1] == "ion-read")
        else
            error("Expected write PATH or read PATH [BASELINE...]")
        end
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    history_main()
end
