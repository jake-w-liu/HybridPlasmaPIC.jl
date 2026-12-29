# Full steps of the 17,280-ion gas of case 44 with rotating thermal walls.
#
#   julia --threads=auto --heap-target-increment=1G --gc-sweep-always-full --project=. \
#       benchmark/annulus_gas.jl [baseline | scaling]
#
# Comparisons with a baseline use the caller's thread count. The scaling study
# launches one, two and four workers on one host with the same checkout.
# The first step includes compilation. The next two measure the same steps on both revisions.
# Time the growing cumulative wall sum separately and check it against the gas energy change.
# A third warm step is profiled separately. Set HPIC_ANNULUS_PROFILE=false
# to time the same step without interrupting it to sample stacks.
# The optional baseline checkout needs the same
# dependencies via shared_environment.jl. Compare all saved values, including the wall receipts.
using HybridPlasmaPIC, Profile, Serialization

const CASE = joinpath(@__DIR__, "..", "validation", "44_toroidal_annulus_walls")
include(joinpath(CASE, "reference.jl"))
include(joinpath(CASE, "annulus.jl"))

cost(t) = (; t.time, t.bytes, t.gctime, peak_rss = Sys.maxrss())

function measure(file; serial = nothing)
    gas = _ANNULUS_GAS
    setup = @timed _annulus_gas_start(gas)
    st = setup.value
    markers = nparticles(only(st.owners))
    println((; gas.seed, markers, threads = Threads.nthreads(), setup = cost(setup)))
    flush(stdout)
    advance() = step!(st, st.owners, gas.step)
    for step = 1:3
        sample = @timed advance()
        wall = st.material.history.wall
        bits = map(x -> ndigits(denominator(x); base = 2), wall.heat)
        println((; step, cost(sample)..., wall.count, heat_denominator_bits = bits))
        energy = @timed HybridPlasmaPIC._tah_wall_energy(wall)
        energy.value == sum(st.last_report.after) - st.initial_energy ||
            error("the field-free gas energy change differs from cumulative wall work")
        println((; step, cumulative_wall_sum = cost(energy)))
        flush(stdout)
    end
    if parse(Bool, get(ENV, "HPIC_ANNULUS_PROFILE", "true"))
        Profile.init(; n = 10^7, delay = 0.005)
        Profile.@profile advance()
        Profile.print(
            IOContext(stdout, :displaysize => (10_000, 200));
            format = :flat,
            sortedby = :count,
            mincount = 25,
        )
    else
        fourth = @timed advance()
        println((; step = 4, cost(fourth)..., profile = false))
    end
    flush(stdout)
    report = @timed toroidal_annulus_diagnostics(st)
    saved = @timed save_checkpoint(file, st, st.owners)
    fresh = _annulus_gas_start(gas)
    loaded = @timed load_checkpoint!(fresh, fresh.owners, file)
    state = deserialize(file)
    isequal(state, HybridPlasmaPIC._checkpoint_state(fresh)) ||
        error("the gas state changed on restart")
    println((; diagnostics = cost(report), save = cost(saved), load = cost(loaded)))
    println("checkpoint bytes ", filesize(file))
    serial === nothing && return nothing
    if serial == file
        # The reference continues uninterrupted past the saved boundary.
        advance()
        save_checkpoint(file * ".next", st)
    else
        # Compare the entire threaded trajectory's last step with the serial
        # one, then restart the serial file with the new thread count.
        isequal(state, deserialize(serial)) || error("threaded gas state differs from serial")
        load_checkpoint!(fresh, serial)
        step!(fresh, fresh.owners, gas.step)
        isequal(HybridPlasmaPIC._checkpoint_state(fresh), deserialize(serial * ".next")) ||
            error("gas continuation on $(Threads.nthreads()) threads differs from serial")
        println("All saved values and the continued step agree on $(Threads.nthreads()) threads")
    end
    return nothing
end

function compare(projects; scaling = false)
    mktempdir() do directory
        files = String[]
        for (project, threads) in projects
            revision = readchomp(`git -C $project rev-parse HEAD`)
            println((; revision, julia = VERSION, cpu = Sys.CPU_NAME))
            flush(stdout)
            file = joinpath(directory, string(length(files) + 1))
            command = `$(Base.julia_cmd()) --startup-file=no --threads=$threads --project=$project`
            options = `--heap-target-increment=1G --gc-sweep-always-full`
            args =
                scaling ? ["--scale", file, joinpath(directory, "1"), string(threads)] :
                ["--measure", file]
            run(`$command $options $(@__FILE__) $args`)
            push!(files, file)
        end
        if length(files) == 2
            isequal(deserialize(first(files)), deserialize(last(files))) ||
                error("the two revisions reached different gas states")
            println("All saved gas values agree")
        end
    end
end

const ROOT = realpath(joinpath(@__DIR__, ".."))
if ARGS == ["scaling"]
    compare([(ROOT, n) for n in (1, 2, 4)]; scaling = true)
elseif length(ARGS) == 4 && first(ARGS) == "--scale"
    Threads.nthreads() == parse(Int, ARGS[4]) || error("unexpected worker count")
    measure(ARGS[2]; serial = ARGS[3])
elseif length(ARGS) == 2 && first(ARGS) == "--measure"
    measure(last(ARGS))
elseif length(ARGS) <= 1
    compare([(project, Threads.nthreads()) for project in [ROOT; realpath.(ARGS)]])
else
    error("Usage: annulus_gas.jl [baseline | scaling]")
end
