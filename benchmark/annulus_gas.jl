# Full steps of the 17,280-ion gas of case 44 with rotating thermal walls.
#
#   julia --threads=auto --heap-target-increment=1G --gc-sweep-always-full --project=. \
#       benchmark/annulus_gas.jl [baseline]
#
# Both child processes use the caller's thread count. Use --threads=1 for a serial control.
# The first step includes compilation. The next two measure the same steps on both revisions.
# Time the growing cumulative wall sum separately and check it against the gas energy change.
# A third warm step is profiled separately. The optional baseline checkout needs the same
# dependencies via shared_environment.jl. Compare all saved values, including the wall receipts.
using HybridPlasmaPIC, Profile, Serialization

const CASE = joinpath(@__DIR__, "..", "validation", "44_toroidal_annulus_walls")
include(joinpath(CASE, "reference.jl"))
include(joinpath(CASE, "annulus.jl"))

cost(t) = (; t.time, t.bytes, t.gctime, peak_rss = Sys.maxrss())

function measure(file)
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
    Profile.init(; n = 10^7, delay = 0.005)
    Profile.@profile advance()
    Profile.print(
        IOContext(stdout, :displaysize => (10_000, 200));
        format = :flat,
        sortedby = :count,
        mincount = 25,
    )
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
    return nothing
end

function compare(projects)
    mktempdir() do directory
        files = String[]
        for project in projects
            revision = readchomp(`git -C $project rev-parse HEAD`)
            println((; revision, julia = VERSION, cpu = Sys.CPU_NAME))
            flush(stdout)
            file = joinpath(directory, string(length(files) + 1))
            threads = Threads.nthreads()
            command = `$(Base.julia_cmd()) --startup-file=no --threads=$threads --project=$project`
            options = `--heap-target-increment=1G --gc-sweep-always-full`
            run(`$command $options $(@__FILE__) --measure $file`)
            push!(files, file)
        end
        if length(files) == 2
            isequal(deserialize(first(files)), deserialize(last(files))) ||
                error("the two revisions reached different gas states")
            println("All saved gas values agree")
        end
    end
end

if length(ARGS) == 2 && first(ARGS) == "--measure"
    measure(last(ARGS))
elseif length(ARGS) <= 1
    compare([realpath(joinpath(@__DIR__, "..")); realpath.(ARGS)])
else
    error("Usage: annulus_gas.jl [baseline]")
end
