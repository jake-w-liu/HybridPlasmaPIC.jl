# The source benchmarks each supply build, measure, advance! and diagnose. Compare leaf
# values, including signed zeros. BigInts can share storage differently after serialization.
# The two revisions must use the same schema.
Base.@nospecializeinfer function same(@nospecialize(a), @nospecialize(b))
    typeof(a) === typeof(b) || return false
    if a isa AbstractArray
        axes(a) == axes(b) || return false
        eltype(a) <: Number && return isequal(a, b)
        return all(i -> same(a[i], b[i]), eachindex(a))
    elseif a isa Union{Number,AbstractString,Symbol,Type} || nfields(a) == 0
        return isequal(a, b)
    end
    return all(i -> same(getfield(a, i), getfield(b, i)), 1:nfields(a))
end

function replay(name, directory)
    path = joinpath(directory, string(name))
    saved, after = deserialize(path), deserialize(path * ".next")
    report = deserialize(path * ".diagnostics")
    for (restore!, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
        # A model with owned particles has only one argument to restore.
        simulation = build(name)
        restore!(simulation..., file)
        state() = HybridPlasmaPIC._checkpoint_state(simulation...)
        same(saved, state()) || error("$(restore!) changed the saved state of $name")
        same(report, diagnose(simulation...)) ||
            error("$(restore!) changed the diagnostics of $name")
        advance!(simulation...)
        same(after, state()) || error("$(restore!) changed the next step of $name")
    end
    println(name, " repeated the next step from the checkpoint and the archive")
    return nothing
end

function compare(names; details...)
    root = realpath(joinpath(@__DIR__, ".."))
    baselines = filter(file -> occursin(r"^baseline\d*$", file), readdir(root))
    mktempdir() do directory
        for folder in ["."; baselines]
            project = joinpath(root, folder)
            output = folder == "." ? directory : mkdir(joinpath(directory, folder))
            revision = readchomp(`git -C $project rev-parse HEAD`)
            println((; revision, julia = VERSION, cpu = Sys.CPU_NAME, details...))
            flush(stdout)
            file = abspath(PROGRAM_FILE)
            script = `$(Base.julia_cmd()) --startup-file=no --project=$project $file`
            run(`$script measure $output $names`)
            run(`$script replay $output $names`)
            folder == "." && continue
            for name in names, suffix in ("", ".next", ".diagnostics")
                file = name * suffix
                old = deserialize(joinpath(output, file))
                new = deserialize(joinpath(directory, file))
                same(old, new) || error("Different states for $file at $revision")
            end
            println("All saved values agree with ", revision)
        end
    end
end
