# Read files from a trusted writer on a different platform. The outer
# stochastic composition records both the Julia runtime and the OS/CPU.
include("radix.jl")

function check_collision_platform(path, profile, g, h)
    saved = deserialize(path)
    witness = deserialize(path * ".witness")
    local_runtime = H._collisional_runtime()
    saved.runtime.julia == local_runtime.julia || error("Use the same Julia version")
    saved.runtime.word_size == local_runtime.word_size || error("Word sizes differ")
    (saved.runtime.arch, saved.runtime.kernel) != (local_runtime.arch, local_runtime.kernel) ||
        error("Use radix.jl check on the writer platform")
    for (load!, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
        run = build(profile, g, h, true)
        probe(inner(first(run)).g) == witness.fixed || error("Fixed arithmetic changed")
        advance!(run, h)
        before = deepcopy(H._checkpoint_state(run...))
        try
            load!(run..., file)
            error("Accepted foreign stochastic state")
        catch e
            e isa ArgumentError &&
                e.msg ==
                "collisional EMPIC checkpoint requires the same Julia runtime and platform" ||
                rethrow()
        end
        same(before, H._checkpoint_state(run...)) || error("Failed load modified the reader")
    end
    println((; case = basename(path), writer = saved.runtime, rejected = 2, unchanged = 2))
end

function cross(directories)
    isempty(directories) && error("Provide the directories from radix.jl write")
    println((;
        reader = H._collisional_runtime(),
        cpu = Sys.cpu_info()[1].model,
        fftw = Base.pkgversion(FFTW),
    ))
    for directory in directories
        println((; directory = basename(directory)))
        for T in (Float32, Float64), profile in PROFILES
            name, model, n = profile
            g = grid(T, n, true)
            h = T(1 / (8 * maximum(n)))
            path = joinpath(directory, string(name, "-", T))
            if model === CollisionalEMPICStepper
                check_collision_platform(path, profile, g, h)
            else
                check(path, profile, g, h)
            end
            flush(stdout)
        end
    end
end
cross(ARGS)
