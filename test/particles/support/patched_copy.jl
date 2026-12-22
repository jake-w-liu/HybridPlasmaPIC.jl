# Run tests in a copy of the package to which patches of this folder have been applied.
using HybridPlasmaPIC, Test

# The patched copy, and a function that gives commands for Julia in the environment of the copy.
function patched_copy(patches)
    source, copy = pkgdir(HybridPlasmaPIC), joinpath(mktempdir(), "HybridPlasmaPIC.jl")
    cp(source, copy)
    for patch in patches
        run(`git -C $copy apply --stat --apply $(joinpath(@__DIR__, patch))`)
    end
    environment, active = mktempdir(), dirname(Base.active_project())
    for name in filter(endswith(".toml"), readdir(active))
        text = read(joinpath(active, name), String)
        write(joinpath(environment, name), replace(text, source => copy))
    end
    function julia(arguments, variables...)
        command = `$(Base.julia_cmd()) --project=$environment $arguments`
        return ignorestatus(addenv(command, "JULIA_LOAD_PATH" => "@", variables...))
    end
    return copy, julia
end

function run_patched(patches, tests)
    copy, julia = patched_copy(patches)
    @test success(run(julia(["-e", "using HybridPlasmaPIC; println(pkgdir(HybridPlasmaPIC))"])))
    @test success(run(julia([joinpath(copy, "test", "runtests.jl"); tests])))
end
