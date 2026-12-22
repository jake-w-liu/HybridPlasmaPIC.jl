# Run tests in a copy of the package to which patches of this folder have been applied.
using HybridPlasmaPIC, Test

function run_patched(patches, tests)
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
    function julia(arguments)
        command = `$(Base.julia_cmd()) --project=$environment $arguments`
        return run(ignorestatus(addenv(command, "JULIA_LOAD_PATH" => "@")))
    end
    @test success(julia(["-e", "using HybridPlasmaPIC; println(pkgdir(HybridPlasmaPIC))"]))
    @test success(julia([joinpath(copy, "test", "runtests.jl"); tests]))
end
