# Temporary: a copy of the package in which all options of the open Hall model share one type.
using HybridPlasmaPIC, Test

function patched_copy()
    source, patched = pkgdir(HybridPlasmaPIC), joinpath(mktempdir(), "HybridPlasmaPIC.jl")
    cp(source, patched)
    run(`git -C $patched apply --stat --apply $(joinpath(@__DIR__, "open_hall_types.patch"))`)
    environment, active = mktempdir(), dirname(Base.active_project())
    for name in filter(endswith(".toml"), readdir(active))
        text = read(joinpath(active, name), String)
        write(joinpath(environment, name), replace(text, source => patched))
    end
    return source, patched, environment
end

# Run Julia in an environment and return whether it succeeds.
function run_in(environment, arguments)
    command = `$(Base.julia_cmd()) --project=$environment $arguments`
    return success(run(ignorestatus(addenv(command, "JULIA_LOAD_PATH" => "@:@stdlib"))))
end

function check_patched(tests)
    _, patched, environment = patched_copy()
    @test run_in(environment, ["-e", "using HybridPlasmaPIC; println(pkgdir(HybridPlasmaPIC))"])
    @test run_in(environment, [joinpath(patched, "test", "runtests.jl"); tests])
end
