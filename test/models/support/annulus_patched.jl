# Temporary: copies of the package with proposed changes, and Julia processes that load them.
using HybridPlasmaPIC, Test

const SOURCE, ACTIVE = pkgdir(HybridPlasmaPIC), dirname(Base.active_project())

function patched(patches...)
    copy, environment = joinpath(mktempdir(), "HybridPlasmaPIC.jl"), mktempdir()
    cp(SOURCE, copy)
    for patch in patches
        run(`git -C $copy apply --stat --apply $(joinpath(@__DIR__, patch))`)
    end
    for name in filter(endswith(".toml"), readdir(ACTIVE))
        text = read(joinpath(ACTIVE, name), String)
        write(joinpath(environment, name), replace(text, SOURCE => copy))
    end
    return copy, environment
end

function julia(environment, arguments)
    command = `$(Base.julia_cmd()) --project=$environment $arguments`
    return success(run(ignorestatus(addenv(command, "JULIA_LOAD_PATH" => "@:@stdlib"))))
end
