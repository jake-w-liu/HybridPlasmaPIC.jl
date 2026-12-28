include("check.jl")
function fullrun(files)
    failed = false
    for name in files
        try
            if name == "package"
                append!(
                    ARGS,
                    [
                        "particles/collisions",
                        "particles/ionization_bounds",
                        "integrators/ionizing_electrostatic",
                    ],
                )
                include(joinpath(pwd(), "test/runtests.jl"))
            else
                include(name)
            end
        catch err
            showerror(stderr, err, catch_backtrace())
            println(stderr)
            failed = true
        end
    end
    failed && error("see above")
end
fullrun(("cost.jl", "scaledcheck.jl", "physical.jl", "both.jl", "angles.jl", "package"))
@show Sys.maxrss()
