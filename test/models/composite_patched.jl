# Temporary: the tests of the composite models in the package as it is and in a patched copy.
using HybridPlasmaPIC, Test

const SOURCE, ACTIVE = pkgdir(HybridPlasmaPIC), dirname(Base.active_project())
const PATCHES = ["composite_refinement_type", "composite_storage_pairs", "composite_dead_code"]
const TESTS = [
    "meshes/cartesian_amr",
    "meshes/cartesian_composite",
    "meshes/static_amr",
    "coupling/cartesian_composite",
    "coupling/composite_cloud",
    "fields/cartesian_composite",
    "models/adaptive_composite",
    "models/dynamic_composite",
    "models/static_composite",
]

function patched_copy()
    copy, environment = joinpath(mktempdir(), "HybridPlasmaPIC.jl"), mktempdir()
    cp(SOURCE, copy)
    for name in PATCHES
        run(`git -C $copy apply --stat --apply $(joinpath(@__DIR__, "support", "$name.patch"))`)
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

for (variant, (root, environment)) in ("patched" => patched_copy(), "source" => (SOURCE, ACTIVE))
    # Compile the package first, so that the times of the tests do not contain it.
    @test julia(environment, ["-e", "using HybridPlasmaPIC; println(pkgdir(HybridPlasmaPIC))"])
    println("VARIANT $variant")
    @test julia(environment, [joinpath(root, "test", "runtests.jl"); TESTS])
end
