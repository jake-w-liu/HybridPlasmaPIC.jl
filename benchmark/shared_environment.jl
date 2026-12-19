# Give another checkout of this package the environment of the current one, so that a
# comparison of two revisions differs only in their source.
#
#   julia --startup-file=no benchmark/shared_environment.jl CHECKOUT
using TOML

# Version bounds and test-only packages may differ between revisions. A difference in the
# entries below changes what the package loads, and then they are not comparable.
const LOADED = ("name", "uuid", "deps", "weakdeps", "extensions")

function share_environment(checkout)
    current = joinpath(@__DIR__, "..")
    declared(root) = filter(in(LOADED) ∘ first, TOML.parsefile(joinpath(root, "Project.toml")))
    declared(checkout) == declared(current) ||
        error("$checkout declares other dependencies than the current checkout")
    for file in ("Project.toml", "Manifest.toml")
        cp(joinpath(current, file), joinpath(checkout, file); force = true)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Usage: shared_environment.jl CHECKOUT")
    share_environment(only(ARGS))
end
