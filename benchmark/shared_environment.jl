# Give another checkout of this package the environment of the current one, so that a
# comparison of two revisions differs only in their source.
#
#   julia --startup-file=no benchmark/shared_environment.jl CHECKOUT
using TOML

# Version bounds may differ between revisions. Any other difference in Project.toml
# changes what the package loads, and then the revisions are not comparable.
function share_environment(checkout)
    current = joinpath(@__DIR__, "..")
    declared(root) = filter(!=("compat") ∘ first, TOML.parsefile(joinpath(root, "Project.toml")))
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
