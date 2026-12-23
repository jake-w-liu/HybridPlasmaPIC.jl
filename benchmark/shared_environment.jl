# Give another checkout of this package the environment of the current one, so that a
# comparison of two revisions differs only in their source.
#
#   julia --startup-file=no benchmark/shared_environment.jl CHECKOUT
using TOML

# Version bounds and test-only packages may differ between revisions. The entries below decide
# what the package loads. The older checkout may only have dependencies that are gone since, and
# those are added to its environment without a change of any other version.
const LOADED = ("name", "uuid", "deps", "weakdeps", "extensions")

function share_environment(checkout)
    current = joinpath(@__DIR__, "..")
    declared(root) = filter(in(LOADED) ∘ first, TOML.parsefile(joinpath(root, "Project.toml")))
    older, newer = declared(checkout), declared(current)
    dropped = filter(!in(newer["deps"]), older["deps"])
    merge!(newer["deps"], dropped)
    older == newer || error("$checkout declares other dependencies than the current checkout")
    for file in ("Project.toml", "Manifest.toml")
        cp(joinpath(current, file), joinpath(checkout, file); force = true)
    end
    isempty(dropped) && return nothing
    packages = join(("(; name = $(repr(p)), uuid = $(repr(id)))" for (p, id) in dropped), ", ")
    code = "using Pkg; Pkg.add([$packages]; preserve = PRESERVE_ALL)"
    julia = `$(Base.julia_cmd()) --startup-file=no --project=$checkout`
    run(addenv(`$julia -e $code`, "JULIA_PKG_PRECOMPILE_AUTO" => "0"))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Usage: shared_environment.jl CHECKOUT")
    share_environment(only(ARGS))
end
