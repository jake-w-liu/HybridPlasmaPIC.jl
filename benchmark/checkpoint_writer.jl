# The original 9/10 adaptive writer predates a syntax correction in a different
# model. Prepare each project here so that it can load on the reader's Julia.
include("shared_environment.jl")

function repair_inventory(project)
    path = joinpath(project, "src", "models", "slab_gyrokinetic_pic.jl")
    old = """
    const _SlabGyroInventory = @NamedTuple{
        charge::Rational{BigInt}
        mass::Rational{BigInt}
        ne0::Rational{BigInt}
    }
    """
    # Use the declaration from 85d5694f. No adaptive or checkpoint file changes.
    fixed =
        "const _SlabGyroInventory = NamedTuple{(:charge, :mass, :ne0),NTuple{3,Rational{BigInt}}}\n"
    source = read(path, String)
    count(old, source) == 1 || error("Unexpected gyrokinetic inventory declaration")
    before = digest(path)
    write(path, replace(source, old => fixed))
    println((; file = basename(path), correction = "85d5694f", before, after = digest(path)))
end

function run_writer(root, sha, script)
    # A temporary subdirectory keeps git provenance while leaving the historical
    # checkout untouched. Only the active Project and Manifest come from the reader.
    changes = readchomp(`git -C $root status --porcelain -- src ext Project.toml`)
    isempty(changes) || error("Historical writer has local changes: $changes")
    mktempdir(abspath(root)) do project
        for entry in ("Project.toml", "src", "ext")
            cp(joinpath(root, entry), joinpath(project, entry))
        end
        sha == "ecf85641a14505dfd5d62bac220a77533fa1d239" && repair_inventory(project)
        share_environment(project)
        run(`$(Base.julia_cmd()) --startup-file=no --project=$project $script write $sha`)
    end
end
