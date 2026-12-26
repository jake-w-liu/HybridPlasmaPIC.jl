# Repeat one part of Case 44 in the same checkout as a completed companion job.
# julia --project=. benchmark/annulus_case.jl baseline shaped
# A checkout supplied through the benchmark workflow has its own validation project.
function repeat_annulus(checkout, part)
    part in ("ring", "circle", "shaped", "gas") || error("unknown annulus part $part")
    root = realpath(checkout)
    revision = readchomp(`git -C $root rev-parse HEAD`)
    run(`git -C $root diff --exit-code HEAD --`)
    project = joinpath(root, "validation")
    script = joinpath(project, "44_toroidal_annulus_walls", "run.jl")
    directory = mkpath(joinpath(pwd(), "results", revision, part))
    println((; revision, part, julia = VERSION))
    flush(stdout)
    julia = `$(Base.julia_cmd()) --startup-file=no --project=$project --threads=auto`
    run(`$julia -e "using Pkg; Pkg.instantiate(); Pkg.status()"`)
    cp(joinpath(project, "Manifest.toml"), joinpath(directory, "Manifest.toml"))
    options = `--heap-target-increment=1G --gc-sweep-always-full`
    command = `$julia $options $script --artifact-dir $directory`
    run(addenv(command, "HPIC_ANNULUS_PART" => part))
end

length(ARGS) == 2 || error("usage: annulus_case.jl CHECKOUT PART")
repeat_annulus(ARGS...)
