#!/usr/bin/env julia
#
# Case 40: a plasma that drains onto two conducting plates, in this package and in WarpX.
#
# WarpX is an independent electromagnetic PIC code. The workflow installs the pinned packages of
# environment.lock. Set WARPX_PREFIX to the directory of this environment. A missing environment
# or an unreadable result is a failed check, not a skip.

if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
using HybridPlasmaPIC, Random, SHA, TOML
if !isdefined(@__MODULE__, :_SLAB)
    include(joinpath(@__DIR__, "slab.jl"))
end

const _SLAB_GRIDS = ((cells = 48, markers = 128), (cells = 96, markers = 64))
const _SLAB_SEEDS = 1:4

function _warpx_slab_histories(prefix, directory)
    binaries = joinpath(prefix, "bin")
    names = filter(startswith("warpx.1d."), isdir(binaries) ? readdir(binaries) : String[])
    length(names) == 1 || error("WARPX_PREFIX has no WarpX for one dimension: $(repr(prefix))")
    warpx, python = joinpath(binaries, only(names)), joinpath(binaries, "python")
    inputs, reader = joinpath(@__DIR__, "slab_inputs"), joinpath(@__DIR__, "slab_history.py")
    histories = map(_SLAB_GRIDS) do (; cells, markers)
        map(_SLAB_SEEDS) do seed
            run_directory = mkpath(joinpath(directory, "warpx_nx$(cells)_seed$seed"))
            per_time = _slab_steps_per_time(cells)
            arguments = [
                "amr.n_cell=$cells",
                "max_step=$(round(Int, per_time * _SLAB.duration))",
                "warpx.random_seed=$seed",
                "my_constants.steps_per_time=$per_time",
                "slab.intervals=$(round(Int, per_time * _SLAB_SAMPLE))",
                "slab.file_prefix=slab",
                "electrons.num_particles_per_cell_each_dim=$markers",
                "ions.num_particles_per_cell_each_dim=$markers",
            ]
            log = joinpath(run_directory, "warpx.txt")
            run(pipeline(Cmd(`$warpx $inputs $arguments`; dir = run_directory); stdout = log))
            path = joinpath(run_directory, "history.csv")
            run(`$python -I $reader $(joinpath(run_directory, "slab")) $path`)
            _read_slab_history(path)
        end
    end
    digest(path) = bytes2hex(open(sha256, path))
    receipt = Dict(
        "executable" => basename(warpx),
        "sha256" => Dict(
            "executable" => digest(warpx),
            "inputs" => digest(inputs),
            "reader" => digest(reader),
            "environment" => digest(joinpath(@__DIR__, "environment.lock")),
        ),
        "seeds" => collect(_SLAB_SEEDS),
        "cells" => [grid.cells for grid in _SLAB_GRIDS],
    )
    return histories, receipt
end

function case_40_warpx_plasma_slab(artifact_dir::AbstractString)
    id = "40_warpx_plasma_slab"
    mkpath(artifact_dir)
    external, receipt = _warpx_slab_histories(get(ENV, "WARPX_PREFIX", ""), artifact_dir)
    open(joinpath(artifact_dir, "$(id)_warpx.toml"), "w") do io
        TOML.print(io, receipt; sorted = true)
    end

    # The last job has heavier ions. The comparison must tell it from WarpX.
    coarse, fine = _SLAB_GRIDS
    jobs = [(grid, seed, _SLAB.ion_mass) for grid in _SLAB_GRIDS for seed in _SLAB_SEEDS]
    push!(jobs, (coarse, 1, 36.0))
    histories = Vector{Matrix{Float64}}(undef, length(jobs))
    Threads.@threads :greedy for k in reverse(eachindex(jobs))
        grid, seed, ion_mass = jobs[k]
        seconds = @elapsed histories[k] = _slab_history(grid.cells, grid.markers, seed; ion_mass)
        println("cells $(grid.cells) seed $seed ion mass $ion_mass: $(round(Int, seconds)) s")
        name = "local_nx$(grid.cells)_seed$(seed)_mass$(round(Int, ion_mass)).csv"
        _write_csv(joinpath(artifact_dir, name), _SLAB_COLUMNS, eachrow(histories[k]))
    end
    count = length(_SLAB_SEEDS)
    ours = map(_slab_ensemble, (histories[1:count], histories[(count+1):2count]))
    theirs = map(_slab_ensemble, external)

    means(ensemble) = [key => value.mean for (key, value) in ensemble]
    rows, table = Any[], Any[]
    for (label, a, b) in (
        ("between_codes", ours[2], theirs[2]),
        ("local_convergence", ours[1], ours[2]),
        ("warpx_convergence", theirs[1], theirs[2]),
    )
        for d in _slab_differences(means(a), means(b))
            name = "$(d.name)_$(round(Int, d.time))_$label"
            push!(rows, (name, d.difference, 0.0, "absolute", d.difference, d.limit))
        end
    end
    # The seeds must leave an error well below the limits.
    noise = maximum((ours..., theirs...)) do ensemble
        maximum(ensemble) do (key, value)
            _slab_rms(value.error) / _SLAB_LIMITS[first(key)]
        end
    end
    push!(rows, ("largest_standard_error_over_limit", noise, 0.0, "absolute", noise, 0.5))
    heavier = _slab_differences(_slab_observables(last(histories)), means(theirs[1]))
    seen = maximum(d -> d.difference / d.limit, heavier)
    push!(rows, ("heavier_ions_are_refused", seen, 2.0, "margin", max(0.0, 2.0 - seen), 0.0))

    for (code, ensembles) in (("local", ours), ("warpx", theirs)),
        (grid, ensemble) in zip(_SLAB_GRIDS, ensembles),
        ((name, time), value) in ensemble,
        i in eachindex(value.mean)

        push!(table, (code, grid.cells, name, time, i, value.mean[i], value.error[i]))
    end
    header = ("code", "cells", "quantity", "time", "bin", "mean", "standard_error")
    _write_csv(joinpath(artifact_dir, "$(id)_observables.csv"), header, table)
    artifact = joinpath(artifact_dir, "$(id).csv")
    _write_metric_csv(artifact, rows)
    return _metric_rows_to_results(;
        id,
        category = "external_plasma_code",
        reference_kind = "external_plasma_code",
        reference = "WarpX 26.12: plasma between two collecting plates",
        rows,
        artifact,
        notes = "Same physics in both codes, four seeds at each resolution.",
    )
end

VALIDATION_CASE = ValidationCase(
    id = "40_warpx_plasma_slab",
    default = false,
    description = "Plasma draining onto two plates in this package and in WarpX.",
    runner = case_40_warpx_plasma_slab,
)

if abspath(PROGRAM_FILE) == @__FILE__
    exit(
        _run_single_case_main(
            VALIDATION_CASE,
            ARGS;
            default_artifact_dir = joinpath(@__DIR__, "artifacts"),
        ),
    )
end
