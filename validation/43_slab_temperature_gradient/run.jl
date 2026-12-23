#!/usr/bin/env julia
#
# Case 43: the instability of a gyrokinetic slab whose ion temperature varies along x.
#
# The frequency, growth rate, shape and heat flux of the mode follow from the linear gyrokinetic
# equations, which reference.jl solves without the simulated model.

if !isdefined(@__MODULE__, :ValidationCase)
    include(joinpath(@__DIR__, "..", "common.jl"))
end
if !isdefined(@__MODULE__, :_GRADIENT)
    include(joinpath(@__DIR__, "reference.jl"))
end
if !isdefined(@__MODULE__, :_GRADIENT_BASE)
    include(joinpath(@__DIR__, "slab.jl"))
end

# Fixed before the first run of this package. Trials with an independent script had shown that the
# markers of the base setting give the growth rate and the flux to a few percent. The energy and
# the momentum are relative to those of the wave at the end.
const _GRADIENT_LIMITS = (
    frequency = 0.03,
    growth = 0.05,
    flux = 0.06,
    shape = 0.05,
    energy = 0.05,
    momentum = 0.05,
    order = 0.5,
)

const _GRADIENT_RUNS = (
    base = _GRADIENT_BASE,
    mesh = (; _GRADIENT_BASE..., cells = (24, 12, 12), rows = (12, 12)),
    steps = (; _GRADIENT_BASE..., steps = 60),
    positions = (; _GRADIENT_BASE..., positions = 96),
    speeds = (; _GRADIENT_BASE..., speeds = 64),
    moments = (; _GRADIENT_BASE..., moments = 12),
    angles = (; _GRADIENT_BASE..., angles = 16),
)

# Roots near these values for the meshes of the runs and for a perfect mesh.
const _GRADIENT_GUESSES = Dict(
    (16, 8, 8) => 0.0285 + 0.0173im,
    (24, 12, 12) => 0.0243 + 0.0189im,
    (32, 16, 16) => 0.0225 + 0.0191im,
    (64, 32, 32) => 0.0206 + 0.0192im,
    nothing => 0.0199 + 0.0192im,
)
_gradient_reference(cells) = _gradient_mode(_gradient_equations(cells), _GRADIENT_GUESSES[cells])

function _gradient_rows(label, history, fit, mode)
    (; frequency, growth, flux, shape, energy, momentum) = _GRADIENT_LIMITS
    rows = Any[]
    for (name, a, b, limit) in (
        ("frequency", real(fit.ω), real(mode.ω), frequency),
        ("growth", imag(fit.ω), imag(mode.ω), growth),
        ("heat_flux", fit.flux, mode.flux, flux),
    )
        push!(rows, ("$(label)_$name", a, b, "relative", abs(a - b) / abs(b), limit))
    end
    # What the two unstable modes cannot describe, at its largest.
    rest = maximum(fit.rest)
    push!(rows, ("$(label)_shape", rest, 0.0, "relative", rest, shape))
    # A wave with the energy W has the momentum kz*W/ω.
    (; opening, closing, wave_energy) = history
    change = (closing.energy.total - opening.energy.total) / wave_energy
    push!(rows, ("$(label)_energy_change", change, 0.0, "relative", abs(change), energy))
    wave_momentum = mode.equations.kz * wave_energy / abs(mode.ω)
    change = (closing.parallel_momentum - opening.parallel_momentum) / wave_momentum
    push!(rows, ("$(label)_momentum_change", change, 0.0, "relative", abs(change), momentum))
    changed = Float64(closing.number != opening.number)
    push!(rows, ("$(label)_number_changed", changed, 0.0, "absolute", changed, 0.0))
    return rows
end

function case_43_slab_temperature_gradient(artifact_dir::AbstractString; runs = _GRADIENT_RUNS)
    id = "43_slab_temperature_gradient"
    mkpath(artifact_dir)
    modes = Dict(cells => _gradient_reference(cells) for cells in keys(_GRADIENT_GUESSES))
    rows = Any[]

    # One mode and its mirror image grow faster than 0.0015, and no other wave with this ky and kz.
    roots = _gradient_count(modes[(16, 8, 8)].equations, -0.3 + 0.0015im, 0.3 + 0.2im)
    push!(rows, ("unstable_modes", roots, 2.0, "absolute", abs(roots - 2), 1e-6))
    # The mesh acts through the particle shape alone, with an error of second order.
    exact = modes[nothing]
    coarse, fine = (abs(modes[cells].ω - exact.ω) for cells in ((32, 16, 16), (64, 32, 32)))
    order = log2(coarse / fine)
    push!(rows, ("mesh_order", order, 2.0, "absolute", abs(order - 2), _GRADIENT_LIMITS.order))

    results = Vector{Any}(undef, length(runs))
    work(run) = run.positions * run.speeds * run.moments * prod(run.rows) * run.steps * run.angles
    Threads.@threads :greedy for k in sort(eachindex(results); by = k -> work(runs[k]), rev = true)
        history = _gradient_history(runs[k], modes[runs[k].cells])
        results[k] = (; history, fit = _gradient_fit(history, modes[runs[k].cells]))
        println("$(keys(runs)[k]) ", (; results[k].fit.ω, results[k].fit.flux, history.cost...))
        flush(stdout)
    end
    for (name, (; history, fit)) in zip(keys(runs), results)
        append!(rows, _gradient_rows(name, history, fit, modes[runs[name].cells]))
        path = joinpath(artifact_dir, "$(id)_$name.csv")
        columns = (history.times, real.(fit.amplitude), imag.(fit.amplitude), fit.mirror, fit.rest)
        header = ("time", "amplitude_real", "amplitude_imag", "mirror_share", "rest", "heat_flux")
        _write_csv(path, header, zip(columns..., history.flux))
    end
    costs = [(name, values(result.history.cost)...) for (name, result) in zip(keys(runs), results)]
    header = ("run", "markers", "seconds", "peak_memory_MB_of_the_process")
    _write_csv(joinpath(artifact_dir, "$(id)_costs.csv"), header, costs)

    artifact = joinpath(artifact_dir, "$(id).csv")
    _write_metric_csv(artifact, rows)
    return _metric_rows_to_results(;
        id,
        category = "gyrokinetic_instability",
        reference_kind = "independent_linear_solution",
        reference = "Linear full-f gyrokinetic equations of a slab, solved in reference.jl",
        rows,
        artifact,
        notes = "One growing mode and its mirror image, fitted over the whole run.",
    )
end

VALIDATION_CASE = ValidationCase(
    id = "43_slab_temperature_gradient",
    default = false,
    description = "Temperature-gradient instability of a gyrokinetic slab against linear theory.",
    runner = case_43_slab_temperature_gradient,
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
