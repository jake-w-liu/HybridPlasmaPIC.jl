using Serialization
note(x) = (println(x); flush(stdout))
function agrees(@nospecialize(a), @nospecialize(b))
    a === b && return true
    typeof(a) === typeof(b) || return false
    if a isa AbstractArray
        return axes(a) == axes(b) && all(i -> agrees(a[i], b[i]), eachindex(a, b))
    end
    if a isa Union{Number,Symbol,Type,AbstractString} || isbitstype(typeof(a))
        return isequal(a, b)
    end
    return all(i -> agrees(getfield(a, i), getfield(b, i)), 1:nfields(a))
end

module Contrast262
include(
    joinpath(
        pwd(),
        "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/inventory/setup.jl",
    ),
)
using Main: agrees, note
const FIXED = isdefined(H, :_tah_rf_neighbor_inventory)
const MODELS = (
    (:electron, Float64),
    (:ion, Float64),
    (:both, Float64),
    (:separate, Float64),
    (:reverse, Float32),
    (:joint, Float32),
)
const DIR = joinpath(only(ARGS), FIXED ? "post" : "pre")
mkpath(DIR)
function make((which, T))
    parts = which === :joint ? 2 : 1
    cfg = setup((parts == 1 ? [DEUTERIUM] : HALVES)...; T)
    cfg = (; cfg..., launch = (; cfg.launch..., s = 0.62, sigma_span = 1e-5))
    row(labels) = (; SURFACE..., flux_surfaces = labels, blend_span = (0.1, 0.5))
    both = row((0.4, 0.401))
    erow = which === :separate ? row((0.4,)) : which === :reverse ? row((0.401,)) : both
    irow = which === :separate ? row((0.401,)) : which === :reverse ? row((0.4,)) : both
    deposition = T === Float32 ? :resolved : :midpoint
    e = electrons(cfg; feedback = erow, deposition)
    i =
        parts == 1 ? ions(cfg; feedback = irow, deposition) :
        joint(cfg; feedback = (; irow..., ion_populations = PAIRS), deposition)
    pe = T(Q(cfg.base.T[1]) / i.ray.temperature)
    populations = [beams(cfg, 1, 1, 1 / parts, pe) for _ = 1:parts]
    return plasma(
        cfg,
        populations,
        pe;
        rf_heating = which === :ion ? nothing : e,
        ion_rf_heating = which === :electron ? nothing : i,
    )
end

function edit(s, mode, what)
    changed = deepcopy(s)
    if hasproperty(changed, :rf_feedback) && mode !== :reverse
        samples = changed.rf_feedback.samples
        n, t = samples[1]
        samples[1] = what === :density ? (n / 2, 2t) : what === :pressure ? (n, t / 2) : (n, t)
    end
    if hasproperty(changed, :ion_rf_phase) && mode !== :separate
        m = changed.ion_rf_phase.moments
        if m isa Matrix
            rows =
                what === :density ? (2:2:size(m, 1)) : what === :pressure ? (1:1) : (3:2:size(m, 1))
            m[rows, 1] ./= 2
        else
            k = what === :density ? 1 : what === :pressure ? 3 : 2
            m[1] = Base.setindex(m[1], m[1][k] / 2, k)
        end
    end
    changed
end

# Use the model's exact row weights with a separate closed-form ring
# metric and generous positive slack for Float32 geometry and rounding.
function witness(st, s, what)
    observations = Dict{Float64,Tuple{Dict{CartesianIndex{2},Float64},Float64}}()
    if hasproperty(s, :rf_feedback)
        h = st.rf_heating
        for ((n, t), r, label) in zip(s.rf_feedback.samples, h.projection, h.ray.labels)
            v =
                what === :density ? n / h.ray.units[1] :
                n * t / (h.ray.units[1] * h.ray.temperature)
            observations[label] = (Dict(r), Float64(v))
        end
    end
    if hasproperty(s, :ion_rf_phase)
        h = st.ion_rf_heating
        a = s.ion_rf_phase.moments
        for (j, (r, label)) in enumerate(zip(h.projection, h.ray.labels))
            v = if a isa Matrix
                what === :density ? sum(a[2:2:end, j]) :
                what === :pressure ? a[1, j] : sum(a[3:2:end, j])
            else
                a[j][what === :density ? 1 : what === :pressure ? 3 : 2]
            end
            observations[label] = (Dict(r), Float64(v))
        end
    end
    r1, x = observations[0.4]
    r2, y = observations[0.401]
    mesh = st.mesh
    function volume(a)
        i, j = Tuple(a)
        r = Float64(mesh.r_inner) + (i - 1) * Float64(mesh.dx[1])
        R = Float64(mesh.R0) + r * cospi(2 * (j - 1) / mesh.n[2])
        half = i in (1, mesh.n[1]) ? 0.5 : 1.0
        half * r * R * Float64(mesh.elongation) * (2pi)^2 * Float64(mesh.dx[1]) / mesh.n[2]
    end
    weights = [(get(r2, I, 0.0) - get(r1, I, 0.0)) / volume(I) for I in union(keys(r1), keys(r2))]
    before = s.last_report.before
    cap =
        what === :density ? sum(p -> Float64(p.q) * sum(Float64, p.weight), st.owners) :
        what === :pressure ? Float64(before[3]) * (Float64(st.closure.γ) - 1) :
        Float64(before[1]) * 2 / 3
    limit = maximum(weights) * cap * 1.0001 + 1e-4
    @assert (y - x) > 2limit
    (; lower = x, upper = y, difference = y - x, limit, factor = (y - x) / limit)
end
function trial(spec)
    mode, T = spec
    run = make(spec)
    path = joinpath(DIR, string(mode))
    step!(run..., T(STEP))
    save_checkpoint(path * ".raw", run...)
    archive_run(path * ".arc", run...)
    archive = H.load_run(path * ".arc")
    saved = archive.state
    @assert agrees(saved, deserialize(path * ".raw"))
    step!(run..., T(STEP))
    expected = H._checkpoint_state(run...)
    n = 0
    for what in (
        mode in (:electron, :separate, :reverse) ? (:density, :pressure) :
        (:density, :pressure, :thermal)
    )
        changed = edit(saved, mode, what)
        observations = witness(first(run), changed, what)
        serialize(path * ".bad.raw", changed)
        H.save_run(path * ".bad.arc", changed, archive.meta)
        for (reader, ext) in ((load_checkpoint!, "raw"), (load_archive!, "arc"))
            result = try
                reader(run..., path * ".bad." * ext)
                "accepted"
            catch err
                err isa ArgumentError || rethrow()
                sprint(showerror, err)
            end
            note((; mode, what, ext, observations..., result))
            if FIXED
                @assert occursin("opening", result)
                @assert agrees(expected, H._checkpoint_state(run...))
            else
                @assert result == "accepted"
                @assert agrees(changed, H._checkpoint_state(run...))
                H._restore_checkpoint_state!(run..., deepcopy(expected))
            end
            n += 1
        end
    end
    for (reader, ext) in ((load_checkpoint!, "raw"), (load_archive!, "arc"))
        reader(run..., path * "." * ext)
        @assert agrees(saved, H._checkpoint_state(run...))
        step!(run..., T(STEP))
        @assert agrees(expected, H._checkpoint_state(run...))
        @assert iszero(toroidal_annulus_diagnostics(run...).accounting_defect)
    end
    note((; mode, invalid_files = n, fixed = FIXED, continuations = 2))
end
for s in MODELS
    trial(s)
end
end
