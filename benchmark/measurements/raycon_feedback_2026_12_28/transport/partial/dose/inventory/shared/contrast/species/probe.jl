using HybridPlasmaPIC, Serialization, LinearAlgebra, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert VERSION >= v"1.13.0" &&
        Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
include(
    joinpath(
        pwd(),
        "benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dose/inventory/setup.jl",
    ),
)
note(x) = (println(x); flush(stdout))
note((VERSION, Threads.nthreads(), BLAS.get_num_threads(), FFTW.get_num_threads(), pathof(H)))
function anchor(mode)
    T = mode == :joint ? Float32 : Float64
    pop = mode == :joint ? HALVES : [DEUTERIUM]
    cfg = setup(pop...; T)
    cfg = (; cfg..., launch = (; cfg.launch..., s = 0.62, sigma_span = 1e-5))
    both = (; SURFACE..., flux_surfaces = (0.4, 0.401), blend_span = (0.1, 0.5))
    deposition = T == Float32 ? :resolved : :midpoint
    e = electrons(cfg; feedback = both, deposition)
    i =
        mode == :joint ? joint(cfg; feedback = (; both..., ion_populations = PAIRS), deposition) :
        ions(cfg; feedback = both, deposition)
    pe = T(Q(cfg.base.T[1]) / i.ray.temperature)
    populations = [beams(cfg, 1, 1, 1 / length(pop), pe) for _ in pop]
    beta0 = toroidal_annulus_vacuum_flux(cfg.mesh; strength = 1.0)
    st = ToroidalAnnulusHybridPIC(
        cfg.mesh,
        populations;
        beta0,
        pe0 = fill(pe, cfg.mesh.n),
        pressure_reservoir = (pe, pe),
        rf_heating = e,
        ion_rf_heating = mode == :joint ? i : nothing,
    )
    return st
end
function edit(s, mode, div)
    changed = deepcopy(s)
    if mode == :joint
        m = changed.ion_rf_phase.moments
        part = m[3, 1] / div
        m[3, 1] -= part
        m[5, 1] += part
    else
        samples = changed.rf_feedback.samples
        for j = 1:2
            n, t = samples[j]
            samples[j] = (n, t * j / div)
        end
    end
    return changed
end
function probe(st, saved, mode, div)
    s = edit(saved, mode, div)
    volumes = H._tah_metric(st.mesh).volumes
    nt = st.mesh.n[3]
    rows = st.rf_heating.projection
    a, b = map(Dict, rows)
    @assert keys(a) == keys(b)
    local_ratio = extrema(b[k] / a[k] for k in keys(a))
    lo, hi = extrema((b[k] - a[k]) / (nt * volumes[k]) for k in keys(a))
    if mode == :joint
        m = s.ion_rf_phase.moments
        d = [m[i, 2] - m[i, 1] for i in (3, 5)]
        cap = 2 * s.last_report.before[1] * (1 + Q(eps(Float32)) / 2)^3 / 3
        @assert lo * cap <= sum(d) <= hi * cap
        share = sum(change / (change > 0 ? hi : lo) for change in d) / cap
        @assert share > 1
        @assert all(i -> sum(m[3:2:5, i]) == sum(saved.ion_rf_phase.moments[3:2:5, i]), 1:2)
        note((;
            mode,
            div,
            share = Float64(share),
            individual = all(x -> lo * cap <= x <= hi * cap, d),
            ratio = map(Float64, local_ratio),
        ))
    else
        n, t = first(s.rf_feedback.samples)
        unit = Q(st.rf_heating.ray.units[1])
        scale = unit * Q(st.rf_heating.ray.temperature)
        cap = (Q(st.closure.γ) - 1) * s.last_report.before[3]
        a, b = map(pair -> prod(Q, pair) / scale, s.rf_feedback.samples)
        @assert lo * cap <= b - a <= hi * cap && b / a > last(local_ratio)
        note((;
            mode,
            div,
            ratio = Float64(b / a),
            cap = map(Float64, local_ratio),
            delta = Float64((b - a) / (hi * cap)),
        ))
    end
    result = try
        H._tah_rf_opening_inventory(
            st,
            volumes,
            s.last_report,
            s.rf_feedback,
            get(s, :ion_rf_phase, nothing),
        )
        "accepted"
    catch e
        e isa ArgumentError || rethrow()
        sprint(showerror, e)
    end
    note((; mode, div, inventory = result))
    return s
end
function trial(mode, st, saved, patched, scratch)
    @assert isequal(st._configuration, saved.configuration)
    H._tah_rf_opening_inventory(
        st,
        H._tah_metric(st.mesh).volumes,
        saved.last_report,
        saved.rf_feedback,
        get(saved, :ion_rf_phase, nothing),
    )
    begin
        load_checkpoint!(st, joinpath(ARGS[1], string(mode) * ".raw"))
        load_archive!(st, joinpath(ARGS[1], string(mode) * ".arc"))
        note((mode, :original_restored, patched))
    end
    for div in (mode == :joint ? (40, 2) : (128,))
        s = probe(st, saved, mode, div)
        begin
            for (ext, reader) in (("raw", load_checkpoint!), ("arc", load_archive!))
                target = joinpath(scratch, string(mode) * ".damaged." * ext)
                if ext == "raw"
                    serialize(target, s)
                else
                    archive = H.load_run(joinpath(ARGS[1], string(mode) * ".arc"))
                    H.save_run(target, s, archive.meta)
                end
                result = try
                    reader(st, target)
                    "accepted"
                catch e
                    e isa ArgumentError || rethrow()
                    sprint(showerror, e)
                end
                note((; mode, div, ext, patched, result))
                @assert patched ? occursin("opening", result) : result == "accepted"
                expected = patched ? saved : s
                @assert st.rf_feedback.samples == expected.rf_feedback.samples
                if mode == :joint
                    @assert st.ion_rf_phase.moments == expected.ion_rf_phase.moments
                end
                @assert st.fields.pe == saved.fields.pe && st.time == saved.time
            end
        end
    end
end
const patched = isdefined(H, :_tah_rf_proportions_fit)
@assert length(ARGS) == 1
mktempdir() do scratch
    for mode in (:joint, :electron)
        saved = deserialize(joinpath(ARGS[1], string(mode) * ".raw"))
        trial(mode, anchor(mode), saved, patched, scratch)
    end
end
note((:ok, Sys.maxrss()))
