using HybridPlasmaPIC: TPSOnset
using TOML

function onset_beam(d, nenergy)
    return TPSOnset.ReflectedBeam(;
        rise = d["rise"],
        cutoff = d["cutoff"],
        fall = d["fall"],
        amplitude = d["amplitude"],
        mirror_ratio = d["mirror_ratio"],
        length_m = d["length_m"],
        v0_m_s = d["v0_m_s"],
        nu_s_inv = d["nu_s_inv"],
        emin_kev = d["emin_kev"],
        emax_kev = d["emax_kev"],
        number_flux_index = d["number_flux_index"],
        nenergy,
    )
end

"""
    load_onset_inputs(compact_inputs; python=get(ENV,"PYTHON","python3"), nenergy=32)

Decode and hash the four named P3 snapshots and the physical driver. No result
archive is needed. All reconstruction and energy/velocity response are Julia.
"""
function load_onset_inputs(compact_inputs; python = get(ENV, "PYTHON", "python3"), nenergy = 32)
    bridge = joinpath(@__DIR__, "primary_inputs.py")
    raw = TOML.parse(read(`$python $bridge $compact_inputs`, String))
    return reconstruct_onset_states(raw, nenergy)
end

# Both primary file formats supply the actual counts, bin edges, and separately
# reduced parallel moments. Reconstruct them with one normalization convention.
function reconstruct_onset_states(raw, nenergy)
    d = raw["driver"]
    beam = onset_beam(d, nenergy)
    states = Dict{String,TPSOnset.FrozenState}()
    beam_current = Dict{String,Float64}()
    for (name, h) in raw["observations"]
        h["t"] == beam.t || error("$name: wrong freeze time")
        species(sp) = (
            counts = h[sp*"_counts"],
            edges = h[sp*"_edges"],
            count = h["N"*sp],
            mean = h[sp*"_parallel_mean"],
            variance = h[sp*"_parallel_variance"],
        )
        states[name] = TPSOnset.frozen_state(
            h["t"],
            h["ne"],
            h["ni"],
            h["nref"],
            d["bath_proton_mass_ratio"],
            species("e"),
            species("i"),
        )
        beam_current[name] = h["beam_current"]
    end
    return (; states, beam, input_sha256 = raw["input_sha256"], beam_current, driver = d)
end
