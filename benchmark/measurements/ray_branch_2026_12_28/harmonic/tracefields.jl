module Finiteness
using HybridPlasmaPIC, LinearAlgebra
const R = HybridPlasmaPIC.Raycon
const mesh =
    ToroidalAnnulusGrid((3, 5, 3); R0 = 2.0, r_inner = 0.25, r_outer = 0.5, elongation = 1.6)
const p = R.cmod_parameters()
const u = R.cmod_units()
const base = R.trace_rays(
    u,
    p;
    s = 0.4,
    theta = 0.001,
    kr = -31.5inertial_length(u),
    kz = 0.0,
    amplitude = true,
    sigma_span = 0.001,
    max_conversions = 0,
)
for (section, name) in (
    (:rays, :sigma),
    (:rays, :y),
    (:amplitude, :phase),
    (:amplitude, :W),
    (:amplitude, :lnE2),
    (:amplitude, :lnP),
)
    data = deepcopy(base)
    array = getproperty(only(getproperty(data, section)), name)
    @assert all(isfinite, array)
    array[1] = NaN
    try
        source = raycon_annulus_heating(mesh, p, data; electron_species = 1, electron_power = 0.125)
        @show section name source.annulus_power
    catch e
        @show section name e
    end
end
flush(stdout)
end
