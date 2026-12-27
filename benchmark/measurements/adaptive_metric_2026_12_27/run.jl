# Julia 1.13.5, one CPU thread. See README.md for the complete commands.
# Reuse the frozen Gauss-wave inputs, exact projections and every gate.
# Only the benchmark's two constructors select an alternative field metric.
module SlabMetric

import HybridPlasmaPIC
using SHA

function AdaptiveMaxwellVacuum(t)
    return HybridPlasmaPIC.AdaptiveMaxwellVacuum(t; metric = :slab_moments)
end

# The pair of split policies are offline experiments. This constructor
# supplies no sources, saved state, regridding or shared-memory partitions.
function AdaptiveMaxwellMultirate(t; dt)
    field = AdaptiveMaxwellVacuum(t)
    levels, h, fast, subdivisions = HybridPlasmaPIC._amr_maxwell_schedule(field, dt, 1024)
    return HybridPlasmaPIC.AdaptiveMaxwellMultirate(
        field,
        levels,
        h,
        fast,
        subdivisions,
        1024,
        nothing,
        nothing,
    )
end

println((;
    metric = :slab_moments,
    wrapper = bytes2hex(sha256(replace(read(@__FILE__, String), "\r\n" => "\n"))),
))
include(joinpath(@__DIR__, "..", "adaptive_gauss_wave_2026_12_27", "run.jl"))

end
