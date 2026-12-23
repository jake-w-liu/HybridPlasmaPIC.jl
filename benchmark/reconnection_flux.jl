# Why validation case 32 has hyperresistivity in every run: the reconnected flux of a current sheet
# without it, for other particle shapes, particle numbers and terms of Ohm's law.
#
#   julia --project=. benchmark/reconnection_flux.jl NAME...
#
# Every time unit prints the change of the flux, the part that the measured field Ez explains and
# the part of each term of Ohm's law. Ez beyond these terms is the numerical resistivity.
using FFTW, HybridPlasmaPIC, Printf, Random
include(joinpath(@__DIR__, "..", "validation", "32_magnetic_reconnection", "flux_law.jl"))

const FREE = (; eta_h = 0.0)
const SHORT = (; FREE..., duration = 8.0)
const STUDY = (;
    ideal = FREE,
    ideal_cic = (; SHORT..., shape = CIC()),
    ideal_tsc = (; SHORT..., shape = TSC()),
    ideal_particles = (; SHORT..., particles_per_cell = 256),
    resistive = (; FREE..., eta = 0.01),
    inertial = (; FREE..., de = 0.3),
    weak = (; eta_h = 1e-4),
    hyperresistive = (;),
)

for name in ARGS
    p = merge(first(_flux_profiles()), STUDY[Symbol(name)], (; name))
    seconds = @elapsed history = _flux_history(p)
    rows = history.rows
    opening = first(rows).flux
    known(row) = row.resistive + row.hyperresistive + row.inertial
    for row in rows[1:round(Int, 1 / p.dt):end]
        @printf("%s t %4.1f  change %+.4f", name, row.time, row.flux - opening)
        @printf("  from Ez %+.4f  resistive %+.4f", row.electric_part, row.resistive)
        @printf("  hyper %+.4f", row.hyperresistive)
        @printf("  inertial %+.4f  J %+.2f", row.inertial, row.current)
        @printf("  power %.2f\n", row.power_ratio)
    end
    law = maximum(row -> abs(row.flux - opening - known(row)), rows)
    field = maximum(row -> abs(row.flux - opening - row.electric_part), rows)
    largest = maximum(row -> abs(row.flux - opening), rows)
    gain = history.last_energy.total - history.first_energy.total + last(rows).ohmic
    @printf("%s law error %.4f  field error %.4f  largest change %.4f", name, law, field, largest)
    magnetic = history.last_energy.magnetic - history.first_energy.magnetic
    @printf("  energy created %+.3f of %+.3f exchanged  in %.0f s\n", gain, magnetic, seconds)
end
