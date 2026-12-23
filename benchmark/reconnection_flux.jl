# What limits the flux law of validation case 32: the reconnected flux of a current sheet for other
# particle shapes, particle numbers, grids and dissipation.
#
#   julia --project=. benchmark/reconnection_flux.jl NAME...
#
# Every time unit prints the change of the flux, the part that the measured field Ez explains and
# the part of each term of Ohm's law. Ez beyond these terms is the numerical resistivity.
using FFTW, HybridPlasmaPIC, Printf, Random
include(joinpath(@__DIR__, "..", "validation", "32_magnetic_reconnection", "flux_law.jl"))

const LONG = (; shape = PCS(), duration = 16.0)
const STUDY = (;
    ideal = (; eta = 0.0),
    ideal_tsc = (; eta = 0.0, shape = TSC()),
    ideal_pcs = (; eta = 0.0, shape = PCS()),
    ideal_pcs_particles = (; eta = 0.0, shape = PCS(), particles_per_cell = 256),
    ideal_particles = (; eta = 0.0, particles_per_cell = 256),
    hyper_weak = (; eta = 0.0, eta_h = 1e-4, shape = PCS()),
    hyper = (; eta = 0.0, eta_h = 1e-3, shape = PCS()),
    resistive_tsc = (; eta = 0.01, shape = TSC()),
    resistive_pcs = (; eta = 0.01, shape = PCS()),
    strong = (; eta = 0.05),
    strong_pcs = (; eta = 0.05, shape = PCS()),
    inertial_pcs = (; eta = 0.0, de = 0.3, shape = PCS()),
    long_resistive = (; LONG..., eta = 0.01),
    long_ideal = (; LONG..., eta = 0.0),
    long_inertial = (; LONG..., eta = 0.0, de = 0.3),
    long_hyper = (; LONG..., eta = 0.0, eta_h = 1e-3),
    long_hyper_twice = (; LONG..., eta = 0.0, eta_h = 2e-3),
    long_hyper_resistive = (; LONG..., eta = 0.05, eta_h = 1e-3),
    long_hyper_resistive_twice = (; LONG..., eta = 0.1, eta_h = 1e-3),
    long_hyper_resistive_strong = (; LONG..., eta = 0.2, eta_h = 1e-3),
    long_hyper_inertial = (; LONG..., eta = 0.0, eta_h = 1e-3, de = 0.3),
    long_hyper_seed = (; LONG..., eta = 0.0, eta_h = 1e-3, seed = 2),
    long_hyper_particles = (; LONG..., eta = 0.0, eta_h = 1e-3, particles_per_cell = 128),
    long_hyper_cells = (; LONG..., eta = 0.0, eta_h = 1e-3, cells = (96, 192), dt = 0.005),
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
