# Temporary: the time that each new number of markers costs, split into compilation and work.
using HybridPlasmaPIC, Test

mesh = ToroidalAnnulusGrid((5, 5, 5); R0 = 3.0, r_inner = 0.5, r_outer = 1.0)
for m in (1, 2, 3, 5, 8, 10)
    ions = [ParticleSet{3,Float64}(100 * m^3)]
    load_toroidal_annulus_cold!(ions[1], mesh; number_density = 1, particles_per_cell = (m, m, m))
    pressure = (; pe0 = 0.25, pressure_reservoir = (0.25, 0.25))
    built = @timed ToroidalAnnulusHybridPIC(mesh, ions; pressure...)
    st = built.value
    calls = (
        build = built,
        start = @timed(init!(st, ions)),
        step = @timed(step!(st, ions, 1 / 64)),
        again = @timed(step!(st, ions, 1 / 64)),
        save = @timed(save_checkpoint(tempname(), st, ions)),
    )
    for (name, call) in pairs(calls)
        total, compiled = round(call.time; digits = 2), round(call.compile_time; digits = 2)
        println("MARKERS $(100 * m^3) $name: $total s, of which compilation $compiled s")
    end
    flush(stdout)
end
