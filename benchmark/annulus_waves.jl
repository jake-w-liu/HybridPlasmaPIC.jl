# Small waves in the toroidal annulus between its conducting walls.
#
#   julia --startup-file=no --threads=1 --project=. benchmark/annulus_waves.jl
#
# Cold ions fill the annulus with a uniform density and a uniform electron pressure in the field
# of a current on the axis. This state is steady. Small random velocities then excite every wave
# of the mesh. Nothing passes through the walls, so the waves must not grow: the script fails if the
# kinetic energy of the ions in the last quarter of a run exceeds the largest one in the first
# quarter by more than a tenth. The rates are those of the amplitude in inverse gyrofrequencies.
# At c86e2ddf the walls still removed the tangential field at their nodes instead of their faces.
# The energies then grew by the factors 11, 367, 6620 and 15200, with the rates 0.08 to 0.64.
using HybridPlasmaPIC, Printf, Random

const SHAPED = (elongation = 1.5, radial_shift = 0.1, triangularity = 0.2)
const RUNS = (
    (cells = (7, 9, 5), pressure = 0.0, section = (;), steps = 1000, duration = 20.0),
    (cells = (7, 9, 5), pressure = 0.1, section = (;), steps = 1000, duration = 20.0),
    (cells = (7, 9, 5), pressure = 0.1, section = SHAPED, steps = 1000, duration = 20.0),
    (cells = (7, 17, 5), pressure = 0.1, section = (;), steps = 1000, duration = 10.0),
)
const AMPLITUDE = 1e-6

function plasma((; cells, pressure, section))
    mesh = ToroidalAnnulusGrid(cells; R0 = 4.0, r_inner = 1.0, r_outer = 2.0, section...)
    ions = ParticleSet{3,Float64}((cells[1] - 1) * cells[2] * cells[3] * 8)
    load_toroidal_annulus_cold!(ions, mesh; number_density = 1.0, particles_per_cell = (2, 2, 2))
    rng = Xoshiro(3)
    foreach(v -> v .= AMPLITUDE .* randn.(rng), ions.v)
    st = ToroidalAnnulusHybridPIC(
        mesh,
        [ions];
        beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 4.0),
        pe0 = fill(pressure, cells),
    )
    init!(st, st.owners)
    return st
end

kinetic_energy(ions) = sum(v -> sum(ions.weight .* v .^ 2), ions.v) / 2

function growth(run)
    (; steps, duration) = run
    st = plasma(run)
    ions = only(st.owners)
    energies = [kinetic_energy(ions)]
    for _ = 1:steps
        step!(st, st.owners, duration / steps)
        push!(energies, kinetic_energy(ions))
    end
    quarter = steps ÷ 4
    first_peak, last_peak = maximum(energies[1:quarter]), maximum(energies[(end-quarter):end])
    return last_peak / first_peak, log(last_peak / first_peak) / (3 / 2 * duration)
end

function main()
    failed = 0
    for run in RUNS
        seconds = @elapsed (ratio, rate) = growth(run)
        (; cells, pressure, section) = run
        name = isempty(section) ? "circular" : "shaped"
        @printf("%s %s, pressure %.1f: ", cells, name, pressure)
        @printf("energy times %.3g, rate %+.3f, in %.0f s\n", ratio, rate, seconds)
        flush(stdout)
        failed += ratio > 1.1
    end
    failed == 0 || error("waves grow in $failed of $(length(RUNS)) runs")
    return nothing
end

main()
