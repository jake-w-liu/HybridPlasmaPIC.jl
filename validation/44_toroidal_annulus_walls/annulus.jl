# The two simulations of case 44 with ToroidalAnnulusHybridPIC. Ion charge and mass are one.
using HybridPlasmaPIC, LinearAlgebra, Random

# A wave of small amplitude in a cold plasma with the density one, for one toroidal gyrofrequency
# at the axis. The mode is the number of periods along the torus.
const _ANNULUS_WAVE =
    (R0 = 16.0, r_inner = 4.0, r_outer = 8.0, strength = 16.0, duration = 4.0, amplitude = 1e-4)
# The fastest wave of the mesh turns by about 0.8 in one of these steps.
_annulus_wave_steps(cells) = round(Int, 40 * ((cells[1] - 1) / 8)^2)

_annulus_mesh(cells, (; R0, r_inner, r_outer, section)) = ToroidalAnnulusGrid(
    cells;
    R0,
    r_inner,
    r_outer,
    section.elongation,
    section.triangularity,
    radial_shift = section.shift,
)

# The components of a Cartesian vector in the directions of R, ϕ and Z.
function _annulus_components((x, y, z), ϕ)
    s, c = sincos(ϕ)
    return (c * x + s * y, c * y - s * x, z)
end
function _annulus_cartesian((R, along, Z), ϕ)
    s, c = sincos(ϕ)
    return (c * R - s * along, s * R + c * along, Z)
end

# The coordinates r, θ and ϕ of a marker.
_annulus_place(wave, x, i) = (wave.r_inner + x[1][i], 2π * x[2][i], 2π * x[3][i])

# The distance of the simulation from the reference, relative to the reference. The velocity is
# that of the markers across the toroidal direction, because nothing accelerates them along it.
function _annulus_wave_errors(st, reference, closing)
    (; wave) = reference
    ions, amplitude = only(st.owners), wave.amplitude
    velocity = zeros(2)
    for i in eachindex(ions.weight)
        r, θ, ϕ = _annulus_place(wave, ions.x, i)
        uR, _, uZ = _annulus_components(getindex.(ions.v, i), ϕ)
        exact = _annulus_wave_at(reference, r, θ, ϕ)
        errors = (uR / amplitude - exact[1], uZ / amplitude - exact[3])
        velocity[1] += ions.weight[i] * sum(abs2, errors)
        velocity[2] += ions.weight[i] * (exact[1]^2 + exact[3]^2)
    end
    (; fields, geometry) = closing
    field = zeros(2)
    for node in CartesianIndices(geometry.volume)
        volume = Float64(geometry.volume[node])
        θ, ϕ = 2π * geometry.coordinates[2][node[2]], 2π * geometry.coordinates[3][node[3]]
        BR, Bϕ, BZ = _annulus_components(map(a -> a[node], fields.B), ϕ)
        measured = (BR, Bϕ - wave.strength / geometry.R[node[1], node[2]], BZ) ./ amplitude
        exact = _annulus_wave_at(reference, geometry.r[node[1]], θ, ϕ)[4:6]
        field[1] += volume * sum(abs2, measured .- exact)
        field[2] += volume * sum(abs2, exact)
    end
    return (; velocity = sqrt(velocity[1] / velocity[2]), field = sqrt(field[1] / field[2]))
end

function _annulus_wave_run((; cells, per_cell, steps), reference)
    (; wave) = reference
    mesh = _annulus_mesh(cells, wave)
    ions = ParticleSet{3,Float64}((cells[1] - 1) * cells[2] * cells[3] * prod(per_cell))
    load_toroidal_annulus_cold!(ions, mesh; number_density = 1.0, particles_per_cell = per_cell)
    for i in eachindex(ions.weight)
        r, θ, ϕ = _annulus_place(wave, ions.x, i)
        perturbation = wave.amplitude * cos(wave.mode * ϕ) .* _annulus_start(wave, r, θ)
        foreach((v, a) -> v[i] = a, ions.v, _annulus_cartesian(perturbation, ϕ))
    end
    beta0 = toroidal_annulus_vacuum_flux(mesh; strength = wave.strength)
    st = ToroidalAnnulusHybridPIC(mesh, [ions]; beta0)
    init!(st, st.owners)
    opening = toroidal_annulus_diagnostics(st).energy
    started = time()
    seconds = @elapsed for step = 1:steps
        step!(st, st.owners, wave.duration / steps)
        if ispow2(step) || step == steps
            elapsed = time() - started
            println((; cells, per_cell, step, steps, elapsed, peak_rss = Sys.maxrss()))
            flush(stdout)
        end
    end
    # At the start the wave has only kinetic energy.
    closing = toroidal_annulus_diagnostics(st)
    change = Float64((closing.energy.total - opening.total) / opening.kinetic)
    cost = (; markers = length(ions.weight), steps, seconds)
    return (; _annulus_wave_errors(st, reference, closing)..., energy = change, cost)
end

# A gas between two diffuse walls that turn about the axis. It starts at rest, with a uniform
# density and twice the temperature of the walls.
const _ANNULUS_GAS = (
    R0 = 3.0,
    r_inner = 0.5,
    r_outer = 1.0,
    section = _ANNULUS_SHAPE,
    temperature = 1.0,
    angular_velocity = 0.5,
    cells = (7, 9, 5),
    per_cell = (4, 4, 4),
    step = 0.25,
    # The ions cross the gap about once in unit time.
    settling = 80,
    samples = 240,
    edges = (2.0, 2.5, 2.75, 3.0, 3.25, 3.5, 4.2),
    seed = 44,
)

function _annulus_gas_start(gas)
    (; temperature, angular_velocity, cells, per_cell) = gas
    mesh = _annulus_mesh(cells, gas)
    ions = ParticleSet{3,Float64}((cells[1] - 1) * cells[2] * cells[3] * prod(per_cell))
    load_toroidal_annulus_cold!(ions, mesh; number_density = 1.0, particles_per_cell = per_cell)
    rng = Xoshiro(gas.seed)
    foreach(v -> v .= sqrt(2temperature) .* randn.(rng), ions.v)
    st = ToroidalAnnulusHybridPIC(
        mesh,
        [ions];
        beta0 = ntuple(_ -> zeros(cells), 3),
        particle_boundary = :thermal,
        wall_temperature = (temperature, temperature),
        wall_angular_velocity = (angular_velocity, angular_velocity),
        wall_seed = gas.seed,
        max_wall_contacts = 100 * length(ions.weight),
    )
    return init!(st, st.owners)
end

# The shares, the mean toroidal velocity over that of the walls, and the temperature over that of
# the walls between the radii `edges`.
function _annulus_gas_run(gas)
    st = _annulus_gas_start(gas)
    ions = only(st.owners)
    sums = zeros(3, length(gas.edges) - 1)
    started = time()
    seconds = @elapsed for step = 1:(gas.settling+gas.samples)
        step!(st, st.owners, gas.step)
        step > gas.settling && _annulus_gas_sample!(sums, st, gas)
        if ispow2(step) || step == gas.settling
            wall = st.material.history.wall
            bits = map(x -> ndigits(denominator(x); base = 2), wall.heat)
            elapsed = time() - started
            println((; step, wall.count, bits, elapsed, peak_rss = Sys.maxrss()))
            flush(stdout)
        end
    end
    shares = sums[1, :] ./ sum(sums[1, :])
    fields = (st.beta..., st.fields.pe, st.fields.E...)
    return (;
        shares,
        speeds = sums[2, :] ./ sums[1, :],
        temperatures = sums[3, :] ./ sums[1, :],
        field = maximum(a -> maximum(abs, a), fields),
        cost = (; markers = length(ions.weight), steps = gas.settling + gas.samples, seconds),
    )
end

# The sums over the ions of their weight, of vϕ/(Ω*R) and of the temperature of three directions in
# the frame of the walls.
function _annulus_gas_sample!(sums, st, gas)
    ions = only(st.owners)
    for i in eachindex(ions.weight)
        r, θ, ϕ = _annulus_place(gas, ions.x, i)
        R = _annulus_section(gas.section, gas.R0, r, θ).R
        bin = count(<=(R), gas.edges)
        1 <= bin <= size(sums, 2) || error("the bins do not cover the radius $R")
        uR, uϕ, uZ = _annulus_components(getindex.(ions.v, i), ϕ)
        wall, weight = gas.angular_velocity * R, ions.weight[i]
        sums[1, bin] += weight
        sums[2, bin] += weight * uϕ / wall
        sums[3, bin] += weight * (uR^2 + (uϕ - wall)^2 + uZ^2) / 3gas.temperature
    end
    return sums
end
