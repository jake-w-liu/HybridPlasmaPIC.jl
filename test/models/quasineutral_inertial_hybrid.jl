# Kinetic ions and a massive electron fluid without space charge or displacement current, on a
# periodic line. The reference is a linear system that is derived here from the equations in
# docs/QUASINEUTRAL_INERTIAL_HYBRID.md, with the grid factors of each particle shape.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/saved_states.jl")

const H = HybridPlasmaPIC
const LENGTH, GAMMA, MASS, ENERGY = 8.0, 5 / 3, 0.25, 0.75
const FIELD = [0.75, 0.5, -0.25]
# Charge, mass and charge density of two kinds of ions.
const IONS = ((q = 1, m = 1, rho = 0.5), (q = 2, m = 4, rho = 0.75))
const DENSITY = 1.25

# Rates of the friction with each kind of ion, and laws of the electron heat flux.
const SCALAR = (0.75, 0.25)
const TENSOR = ((parallel = 0.25, perpendicular = 1.0), (parallel = 0.5, perpendicular = 0.125))
const ALIGNED = (parallel = 0.5, perpendicular = 0.125, magnetic_scale = 0.5)
const SPITZER = (; ALIGNED..., reference_temperature = 0.5)

ring(cells, L = LENGTH) = YeeGrid((cells,), (L,); boundaries = (:periodic,))

"The heat conductivity across a face with this magnetic field and electron temperature."
conductivity(law::Real, B, temperature) = law
function conductivity(law::NamedTuple, B, temperature)
    scale2 = law.magnetic_scale^2
    aligned = (scale2 + B[1]^2) / (scale2 + sum(abs2, B))
    cold = min(1, temperature / get(law, :reference_temperature, 0))
    return cold^(5 / 2) * (law.perpendicular + (law.parallel - law.perpendicular) * aligned)
end

"The force of the friction on an ion of unit charge that lags behind the electrons by `drift`."
drag(rate::Real, drift, b) = MASS * rate * drift
drag(rate::NamedTuple, drift, b) =
    MASS * (rate.perpendicular * drift + (rate.parallel - rate.perpendicular) * dot(b, drift) * b)

"""
The matrix of a small wave exp(ikx) about ions at rest. Its unknowns are the displacement and
the velocity of each kind of ion, the energy of the electrons and the two transverse fields. A
grid replaces k by `K` between staggered points and by `D` between points two cells apart. The
markers see `gather` of a wave on the nodes and give `flux` of their current to the edges.
Without a shape the matrix belongs to the differential equations.
"""
function generator(shape, k, dx; rates = (0, 0), heat = 0)
    half, K, D, gather, flux = k * dx / 2, k, k, 1.0, 1.0
    if shape !== nothing
        K, D = 2sin(half) / dx, sin(2half) / dx
        gather, flux =
            shape isa CIC ? (cos(half), 1.0) :
            shape isa TSC ? ((3 + cos(2half)) / 4, cos(half)) :
            ((23cos(half) + cos(3half)) / 24, (3 + cos(2half)) / 4)
    end
    b, p = normalize(FIELD), (GAMMA - 1) * ENERGY
    kappa = conductivity(heat, FIELD, p / DENSITY)
    function rate(y)
        v, (e, By, Bz) = [y[4s-2:4s] for s = 1:2], y[9:11]
        flow = sum(ion.rho * gather * w for (ion, w) in zip(IONS, v))
        u = (flow - [0, -im * K * Bz, im * K * By]) / DENSITY
        G = [drag(rates[s], u - gather * v[s], b) for s = 1:2]
        load = -DENSITY * cross(u, FIELD) - [im * D * (GAMMA - 1) * e, 0, 0]
        response = DENSITY
        for (ion, w, g) in zip(IONS, v, G)
            inertia = MASS * ion.rho * ion.q / ion.m
            load -= ion.rho * g + inertia * (gather * cross(w, FIELD) + gather^2 * g)
            response += inertia * gather^2
        end
        E = load ./ (response .+ MASS * K^2 * [0, 1, 1])
        out = similar(y)
        for s = 1:2
            out[4s-3] = v[s][1]
            out[4s-2:4s] = IONS[s].q / IONS[s].m * (gather * (E + G[s]) + cross(v[s], FIELD))
        end
        axial = sum(IONS[s].rho * v[s][1] for s = 1:2) / DENSITY
        density = -im * K * flux * sum(IONS[s].rho * y[4s-3] for s = 1:2)
        temperature = ((GAMMA - 1) * e - p / DENSITY * density) / DENSITY
        out[9] = -im * (K * flux * ENERGY + D * gather * p) * axial - kappa * K^2 * temperature
        out[10], out[11] = im * K * E[3], -im * K * E[2]
        return out
    end
    return stack(rate, eachcol(Matrix{ComplexF64}(I, 11, 11)))
end
# The classical Runge-Kutta method sums five terms of the exponential function.
runge_kutta(A, h) = I + h * A * (I + h * A / 2 * (I + h * A / 3 * (I + h * A / 4)))

const SMALL = 2.0^-17
const REAL = [2, 3, -1, 2, -1, -2, 4, 1, 2, 3, -2]
const IMAGINARY = [1, -2, 4, -3, 2, 1, -1, 3, -2, 1, 2]
const WAVE = complex.(REAL, IMAGINARY) ./ 4

"The amplitudes of the wave after some steps, which begins with `size` times `WAVE`."
function advance_wave(shape, cells, size, steps, h; boost = 0.0, options...)
    dx, k = LENGTH / cells, 2pi / LENGTH
    nodes = (0:cells-1) * dx
    edges = nodes .+ dx / 2
    # The assignment to nodes is smooth in time while a marker stays near these places.
    places = shape isa TSC ? nodes : edges
    wave(a, x) = size * real.(a * cis.(k * x))
    species = map(1:2) do s
        ps = ParticleSet{1,Float64}(cells; q = IONS[s].q, m = IONS[s].m)
        ps.x[1] .= mod.(places + wave(WAVE[4s-3], places), LENGTH)
        foreach(c -> ps.v[c] .= wave(WAVE[4s-3+c], places), 1:3)
        ps.v[1] .+= boost
        ps.weight .= IONS[s].rho * dx / IONS[s].q
        return ps
    end
    st = QuasineutralInertialHybrid(
        ring(cells),
        species;
        shape,
        electron_mass = MASS,
        guide_field = FIELD[1],
        adiabatic_index = GAMMA,
        magnetic = (FIELD[2] .+ wave(WAVE[10], edges), FIELD[3] .+ wave(WAVE[11], edges)),
        internal_energy = ENERGY .+ wave(WAVE[9], nodes),
        options...,
    )
    foreach(_ -> step!(st, h), 1:steps)
    s = quasineutral_inertial_state(st)
    amplitude(values, x) = 2dot(cis.(k * x), values) / cells / size
    result = ComplexF64[]
    for ps in s.particles
        travel = mod.(ps.x[1] - places .- boost * steps * h .+ LENGTH / 2, LENGTH) .- LENGTH / 2
        push!(result, amplitude(travel, places), amplitude(ps.v[1] .- boost, places))
        push!(result, amplitude(ps.v[2], places), amplitude(ps.v[3], places))
    end
    push!(result, amplitude(s.internal_energy .- ENERGY, nodes))
    transverse = [amplitude(s.magnetic[c] .- FIELD[c+1], edges) for c = 1:2]
    return append!(result, transverse)
end

@testset "A small wave follows the linear equations of its grid" begin
    # Half the difference of two opposite waves has no terms of second order.
    tolerance = 16SMALL^2 + 64eps() / SMALL
    for (shape, cells, rates, heat) in (
        (CIC(), 4, TENSOR, 0.25),
        (TSC(), 3, (0.75, TENSOR[2]), SPITZER),
        (PCS(), 3, (0, 0), ALIGNED),
        (PCS(), 5, SCALAR, 0),
    )
        options = (; collision_rates = rates, electron_conductivity = heat)
        up, down = [advance_wave(shape, cells, a, 1, 1 / 2; options...) for a in (SMALL, -SMALL)]
        A = generator(shape, 2pi / LENGTH, LENGTH / cells; rates, heat)
        errors = abs.((up + down) / 2 - runge_kutta(A, 1 / 2) * WAVE) / tolerance
        @testset let case = (shape, cells)
            @test all(<=(1), errors)
        end
    end
end

# Nothing moves with the speed of light, so a moving plasma carries the same wave.
@testset "A moving wave converges to the wave at rest with the square of the cell size" begin
    boost = 0.5
    expected = exp(generator(nothing, 2pi / LENGTH, 1.0)) * WAVE
    expected[9:11] .*= cis(-2pi / LENGTH * boost)
    errors = map((8, 16)) do cells
        maximum(abs, advance_wave(TSC(), cells, SMALL, 8, 1 / 8; boost) - expected)
    end
    @test errors[2] < 0.1
    @test log2(errors[1] / errors[2]) ≈ 2 atol = 0.25
end

@testset "Friction turns the drift of uniform ions into heat" begin
    # Without gradients the velocities obey a linear equation for drifts of any size.
    h, V = 1 / 2, [0.9, 0.2, -0.1, -0.5, -0.3, 0.4]
    rows = [2, 3, 4, 6, 7, 8]
    A = real.(generator(nothing, 0.0, 1.0; rates = TENSOR))[rows, rows]
    species = map(1:2) do s
        ps = ParticleSet{1,Float64}(4; q = IONS[s].q, m = IONS[s].m)
        ps.x[1] .= 1:2:7
        foreach(c -> ps.v[c] .= V[3s-3+c], 1:3)
        ps.weight .= 2 * IONS[s].rho / IONS[s].q
        return ps
    end
    st = QuasineutralInertialHybrid(
        ring(4),
        species;
        electron_mass = MASS,
        guide_field = FIELD[1],
        adiabatic_index = GAMMA,
        collision_rates = TENSOR,
        magnetic = (fill(FIELD[2], 4), fill(FIELD[3], 4)),
        internal_energy = fill(ENERGY, 4),
    )
    step!(st, h)
    final = quasineutral_inertial_state(st)
    # The stages of the method, with the heat, the work on the ions and their impulse.
    y2 = V + h / 2 * A * V
    y3 = V + h / 2 * A * y2
    y4 = V + h * A * y3
    receipt = zeros(5)
    for (weight, y) in zip((1, 2, 2, 1), (V, y2, y3, y4))
        v = (y[1:3], y[4:6])
        u = (IONS[1].rho * v[1] + IONS[2].rho * v[2]) / DENSITY
        for s = 1:2
            force = IONS[s].rho * drag(TENSOR[s], u - v[s], normalize(FIELD))
            parts = [dot(u - v[s], force); dot(v[s], force); force]
            receipt += LENGTH * h / 6 * weight * parts
        end
    end
    work = final.tensor_drag.last
    expected = runge_kutta(A, h) * V
    velocities = [final.particles[div(c + 2, 3)].v[mod1(c, 3)][i] for c = 1:6, i = 1:4]
    @test velocities ≈ repeat(expected, 1, 4) rtol = 64eps()
    @test final.last_joule_heating ≈ receipt[1] rtol = 64eps()
    @test work.ion_work ≈ receipt[2] rtol = 64eps()
    @test collect(work.ion_impulse) ≈ receipt[3:5] rtol = 64eps()
    @test work.electron_work == -work.ion_work - final.last_joule_heating
    @test final.internal_energy ≈ fill(ENERGY + receipt[1] / LENGTH, 4) rtol = 64eps()
    @test final.magnetic[1] ≈ fill(FIELD[2], 4) rtol = 8eps()
    @test final.magnetic[2] ≈ fill(FIELD[3], 4) rtol = 8eps()
end

@testset "Heat flows down the temperature and below the free flux of the hot side" begin
    density, energy, dx = [1.0, 1.5, 0.75], [0.5, 1.25, 0.8], 2.0
    By, Bz = [0.5, -0.3, 0.2], [0.1, 0.4, -0.6]
    ps = ParticleSet{1,Float64}(3; q = 1, m = 2)
    ps.x[1] .= (0, 2, 4)
    ps.weight .= dx .* density
    p = (GAMMA - 1) .* energy
    T = p ./ density
    for (law, limit) in ((0.25, nothing), (0.25, 0.1), (ALIGNED, nothing), (SPITZER, 0.1))
        st = QuasineutralInertialHybrid(
            ring(3, 6.0),
            [ps];
            electron_mass = MASS,
            guide_field = FIELD[1],
            adiabatic_index = GAMMA,
            electron_conductivity = law,
            electron_heat_flux_limit = limit,
            magnetic = (By, Bz),
            internal_energy = energy,
        )
        kappa, flux, entropy = zeros(3), zeros(3), 0.0
        for (i, j) in ((1, 2), (2, 3), (3, 1))
            kappa[i] = conductivity(law, (FIELD[1], By[i], Bz[i]), (T[i] + T[j]) / 2)
            flux[i] = kappa[i] * (T[i] - T[j]) / dx
            hot = T[i] > T[j] ? i : j
            cap = something(limit, Inf) * p[hot] * sqrt(T[hot] / MASS)
            flux[i] /= 1 + abs(flux[i]) / cap
            entropy += flux[i] * (1 / T[j] - 1 / T[i])
        end
        heat = quasineutral_inertial_diagnostics(st).conduction
        @testset let case = (law, limit)
            @test heat.nodal_heat_rate ≈ circshift(flux, 1) - flux rtol = 64eps()
            @test heat.entropy_rate ≈ entropy rtol = 64eps()
            if law isa NamedTuple || limit !== nothing
                @test heat.face_conductivity ≈ kappa rtol = 64eps()
                @test heat.face_heat_flux ≈ flux rtol = 64eps()
            end
        end
    end
end

# Two kinds of ions at unequal places with unequal velocities and weights. Some of them rest on
# a node or halfway between two, and one has no weight.
function swarm(g::YeeGrid{1,T}) where {T}
    dx, cells = g.dx[1], g.n[1]
    return map([(1, 2, 4, 0), (2, 3, 2, 1 / 8)]) do (q, m, per_cell, shift)
        ps = ParticleSet{1,T}(per_cell * cells; q, m)
        for i in eachindex(ps.weight)
            ps.x[1][i] = dx * ((i - 1) / T(per_cell) + T(shift))
            for c = 1:3
                ps.v[c][i] = 0.3cos(c + 2i + q)
            end
            ps.weight[i] = i == 3 ? 0 : dx / per_cell * (0.6 + 0.2sin(i + q))
        end
        return ps
    end
end
function plasma(g = ring(5, 3.75); options...)
    T, cells = eltype(g.dx), 1:g.n[1]
    return QuasineutralInertialHybrid(
        g,
        swarm(g);
        electron_mass = MASS,
        guide_field = FIELD[1],
        adiabatic_index = GAMMA,
        magnetic = (T.(0.4cos.(cells)), T.(0.3sin.(2cells))),
        internal_energy = T.(0.6 .+ 0.1cos.(3cells)),
        options...,
    )
end
const FULL = (;
    collision_rates = (0.5, TENSOR[1]),
    electron_conductivity = SPITZER,
    electron_heat_flux_limit = 0.3,
)

function energies(s, dx)
    ion = sum(ps.m * sum(ps.weight .* v .^ 2) / 2 for ps in s.particles for v in ps.v)
    bulk = MASS * dx * sum(sum(s.density .* u .^ 2) for u in s.electron_velocity) / 2
    B2 = length(s.density) * s.guide_field^2 + sum(B -> sum(abs2, B), s.magnetic)
    return [ion, bulk, dx * B2 / 2, dx * sum(s.internal_energy)]
end
# The electrons carry the current of the ions, because the curl of a periodic field has no sum.
function momentum(s)
    total(c) = sum((ps.m + MASS * ps.q) * sum(ps.weight .* ps.v[c]) for ps in s.particles)
    return total.(1:3)
end

@testset "Certified rates of the ions agree with exact numbers" begin
    exact, fast = H._ExactNumber(), H._BoundedNumber()
    st = plasma(; FULL...)
    s = quasineutral_inertial_state(st)
    stage = H._qni_stage(st, s.particles, s.magnetic, s.internal_energy; rates = true)
    for rates in stage.ion, p in eachindex(rates.stencils)
        pairs = zip(H._qni_marker_rates(fast, rates, p), H._qni_marker_rates(exact, rates, p))
        for (a, b) in pairs
            @test abs(big(a.value[1]) + big(a.value[2]) - b) <= a.error <= 1e-28
        end
    end
end

@testset "A step keeps the energy and the momentum" begin
    for (T, shape, cells) in
        ((Float64, CIC(), 5), (Float64, CIC(), 2), (Float32, TSC(), 5), (Float64, PCS(), 3))
        h, dx = 1 / 256, 0.75
        st = plasma(ring(cells, T(dx * cells)); shape, FULL...)
        before, opening = quasineutral_inertial_state(st), quasineutral_inertial_diagnostics(st)
        step!(st, h)
        after, closing = quasineutral_inertial_state(st), quasineutral_inertial_diagnostics(st)
        change = collect(Float64, after.last_energy_change)
        # Each change is the time integral of its rate, up to the square of the step.
        integral(f) = h * Float64.((f(opening) .+ f(closing)) ./ 2)
        work = integral(d -> collect(d.energy_rate))
        rounding = 64eps(T) * sum(energies(after, dx))
        heat, entropy = after.conduction, integral(d -> d.conduction.entropy_rate)
        @testset let case = (T, shape, cells)
            @test collect(before.energy) ≈ energies(before, dx) rtol = 64eps(T)
            @test collect(after.energy) ≈ energies(after, dx) rtol = 64eps(T)
            @test abs(sum(change)) <= 1e-9 * sum(abs, change) + rounding
            @test change ≈ work atol = 1e-3 * maximum(abs, change) + rounding
            @test momentum(after) ≈ momentum(before) atol = rounding
            @test after.last_joule_heating ≈ integral(d -> d.friction.joule) rtol = 1e-3
            @test heat.last_nodal_heat ≈ integral(d -> d.conduction.nodal_heat_rate) rtol = 1e-3
            @test heat.last_entropy_production ≈ entropy rtol = 1e-3
            @test after.time == after.last_dt == h
            total = sum(after.energy) - sum(before.energy)
            @test closing.last_total_change == closing.cumulative_total_change == total
        end
    end
end

@testset "Each combination of laws has a format of its own and continues after a restart" begin
    friction = (nothing, SCALAR, TENSOR)
    heat = ((0, nothing), (0.05, nothing), (ALIGNED, nothing), (0.05, 0.3), (SPITZER, 0.3))
    formats = [1 2 5; 3 4 6; 7 8 9; 10 11 12; 13 14 15]
    for (shape, offset, name) in ((CIC(), 0, "CIC"), (TSC(), 15, "TSC"), (PCS(), 30, "PCS"))
        found = [
            H._checkpoint_state(
                plasma(
                    ring(2, 1.5);
                    shape,
                    collision_rates,
                    electron_conductivity,
                    electron_heat_flux_limit,
                ),
            ).schema_version for (electron_conductivity, electron_heat_flux_limit) in heat,
            collision_rates in friction
        ]
        @test found == formats .+ offset
        in_directory() do directory
            path = joinpath(directory, "run")
            archive_run(path, plasma(ring(2, 1.5); shape); rng_seed = 1)
            @test load_run(path).meta.boundary_desc == "periodic 1D quasineutral $name"
        end
    end
    cold = (; adiabatic_index = nothing, internal_energy = nothing, nfloor = 0.01)
    for options in (
        cold,
        (; shape = TSC(), collision_rates = SCALAR, electron_conductivity = 0.05),
        (; electron_conductivity = 0.05, electron_heat_flux_limit = 0.3),
        (; shape = PCS(), FULL...),
    )
        check_restart(() -> plasma(ring(2, 1.5); options...), st -> step!(st, 1 / 32))
    end
end

@testset "A damaged file is refused" begin
    both(a, b) = record -> b(a(record))
    st = plasma(ring(3, 2.25); FULL...)
    check_damage(
        st,
        "must start at time zero" => put(1.0, :time),
        "must have zero energy change" => put(raise, :initial_energy, :ion),
        "cannot carry Joule heating" => put(raise, :cumulative_joule_heating),
        "cannot carry heat work" => put(raise, :conduction, :cumulative_entropy_production),
        "must have no work or witness" => put(raise, :tensor_drag, :cumulative, :ion_impulse, 1),
    )
    step!(st, 1 / 32)
    no_entropy = both(
        put(zero, :conduction, :last_entropy_production),
        put(zero, :conduction, :cumulative_entropy_production),
    )
    work(name) = both(
        put(raise, :tensor_drag, :cumulative, name, 1),
        put(raise, :tensor_drag, :last, name, 1),
    )
    exchange(receipt) = merge(
        receipt,
        (; electron_work = receipt.electron_work + 1, ion_work = receipt.ion_work - 1),
    )
    check_damage(
        st,
        "schema or integrator policy differs" => put(raise, :schema_version),
        "electron parameters or ion binding differs" => put(raise, :config, :electron_mass),
        "electron parameters or ion binding differs" => put(raise, :config, :collision_rates, 1),
        "must be finite and use grid precision" => put(NaN, :last_dt),
        "timestep differs from its clock" => put(dt -> dt / 2, :last_dt),
        "requires its ordered ion populations" => put(species -> species[1:1], :particles),
        "differs from its reconstructed endpoint" => put(raise, :energy, :ion),
        "implies negative preceding energy" => put(x -> x + 100, :last_energy_change, :magnetic),
        "must balance against its initial energy" => put(raise, :initial_energy, :ion),
        "Joule receipts are invalid or unordered" => put(x -> -x, :last_joule_heating),
        "carry its whole Joule receipt" => put(raise, :cumulative_joule_heating),
        "inconsistent heat receipt storage" => put(q -> q[1:2], :conduction, :last_nodal_heat),
        "heat receipts are invalid or unordered" =>
            put(x -> -x, :conduction, :last_entropy_production),
        "violate internal energy balance" => put(raise, :conduction, :last_other_internal_work),
        "zero conductive entropy requires zero heat" => no_entropy,
        "carry its whole entropy receipt" =>
            put(raise, :conduction, :cumulative_entropy_production),
        "requires a typed work history" => put(nothing, :tensor_drag),
        "does not balance its Joule receipt" => put(raise, :tensor_drag, :last, :electron_work),
        "carry its whole tensor drag receipt" => put(exchange, :tensor_drag, :cumulative),
        "requires the latest opening phase" => put(nothing, :tensor_drag, :opening),
        "opening differs from the preceding energy" =>
            put(raise, :tensor_drag, :opening, :internal_energy, 1),
        "drag work differs from exact RK replay" => work(:ion_impulse),
        "conductivity work differs from RK replay" =>
            put(q -> circshift(q, 1), :conduction, :last_nodal_heat),
    )
    cold = plasma(ring(3, 2.25); adiabatic_index = nothing, internal_energy = nothing)
    check_damage(cold, "cannot carry thermal work" => put(raise, :initial_energy, :internal))

    # With no drag or conduction there is no opening to replay. Starting
    # without a transverse field puts the initial magnetic energy at its bound.
    warm = plasma(ring(3, 2.25); magnetic = nothing)
    for _ = 1:2
        step!(warm, 1 / 32)
    end
    saved = H._checkpoint_state(warm)
    @test saved.initial_energy.magnetic == 2.25 * FIELD[1]^2 / 2
    @test H._restore_checkpoint_state!(warm, saved) === warm
    # Even the largest earlier clock cannot reach the endpoint with this interval.
    short = eps(saved.time) / 8
    @test prevfloat(saved.time) + short < saved.time
    check_damage(
        warm,
        "timestep differs from its clock" => put(short, :last_dt),
        "below the guide field energy" => put(zero, :initial_energy, :magnetic),
        "requires positive thermal energy" => put(zero, :initial_energy, :internal),
        "below the guide field energy" =>
            put(saved.energy.magnetic, :last_energy_change, :magnetic),
        "requires positive thermal energy" =>
            put(saved.energy.internal, :last_energy_change, :internal),
    )
end

@testset "A refused step leaves the plasma as it was" begin
    small = ring(3, 2.25)
    for (message, dt, options) in (
        ("quasineutral timestep must be finite and positive", 0, (;)),
        ("requires 2*dt*electron_conductivity*(γ-1) < dx^2", 4, (; electron_conductivity = 1)),
        ("exceeds the diffusion bound at node", 4, (; electron_conductivity = ALIGNED)),
    )
        st = plasma(small; options...)
        check_rejected(() -> step!(st, dt), message, st)
    end
    st = plasma(small)
    check_rejected(() -> without_subnormals(() -> step!(st, 1 / 32)), "gradual underflow", st)
    check_rejected(() -> init!(st, swarm(small)[1:1]), "charges and masses differ", st)
    # The model keeps particles of its own and starts again from others.
    species = swarm(small)
    species[1].v[1] .= 0
    init!(step!(st, 1 / 32), species; internal_energy = ones(3))
    species[1].v[1] .= 1
    s = quasineutral_inertial_state(st)
    @test s.step == 0
    @test all(iszero, s.particles[1].v[1])
    @test s.magnetic == (zeros(3), zeros(3))
    st._busy[] = true
    @test_throws "already has an active operation" step!(st, 1 / 32)
end

@testset "Unsuitable input is refused" begin
    small, tiny = ring(3, 2.25), nextfloat(big(0.0))
    cold = (; adiabatic_index = nothing, internal_energy = nothing)
    build(; options...) = () -> plasma(small; options...)
    rates(value) = build(; collision_rates = (value, 0))
    heat(; law...) = build(; electron_conductivity = values(law))
    function ions(change!; options...)
        species = swarm(small)
        change!(species[1])
        return () -> QuasineutralInertialHybrid(small, species; electron_mass = 1, options...)
    end
    nearly = 1 + big(2.0)^-80
    check_inputs(
        "requires a periodic" => () -> plasma(YeeGrid((3,), (2.25,))),
        "needs at least one ion population" =>
            () -> QuasineutralInertialHybrid(small, ParticleSet{1,Float64}[]; electron_mass = 1),
        "electron mass must be finite and positive" => build(; electron_mass = 0),
        "guide field must be finite" => build(; guide_field = Inf),
        "density floor must be finite and nonnegative" => build(; nfloor = -1),
        "nonzero quasineutral density floor must be representable" => build(; nfloor = tiny),
        "must be representably greater than one" => build(; adiabatic_index = nearly),
        "friction requires adiabatic electrons" => build(; cold..., collision_rates = SCALAR),
        "conduction requires adiabatic" => build(; cold..., electron_conductivity = 1),
        "limiting needs active conductivity" => build(; electron_heat_flux_limit = 1),
        "electron_heat_flux_limit must be finite and positive" =>
            build(; electron_conductivity = 1, electron_heat_flux_limit = 0),
        "one rate per ion population" => build(; collision_rates = (1,)),
        "collision rates must be real" => rates("fast"),
        "collision rates must be finite and nonnegative" => rates(-1),
        "nonzero quasineutral collision rate must be representable" => rates(tiny),
        "tensor rates require parallel and perpendicular" => rates((; parallel = 1)),
        "collision anisotropy must be representable" =>
            rates((parallel = nearly, perpendicular = 1)),
        "heat anisotropy must be representable" =>
            heat(; parallel = nearly, perpendicular = 1, magnetic_scale = 1),
        "two finite grid-precision edge vectors" => build(; magnetic = (ones(3), ones(2))),
        "requires an adiabatic index" => build(; adiabatic_index = nothing),
        "internal energy must be positive at every node" =>
            build(; internal_energy = [1.0, 0.0, 1.0]),
        "positive physical ion density at every node" => build(; nfloor = 100),
        "needs a magnetic direction at every drifting node" =>
            build(; guide_field = 0, magnetic = nothing, collision_rates = TENSOR),
        "mobile ion charge must be positive" => ions(ps -> ps.q = -1),
        "must lie in the half-open periodic box" => ions(ps -> ps.x[1][1] = 2.25),
        "mobile ion weights must be finite" => ions(ps -> ps.weight[1] = -1),
    )
end
