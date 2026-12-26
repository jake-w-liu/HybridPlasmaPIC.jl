# The open Hall model with an evolving electron pressure: advection, heat sources and receipts.
include("support/open_hall.jl")

# The cells have the sizes 1/2 and 2 and the volume 1, and both x faces cut theirs in half.
# With two cells across, every transverse derivative vanishes, and heat flows between both
# cells through two edges.
const CELLS, LENGTHS, γ, INFLOW = (5, 2), (2.0, 4.0), 3 / 2, (5 / 4, 3 / 4)
const DX, VOLUME, AREA = derivative(5, 1 / 2), [1 / 2, 1, 1, 1, 1 / 2], 2
profile(f) = [f(i, j) for i = 1:5, j = 1:2]
const WAVE = profile((i, j) -> 1 + cos(i + j) / 4)
const RATE = profile((i, j) -> (1 + cos(i - j)) / 2)
const REFERENCE = profile((i, j) -> 1 + cos(2i * j) / 4)

# The first model conducts heat along the magnetic field and has a finite bath on the left, a
# bath of falling temperature on the right and a thermostat. The second one conducts heat
# along both axes and has a constant and a changing heat flux, but no magnetic field.
const CASES = (
    baths = (
        B = (zeros(CELLS), WAVE ./ 2, WAVE),
        electron_conductivity = (
            parallel = 1 / 4,
            perpendicular = 1 / 8,
            reference_temperature = 29 / 16,
            magnetic_scale = 1 / 2,
            electron_mass = 1 / 4,
            alpha = 1 / 2,
        ),
        electron_thermal_bath = (
            (coefficient = 1 / 2, temperature = 2.0, heat_capacity = 2.0),
            (
                coefficient = 1 / 4,
                temperature = (initial = 2.0, asymptote = 1 / 2, timescale = 1 / 8),
            ),
        ),
        electron_temperature_relaxation = (rate = RATE, temperature = REFERENCE),
        ion_boundary = (1 / 4, :specular),
        pressure_rtol = 1e-5,
    ),
    fluxes = (
        B = (zeros(CELLS), zeros(CELLS), zeros(CELLS)),
        electron_conductivity = (1 / 16, 2.0),
        electron_thermal_bath = (
            (; outward_flux = -3 / 4),
            (; outward_flux = (intercept = 1 / 4, slope = -4.0)),
        ),
        ion_boundary = (:absorbing, :absorbing),
        ion_sheath_potential = (-1 / 2, 2.0),
        pressure_rtol = 1e-6,
    ),
)

# Eight ions sit in the middle of the cells, and one near each wall will reach it.
const WEIGHTS = [(3 .+ cos.(1:8)) ./ 8; 1 / 16; 1 / 16]
function model(name; weights = WEIGHTS, speed = 1, options...)
    ps = ParticleSet{2,Float64}(10; q = 2, m = 4)
    ps.x[1] .= [mod.(0:7, 4) .+ 1 / 2; 1 / 64; 4 - 1 / 64] ./ 2
    ps.x[2] .= 2 .* [div.(0:7, 4); 0; 1]
    foreach((v, c) -> v .= speed / 2 .* sin.(c .* (1:10) .+ 4), ps.v, 1:3)
    ps.v[1][9:10] .= (-speed, 5speed / 4)
    ps.weight .= weights
    defaults = (
        # The generators keep their state in different ways, which matters for restarts.
        rng = name == :baths ? MersenneTwister(4) : Xoshiro(4),
        pe = profile((i, j) -> 1 + sin(2i + j) / 4),
        electron_inflow_pressure = INFLOW,
        field_rtol = 1e-6,
        max_levels = 3,
        max_births = 0,
        max_particles = 10,
        max_draws = 0,
    )
    op, physics = MixedShockOperators(CELLS, LENGTHS), HybridModel(EvolvingElectrons(γ))
    options = (; defaults..., CASES[name]..., options...)
    return OpenHallHybrid(op, physics, [ps], [(CLOSED, CLOSED)]; options...), [ps]
end
function ready(name; options...)
    st, species = model(name; options...)
    return init!(st, species), species
end

# The heat that conduction brings into each cell. A unit of temperature drives the heat
# 1/16 * 2/(1/2) = 1/4 through an edge along x, and 2 * (V/2)/2 = V/2 through each of the two
# edges across, where V is the volume of the cell. The law of the heat along the magnetic
# field has its own test, with the stages of the pressure equation.
const LAW =
    H._open_hall_heat_law(MixedShockOperators(CELLS, LENGTHS), CASES.baths.electron_conductivity)
function conducted(name, p, n, B)
    if name == :fluxes
        Θ = p ./ n
        along, across = diff(Θ; dims = 1) ./ 4, VOLUME .* (Θ[:, [2, 1]] .- Θ)
        return across .+ [along; 0 0] .- [0 0; along]
    end
    edges, none = (fill((0.0, 0.0), CELLS), fill((0.0, 0.0), CELLS)), (nothing, nothing)
    H._open_hall_heat_edges!(edges, none, LAW, p, n, B, none)
    x, y = map(edge -> map(sum, edge), edges)
    return x .- [0 0; x[1:4, :]] .+ y .- y[:, [2, 1]]
end

# The heat flux into a cell at an x face, and the reciprocal temperature of its source. The
# finite bath has the capacity 2. The other temperature is (τ*2 + t/2)/(τ + t) with τ = 1/8.
function boundary_heat(name, side, Θ, lost, time)
    name == :fluxes && return side == 1 ? 3 / 4 : 4time - 1 / 4, 1 / Θ
    hot = side == 1 ? 2 - lost / 2 : (1 / 4 + time / 2) / (1 / 8 + time)
    return (hot - Θ) / (2side), 1 / hot
end

# The rates of By, Bz, the pressure, the heat lost by the finite bath, the time, and all
# receipts. Electrons that enter through an x face carry the inflow pressure. The specular wall on
# the right of the first model stops the ions, and without a current also the electrons.
function rates(name, n, ux, (By, Bz, p, lost, time, _))
    slope, stream, Θ = DX * p, p .* ux, p ./ n
    gained = conducted(name, p, n, (zero(p), By, Bz))
    spread = sum(gained ./ Θ)
    source = name == :baths ? RATE .* (REFERENCE .* n .- p) .* VOLUME ./ (γ - 1) : zero(p)
    rate = (γ - 1) .* ux .* slope .- γ .* (DX * stream)
    enthalpy, inward, outward, joint = zeros(2), zeros(2), zeros(2), 0.0
    for (side, i, normal) in ((1, 1, -1), (2, 5, 1)), j = 1:2
        inside = AREA * normal * ux[i, j]
        leaving = name == :baths && side == 2 ? 0.0 : inside
        trace = leaving * (leaving < 0 ? INFLOW[side] : p[i, j])
        rate[i, j] += γ * (inside * p[i, j] - trace) / VOLUME[i]
        flux, cold = boundary_heat(name, side, Θ[i, j], lost, time)
        heat = AREA * flux
        gained[i, j] += heat
        enthalpy[side] += γ / (γ - 1) * trace
        inward[side] += max(heat, 0)
        outward[side] += max(-heat, 0)
        joint += heat * (1 / Θ[i, j] - cold)
    end
    rate .+= (γ - 1) .* (gained .+ source) ./ VOLUME
    work, power = sum(VOLUME .* ux .* slope), sum(VOLUME .* rate) / (γ - 1)
    thermostat = (sum(max.(source, 0)), sum(max.(.-source, 0)))
    receipts = [work, enthalpy..., inward..., outward..., joint, spread, thermostat..., power]
    return [-DX * (ux .* By), -DX * (ux .* Bz), rate, inward[1] - outward[1], 1.0, receipts]
end

# Every segment must reproduce the pressure of one whole step. Start with no receipts.
trial(rate, y, h, level, rtol) = segments((y, h) -> rk4(rate, y, h), y -> y[3:3], y, h, level, rtol)
start(st, lost = 0.0, time = 0.0) = [st.fields.B[2:3]..., st.fields.pe, lost, time, zeros(12)]

# The same receipts of the last step or of all steps, from the diagnostics. What the pressure
# stores differs from them by rounding, which the diagnostics report as well.
function receipts(e, part)
    reported(x, name) = getfield(x, Symbol(part, :_, name))
    heat, bath, spread = (getfield(x.history, part) for x in (e, e.bath, e.conduction))
    net, heating, cooling = sum(bath.outward) - sum(bath.inward), 0 // 1, 0 // 1
    excess = sum(bath.represented_inward) + net
    @test (reported(e.bath, :net_outward), reported(e.bath, :storage_defect)) == (net, excess)
    if haskey(e, :thermostat)
        source = e.thermostat
        (; heating, cooling, represented) = getfield(source.history, part)
        defect = represented - (heating - cooling)
        @test (source.rate, source.temperature) == (RATE, REFERENCE)
        @test reported(source, :net_work) == heating - cooling
        @test reported(source, :storage_defect) == defect
        excess += defect
    end
    entropy = spread.represented_entropy - spread.ideal_entropy
    advective = heat.spatial_defect - spread.energy_defect - excess
    @test reported(e.conduction, :entropy_roundoff) == entropy
    @test reported(e.conduction, :advective_spatial_defect) == advective
    joint = bath.represented_joint_entropy - bath.ideal_joint_entropy
    @test near((excess, entropy, advective, spread.energy_defect, joint), zeros(5))
    @test near(bath.represented_inward, bath.inward .- bath.outward)
    works = (heat.pressure_work, heat.outward_enthalpy..., bath.inward..., bath.outward...)
    power = heat.delta_energy - heat.rk_defect
    return [works..., bath.ideal_joint_entropy, spread.ideal_entropy, heating, cooling, power]
end

# Ohm's law E = -(u - J/n) x B - grad(p)/n with the current J = curl(B).
function ohm(n, u, B, p)
    y, z = u[2] .+ DX * B[3] ./ n, u[3] .- DX * B[2] ./ n
    return [z .* B[2] .- y .* B[3] .- DX * p ./ n, u[1] .* B[3], -u[1] .* B[2]]
end

# Interpolate three components linearly between the nodes. The y axis is periodic.
function at(field, x, y)
    x, y = 2x, y / 2
    i, j = min(floor(Int, x), 3) + 1, floor(Int, y) + 1
    s, t = x - i + 1, y - j + 1
    line(a, i) = (1 - t) * a[i, j] + t * a[i, 3-j]
    return Tuple((1 - s) * line(a, i) + s * line(a, i + 1) for a in field)
end

# Kick and move the ions with q*h/m = h/2. The left wall keeps a quarter of an ion or, behind
# its attracting potential, the whole ion. On the right, an ion turns around at the wall or
# in front of its potential. Return the ions and the energy that the wall keeps.
function move(name, ps, E, B, h)
    rows, loss, kept = Vector{Float64}[], 0.0, name == :baths ? 3 / 4 : 0.0
    for p in eachindex(ps.weight)
        x, y, w = ps.x[1][p], ps.x[2][p], ps.weight[p]
        v = boris(getindex.(ps.v, p), at(E, x, y), at(B, x, y), h / 2)
        x, y = x + h * v[1], mod(y + h * v[2], 4)
        if x < 0
            loss += (1 - kept) * w * 2sum(abs2, v)
            w *= kept
        end
        0 <= x <= 2 || ((x, v) = (x < 0 ? -x : 4 - x, (-v[1], v[2], v[3])))
        w > 0 && push!(rows, [x, y, v..., w])
    end
    return stack(rows; dims = 1), loss
end

internal(p) = sum(Q.(VOLUME) .* Q.(p)) / (Q(γ) - 1)
kinetic(ps) = Q(ps.m) * sum(v -> sum(Q.(ps.weight) .* Q.(v) .^ 2), ps.v) / 2
energy(ps, f) = kinetic(ps) + sum(b -> sum(Q.(VOLUME) .* Q.(b) .^ 2), f.B) / 2 + internal(f.pe)

# For each step the levels that are tried with the segment that fails, and the number of
# rates. A segment takes 11 rates, or 8 if the level before has failed in its first segment.
# The heat flow excludes the level 0 from the first step of the first model.
const STEPS = (
    baths = ((1 / 8, [1 => 2, 2 => 0], 11 + 11 + 44), (1 / 16, [0 => 0], 11)),
    fluxes = ((1 / 8, [0 => 1, 1 => 0], 11 + 8 + 11), (1 / 16, [0 => 0], 11)),
)
advance!(st, species) = foreach(h -> step!(st, species, h), (1 / 8, 1 / 16))

@testset "The pressure and all receipts follow their equations: $name" for name in keys(CASES)
    st, species = ready(name)
    total, lost, time, initial = zeros(Rational{BigInt}, 12), 0.0, 0.0, internal(st.fields.pe)
    for (h, trials, evaluations) in STEPS[name]
        old, f0 = deepcopy(only(species)), deepcopy(st.fields)
        law(y) = rates(name, f0.n, f0.ui[1], y)
        runs = map(trials) do (level, _)
            trial(law, start(st, lost, time), h, level, CASES[name].pressure_rtol)
        end
        @test map(run -> run.failed, runs) == last.(trials)
        (By, Bz, p, lost, time, sums) = last(runs).fine

        step!(st, species, h)
        r, f, e = st.last_report, st.fields, open_hall_diagnostics(st).electron_pressure
        @test (r.level, r.rhs_evaluations) == (first(last(trials)), evaluations)
        @test near(f.B, (zeros(CELLS), By, Bz)) && near(f.pe, p)
        @test near((e.history.error, e.history.tolerance), last(runs).worst)
        part = receipts(e, :last)
        total .+= part
        @test near(part, sums) && receipts(e, :cumulative) == total
        @test e.history.last.delta_energy == internal(f.pe) - internal(f0.pe)
        @test (e.internal_energy, e.history.initial_energy) == (internal(f.pe), initial)

        # The ions feel the new fields with the old density and velocity.
        rows, loss = move(name, old, ohm(f0.n, f0.ui, f.B, f.pe), f.B, h)
        ps = only(species)
        @test near(hcat(ps.x..., ps.v..., ps.weight), rows) && near(r.event_energy, -loss)
        @test near(f.E, ohm(f.n, f.ui, f.B, f.pe))

        # Energy leaves with the waves, the electrons, the ions and the heat.
        before, after = energy(old, f0), energy(ps, f)
        @test (r.energy_before, r.energy_after) == ((before, before), (after, after))
        enthalpy, heat = sum(part[2:3]), sum(part[6:7]) - sum(part[4:5]) + part[11] - part[10]
        residual = after - before + r.field.outward_poynting + enthalpy - r.event_energy + heat
        @test r.electron_enthalpy == (enthalpy, enthalpy)
        @test r.energy_residual == (residual, residual)
        if name == :baths
            pool, change = first(e.bath.finite_reservoirs), part[6] - part[4]
            stored = 4 + total[6] - total[4]
            @test (pool.initial_energy, pool.energy, pool.temperature) == (4, stored, stored / 2)
            @test pool.last_energy_change == change && near(stored, 4 - lost)
            @test e.bath.energy_with_plasma == after + stored
        end
    end
    # The diagnostics repeat the parameters of the heat.
    e, given = open_hall_diagnostics(st).electron_pressure, CASES[name]
    @test (e.inflow_pressure, e.bath.faces) == (INFLOW, given.electron_thermal_bath)
    @test e.conduction.coefficient == given.electron_conductivity
end

# Changes of the four histories, of the last step and the total alike, and of the report.
in_bath(change, path...) = damage(change, :bath_history, path...)
in_conduction(change, path...) = damage(change, :conduction_history, path...)
in_thermostat(change, path...) = damage(change, :thermostat_history, path...)
in_pressure(change, path...) = damage(change, :thermal_history, path...)
both(history, change, path...) =
    in_order(history(change, :last, path...), history(change, :cumulative, path...))
report(change, names...) = in_order((damage(change, :last_report, name) for name in names)...)
# Heat that comes in and goes out again, and work that is no more than a defect.
exchange(side) = in_order(both(in_bath, up, :inward, side), both(in_bath, up, :outward, side))
const IDLE =
    in_order(in_pressure(up, :last, :pressure_work), in_pressure(down, :last, :spatial_defect))
gone(_) = nothing

const DAMAGED = (
    baths = [
        "exact scalar must be finite" => in_bath(infinite, :last, :represented_inward, 1),
        "exact scalar must be finite" => in_thermostat(infinite, :last, :represented),
        "exact scalar must be finite" => in_conduction(infinite, :last, :represented_entropy),
        "exact scalar must be finite" => in_pressure(infinite, :tolerance),
        "pressure tolerance differs" => in_pressure(x -> x + 1 // 3, :tolerance),
        "requires a nonnegative Int step" => damage(-, :step),
        "completed thermal boundary history" => in_bath(gone),
        "invalid open Hall boundary heat" => in_bath(negative, :last, :inward, 1),
        "invalid open Hall boundary heat" => in_bath(negative, :last, :outward, 2),
        "invalid open Hall boundary heat" => in_bath(negative, :last, :ideal_joint_entropy),
        "zero-jump open Hall thermal face" => in_bath(zero, :last, :ideal_joint_entropy),
        "without an ideal jump" =>
            in_bath(_ -> H._OpenHallBathLedger((0, 0), (0, 0), (0, 0), 0, 1), :last),
        "channels decrease" => in_bath(up, :last, :inward, 1),
        "channels decrease" => in_bath(up, :last, :outward, 2),
        "channels decrease" => in_bath(up, :last, :ideal_joint_entropy),
        # The bath starts with the energy 4, and some must be left before and after a step.
        "needs positive accepted energies" => both(in_bath, x -> x + 9, :inward, 1),
        "needs positive accepted energies" => in_order(
            both(in_bath, x -> x + 9, :outward, 1),
            in_bath(x -> x + 5, :cumulative, :inward, 1),
        ),
        "requires its accepted heat history" => in_thermostat(gone),
        "heat is negative" => in_thermostat(negative, :last, :heating),
        "reverses its source sign" => in_thermostat(zero, :last, :cooling),
        "reverses its source sign" => in_order(
            in_thermostat(zero, :last, :heating),
            in_thermostat(up, :last, :represented),
        ),
        "heat exceeds its history" => in_thermostat(up, :last, :heating),
        "heat exceeds its history" => in_thermostat(up, :last, :cooling),
        "signed reservoir definition" => both(in_bath, up, :inward, 1),
        "signed reservoir definition" => both(in_thermostat, up, :heating),
        "requires a completed diffusion history" => in_conduction(gone),
        "entropy cannot be negative" => in_conduction(negative, :last, :ideal_entropy),
        "zero ideal diffusion" => in_conduction(zero, :last, :ideal_entropy),
        "exceeds the cumulative" => in_conduction(up, :last, :ideal_entropy),
        "positive accumulated exact duration" => in_order(
            damage(zero, :source, :source_elapsed),
            damage(zero, :source, :cumulative, :duration),
        ),
        # The sources are closed, so a common change leaves both flux identities intact.
        "source clock disagrees" => in_order(
            damage(up, :source, :source_elapsed),
            damage(up, :source, :cumulative, :duration),
        ),
        "requires completed thermal history" => in_pressure(gone),
        "does not balance" => in_pressure(up, :last, :pressure_work),
        "does not balance" => in_pressure(up, :cumulative, :pressure_work),
        "histories are inconsistent" => in_pressure(up, :initial_energy),
        "histories are inconsistent" => in_pressure(up, :error),
        "histories are inconsistent" => damage(up, :source, :cumulative, :electron_enthalpy),
        "its thermal channels" => damage(up, :source, :cumulative, :energy_residual),
        "last thermal flux differs" => report(up, :electron_enthalpy, :energy_residual),
        "thermal report energy differs" =>
            report(up, :energy_after, :energy_change, :energy_residual),
        "E differs from completed pressure" => damage(up, :fields, :E, 1, 1),
    ],
    fluxes = [
        "invalid open Hall boundary heat" =>
            in_bath(negative, :last, :represented_joint_entropy),
        "no Robin entropy receipt" => in_bath(up, :last, :ideal_joint_entropy),
        "no Robin entropy receipt" => in_bath(up, :last, :represented_joint_entropy),
        "differs from its flux and elapsed time" => exchange(1),
        "differs from its flux and elapsed time" =>
            in_bath(negative, :last, :represented_inward, 1),
        "inward affine heat carries outward work" => exchange(2),
        "inward affine heat carries outward work" =>
            in_bath(negative, :last, :represented_inward, 2),
        "differs from its analytic integral" =>
            in_order(both(in_bath, up, :inward, 2), report(down, :energy_residual)),
    ],
)

@testset "Restarts continue exactly, and damaged files are refused: $name" for name in keys(CASES)
    check_restart(() -> ready(name), advance!; refused = DAMAGED[name])
end

@testset "A lossless sheath has the electron flux of a reflecting face" begin
    # There is nonzero ion drift at both faces. No ion weight crosses either
    # face, and the two-row periodic derivative gives zero normal current.
    walls = (:specular, :specular)
    bare = ready(:baths; ion_boundary = walls)
    sheathed = ready(:baths; ion_boundary = (0, 0), ion_sheath_potential = (2.0, -0.5))
    for (st, ps) in (bare, sheathed)
        @test any(!iszero, st.fields.ui[1][[1, end], :])
        step!(st, ps, 1 / 32)
        heat = open_hall_diagnostics(st).electron_pressure.history.last
        @test all(iszero, heat.outward_enthalpy)
    end
    model, ps = sheathed
    @test model.fields.pe == first(bare).fields.pe
    @test model.fields.B == first(bare).fields.B
    saved = H._checkpoint_state(model, ps)
    @test saved.configuration.wall_enthalpy === :current_only_v1
    old = Base.structdiff(saved.configuration, (wall_enthalpy = nothing,))
    ambiguous = (; saved..., configuration = old)
    check_rejected(
        () -> H._restore_checkpoint_state!(model, ps, ambiguous),
        "fixed configuration must match",
        model,
        ps,
    )
    @test H._restore_checkpoint_state!(model, ps, saved) === model
end

@testset "Damaged files from the start and from the first step are refused" begin
    saved(st) = H._checkpoint_state(st, st.owners)
    load(change, st) = () -> H._validate_checkpoint_state(change(saved(st)), st)
    seed, first_step, changing = map(name -> first(ready(name)), (:baths, :baths, :fluxes))
    # The heat flow on the right changes its sign during the first step, or it stays outward.
    left, right = CASES.fluxes.electron_thermal_bath
    rising = (; outward_flux = merge(right.outward_flux, (; slope = 4.0)))
    outward = first(ready(:fluxes; electron_thermal_bath = (left, rising)))
    foreach(st -> step!(st, 1 / 8), (first_step, changing, outward))
    # The seed of a generator may be any object, but not a part of the model.
    function seeded(part)
        rng = MersenneTwister(4)
        rng.seed = part
        return "must not reference evolving simulation" => load(damage(_ -> rng, :rng), first_step)
    end
    (; fields, last_report, cumulative, time, thermal) = first_step
    numbers = (fields.n, last_report.kick_work, cumulative.kick_work, time)
    parts = (thermal, thermal.conduction, thermal.bath, thermal.thermostat)
    check_inputs(
        map(seeded, (numbers..., map(part -> part.history, parts)...))...,
        "heat history must be zero" => load(in_bath(up, :last, :ideal_joint_entropy), seed),
        "initial thermostat heat must be zero" => load(in_thermostat(up, :last, :heating), seed),
        "conductive history must be zero" => load(in_conduction(up, :last, :ideal_entropy), seed),
        "thermal ledger must be zero" => load(IDLE, seed),
        "controller history must be zero" =>
            load(in_order(in_pressure(up, :error), in_pressure(up, :tolerance)), seed),
        "RNG must be detached" => load(damage(_ -> changing.rng, :rng), changing),
        "RNG must be detached" => load(damage(_ -> changing.rng_candidate, :rng), changing),
        "heat receipt must equal its cumulative" =>
            load(in_bath(up, :cumulative, :represented_inward, 1), first_step),
        "thermostat work differs from its total" =>
            load(in_thermostat(up, :cumulative, :heating), first_step),
        "conductive receipt must equal its cumulative" =>
            load(in_conduction(up, :cumulative, :energy_defect), first_step),
        "must match cumulative thermal receipt" => load(IDLE, first_step),
        "differs from its accepted stage quadrature" => load(exchange(2), changing),
        "outward affine heat carries inward work" => load(exchange(2), outward),
    )
end

@testset "A heat flux that rises through zero takes back the heat that it gave" begin
    # The flux 4t - 1/4 changes its sign in the middle of the step. Each half of the step moves
    # the heat 1/16 * 1/4 / 2 through a unit of area, and the face has the area 4.
    rising = (; outward_flux = (intercept = -1 / 4, slope = 4.0))
    electron_thermal_bath = (first(CASES.fluxes.electron_thermal_bath), rising)
    st = step!(first(ready(:fluxes; electron_thermal_bath)), 1 / 8)
    heat = open_hall_diagnostics(st).electron_pressure.bath.history.last
    @test heat.inward[2] == heat.outward[2] == 1 // 32
end

@testset "Faces without a bath let no heat through" begin
    # A heat flux of 2^-60 is too small to matter.
    weak = (; outward_flux = 2.0^-60)
    insulated, leaking = map((nothing, (weak, weak))) do electron_thermal_bath
        return step!(first(ready(:fluxes; electron_thermal_bath)), 1 / 16)
    end
    @test near(insulated.fields.pe, leaking.fields.pe)
    @test !haskey(open_hall_diagnostics(insulated).electron_pressure, :bath)
end

@testset "A level is refused by its heat flow, its error or an impossible stage" begin
    # The heat flux through an edge is at most 4*κ*(1/dx + 1/dy)*Θ = 5Θ/2, and the edges of a
    # cell have five times the area of its volume. So its heat decays there at most at the rate
    # (γ - 1)*25/2 = 25/4 divided by the density. At the density one, the left bath adds twice
    # its coefficient, and the thermostat up to 1. The bath itself loses four times the
    # coefficient divided by its capacity. The product with the step must be less than one.
    # The first gas has the density one only next to the left face, and the other gas everywhere.
    even, thin = fill(1 / 2, 4), [3 / 4, 1 / 4, 5 / 4, 1]
    gas(w) = (weights = [w; w; fill(2.0^-60, 2)], max_levels = 0)
    for (w, coefficient, heat_capacity, h, bound) in (
        (thin, 1 / 2, 2.0, 1 / 4, 25 // 4 + 1),
        (even, 35 / 8, 2.0, 1 / 16, 25 // 4 + 35 // 4 + 1),
        (even, 1 / 2, 1 / 8, 1 / 16, 16),
    )
        left = (; coefficient, temperature = 2.0, heat_capacity)
        electron_thermal_bath = (left, CASES.baths.electron_thermal_bath[2])
        detail = obstacle(ready(:baths; gas(w)..., electron_thermal_bath)..., h)
        @test detail == (conduction_interval = h, heat_rowsum = bound)
    end
    # A thermostat with the same rate everywhere adds this rate, with and without conduction.
    st, _ = model(:baths; electron_temperature_relaxation = (rate = 3.0, temperature = 1.0))
    fill!(st.fields.n, 1)
    rowsum(work) = H._open_hall_heat_rowsum(st, work, st.thermal.bath)
    @test (rowsum(st.thermal.conduction), rowsum(nothing)) == (25 // 4 + 1 + 3, 1 + 3)
    # Without a bath and a thermostat, the product may be one. Conduction along both axes
    # allows the rate 4*κx + κy/4.
    strong = (; gas(even)..., electron_conductivity = (3.0, 16.0), pressure_rtol = 1.0)
    detail = obstacle(ready(:fluxes; strong...)..., 1 / 8)
    @test detail == (conduction_interval = 1 / 8, diffusion_rowsum = 16)
    @test step!(first(ready(:fluxes; strong...)), 1 / 16).last_report.level == 0

    # The pressures or the energies 4 - lost of the finite bath differ too much. The largest
    # density at the face and the capacity 2 convert the energy into a pressure.
    function level0(name, h, rtol)
        st, _ = ready(name)
        law(y) = rates(name, st.fields.n, st.fields.ui[1], y)
        return st, trial(law, start(st), h, 0, rtol)
    end
    st, run = level0(:fluxes, 1 / 8, 1e-6)
    detail = obstacle(ready(:fluxes; max_levels = 0)..., 1 / 8)
    @test keys(detail) == (:segment, :pressure_error, :tolerance)
    @test near(Tuple(detail), (1, run.worst...))
    st, run = level0(:baths, 1 / 16, 1e-9)
    detail = obstacle(ready(:baths; max_levels = 0, pressure_rtol = 1e-9)..., 1 / 16)
    density = maximum(st.fields.n[1, :]) / 2
    gap, limit = abs(run.coarse[4] - run.fine[4]), 1e-9 * max(4, 4 - run.fine[4])
    @test keys(detail) == (:segment, :bath_face, :bath_error, :tolerance)
    @test near(Tuple(detail), (1, 1, density * gap, density * limit))

    fast = ready(:fluxes; speed = 40, max_levels = 0)
    @test obstacle(fast..., 1 / 8).reason == :pressure_positivity
    # Here the new pressure is exactly zero.
    empty() = H._open_hall_pressure_affine!([1.0], [1.0], 1.0, 1, ([-1.0],), (1,))
    @test_throws ":pressure_positivity" empty()
    hot = ready(:fluxes; speed = 2e10, max_levels = 0, pe = fill(1e300, CELLS))
    @test obstacle(hot..., 1 / 8).reason == :pressure_flux_range
    # The level 0 is too long for the thermostat, and half of the level 1 is not normal.
    electron_temperature_relaxation = (rate = fill(1e308, CELLS), temperature = REFERENCE)
    detail = obstacle(ready(:baths; electron_temperature_relaxation)..., 4floatmin())
    @test detail isa ArgumentError
end

@testset "Invalid arguments and changes behind the back of the model are refused" begin
    function thermal(; faces = INFLOW, rtol = 1e-6, atol = 0.0, transport = nothing)
        op, none = MixedShockOperators(CELLS, LENGTHS), (nothing, nothing, nothing)
        return H._open_hall_make_thermal(op, faces, rtol, atol, none..., transport)
    end
    function step_after(change!)
        st, species = ready(:baths)
        change!(st)
        return step!(st, species, 1 / 16)
    end
    function save_after(change!)
        st, species = ready(:baths)
        change!(st)
        return H._checkpoint_state(st, species)
    end
    ledger(; inward = (0, 0), joint = 0) =
        H._OpenHallBathLedger(inward, (0, 0), (0, 0), min(joint, 1), joint)
    record(last, total) = H._OpenHallBathHistory(last, total)
    face(spec) = H._open_hall_make_bath((spec, nothing), Float64)
    flux, robin = face((; outward_flux = 1.0)), face((coefficient = 1.0, temperature = 1.0))
    check = H._open_hall_validate_bath_history
    affine(dt, elapsed) =
        H._open_hall_validate_affine_heat(nothing, flux.faces, nothing, dt, Q(elapsed), nothing, 1)
    check_inputs(
        "requires an electron inflow pressure pair" => () -> thermal(; faces = (1.0,)),
        "tolerance disappears" => () -> thermal(; rtol = big"1e-400"),
        "tolerance disappears" => () -> thermal(; atol = big"1e-400"),
        "must be :planar_donor or" => () -> thermal(; transport = :upwind),
        "requires singleton transverse axes" => () -> thermal(; transport = :planar_donor),
        "must be strictly positive" => () -> model(:fluxes; pe = zeros(CELLS)),
        "pressure seed crosses a finite" => () -> model(:fluxes; pe = fill(NaN, CELLS)),
        # This gas has the energy 1/4. A model may start with any positive energy.
        "donor_entropy requires planar" =>
            () -> open_hall_diagnostics(
                first(ready(:fluxes; pe = fill(1 / 64, CELLS)));
                donor_entropy = true,
            ),
        "histories are inconsistent" => () -> step_after(st -> st.fields.pe[1] = 2),
        "admissible pressure" => () -> step_after(st -> st.fields.pe[1] = 0),
        "E differs from completed pressure" => () -> save_after(st -> st.fields.E[1][1] = 2),
        "requires an active face" => () -> check(nothing, record(ledger(), ledger()), 0),
        "inactive thermostat carries" =>
            () -> H._open_hall_validate_thermostat_history(nothing, 1, 0),
        "inactive or zero-jump" =>
            () -> check(flux, record(ledger(), ledger(; inward = (0, 1))), 1),
        "channels decrease" =>
            () -> check(robin, record(ledger(; joint = 2), ledger(; joint = 1)), 2),
        "invalid completed source interval" => () -> affine(1.0, 1 / 2),
        "seed has an advanced clock" => () -> affine(0.0, 1.0),
        "requires its accepted dyadic level" => () -> affine(1.0, 1.0),
    )
end
