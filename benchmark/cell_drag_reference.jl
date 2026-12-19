# julia --startup-file=no --threads=1 --project=. benchmark/cell_drag_reference.jl
module CellDragReference
using HybridPlasmaPIC

# Momentum and heat of ElectronIonCellDrag against the continuous pair law
#   dP_s/dt = -nu_s mu_s (u_s - u_e),    dP_e/dt = sum_s nu_s mu_s (u_s - u_e),
#   dH_s/dt = nu_s mu_s |u_s - u_e|^2,   mu_s = M_e M_s / (M_e + M_s).
# A lone pair then relaxes its relative drift at rate nu_s, as the rates are
# documented. A fraction f of H_s heats species s and 1-f heats the electrons.
# With U = 3NT/2 for each gas the entropy production is
#   dS/dt = sum_s (dH_s/dt) [(1-f)/T_e + f/T_s].
#
# Gates, fixed before any result:
# - One species is one exact exponential map, so it must agree to rounding.
# - Two species use a palindromic product of exact pair maps. Its global error
#   has even powers only, C2 h^2 + C4 h^4, so the order is 2 with an O(h^2)
#   correction. ORDER_BAND is wide compared with that correction at the
#   coarsest nu h = 1/4, and ERROR_LIMIT is (nu h)^2 = 1/256 at the finest h.
# - A control reference with reversed recoil or without the ion heat share
#   must miss by more than CONTROL_FACTOR times ERROR_LIMIT.
const ORDER_BAND = 0.1
const ERROR_LIMIT = 1 / 256
const CONTROL_FACTOR = 10
const HORIZON = 1.0
const STEPS = (4, 8, 16)

const SHARE = 0.375
const RATES = (1.0, 0.5)
const ION_MASS = (1.0, 3.0)
const ELECTRON_MASS = [0.5, 1.25]
# Counts enter only through the entropy. They set each temperature scale.
const ELECTRON_COUNT = [1.0, 2.0]
const ELECTRON_HEAT = [0.375, 0.75]
const ELECTRON_VELOCITY = ([0.25, -0.25], [-0.125, 0.375], [0.125, 0.25])
# Cell-dependent weights and drifts with both signs in every component.
const WEIGHTS = (0.25, 0.5, 0.25)
const SCALE = ((1.0, 0.5), (0.75, 1.25))
const DRIFT = (
    ((-0.5, 0.5, 0.25), (0.25, -0.125, -0.5)),
    ((0.375, -0.25, -0.375), (-0.125, 0.625, 0.125)),
)
const FLUCTUATION = ((0.5, -0.25, 0.125), (-0.375, 0.25, 0.5), (0.25, -0.125, -0.75))

grid() = FourierGrid((2,), (1.0,))

function population(s)
    ps = ParticleSet{1,Float64}(2 * length(WEIGHTS); q = s, m = ION_MASS[s])
    for c = 1:2, k in eachindex(WEIGHTS)
        p = (c - 1) * length(WEIGHTS) + k
        # All markers stay well inside their half-unit cell.
        ps.x[1][p] = (c - 1) / 2 + k / 8
        ps.weight[p] = SCALE[s][c] * WEIGHTS[k]
        for d = 1:3
            ps.v[d][p] = DRIFT[s][c][d] + FLUCTUATION[k][d]
        end
    end
    return ps
end

function drag(species, rates, dt; share = SHARE)
    return ElectronIonCellDrag(
        grid(),
        species;
        mass = copy(ELECTRON_MASS),
        velocity = map(copy, ELECTRON_VELOCITY),
        thermal_energy = copy(ELECTRON_HEAT),
        dt,
        relaxation_rates = rates,
        ion_heat_fraction = share,
    )
end

markers(c) = ((c-1)*length(WEIGHTS)+1):(c*length(WEIGHTS))

function moments(ps, c)
    rows = markers(c)
    mass = ps.m * sum(ps.weight[rows])
    mean = [ps.m * sum(ps.weight[p] * ps.v[d][p] for p in rows) / mass for d = 1:3]
    thermal = ps.m * sum(ps.weight[p] * (ps.v[d][p] - mean[d])^2 for p in rows, d = 1:3) / 2
    return (; mass, mean, thermal, count = sum(ps.weight[rows]))
end

# State: u_e, u_1, u_2, H_1, H_2, S. Classical RK4 on 4096 steps leaves an
# error near (1/4096)^4/120 < 1e-16, below every gate.
function reference(opening, c; recoil = 1, share = SHARE)
    Me = ELECTRON_MASS[c]
    mu = map(o -> Me * o.mass / (Me + o.mass), opening)
    function rate(y)
        out = zero(y)
        power = map(1:2) do s
            force = RATES[s] * mu[s] .* (y[(3s+1):(3s+3)] .- y[1:3])
            out[1:3] .+= force ./ Me
            out[(3s+1):(3s+3)] .-= recoil .* force ./ opening[s].mass
            return sum(force .* (y[(3s+1):(3s+3)] .- y[1:3]))
        end
        out[10:11] .= power
        electron = 2 * (ELECTRON_HEAT[c] + (1 - share) * (y[10] + y[11])) / (3 * ELECTRON_COUNT[c])
        for s = 1:2
            ion = 2 * (opening[s].thermal + share * y[9+s]) / (3 * opening[s].count)
            out[12] += power[s] * ((1 - share) / electron + share / ion)
        end
        return out
    end
    y = [[a[c] for a in ELECTRON_VELOCITY]; opening[1].mean; opening[2].mean; zeros(3)]
    count = 4096
    h = HORIZON / count
    for _ = 1:count
        k1 = rate(y)
        k2 = rate(y .+ (h / 2) .* k1)
        k3 = rate(y .+ (h / 2) .* k2)
        k4 = rate(y .+ h .* k3)
        y = y .+ (h / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    return y
end

function discrepancy(y, target)
    return (
        velocity = maximum(abs, y[1:9] .- target[1:9]),
        heat = maximum(abs, y[10:11] .- target[10:11]),
        entropy = abs(y[12] / target[12] - 1),
    )
end

function total_energy(source, species)
    electron = sum(
        source.mass[c] * sum(abs2, (a[c] for a in source.velocity)) / 2 + source.thermal_energy[c]
        for c = 1:2
    )
    ion = sum(
        ps.m * ps.weight[p] * sum(abs2, (v[p] for v in ps.v)) / 2 for ps in species for
        p in eachindex(ps.weight)
    )
    return electron + ion
end

function measure(steps, targets, openings)
    species = [population(1), population(2)]
    before = deepcopy(species)
    source = drag(species, RATES, HORIZON / steps)
    energy = total_energy(source, species)
    for _ = 1:steps
        step!(source, species)
    end
    ledger = electron_cell_drag_diagnostics(source).cumulative
    # Every stored value carries at most half an ulp per step. All speeds are
    # below 2 and the total mass is below 8, so impulses round below this sum.
    rounding = steps * 14 * 8 * eps(2.0)
    @assert maximum(abs, ledger.momentum_defect) < rounding
    @assert abs(ledger.energy_defect) < 2 * rounding
    @assert abs(total_energy(source, species) - energy) < 2 * rounding
    @assert ledger.ion_heating == Rational{BigInt}(SHARE) * ledger.drift_heating
    @assert ledger.ion_heating + ledger.electron_heating == ledger.drift_heating

    errors = map(1:2) do c
        closing = [moments(species[s], c) for s = 1:2]
        heat = [(closing[s].thermal - openings[c][s].thermal) / SHARE for s = 1:2]
        # Internal-energy changes give each gas entropy 3N/2 log(U'/U).
        entropy = 1.5 * ELECTRON_COUNT[c] * log(source.thermal_energy[c] / ELECTRON_HEAT[c])
        for s = 1:2
            gas = openings[c][s]
            entropy += 1.5 * gas.count * log(closing[s].thermal / gas.thermal)
            # Warm heating scales the original deviations about the new mean.
            stretch = sqrt(closing[s].thermal / gas.thermal)
            for p in markers(c), d = 1:3
                deviation = before[s].v[d][p] - gas.mean[d]
                expected = closing[s].mean[d] + stretch * deviation
                @assert abs(species[s].v[d][p] - expected) < 64 * steps * eps(2.0)
            end
        end
        state = [[a[c] for a in source.velocity]; closing[1].mean; closing[2].mean; heat; entropy]
        println((; steps, cell = c, state, target = targets[c]))
        discrepancy(state, targets[c])
    end
    recorded = sum(t -> t[10] + t[11], targets)
    @assert abs(Float64(ledger.drift_heating) / recorded - 1) < ERROR_LIMIT * 16^2 / steps^2
    return errors
end

function coupled()
    openings = [[moments(population(s), c) for s = 1:2] for c = 1:2]
    targets = [reference(openings[c], c) for c = 1:2]
    for c = 1:2
        # Energy conservation closes the independent reference on its own.
        y, gas = targets[c], openings[c]
        kinetic(u, M) = M * sum(abs2, u) / 2
        opening = kinetic([a[c] for a in ELECTRON_VELOCITY], ELECTRON_MASS[c])
        closing = kinetic(y[1:3], ELECTRON_MASS[c])
        for s = 1:2
            opening += kinetic(gas[s].mean, gas[s].mass)
            closing += kinetic(y[(3s+1):(3s+3)], gas[s].mass)
        end
        @assert abs(opening - closing - y[10] - y[11]) < 1e-12
        for (name, options) in
            ((:reversed_recoil, (recoil = -1,)), (:omitted_ion_share, (share = 0.0,)))
            miss = maximum(discrepancy(reference(gas, c; options...), y))
            println((; control = name, cell = c, miss))
            @assert miss > CONTROL_FACTOR * ERROR_LIMIT
        end
    end
    coarse = measure(first(STEPS), targets, openings)
    for steps in Base.tail(STEPS)
        fine = measure(steps, targets, openings)
        for c = 1:2
            order = map((a, b) -> log2(a / b), coarse[c], fine[c])
            println((; steps, cell = c, errors = fine[c], order))
            @assert all(p -> abs(p - 2) < ORDER_BAND, order)
        end
        coarse = fine
    end
    @assert all(e -> maximum(e) < ERROR_LIMIT, coarse)
    return nothing
end

# One stiff step with nu h = 2 must land on the exact exponential.
function single()
    ps = population(1)
    opening = [moments(ps, c) for c = 1:2]
    source = drag([ps], (2.0,), 1.0)
    step!(source, [ps])
    ledger = electron_cell_drag_diagnostics(source).last
    released = 0.0
    for c = 1:2
        gas, Me = opening[c], ELECTRON_MASS[c]
        mu = Me * gas.mass / (Me + gas.mass)
        ue = [a[c] for a in ELECTRON_VELOCITY]
        relative = gas.mean .- ue
        impulse = -mu * expm1(-2.0) .* relative
        heat = -mu * expm1(-4.0) * sum(abs2, relative) / 2
        released += heat
        closing = moments(ps, c)
        error = (
            electron = maximum(abs, [a[c] for a in source.velocity] .- ue .- impulse ./ Me),
            ion = maximum(abs, closing.mean .- gas.mean .+ impulse ./ gas.mass),
            ion_heat = abs(closing.thermal - gas.thermal - SHARE * heat),
            electron_heat = abs(source.thermal_energy[c] - ELECTRON_HEAT[c] - (1 - SHARE) * heat),
        )
        println((; single = c, relative, impulse, heat, error))
        # A few additions of values below two, each within one ulp.
        @assert maximum(error) < 64 * eps(2.0)
        # The electrons move toward the ions in every component.
        @assert all(impulse .* relative .> 0)
    end
    @assert abs(Float64(ledger.drift_heating) - released) < 64 * eps(2.0)
    return nothing
end

# Cold ions receive their heat as two opposed streams along the drift.
function cold()
    ps = population(1)
    for c = 1:2, p in markers(c), d = 1:3
        ps.v[d][p] = DRIFT[1][c][d]
    end
    source = drag([ps], (2.0,), 1.0)
    step!(source, [ps])
    for c = 1:2
        Me = ELECTRON_MASS[c]
        mass = SCALE[1][c] * ION_MASS[1]
        mu = Me * mass / (Me + mass)
        relative = [DRIFT[1][c][d] - ELECTRON_VELOCITY[d][c] for d = 1:3]
        heat = -mu * expm1(-4.0) * sum(abs2, relative) / 2
        gas = moments(ps, c)
        mean = [DRIFT[1][c][d] + mu * expm1(-2.0) * relative[d] / mass for d = 1:3]
        # Random motion must stay parallel to the released drift.
        residual = maximum(markers(c)) do p
            w = [ps.v[d][p] - gas.mean[d] for d = 1:3]
            along = sum(w .* relative) / sum(abs2, relative)
            return maximum(abs, w .- along .* relative)
        end
        error = (;
            mean = maximum(abs, gas.mean .- mean),
            heat = abs(gas.thermal - SHARE * heat),
            residual,
        )
        println((; cold = c, thermal = gas.thermal, error))
        @assert maximum(error) < 64 * eps(2.0)
    end
    return nothing
end

# One marker cannot hold random energy about its own mean. The rejected step
# must leave the electrons, ions and clock untouched.
function lone_marker()
    ps = ParticleSet{1,Float64}(1; q = 1, m = 1)
    ps.x[1][1] = 0.25
    ps.v[1][1] = 1.0
    source = drag([ps], (1.0,), 0.5)
    snapshot() = deepcopy((
        source.velocity,
        source.thermal_energy,
        ps.v,
        electron_cell_drag_diagnostics(source),
    ))
    saved = snapshot()
    try
        step!(source, [ps])
        error("a single marker accepted positive ion heat")
    catch err
        err isa ArgumentError && occursin("at least two contributing markers", err.msg) || rethrow()
    end
    @assert isequal(snapshot(), saved)
    return nothing
end

function main()
    println((; julia = VERSION, share = SHARE, rates = RATES))
    single()
    cold()
    lone_marker()
    coupled()
    return nothing
end

main()
end
