# The heat that kinetic ions and fluid electrons exchange in the collisional hybrid model.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../integrators/support/collisional_hybrid.jl")
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const ELECTRON_MASS, LOGS = 1 / 8, (50, 100, 0)
const PLANE, SHORT = FourierGrid((4, 3), (2.0, 1.8)), FourierGrid((2,), (1.0f0,))
const LINE = FourierGrid((4,), (2.0,))
const HEATED, RESISTIVE = EvolvingElectrons(5 / 3), TransportElectrons(5 / 3)
const REQUEST = ElectronIonThermalExchange(; electron_mass = ELECTRON_MASS, coulomb_log = [LOGS...])
const FRICTION = ElectronIonThermalExchange(; coulomb_log = :resistivity)
const PROTONS_ONLY = [2.0 0 0; 0 0 0; 0 0 0] # The ions of the other species never collide.
const CAP = 0.02
const VARIABLE = (; variable_intervals = true)
# The number at the end identifies the format of the files in the guide.
const CASES = (
    nearest = (PLANE, HEATED, NGP(), (;), (; rng = Xoshiro(3)), 2),
    short = (SHORT, RESISTIVE, TSC(), (; η = 0.02), (; rng = MersenneTwister(4)), 3),
    linear = (LINE, HEATED, CIC(), (;), (; rng = Xoshiro(5), VARIABLE...), 5),
    friction_nearest = (
        PLANE,
        RESISTIVE,
        NGP(),
        (; η = 0.3),
        (; rng = Xoshiro(6), electron_ion = FRICTION),
        2,
    ),
    friction_linear = (
        LINE,
        RESISTIVE,
        CIC(),
        (; η = 0.3),
        (; rng = Xoshiro(7), electron_ion = FRICTION),
        3,
    ),
    coulomb_nearest = (
        PLANE,
        RESISTIVE,
        NGP(),
        (; resistivity = 0.1),
        (; rng = Xoshiro(8), electron_ion = FRICTION),
        2,
    ),
    coulomb_linear = (
        LINE,
        RESISTIVE,
        CIC(),
        (; resistivity = 0.1),
        (; rng = Xoshiro(9), electron_ion = FRICTION),
        3,
    ),
)

"""
Return protons, alpha particles and ions without a Coulomb logarithm. The nearest node and the cell of a
particle have the same number and stay the same. The two alpha particles in the first cell
have one place and one velocity.
"""
function arranged(name)
    grid, _, _, _, options, _ = CASES[name]
    # Friction heats all ions, and a single one in a cell cannot take heat and keep its velocity.
    return arranged(grid, haskey(options, :electron_ion) ? 2 : 1)
end
function arranged(g::FourierGrid{D,T}, others) where {D,T}
    rng, corners = Xoshiro(2), vec(collect(CartesianIndices(g.n)))
    return map([(1, 1, 4, 0.6), (2, 4, 2, 0.3), (3, 7, others, 0.1)]) do (q, m, per_cell, density)
        ps = ParticleSet{D,T}(per_cell * length(corners); q, m)
        cells = repeat(corners; inner = per_cell)
        for d = 1:D
            ps.x[d] .= g.dx[d] .* (getindex.(cells, d) .- 1 .+ 0.15 .+ 0.2 .* rand!(rng, ps.x[d]))
        end
        foreach(v -> v .= T(0.4) .* randn!(rng, v), ps.v)
        ps.weight .= density * prod(g.dx) / per_cell .* (0.5 .+ rand!(rng, ps.weight))
        q == 2 && foreach(a -> a[1:per_cell] .= a[1], (ps.x..., ps.v...))
        return ps
    end
end

function build(name; closure = CASES[name][2], species = arranged(name), options...)
    grid, _, shape, physics, usual, _ = CASES[name]
    inner = hybrid(grid, closure, shape; physics...)
    usual = (; dt = CAP, COULOMB..., coulomb_log = PROTONS_ONLY, electron_ion = REQUEST, usual...)
    return CollisionalHybridStepper(inner, species; usual..., options...), species
end
function start(name; prepare! = Returns(nothing), options...)
    st, species = build(name; options...)
    prepare!(st.inner.fields, species)
    return init!(st, species), species
end
function started(name; options...)
    st, species = start(name; options...)
    return step!(st, species, CAP), species
end

function thermal_energy(mass, v)
    mean = vec(mass' * v) ./ sum(mass)
    return mean, sum(mass .* (v .- mean') .^ 2) / 2
end

# Give the ions with these masses the thermal energy `target` and a mean velocity.
function scaled(mass, v, target, mean)
    centre, energy = thermal_energy(mass, v)
    return mean' .+ sqrt(target / energy) .* (v .- centre')
end

# Electrons slow the thermal motion of ions and kick them. The `share` of the thermal energy is lost
# and replaced by random velocities of the variance `share * variance`. Afterwards the ions have
# the energy `target` and their old mean velocity.
function stir(mass, v, target, share, variance, rng, T)
    mean, energy = thermal_energy(mass, v)
    draws = permutedims([big(randn(rng, T)) for _ = 1:3, _ in mass])
    seeds = energy > 0 ? sqrt(1 - share) .* v .+ sqrt(share * variance) .* draws : draws
    return scaled(mass, seeds, target, mean)
end

# Ions and electrons go the part a/(1 + a) of the way to their common temperature in the time `h`.
# Return `a` for ions with this Coulomb logarithm.
function depth(ps, logarithm, h, density, Te, Ti, Ce, Ci)
    (; epsilon0, weight_to_number) = COULOMB
    speed = Te / ELECTRON_MASS + Ti / ps.m
    rate =
        8sqrt(2big(pi)) * weight_to_number * density * ps.q^2 * logarithm /
        (3 * (4big(pi) * epsilon0)^2 * ELECTRON_MASS * ps.m * speed^(3 // 2))
    return h * Ce * rate / Ci
end

# Collisions that pull with the force κ q² (u - u_e) on an ion change its thermal energy by
# 3 κ q²/m (Te - Ti) in a unit of time. The resistivity of the plasma determines κ.
function pulled(ps, η, h, number, density, squares, Ci)
    return h * 3 * η * density^2 / squares * ps.q^2 / ps.m * number / Ci
end

"""
Let ions and electrons exchange heat for the time `h`, and return the parts of the way for all
linked pairs. A group holds the ions of a species in a cell, or next to a node for `NGP`. It is
linked to the nodes that receive its charge.
"""
function exchange!(inner, species, h, rng; friction = false)
    (; g, shape) = inner
    T, volume, nodes = eltype(inner.fields.n), prod(big, g.dx), 1:prod(g.n)
    deposit(ps) = big.(vec(density!(zeros(T, g.n), ps, g, shape)))
    density, pe = sum(ps -> ps.q * deposit(ps), species), big.(vec(inner.fields.pe))
    squares = sum(ps -> big(ps.q)^2 * deposit(ps), species)
    Ce, nearest = 3 / 2 * volume .* density, shape isa NGP
    groups = Dict{NTuple{2,Int},Any}()
    for (s, ps) in enumerate(species), f in nodes
        place(d, p) = mod(floor(Int, ps.x[d][p] / g.dx[d] + nearest / 2), g.n[d]) + 1
        number(p) = LinearIndices(g.n)[ntuple(d -> place(d, p), length(g.n))...]
        inside = [number(p) == f && ps.weight[p] > 0 for p in eachindex(ps.weight)]
        (friction || LOGS[s] > 0) && any(inside) || continue
        members, ions = deepcopy(ps), findall(inside)
        members.weight .*= inside
        mass, v = big(ps.m) .* ps.weight[ions], big.(stack(ps.v)[ions, :])
        C = 3 / 2 * sum(mass) / ps.m
        charge = volume .* deposit(members)
        groups[s, f] = (; ions, mass, C, v = Ref(v), charge, m = ps.m)
    end
    function temperature((s, f, _))
        (; mass, v, C) = groups[s, f]
        return last(thermal_energy(mass, v[])) / C
    end
    links = sort([(key..., j) for (key, group) in groups for j in nodes if group.charge[j] > 0])
    computed = map(links) do link
        s, f, j = link
        Te, Ti = pe[j] / density[j], temperature(link)
        (; charge, C) = groups[s, f]
        a = if friction
            coulomb = inner.model isa CoulombHybridModel
            Z = squares[j] / density[j]
            η = coulomb ? T(inner.model.resistivity) * Z / sqrt(Te^3) : T(inner.model.η)
            pulled(species[s], η, h, charge[j], density[j], squares[j], C)
        else
            depth(species[s], LOGS[s], h, charge[j] / volume, Te, Ti, Ce[j], C)
        end
        return a / (1 + a)
    end
    parts = Dict(zip(links, computed))
    # All groups at a node act at once for `NGP`. Otherwise one link follows the other.
    stages = nearest ? [filter(link -> link[3] == j, links) for j in nodes] : [[a] for a in links]
    for stage in stages
        j, C = last(first(stage)), [groups[s, f].C for (s, f, _) in stage]
        Te, Ti, shares = pe[j] / density[j], map(temperature, stage), [parts[a] for a in stage]
        common = (Ce[j] * Te + sum(C .* shares .* Ti)) / (Ce[j] + sum(C .* shares))
        gains = C .* shares .* (common .- Ti)
        for (k, (s, f, _)) in enumerate(stage)
            (; mass, v, m) = groups[s, f]
            v[] = stir(mass, v[], C[k] * Ti[k] + gains[k], shares[k], common / m, rng, T)
        end
        pe[j] -= 2 / 3 * sum(gains) / volume
    end
    for ((s, _), group) in groups, c = 1:3
        species[s].v[c][group.ions] .= group.v[][:, c]
    end
    vec(inner.fields.pe) .= pe
    return [parts[a] for a in reduce(vcat, stages)]
end

# The change of the entropy when temperatures and heat capacities are known.
entropy(C, before, after) = sum(C .* log.(big.(after) ./ big.(before)))
within(value, (low, high)) = low <= value <= high

# The heat capacities and temperatures of the electrons and ions that a row of a receipt links.
# `share` is the energy of electrons of unit pressure at a node.
function reservoirs(report, row, share)
    nearest = haskey(row, :ions)
    ions = nearest ? filter(ion -> !iszero(ion.beta[2]), row.ions) : [row]
    n = Q(nearest ? row.density : report.density[row.node])
    C = [ion.before.capacity for ion in ions]
    old, new = [ion.before.thermal for ion in ions], [ion.after.thermal for ion in ions]
    before, after = [Q(row.pressure_before) / n; old ./ C], [Q(row.pressure_after) / n; new ./ C]
    return [n * share; C], before, after
end
rows(report) = haskey(report, :cells) ? report.cells : report.edges

# The receipt of a step must agree with the ions and the pressure that the model stores.
function check_receipt(st, species, parts)
    report, g = electron_ion_exchange_diagnostics(st, species), st.grid
    T, volume, pe = eltype(st.inner.fields.pe), prod(Q, g.dx), st.inner.fields.pe
    gamma = Q(T(5 / 3)) - 1
    charge = sum(ps -> Q(ps.q) * sum(Q, ps.weight), species)
    clock = (st.source_time, st.source_count, st.inner.last_dt[])
    @test (report.time, report.step, report.dt) == clock
    for row in rows(report)
        C, before, after = reservoirs(report, row, volume / gamma)
        cold = any(iszero, before)
        @test row.entropy == (cold ? :cold_positive : :resolved)
        cold || @test within(entropy(C, before, after), row.entropy_bounds)
    end
    if st.shape isa NGP
        cells = report.cells
        beta = [ion.beta for row in cells for ion in row.ions if !iszero(ion.beta[2])]
        initial = [row.pressure_before for row in cells]
        ions = [ion.before.kinetic for row in cells for ion in row.ions]
        deposited = sum(row -> Q(row.density), cells) * volume
        defect, bound = sum(row -> row.energy_defect, cells), sum(row -> row.energy_bound, cells)
        @test sum(row -> row.charge_defect, cells) == deposited - charge
    else
        beta = [edge.beta for edge in report.edges]
        initial, frames = report.initial_pressure, report.initial_frames
        ions = [frame.statistics.kinetic for frame in frames]
        deposited = sum(Q, report.density) * volume
        lost = [species[frame.species].q for frame in frames] .* report.frame_partition
        defect, bound = report.energy_defect, report.energy_bound
        @test deposited - charge == sum(report.charge_defect) + sum(Q.(lost))
    end
    @test all(((low, middle, high),) -> low <= middle <= high, beta)
    @test BigFloat.(getindex.(beta, 2)) ≈ parts rtol = 256eps(T)
    stored = sum(species) do ps
        squares = sum(v -> Q.(v) .^ 2, ps.v)
        return Q(ps.m) / 2 * sum(Q.(ps.weight) .* squares)
    end
    gained = stored - sum(ions) + volume / gamma * (sum(Q, pe) - sum(Q, initial))
    @test gained == defect
    @test abs(defect) <= bound
end

@testset "Heat follows collisions in every step, $name" for name in keys(CASES)
    grid, closure, shape, physics, options, schema = CASES[name]
    st, species = start(name)
    known, ions = hybrid(grid, closure, shape; physics...), arranged(name)
    friction = haskey(options, :electron_ion)
    init!(known, ions)
    @test electron_ion_exchange_diagnostics(st, species) === nothing
    rng, parts = copy(options.rng), nothing
    for dt in (name === :linear ? (0.02, 0.01) : (CAP, CAP))
        exchange(h) = parts = exchange!(known, ions, h, rng; friction)
        follow!(known, ions, dt, rng, PROTONS_ONLY; exchange! = exchange)
        step!(st, species, dt)
        @test all(<=(1), errors(st.inner, species, known, ions))
        @test next(st.rng) == next(rng)
        check_receipt(st, species, parts)
    end
    @test H._checkpoint_state(st, species).schema == schema
end

@testset "Rounding may lower the entropy near equilibrium, $shape" for shape in (NGP(), CIC())
    # The temperatures differ by 1e-4. The exchange gains entropy with the square of this, which is
    # less than the rounding of a Float32 number.
    g, rng, common = FourierGrid((4, 3), (2.0f0, 1.8f0)), Xoshiro(10), 0.3
    species = arranged(g, 2)
    options = (; dt = CAP, COULOMB..., coulomb_log = PROTONS_ONLY, electron_ion = REQUEST, rng)
    st = CollisionalHybridStepper(hybrid(g, HEATED, shape), species; options...)
    init!(st, species)
    for ps in species, ions in Iterators.partition(eachindex(ps.weight), nparticles(ps) ÷ prod(g.n))
        weight, temperature = big.(ps.weight[ions]), common * (1 + 1e-4 * randn(rng))
        v = big.(randn(rng, length(ions), 3))
        v = scaled(ps.m .* weight, v, 3 / 2 * sum(weight) * temperature, zeros(3))
        foreach(c -> ps.v[c][ions] .= v[:, c], 1:3)
    end
    density = sum(ps -> ps.q .* density!(zeros(Float32, g.n), ps, g, shape), species)
    st.inner.fields.pe .= common .* density
    H._apply_electron_ion!(st.electron_ion, st, species, Float32(CAP))
    report = st.thermal_work.pending
    share = prod(Q, g.dx) / (Q(Float32(5 / 3)) - 1)
    changes = map(rows(report)) do row
        C, before, after = reservoirs(report, row, share)
        change = entropy(C, before, after)
        @test within(change, row.entropy_bounds)
        # Every stored number has a relative error of half of eps, and energies have twice that.
        @test change >= -2eps(Float32) * sum(C)
        return change
    end
    @test any(<(0), changes)

    # An exchange that takes heat from the colder side is refused.
    wrong = Q[1//2, 5//2]
    @test_throws "entropy falls by more" H._electron_ion_entropy(Q[1, 1], Q[1, 2], wrong, wrong, 40)
end

const SOME = (:nearest, :linear)
still!(fields, species) =
    foreach(a -> fill!(a, 0), (fields.pe, fields.B..., (v for ps in species for v in ps.v)...))
idle(report) = report.policy == 1 ? isempty(report.cells) : isempty(report.edges)

@testset "No heat flows in a cold plasma or without logarithms, $name" for name in SOME
    st, species = start(name; prepare! = still!, coulomb_log = zeros(3, 3))
    step!(st, species, CAP)
    @test all(iszero, st.inner.fields.pe)
    @test all(ps -> all(v -> all(iszero, v), ps.v), species)
    @test next(st.rng) == next(CASES[name][5].rng)
    report = electron_ion_exchange_diagnostics(st, species)
    @test !isempty(rows(report))
    @test all(row -> row.entropy === :unchanged, rows(report))

    none = ElectronIonThermalExchange(; electron_mass = ELECTRON_MASS, coulomb_log = 0)
    without() = start(name; electron_ion = none, coulomb_log = zeros(3, 3))
    st, species = without()
    grid, closure, shape, _ = CASES[name]
    known, ions = hybrid(grid, closure, shape), arranged(name)
    step!(init!(known, ions), ions, CAP)
    step!(st, species, CAP)
    @test isempty(differences(contents(st.inner.fields, species), contents(known.fields, ions)))
    @test idle(electron_ion_exchange_diagnostics(st, species))
    check_restart(without, (st, species) -> step!(st, species, CAP))
    filled =
        name === :nearest ?
        "must have an empty receipt" => put(report.cells[1:1], :thermal_report, :cells) :
        "requires its empty numeric receipt" => put(raise, :thermal_report, :energy_bound)
    check_damage((st, species), filled)
end

@testset "Warm electrons heat ions that are all at rest" begin
    function rest!(fields, species)
        foreach(ps -> foreach(v -> fill!(v, 0), ps.v), species)
        foreach(B -> fill!(B, 0), fields.B)
    end
    st, species = start(:linear; prepare! = rest!)
    known, ions = hybrid(CASES.linear[1:3]...), arranged(:linear)
    rest!(known.fields, ions)
    init!(known, ions)
    rng, parts = copy(CASES.linear[5].rng), nothing
    exchange(h) = parts = exchange!(known, ions, h, rng)
    follow!(known, ions, CAP, rng, PROTONS_ONLY; exchange! = exchange)
    step!(st, species, CAP)
    @test all(<=(1), errors(st.inner, species, known, ions))
    @test [any(!iszero, ps.v[1]) for ps in species] == [true, true, false]
    check_receipt(st, species, parts)
end

@testset "A step that cannot heat the ions changes nothing, $name" for name in SOME
    lonely!(fields, species) = species[2].weight[2] = 0
    frozen!(fields, species) = fill!(fields.pe, 0)
    for (message, prepare!) in
        ("single positive marker cannot receive" => lonely!, "singular mixed cold" => frozen!)
        st, species = start(name; prepare!)
        check_rejected(() -> step!(st, species, CAP), message, st, species)
    end
end

@testset "Restart" begin
    cell(change, path...) = put(change, :thermal_report, :cells, 2, path...)
    ion(change, path...) = cell(change, :ions, 1, path...)
    report(change, path...) = put(change, :thermal_report, path...)
    edge(change, path...) = report(change, :edges, 1, path...)
    check_restart(() -> start(:nearest), (st, species) -> step!(st, species, CAP))
    check_damage(
        started(:nearest),
        "requires collisional schema 2" => put(1, :schema),
        "configuration must match" => put(raise, :electron_ion, :electron_mass),
        "invalid field inventory" => put((;), :thermal_report),
        "does not match its completed source clock" => report(raise, :step),
        "receipt cell count differs" => report(rows -> rows[1:3], :cells),
        "invalid endpoint values" => cell(raise, :density),
        "violate reservoir identities" => ion(raise, :before, :kinetic),
        "statistics have invalid scalar types or signs" => ion(-, :before, :weight),
        "materialization has invalid scalar types" => ion(-, :materialized, :kinetic_bound),
        "scale differs from canonical" => ion(raise, :materialized, :scale),
        "frame energy is inconsistent" => ion(raise, :materialized, :frame_energy),
        "exceeds actual endpoint rounding bounds" => ion(raise, :materialized, :kinetic_bound),
        "physical coefficient/target map" => cell(raise, :electron_target),
        "energy or charge identity is inconsistent" => cell(raise, :charge_defect),
        "entropy receipt is inconsistent" => cell(:unchanged, :entropy),
    )
    unadvanced = "cannot carry a report"
    check_damage(start(:nearest), unadvanced => put((; cells = NamedTuple[]), :thermal_report))

    check_restart(() -> start(:linear), (st, species) -> step!(st, species, CAP))
    st, species = started(:linear)
    receipt = electron_ion_exchange_diagnostics(st, species)
    check_damage(
        (st, species),
        "configuration must match" => put(raise, :electron_ion, :log_bits),
        "policy, shape or source clock" => report(raise, :step),
        "invalid array/scalar types or signs" => report(-, :energy_bound),
        "differs from actual shape incidence" => report(n -> 2n, :density),
        "initial frame order is invalid" => report(raise, :initial_frames, 1, :frame),
        "omits or adds active edges" => report(rows -> rows[2:end], :edges),
        "edge order, coefficients or numeric leaves" => edge(raise, :node),
        "frame chain is broken" => edge(first(receipt.edges).after, :before),
        "differs from its conservative pair target" => edge(raise, :target),
        "does not pay actual heat at its causal node" => edge(nextfloat, :pressure_after),
        "edge energy identity is inconsistent" => edge(raise, :energy_bound),
        "actual edge entropy is inconsistent" => edge(:unchanged, :entropy),
        "budget does not telescope" => report(raise, :energy_bound),
    )
    check_damage(start(:linear), unadvanced => put(receipt, :thermal_report))
    check_damage(started(:short), "requires collisional schema 3" => put(2, :schema))

    check_restart(() -> start(:friction_linear), (st, species) -> step!(st, species, CAP))
    check_damage(
        started(:friction_linear),
        "configuration must match" => put(raise, :electron_ion, :resistivity),
        "edge order, coefficients or numeric leaves" => edge(b -> b .+ 1, :beta),
    )
end

@testset "Refused requests" begin
    request(; options...) =
        ElectronIonThermalExchange(; electron_mass = ELECTRON_MASS, coulomb_log = 1, options...)
    bound(name = :nearest; closure = CASES[name][2], options...) =
        () -> build(name; closure, electron_ion = request(; options...))
    limited = FluxLimitedConductingElectrons(; kappa = 0.1, electron_mass = 0.1)
    # The limited conduction must use the mass that the exchange uses.
    same = FluxLimitedConductingElectrons(; kappa = 0.1, electron_mass = ELECTRON_MASS)
    st, species = start(:nearest; closure = same)
    report = electron_conduction_diagnostics(st, species)
    @test report == electron_conduction_diagnostics(st.inner, species)
    check_inputs(
        "electron_mass must be finite and positive" => () -> request(; electron_mass = 0),
        "electron_mass must be finite and positive" =>
            () -> ElectronIonThermalExchange(; coulomb_log = 1),
        "electron_mass has no effect" => () -> request(; coulomb_log = :resistivity),
        "must be a real scalar or vector" => () -> request(; coulomb_log = :other),
        "requires a positive η" => () -> build(:linear; electron_ion = FRICTION),
        "must be finite and nonnegative" => () -> request(; coulomb_log = -1),
        "must be finite and nonnegative" => () -> request(; coulomb_log = [1, NaN]),
        "must be a real scalar or vector" => () -> request(; coulomb_log = [1 2]),
        "log_bits must be a positive" => () -> request(; log_bits = 0),
        "log_bits must be a positive" => () -> request(; log_bits = true),
        "between precision(T)+16 and 4096" => bound(; log_bits = 60),
        "one value per ion species" => bound(; coulomb_log = [1, 2]),
        "requires stored scalar pressure" => bound(; closure = IsothermalElectrons(1)),
        "requires grid gamma = T(5/3)" => bound(; closure = EvolvingElectrons(1.5)),
        "require the same electron mass" => bound(; closure = limited),
        "electron_mass must be finite and positive" => bound(:short; electron_mass = 1e-60),
        "must survive grid conversion" => bound(:short; coulomb_log = 1e-60),
    )
end
