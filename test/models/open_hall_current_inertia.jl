# Electron inertia and resistivity on the axis of the open Hall model, with cubic ions.
include("support/open_hall.jl")

const TE, STEP, RTOL = 1 / 2, 1 / 8, 4.5e-9
# A penalty pulls the magnetic field at both faces to these values.
const PENALTY = (targets = ((1 / 2, 1.0), (1 / 4, 3 / 4)), sat_speeds = (1 / 8, 1 / 4))
const CASES = (
    both = (; de2 = 1 / 16, η = 1 / 4, PENALTY...),
    inertia = (; de2 = 1 / 16, η = 0.0, PENALTY...),
    friction = (; de2 = 0.0, η = 1 / 4, PENALTY...),
    two_species = (de2 = 1 / 16, η = 1 / 4, partner = true),
)

# The equation of the electrons holds inside, and both faces keep the ideal field.
interior(nodes) = Diagonal([1 < i < nodes for i = 1:nodes])

# Both faces keep the ideal field E = -u x B. Inside, the friction of the electrons adds its own
# field, and their inertia adds de2*dJ/dt. With J = (0, -Bz', By') and dB/dt = -curl(E) this
# gives (1 - de2*P*D^2) E = E0 + P*friction, where P drops the faces.
respond(D, de2, source) = (I - de2 * interior(size(D, 1)) * D^2) \ source

# The cells have the sizes 1/2 and 4 and the volume 2, and both x faces cut theirs in half.
const DX, VOLUME = derivative(7, 1 / 2), [1, 2, 2, 2, 2, 2, 1]
inner(a, b) = sum(VOLUME .* a .* b)
outward(a) = 4 * (a[7] - a[1])

function ions(q, m, phase, speed)
    ps, k = ParticleSet{2,Float64}(13; q, m), 1:13
    ps.x[1] .= [mod.(0:11, 6) .+ 1 / 2; 3.1] ./ 2
    ps.x[2] .= 4 .* mod.(0.3 .* k, 1)
    foreach((v, c) -> v .= speed .* sin.(c .* k .+ phase) ./ 2, ps.v, 1:3)
    ps.weight .= (3 .+ cos.(k)) ./ 4
    return ps
end

function model(; de2 = 1 / 16, η = 1 / 4, speed = 1, partner = false, phase = 4, options...)
    species = [ions(2, 4, 1, speed)]
    partner && push!(species, assign_global_particle_ids!(ions(3, 5, phase, speed); species = 1))
    wave(k) = reshape(cos.(k), 7, 1)
    defaults = (
        rng = Xoshiro(4),
        shape = PCS(),
        B = (zeros(7, 1), 1 / 2 .+ wave(2:8) ./ 8, 1 .+ wave(1:7) ./ 4),
        field_rtol = RTOL,
        max_levels = 3,
        max_births = 0,
        max_particles = 26,
        max_draws = 0,
    )
    op = MixedShockOperators((7, 1), (3.0, 4.0))
    physics = HybridModel(IsothermalElectrons(TE); de2, η)
    sources, options = [(CLOSED, CLOSED) for _ in species], (; defaults..., options...)
    return OpenHallHybrid(op, physics, species, sources; options...), species
end
ready(; options...) = ((st, species) = model(; options...); init!(st, species); (st, species))
advance!(st, species) = foreach(h -> step!(st, species, h), (STEP, STEP / 2))

# The cubic B-spline. The node behind an end counts for the end node.
spline(t) = t < 1 ? (4 - 6 * t^2 + 3 * t^3) / 6 : t < 2 ? (2 - t)^3 / 6 : 0.0
function shape(x)
    nodes = [spline(abs(2x - i)) for i = -1:7]
    return [nodes[1] + nodes[2]; nodes[3:7]; nodes[8] + nodes[9]]
end

# The charge density n and the mean velocity u of all ions, and of each species.
function moments(species)
    parts = map(species) do ps
        density, flow = zeros(7), [zeros(7) for _ = 1:3]
        for p in eachindex(ps.weight)
            cloud = ps.q * ps.weight[p] .* shape(ps.x[1][p]) ./ VOLUME
            density .+= cloud
            foreach((a, v) -> a .+= cloud .* v[p], flow, ps.v)
        end
        return (; ps.q, n = density, u = map(a -> a ./ density, flow))
    end
    n = sum(s -> s.n, parts)
    return (; n, u = [sum(s -> s.n .* s.u[c], parts) ./ n for c = 1:3], parts)
end

# The electrons move with u - J/n. They pull on each species with the force κ*q^2 per ion and
# relative velocity, and κ gives ions that move together the resistivity η. Return this force per
# charge for each species, and the electric field that balances its reaction on the electrons.
function friction(η, (; n, u, parts), J)
    κ = η .* (1 .< (1:7) .< 7) .* n .^ 2 ./ sum(s -> s.q .* s.n, parts)
    pulls = [[κ .* s.q .* (s.u[c] .- u[c] .+ J[c] ./ n) for c = 1:3] for s in parts]
    return pulls, [sum(s.n .* pull[c] for (s, pull) in zip(parts, pulls)) ./ n for c = 1:3]
end

# The penalty adds these rates to By and Bz at both faces, in half a cell of the size 1/2.
function penalty(case, B)
    (; targets, sat_speeds) = (; targets = ((0, 0), (0, 0)), sat_speeds = (0, 0), case...)
    pull(side, c, b) = -sat_speeds[side] * (b - targets[side][c]) / (1 / 4)
    return map(c -> [pull(1, c, B[c][1]); zeros(5); pull(2, c, B[c][7])], (1, 2))
end

# The electric field, the current and the field that pushes each species. The friction on the
# electrons acts on the ions with the opposite sign. The current of the penalty needs a field too.
function ohm(case, ions, (By, Bz))
    (; de2, η), (Py, Pz) = case, penalty(case, (By, Bz))
    (; n, u), J = ions, [zeros(7), -DX * Bz, DX * By]
    pulls, resistive = friction(η, ions, J)
    inside = de2 * interior(7) * DX
    Ex = (u[3] .- J[3] ./ n) .* By .- (u[2] .- J[2] ./ n) .* Bz .- TE .* (DX * n) ./ n
    Ey = respond(DX, de2, u[1] .* Bz .+ resistive[2] .- inside * Pz)
    Ez = respond(DX, de2, resistive[3] .- u[1] .* By .+ inside * Py)
    E = [Ex .+ resistive[1], Ey, Ez]
    return E, J, [E .- pull for pull in pulls]
end

function check_fields(st, species, case)
    f, ions = st.fields, moments(species)
    E, J, _ = ohm(case, ions, vec.(f.B[2:3]))
    @test near(f.n, ions.n) && near(f.ui, ions.u) && near(f.E, E) && near(f.J, J)
    return ions
end

# The rate of By and Bz and of eight integrals: the energy (B^2 + de2*J^2)/2 of the field without
# the penalty, the work J*E on the plasma with the ideal field and friction, the energy that leaves
# through the faces, the parts of it at both ends that belong to the inertia, the heat of the
# electrons, which is friction times relative velocity, the rest of the lost field energy, which
# the ions get, and the energy that the penalty adds.
function field_rate(case, ions, (By, Bz, _))
    (; de2, η), (; n, u, parts) = case, ions
    (_, Ey, Ez), (_, J...), _ = ohm(case, ions, (By, Bz))
    B, free, pull = (By, Bz), (DX * Ez, -DX * Ey), penalty(case, (By, Bz))
    rate = map(+, free, pull)
    change = (-DX * rate[2], DX * rate[1])
    ends = [-de2 * VOLUME[i] * sum(k -> J[k][i] * change[k][i], 1:2) for i in (1, 7)]
    pulls, resistive = friction(η, ions, [zeros(7), J...])
    lost, slip = sum(map(inner, J, resistive[2:3])), [zeros(7), J[1] ./ n, J[2] ./ n]
    heat = sum(zip(parts, pulls)) do (s, pull)
        sum(c -> inner(s.n .* pull[c], s.u[c] .- u[c] .+ slip[c]), 1:3)
    end
    energy = sum(map(inner, B, free)) + de2 * sum(map(inner, J, change))
    work = inner(J[1], u[1] .* Bz) - inner(J[2], u[1] .* By) + lost
    flow = outward(Ey .* Bz .- Ez .* By) + sum(ends)
    return [rate..., [energy, work, flow, ends..., heat, lost - heat, sum(map(inner, B, pull))]]
end

# The energy of the current, of the field with its current, and of the whole plasma.
current_energy(de2, B) = de2 / 2 * sum(b -> inner(DX * vec(b), DX * vec(b)), B[2:3])
field_energy(de2, B) = sum(b -> inner(vec(b), vec(b)), B) / 2 + current_energy(de2, B)
function energy(de2, species, f)
    ions = sum(ps -> ps.m / 2 * sum(v -> sum(ps.weight .* v .^ 2), ps.v), species)
    return ions + field_energy(de2, f.B) + TE * inner(vec(f.n), log.(vec(f.n)))
end

@testset "The field, the push and the energy follow Ohm's law: $name" for name in keys(CASES)
    (; de2, η) = case = CASES[name]
    st, species = ready(; case...)
    totals = zeros(8)
    # The penalty is the fastest process, so its steps need twice as many segments.
    more = Int(haskey(case, :targets))
    for (h, level) in ((STEP, 1 + more), (STEP / 2, more))
        old, f0 = deepcopy(species), deepcopy(st.fields)
        ions = check_fields(st, species, case)
        advance(y, h) = rk4(y -> field_rate(case, ions, y), y, h)
        field(y) = y[1:2]
        runs = map(0:level) do k
            segments(advance, field, [vec.(f0.B[2:3])..., zeros(8)], h, k, RTOL)
        end
        @test [run.failed for run in runs] == [ones(level); 0]
        step!(st, species, h)
        r, f = st.last_report, st.fields
        (By, Bz, works), (gap, limit) = last(runs).fine, last(runs).worst
        @test (r.level, r.exits) == (level, 0) && near(f.B, (zeros(7), By, Bz))
        @test isapprox(r.error, gap; rtol = 1e-5) && isapprox(r.tolerance, limit; rtol = 1e-12)
        # A segment takes 11 rates and 12 projections. Each rejected level adds 8 of both.
        @test r.rhs_evaluations == r.rate_projections == 11 * 2^level + 8 * level
        @test r.field_projections == 12 * 2^level + 8 * level

        # The kick uses the new magnetic field with the old density and velocity.
        pushes = last(ohm(case, ions, (By, Bz)))
        for (ps, was, push) in zip(species, old, pushes), p in eachindex(ps.weight)
            s = shape(was.x[1][p])
            e, b = Tuple(sum(s .* a) for a in push), (0.0, sum(s .* By), sum(s .* Bz))
            v = boris(getindex.(was.v, p), e, b, h * ps.q / ps.m)
            place = (was.x[1][p] + h * v[1], mod(was.x[2][p] + h * v[2], 4))
            @test near(getindex.(ps.v, p), v) && near(getindex.(ps.x, p), place)
        end
        check_fields(st, species, case)

        # The field energy includes the current, and friction takes heat out of the plasma.
        ledger, before, after = r.field, energy(de2, old, f0), energy(de2, species, f)
        @test near([ledger.raw_power, ledger.current_work, ledger.outward_poynting], works[1:3])
        gain = field_energy(de2, f.B) - field_energy(de2, f0.B)
        @test near((ledger.delta_magnetic, ledger.sat_work), (gain, works[8]))
        @test near((ledger.rk_defect, ledger.assembly_work), (gain - works[1] - works[8], 0))
        @test near(r.energy_before, (before, before)) && near(r.energy_after, (after, after))
        enthalpy(f) = outward(f.ui[1] .* TE .* f.n .* (1 .+ log.(f.n)))
        losses = works[3] + works[6] + h / 2 * (enthalpy(f0) + enthalpy(f))
        @test near(r.energy_residual, fill(after - before + losses, 2))

        d = open_hall_diagnostics(st)
        totals += works
        if de2 > 0
            part = d.electron_inertia
            now, then = current_energy(de2, f.B), current_energy(de2, f0.B)
            @test part.coefficient == de2 && near(part.current_energy, now)
            @test near(part.last.current_energy_change, now - then)
            @test near(part.last.outward_boundary, works[4:5])
            @test near(part.last.electromagnetic_poynting, works[3] - works[4] - works[5])
            @test 0 <= part.last.equation_residual <= 1e-14
        end
        if η > 0
            part = d.ohmic
            @test part.resistivity == η && near(part.last.joule_heat_outward, works[6])
            @test near(part.last.magnetic_joule_work, -works[6] - works[7])
            @test near(part.last.ideal_current_work, works[2] - works[6] - works[7])
            @test 0 <= part.last.equation_residual <= 1e-14
            @test near(part.cumulative_joule_heat_outward, totals[6])
            @test near(part.cumulative_ideal_current_work, totals[2] - totals[6] - totals[7])
            if length(species) > 1
                @test near(part.last.ion_friction_work, works[7])
                @test near(part.cumulative_ion_friction_work, totals[7])
            end
        end
        inertial = :axial_current_inertia_numerical_reservoir
        @test d.scope == (η > 0 ? :axial_isothermal_ohmic_reservoir : inertial)
    end
end

@testset "The electric field solves the dense equation on each grid" begin
    rng, laws = Xoshiro(6), ((1 / 3, 2 / 7), (1 / 3, 0.0), (0.0, 2 / 7))
    for T in (Float32, Float64), nodes in (3, 4, 5, 8), (de2, η) in laws
        op = MixedShockOperators((nodes, 1), (T(nodes - 1) / 2, T(1)))
        physics = HybridModel(IsothermalElectrons(T(0)); de2, η)
        inertia = H._open_hall_make_inertia(op, physics)
        ideal, J, push = triple(_ -> triple(_ -> randn(rng, T, nodes, 1)))
        # The penalty changes By and Bz at both faces, and the electrons resist its current.
        ends = reshape([i in (1, nodes) for i = 1:nodes], nodes, 1)
        sat = triple(c -> (c > 1) .* ends .* randn(rng, T, nodes, 1) ./ 2)
        # The last argument is the friction field of several species. Each entry of the list before
        # has the friction of its ions beyond η*J, and gets the field that pushes them.
        E, extra, drag = map(copy, ideal), map(copy, push), triple(_ -> randn(rng, T, nodes, 1))
        H._open_hall_inertia_filter!(E, inertia, op, J, sat, (push,), drag)
        D, P = derivative(nodes, 1 / 2), interior(nodes)
        for (c, change) in ((2, -D * sat[3]), (3, D * sat[2]))
            field = respond(D, de2, ideal[c] + P * (η * J[c] + drag[c] + de2 * change))
            @test maximum(abs, E[c] - field) <= 16 * eps(T)
            @test maximum(abs, P * (push[c] - field + η * J[c] + extra[c])) <= 16 * eps(T)
        end
        # Without a current along x this part of the field gets no inertia.
        @test maximum(abs, E[1] - ideal[1] - P * drag[1]) <= 16 * eps(T)
        @test maximum(abs, P * (push[1] - E[1] + extra[1])) <= 16 * eps(T)
        # The bound of the decay rates is sharp on grids with an odd number of nodes.
        fastest = maximum(real, eigvals(-D * respond(D, de2, η * P * D)))
        bound = Float64(inertia.diffusion_bound)
        @test (isodd(nodes) ? 1 : 3 / 4) * bound - 1e-6 <= fastest <= bound + 1e-6
    end
end

@testset "Restarts continue exactly, and damaged files are refused" begin
    opening(change, path...) = damage(change, :inertia_witness, path...)
    warmer =
        in_order(damage(up, :last_report, :energy_before), damage(up, :last_report, :energy_after))
    check_restart(
        () -> ready(; CASES.both...),
        advance!;
        refused = [
            "inconsistent reservoir heat" => opening(-, :work, :joule),
            "inconsistent reservoir heat" => opening(up, :work, :joule),
            "exact scalar must be finite" => opening(infinite, :cumulative_joule),
            "inertia data crosses a finite" => opening(_ -> NaN, :opening_velocity, 1, 4),
            "is outside its domain" => opening(zero, :opening_density, 1),
            "is outside its domain" => opening(up, :opening_magnetic, 1, 4),
            "invalid equation residual" => opening(x -> -1 - x, :work, :equation_residual),
            "accepted field discrepancy gate" => opening(_ -> 64.0, :opening_velocity, 1, 4),
            "differs from accepted replay" => opening(x -> x + 1e-9, :opening_velocity, 1, 4),
            "differs from accepted replay" => opening(up, :work, :equation_residual),
            "endpoint energy differs from its report" => warmer,
            "checkpoint E differs from completed" => damage(up, :fields, :E, 1, 3),
        ],
    )

    check_restart(
        () -> ready(; CASES.two_species...),
        advance!;
        refused = [
            "resistivity requires its latest opening" =>
                state -> (; state..., inertia_witness = nothing),
            "inertia data crosses a finite" => opening(_ -> NaN, :opening_friction, 4, 4),
            "must vanish at both faces" => opening(up, :opening_friction, 1, 1),
            "permits negative heating" => opening(_ -> -1.0, :opening_friction, 4, 4),
            "differs from accepted replay" => opening(x -> x + 1e-9, :opening_friction, 2, 4),
            "differs from accepted replay" => opening(up, :work, :ion),
        ],
    )

    # Without any motion and current the field keeps its value without an error.
    for field in (0, 1)
        B = map(b -> fill(field * b, 7, 1), (0.0, 1 / 2, 1.0))
        still, ions = ready(; speed = 0, B)
        step!(still, ions, STEP)
        @test still.fields.B == B && still.last_report.error == 0
        @test H._validate_checkpoint_state(H._checkpoint_state(still, ions), still) === nothing
    end

    st, species = ready()
    step!(st, species, STEP)
    state, witness = H._checkpoint_state(st, species), H._open_hall_inertia_witness(st)
    (seed, _), (plain, _) = ready(), ready(; CASES.inertia...)
    later = edit(up, witness, :cumulative_joule)
    pair, both = ready(; CASES.two_species...)
    step!(pair, both, STEP)
    ahead = edit(up, H._open_hall_inertia_witness(pair), :cumulative_ion)
    shared = edit(_ -> st.fields.n, witness, :opening_density)
    check, whole = H._open_hall_validate_inertia_witness, edit(_ -> 0, st.last_report, :level)
    replay(h) = H._open_hall_replay_inertia(st, witness, st.fields, h, whole)
    load(st) = H._validate_checkpoint_state(state, st)
    check_inputs(
        "fixed configuration must match" => () -> load(first(ready(; η = 1 / 8))),
        "fixed configuration must match" => () -> load(first(ready(; de2 = 1 / 8))),
        "family, schema or phase" => () -> load(plain),
        "requires an accepted inertial step" => () -> check(seed, witness, 0),
        "resistivity requires its latest opening" => () -> check(seed, nothing, 1),
        "current inertia requires its latest opening" => () -> check(plain, nothing, 1),
        "inconsistent reservoir heat" => () -> check(st, later, 1),
        "inconsistent ion work" => () -> check(pair, ahead, 1),
        "storage roles must be independent" => () -> check(st, shared, 1),
        # The decay rate 4/5 allows steps up to 5/2. That step fails its error check instead.
        "violates the axial resistive bound" => () -> replay(nextfloat(5 / 2)),
        "accepted field discrepancy gate" => () -> replay(5 / 2),
    )
end

@testset "Steps beyond the decay time, other electrons and broken storage are refused" begin
    st, species = ready(; CASES.friction..., max_levels = 0)
    # The decay rate 1 allows steps up to 2. That step fails its error check instead.
    check_rejected(() -> step!(st, species, nextfloat(2.0)), "ohmic_rate_bound", st, species)
    check_rejected(() -> step!(st, species, 2.0), "segment = 1, error", st, species)

    # A species keeps up to twice its velocity relative to the others, and no longer step is taken.
    st, species = ready(; CASES.two_species..., max_levels = 0)
    (; n, parts) = moments(species)
    crowd = n .^ 2 ./ sum(s -> s.q .* s.n, parts)
    limit = 2 / (1 / 4 * maximum(crowd) * maximum(ps -> ps.q^2 / ps.m, species))
    check_rejected(() -> step!(st, species, limit * (1 + 1e-9)), "friction limit", st, species)
    check_rejected(() -> step!(st, species, limit * (1 - 1e-9)), "segment = 1", st, species)
    # Species that move together have only rounding errors as friction, and no negative heat.
    G = H._open_hall_friction(first(ready(; partner = true, phase = 1))).accepted
    @test any(!iszero, G.field[1])
    @test all(I -> Q(G.heat[I]) / 4 >= sum(a -> Q(a[I])^2, G.field), eachindex(G.heat))

    st, species = ready()
    inertia, f, unit = st.work.inertia, st.fields, ones(7, 1)
    copies(a) = triple(_ -> copy(a))
    bump, none, high, large = zero(unit), zero(unit), 1e300 .* unit, floatmax() .* unit
    bump[4] = 1
    function filter!(E, J, options...)
        sat = copies(none)
        return () -> H._open_hall_inertia_filter!(E, inertia, st.op, J, sat, options...)
    end
    function rate(B, u; st = st, n = f.n)
        return () -> H._open_hall_inertial_raw_rate!(st, st.work.inertia, B, n, u)
    end
    tiny() = copies(1e-160 .* unit)
    strict = first(model(; projection_rtol = 1e-300))
    preserved(B) = () -> H._open_hall_require_inertial_projection(st, B, f.B)
    work = (outward = (Q(0), Q(0)), equation_residual = Q(0))
    heated = merge(work, (; joule = Q(0)))
    stages = ((; inertia = work), (; inertia = heated), (; inertia = work), (; inertia = work))
    # Only the constructor with positional arguments builds such a model.
    function evolving(η, de2)
        physics = HybridModel(EvolvingElectrons(3 / 2), η, 0.0, 1e-6, de2)
        return () -> H._open_hall_physics(physics, Float64)
    end
    wide = MixedShockOperators((7, 2), (6.0, 1.0))
    check_inputs(
        "electric field exceeds grid range" => filter!(copies(large), copies(large)),
        # The friction between species along x, where the other components stay zero.
        "electric field exceeds grid range" =>
            filter!((copy(large), copies(none)[2:3]...), copies(none), (), (large, none, none)),
        "ion force exceeds grid range" => filter!(copies(high), copies(none), (copies(-large),)),
        "ion force exceeds grid range" =>
            filter!(copies(high), copies(none), (copies(Inf .* unit),)),
        "friction of the ion species exceeds" => () -> ready(; partner = true, speed = 1e160),
        "inertial_longitudinal_field" => rate(copies(unit), f.ui),
        "Ohm field underflows as a whole" => rate((zero(unit), tiny()[2:3]...), tiny(); n = unit),
        "inertial_ohm_equation" => rate(f.B, f.ui; st = strict),
        "failed its represented interior equation" => () -> init!(strict),
        "inertial_projection" => preserved((bump, f.B[2:3]...)),
        "inertial_projection" => preserved((zero(unit), f.B[3], f.B[3])),
        "share the same work policy" => () -> H._open_hall_inertia_add(work, heated),
        "requires matching stage work" =>
            () -> H._open_hall_inertia_quadrature(stages, (1, 1, 1, 1)),
        "current inertia requires grid-precision isothermal" => evolving(0.0, 1.0),
        "Ohmic induction requires grid-precision isothermal" => evolving(1.0, 0.0),
        "needs singleton transverse axes" => () -> H._open_hall_make_inertia(wide, st.model),
        "identically zero longitudinal B" => () -> ready(; B = copies(bump)),
        "differ from the axial geometry" => () -> (pop!(inertia.rhs); step!(st, species, STEP)),
    )
end

@testset "The isothermal enthalpy gradient changes the axial kick" begin
    direct, _ = ready(; CASES.both...)
    st, _ = ready(; CASES.both..., pressure_force = :enthalpy_gradient)
    n = vec(st.fields.n)
    expected = TE .* ((DX * n) ./ n - DX * log.(n))
    @test maximum(abs, expected) > 1e-3
    @test near(vec(st.fields.E[1] - direct.fields.E[1]), expected)
    @test st.fields.E[2:3] == direct.fields.E[2:3]
    step!(st, STEP)
    step!(direct, STEP)
    # The difference is longitudinal, so the axial field step has zero response.
    @test st.fields.B == direct.fields.B
    @test st.fields.n != direct.fields.n
end
