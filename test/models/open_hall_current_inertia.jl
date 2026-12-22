# Electron inertia and resistivity on the axis of the open Hall model, with cubic ions.
include("support/open_hall.jl")

const TE, STEP, RTOL = 1 / 2, 1 / 8, 4.5e-9
const CASES = (
    both = (de2 = 1 / 16, η = 1 / 4),
    inertia = (de2 = 1 / 16, η = 0.0),
    friction = (de2 = 0.0, η = 1 / 4),
)

# The equation of the electrons holds inside, and both faces keep the ideal field.
interior(nodes) = Diagonal([1 < i < nodes for i = 1:nodes])

# Both faces keep the ideal field E = -u x B. Inside, resistivity adds η*J, and the inertia of
# the electrons adds de2*dJ/dt. With J = (0, -Bz', By') and dB/dt = -curl(E) this gives
# Ey = R*Bz and Ez = -R*By with R = (1 - de2*P*D^2) \ (u - η*P*D), where P drops the faces.
function response(D, de2, η, u)
    P = interior(length(u))
    return (I - de2 * P * D^2) \ (Diagonal(u) - η * P * D)
end

# The cells have the sizes 1/2 and 4 and the volume 2, and both x faces cut theirs in half.
const DX, VOLUME = derivative(7, 1 / 2), [1, 2, 2, 2, 2, 2, 1]
inner(a, b) = sum(VOLUME .* a .* b)
outward(a) = 4 * (a[7] - a[1])

function model(; de2 = 1 / 16, η = 1 / 4, speed = 1, options...)
    ps, k = ParticleSet{2,Float64}(13; q = 2, m = 4), 1:13
    ps.x[1] .= [mod.(0:11, 6) .+ 1 / 2; 3.1] ./ 2
    ps.x[2] .= 4 .* mod.(0.3 .* k, 1)
    foreach((v, c) -> v .= speed .* sin.(c .* k .+ 1) ./ 2, ps.v, 1:3)
    ps.weight .= (3 .+ cos.(k)) ./ 4
    wave(k) = reshape(cos.(k), 7, 1)
    defaults = (
        rng = Xoshiro(4),
        shape = PCS(),
        B = (zeros(7, 1), 1 / 2 .+ wave(2:8) ./ 8, 1 .+ wave(1:7) ./ 4),
        field_rtol = RTOL,
        max_levels = 3,
        max_births = 0,
        max_particles = 13,
        max_draws = 0,
    )
    op = MixedShockOperators((7, 1), (3.0, 4.0))
    physics = HybridModel(IsothermalElectrons(TE); de2, η)
    sources, options = [(CLOSED, CLOSED)], (; defaults..., options...)
    return OpenHallHybrid(op, physics, [ps], sources; options...), [ps]
end
ready(; options...) = ((st, species) = model(; options...); init!(st, species); (st, species))
advance!(st, species) = foreach(h -> step!(st, species, h), (STEP, STEP / 2))

# The cubic B-spline. The node behind an end counts for the end node.
spline(t) = t < 1 ? (4 - 6 * t^2 + 3 * t^3) / 6 : t < 2 ? (2 - t)^3 / 6 : 0.0
function shape(x)
    nodes = [spline(abs(2x - i)) for i = -1:7]
    return [nodes[1] + nodes[2]; nodes[3:7]; nodes[8] + nodes[9]]
end

function moments(ps)
    n, flow = zeros(7), [zeros(7) for _ = 1:3]
    for p in eachindex(ps.weight)
        density = ps.q * ps.weight[p] .* shape(ps.x[1][p]) ./ VOLUME
        n .+= density
        foreach((a, v) -> a .+= density .* v[p], flow, ps.v)
    end
    return n, map(a -> a ./ n, flow)
end

# The electric field, the current and the field that pushes the ions. Friction between ions
# and electrons is no force on the plasma, so the push leaves out η*J.
function ohm((; de2, η), n, u, (By, Bz))
    Jy, Jz, R, inside = -DX * Bz, DX * By, response(DX, de2, η, u[1]), η .* (1 .< (1:7) .< 7)
    Ex = (u[3] .- Jz ./ n) .* By .- (u[2] .- Jy ./ n) .* Bz .- TE .* (DX * n) ./ n
    E = [Ex, R * Bz, -R * By]
    return E, [zeros(7), Jy, Jz], [Ex, E[2] .- inside .* Jy, E[3] .- inside .* Jz]
end

function check_fields(st, ps, case)
    f, (n, u) = st.fields, moments(ps)
    E, J, _ = ohm(case, n, u, vec.(f.B[2:3]))
    @test near(f.n, n) && near(f.ui, u) && near(f.E, E) && near(f.J, J)
    return n, u
end

# The rate of By and Bz and of six integrals: the energy (B^2 + de2*J^2)/2 of the field, the
# work J*E on the plasma with the ideal field and friction, the energy that leaves through the
# faces, the parts of it at both ends that belong to the inertia, and the heat η*J^2.
function field_rate((; de2, η), u, (By, Bz, _))
    R = response(DX, de2, η, u)
    Ey, Ez = R * Bz, -R * By
    B, rate, J = (By, Bz), (DX * Ez, -DX * Ey), (-DX * Bz, DX * By)
    change = (-DX * rate[2], DX * rate[1])
    ends = [-de2 * VOLUME[i] * sum(k -> J[k][i] * change[k][i], 1:2) for i in (1, 7)]
    heat = 2η * sum(j -> sum(abs2, j[2:6]), J)
    energy = sum(map(inner, B, rate)) + de2 * sum(map(inner, J, change))
    work = inner(J[1], u .* Bz) - inner(J[2], u .* By) + heat
    return [rate..., [energy, work, outward(Ey .* Bz .- Ez .* By) + sum(ends), ends..., heat]]
end

# The energy of the current, of the field with its current, and of the whole plasma.
current_energy(de2, B) = de2 / 2 * sum(b -> inner(DX * vec(b), DX * vec(b)), B[2:3])
field_energy(de2, B) = sum(b -> inner(vec(b), vec(b)), B) / 2 + current_energy(de2, B)
function energy(de2, ps, f)
    ions = ps.m / 2 * sum(v -> sum(ps.weight .* v .^ 2), ps.v)
    return ions + field_energy(de2, f.B) + TE * inner(vec(f.n), log.(vec(f.n)))
end

@testset "The field, the push and the energy follow Ohm's law: $name" for name in keys(CASES)
    (; de2, η) = case = CASES[name]
    st, species = ready(; case...)
    ps, totals = species[1], zeros(6)
    for (h, level) in ((STEP, 1), (STEP / 2, 0))
        old, f0 = deepcopy(ps), deepcopy(st.fields)
        n, u = check_fields(st, ps, case)
        advance(y, h) = rk4(y -> field_rate(case, u[1], y), y, h)
        field(y) = y[1:2]
        runs = map(0:level) do k
            segments(advance, field, [vec.(f0.B[2:3])..., zeros(6)], h, k, RTOL)
        end
        @test [run.failed for run in runs] == (level == 1 ? [1, 0] : [0])
        step!(st, species, h)
        r, f = st.last_report, st.fields
        (By, Bz, works), (gap, limit) = last(runs).fine, last(runs).worst
        @test (r.level, r.exits) == (level, 0) && near(f.B, (zeros(7), By, Bz))
        @test isapprox(r.error, gap; rtol = 1e-5) && isapprox(r.tolerance, limit; rtol = 1e-12)
        # A segment takes 11 rates and 12 projections, and only 8 after a rejected level.
        @test r.rhs_evaluations == r.rate_projections == (level == 1 ? 30 : 11)
        @test r.field_projections == (level == 1 ? 32 : 12)

        # The kick uses the new magnetic field with the old density and velocity.
        push = last(ohm(case, n, u, (By, Bz)))
        for p in eachindex(ps.weight)
            s = shape(old.x[1][p])
            e, b = Tuple(sum(s .* a) for a in push), (0.0, sum(s .* By), sum(s .* Bz))
            v = boris(getindex.(old.v, p), e, b, h * ps.q / ps.m)
            place = (old.x[1][p] + h * v[1], mod(old.x[2][p] + h * v[2], 4))
            @test near(getindex.(ps.v, p), v) && near(getindex.(ps.x, p), place)
        end
        check_fields(st, ps, case)

        # The field energy includes the current, and friction takes heat out of the plasma.
        ledger, before, after = r.field, energy(de2, old, f0), energy(de2, ps, f)
        @test near([ledger.raw_power, ledger.current_work, ledger.outward_poynting], works[1:3])
        @test near(ledger.delta_magnetic, field_energy(de2, f.B) - field_energy(de2, f0.B))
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
            @test part.last.magnetic_joule_work == -part.last.joule_heat_outward
            @test near(part.last.ideal_current_work, works[2] - works[6])
            @test 0 <= part.last.equation_residual <= 1e-14
            @test near(part.cumulative_joule_heat_outward, totals[6])
            @test near(part.cumulative_ideal_current_work, totals[2] - totals[6])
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
        inertia = H._open_hall_make_inertia(op, physics, (T(0), T(0)))
        ideal, J, push = triple(_ -> triple(_ -> randn(rng, T, nodes, 1)))
        E = map(copy, ideal)
        H._open_hall_inertia_filter!(E, inertia, op, J, push)
        D, P = derivative(nodes, 1 / 2), interior(nodes)
        for c = 2:3
            field = (I - de2 * P * D^2) \ (ideal[c] + η * P * J[c])
            @test maximum(abs, E[c] - field) <= 16 * eps(T)
            @test maximum(abs, P * (push[c] - field + η * J[c])) <= 16 * eps(T)
        end
        # The bound of the decay rates is sharp on grids with an odd number of nodes.
        fastest = maximum(real, eigvals(D * response(D, de2, η, zeros(nodes))))
        bound = Float64(inertia.diffusion_bound)
        @test (isodd(nodes) ? 1 : 3 / 4) * bound - 1e-6 <= fastest <= bound + 1e-6
    end
end

@testset "Restarts continue exactly, and damaged files are refused" begin
    opening(change, path...) = damage(change, :inertia_witness, path...)
    warmer =
        in_order(damage(up, :last_report, :energy_before), damage(up, :last_report, :energy_after))
    check_restart(
        ready,
        advance!;
        refused = [
            "inconsistent reservoir heat" => opening(-, :work, :joule),
            "inconsistent reservoir heat" => opening(up, :work, :joule),
            "exact scalar must be finite" => opening(infinite, :cumulative_joule),
            "inertia data crosses a finite" => opening(_ -> NaN, :opening_velocity, 1, 4),
            "is outside its domain" => opening(zero, :opening_density, 1),
            "is outside its domain" => opening(up, :opening_magnetic, 1, 4),
            "invalid equation residual" => opening(x -> -1 - x, :work, :equation_residual),
            "accepted field discrepancy gate" => opening(_ -> 4.0, :opening_velocity, 1, 4),
            "differs from accepted replay" => opening(x -> x + 1e-9, :opening_velocity, 1, 4),
            "differs from accepted replay" => opening(up, :work, :equation_residual),
            "endpoint energy differs from its report" => warmer,
            "checkpoint E differs from completed" => damage(up, :fields, :E, 1, 3),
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

    st, species = ready()
    inertia, f, unit = st.work.inertia, st.fields, ones(7, 1)
    copies(a) = triple(_ -> copy(a))
    bump, spike, large = zero(unit), zero(unit), floatmax() .* unit
    bump[4], spike[4] = 1, -floatmax()
    filter!(args...) = () -> H._open_hall_inertia_filter!(copies(large), inertia, st.op, args...)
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
        "electric field exceeds grid range" => filter!(copies(large)),
        "ion force exceeds grid range" => filter!(copies(spike), copies(bump)),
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
        "singleton transverse axes and zero magnetic SAT" => () -> model(; sat_speeds = (1.0, 0.0)),
        "singleton transverse axes and zero magnetic SAT" =>
            () -> H._open_hall_make_inertia(wide, st.model, (0.0, 0.0)),
        "identically zero longitudinal B" => () -> ready(; B = copies(bump)),
        "differ from the axial geometry" => () -> (pop!(inertia.rhs); step!(st, species, STEP)),
    )
end
