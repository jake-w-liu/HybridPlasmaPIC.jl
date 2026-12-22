# Electron inertia and resistivity on the axis of the open Hall model, with cubic ions.
using HybridPlasmaPIC, LinearAlgebra, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const TE, STEP, RTOL = 1 / 2, 1 / 4, 3e-9
const CASES = (
    both = (de2 = 1 / 4, η = 1 / 2),
    inertia = (de2 = 1 / 4, η = 0.0),
    friction = (de2 = 0.0, η = 1 / 2),
)

# The derivative on nodes with the spacing dx is centered inside and one-sided at both ends.
function derivative(nodes, dx)
    D = zeros(nodes, nodes)
    for i = 1:nodes
        low, high = max(1, i - 1), min(nodes, i + 1)
        D[i, low], D[i, high] = -1 / ((high - low) * dx), 1 / ((high - low) * dx)
    end
    return D
end
interior(nodes) = Diagonal([1 < i < nodes for i = 1:nodes])

# Both faces keep the ideal field E = -u x B. Inside, resistivity adds η*J, and the inertia of
# the electrons adds de2*dJ/dt. With J = (0, -Bz', By') and dB/dt = -curl(E) this gives
# Ey = R*Bz and Ez = -R*By with R = (1 - de2*P*D^2) \ (u - η*P*D), where P drops the faces.
function response(D, de2, η, u)
    P = interior(length(u))
    return (I - de2 * P * D^2) \ (Diagonal(u) - η * P * D)
end

const WIDTH, DX = [1 / 2; ones(5); 1 / 2], derivative(7, 1)
inner(a, b) = sum(WIDTH .* a .* b)
outward(a) = a[7] - a[1]

function model(; de2 = 1 / 4, η = 1 / 2, options...)
    ps, k = ParticleSet{2,Float64}(13; q = 2, m = 4), 1:13
    ps.x[1] .= [mod.(0:11, 6) .+ 1 / 2; 3.1]
    ps.x[2] .= mod.(0.3 .* k, 1)
    foreach((v, c) -> v .= sin.(c .* k .+ 1) ./ 2, ps.v, 1:3)
    ps.weight .= (3 .+ cos.(k)) ./ 8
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
    op = MixedShockOperators((7, 1), (6.0, 1.0))
    physics = HybridModel(IsothermalElectrons(TE); de2, η)
    sources = [(OpenHallReservoir(1.0, -1.0, 0.0), OpenHallReservoir(1.0, -1.0, 0.0))]
    return OpenHallHybrid(op, physics, [ps], sources; defaults..., options...), [ps]
end
ready(; options...) = ((st, species) = model(; options...); init!(st, species); (st, species))
advance!(st, species) = foreach(h -> step!(st, species, h), (STEP, STEP / 2))

near(a::Number, b::Number) = abs(a - b) <= 1e-12
near(a, b) = length(a) == length(b) && all(((x, y),) -> near(x, y), zip(a, b))

# The cubic B-spline. The node behind an end counts for the end node.
spline(t) = t < 1 ? (4 - 6 * t^2 + 3 * t^3) / 6 : t < 2 ? (2 - t)^3 / 6 : 0.0
function shape(x)
    nodes = [spline(abs(x - i)) for i = -1:7]
    return [nodes[1] + nodes[2]; nodes[3:7]; nodes[8] + nodes[9]]
end

function moments(ps)
    n, flow = zeros(7), [zeros(7) for _ = 1:3]
    for p in eachindex(ps.weight)
        density = ps.q * ps.weight[p] .* shape(ps.x[1][p]) ./ WIDTH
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
    ends = [-de2 / 2 * sum(k -> J[k][i] * change[k][i], 1:2) for i in (1, 7)]
    heat = η * sum(j -> sum(abs2, j[2:6]), J)
    energy = sum(map(inner, B, rate)) + de2 * sum(map(inner, J, change))
    work = inner(J[1], u .* Bz) - inner(J[2], u .* By) + heat
    return [rate..., [energy, work, outward(Ey .* Bz .- Ez .* By) + sum(ends), ends..., heat]]
end

function rk4(rate, y, h)
    a = rate(y)
    b = rate(y .+ h / 2 .* a)
    c = rate(y .+ h / 2 .* b)
    d = rate(y .+ h .* c)
    return y .+ h / 6 .* (a .+ 2 .* b .+ 2 .* c .+ d)
end

# Each segment takes two half steps. Return the state, and the largest difference from one
# whole step together with its limit.
function segments(rate, y, h, level)
    largest(y) = maximum(b -> maximum(abs, b), y[1:2])
    δ, worst = h / 2^level, (0.0, 0.0)
    for _ = 1:2^level
        fine = rk4(rate, rk4(rate, y, δ / 2), δ / 2)
        gap = largest(rk4(rate, y, δ) .- fine)
        worst = max(worst, (gap, RTOL * max(largest(y), largest(fine))))
        y = fine
    end
    return y, worst
end

cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

# The Boris rotation between two halves of the electric kick.
function boris(v, E, B, f)
    a, t = v .+ f / 2 .* E, f / 2 .* B
    return a .+ 2 / (1 + sum(abs2, t)) .* cross3(a .+ cross3(a, t), t) .+ f / 2 .* E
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
        trials = map(0:level) do k
            segments(y -> field_rate(case, u[1], y), [vec.(f0.B[2:3])..., zeros(6)], h, k)
        end
        step!(st, species, h)
        r, f, ((By, Bz, works), (gap, limit)) = st.last_report, st.fields, last(trials)
        @test [gap <= limit for (_, (gap, limit)) in trials] == [k == level for k = 0:level]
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
            place = (old.x[1][p] + h * v[1], mod(old.x[2][p] + h * v[2], 1))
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
        ideal, J, push = ntuple(_ -> ntuple(_ -> randn(rng, T, nodes, 1), 3), 3)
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
    function edit(@nospecialize(change), @nospecialize(x), @nospecialize(path...))
        isempty(path) && return change(x)
        name, rest = path[1], path[2:end]
        if x isa AbstractArray
            y = copy(x)
            y[name] = edit(change, x[name], rest...)
            return y
        end
        parts = Any[]
        for i = 1:nfields(x)
            push!(parts, getfield(x, i))
        end
        k = name isa Int ? name : Base.fieldindex(typeof(x), name)
        parts[k] = edit(change, parts[k], rest...)
        x isa Tuple && return Tuple(parts)
        return x isa NamedTuple ? NamedTuple{keys(x)}(Tuple(parts)) : typeof(x)(parts...)
    end
    damage(change, path...) = state -> edit(change, state, path...)
    opening(change, path...) = damage(change, :inertia_witness, path...)
    up(x) = x .+ 1
    function warmer(state)
        state = edit(up, state, :last_report, :energy_before)
        return edit(up, state, :last_report, :energy_after)
    end
    check_restart(
        ready,
        advance!;
        refused = [
            "inconsistent reservoir heat" => opening(-, :work, :joule),
            "inconsistent reservoir heat" => opening(up, :work, :joule),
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

    st, species = ready()
    step!(st, species, STEP)
    state, witness = H._checkpoint_state(st, species), H._open_hall_inertia_witness(st)
    (seed, _), (plain, _) = ready(), ready(; CASES.inertia...)
    later = edit(up, witness, :cumulative_joule)
    shared = edit(_ -> st.fields.n, witness, :opening_density)
    check, replay = H._open_hall_validate_inertia_witness, H._open_hall_replay_inertia
    load(st) = H._validate_checkpoint_state(state, st)
    check_inputs(
        "fixed configuration must match" => () -> load(first(ready(; η = 1 / 4))),
        "fixed configuration must match" => () -> load(first(ready(; de2 = 1 / 8))),
        "family, schema or phase" => () -> load(plain),
        "requires an accepted inertial step" => () -> check(seed, witness, 0),
        "resistivity requires its latest opening" => () -> check(seed, nothing, 1),
        "current inertia requires its latest opening" => () -> check(plain, nothing, 1),
        "inconsistent reservoir heat" => () -> check(st, later, 1),
        "storage roles must be independent" => () -> check(st, shared, 1),
        # The decay rate 2/5 allows steps up to 5.
        "violates the axial resistive bound" =>
            () -> replay(st, witness, st.fields, 6.0, edit(_ -> 0, st.last_report, :level)),
    )
end

@testset "Steps beyond the decay time, other electrons and broken storage are refused" begin
    st, species = ready(; CASES.friction..., max_levels = 0)
    # The decay rate 1/2 allows steps up to 4. That step fails its error check instead.
    check_rejected(() -> step!(st, species, nextfloat(4.0)), "ohmic_rate_bound", st, species)
    check_rejected(() -> step!(st, species, 4.0), "segment = 1, error", st, species)

    st, species = ready()
    inertia, f, unit = st.work.inertia, st.fields, ones(7, 1)
    triple(a) = (copy(a), copy(a), copy(a))
    bump, spike, large = zero(unit), zero(unit), floatmax() .* unit
    bump[4], spike[4] = 1, -floatmax()
    filter!(args...) = () -> H._open_hall_inertia_filter!(triple(large), inertia, st.op, args...)
    function rate(B, u; st = st, n = f.n)
        return () -> H._open_hall_inertial_raw_rate!(st, st.work.inertia, B, n, u)
    end
    tiny, strict = triple(1e-160 .* unit), first(model(; projection_rtol = 1e-300))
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
        "electric field exceeds grid range" => filter!(triple(large)),
        "ion force exceeds grid range" => filter!(triple(spike), triple(bump)),
        "inertial_longitudinal_field" => rate(triple(unit), f.ui),
        "Ohm field underflows as a whole" => rate((zero(unit), tiny[2:3]...), tiny; n = unit),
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
        "identically zero longitudinal B" => () -> ready(; B = triple(bump)),
        "differ from the axial geometry" => () -> (pop!(inertia.rhs); step!(st, species, STEP)),
    )
end
