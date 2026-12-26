# Analytic signed transfers, fresh-process checkpoint and archive replay, and macro step costs.
#   julia --startup-file=no --threads=1 --project=. benchmark/collisional_empic.jl [CASE...]
# source_restart.jl compares optional baselines prepared by shared_environment.jl.
using HybridPlasmaPIC, FFTW, Profile, Random, Serialization

Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)
include("source_restart.jl")

const CASES = (
    carried = (:carried, false),
    integer = (:integer, false),
    integer_halves = (:integer, true),
    dividing = (:dividing, false),
    dividing_halves = (:dividing, true),
    events = (:events, false),
    event_halves = (:events, true),
    full = (:full, false),
    full_halves = (:full, true),
)
# An odd grid has no Nyquist mode to exclude from the continuity check. Binary fractions
# make the initial nodal charge, current and step boundaries exactly representable.
const CELLS, DX, STEP, PER_CELL = 5, 0.5, 1 / 128, 512
const WEIGHT = 1 / (8PER_CELL)
seed(name) = 20261226 + findfirst(==(name), keys(CASES))

function beams()
    # Both beams contribute 3/8 charge per cell. Their axial currents cancel.
    rows = ((3, 1, PER_CELL, WEIGHT, 0.5), (1, 2, PER_CELL, 3WEIGHT, -0.5), (1, 9, 1, 0.25, 0.0))
    return map(collect(rows)) do (q, m, count, weight, speed)
        ps = ParticleSet{1,Float64}(count * CELLS; q, m)
        for p in eachindex(ps.weight)
            ps.x[1][p] = DX * (fld(p - 1, count) + 0.5)
        end
        fill!(ps.v[3], speed)
        fill!(ps.weight, weight)
        return ps
    end
end

function rates(duration)
    # Unit relative speed, reduced mass 2/3 and squared charge product 9. Choose the
    # logarithm so the first collision has variance log(2)/2 under either split.
    logΛ = log(2) / 2 * 8π * (2 / 3)^2 * DX / (9 * 3WEIGHT * PER_CELL * duration)
    coulomb_log = [0.0 logΛ 0.0; logΛ 0.0 0.0; 0.0 0.0 0.0]
    return (; coulomb_log, epsilon0 = 1.0, weight_to_number = 1.0, angle_law = :exact_mean)
end

function beam_schedule(kind)
    kind === :dividing && return (species_stride = [1, 2, 0],)
    kind in (:events, :full) || return (;)
    # The slow kick straddles the checkpoint. Its velocity midpoint is ahead of it.
    calendar = (species_dt = [STEP / 2, 5STEP / 2, 0], event_budget = 64)
    kind === :events && return calendar
    atol = (x = 1.0, v = 1.0, E = 1.0, B = 1.0, clock = 1e-12)
    control = (
        pair = :projected_euler_heun_v1,
        metric = :component_max_v1,
        domain = :cic_tsc_continuous_v1,
        atol = atol,
        rtol = map(zero, atol),
        h_min = STEP / 64,
        h_max = STEP / 2,
        max_trials = 64,
        max_force_evals = 10^7,
        max_deposits = 10^7,
        max_fft_calls = 10^5,
        max_report_cells = 10^7,
    )
    return (; calendar..., error_control = control)
end

function build(name; species = beams(), rng = Xoshiro(seed(name)), closing_only = false)
    kind, halves = CASES[name]
    grid = FourierGrid((CELLS,), (CELLS * DX,))
    inner = EMPIC(
        grid,
        species;
        c = 2.0,
        n_sub = 2,
        mobile = [true, true, false],
        background_charge = -1 / DX,
        beam_schedule(kind)...,
    )
    policy = kind === :full ? :full_time_endpoint : :integer_endpoint
    two = halves && !closing_only
    st = CollisionalEMPICStepper(
        inner,
        species;
        dt = STEP,
        rng,
        collision_velocity_policy = kind === :carried ? :carried_fast_half : policy,
        split = two ? :coulomb_field_coulomb : :field_then_coulomb,
        rates(two ? STEP / 2 : STEP)...,
    )
    return init!(st, species), species
end

diagnose(st, species) = electromagnetic_diagnostics(st, species)
function advance!(st, species)
    duration = st.collision_velocity_policy === :carried_fast_half ? STEP : 3STEP / 4
    return step!(st, species, duration)
end

function statistics(species)
    light, heavy = species
    n = nparticles(light)
    # In units of the light weight, the two masses are 1 and 6. The initial pair
    # momentum along z is -5/2 and its kinetic energy is 7/8.
    Q = Rational{BigInt}
    square(ps) = sum(v -> sum(x -> Q(x)^2, v), ps.v)
    momentum(c) = sum(Q, light.v[c]) + 6 * sum(Q, heavy.v[c])
    dp = (momentum(1), momentum(2), momentum(3) + 5n // 2)
    dK = (square(light) + 6 * square(heavy)) / 2 - 7n // 8
    means = (
        accepted = count(!=(-0.5), heavy.v[3]) / n,
        drift = sum(light.v[3]) / n - 0.5,
        xx = sum(abs2, light.v[1]) / n,
        yy = sum(abs2, light.v[2]) / n,
        px = Float64(dp[1] / n),
        py = Float64(dp[2] / n),
        pz = Float64(dp[3] / n),
        energy = Float64(dK / n),
    )
    # The outgoing relative z is 2U^(1/3)-1 with uniform azimuth. Independent heavy
    # acceptance I has mean 1/3. Total recoil is (1-3I) times the light kick, and
    # the kinetic change equals -1/6 of the axial recoil.
    expected = (1 / 3, -1 / 3, 2 / 15, 2 / 15, 0, 0, 0, 0)
    transverse = (2 / 3)^4 * (6 / 35 - (3 / 10)^2)
    variance = (2 / 9, 1 / 15, transverse, transverse, 4 / 15, 4 / 15, 16 / 45, 16 / 45 / 36)
    errors = map((x, m, v) -> (x - m) / sqrt(v / n), values(means), expected, variance)
    maximum(abs, errors) <= 6 || error("Beam transfer outside six standard errors: $means, $errors")
    transfer = (energy = dK * Q(WEIGHT), momentum = map(p -> p * Q(WEIGHT), dp))
    return transfer, (; pairs = n, means, max_standard_errors = maximum(abs, errors))
end

function qualify(name, st, species)
    kind, halves = CASES[name]
    rng, expected = Xoshiro(seed(name)), beams()
    h = halves ? STEP / 2 : STEP
    collide_coulomb!(expected, st.grid, h; rng, rates(h)...)
    transfer, observation = statistics(expected)
    d = diagnose(st, species)
    if kind === :full
        actual = halves ? d.opening_coulomb : d.endpoint_coulomb.last
        actual == transfer || error("Wrong synchronized impulse or work for $name")
    elseif kind !== :carried
        energy =
            halves ? d.last_initial_synchronous_collision_work : d.last_synchronous_collision_work
        energy == transfer.energy || error("Wrong integer collision work for $name")
    end
    if halves
        # Factor the split at its physical opening. A full-duration closing collision
        # with half the logarithm must give the identical rate and consume the same draws.
        other, _ = build(name; species = expected, rng, closing_only = true)
        step!(other, expected, STEP)
        fields(es) = (es.E, es.B, es.J, es.rho_n, es.rho_np1)
        same(fields(st.inner), fields(other.inner)) || error("Wrong opening drift for $name")
        any(!iszero, st.inner.J[2]) || error("No transverse drift after opening for $name")
        rng = other.rng
    else
        # No current before scattering, hence no motion in x or force in any phase.
        all(a -> all(iszero, a), (st.inner.E..., st.inner.B..., st.inner.J...)) ||
            error("Unexpected field or source refresh for $name")
    end
    same(species, expected) && same(st.rng, rng) || error("Wrong collision sequence for $name")
    return observation
end

function continuity(es, species)
    div = similar(es.rho_n)
    divergence!(div, es.J, es.g)
    defect = maximum(abs, es.rho_np1 - es.rho_n + es.last_sub_dt[] * div)
    # Use the gross density scale and a roundoff allowance per marker. The relative
    # residual is ill-conditioned when the two deposits nearly agree.
    scale = abs(es.n0) + sum(ps -> abs(ps.q) * sum(ps.weight), species) / DX
    defect <= sum(nparticles, species) * eps() * scale || error("Continuity defect $defect")
    return defect
end

function measure(name, directory)
    st, species = build(name)
    fixed = deepcopy(last(species))
    step!(st, species, STEP)
    sample = qualify(name, st, species)
    kind, _ = CASES[name]
    kind === :dividing && set_empic_schedule!(st; species_stride = [2, 1, 0])
    kind in (:events, :full) && set_empic_schedule!(st; species_dt = [3STEP / 4, STEP / 2, 0])
    path = joinpath(directory, string(name))
    save_checkpoint(path, st, species)
    serialize(path * ".diagnostics", diagnose(st, species))
    archive_run(path * ".archive", st, species; rng_seed = seed(name))
    advance!(st, species)
    save_checkpoint(path * ".next", st, species)
    defects = [continuity(st.inner, species)]
    costs = map(1:3) do _
        t = @timed advance!(st, species)
        push!(defects, continuity(st.inner, species))
        (ms = 1000 * t.time, bytes = t.bytes, compile_ms = 1000 * t.compile_time)
    end
    same(last(species), fixed) || error("Fixed charge moved in $name")
    d = diagnose(st, species)
    iszero(d.net_charge) && d.source_count == 5 || error("Charge or count changed for $name")
    kind === :full && !iszero(d.accounting_defect) && error("Work mismatch for $name")
    println((; name, sample, defects, costs, checkpoint_bytes = filesize(path)))
    flush(stdout)
    if get(ENV, "HPIC_COLLISION_PROFILE", "0") == "1"
        # Profile separate continuation steps after all measured and saved states.
        Profile.clear()
        Profile.@profile for _ = 1:4
            advance!(st, species)
        end
        println("Profile for ", name)
        Profile.print(
            IOContext(stdout, :displaysize => (1000, 200));
            format = :flat,
            sortedby = :count,
        )
    end
end

known(name) = haskey(CASES, Symbol(name))
if length(ARGS) >= 3 && ARGS[1] in ("measure", "replay") && all(known, ARGS[3:end])
    operation = ARGS[1] == "measure" ? measure : replay
    foreach(name -> operation(Symbol(name), ARGS[2]), ARGS[3:end])
elseif all(known, ARGS)
    compare(isempty(ARGS) ? string.(collect(keys(CASES))) : ARGS)
else
    error("Usage: collisional_empic.jl [CASE...] with cases $(keys(CASES))")
end
