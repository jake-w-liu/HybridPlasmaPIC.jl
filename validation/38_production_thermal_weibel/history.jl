const _PWEIBEL_LENGTH = 2pi
const _PWEIBEL_DURATION = 48.0
const _PWEIBEL_WINDOW = (16.0, 48.0)
const _PWEIBEL_CADENCE = 1 / 4
const _PWEIBEL_COARSE_CADENCE = 1 / 2

# A beam of N markers per wavelength aliases its displacement current onto the
# seeded mode with relative size 1/N for CIC. Near 1/N ~ gamma/k this swamps the
# small E_y, so the lattice must be finer than the mesh (see README.md).
function _pweibel_profiles()
    baseline = (
        name = :baseline,
        cells = 32,
        positions_per_cell = 8,
        dt = 1 / 32,
        longitudinal_nodes = 40,
        magnetic_seed = 2.0^-14,
        isotropic = false,
    )
    return (
        baseline,
        merge(baseline, (name = :grid, cells = 64)),
        merge(baseline, (name = :time, dt = 1 / 64)),
        merge(baseline, (name = :velocity, longitudinal_nodes = 80)),
        merge(baseline, (name = :positions, positions_per_cell = 16)),
        merge(baseline, (name = :amplitude, magnetic_seed = baseline.magnetic_seed / 2)),
        merge(baseline, (name = :isotropic, isotropic = true)),
    )
end

function _pweibel_velocities(profile, parameters)
    count = profile.longitudinal_nodes
    iseven(count) && count >= 16 || throw(ArgumentError("invalid longitudinal velocity rule"))
    nodes = [(2j - 1 - count) * (6 / count) for j = 1:count]
    probabilities = exp.(-0.5 .* nodes .^ 2)
    probabilities ./= sum(probabilities)
    variance = sum(p * v^2 for (v, p) in zip(nodes, probabilities))
    vx = nodes .* (parameters.longitudinal_sigma / sqrt(variance))
    sigma = profile.isotropic ? parameters.longitudinal_sigma : parameters.transverse_sigma
    hot_speed = sqrt(3) * sigma
    # Three Gauss-Hermite nodes per transverse axis reproduce the Gaussian
    # moments through degree five. Only the second moment enters the pole.
    transverse = ((-hot_speed, 1 / 6), (0.0, 2 / 3), (hot_speed, 1 / 6))
    moments =
        (sum(p * v^2 for (v, p) in zip(vx, probabilities)), sum(p * v^2 for (v, p) in transverse))
    all(isfinite, moments) &&
        abs(moments[1] / parameters.longitudinal_sigma^2 - 1) < 64eps(Float64) &&
        abs(moments[2] / sigma^2 - 1) < 64eps(Float64) ||
        error("Weibel velocity quadrature lost its configured thermal variance")
    return (; longitudinal = zip(vx, probabilities), transverse, moments)
end

function _pweibel_initialize(profile, reference)
    parameters = reference.parameters
    g = FourierGrid((profile.cells,), (_PWEIBEL_LENGTH,))
    profile.positions_per_cell > 0 || throw(ArgumentError("invalid marker positions per cell"))
    sites = Base.checked_mul(profile.cells, profile.positions_per_cell)
    spacing = only(g.L) / sites
    count = Base.checked_mul(sites, 9 * profile.longitudinal_nodes)
    electrons = ParticleSet{1,Float64}(count; q = -1.0, m = 1.0)
    rule = _pweibel_velocities(profile, parameters)
    k = parameters.k
    k == 2pi / only(g.L) || error("Weibel reference wave number differs from the seeded mesh mode")
    gamma = imag(reference.omega)
    seed = profile.magnetic_seed
    p = 0
    for site = 0:(sites-1)
        x0 = (site + 0.5) * spacing
        magnetic = seed * cis(k * x0)
        for (vx, px) in rule.longitudinal, (vy, py) in rule.transverse, (vz, pz) in rule.transverse
            p += 1
            if profile.isotropic
                electrons.x[1][p] = x0
                electrons.v[1][p] = vx
                electrons.v[2][p] = vy
            else
                # Integrate the linear Lorentz force on each unperturbed
                # orbit from t=-Inf to t=0. q/m=-1 and delta x=delta vx/(gamma+i*k*vx).
                denominator = gamma + im * k * vx
                longitudinal_kick = -vy * magnetic / denominator
                electrons.x[1][p] = mod(x0 + real(longitudinal_kick / denominator), only(g.L))
                electrons.v[1][p] = vx + real(longitudinal_kick)
                electrons.v[2][p] = vy + real(-im * magnetic / k)
            end
            electrons.v[3][p] = vz
            electrons.weight[p] = spacing * px * py * pz
        end
    end
    p == count || error("Weibel load differs from its declared inventory")
    assign_global_particle_ids!(electrons, 1; species = 1)
    species = [electrons]
    state = EMPIC(
        g,
        species;
        background_charge = 1.0,
        neutrality = :require,
        c = parameters.c,
        shape = CIC(),
        n_sub = 1,
    )
    for i in eachindex(state.B[3])
        magnetic = seed * cis(k * (i - 1) * only(g.dx))
        state.B[3][i] = real(magnetic)
        state.E[2][i] = profile.isotropic ? 0.0 : real(reference.electric_over_magnetic * magnetic)
    end
    init_empic!(state, species)
    inventory =
        (; weight = copy(electrons.weight), id = copy(electrons.id), tag = copy(electrons.tag))
    return (; state, species, inventory, moments = rule.moments)
end

function _pweibel_inventory(setup)
    state, species, inventory = setup.state, setup.species, setup.inventory
    p = only(species)
    count = length(inventory.weight)
    p.q == -1 &&
        p.m == 1 &&
        p.weight == inventory.weight &&
        p.id == inventory.id &&
        p.tag == inventory.tag &&
        all(a -> length(a) == count && all(isfinite, a), (p.x..., p.v...)) &&
        all(x -> 0 <= x < only(state.g.L), only(p.x)) ||
        error("Weibel particle inventory, phase values or periodic ownership changed")
    return nothing
end

function _pweibel_snapshot(setup, step, dt, parameters)
    state = setup.state
    _pweibel_inventory(setup)
    offset = step == 0 ? 0.0 : -dt / 2
    scale = 2 / only(state.g.n)
    sample(field, m = 1) = scale * mode_amplitude(field, state.g, (m,))
    E = map(sample, state.E)
    half_B = map(sample, state.B)
    J = map(sample, state.J)
    k = parameters.k
    B = (half_B[1], half_B[2] - im * k * offset * E[3], half_B[3] + im * k * offset * E[2])
    harmonic = (sample(state.B[3], 2), sample(state.B[3], 3))
    rho = sample(state.rho_np1)
    p = only(setup.species)
    max_speed = maximum(i -> hypot(p.v[1][i], p.v[2][i], p.v[3][i]), eachindex(p.weight))
    all(isfinite, (E..., half_B..., B..., J..., rho, harmonic..., max_speed)) &&
        max_speed < parameters.c ||
        error("Weibel samples exceed finite nonrelativistic case admission")
    return (; time = state.time[], offset, E, B, half_B, J, rho, harmonic, max_speed)
end

function _pweibel_history(path, profile, reference)
    setup = _pweibel_initialize(profile, reference)
    state, species = setup.state, setup.species
    step_count = round(Int, _PWEIBEL_DURATION / profile.dt)
    stride = round(Int, _PWEIBEL_CADENCE / profile.dt)
    wave_cfl = profile.dt * reference.parameters.c * pi / only(state.g.dx)
    profile.cells > 6 &&
        wave_cfl <= 1.01 &&
        stride > 0 &&
        stride * profile.dt == _PWEIBEL_CADENCE &&
        step_count * profile.dt == _PWEIBEL_DURATION &&
        iszero(rem(step_count, stride)) ||
        error("Weibel space, time or sample grid does not match the frozen case")
    start = electromagnetic_diagnostics(state, species)
    snapshots = NamedTuple[]
    open(path, "w") do io
        names = (
            "Ex",
            "Ey",
            "Ez",
            "Bx",
            "By",
            "Bz",
            "Bx_half",
            "By_half",
            "Bz_half",
            "Jx_half",
            "Jy_half",
            "Jz_half",
            "rho",
            "Bz_second_half",
            "Bz_third_half",
        )
        columns = (name * suffix for name in names for suffix in ("_real", "_imag"))
        println(io, join(("time", "half_time_offset", "max_speed", columns...), ","))
        for step = 0:step_count
            step > 0 && step_empic!(state, species, profile.dt)
            expected_dt = step == 0 ? 0.0 : profile.dt
            state.step[] == step &&
                state.time[] == step * profile.dt &&
                state.last_dt[] == expected_dt &&
                state.last_sub_dt[] == expected_dt || error(
                "Weibel production step or staggered clock differs from the accepted sample grid",
            )
            iszero(rem(step, stride)) || continue
            sample = _pweibel_snapshot(setup, step, profile.dt, reference.parameters)
            push!(snapshots, sample)
            values = (
                sample.E...,
                sample.B...,
                sample.half_B...,
                sample.J...,
                sample.rho,
                sample.harmonic...,
            )
            parts = (x for z in values for x in (real(z), imag(z)))
            println(io, join((sample.time, sample.offset, sample.max_speed, parts...), ","))
            flush(io)
        end
    end
    finish = electromagnetic_diagnostics(state, species)
    finish.particle_charge == start.particle_charge &&
        finish.background_charge == start.background_charge &&
        start.neutralizing_charge == finish.neutralizing_charge == 0 &&
        start.magnetic_time_offset == 0 &&
        finish.magnetic_time_offset == -profile.dt / 2 &&
        start.velocity_time_offsets == [0.0] &&
        finish.velocity_time_offsets == [-profile.dt / 2] ||
        error("Weibel charge inventory or full/half-step report differs from its configured model")
    charge_error = maximum(d -> Float64(abs(d.deposited_charge - d.net_charge)), (start, finish))
    energy_drift = Float64(abs(finish.total - start.total) / start.total)
    return (;
        snapshots,
        wave_cfl,
        charge_error,
        energy_drift,
        moments = setup.moments,
        particles = length(setup.inventory.weight),
    )
end

function _pweibel_fit(history)
    fine = filter(s -> _PWEIBEL_WINDOW[1] <= s.time <= _PWEIBEL_WINDOW[2], history.snapshots)
    length(fine) >= 15 &&
        first(fine).time == _PWEIBEL_WINDOW[1] &&
        last(fine).time == _PWEIBEL_WINDOW[2] &&
        all(i -> fine[i+1].time - fine[i].time == _PWEIBEL_CADENCE, 1:(length(fine)-1)) ||
        error("Weibel fit requires its complete frozen window")
    dense = map(s -> s.B[3], fine)
    iszero(rem(length(dense) - 1, 2)) || error("coarse cadence lost a Weibel fit endpoint")
    coarse = dense[1:2:end]
    dense_fit = _fit_mode_history(dense, _PWEIBEL_CADENCE)
    coarse_fit = _fit_mode_history(coarse, _PWEIBEL_COARSE_CADENCE)
    return (; fine, dense_fit, coarse_fit)
end

function _pweibel_heldout(fit, reference)
    k = reference.parameters.k
    magnetic2 = half_magnetic2 = electric2 = current2 = unwanted2 = longitudinal2 = 0.0
    gauss = harmonic = 0.0
    for s in fit.fine
        electric = reference.electric_over_magnetic * s.B[3]
        current = reference.current_over_magnetic * s.half_B[3]
        magnetic2 += abs2(s.B[3])
        half_magnetic2 += abs2(s.half_B[3])
        electric2 += abs2(s.E[2] - electric)
        current2 += abs2(s.J[2] - current)
        unwanted2 += abs2(s.E[3]) + abs2(s.B[1]) + abs2(s.B[2])
        longitudinal2 += abs2(s.E[1])
        gauss = max(gauss, abs(im * k * s.E[1] - s.rho))
        harmonic = max(harmonic, maximum(abs, s.harmonic))
    end
    magnetic = sqrt(magnetic2)
    return (
        electric_polarization = sqrt(electric2) /
                                (abs(reference.electric_over_magnetic) * magnetic),
        current_polarization = sqrt(current2) /
                               (abs(reference.current_over_magnetic) * sqrt(half_magnetic2)),
        orthogonal_polarization = sqrt(unwanted2) / magnetic,
        longitudinal_field = sqrt(longitudinal2) / magnetic,
        normalized_gauss = gauss / (k * abs(first(fit.fine).B[3])),
        harmonic = harmonic / maximum(s -> abs(s.half_B[3]), fit.fine),
    )
end
