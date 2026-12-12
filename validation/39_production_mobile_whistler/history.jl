const _MWH_SEEDS = (70101, 70103, 70107)
const _MWH_DURATION = 48.0
const _MWH_WINDOW = (12.0, 44.0)
const _MWH_DENSE = 1 / 8
const _MWH_COARSE = 1 / 4

_mwh_label(profile) = "mass$(profile.mass)_seed$(profile.seed)_$(profile.refinement)"

function _mwh_profiles()
    return [
        (;
            mass,
            seed,
            refinement,
            cells = refinement === :grid ? 48 : 24,
            dt = refinement === :time ? 1 / 128 : 1 / 64,
            velocity_nodes = refinement === :velocity ? 96 : 48,
            amplitude = refinement === :amplitude ? 2.0^-11 : 2.0^-10,
        ) for mass in _MWH_MASSES for refinement in (:baseline, :grid, :time, :velocity, :amplitude)
        for seed in (refinement === :baseline ? _MWH_SEEDS : (first(_MWH_SEEDS),))
    ]
end

# Paired finite rules repeat across cells and use identical weights for
# both charged species. Seeds perturb the Gaussian quadrature within
# each bin while preserving symmetry, mass and the longitudinal variance.
function _mwh_velocity_rule(profile)
    count = profile.velocity_nodes
    rng = Xoshiro(profile.seed)
    step = 12 / count
    positive = [(j - 0.5 + 0.3 * (rand(rng) - 0.5)) * step for j = 1:(count÷2)]
    nodes = vcat(-reverse(positive), positive)
    weight = exp.(-nodes .^ 2 ./ 2)
    weight ./= sum(weight)
    variance = sum(v -> v[1]^2 * v[2], zip(nodes, weight))
    nodes ./= sqrt(variance)
    sum(weight) ≈ 1 && isapprox(sum(v -> v[1]^2 * v[2], zip(nodes, weight)), 1; atol = 1e-14) ||
        error("whistler symmetric velocity rule lost its mass or thermal width")
    return (; nodes, weight, largest_gap = maximum(diff(nodes)))
end

function _mwh_initialize(profile, reference)
    grid = FourierGrid((profile.cells,), (Float64(_MWH_LENGTH),))
    dx = only(grid.dx)
    rule = _mwh_velocity_rule(profile)
    count = Base.checked_mul(profile.cells, Base.checked_mul(length(rule.nodes), 4))
    particles = [ParticleSet{1,Float64}(count; q = s.q, m = s.m) for s in reference.plasma]
    for (population, (ps, s, loading)) in
        enumerate(zip(particles, reference.plasma, reference.drift_over_b))
        ring = sqrt(2) * s.sigma
        transverse = ((ring, 0.0), (0.0, ring), (-ring, 0.0), (0.0, -ring))
        p = 0
        for cell = 0:(profile.cells-1)
            x = (cell + 0.5) * dx
            u = loading * profile.amplitude * cis(_MWH_K * x)
            for (vx, weight) in zip(rule.nodes, rule.weight), (vy, vz) in transverse
                p += 1
                ps.x[1][p] = x
                ps.v[1][p] = s.sigma * vx
                ps.v[2][p] = vy + real(u)
                ps.v[3][p] = vz + imag(u)
                ps.weight[p] = dx * weight / 4
            end
        end
        p == count || error("whistler quiet load has the wrong marker count")
        assign_global_particle_ids!(ps, 1; species = population)
    end
    particles[1].weight == particles[2].weight ||
        error("whistler quiet load failed exact paired neutrality")
    state = EMPIC(
        grid,
        particles;
        background_charge = 0.0,
        neutrality = :require,
        c = _MWH_C,
        shape = CIC(),
        n_sub = 1,
    )
    for i in eachindex(state.B[1])
        b = profile.amplitude * cis(_MWH_K * (i - 1) * dx)
        e = reference.e_over_b * b
        state.B[1][i] = _MWH_GUIDE
        state.B[2][i], state.B[3][i] = real(b), imag(b)
        state.E[2][i], state.E[3][i] = real(e), imag(e)
    end
    init_empic!(state, particles)
    inventory = map(particles) do ps
        (; ps.q, ps.m, weight = copy(ps.weight), id = copy(ps.id), tag = copy(ps.tag))
    end
    largest_electron_gap = _MWH_SIGMA * rule.largest_gap
    return (; state, particles, inventory, largest_electron_gap)
end

_mwh_plus(v) = (v[2] + im * v[3]) / 2
_mwh_minus(v) = (v[2] - im * v[3]) / 2

function _mwh_snapshot(setup, dt, advanced)
    state = setup.state
    length_box = only(state.g.L)
    max_speed = 0.0
    for (ps, inventory) in zip(setup.particles, setup.inventory)
        count = length(inventory.weight)
        (ps.q, ps.m) == (inventory.q, inventory.m) &&
            ps.weight == inventory.weight &&
            ps.id == inventory.id &&
            ps.tag == inventory.tag &&
            all(a -> length(a) == count && all(isfinite, a), (ps.x..., ps.v...)) &&
            all(x -> 0 <= x < length_box, only(ps.x)) ||
            error("whistler marker identity, weight, finite phase or periodic ownership changed")
        for i in eachindex(ps.weight)
            max_speed = max(max_speed, hypot(ps.v[1][i], ps.v[2][i], ps.v[3][i]))
        end
    end
    max_speed < _MWH_C ||
        error("whistler velocity exceeds the prescribed nonrelativistic case range")
    # A single real component gets 2/N. Forming helicity from those
    # component coefficients divides by two to recover the circular amplitude.
    sample(a, mode = _MWH_MODE) = 2 / only(state.g.n) * mode_amplitude(a, state.g, (mode,))
    E = map(sample, state.E)
    B_half = map(sample, state.B)
    J_half = map(sample, state.J)
    offset = advanced ? -dt / 2 : 0.0
    B = (
        B_half[1],
        B_half[2] - im * _MWH_K * offset * E[3],
        B_half[3] + im * _MWH_K * offset * E[2],
    )
    rho = sample(advanced ? state.rho_np1 : state.rho_n)
    second = map(a -> sample(a, 2 * _MWH_MODE), state.B)
    values = (E..., B..., B_half..., J_half..., rho, second...)
    all(isfinite, values) || error("whistler measured mode contains a nonfinite field or source")
    return (; time = state.time[], offset, max_speed, E, B, B_half, J_half, rho, second)
end

function _mwh_history(path, profile, reference)
    setup = _mwh_initialize(profile, reference)
    state, particles = setup.state, setup.particles
    steps = round(Int, _MWH_DURATION / profile.dt)
    stride = round(Int, _MWH_DENSE / profile.dt)
    cfl = profile.dt * _MWH_C * pi / only(state.g.dx)
    stride > 0 &&
        iszero(rem(steps, stride)) &&
        stride * profile.dt == _MWH_DENSE &&
        steps * profile.dt == _MWH_DURATION &&
        2 * _MWH_MODE < profile.cells / 2 &&
        cfl < 1 || error("whistler case violates frozen sampling or Maxwell CFL")
    initial = electromagnetic_diagnostics(state, particles)
    samples = NamedTuple[]
    open(path, "w") do io
        channels = (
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
            "Bx_second_half",
            "By_second_half",
            "Bz_second_half",
        )
        columns = (channel * suffix for channel in channels for suffix in ("_real", "_imag"))
        println(io, join(("time", "half_offset", "maximum_speed", columns...), ","))
        for step = 0:steps
            step > 0 && step_empic!(state, particles, profile.dt)
            expected_dt = iszero(step) ? 0.0 : profile.dt
            state.time[] == step * profile.dt &&
                state.step[] == step &&
                state.last_dt[] == state.last_sub_dt[] == expected_dt ||
                error("accepted whistler time levels changed")
            iszero(rem(step, stride)) || continue
            sample = _mwh_snapshot(setup, profile.dt, step > 0)
            push!(samples, sample)
            values = (
                sample.E...,
                sample.B...,
                sample.B_half...,
                sample.J_half...,
                sample.rho,
                sample.second...,
            )
            parts = (x for value in values for x in (real(value), imag(value)))
            println(io, join((sample.time, sample.offset, sample.max_speed, parts...), ","))
            flush(io)
        end
    end
    final = electromagnetic_diagnostics(state, particles)
    initial.particle_charge == final.particle_charge == 0 &&
        initial.background_charge == final.background_charge == 0 &&
        initial.neutralizing_charge == final.neutralizing_charge == 0 &&
        initial.magnetic_time_offset == 0 &&
        final.magnetic_time_offset == -profile.dt / 2 &&
        initial.velocity_time_offsets == [0.0, 0.0] &&
        final.velocity_time_offsets == [-profile.dt / 2, -profile.dt / 2] ||
        error("whistler charge or synchronized particle phase contract changed")
    charge_error = maximum(d -> Float64(abs(d.deposited_charge - d.net_charge)), (initial, final))
    # Scale the energy drift to the particle energy, so a uniform guide
    # field with large energy cannot conceal an unacceptable drift.
    energy_error = Float64(abs(final.total - initial.total) / initial.kinetic)
    recurrence_scale = 2pi / (_MWH_K * setup.largest_electron_gap)
    return (;
        samples,
        cfl,
        charge_error,
        energy_error,
        recurrence_scale,
        particles = sum(p -> length(p.weight), particles),
    )
end

function _mwh_fit(history)
    samples = filter(s -> _MWH_WINDOW[1] <= s.time <= _MWH_WINDOW[2], history.samples)
    length(samples) >= 15 &&
        first(samples).time == _MWH_WINDOW[1] &&
        last(samples).time == _MWH_WINDOW[2] &&
        isodd(length(samples)) &&
        all(i -> samples[i+1].time - samples[i].time == _MWH_DENSE, 1:(length(samples)-1)) ||
        error("whistler history does not cover the frozen fit window and cadence")
    magnetic = map(s -> _mwh_plus(s.B), samples)
    dense = _fit_mode_history(magnetic, _MWH_DENSE)
    coarse_series = magnetic[1:2:end]
    coarse = _fit_mode_history(coarse_series, _MWH_COARSE)
    phase_step = maximum(
        i -> abs(angle(cis(angle(coarse_series[i+1]) - angle(coarse_series[i])))),
        1:(length(coarse_series)-1),
    )
    return (; samples, dense, coarse, phase_step)
end

function _mwh_heldout(samples, reference)
    energy = half_energy = electric = current = other = longitudinal = harmonics = gauss2 = 0.0
    for s in samples
        b, half_b = _mwh_plus(s.B), _mwh_plus(s.B_half)
        energy += abs2(b)
        half_energy += abs2(half_b)
        electric += abs2(_mwh_plus(s.E) - reference.e_over_b * b)
        current += abs2(_mwh_plus(s.J_half) - reference.j_over_b * half_b)
        other += abs2(_mwh_minus(s.B))
        longitudinal += abs2(s.E[1])
        harmonics += abs2(_mwh_plus(s.second)) + abs2(_mwh_minus(s.second))
        gauss2 += abs2(im * _MWH_K * s.E[1] - s.rho)
    end
    return (
        electric = sqrt(electric / (abs2(reference.e_over_b) * energy)),
        current = sqrt(current / (abs2(reference.j_over_b) * half_energy)),
        opposite_helicity = sqrt(other / energy),
        longitudinal = sqrt(longitudinal / (abs2(reference.e_over_b) * energy)),
        harmonic = sqrt(harmonics / half_energy),
        gauss = sqrt(gauss2 / (abs2(_MWH_K * reference.e_over_b) * energy)),
    )
end
