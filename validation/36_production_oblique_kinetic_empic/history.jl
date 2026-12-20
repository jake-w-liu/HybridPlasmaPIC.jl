const _KEMPIC_MODES = ((3, 4), (4, 3))
const _KEMPIC_SEEDS = (54101, 54103, 54107)
const _KEMPIC_DURATION = 28.0
const _KEMPIC_DENSE_CADENCE = 1 / 16
const _KEMPIC_COARSE_CADENCE = 1 / 8
const _KEMPIC_WINDOW = (8.0, 24.0)
# The box holds one wavelength per axis, so every wave is its first mode.
const _KEMPIC_WAVE = (1, 1)
# Velocity sampling: uniform along the guide up to this speed, and Gaussian
# of this width across it. Marker weights restore the unit Maxwellian.
const _KEMPIC_GUIDE_SPEED = 5.0
const _KEMPIC_SAMPLING_WIDTH = 1.5

_kempic_label(profile) =
    "k$(profile.mode[1])-$(profile.mode[2])_sign$(profile.direction)_seed$(profile.seed)_$(profile.refinement)"

function _kempic_profiles()
    return [
        (;
            mode,
            direction,
            refinement,
            seed,
            n = (refinement == :grid ? 72 : 48) .÷ mode,
            dt = refinement == :time ? 1 / 64 : 1 / 32,
            ppc = refinement == :particles ? 4096 : 2048,
            amplitude = refinement == :amplitude ? 0.002 : 0.004,
        ) for mode in _KEMPIC_MODES for direction in (-1, 1) for
        refinement in (:baseline, :grid, :time, :particles, :amplitude) for
        seed in (refinement == :baseline ? _KEMPIC_SEEDS : (first(_KEMPIC_SEEDS),))
    ]
end

# Digits of `i` in base `b`, mirrored about the radix point.
function _kempic_radical_inverse(i, b)
    value, scale = 0.0, 1.0
    while i > 0
        i, digit = divrem(i, b)
        scale /= b
        value += digit * scale
    end
    return value
end

# Every cell repeats the same set of antithetic velocity pairs and spatial
# offsets. An unperturbed stream translated by free gyro-motion is still a
# lattice. Velocities and offsets are one randomly shifted Hammersley set in five
# dimensions, and seeds change the shift. The wave resonates near 3.4 thermal
# speeds, where equal-weight markers are too few to resolve its damping.
function _kempic_quiet_load(seed, ppc)
    ppc >= 8 && iseven(ppc) || throw(ArgumentError("thermal load needs even ppc >= 8"))
    rng = MersenneTwister(seed)
    count = ppc ÷ 2
    shift = ntuple(_ -> rand(rng), 5)
    velocity = Matrix{Float64}(undef, 3, count)
    offsets = ntuple(_ -> Vector{Float64}(undef, count), 2)
    weight = Vector{Float64}(undef, count)
    for j = 1:count
        point = ((j - 0.5) / count, map(b -> _kempic_radical_inverse(j - 1, b), (2, 3, 5, 7))...)
        u = mod.(point .+ shift, 1.0)
        offsets[1][j], offsets[2][j] = u[4], u[5]
        r = _KEMPIC_SAMPLING_WIDTH * sqrt(-2log1p(-u[2]))
        velocity[1, j] = r * cospi(2u[3])
        velocity[2, j] = _KEMPIC_GUIDE_SPEED * (2u[1] - 1)
        velocity[3, j] = r * sinpi(2u[3])
        weight[j] = exp(-(velocity[2, j]^2 + r^2 * (1 - _KEMPIC_SAMPLING_WIDTH^-2)) / 2)
    end
    weight ./= sum(weight)
    # Match the covariance of the target isotropic Maxwellian while preserving
    # mirrored pairs. Higher moments and resonant sampling remain seed-dependent.
    covariance = Symmetric(velocity * Diagonal(weight) * transpose(velocity))
    velocity = _KEMPIC_SIGMA * (cholesky(covariance).L \ velocity)
    max_speed = maximum(j -> norm(view(velocity, :, j)), 1:count)
    covariance_defect =
        norm(velocity * Diagonal(weight) * transpose(velocity) - _KEMPIC_SIGMA^2 * _KEMPIC_I3, Inf)
    covariance_defect <= 1e-12 && isfinite(max_speed) ||
        error("thermal quiet load failed its finite covariance check")
    return (; velocity, weight, offsets, max_speed, covariance_defect)
end

function _kempic_initialize(profile, k, polarization)
    grid = FourierGrid(profile.n, ntuple(d -> 2pi * _KEMPIC_WAVE[d] / k[d], 2))
    total = Base.checked_mul(prod(grid.n), profile.ppc)
    particles = ParticleSet{2,Float64}(total; q = -1.0, m = 1.0)
    state = EMPIC(grid, total; n0 = 1.0, c = _KEMPIC_C, shape = TSC())
    quiet = _kempic_quiet_load(profile.seed, profile.ppc)
    ehat = k / norm(k)
    p = 0
    for cell in CartesianIndices(grid.n), j in axes(quiet.velocity, 2)
        x = ntuple(d -> grid.dx[d] * (cell[d] - 1 + quiet.offsets[d][j]), 2)
        wave = profile.amplitude * cis(k[1] * x[1] + k[2] * x[2])
        # div(E)=rho and rho=-delta(n_e). A displacement of ehat*E_L
        # supplies rho=i*k*E_L at linear order. J=-u_e in these units.
        for sign in (-1, 1)
            p += 1
            # Each mirrored pair shares its velocity weight of one cell's density.
            particles.weight[p] = quiet.weight[j] * prod(grid.dx) / 2
            for d = 1:2
                particles.x[d][p] = mod(x[d] + real(wave) * ehat[d], grid.L[d])
            end
            for c = 1:3
                particles.v[c][p] = sign * quiet.velocity[c, j] - real(wave * polarization.J[c])
            end
        end
    end
    p == total || error("thermal load count differs from the declared particle inventory")
    # Deposition lowers the charge and current of this mode by the TSC shape factor.
    # Gauss's law carries it into the longitudinal field; the transverse fields need it too.
    amplitude = profile.amplitude * prod(d -> sinc(k[d] * grid.dx[d] / 2pi), 1:2)^3
    for cell in CartesianIndices(grid.n)
        wave = amplitude * cis(sum(d -> k[d] * (cell[d] - 1) * grid.dx[d], 1:2))
        for c = 1:3
            state.E[c][cell] = real(wave * polarization.start_E[c])
            state.B[c][cell] = real(wave * polarization.start_B[c]) + (c == 2 ? _KEMPIC_GUIDE : 0)
        end
    end
    init_empic!(state, particles)
    return (;
        state,
        particles,
        max_speed = quiet.max_speed,
        covariance_defect = quiet.covariance_defect,
    )
end

function _kempic_snapshot(state, mode, k, ehat)
    scale = 2 / prod(state.g.n)
    sample(field, m = mode) = scale * mode_amplitude(field, state.g, m)
    E = map(sample, state.E)
    B_half = map(sample, state.B)
    offset = -state.last_sub_dt[] / 2
    curl = im * cross(k, collect(E))
    B = ntuple(c -> B_half[c] + offset * curl[c], 3)
    rho = -sample(state.ne)
    harmonic = map(m -> 2m, mode)
    EL = sum(c -> ehat[c] * E[c], 1:3)
    harmonic_EL = sum(c -> ehat[c] * sample(state.E[c], harmonic), 1:3)
    all(isfinite, (E..., B_half..., B..., rho, EL, harmonic_EL, offset)) ||
        error("nonfinite measured production mode")
    return (; t = state.time[], E, B_half, offset, B, rho, EL, harmonic_EL)
end

function _kempic_history(path, profile, k, polarization)
    all(d -> 0 < 2 * _KEMPIC_WAVE[d] < profile.n[d] / 2, 1:2) ||
        throw(ArgumentError("the primary and second harmonic must be below spatial Nyquist"))
    setup = _kempic_initialize(profile, k, polarization)
    state, particles = setup.state, setup.particles
    count = round(Int, _KEMPIC_DURATION / profile.dt)
    stride = round(Int, _KEMPIC_DENSE_CADENCE / profile.dt)
    stride > 0 &&
        stride * profile.dt == _KEMPIC_DENSE_CADENCE &&
        count * profile.dt == _KEMPIC_DURATION &&
        iszero(rem(count, stride)) ||
        error("production timestep must land on the frozen sample clock")
    wave_cfl = profile.dt * _KEMPIC_C * sqrt(sum(h -> (pi / h)^2, state.g.dx))
    wave_cfl < 1 || error("production vacuum Maxwell sampling margin was exceeded")
    ehat = k / norm(k)
    snapshots = NamedTuple[]
    # Stream the actual prefix even if a later solver step or fit fails.
    open(path, "w") do io
        names = (
            "EL",
            "Ex",
            "Ey",
            "Ez",
            "B_half_x",
            "B_half_y",
            "B_half_z",
            "Bx",
            "By",
            "Bz",
            "rho",
            "harmonic_EL",
        )
        columns = [name * suffix for name in names for suffix in ("_real", "_imag")]
        println(io, join(("time", "B_half_time_offset", columns...), ","))
        for step = 0:count
            step > 0 && step_empic!(state, particles, profile.dt)
            state.time[] == step * profile.dt && state.step[] == step ||
                error("represented production clock differs from the frozen grid")
            iszero(rem(step, stride)) || continue
            snapshot = _kempic_snapshot(state, _KEMPIC_WAVE, k, ehat)
            push!(snapshots, snapshot)
            values = (
                snapshot.EL,
                snapshot.E...,
                snapshot.B_half...,
                snapshot.B...,
                snapshot.rho,
                snapshot.harmonic_EL,
            )
            println(
                io,
                join(
                    (
                        snapshot.t,
                        snapshot.offset,
                        (component for z in values for component in (real(z), imag(z)))...,
                    ),
                    ",",
                ),
            )
            flush(io)
        end
    end
    return (;
        snapshots,
        wave_cfl,
        max_speed = setup.max_speed,
        covariance_defect = setup.covariance_defect,
        particles = length(particles.weight),
    )
end

# This extraction takes only production observations and frozen clocks.
function _kempic_fit(history)
    fine = filter(s -> _KEMPIC_WINDOW[1] <= s.t <= _KEMPIC_WINDOW[2], history.snapshots)
    ratio = round(Int, _KEMPIC_COARSE_CADENCE / _KEMPIC_DENSE_CADENCE)
    length(fine) >= 8 &&
        first(fine).t == _KEMPIC_WINDOW[1] &&
        last(fine).t == _KEMPIC_WINDOW[2] &&
        ratio * _KEMPIC_DENSE_CADENCE == _KEMPIC_COARSE_CADENCE &&
        all(i -> fine[i+1].t - fine[i].t == _KEMPIC_DENSE_CADENCE, 1:(length(fine)-1)) ||
        error("production fit window is incomplete or sampled unevenly")
    dense = map(s -> s.EL, fine)
    # The coarse series is a separate cadence of the same evolved history.
    coarse = dense[1:ratio:end]
    iszero(rem(length(dense) - 1, ratio)) || error("coarse sampling lost the fit endpoint")
    fine_fit = _fit_mode_history(dense, _KEMPIC_DENSE_CADENCE)
    coarse_fit = _fit_mode_history(coarse, _KEMPIC_COARSE_CADENCE)
    max_phase_step = maximum(2:length(coarse)) do j
        delta = angle(coarse[j]) - angle(coarse[j-1])
        return abs(atan(sin(delta), cos(delta)))
    end
    return (; fine, fine_fit, coarse_fit, max_phase_step)
end

function _kempic_heldout(fit, profile, k, polarization)
    ehat = k / norm(k)
    e_expected = polarization.E - ehat
    e_expected_power = sum(abs2, e_expected)
    b_expected_power = sum(abs2, polarization.B)
    e_expected_power > 1e-12 && b_expected_power > 1e-12 ||
        error("oblique transverse reference amplitude is unresolved")
    power = e_error = b_error = 0.0
    gauss = divB = harmonic = 0.0
    for sample in fit.fine
        power += abs2(sample.EL)
        for c = 1:3
            e_error += abs2(sample.E[c] - sample.EL * (ehat[c] + e_expected[c]))
            b_error += abs2(sample.B[c] - sample.EL * polarization.B[c])
        end
        gauss = max(gauss, abs(im * norm(k) * sample.EL - sample.rho))
        divB = max(divB, abs(sum(c -> k[c] * sample.B[c], 1:3)))
        harmonic = max(harmonic, abs(sample.harmonic_EL))
    end
    return (
        electric_polarization = sqrt(e_error / (power * e_expected_power)),
        magnetic_polarization = sqrt(b_error / (power * b_expected_power)),
        gauss = gauss / (norm(k) * profile.amplitude),
        divB = divB / (norm(k) * profile.amplitude),
        harmonic = harmonic / sqrt(power / length(fit.fine)),
        signal_floor = minimum(s -> abs(s.EL), fit.fine) / profile.amplitude,
    )
end
