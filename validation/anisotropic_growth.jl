# Growth of one parallel wave in ions with unequal temperatures, for cases 29 and 30.
#
# Units: n = B0 = d_i = Omega_ci = 1. The background field lies along x, the electrons have no mass
# and an isotropic pressure, and there is no resistivity. A wave has By + i Bz = b exp(i(kx - wt)).

if !isdefined(@__MODULE__, :_parallel_wave_history)
    include(joinpath(@__DIR__, "parallel_wave_history.jl"))
end

# These limits were set before the first run.
const _ANISOTROPIC_LIMITS = (
    growth_relative = 0.02,
    frequency = 0.01,
    response_relative = 0.02,
    residual_rms = 0.02,
    window_difference = 0.01,
    refinement_relative = 0.01,
    fluid_error = 0.2,
    density_error = 1e-6,
)
# Bounds of the fitted part as fractions of the run.
const _ANISOTROPIC_WINDOW = (0.55, 1.0)

"""
    _anisotropic_reference(k, vpar, vperp)

Fastest growing wave of the linear Vlasov equation for a bi-Maxwellian. With the density `F(v)` of
the velocities along the field and `R = (vperp/vpar)^2`, the wave satisfies

    w + k^2 + ∫ F(v) (w - k v + R k v) / (w - k v - 1) dv = 0.

The trapezoidal rule on the real axis converges exponentially for growing waves. `response` is the
ratio of the mean ion velocity to the magnetic field, which is `-(w/k + k)` by Ohm's law.
`fluid_rate` is the growth rate if the pressure followed the double-adiabatic law instead.
"""
function _anisotropic_reference(k, vpar, vperp)
    h = vpar / 200
    velocities = range(-9vpar, 9vpar; step = h)
    R = (vperp / vpar)^2
    function dispersion(w)
        value, slope = complex(w + k^2), complex(1.0)
        for v in velocities
            density = h * exp(-(v / vpar)^2 / 2) / (sqrt(2pi) * vpar)
            numerator, denominator = w - k * v + R * k * v, w - k * v - 1
            value += density * numerator / denominator
            slope += density * (denominator - numerator) / denominator^2
        end
        return value, slope
    end
    # The rule needs a pole well away from the real axis, compared with the spacing k h.
    slowest = 2k * h
    best = complex(0.0)
    for start_frequency = -3:0.25:3, start_rate in (0.1, 0.3, 0.6)
        w = complex(start_frequency, start_rate)
        for _ = 1:60
            value, slope = dispersion(w)
            change = value / slope
            w -= change
            isfinite(w) && imag(w) > slowest || break
            if abs(change) <= 1e-12 * abs(w)
                imag(w) > imag(best) && (best = w)
                break
            end
        end
    end
    imag(best) > slowest || error("no growing wave was found for k=$k, vpar=$vpar, vperp=$vperp")
    fluid = -k^2 / 2 + sqrt(complex(k^4 / 4 + k^2 * (1 - vpar^2 + vperp^2)))
    return (; omega = best, response = -(best / k + k), fluid_rate = imag(fluid))
end

# Equal steps in the velocity along the field with Gaussian weights, and four opposite directions
# across it. The linear wave depends on the velocities across the field only through their mean
# square. The beams come back into phase after the time 2pi/(k dv), which must exceed the run.
# Waves near the mesh limit come back earlier, see the beams as separate streams and amplify the
# rounding noise of the density. More beams weaken this growth.
function _anisotropic_particles(grid, vpar, vperp, positions, beams_per_width)
    velocities = vpar .* ((-6*beams_per_width):(6*beams_per_width)) ./ beams_per_width
    shares = exp.(-(velocities ./ vpar) .^ 2 ./ 2)
    shares ./= sum(shares)
    sites = grid.n[1] * positions
    speed = sqrt(2) * vperp
    directions = ((speed, 0.0), (0.0, speed), (-speed, 0.0), (0.0, -speed))
    particles = ParticleSet{1,Float64}(4 * sites * length(velocities))
    p = 0
    for site = 1:sites, (velocity, share) in zip(velocities, shares), (vy, vz) in directions
        p += 1
        particles.x[1][p] = (site - 0.5) * grid.L[1] / sites
        particles.v[1][p], particles.v[2][p], particles.v[3][p] = velocity, vy, vz
        particles.weight[p] = share * grid.L[1] / (4 * sites)
    end
    return particles
end

function _anisotropic_history(p)
    grid = FourierGrid((p.cells,), (2pi / p.k,))
    particles = _anisotropic_particles(grid, p.vpar, p.vperp, p.positions, p.beams_per_width)
    recurrence = 2pi * p.beams_per_width / (p.k * p.vpar)
    recurrence > 1.2 * p.duration || error("the beams come back into phase during the run")
    state = HybridStepper(
        grid,
        HybridModel(IsothermalElectrons(0.5); η = 0.0),
        CIC(),
        length(particles.weight),
    )
    fill!(state.fields.B[1], 1)
    for j = 1:p.cells
        wave = p.amplitude * cis(p.k * (j - 1) * grid.dx[1])
        state.fields.B[2][j], state.fields.B[3][j] = real(wave), imag(wave)
    end
    init!(state, particles)
    # The Runge-Kutta steps of the field are stable up to 2.8 over the fastest whistler frequency.
    kmax = pi / grid.dx[1]
    whistler = (kmax^2 + sqrt(kmax^4 + 4kmax^2)) / 2
    subcycles = ceil(Int, p.dt * whistler / 2)
    steps = round(Int, p.duration / p.dt)
    steps * p.dt ≈ p.duration || error("the duration must be a whole number of steps")
    history = _sample_parallel_wave!(state, particles, 1, p.dt, steps, subcycles)
    velocity =
        mode_amplitude(state.fields.ui[2], grid, (1,)) +
        im * mode_amplitude(state.fields.ui[3], grid, (1,))
    response = velocity / p.cells / last(history.samples)
    return merge(history, (; response, subcycles, particles = length(particles.weight)))
end

function _anisotropic_profiles(waves; refined)
    profiles = NamedTuple[]
    for (name, vpar, vperp, k, duration) in waves
        base = (;
            name,
            change = :none,
            vpar,
            vperp,
            k,
            duration,
            cells = 32,
            positions = 2,
            beams_per_width = 32,
            dt = 0.02,
            amplitude = 1e-9,
        )
        push!(profiles, base)
        name == refined || continue
        append!(
            profiles,
            (
                merge(base, (; change = :cells, cells = 64)),
                merge(base, (; change = :step, dt = 0.01)),
                merge(base, (; change = :beams, beams_per_width = 64)),
                merge(base, (; change = :positions, positions = 4)),
                merge(base, (; change = :amplitude, amplitude = 1e-10)),
            ),
        )
    end
    return profiles
end

"""
    _anisotropic_growth_rows(artifact_dir, id, waves; refined)

Run every wave `(name, vpar, vperp, k, duration)` and return the rows of its checks. The wave
`refined` is repeated with one numerical setting changed at a time. Histories and fits are written
as `<id>_<wave>_<change>.csv` and `<id>_growth_fits.csv`.
"""
function _anisotropic_growth_rows(artifact_dir, id, waves; refined)
    limits = _ANISOTROPIC_LIMITS
    rows, fits = Tuple[], NamedTuple[]
    baseline = Dict{String,Float64}()
    for p in _anisotropic_profiles(waves; refined)
        label = p.change == :none ? p.name : "$(p.name)_$(p.change)"
        reference = _anisotropic_reference(p.k, p.vpar, p.vperp)
        history = _anisotropic_history(p)
        _write_parallel_wave_csv(joinpath(artifact_dir, "$(id)_$(label).csv"), history)
        window = findall(
            t ->
                _ANISOTROPIC_WINDOW[1] * p.duration <= t <= _ANISOTROPIC_WINDOW[2] * p.duration,
            history.times,
        )
        fit = _fit_mode_history(history.samples[window], p.dt)
        omega, gamma = reim(reference.omega)
        relative(value, expected) = abs(value - expected) / abs(expected)
        small(name, value, limit) = (name, value, 0.0, "absolute", value, limit)
        response_error = relative(history.response, reference.response)
        # The double-adiabatic fluid must miss the measured rate, so the run can tell them apart.
        fluid_error = relative(reference.fluid_rate, fit.gamma)
        fluid_shortfall = max(0.0, limits.fluid_error - fluid_error)
        growth_error = relative(fit.gamma, gamma)
        frequency_error = abs(fit.omega - omega)
        response = abs(history.response), abs(reference.response)
        measured = (
            ("growth_rate", fit.gamma, gamma, "relative", growth_error, limits.growth_relative),
            ("frequency", fit.omega, omega, "absolute", frequency_error, limits.frequency),
            ("ion_response", response..., "relative", response_error, limits.response_relative),
            small("phase_residual", fit.phase_rms, limits.residual_rms),
            small("log_amplitude_residual", fit.logamp_rms, limits.residual_rms),
            small("window_difference", fit.gamma_window_difference, limits.window_difference),
            small("density_error", history.density_error, limits.density_error),
            ("fluid_error", fluid_error, limits.fluid_error, "margin", fluid_shortfall, 0.0),
        )
        append!(rows, (("$(label)_$(row[1])", row[2:end]...) for row in measured))
        if p.change == :none
            baseline[p.name] = fit.gamma
        else
            first_rate = baseline[p.name]
            difference = relative(fit.gamma, first_rate)
            limit = limits.refinement_relative
            push!(
                rows,
                ("$(label)_growth_change", fit.gamma, first_rate, "relative", difference, limit),
            )
        end
        push!(
            fits,
            (;
                p...,
                history.subcycles,
                history.particles,
                fit.gamma,
                gamma_reference = gamma,
                gamma_fluid = reference.fluid_rate,
                fit.gamma_stderr,
                fit.gamma_window_difference,
                fit.omega,
                omega_reference = omega,
                fit.omega_stderr,
                response_real = real(history.response),
                response_imag = imag(history.response),
                response_reference_real = real(reference.response),
                response_reference_imag = imag(reference.response),
                history.density_error,
                final_amplitude = abs(last(history.samples)),
            ),
        )
        # Keep what is finished if a later run fails.
        _write_csv(joinpath(artifact_dir, "$(id)_growth_fits.csv"), keys(first(fits)), fits)
    end
    return rows
end

_write_parallel_wave_csv(path, history) = _write_csv(
    path,
    ("time", "mode_real", "mode_imag"),
    ((t, real(z), imag(z)) for (t, z) in zip(history.times, history.samples)),
)
