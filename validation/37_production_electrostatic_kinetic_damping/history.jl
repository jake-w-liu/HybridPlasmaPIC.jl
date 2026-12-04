# Frozen production profiles, quiet loads and raw complex histories. The fit
# extraction below receives measured observations and frozen clocks only.
const _ESKD_SEEDS = (37101, 37103, 37107)
const _ESKD_REFINEMENTS = (:baseline, :grid, :time, :particles, :amplitude)
const _ESKD_LANGMUIR_MODES = (4, 5)
const _ESKD_ACOUSTIC_MODE = 3
const _ESKD_TEMPERATURE_RATIO = 0.1
const _ESKD_LANGMUIR_BASE = (;
    n = 64,
    dt = 1 / 16,
    ppc = 1024,
    amplitude = 0.01,
    duration = 32.0,
    window = (6.0, 22.0),
    dense = 1 / 8,
    coarse = 1 / 2,
)
# (ion mass, duration, fit window); the window starts after >= 3/(k*v_i).
const _ESKD_ACOUSTIC_CLOCKS = ((25.0, 520.0, (160.0, 480.0)), (100.0, 1040.0, (320.0, 960.0)))
const _ESKD_ION_MASSES = map(first, _ESKD_ACOUSTIC_CLOCKS)
const _ESKD_ACOUSTIC_BASE =
    (; n = 64, dt = 1 / 8, ppc = 1024, amplitude = 0.01, dense = 1.0, coarse = 8.0)
const _ESKD_Snapshot = @NamedTuple{t::Float64, c::ComplexF64, rho::ComplexF64, harmonic::ComplexF64}

function _eskd_family_profiles(family, mode, ion_mass, temperature_ratio, base, duration, window)
    return [
        (;
            family,
            mode,
            ion_mass,
            temperature_ratio,
            direction,
            refinement,
            seed,
            n = refinement == :grid ? 2 * base.n : base.n,
            dt = refinement == :time ? base.dt / 2 : base.dt,
            ppc = refinement == :particles ? 2 * base.ppc : base.ppc,
            amplitude = refinement == :amplitude ? base.amplitude / 2 : base.amplitude,
            duration,
            window_start = window[1],
            window_stop = window[2],
            dense_cadence = base.dense,
            coarse_cadence = base.coarse,
        ) for direction in (-1, 1) for refinement in _ESKD_REFINEMENTS for
        seed in (refinement == :baseline ? _ESKD_SEEDS : (first(_ESKD_SEEDS),))
    ]
end

function _eskd_profiles()
    langmuir = [
        profile for mode in _ESKD_LANGMUIR_MODES for profile in _eskd_family_profiles(
            :langmuir,
            mode,
            0.0,
            0.0,
            _ESKD_LANGMUIR_BASE,
            _ESKD_LANGMUIR_BASE.duration,
            _ESKD_LANGMUIR_BASE.window,
        )
    ]
    acoustic = [
        profile for (mass, duration, window) in _ESKD_ACOUSTIC_CLOCKS for
        profile in _eskd_family_profiles(
            :ion_acoustic,
            _ESKD_ACOUSTIC_MODE,
            mass,
            _ESKD_TEMPERATURE_RATIO,
            _ESKD_ACOUSTIC_BASE,
            duration,
            window,
        )
    ]
    return vcat(langmuir, acoustic)
end

function _eskd_plasma_label(family, mode, ion_mass)
    ions = family === :langmuir ? "" : "_M$(round(Int, ion_mass))"
    return "$(family)_m$(mode)$(ions)"
end

_eskd_branch_label(family, mode, ion_mass, direction) =
    _eskd_plasma_label(family, mode, ion_mass) * "_sign$(direction)"

_eskd_label(p) =
    _eskd_branch_label(p.family, p.mode, p.ion_mass, p.direction) *
    "_seed$(p.seed)_$(p.refinement)"

# Integer step counts carry the clock; the collection state has no time field.
function _eskd_clock(profile)
    dt = profile.dt
    isfinite(dt) && dt > 0 ||
        throw(ArgumentError("production timestep must be finite and positive"))
    values = (
        profile.duration,
        profile.dense_cadence,
        profile.coarse_cadence,
        profile.window_start,
        profile.window_stop,
    )
    all(value -> isfinite(value) && value >= 0, values) ||
        throw(ArgumentError("production clock values must be finite and nonnegative"))
    steps, dense, coarse, first_step, last_step = map(value -> round(Int, value / dt), values)
    dense > 0 &&
        coarse > 0 &&
        steps * dt == profile.duration &&
        dense * dt == profile.dense_cadence &&
        coarse * dt == profile.coarse_cadence &&
        first_step * dt == profile.window_start &&
        last_step * dt == profile.window_stop &&
        iszero(rem(steps, dense)) &&
        iszero(rem(coarse, dense)) &&
        iszero(rem(first_step, dense)) &&
        0 <= first_step < last_step <= steps &&
        iszero(rem(last_step - first_step, coarse)) ||
        throw(ArgumentError("production timestep must divide the frozen cadences and windows"))
    return (; steps, dense, coarse, first_step, last_step)
end

_eskd_frac(x) = x - floor(x)

function _eskd_radical_inverse(index::Integer, base::Integer)
    index >= 0 && base >= 2 || throw(ArgumentError("radical inverse needs index >= 0, base >= 2"))
    value, scale, rest = 0.0, 1.0 / base, index
    while rest > 0
        rest, digit = divrem(rest, base)
        value += digit * scale
        scale /= base
    end
    return value
end

# Randomized Hammersley speeds for `count` mirrored pairs: pair j sits at lattice
# point j, u1 uses the base-2 and u2 the base-3 radical inverse of j-1 with
# seeded shifts. u1 is moved to its stratum midpoint (s+1/2)/count so it never
# reaches 0 or 1. The returned one-axis speeds have exact unit second moment up
# to rounding; mirroring makes the marker mean exactly zero.
function _eskd_thermal_pairs(rng::AbstractRNG, count::Integer)
    count >= 16 || throw(ArgumentError("a quiet thermal load needs at least 16 mirrored pairs"))
    shift1, shift2 = rand(rng), rand(rng)
    base = Vector{Float64}(undef, count)
    for j = 1:count
        f1 = _eskd_frac(_eskd_radical_inverse(j - 1, 2) + shift1)
        stratum = min(floor(Int, count * f1), count - 1)
        u1 = (stratum + 0.5) / count
        u2 = _eskd_frac(_eskd_radical_inverse(j - 1, 3) + shift2)
        base[j] = sqrt(-2log(u1)) * cospi(2u2)
    end
    variance = sum(abs2, base) / count
    isfinite(variance) && variance > 0 || error("quiet thermal load has no finite variance")
    base ./= sqrt(variance)
    return base
end

# Markers 2j-1 and 2j share the displaced lattice position and the drift; their
# thermal velocities are +-speed*base[j].
function _eskd_load_species(g, species, base, moment, amplitude, k)
    count = length(base)
    L = g.L[1]
    particles = ParticleSet{1,Float64}(2count; q = species.charge, m = species.mass)
    set_density_weight!(particles, species.density, g)
    xi = amplitude * moment.xi
    u = amplitude * moment.u
    for j = 1:count
        x0 = (j - 0.5) * L / count
        phase = cis(k * x0)
        x = mod(x0 + real(xi * phase), L)
        x < L || (x = 0.0)
        drift = real(u * phase)
        thermal = species.speed * base[j]
        particles.x[1][2j-1] = x
        particles.x[1][2j] = x
        particles.v[1][2j-1] = thermal + drift
        particles.v[1][2j] = -thermal + drift
    end
    return particles
end

function _eskd_initialize(profile, reference)
    reference.family === profile.family &&
        reference.mode == profile.mode &&
        reference.ion_mass == profile.ion_mass &&
        reference.temperature_ratio == profile.temperature_ratio ||
        throw(ArgumentError("profile and kinetic reference describe different plasmas"))
    profile.n > 0 && profile.ppc >= 2 && iseven(profile.ppc) ||
        throw(ArgumentError("profile needs positive cells and an even marker count per cell"))
    isfinite(profile.amplitude) && profile.amplitude >= 0 ||
        throw(ArgumentError("profile amplitude must be finite and nonnegative"))
    pole =
        profile.direction == 1 ? reference.forward :
        profile.direction == -1 ? reference.backward :
        throw(ArgumentError("profile direction must be -1 or 1"))
    count = Base.checked_mul(profile.n, profile.ppc) ÷ 2
    g = FourierGrid((profile.n,), (_ESKD_BOX_LENGTH,))
    rng = MersenneTwister(profile.seed)
    species = ParticleSet{1,Float64}[]
    thermal = Vector{Float64}[]
    for (kind, moment) in zip(reference.plasma, pole.moments)
        base = _eskd_thermal_pairs(rng, count)
        push!(species, _eskd_load_species(g, kind, base, moment, profile.amplitude, reference.k))
        push!(thermal, base)
    end
    # Langmuir electrons see a fixed neutralizing ion charge density 1. Mobile
    # ions use identical weights, so exact neutrality holds without background.
    background = profile.family === :langmuir ? 1.0 : 0.0
    es = ElectrostaticPIC(g, species; background_charge = background, neutrality = :require)
    init_espic!(es, species)
    return (;
        grid = g,
        es,
        species,
        thermal,
        pole,
        field_amplitude = profile.amplitude * abs(pole.E),
    )
end

# Positive-mode coefficients of real fields use 2/n. rho is the physical charge
# density n0 - ne, whose nonzero modes are -ne.
function _eskd_snapshot(es, mode, t)
    g = es.g
    scale = 2 / prod(g.n)
    c = scale * mode_amplitude(es.E[1], g, (mode,))
    rho = -scale * mode_amplitude(es.ne, g, (mode,))
    harmonic = scale * mode_amplitude(es.E[1], g, (2mode,))
    all(isfinite, (c, rho, harmonic)) || error("nonfinite measured production mode")
    return _ESKD_Snapshot((t, c, rho, harmonic))
end

function _eskd_history(path, profile, reference)
    0 < 2 * profile.mode < profile.n / 2 ||
        throw(ArgumentError("the primary and second harmonic must be below spatial Nyquist"))
    clock = _eskd_clock(profile)
    setup = _eskd_initialize(profile, reference)
    es, species = setup.es, setup.species
    snapshots = _ESKD_Snapshot[]
    # Stream the actual prefix even if a later solver step fails.
    open(path, "w") do io
        println(io, "time,c_real,c_imag,rho_real,rho_imag,harmonic_real,harmonic_imag")
        for step = 0:clock.steps
            step > 0 && step_espic!(es, species, profile.dt)
            iszero(rem(step, clock.dense)) || continue
            snapshot = _eskd_snapshot(es, profile.mode, step * profile.dt)
            push!(snapshots, snapshot)
            values = (snapshot.c, snapshot.rho, snapshot.harmonic)
            println(io, join((snapshot.t, (part for z in values for part in reim(z))...), ","))
            flush(io)
        end
    end
    return (;
        snapshots,
        thermal = setup.thermal,
        speeds = [kind.speed for kind in reference.plasma],
        field_amplitude = setup.field_amplitude,
        particles = sum(nparticles, species),
    )
end

# Dense and coarse fits of the same measured coefficient inside the frozen window.
function _eskd_fit(history, profile)
    clock = _eskd_clock(profile)
    fine = filter(s -> profile.window_start <= s.t <= profile.window_stop, history.snapshots)
    ratio = clock.coarse ÷ clock.dense
    length(fine) >= 8 &&
        first(fine).t == profile.window_start &&
        last(fine).t == profile.window_stop &&
        all(i -> fine[i+1].t - fine[i].t == profile.dense_cadence, 1:(length(fine)-1)) &&
        iszero(rem(length(fine) - 1, ratio)) ||
        error("production fit window is incomplete or sampled unevenly")
    dense = [s.c for s in fine]
    coarse = dense[1:ratio:end]
    fine_fit = _fit_mode_history(dense, profile.dense_cadence)
    coarse_fit = _fit_mode_history(coarse, profile.coarse_cadence)
    max_phase_step = maximum(2:length(coarse)) do j
        delta = angle(coarse[j]) - angle(coarse[j-1])
        return abs(atan(sin(delta), cos(delta)))
    end
    return (; fine, fine_fit, coarse_fit, max_phase_step)
end

# Observables left out of the fit: second harmonic and signal floor. `gauss` is
# a solver-consistency check, not held-out physics: E is the spectral Poisson
# solve of the same published ne, so i*k*c_m - rho_m vanishes up to roundoff.
function _eskd_heldout(fit, history, k)
    amplitude = history.field_amplitude
    amplitude > 0 || throw(ArgumentError("held-out observables need a positive field amplitude"))
    power = gauss = harmonic = 0.0
    for sample in fit.fine
        power += abs2(sample.c)
        gauss = max(gauss, abs(im * k * sample.c - sample.rho))
        harmonic = max(harmonic, abs(sample.harmonic))
    end
    return (;
        gauss = gauss / (k * amplitude),
        harmonic = harmonic / sqrt(power / length(fit.fine)),
        signal_floor = minimum(sample -> abs(sample.c), fit.fine) / amplitude,
    )
end

# Mean gap of the loaded speed magnitudes around `resonant_speed`, from the eight
# gaps nearest to it. Inf when no marker reaches the resonant speed.
function _eskd_resonant_spacing(base, speed, resonant_speed)
    magnitudes = sort!(abs.(base) .* speed)
    count = length(magnitudes)
    count >= 9 || throw(ArgumentError("resonant spacing needs at least nine speeds"))
    isfinite(resonant_speed) && resonant_speed >= 0 ||
        throw(ArgumentError("resonant speed must be finite and nonnegative"))
    resonant_speed <= last(magnitudes) || return Inf
    center = searchsortedfirst(magnitudes, resonant_speed)
    high = min(count, max(1, center - 4) + 8)
    low = high - 8
    return (magnitudes[high] - magnitudes[low]) / 8
end

# Free-streaming recurrence 2*pi/(k*dv) at the measured phase speed, using the
# coarsest loaded species. A frozen gate, never a fit input.
function _eskd_recurrence(history, k, omega)
    resonant_speed = abs(omega) / k
    spacing = maximum(
        _eskd_resonant_spacing(base, speed, resonant_speed) for
        (base, speed) in zip(history.thermal, history.speeds)
    )
    return (; resonant_speed, spacing, time = 2pi / (k * spacing))
end
