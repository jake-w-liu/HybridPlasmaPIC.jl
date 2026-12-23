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
    beams = 1024,
    ion_beams = 0,
    amplitude = 1e-3,
    window = (6.0, 22.0),
    dense = 1 / 8,
    coarse = 1 / 2,
)
# The window starts after 3/(k*v_i) and holds just over two periods, so it scales with sqrt(M). An
# amplitude proportional to 1/M keeps the bounce frequency of trapped electrons in proportion to
# the frequency of the wave. Beams at the distance dv amplify roundoff at a rate near k*dv, so the
# longer run has twice as many.
const _ESKD_ACOUSTIC_SHARED = (; n = 192, dt = 1 / 2, dense = 1.0, coarse = 8.0)
const _ESKD_ACOUSTIC_BASES = (
    (;
        ion_mass = 25.0,
        beams = 3072,
        ion_beams = 512,
        amplitude = 1e-4,
        window = (160.0, 360.0),
        _ESKD_ACOUSTIC_SHARED...,
    ),
    (;
        ion_mass = 100.0,
        beams = 6144,
        ion_beams = 1024,
        amplitude = 2.5e-5,
        window = (320.0, 720.0),
        _ESKD_ACOUSTIC_SHARED...,
    ),
)
const _ESKD_ION_MASSES = map(base -> base.ion_mass, _ESKD_ACOUSTIC_BASES)
const _ESKD_Snapshot = @NamedTuple{t::Float64, c::ComplexF64, rho::ComplexF64, harmonic::ComplexF64}

function _eskd_family_profiles(family, mode, ion_mass, temperature_ratio, base)
    more = refinement -> refinement == :particles ? 2 : 1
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
            beams = more(refinement) * base.beams,
            ion_beams = more(refinement) * base.ion_beams,
            amplitude = refinement == :amplitude ? base.amplitude / 2 : base.amplitude,
            duration = base.window[2],
            window_start = base.window[1],
            window_stop = base.window[2],
            dense_cadence = base.dense,
            coarse_cadence = base.coarse,
        ) for direction in (-1, 1) for refinement in _ESKD_REFINEMENTS for
        seed in (refinement == :baseline ? _ESKD_SEEDS : (first(_ESKD_SEEDS),))
    ]
end

function _eskd_profiles()
    langmuir = [
        profile for mode in _ESKD_LANGMUIR_MODES for
        profile in _eskd_family_profiles(:langmuir, mode, 0.0, 0.0, _ESKD_LANGMUIR_BASE)
    ]
    acoustic = [
        profile for base in _ESKD_ACOUSTIC_BASES for profile in _eskd_family_profiles(
            :ion_acoustic,
            _ESKD_ACOUSTIC_MODE,
            base.ion_mass,
            _ESKD_TEMPERATURE_RATIO,
            base,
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
    _eskd_branch_label(p.family, p.mode, p.ion_mass, p.direction) * "_seed$(p.seed)_$(p.refinement)"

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

# A Maxwellian as `count` beams with velocities on one uniform lattice and Gaussian weights that
# sum to one. A uniform lattice integrates the Gaussian with spectral accuracy. A gap in it, such
# as the one between mirrored halves, disturbs waves whose phase speed lies there. The seed shifts
# the lattice and draws the position of every beam within a cell. With one common position all
# beams would meet the edges of the cells together whenever t*dv is a simple fraction of dx.
const _ESKD_LEAST_BEAMS = 16
# The density at the last beam is 2e-11 of that at rest.
const _ESKD_FASTEST_BEAM = 7.0
function _eskd_beams(rng::AbstractRNG, count::Integer)
    count >= _ESKD_LEAST_BEAMS ||
        throw(ArgumentError("a Maxwellian needs at least $_ESKD_LEAST_BEAMS beams"))
    spacing, shift = 2 * _ESKD_FASTEST_BEAM / count, rand(rng)
    speeds = [(j - 1 + shift - count / 2) * spacing for j = 1:count]
    weights = @. exp(-speeds^2 / 2)
    weights ./= sum(weights)
    return (; speeds, weights, offsets = rand(rng, count), spacing)
end

# Every beam has one marker per cell, displaced by xi and given the drift u of its position.
function _eskd_load_species(g, species, beams, moment, amplitude, k)
    n, L = g.n[1], g.L[1]
    particles =
        ParticleSet{1,Float64}(n * length(beams.speeds); q = species.charge, m = species.mass)
    xi, u = amplitude * moment.xi, amplitude * moment.u
    p = 0
    for (speed, weight, offset) in zip(beams.speeds, beams.weights, beams.offsets), i = 1:n
        p += 1
        x0 = (i - 1 + offset) * L / n
        phase = cis(k * x0)
        x = mod(x0 + real(xi * phase), L)
        particles.x[1][p] = x < L ? x : 0.0
        particles.v[1][p] = species.speed * speed + real(u * phase)
        particles.weight[p] = species.density * weight * L / n
    end
    return particles
end

function _eskd_initialize(profile, reference)
    reference.family === profile.family &&
        reference.mode == profile.mode &&
        reference.ion_mass == profile.ion_mass &&
        reference.temperature_ratio == profile.temperature_ratio ||
        throw(ArgumentError("profile and kinetic reference describe different plasmas"))
    beams = length(reference.plasma) == 1 ? (profile.beams,) : (profile.beams, profile.ion_beams)
    profile.n > 0 && all(>=(_ESKD_LEAST_BEAMS), beams) ||
        throw(ArgumentError("profile needs positive cells and enough beams of every species"))
    isfinite(profile.amplitude) && profile.amplitude >= 0 ||
        throw(ArgumentError("profile amplitude must be finite and nonnegative"))
    pole =
        profile.direction == 1 ? reference.forward :
        profile.direction == -1 ? reference.backward :
        throw(ArgumentError("profile direction must be -1 or 1"))
    g = FourierGrid((profile.n,), (_ESKD_BOX_LENGTH,))
    rng = MersenneTwister(profile.seed)
    species = ParticleSet{1,Float64}[]
    spacings = Float64[]
    for (kind, moment, count) in zip(reference.plasma, pole.moments, beams)
        load = _eskd_beams(rng, count)
        push!(species, _eskd_load_species(g, kind, load, moment, profile.amplitude, reference.k))
        push!(spacings, load.spacing * kind.speed)
    end
    # Langmuir electrons see a fixed neutralizing ion charge density 1. The weights of mobile
    # ions and electrons have the same sum up to rounding.
    background = profile.family === :langmuir ? 1.0 : 0.0
    es = ElectrostaticPIC(
        g,
        species;
        background_charge = background,
        neutrality = :require,
        shape = PCS(),
    )
    init_espic!(es, species)
    return (;
        grid = g,
        es,
        species,
        spacings,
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
        setup.spacings,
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

# Free streaming brings the beams of a lattice with the spacing dv back into phase after
# 2*pi/(k*dv). The species with the widest lattice returns first. A frozen gate, never a fit input.
_eskd_recurrence_time(history, k) = 2pi / (k * maximum(history.spacings))
