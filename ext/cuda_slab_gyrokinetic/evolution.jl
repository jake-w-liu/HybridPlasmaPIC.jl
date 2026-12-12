const _CGK_CONTEXT = "CUDA slab gyrokinetic PIC"
const _CGKQ = Rational{BigInt}
const _CGKFFTArray = CUDA.CuArray{ComplexF64,3,CUDA.DeviceMemory}
const _CGKFields = @NamedTuple{rho::_CHF, phi::_CHF}
const _CGKReport = _CH.SlabGyrokineticFieldReport{Float64}
const _CGKMoments = @NamedTuple{
    parallel_energy::Float64,
    perpendicular_energy::Float64,
    parallel_momentum::Float64,
    polarization_energy::Float64,
    vacuum_energy::Float64,
}
const _CGKPhase = NTuple{4,_CHF}

struct _CGKPopulation
    mu::_CHF
    weight::_CHF
    id::_CHI
    tag::_CHT
    radius::_CHF
end

struct _CGKFourier{F,I}
    source::_CGKFFTArray
    potential::_CGKFFTArray
    forward::F
    inverse::I
    symbol::_CHF
    energy_scale::NTuple{2,_CHF}
    gain::Float64
    min_symbol::Float64
end

struct _CGKWork{F}
    trial::Vector{_CGKPhase}
    rates::Vector{_CGKPhase}
    total::Vector{_CGKPhase}
    charge_bins::_CHStatus
    moment_bins::_CHStatus
    moment_values::_CHF
    fft::F
    dc::_CHF
    measures::NTuple{3,_CHF}
    energies::NTuple{2,_CHF}
end

mutable struct _ResidentCUDASlabGyrokinetic{C,F} <: _CH.CUDASlabGyrokineticPIC
    const configuration::C
    const species::Vector{_CGKPopulation}
    const quadrature::NTuple{2,_CHF}
    const work::_CGKWork{F}
    const maximum_kperp_rho::Float64
    const status::_CHStatus
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    const busy::Threads.Atomic{Bool}
    phase::Vector{_CGKPhase}
    previous::Vector{_CGKPhase}
    candidate::Vector{_CGKPhase}
    fields::_CGKFields
    next_fields::_CGKFields
    time::Float64
    step::Int
    report::_CGKReport
    moments::_CGKMoments
    initial_energy::_CGKQ
    evolution_work::_CGKQ
    last_work::_CGKQ
end

_cgk_phase(N) = ntuple(_ -> _ch_float(N), 4)
_cgk_fields(N) = (rho = _ch_float(N), phi = _ch_float(N))
_cgk_grid(st) = st.configuration.grid
_cgk_population_arrays(p) = (p.mu, p.weight, p.id, p.tag, p.radius)

function _cgk_positive(x, name)
    return _ch_positive(name, _cye_signed(x, name))
end

function _cgk_coeff(x, name)
    value = _CH._from_exact(Float64, x)
    return _ch_positive(name, value)
end

function _cgk_inventory(species)
    Q = _CH._exact_rational
    charge = mass = absolute_charge = zero(_CGKQ)
    numbers = map(species) do p
        number = _CH._exact_float_sum(p.weight)
        charge += Q(p.q) * number
        mass += Q(p.m) * number
        absolute_charge += abs(Q(p.q)) * number
        number
    end
    mass > 0 && absolute_charge > 0 && iszero(charge) || throw(
        ArgumentError(
            "$_CGK_CONTEXT requires exact neutrality and positive ion/electron inventory",
        ),
    )
    return (; number = Tuple(numbers), mass, absolute_charge)
end

function _cgk_configuration(n, L, seeds, B0, epsilon, dt, ring_count, rtol, atol)
    Sys.WORD_SIZE == 64 || throw(ArgumentError("$_CGK_CONTEXT requires a 64-bit host"))
    length(n) == length(L) == 3 &&
        all(x -> x isa Integer && 3 <= x <= _CH_INDEX_LIMIT, n) &&
        L isa NTuple{3,Float64} ||
        throw(ArgumentError("$_CGK_CONTEXT requires three Float64 periodic axes of size ≥3"))
    count = prod(BigInt, n)
    count * _CYP_BINS <= _CH_INDEX_LIMIT ||
        throw(ArgumentError("$_CGK_CONTEXT grid exceeds the signed deposition workspace range"))
    n = map(Int, n)
    meta = _CH.SpectralOperators._fourier_metadata(n, L)
    all(a -> _ch_supported(a) && a > 0, (L..., meta.dx...)) ||
        throw(ArgumentError("$_CGK_CONTEXT domain and cell widths must be positive normal Float64"))
    nring = _CH._require_positive_intlike("gyrokinetic ring count", ring_count)
    3 <= nring <= _CH_INDEX_LIMIT || throw(
        ArgumentError(
            "$_CGK_CONTEXT requires at least three ring points in the device index range",
        ),
    )
    population_counts = Tuple(length(p.weight) for p in seeds)
    all(k -> 0 <= k <= _CH_INDEX_LIMIT, population_counts) &&
        nring * sum(BigInt, population_counts) < (big(1) << 37) || throw(
        ArgumentError(
            "$_CGK_CONTEXT population and ring counts exceed the exact signed bin headroom",
        ),
    )
    B = _cgk_positive(B0, "gyrokinetic B0")
    eps0 = _cgk_positive(epsilon, "gyrokinetic permittivity")
    h = _ch_positive("gyrokinetic dt", _ch_duration(dt))
    _ch_positive("gyrokinetic RK4 closing weight", h / 6)
    rt = _cye_signed(rtol, "gyrokinetic field_rtol")
    at = _cye_signed(atol, "gyrokinetic field_atol")
    0 <= rt < 1 && at >= 0 && (rt > 0 || at > 0) || throw(
        ArgumentError(
            "$_CGK_CONTEXT requires nonnegative field tolerances, rtol < 1 and a positive allowance",
        ),
    )
    factors = map(seeds) do p
        f = _cye_factor(p.q, p.m)
        !iszero(f.q) || throw(ArgumentError("$_CGK_CONTEXT species must be charged"))
        (f.q, f.m, f.qm)
    end
    inventory = _cgk_inventory(seeds)
    Q = _CH._exact_rational
    volume = prod(Q, L)
    cell_volume = volume / count
    chi = _cgk_coeff(inventory.mass / (volume * Q(B)^2), "gyrokinetic polarization")
    grid = (;
        n,
        L,
        dx = meta.dx,
        size = Int(count),
        cell_volume = _cgk_coeff(cell_volume, "gyrokinetic cell volume"),
        ring_volume = _cgk_coeff(nring * cell_volume, "gyrokinetic ring volume"),
    )
    cfg = (;
        grid,
        B,
        permittivity = eps0,
        chi,
        dt = h,
        nring,
        field_rtol = rt,
        field_atol = at,
        factors = Tuple(factors),
        counts = population_counts,
        inventory,
        volume,
        policy = :full_f_kinetic_uniform_guide_tsc_rk4_v1,
    )
    return cfg, meta.kfull, volume
end

function _cgk_phases(n)
    phases = ntuple(_ -> Vector{Float64}(undef, n), 2)
    for t = 0:(n-1)
        s, c = sincospi(2 * (Float64(t) / Float64(n)))
        phases[1][t+1], phases[2][t+1] = c, s
    end
    return map(_ch_device_vector, phases)
end

function _cgk_fourier(cfg, wave, volume)
    grid = cfg.grid
    Q = _CH._exact_rational
    lambda = zeros(Float64, grid.size)
    energy_scale = ntuple(_ -> zeros(Float64, grid.size), 2)
    gain, minimum_symbol = 1.0, Inf
    for (i, I) in enumerate(CartesianIndices(grid.n))
        i == 1 && continue
        x, y, z = ntuple(d -> Q(wave[d][I[d]])^2, 3)
        polarization = Q(cfg.chi) * (x + y)
        vacuum = Q(cfg.permittivity) * (x + y + z)
        a = _cgk_coeff(polarization + vacuum, "gyrokinetic mode symbol")
        lambda[i] = a
        gain, minimum_symbol = max(gain, inv(a)), min(minimum_symbol, a)
        for (k, value) in enumerate((polarization, vacuum))
            factor = _CH._sqrt_from_exact(Float64, volume * value / 2)
            _ch_supported(factor) && (iszero(value) || factor > 0) || throw(
                ArgumentError("$_CGK_CONTEXT spectral energy factor is outside Float64 range"),
            )
            energy_scale[k][i] = factor
        end
    end
    isfinite(gain) || throw(ArgumentError("$_CGK_CONTEXT Fourier inverse gain is not finite"))
    source = _CGKFFTArray(undef, grid.n)
    potential = _CGKFFTArray(undef, grid.n)
    forward = CUDA.cuFFT.plan_fft!(source, (1, 2, 3))
    inverse = CUDA.cuFFT.plan_bfft!(potential, (1, 2, 3))
    return _CGKFourier(
        source,
        potential,
        forward,
        inverse,
        _ch_device_vector(lambda),
        map(_ch_device_vector, energy_scale),
        gain,
        minimum_symbol,
    )
end

function _cgk_seeds(seeds)
    seeds isa AbstractVector &&
        axes(seeds, 1) == Base.OneTo(length(seeds)) &&
        !isempty(seeds) &&
        all(p -> p isa _CH.GyrocentreSet{Float64}, seeds) ||
        throw(ArgumentError("$_CGK_CONTEXT requires ordered Float64 GyrocentreSet seeds"))
    foreach(_CH._sg_population, seeds)
    return _CH.GyrocentreSet{Float64}[p for p in seeds]
end

function _cgk_host_seed_phase(p, L)
    X = ntuple(3) do d
        [_CH._periodic_coordinate(x, 0.0, L[d], L[d]) for x in p.X[d]]
    end
    return (X..., p.vpar)
end

function _cgk_device_population(p, B)
    radius = [_CH._sg_radius(Float64, p.q, p.m, B, mu) for mu in p.mu]
    _ch_host_supported((radius, p.mu, p.weight))
    return _CGKPopulation(
        _ch_device_vector(p.mu),
        _ch_device_vector(p.weight),
        _ch_device_vector(p.id),
        _ch_device_vector(p.tag),
        _ch_device_vector(radius),
    )
end

function _cgk_work(cfg, wave, volume)
    count = cfg.grid.size
    k = collect(cfg.counts)
    return _CGKWork(
        map(_cgk_phase, k),
        map(_cgk_phase, k),
        map(_cgk_phase, k),
        _CHStatus(undef, _CYP_BINS * count),
        _CHStatus(undef, _CYP_BINS * 3),
        _ch_float(3),
        _cgk_fourier(cfg, wave, volume),
        _ch_float(3),
        _ch_vector3(count),
        _cyv_pair(count),
    )
end

function _cgk_storage(st)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("$_CGK_CONTEXT requires nearest rounding and gradual underflow"))
    cfg, w = st.configuration, st.work
    n, cells = cfg.grid.n, cfg.grid.size
    arrays = Any[]
    function add(a, count)
        _ch_leaf(a, count, st.context, st.device)
        isempty(a) || push!(arrays, a)
        return nothing
    end
    for group in (st.phase, st.previous, st.candidate, w.trial, w.rates, w.total)
        length(group) == length(cfg.counts) ||
            throw(ArgumentError("$_CGK_CONTEXT population workspace count differs"))
        for (p, k) in zip(group, cfg.counts), a in p
            add(a, k)
        end
    end
    length(st.species) == length(cfg.counts) ||
        throw(ArgumentError("$_CGK_CONTEXT inventory layout differs"))
    for (p, k) in zip(st.species, cfg.counts), a in _cgk_population_arrays(p)
        add(a, k)
    end
    for a in (
        st.fields...,
        st.next_fields...,
        w.measures...,
        w.energies...,
        w.fft.symbol,
        w.fft.energy_scale...,
    )
        add(a, cells)
    end
    for a in (w.dc, w.moment_values, st.status)
        add(a, 3)
    end
    add(w.charge_bins, _CYP_BINS * cells)
    add(w.moment_bins, _CYP_BINS * 3)
    foreach(a -> add(a, cfg.nring), st.quadrature)
    for a in (w.fft.source, w.fft.potential)
        size(a) == n && CUDA.context(a) == st.context && CUDA.device(a) == st.device ||
            throw(ArgumentError("$_CGK_CONTEXT Fourier buffer binding differs"))
        a.data[]
        push!(arrays, a)
    end
    for plan in (w.fft.forward, w.fft.inverse)
        plan.ctx == st.context &&
            plan.input_size == n &&
            plan.output_size == n &&
            plan.region == (1, 2, 3) &&
            plan.handle != C_NULL ||
            throw(ArgumentError("$_CGK_CONTEXT Fourier plan binding differs"))
    end
    _ch_independent(arrays)
    return nothing
end

function _cgk_operation(f, st)
    Threads.atomic_cas!(st.busy, false, true) == false ||
        throw(ArgumentError("$_CGK_CONTEXT already has an active operation"))
    try
        _cgk_storage(st)
        st.step >= 0 &&
            isequal(st.time, _CH._fixed_step_replayed_time(st.configuration.dt, st.step)) ||
            throw(ArgumentError("$_CGK_CONTEXT clock is outside its completed fixed-step phase"))
        return _cyv_scope(f, st.context, st.stream)
    finally
        Threads.atomic_xchg!(st.busy, false)
    end
end

function _cgk_deposit_charge!(st, rho, phase)
    cfg, bins = st.configuration, st.work.charge_bins
    grid = cfg.grid
    fill!(bins, Int64(0))
    for (p, u, (q, _, _)) in zip(st.species, phase, cfg.factors)
        _ch_launch!(
            st,
            "gyrokinetic ring charge",
            _cgk_deposit!,
            length(p.weight),
            bins,
            st.quadrature,
            (u[1], u[2], u[3]),
            u[4],
            p.mu,
            p.weight,
            p.radius,
            q,
            grid,
        )
    end
    return _ch_launch!(
        st,
        "gyrokinetic stored nodal density",
        _cyp_bins_to_vector!,
        grid.size,
        rho,
        bins,
        grid.size,
        0,
    )
end

function _cgk_fft_input!(st, out, array, gain)
    N = length(array)
    magnitude = maximum(abs, array)
    isfinite(magnitude) || throw(ArgumentError("$_CGK_CONTEXT FFT input must be finite"))
    spectral = _CH.SpectralOperators
    safe = spectral._fft_safe_magnitude(Float64, N, gain)
    scale = spectral._fft_input_scale(magnitude, safe)
    _ch_launch!(st, "gyrokinetic Fourier input", _ch_fft_copy!, N, out, array, scale)
    LinearAlgebra.mul!(out, st.work.fft.forward, out)
    return scale
end

function _cgk_field!(st, fields, phase; measure_energy = true)
    _cgk_deposit_charge!(st, fields.rho, phase)
    cfg, w = st.configuration, st.work
    N, fft = cfg.grid.size, w.fft
    rho_scale = _cgk_fft_input!(st, fft.source, fields.rho, fft.gain)
    _ch_launch!(
        st,
        "gyrokinetic mode inversion",
        _cgk_mode_solve!,
        N,
        fft.potential,
        fft.source,
        fft.symbol,
    )
    LinearAlgebra.mul!(fft.potential, fft.inverse, fft.potential)
    _ch_launch!(
        st,
        "gyrokinetic represented potential",
        _ch_fft_store!,
        N,
        fields.phi,
        fft.potential,
        inv(Float64(N)),
        rho_scale,
    )
    phi_scale = _cgk_fft_input!(st, fft.potential, fields.phi, 1.0)
    _ch_launch!(
        st,
        "gyrokinetic fresh field residual",
        _cgk_field_metrics!,
        N,
        w.measures,
        w.energies,
        w.dc,
        fft.source,
        fft.potential,
        fft.symbol,
        fft.energy_scale,
        rho_scale,
        phi_scale,
        inv(Float64(N)),
        Val(measure_energy),
    )
    defect, source_norm, potential_norm = map(maximum, w.measures)
    dc_real, dc_imag, gauge = Array(w.dc)
    Q = _CH._exact_rational
    tolerance = Q(cfg.field_atol) + Q(cfg.field_rtol) * Q(source_norm)
    gauge_tolerance = Q(cfg.field_atol) / Q(fft.min_symbol) + Q(cfg.field_rtol) * Q(potential_norm)
    Q(defect) <= tolerance && Q(gauge) <= gauge_tolerance || throw(
        ArgumentError(
            "$_CGK_CONTEXT fresh modal field residual or represented gauge exceeds tolerance",
        ),
    )
    absolute_density = cfg.inventory.absolute_charge / cfg.volume
    # The exact inventory is neutral. The represented TSC products,
    # one nodal conversion and FFT reduction contribute to this DC bound.
    dc_bound = Q(128 * eps(Float64)) * (ndigits(N, base = 2) + 1) * absolute_density
    Q(abs(dc_real)) <= dc_bound && Q(abs(dc_imag)) <= dc_bound || throw(
        ArgumentError("$_CGK_CONTEXT deposited charge disagrees with the exact neutral inventory"),
    )
    charge_defect = Q(dc_real) * cfg.volume
    fields_report = (
        defect,
        _CH._from_exact(Float64, tolerance),
        source_norm,
        gauge,
        _CH._from_exact(Float64, gauge_tolerance),
        dc_real,
        dc_imag,
        dc_real,
        _CH._from_exact(Float64, charge_defect),
        0.0,
    )
    all(isfinite, fields_report) ||
        throw(ArgumentError("$_CGK_CONTEXT field report exceeds Float64 range"))
    report = _CGKReport(fields_report..., true)
    energy = measure_energy ? map(sum, w.energies) : (0.0, 0.0)
    isfinite(sum(energy)) && all(>=(0), energy) ||
        throw(ArgumentError("$_CGK_CONTEXT represented field energy is invalid"))
    return report, energy
end

function _cgk_moments(st, phase, field_energy)
    cfg, w = st.configuration, st.work
    fill!(w.moment_bins, Int64(0))
    for (p, u, (_, m, _)) in zip(st.species, phase, cfg.factors)
        _ch_launch!(
            st,
            "gyrokinetic kinetic moments",
            _cgk_particle_metrics!,
            length(p.weight),
            w.moment_bins,
            u[4],
            p.mu,
            p.weight,
            m,
            cfg.B,
        )
    end
    _ch_launch!(
        st,
        "gyrokinetic stored kinetic moments",
        _cyp_bins_to_vector!,
        3,
        w.moment_values,
        w.moment_bins,
        3,
        0,
    )
    parallel, perpendicular, momentum = Array(w.moment_values)
    return _CGKMoments((parallel, perpendicular, momentum, field_energy...))
end

function _cgk_energy(m)
    Q = _CH._exact_rational
    return Q(m.parallel_energy) +
           Q(m.perpendicular_energy) +
           Q(m.polarization_energy) +
           Q(m.vacuum_energy)
end

function _cgk_propose!(st, opening, result, fields; accepted_field = nothing)
    cfg, w = st.configuration, st.work
    initial_report, initial_field_energy = _cgk_field!(st, fields, opening)
    initial = _cgk_moments(st, opening, initial_field_energy)
    if accepted_field !== nothing
        _cgk_compare_fields!(st, fields, accepted_field)
        isequal(initial_report, st.report) && isequal(initial, st.moments) || throw(
            ArgumentError("$_CGK_CONTEXT opening field and moments differ from the accepted phase"),
        )
    end
    for stage = 1:4
        phase = stage == 1 ? opening : w.trial
        stage == 1 || _cgk_field!(st, fields, phase; measure_energy = false)
        output = stage == 4 ? result : w.trial
        tau = stage <= 2 ? cfg.dt / 2 : stage == 3 ? cfg.dt : cfg.dt / 6
        for (p, u, old, next, rate, total, (_, _, qm)) in
            zip(st.species, phase, opening, output, w.rates, w.total, cfg.factors)
            _ch_launch!(
                st,
                "gyrokinetic characteristics",
                _cgk_rates!,
                length(p.weight),
                rate,
                (u[1], u[2], u[3]),
                u[4],
                p.radius,
                st.quadrature,
                fields.phi,
                cfg.grid,
                cfg.B,
                qm,
            )
            _ch_launch!(
                st,
                "gyrokinetic RK4 stage",
                _cgk_rk_stage!,
                length(p.weight),
                next,
                total,
                old,
                rate,
                cfg.grid.L,
                tau,
                stage,
            )
        end
    end
    report, energy = _cgk_field!(st, fields, result)
    return report, _cgk_moments(st, result, energy), initial
end

function _cgk_make_state(cfg, wave, volume, seeds, ctx, dev, stream)
    w = _cgk_work(cfg, wave, volume)
    phase = [map(_ch_device_vector, _cgk_host_seed_phase(p, cfg.grid.L)) for p in seeds]
    prior = map(_cgk_phase, collect(cfg.counts))
    candidate = map(_cgk_phase, collect(cfg.counts))
    species = [_cgk_device_population(p, cfg.B) for p in seeds]
    Q = _CH._exact_rational
    # The physical ordering indicator uses the largest perpendicular full
    # wavenumber and represented ring radius, including even-grid Nyquist.
    k2 = Q(maximum(abs, wave[1]))^2 + Q(maximum(abs, wave[2]))^2
    radius = maximum((maximum(p.radius) for p in species if !isempty(p.radius)); init = 0.0)
    coverage = _CH._sqrt_from_exact(Float64, k2 * Q(radius)^2)
    isfinite(coverage) ||
        throw(ArgumentError("$_CGK_CONTEXT perpendicular spectral coverage is nonfinite"))
    report = _CGKReport(ntuple(_ -> 0.0, 10)..., true)
    moments = _CGKMoments(ntuple(_ -> 0.0, 5))
    return _ResidentCUDASlabGyrokinetic(
        cfg,
        species,
        _cgk_phases(cfg.nring),
        w,
        coverage,
        _CHStatus(undef, 3),
        ctx,
        dev,
        stream,
        Threads.Atomic{Bool}(false),
        phase,
        prior,
        candidate,
        _cgk_fields(cfg.grid.size),
        _cgk_fields(cfg.grid.size),
        0.0,
        0,
        report,
        moments,
        zero(_CGKQ),
        zero(_CGKQ),
        zero(_CGKQ),
    )
end

"""
    cuda_slab_gyrokinetic_pic(n, L, populations; B0, permittivity, dt, nring=16,
                             field_rtol=sqrt(eps(Float64)), field_atol=0)

Construct a synchronized resident CUDA collisionless full-f kinetic slab. Seeds
are ordinary Float64 `GyrocentreSet` records. Their moments and weights are
fixed and the collection is exactly neutral. Both positive and negative species
sample finite physical Larmor rings in a uniform guide. Classical RK4 performs
four self-consistent 3D field solves and a synchronized endpoint solve.
"""
function _CH.cuda_slab_gyrokinetic_pic(
    n::Tuple,
    L::Tuple,
    populations::AbstractVector;
    B0::Real,
    permittivity::Real,
    dt::Real,
    nring = 16,
    field_rtol::Real = sqrt(eps(Float64)),
    field_atol::Real = 0,
)
    seeds = _cgk_seeds(populations)
    cfg, wave, volume =
        _cgk_configuration(n, L, seeds, B0, permittivity, dt, nring, field_rtol, field_atol)
    CUDA.functional() && CUDA.cuFFT.functional() ||
        throw(ArgumentError("$_CGK_CONTEXT requires a functional CUDA device and cuFFT"))
    ctx, dev, stream = CUDA.context(), CUDA.device(), CUDA.CuStream()
    return _cyv_scope(ctx, stream) do
        st = _cgk_make_state(cfg, wave, volume, seeds, ctx, dev, stream)
        _cgk_storage(st)
        for (old, current) in zip(st.previous, st.phase)
            foreach(copyto!, old, current)
        end
        report, energy = _cgk_field!(st, st.fields, st.phase)
        moments = _cgk_moments(st, st.phase, energy)
        initial = _cgk_energy(moments)
        CUDA.synchronize(st.stream)
        st.report, st.moments, st.initial_energy = report, moments, initial
        return st
    end
end

_CH.cuda_slab_gyrokinetic_pic(g::_CH.FourierGrid{3,Float64}, species::AbstractVector; kwargs...) =
    _CH.cuda_slab_gyrokinetic_pic(g.n, g.L, species; kwargs...)

function _CH.step!(st::_ResidentCUDASlabGyrokinetic; dt::Real = st.configuration.dt)
    return _cgk_operation(st) do
        h = _ch_duration(dt, st.configuration.dt)
        iszero(h) && return st
        time, step = _CH._validated_step_clock(st.time, st.step, h)
        report, moments, opening =
            _cgk_propose!(st, st.phase, st.candidate, st.next_fields; accepted_field = st.fields)
        initial = _cgk_energy(opening)
        initial == st.initial_energy + st.evolution_work ||
            throw(ArgumentError("$_CGK_CONTEXT opening kinetic/field ledger differs"))
        change = _cgk_energy(moments) - initial
        work = st.evolution_work + change
        CUDA.synchronize(st.stream)
        st.phase, st.previous, st.candidate = st.candidate, st.phase, st.previous
        st.fields, st.next_fields = st.next_fields, st.fields
        st.time, st.step, st.report, st.moments = time, step, report, moments
        st.evolution_work, st.last_work = work, change
        return st
    end
end

_CH.step!(st::_ResidentCUDASlabGyrokinetic, dt::Real) = _CH.step!(st; dt)

function _CH.slab_gyrokinetic_diagnostics(st::_ResidentCUDASlabGyrokinetic)
    return _cgk_operation(st) do
        return merge(
            (time = st.time, step = st.step, last_dt = iszero(st.step) ? 0.0 : st.configuration.dt),
            st.moments,
            (;
                field_report = st.report,
                maximum_kperp_rho = st.maximum_kperp_rho,
                energy = _cgk_energy(st.moments),
                initial_energy = st.initial_energy,
                evolution_work = st.evolution_work,
                last_work = st.last_work,
                inventory = st.configuration.inventory,
            ),
        )
    end
end

function _CH.init!(st::_ResidentCUDASlabGyrokinetic)
    return _cgk_operation(st) do
        report, field_energy = _cgk_field!(st, st.next_fields, st.phase)
        moments = _cgk_moments(st, st.phase, field_energy)
        initial = _cgk_energy(moments)
        for (target, source) in zip(st.candidate, st.phase)
            foreach(copyto!, target, source)
        end
        CUDA.synchronize(st.stream)
        st.previous, st.candidate = st.candidate, st.previous
        st.fields, st.next_fields = st.next_fields, st.fields
        st.report, st.moments, st.initial_energy = report, moments, initial
        st.evolution_work = st.last_work = zero(_CGKQ)
        st.time, st.step = 0.0, 0
        return st
    end
end
