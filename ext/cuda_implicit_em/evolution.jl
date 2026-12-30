# Keep the accepted state and its opening intact through rejected proposals.
# A subdivided interval also retains its start for replay and alternates
# between two private outputs. Storage does not grow with the substep count.
const _CPEMReport = @NamedTuple{
    iterations::Int,
    velocity::Float64,
    ampere::Float64,
    faraday::Float64,
    gauss::Float64,
    magnetic_divergence::Float64,
    continuity::Float64,
    work::NTuple{5,Rational{BigInt}},
}
mutable struct _CPEM{T,P,G,C,S,F,W,H} <: _CH.CUDAImplicitEMPICStepper
    const g::G
    const configuration::C
    const dt::T
    const n_sub::Int
    const shape::S
    const species::Vector{P}
    const owners::Tuple{Vararg{P}}
    bindings::Vector{Tuple}
    fields::F
    candidate::F
    opening::F
    interval_opening::Union{Nothing,F}
    alternate::Union{Nothing,F}
    motion::Vector{W}
    const raw::_CHStatus
    const work_digits::_CHStatus
    const fourier::H
    const status::_CHStatus
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    const busy::Threads.Atomic{Bool}
    legacy::Bool
    rounded_sum::Bool
    vacuum_lines::Bool
    relaxation::Float64
    response::Vector{Rational{BigInt}}
    interval::NamedTuple{(:start, :prior, :dt),Tuple{T,Int,T}}
    initialized::Bool
    time::T
    step::Int
    latest::Union{Nothing,_CPEMReport}
end
function _cpem_motion(::Val{D}, T, ps, cycles) where {D}
    n = length(ps.weight)
    pos() = ntuple(_ -> _cx_array(T, (n,)), Val(D))
    vel() = _cx_vectors(T, (n,))
    pair = _cx_offset_buffers(Val(D), n)
    bank() = (; x = pos(), v = vel(), offsets = map(similar, pair.accepted))
    extra = cycles == 1 ? nothing : (; start = bank(), alternate = bank())
    offsets =
        (; pair..., middle = map(similar, pair.accepted), opening = map(similar, pair.accepted))
    return (;
        x = pos(),
        v = vel(),
        xmid = pos(),
        vmid = vel(),
        next = vel(),
        opening = (; x = pos(), v = vel()),
        inventory = (; weight = copy(ps.weight), id = copy(ps.id), tag = copy(ps.tag)),
        offsets,
        extra,
    )
end

_cpem_arrays(f) = (f.E..., f.B..., f.J..., f.Jraw..., f.rho)
function _cpem_storage(s, rows; rebind = false)
    cfg, ctx, dev, n = s.configuration, s.context, s.device, s.g.n
    axes(rows) == axes(s.species) == axes(s.motion) == axes(s.bindings) &&
        length(rows) == length(s.owners) == length(cfg.scalars) ||
        throw(ArgumentError("CUDA implicit EM population layout changed"))
    arrays = Any[]
    for (i, ps) in enumerate(rows)
        ps === s.species[i] === s.owners[i] ||
            throw(ArgumentError("CUDA implicit EM population changed"))
        _cx_check_particles(ps, cfg.scalars[i], ctx, dev)
        leaves = _cx_binding(ps)
        rebind ||
            leaves === s.bindings[i] ||
            throw(ArgumentError("CUDA implicit EM particle leaves changed"))
        append!(arrays, leaves)
        m = s.motion[i]
        offsets = m.offsets
        tails = (offsets.accepted..., offsets.middle..., offsets.opening..., offsets.proposed...)
        if s.n_sub > 1
            for bank in values(m.extra), a in (bank.x..., bank.v..., bank.offsets...)
                _ch_vector_binding(a, rebind ? length(a) : length(ps.weight), ctx, dev)
                push!(arrays, a)
            end
        end
        for a in (
            m.x...,
            m.v...,
            m.xmid...,
            m.vmid...,
            m.next...,
            m.opening.x...,
            m.opening.v...,
            values(m.inventory)...,
            tails...,
        )
            _ch_vector_binding(a, rebind ? length(a) : length(ps.weight), ctx, dev)
            push!(arrays, a)
        end
    end
    _cex_bin_layout(rows, cfg, s.shape)
    sum(ps -> big(length(ps.weight)), rows) * 3 <= big(1) << 38 ||
        throw(ArgumentError("CUDA implicit EM work bin capacity exceeded"))
    w = s.fourier
    if s.n_sub > 1
        for bank in (s.interval_opening, s.alternate), a in _cpem_arrays(bank)
            _cx_check_array(a, n, ctx, dev)
            push!(arrays, a)
        end
    end
    for a in (
        _cpem_arrays(s.fields)...,
        _cpem_arrays(s.candidate)...,
        _cpem_arrays(s.opening)...,
        w.mid.E...,
        w.mid.B...,
    )
        _cx_check_array(a, n, ctx, dev)
        push!(arrays, a)
    end
    for waves in (s.g.k, s.g.k_reference), (a, m) in zip(waves, n)
        _cx_check_array(a, (m,), ctx, dev)
        push!(arrays, a)
    end
    for (a, plan, lanes) in ((w.input, w.forward, 15), (w.output, w.inverse, 9))
        dims = (n..., lanes)
        _cx_check_array(a, dims, ctx, dev)
        plan.ctx == ctx &&
            plan.input_size == dims &&
            plan.output_size == dims &&
            Tuple(plan.region) == ntuple(identity, length(n)) &&
            _cuda_fft_handle_active(plan.handle) ||
            throw(ArgumentError("CUDA implicit EM transform layout or handle changed"))
        push!(arrays, a)
    end
    for (a, len) in (
        (s.status, 9),
        (w.varied, 1),
        (w.dc, 9 * _CYP_BINS),
        (s.raw, _cex_bins(typeof(s.dt)) * prod(n)),
        (s.work_digits, 5 * _CYP_BINS),
    )
        _ch_vector_binding(a, len, ctx, dev)
        push!(arrays, a)
    end
    _ch_independent(arrays)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA implicit EM requires nearest rounding and gradual underflow"))
    return nothing
end

function _cpem_bounded(T, value, name)
    x = _cex_scalar(T, value, name)
    0x1p-80 <= x <= 0x1p80 ||
        throw(ArgumentError("CUDA implicit EM $name outside the admitted interval"))
    return x
end

# A prescribed interval is rounded once to the storage precision.
# The half kick rounds once in Float64, even for Float32 mesh data.
_cpem_variable(cfg) = haskey(cfg, :variable_dt)
_cpem_interval(s) = s.n_sub > 1 || _cpem_variable(s.configuration)
_cpem_fast(h, cycles) = cycles == 1 ? h : _cpem_bounded(typeof(h), h / cycles, "substep")
_cpem_origin(T) = (start = zero(T), prior = 0, dt = zero(T))
function _cpem_kick(q, m, h)
    x = _ces_kick_factor(Float64(q), Float64(m), Float64(h))
    iszero(x) || _cpem_bounded(Float64, abs(x), "half kick")
    return x
end

# Both binary powers bounding a half kick have even significands.
# Thus their two outer half-spacing ties are admissible. Intersect
# the exact preimages with the duration range before rounding inward.
function _cpem_duration_bounds(cfg)
    Q = _CH._exact_rational
    a, b = 0x1p-80, 0x1p80
    lo, hi = Q(a), Q(b)
    for (q, m) in cfg.scalars
        iszero(q) && continue
        ratio = Q(m) / abs(Q(q))
        lo = max(lo, (Q(prevfloat(a)) + Q(a)) * ratio)
        hi = min(hi, (Q(b) + Q(nextfloat(b))) * ratio)
    end
    T = typeof(cfg.dt)
    low = _CH._from_exact(T, lo)
    high = _CH._from_exact(T, hi)
    low = Q(low) < lo ? nextfloat(low) : low
    high = Q(high) > hi ? prevfloat(high) : high
    cycles = get(cfg, :n_sub, 1)
    high = min(high, T(b) / cycles)
    low <= _cpem_fast(cfg.dt, cycles) <= high ||
        throw(ArgumentError("CUDA implicit EM duration range is empty"))
    return (low, high)
end

function _cpem_clock(s, time, step, interval)
    cfg = s.configuration
    _cpem_interval(s) || return _cex_clock(s, time, step)
    T = typeof(s.dt)
    origin = _cpem_origin(T)
    step isa Int && step >= 0 && time isa T && interval isa typeof(origin) ||
        throw(ArgumentError("invalid CUDA implicit EM interval or clock type"))
    if iszero(step)
        isequal(time, zero(T)) && isequal(interval, origin) ||
            throw(ArgumentError("invalid CUDA implicit EM initial clock"))
        return nothing
    end
    start, prior, h = interval
    cycles = s.n_sub
    fast = _cpem_fast(h, cycles)
    prior == step - 1 &&
        prior <= typemax(Int) ÷ cycles &&
        0x1p-80 <= h <= 0x1p80 &&
        isfinite(time) &&
        zero(T) <= start < time &&
        isequal(_CH._fixed_step_replayed_time(fast, cycles, start), time) ||
        throw(ArgumentError("invalid CUDA implicit EM interval"))
    # Count actual clock additions. A positive finite IEEE time has fewer
    # than typemax(Int) distinct predecessors, even in Float64.
    count = prior * cycles
    if !_cpem_variable(cfg)
        h == s.dt && isequal(start, _CH._fixed_step_replayed_time(fast, count)) ||
            throw(ArgumentError("invalid CUDA implicit EM fixed substep history"))
        return nothing
    end
    low, high = cfg.duration_bounds
    low <= fast <= high && (cycles > 1 || _CH._step_clock_interval(time, step, h)) ||
        throw(ArgumentError("invalid CUDA implicit EM duration"))
    # Repeated extrema bound any previously accepted sequence. A
    # strictly advancing clock must still gain a spacing after a stall.
    lower = _CH._fixed_step_replayed_time(low, count, zero(T); saturate = true, lower_bound = true)
    upper = _CH._fixed_step_replayed_time(high, count, zero(T); saturate = true)
    lower <= start <= upper && (prior > 0 || isequal(start, zero(T))) ||
        throw(ArgumentError("impossible CUDA implicit EM opening time"))
    if prior == 1 && cycles > 1
        _CH._substep_first_clock(start, cycles, cfg.duration_bounds) ||
            throw(ArgumentError("impossible CUDA implicit EM first interval"))
    end
    return nothing
end

function _cpem_factors(s, h)
    cfg = s.configuration
    h == _cpem_fast(s.dt, s.n_sub) && return cfg.half_kick, s.relaxation
    _cpem_variable(cfg) || throw(ArgumentError("CUDA implicit EM requires its fixed interval"))
    low, high = cfg.duration_bounds
    low <= h <= high || throw(ArgumentError("CUDA implicit EM interval outside the admitted range"))
    kicks = map(p -> _cpem_kick(p..., h), cfg.scalars)
    return kicks, _cpem_gain(s.response, kicks, h)
end

function _CH.cuda_implicit_empic(
    n::Tuple,
    L::Tuple,
    species;
    dt,
    variable_dt::Bool = false,
    n_sub = 1,
    c = 1,
    shape = _CH.CIC(),
    background_charge = 0,
    mobile = nothing,
    E = nothing,
    B = nothing,
    max_iterations = 40,
    nonlinear_atol = nothing,
    constraint_atol = nothing,
)
    D = length(n)
    1 <= D <= 3 &&
        length(L) == D &&
        all(i -> i isa Integer && 3 <= i <= _CH_INDEX_LIMIT && isodd(i), n) || throw(
        ArgumentError(
            "CUDA implicit EM requires one to three odd periodic axes of at least three nodes",
        ),
    )
    T = typeof(first(L))
    T <: _CXReal && L isa NTuple{D,T} ||
        throw(ArgumentError("CUDA implicit EM requires matching Float32 or Float64 lengths"))
    n = map(Int, n)
    prod(big.(n)) <= fld(_CH_INDEX_LIMIT, _cex_bins(T)) && all(k -> k <= maxintfloat(T), n) ||
        throw(ArgumentError("CUDA implicit EM mesh exceeds the signed bin limit"))
    shape isa Union{_CH.CIC,_CH.TSC,_CH.PCS} ||
        throw(ArgumentError("CUDA implicit EM requires CIC, TSC or PCS"))
    n_sub isa Integer && !(n_sub isa Bool) && 1 <= n_sub <= typemax(Int) ||
        throw(ArgumentError("CUDA implicit EM n_sub must be a positive Int"))
    n_sub = Int(n_sub)
    h = _cpem_bounded(T, dt, "time step")
    fast = _cpem_fast(h, n_sub)
    light = _cpem_bounded(T, c, "light speed")
    bg = _cex_scalar(T, background_charge, "fixed charge")
    tol = _cex_scalar(T, something(nonlinear_atol, 64eps(T)), "nonlinear tolerance")
    limits = _cex_scalar(T, something(constraint_atol, 256eps(T)), "constraint tolerance")
    tol >= 0 &&
        limits >= 0 &&
        max_iterations isa Integer &&
        !(max_iterations isa Bool) &&
        1 <= max_iterations <= typemax(Int) ||
        throw(ArgumentError("invalid CUDA implicit EM solver controls"))
    P = _CXParticle{D,T}
    source = species isa _CH.ParticleSet ? [species] : species
    source isa AbstractVector &&
        axes(source, 1) == Base.OneTo(length(source)) &&
        !isempty(source) &&
        all(p -> p isa P, source) || throw(
        ArgumentError(
            "CUDA implicit EM requires device particles of matching dimension and precision",
        ),
    )
    rows = P[p for p in source]
    flags = mobile === nothing ? ntuple(_ -> true, length(rows)) : Tuple(mobile)
    length(flags) == length(rows) && all(x -> x isa Bool, flags) ||
        throw(ArgumentError("invalid CUDA implicit EM mobility mask"))
    ctx, dev = CUDA.context(rows[1].weight), CUDA.device(rows[1].weight)
    leaves = Any[]
    for p in rows
        _cx_check_particles(p, (p.q, p.m), ctx, dev)
        append!(leaves, _cx_binding(p))
    end
    for seed in (E, B)
        seed === nothing && continue
        seed isa NTuple{3,CUDA.CuArray{T,D,CUDA.DeviceMemory}} ||
            throw(ArgumentError("invalid CUDA implicit EM field seed"))
        foreach(a -> _cx_check_array(a, n, ctx, dev), seed)
        append!(leaves, seed)
    end
    _ch_independent(leaves)
    foreach(x -> _cx_normal(x, "domain length"), L)
    m = _CH.SpectralOperators._fourier_metadata(n, L)
    foreach(x -> _cx_normal(x, "cell spacing"), m.dx)
    for a in m.kvec, k in a
        iszero(k) || _cpem_bounded(T, abs(k), "wave number")
    end
    volume = _cx_normal(_cx_cell_volume(m.dx), "cell volume")
    kicks = map(ps -> _cpem_kick(ps.q, ps.m, fast), rows)
    cfg = (;
        n,
        L,
        dx = m.dx,
        dt = h,
        c = light,
        background_charge = bg,
        mobile = flags,
        scalars = Tuple((ps.q, ps.m) for ps in rows),
        half_kick = Tuple(kicks),
        shape = nameof(typeof(shape)),
        charge_sum = :signed_bins_v1,
        max_iterations = Int(max_iterations),
        nonlinear_atol = tol,
        constraint_atol = limits,
    )
    cfg = merge(cfg, (; particle_coordinates = :compensated))
    n_sub > 1 && (cfg = (; cfg..., n_sub))
    if variable_dt
        cfg = (; cfg..., variable_dt, duration_bounds = _cpem_duration_bounds(cfg))
    end
    _cex_bin_layout(rows, cfg, shape)
    CUDA.functional() && CUDA.cuFFT.functional() ||
        throw(ArgumentError("CUDA implicit EM requires CUDA and cuFFT"))
    CUDA.context()
    CUDA.stream()
    return CUDA.context!(ctx) do
        stream = CUDA.CuStream()
        _ch_scope(ctx, stream) do
            k = map(a -> _CXVector{T}(a), m.kvec)
            g = (; n, L, dx = m.dx, volume, k, k_reference = map(copy, k))
            f = _cpem_field_storage(T, n)
            foreach(a -> fill!(a, zero(T)), _cpem_arrays(f))
            E === nothing || foreach(copyto!, f.E, E)
            B === nothing || foreach(copyto!, f.B, B)
            motion = [_cpem_motion(Val(D), T, p, n_sub) for p in rows]
            st = _CPEM(
                g,
                cfg,
                h,
                n_sub,
                shape,
                rows,
                Tuple(rows),
                Tuple[_cx_binding(p) for p in rows],
                f,
                _cpem_field_storage(T, n),
                _cpem_field_storage(T, n),
                n_sub == 1 ? nothing : _cpem_field_storage(T, n),
                n_sub == 1 ? nothing : _cpem_field_storage(T, n),
                motion,
                _CHStatus(undef, _cex_bins(T) * prod(n)),
                _CHStatus(undef, 5 * _CYP_BINS),
                _cpem_spectral_workspace(n, T),
                _CHStatus(undef, 9),
                ctx,
                dev,
                stream,
                Threads.Atomic{Bool}(false),
                false,
                false,
                false,
                1.0,
                Rational{BigInt}[],
                _cpem_origin(T),
                false,
                zero(T),
                0,
                nothing,
            )
            _cpem_storage(st, rows)
            CUDA.synchronize(stream)
            return st
        end
    end
end

# A device array can retain its identity while a caller changes its
# contents. The marker inventory is fixed until reinitialization or load.
function _cpem_inventory!(status, live, bound, count)
    p = _ch_index()
    if p <= count
        @inbounds begin
            isequal(live.weight[p], bound.weight[p]) &&
                live.id[p] == bound.id[p] &&
                live.tag[p] == bound.tag[p] || _ch_flag!(status, 1, p, 8)
        end
    end
    return nothing
end

function _cpem_particles(s, rows, motion, primed; synchronize = true)
    label = "implicit EM opening particles"
    fill!(s.status, 0)
    # Both the solve and its residual use k. Compare against the original
    # grid on device before using those operators to certify a step.
    for (a, b) in zip(s.g.k, s.g.k_reference)
        _ch_enqueue!(s, label, _cye_replay_fields!, length(a), (a,), (b,))
    end
    for (ps, w) in zip(rows, motion)
        off = w.offsets.accepted
        _ch_enqueue!(
            s,
            label,
            _cx_particles!,
            length(ps.weight),
            ps.x,
            ps.v,
            ps.weight,
            s.g.L,
            off,
            primed,
        )
        _ch_enqueue!(
            s,
            label,
            _cpem_inventory!,
            length(ps.weight),
            (; ps.weight, ps.id, ps.tag),
            w.inventory,
        )
    end
    synchronize && _ch_status!(s.status, s.stream, label)
    return nothing
end

function _cpem_constraints(s; trial = false, endpoint = nothing, retry = false, pair = false)
    CUDA.synchronize(s.stream)
    data = Array(s.status)
    _ch_check_status(data, "implicit EM field certificate")
    velocity = reinterpret(Float64, data[4])
    e, b, g, d, r = ntuple(i -> reinterpret(Float64, data[i+4]), Val(5))
    all(isfinite, (velocity, e, b, g, d, r)) ||
        throw(ArgumentError("nonfinite CUDA implicit EM field certificate"))
    trial && abs(velocity) > s.configuration.nonlinear_atol && return nothing
    limit = s.configuration.nonlinear_atol
    if endpoint !== nothing && (pair || data[3] == -1)
        opening, f, h, c2 = endpoint
        fill!(s.status, 0)
        if pair
            _ch_enqueue!(
                s,
                "Maxwell single-pair bounds",
                _cpem_pair_defects!,
                length(f.rho),
                (opening.E..., opening.B..., f.E..., f.B...),
                f.J,
                opening.rho,
                f.rho,
                s.g.k,
                h,
                c2,
            )
        else
            _cpem_check!(s, s.fourier, opening, f, h, c2; line_curls = true)
        end
        line_result = _cpem_constraints(s; retry)
        line_result === nothing && return nothing
        ampere, faraday, gauss, divB, continuity = line_result
        if pair
            atol = s.configuration.constraint_atol
            r > atol && (r = continuity)
            if max(g, d) > atol
                g, d = gauss, divB
            end
        end
        # Preserve a passing receipt for exact replay. Historical mean
        # checks also use the Ampere slot and must remain binding.
        if max(e, b) > limit && !s.legacy && !s.rounded_sum
            e, b = ampere, faraday
        end
    end
    if max(e, b) > limit
        retry && return nothing
        throw(ArgumentError("CUDA implicit EM Maxwell residual exceeds tolerance"))
    end
    atol = s.configuration.constraint_atol
    if endpoint !== nothing && !pair && signbit(velocity)
        # Remove large offsets before taking the three divergences.
        # Retain the original receipt for exact replay when both
        # checks pass. The Maxwell rows were checked independently.
        opening, f, h = endpoint
        fill!(s.status, 0)
        _cpem_check!(s, s.fourier, opening, f, h, nothing)
        centered = _cpem_constraints(s; retry)
        centered === nothing && return nothing
        _, _, gauss, divB, continuity = centered
        r > atol && (r = continuity)
        if max(g, d) > atol
            g, d = gauss, divB
        end
    end
    if max(g, d, r) > atol
        retry && return nothing
        throw(ArgumentError("CUDA implicit EM constraint residual exceeds tolerance"))
    end
    # Preserve the first pass's work mask across any extra field checks.
    trial && return e, b, g, d, r, data[2]
    return e, b, g, d, r
end

# Empty charged populations and neutral tracers cannot contribute
# either current. Keep nonempty charged tracers on the usual path to
# validate both cloud stencils, including for zero statistical weight.
function _cpem_static_sources(s, rows)
    for (i, ps) in enumerate(rows)
        s.configuration.mobile[i] && !isempty(ps.weight) && !iszero(ps.q) && return false
    end
    return true
end

# A small longitudinal edit can satisfy the Maxwell update tolerance
# after projection while its derivative exceeds the opening constraint.
# Check the same integer-time state required for last-interval replay.
function _cpem_opening_values!(
    status,
    rho,
    deposited,
    fields,
    no_current,
    prior,
    previous,
    mid,
    count,
)
    i = _ch_index()
    if i <= count
        @inbounds begin
            isequal(rho[i], deposited[i]) && (!no_current || isequal(rho[i], prior[i])) ||
                _ch_flag!(status, 5, i, 3)
            for d in eachindex(fields)
                x = fields[d][i]
                _ch_supported(x) && (!no_current || d <= 6 || iszero(x)) ||
                    _ch_flag!(status, 8, i, d)
                if previous !== nothing && d <= 6
                    y = previous[d][i]
                    _ch_supported(y) || _ch_flag!(status, 8, i, d)
                    m = (Float64(x) + Float64(y)) / 2
                    mid[d][i] = _cpem_store(status, m, typeof(x), i, d)
                end
            end
        end
    end
    return nothing
end

function _cpem_opening!(s, rows, initial)
    # The scatter bounds its stencil before indexing and rejects unsupported
    # factors. Keep the first particle error until the field certificate.
    _cpem_particles(s, rows, s.motion, !initial; synchronize = false)
    # Deposit into scratch so the comparison and the field constraints
    # share one status transfer. No accepted array is a kernel output.
    empty_sources = all(ps -> isempty(ps.weight) || iszero(ps.q), rows)
    if empty_sources && iszero(s.configuration.background_charge)
        fill!(s.candidate.rho, zero(s.dt))
    else
        positions = map((ps, m) -> _cx_chart(s, ps.x, m, :accepted), rows, s.motion)
        _cex_signed_scatter!(s, s.candidate, rows, positions, false, nothing; reset_status = false)
    end
    f = s.fields
    # Rebuild the stored midpoint after any number of failed proposals.
    # A fresh checkpoint replay has no preceding interval to validate.
    report = s.latest
    no_current = initial || empty_sources || _cpem_static_sources(s, rows)
    if no_current && report !== nothing
        all(iszero, report.work[1:4]) ||
            throw(ArgumentError("CUDA implicit EM particle or grid work without moving charges"))
    end
    opening = report === nothing ? f : s.opening
    previous = report === nothing ? nothing : (opening.E..., opening.B...)
    mid = s.fourier.mid
    _ch_enqueue!(
        s,
        "implicit EM opening",
        _cpem_opening_values!,
        length(f.rho),
        f.rho,
        s.candidate.rho,
        (f.E..., f.B..., f.J..., f.Jraw...),
        no_current,
        opening.rho,
        previous,
        (mid.E..., mid.B...),
    )
    duration = _cpem_interval(s) ? s.interval.dt : s.dt
    h = report === nothing ? 0.0 : Float64(_cpem_fast(duration, s.n_sub))
    residuals = _cpem_certificate!(s, opening, f, h, Float64(s.configuration.c)^2)
    if report !== nothing
        (; ampere, faraday, gauss, magnetic_divergence, continuity) = report
        isequal(residuals, (ampere, faraday, gauss, magnetic_divergence, continuity)) ||
            throw(ArgumentError("CUDA implicit EM field residuals differ from the solve report"))
    end
    return nothing
end

function _cpem_boundary(s, rows)
    s.initialized || throw(ArgumentError("CUDA implicit EM is not initialized"))
    _cpem_clock(s, s.time, s.step, s.interval)
    (s.latest === nothing) == iszero(s.step) ||
        throw(ArgumentError("CUDA implicit EM receipt differs from clock"))
    0.5 <= s.relaxation <= 1.0 || throw(ArgumentError("CUDA implicit EM response out of range"))
    _cpem_storage(s, rows)
    return _cpem_opening!(s, rows, iszero(s.step))
end

function _CH.init!(s::_CPEM{T}, rows::AbstractVector = s.species) where {T}
    _ces_acquire(s)
    try
        motion, bindings, relaxation, response = _ces_scope(s) do
            _cpem_storage(s, rows; rebind = true)
            m = [_cpem_motion(Val(length(s.g.n)), T, ps, s.n_sub) for ps in rows]
            _cpem_particles(s, rows, m, false)
            positions = map((ps, w) -> _cx_chart(s, ps.x, w, :accepted), rows, m)
            f = s.candidate
            _cex_signed_scatter!(s, f, rows, positions, false, nothing)
            foreach(a -> fill!(a, zero(T)), f.Jraw)
            # A zero-duration projection reads only the seed E and B.
            seed = (; s.fields.E, s.fields.B, f.rho)
            c2 = Float64(s.configuration.c)^2
            _cpem_solve!(s, s.fourier, seed, f, 0.0, c2)
            _cpem_certificate!(s, seed, f, 0.0, c2)
            (m, Tuple[_cx_binding(ps) for ps in rows], _cpem_relaxation(s, rows)...)
        end
        s.fields, s.candidate = s.candidate, s.fields
        s.motion, s.bindings, s.relaxation = motion, bindings, relaxation
        s.response = response
        s.interval = _cpem_origin(T)
        s.legacy = false
        s.rounded_sum = false
        s.vacuum_lines = false
        s.step = 0
        s.time = zero(T)
        s.latest = nothing
        s.initialized = true
        return s
    finally
        _ces_release(s)
    end
end

_cpem_trial(w, first) = first ? w.v : w.next
function _cpem_paths!(s, first, initial, dt, active)
    label = "implicit EM midpoint orbit"
    fill!(s.status, 0)
    for (i, (ps, w)) in enumerate(zip(active.species, active.motion))
        trial = _cpem_trial(w, first)
        s.configuration.mobile[i] || continue
        r = w.offsets
        mid = (; x = w.xmid, v = w.vmid, offsets = (; r.accepted, proposed = r.middle))
        out = (; w.x, offsets = (; r.accepted, r.proposed))
        _ch_enqueue!(
            s,
            label,
            _cpem_drift!,
            length(ps.weight),
            mid,
            out,
            ps.x,
            ps.v,
            trial,
            initial,
            dt,
            s.g.L,
        )
    end
    # Both compensated paths write a bounded coordinate even on
    # failure. Keep the first error until the prediction is checked.
    return nothing
end

function _cpem_sources!(s, midpoints, positions, active)
    f, g, c = active.candidate, s.g, s.configuration
    if _cpem_static_sources(s, active.species)
        # The opening charge was independently verified. Stationary
        # positions cannot change, and no mobile population can deposit.
        copyto!(f.rho, active.fields.rho)
        foreach(a -> fill!(a, zero(s.dt)), f.Jraw)
        return nothing
    end
    _cex_signed_scatter!(s, f, active.species, positions, false, nothing; reset_status = false)
    label = "implicit EM current"
    for d = 1:3
        fill!(s.raw, Int64(0))
        for (i, (ps, w, x)) in enumerate(zip(active.species, active.motion, midpoints))
            c.mobile[i] && !iszero(ps.q) || continue
            _ch_enqueue!(
                s,
                label,
                _cpem_current!,
                length(ps.weight),
                s.raw,
                x,
                w.vmid[d],
                ps.weight,
                ps.q,
                g.volume,
                g.dx,
                g.n,
                s.shape,
            )
        end
        _ch_enqueue!(s, label, _cex_bin_finish!, length(f.rho), f.Jraw[d], s.raw, false)
    end
    return nothing
end

# Only a restored schema 1 run uses the original proposal map.
function _cpem_legacy_relaxation(cfg)
    length(cfg.scalars) == 1 || return 1.0
    diagonal = -Float64(cfg.background_charge) * (Float64(cfg.dt) / 2 * only(cfg.half_kick))
    return inv(1 + clamp(diagonal, 0.0, 1.0))
end

# For a uniform field the midpoint current has response (h/2) 峉 n q簡/m.
# Opposite charges add here, even when their equilibrium charge cancels.
# Sum the validated weights once per inventory, reusing the work bins.
function _cpem_weights!(status, digits, weight, slot, count)
    p = _ch_index()
    if p <= count
        @inbounds _cyp_bin_add!(digits, 5, slot, Float64(weight[p]))
    end
    return nothing
end

function _cpem_relaxation(s, rows)
    c, bins = s.configuration, s.work_digits
    Q = _CH._exact_rational
    response = Vector{Rational{BigInt}}(undef, length(rows))
    volume = prod(s.g.n) * Q(s.g.volume)
    for batch in Iterators.partition(eachindex(rows), 5)
        fill!(bins, 0)
        for (slot, i) in enumerate(batch)
            w = rows[i].weight
            c.mobile[i] && !iszero(rows[i].q) || continue
            _ch_enqueue!(s, "implicit EM weights", _cpem_weights!, length(w), bins, w, slot)
        end
        digits = Array(bins)
        for (slot, i) in enumerate(batch)
            response[i] = _ciy_digit_sum(digits, slot, 5) * Q(rows[i].q) / volume
        end
    end
    return _cpem_gain(response, c.half_kick, _cpem_fast(c.dt, s.n_sub)), response
end

# Only coefficients change between durations. The marker inventory is
# fixed until initialization or load, so no new weight transfer is needed.
function _cpem_gain(response, kicks, h)
    Q = _CH._exact_rational
    diagonal = (Q(h) / 2) * sum(i -> response[i] * Q(kicks[i]), eachindex(response))
    return _CH._from_exact(Float64, inv(1 + min(diagonal, one(diagonal))))
end

function _cpem_prediction!(s, first, midpoints, kicks, gain, active; retry = false)
    g, c, mid = s.g, s.configuration, s.fourier.mid
    for (i, (ps, w, x)) in enumerate(zip(active.species, active.motion, midpoints))
        c.mobile[i] || continue
        _ch_enqueue!(
            s,
            "implicit EM velocity",
            _cpem_predict!,
            length(ps.weight),
            _cpem_trial(w, !first),
            _cpem_trial(w, first),
            ps.v,
            x,
            mid.E,
            mid.B,
            kicks[i],
            gain,
            g.dx,
            g.n,
            s.shape,
        )
    end
    CUDA.synchronize(s.stream)
    data = Array(s.status)
    _ch_check_status(data, "implicit EM particle and field trial")
    retry && !iszero(data[4]) && return nothing
    return reinterpret(Float64, data[4])
end

# Only a provisional fixed point needs a second gather. Share the field
# status transfer and preserve the rounded prediction receipt on success.
function _cpem_endpoint_forces!(s, first, midpoints, kicks, active)
    g, c = s.g, s.configuration
    opening = (active.fields.E..., active.fields.B...)
    closing = (active.candidate.E..., active.candidate.B...)
    for (i, (ps, w, x)) in enumerate(zip(active.species, active.motion, midpoints))
        c.mobile[i] && !iszero(kicks[i]) || continue
        _ch_enqueue!(
            s,
            "implicit EM endpoint Lorentz balance",
            _cpem_endpoint_force!,
            length(ps.weight),
            ps.v,
            _cpem_trial(w, first),
            x,
            opening,
            closing,
            kicks[i],
            g.dx,
            g.n,
            s.shape,
        )
    end
    return nothing
end

# The endpoint force kernel has completed on this stream when the
# work kernels read its residual. They leave unconverged trials alone.
function _cpem_enqueue_work!(s, first, midpoints, h, c2, active = s)
    tolerance = Float64(s.configuration.nonlinear_atol)
    g, mid, f = s.g, s.fourier.mid, active.candidate
    digits = s.work_digits
    fill!(digits, 0)
    for (i, (ps, m, x)) in enumerate(zip(active.species, active.motion, midpoints))
        s.configuration.mobile[i] && !iszero(ps.q) || continue
        _ch_enqueue!(
            s,
            "implicit EM particle work",
            _cpem_particle_work!,
            length(ps.weight),
            tolerance,
            digits,
            x,
            ps.v,
            _cpem_trial(m, first),
            m.vmid,
            ps.weight,
            Float64(ps.m),
            Float64(ps.q),
            h,
            mid.E,
            g.dx,
            g.n,
            s.shape,
        )
    end
    _ch_enqueue!(
        s,
        "implicit EM field work",
        _cpem_grid_work!,
        length(f.rho),
        tolerance,
        digits,
        active.fields.E,
        active.fields.B,
        f.E,
        f.B,
        mid.E,
        f.Jraw,
        f.J,
        h,
        c2,
        Float64(g.volume),
    )
    return nothing
end

# A schema 1 receipt records curls of the rounded midpoint fields. Preserve
# that exact replay comparison and independently require the endpoint
# residuals to pass. Both passes must meet the same tolerances.
function _cpem_certificate!(s, opening, f, h, c2; trial = false, retry = false)
    c2 = _cpem_speed_square(s.configuration.c, c2, s.configuration.nonlinear_atol)
    pair = all(==(3), s.configuration.n)
    legacy = s.legacy && !iszero(h)
    digits = trial ? s.work_digits : nothing
    _cpem_check!(s, s.fourier, opening, f, h, c2, legacy; digits)
    endpoint = iszero(h) && !pair ? nothing : (opening, f, h, c2)
    report = _cpem_constraints(s; trial, endpoint, retry, pair)
    if legacy && report !== nothing
        _cpem_check!(s, s.fourier, opening, f, h, c2)
        _cpem_constraints(s; endpoint, pair)
    end
    return report
end

# In the (E,cB) norm each vacuum midpoint mode has contraction
# |h c k| / 2. At a small squared contraction a first Picard iterate
# can meet the complete endpoint test without a coupled inverse.
function _cpem_wave_scale(cfg)
    k2, low = 0.0, Inf
    for d in eachindex(cfg.n)
        fundamental = 2pi / Float64(cfg.L[d])
        k2 += ((cfg.n[d] ÷ 2) * fundamental)^2
        low = min(low, fundamental)
    end
    return sqrt(k2), low
end

function _cpem_vacuum_order(s, h)
    cfg = s.configuration
    !s.legacy && !s.rounded_sum && iszero(cfg.background_charge) || return 0
    all(p -> isempty(p.weight) || iszero(p.q), s.species) || return 0
    high, low = _cpem_wave_scale(cfg)
    (Float64(h) * Float64(cfg.c) * high)^2 <= 4sqrt(eps(typeof(h))) || return 0
    # If the wave scales span all binary64 significand bits, a single
    # transformed component can lose a whole line even in a passing
    # proposal. Differentiate each line separately from the outset.
    low <= eps(Float64) * high && return 1
    return cfg.max_iterations >= 2 ? 2 : 0
end

function _cpem_propose!(s, dt, active, kicks, gain, lines = 0)
    cfg = s.configuration
    pair = all(==(3), cfg.n)
    midpoints = map(w -> _cx_chart(s, w.xmid, w, :middle), active.motion)
    positions = map(eachindex(active.motion)) do i
        m = active.motion[i]
        cfg.mobile[i] ? _cx_chart(s, m.x, m, :proposed) :
        _cx_chart(s, active.species[i].x, m, :accepted)
    end
    h = Float64(dt)
    c2 = Float64(cfg.c)^2
    for i = 1:cfg.max_iterations
        first = isodd(i)
        _cpem_paths!(s, first, i == 1, dt, active)
        _cpem_sources!(s, midpoints, positions, active)
        retry = lines != 0 && i == 1 && cfg.max_iterations >= 2
        coupled = lines != i
        if !coupled
            # Neutral tracers have zero velocity residual. Before
            # choosing a line estimate for the first trial, compare its
            # feedback with the budget. The spectral curl has 2-norm at
            # most kmax, and a three-vector on N cells has 2-norm at
            # most sqrt(3N) times its largest component.
            screen = if i == 1
                high, _ = _cpem_wave_scale(cfg)
                gain_bound = h * high * sqrt(3.0 * prod(cfg.n)) / 2
                (; gain = gain_bound, half = Float64(cfg.nonlinear_atol) / 2)
            end
            _cpem_vacuum_step!(s, s.fourier, active.fields, active.candidate, h, c2, screen, pair)
            velocity = _cpem_prediction!(s, first, midpoints, kicks, gain, active; retry = i == 1)
            if velocity === nothing
                # The estimate was unsuitable. Assemble the first trial
                # with the inverse, even for a single iteration budget.
                fill!(s.status, 0)
                lines = 2
                coupled = true
            end
        end
        if coupled
            _cpem_solve!(
                s,
                s.fourier,
                active.fields,
                active.candidate,
                h,
                c2,
                s.legacy,
                s.rounded_sum;
                retry,
            )
            velocity = _cpem_prediction!(s, first, midpoints, kicks, gain, active; retry)
            velocity === nothing && continue
        end
        velocity <= cfg.nonlinear_atol || continue
        # A second proposal consumes an iteration and must pass
        # every independent force, field and work check again.
        # Publish the velocity that generated the accepted sources. The
        # prediction serves only as the independent velocity residual.
        _cpem_endpoint_forces!(s, first, midpoints, kicks, active)
        # The five signed work bins are disjoint from the FFT workspace.
        # Reuse the certificate status read before copying any work back.
        _cpem_enqueue_work!(s, first, midpoints, h, c2, active)
        residuals =
            _cpem_certificate!(s, active.fields, active.candidate, h, c2; trial = true, retry)
        residuals === nothing && continue
        ampere, faraday, gauss, magnetic_divergence, continuity, mask = residuals
        report =
            (; iterations = i, velocity, ampere, faraday, gauss, magnetic_divergence, continuity)
        return report, mask
    end
    throw(ArgumentError("CUDA implicit EM iteration limit"))
end

function _cpem_stage(s, active, latest, cycle)
    first = isodd(latest.iterations)
    rows = similar(s.species)
    bindings = cycle == s.n_sub ? similar(s.bindings) : nothing
    motion = similar(s.motion)
    D, T = length(s.g.n), typeof(s.dt)
    for (i, (ps, m)) in enumerate(zip(active.species, active.motion))
        # Stationary charges use their opening coordinates throughout
        # the iteration. Copy the accepted endpoint for the next solve.
        if !s.configuration.mobile[i]
            foreach(copyto!, m.x, ps.x)
            foreach(copyto!, _cpem_trial(m, first), ps.v)
            foreach(copyto!, m.offsets.proposed, m.offsets.accepted)
        end
        p = _CH.ParticleSet{D,T}(m.x, _cpem_trial(m, first), ps.weight, ps.id, ps.tag, ps.q, ps.m)
        rows[i] = p
        bindings === nothing || (bindings[i] = _cx_binding(p))
        off = m.offsets
        # On the first internal transition use the second output bank.
        # Later transitions can overwrite the input just consumed. Only
        # the final transition retires the preceding interval's opening arrays.
        live = s.motion[i]
        extra = live.extra
        if cycle == s.n_sub
            x, v, proposed = live.opening.x, live.opening.v, live.offsets.opening
            if cycle > 1
                owner = s.species[i]
                start = (; owner.x, owner.v, offsets = live.offsets.accepted)
                extra = (; start, alternate = live.extra.start)
            end
        elseif cycle == 1
            spare = extra.alternate
            x, v, proposed = spare.x, spare.v, spare.offsets
        else
            x, v, proposed = ps.x, ps.v, off.accepted
        end
        offsets = (; accepted = off.proposed, proposed, off.middle, opening = off.accepted)
        motion[i] = merge(
            m,
            (; x, v, next = _cpem_trial(m, !first), opening = (; ps.x, ps.v), offsets, extra),
        )
    end
    return (; species = rows, bindings, motion)
end

# One bit covers two adjacent signed digits across all five work channels.
# Reuse the Yee reader's exact power-of-two offset and empty-span handling.
function _cpem_work(s, mask::Int64)
    reversed = iszero(mask) ? 0 : _CYP_BINS - 2trailing_zeros(mask)
    last = 2 * (64 - leading_zeros(mask))
    return _ciy_work(s, reversed, last)
end

function _cpem_advance(s, h; historical = false)
    0x1p-80 <= h <= 0x1p80 ||
        throw(ArgumentError("CUDA implicit EM interval outside the admitted range"))
    fast = _cpem_fast(h, s.n_sub)
    kicks, gain = _cpem_factors(s, fast)
    lines = historical ? 0 : _cpem_vacuum_order(s, fast)
    vacuum_lines = false
    s.step < typemax(Int) || throw(ArgumentError("CUDA implicit EM step count exhausted"))
    # Exact replay jumps over equal-spacing runs. Preflight every addition
    # before the first particle trial, even if a large count would stall the clock.
    time = _CH._fixed_step_replayed_time(fast, s.n_sub, s.time)
    active = (; s.species, s.motion, s.fields, s.candidate)
    for cycle = 1:s.n_sub
        latest, mask = _cpem_propose!(s, fast, active, kicks, gain, lines)
        vacuum_lines |= lines == 1 || latest.iterations == lines
        stage = _cpem_stage(s, active, latest, cycle)
        if cycle == s.n_sub
            CUDA.synchronize(s.stream)
            # Each solve computed all five exact sums on the device. The
            # status check already rejected any invalid work contribution.
            # Only the closing report survives into diagnostics and replay.
            work = _cpem_work(s, mask)
            return (;
                stage...,
                vacuum_lines,
                latest = (; latest..., work),
                opening = active.fields,
                fields = active.candidate,
                time,
                step = s.step + 1,
            )
        end
        # The accepted velocity generated this endpoint charge. The next
        # solve starts from it and deposits new charge and current afresh.
        candidate = cycle == 1 ? s.alternate : active.fields
        active = (; stage.species, stage.motion, fields = active.candidate, candidate)
    end
end

function _cpem_publish!(s, trial, dt)
    for (ps, p) in zip(s.species, trial.species)
        ps.x, ps.v = p.x, p.v
    end
    s.motion, s.bindings = trial.motion, trial.bindings
    if s.n_sub > 1
        s.interval_opening, s.alternate = s.fields, s.interval_opening
    end
    s.opening, s.fields, s.candidate = trial.opening, trial.fields, s.opening
    _cpem_interval(s) && (s.interval = (start = s.time, prior = s.step, dt = dt))
    s.vacuum_lines = trial.vacuum_lines
    s.latest, s.time, s.step = trial.latest, trial.time, trial.step
    return s
end

function _CH.step!(s::_CPEM{T}, rows::AbstractVector = s.species; dt::Real = s.dt) where {T}
    _ces_acquire(s)
    try
        h = _cex_scalar(T, dt, "time step")
        iszero(h) ||
            _cpem_variable(s.configuration) ||
            h == s.dt ||
            throw(ArgumentError("CUDA implicit EM requires its fixed interval"))
        prepared = _ces_scope(s) do
            _cpem_boundary(s, rows)
            iszero(h) && return nothing
            return _cpem_advance(s, h)
        end
        prepared === nothing && return s
        return _cpem_publish!(s, prepared, h)
    finally
        _ces_release(s)
    end
end
