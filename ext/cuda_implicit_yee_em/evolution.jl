include("defects.jl")
include("kernels.jl")
include("multicell.jl")

const _CIYInterval = @NamedTuple{time::Float64, step::Int, dt::Float64}
const _CIYOrigin = (time = 0.0, step = 0, dt = 0.0)
const _CIYOrbit = Tuple{_CHF,NTuple{3,_CHF}}
const _CIYData = @NamedTuple{
    cell::Int,
    nodes::NTuple{6,Float64},
    faces::NTuple{5,Float64},
    load::NTuple{3,Float64},
    path::Float64,
}
const _CIYDataBuffer = CUDA.CuArray{_CIYData,1,CUDA.DeviceMemory}

# The ordered current kernel may run before the orbit error record is
# inspected. A rejected particle therefore needs a readable scratch row.
# Its endpoint is never used, and the entire trial fails before the FFT.
@inline function _ciy_empty_chart(::Type{_CIYData})
    z = (0.0, 0.0, 0.0)
    return (; cell = 1, nodes = (z..., z...), faces = (z..., 0.0, 0.0), load = z, path = 0.0)
end

@inline function _ciy_empty_chart(::Type{_CIYLongData})
    z = (0.0, 0.0, 0.0)
    cut = (; nodes = (z..., 0.0), faces = z)
    return (;
        cell = 1,
        shift = 0,
        span = 0,
        left = cut,
        right = cut,
        inverse = 0.0,
        load = z,
        path = 0.0,
    )
end

@inline function _ciy_reject_orbit!(status, data, p, category, component)
    @inbounds data[p] = _ciy_empty_chart(eltype(data))
    _ch_flag!(status, category, p, component)
    return nothing
end

const _CIYReport = @NamedTuple{
    iterations::Int,
    velocity_residual::Float64,
    ampere_residual::Float64,
    faraday_residual::Float64,
    gauss::Float64,
    continuity::Float64,
    work::NTuple{5,Rational{BigInt}},
}

# A tagged report commits to the exact sum of the represented work rows.
# An earlier untagged interval must reproduce its original reduction.
const _CIYSignedReport =
    NamedTuple{(fieldnames(_CIYReport)..., :work_reduction),Tuple{fieldtypes(_CIYReport)...,Symbol}}
const _CIY_WORK_POLICY = :signed_binary64_rows_v1

mutable struct _CIYMotion{D}
    orbit::_CIYOrbit
    prediction::NTuple{3,_CHF}
    const work::NTuple{3,_CHF}
    const data::D
    const keys::_CHI
    const offsets::_CHStatus
end

mutable struct _ResidentCUDAImplicitYee{C,F,M} <: _CH.CUDAImplicitYeeEMPICStepper
    const configuration::C
    # Derived once from the immutable configuration, including on restore.
    const reference_courant::Float64
    const fixed_charge::Union{Nothing,_CHF}
    const g::_CUDAYeeEMGrid
    const species::Vector{_CHParticle}
    const owners::Tuple{Vararg{_CHParticle}}
    counts::Vector{Int}
    binding::Vector{_CIEBinding}
    motion::Vector{M}
    opening_particles::Vector{_CIYOrbit}
    fields::_CUDAYeeEMFields
    candidate::_CUDAYeeEMFields
    opening_fields::_CUDAYeeEMFields
    impulse::NTuple{3,_CHF}
    candidate_impulse::NTuple{3,_CHF}
    const mid_E::NTuple{3,_CHF}
    const mid_B::NTuple{3,_CHF}
    const field_work::NTuple{2,_CHF}
    const work_digits::_CHStatus
    const inverse::_CHF
    const fourier::F
    const status::_CHStatus
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    const busy::Threads.Atomic{Bool}
    initialized::Bool
    time::Float64
    step::Int
    last::Union{Nothing,_CIYReport,_CIYSignedReport}
    interval::_CIYInterval
end

function _ciy_coefficients(h, dx, speed, original)
    Q = _CH._exact_rational
    magnetic = _ch_positive("implicit Yee magnetic factor", _CH._from_exact(Float64, Q(h) / Q(dx)))
    electric = _ch_positive(
        "implicit Yee electric factor",
        _CH._from_exact(Float64, Q(h) * Q(speed)^2 / Q(dx)),
    )
    _ch_positive("implicit Yee half electric factor", electric / 2)
    kicks = map(original) do (q, m)
        _ch_supported(q) && _ch_supported(m) && m > 0 || throw(
            ArgumentError(
                "CUDA implicit Yee requires normal positive mass and normal or zero charge",
            ),
        )
        value = _CH._from_exact(Float64, Q(h) * Q(q) / Q(m))
        _ch_supported(value) && (_ch_zero(q) || !_ch_zero(value)) ||
            throw(ArgumentError("CUDA implicit Yee kick exceeds native range"))
        value
    end
    return (; dt = h, magnetic, electric, kicks)
end

function _ciy_courant(n, dx, dt, c)
    Q = _CH._exact_rational
    courant =
        _ch_positive("implicit Yee Courant number", _CH._from_exact(Float64, Q(dt) * Q(c) / Q(dx)))
    # The largest absolute Fourier symbol gives the smallest inverse.
    peak = sinpi(fld(n, 2) / n)
    _ch_positive("implicit Yee transverse inverse", inv(1 + abs2(courant * peak)))
    return courant
end

_ciy_variable(cfg) = haskey(cfg, :variable_dt)
_ciy_long(cfg) = haskey(cfg, :max_crossings)
_ciy_rel(cfg) = get(cfg, :relativistic_mover, nothing)
_ciy_schema(cfg) =
    1 +
    Int(_ciy_variable(cfg)) +
    2Int(_ciy_long(cfg)) +
    4Int(_ciy_rel(cfg) !== nothing) +
    8Int(cfg.background_charge === :nodal) +
    16Int(haskey(cfg, :max_periods)) +
    32Int(haskey(cfg, :response_frequency))

# The optional local response only changes the next iterate. Round the
# dimensionless cold-plasma susceptibility once per distinct duration.
function _ciy_response(h, frequency)
    iszero(frequency) && return 0.0
    Q = _CH._exact_rational
    return _ch_positive(
        "implicit Yee response",
        _CH._from_exact(Float64, (Q(h) * Q(frequency) / 2)^2),
    )
end

function _ciy_response_at(cfg, h)
    haskey(cfg, :response_frequency) || return nothing
    return h == cfg.dt ? cfg.response : _ciy_response(h, cfg.response_frequency)
end

# All four coefficients are linear in the duration. Rounding commutes
# with a binary shift if the old and new values are strictly inside the
# normal range. At its lower boundary the spacings can differ. A zero
# kick is exact because the factory rejects underflow for nonzero q.
function _ciy_scaled_factors(cfg, h, reference)
    if h == cfg.dt
        return (; dt = h, cfg.magnetic, cfg.electric, cfg.kicks, courant = reference)
    end
    isfinite(h) && h >= floatmin(Float64) && significand(h) == significand(cfg.dt) || return nothing
    shift = exponent(h) - exponent(cfg.dt)
    interior(x) = floatmin(Float64) < abs(x) < Inf
    safe(x) = iszero(x) || (interior(x) && interior(ldexp(x, shift)))
    all(safe, (cfg.magnetic, cfg.electric, reference)) && all(safe, cfg.kicks) || return nothing
    electric = ldexp(cfg.electric, shift)
    electric / 2 >= floatmin(Float64) || return nothing
    courant = ldexp(reference, shift)
    # Only a larger step can decrease the smallest transverse inverse.
    if shift > 0
        peak = sinpi(fld(cfg.n, 2) / cfg.n)
        _ch_positive("implicit Yee transverse inverse", inv(1 + abs2(courant * peak)))
    end
    kicks = map(x -> ldexp(x, shift), cfg.kicks)
    return (; dt = h, magnetic = ldexp(cfg.magnetic, shift), electric, kicks, courant)
end

function _ciy_factors(cfg, h, reference = nothing)
    if !_ciy_variable(cfg)
        return (; cfg.dt, cfg.magnetic, cfg.electric, cfg.kicks, courant = nothing)
    end
    if reference !== nothing
        scaled = _ciy_scaled_factors(cfg, h, reference)
        scaled === nothing || return scaled
    end
    factors = _ciy_coefficients(h, cfg.dx, cfg.c, cfg.species)
    return (; factors..., courant = _ciy_courant(cfg.n, cfg.dx, h, cfg.c))
end

# A variable history near the constructor interval needs only two
# endpoints to establish the same coefficient bounds as the search.
# Leave a factor of four on both sides of every linear coefficient.
# The response is quadratic, and the largest Fourier symbol is at most
# one. An extreme coefficient always takes the general path.
@inline function _ciy_interior_history(cfg, start, prior, courant)
    prior <= 1 << 51 || return false
    safe(x) = 4floatmin(Float64) < abs(x) < floatmax(Float64) / 4
    safe(cfg.dt) &&
        safe(cfg.magnetic) &&
        safe(cfg.electric) &&
        safe(courant) &&
        courant < sqrt(floatmax(Float64)) / 8 &&
        all(x -> iszero(x) || safe(x), cfg.kicks) || return false
    if haskey(cfg, :response_frequency)
        iszero(cfg.response_frequency) || safe(cfg.response) || return false
    end
    finish(h) = _CH._fixed_step_replayed_time(h, prior, 0.0; saturate = true)
    return finish(cfg.dt / 2) <= start <= finish(2 * cfg.dt)
end

function _ciy_clock(cfg, time, step, interval, courant = nothing)
    step isa Int && step >= 0 && time isa Float64 && interval isa _CIYInterval || return false
    if !_ciy_variable(cfg)
        return isequal(time, _CH._fixed_step_replayed_time(cfg.dt, step))
    end
    if iszero(step)
        return isequal(time, 0.0) && isequal(interval, _CIYOrigin)
    end
    start, prior, h = interval
    prior == step - 1 &&
        _ch_supported(h) &&
        h > 0 &&
        _ch_supported(start) &&
        _CH._step_clock_interval(time, step, h) &&
        start < time &&
        isequal(start + h, time) || return false
    iszero(prior) && return isequal(start, 0.0)
    # Every earlier accepted interval was at least floatmin. That minimum
    # is exactly additive through 2^53 steps. Later additions must advance.
    count = min(prior, Int(1) << precision(Float64))
    start >= nextfloat(count * floatmin(Float64), prior - count) || return false
    if courant !== nothing && prior > 1 && _ciy_interior_history(cfg, start, prior, courant)
        return true
    end
    # At step two the first duration is known. Later, a bound on the
    # smallest or largest earlier duration must admit the same factors.
    bounds =
        prior == 1 ? (start,) : _cye_history_bounds(cfg.dt, start, prior, floatmin(), floatmax(), 1)
    bounds === nothing && return false
    for bound in bounds
        bound == cfg.dt && continue
        _ciy_factors(cfg, bound)
        _ciy_response_at(cfg, bound)
    end
    return true
end

function _ciy_allocate(cfg, owners, ctx, dev, stream, fixed_charge)
    (; n, L, dx, dt, c) = cfg
    multiplier = _cye_gauss_multiplier(n, dx)
    gain = _ch_positive("implicit Yee Gauss inverse gain", maximum(abs, multiplier))
    courant = _ciy_courant(n, dx, dt, c)
    inverse = map(0:(n-1)) do k
        symbol = sinpi(min(k, n - k) / n)
        _ciy_variable(cfg) && return symbol
        factor = inv(1 + abs2(courant * symbol))
        _ch_positive("implicit Yee transverse inverse", factor)
    end
    g = _CUDAYeeEMGrid((n,), (L,), (dx,), _ch_device_vector(multiplier), gain)
    counts = Int[length(ps.weight) for ps in owners]
    buffer = _ciy_long(cfg) ? _CIYLongBuffer : _CIYDataBuffer
    motion = map(counts) do count
        _CIYMotion(
            _cye_position_velocity(count),
            _ch_vector3(count),
            _ch_vector3(count),
            buffer(undef, count),
            _CHI(undef, count),
            _CHStatus(undef, n + 1),
        )
    end
    return _ResidentCUDAImplicitYee(
        cfg,
        courant,
        fixed_charge,
        g,
        owners,
        Tuple(owners),
        counts,
        _ch_binding.(owners),
        motion,
        _cye_position_velocity.(counts),
        _cye_fields(n),
        _cye_fields(n),
        _cye_fields(n),
        _ch_vector3(n),
        _ch_vector3(n),
        _ch_vector3(n),
        _ch_vector3(n),
        (_ch_float(n), _ch_float(n)),
        _CHStatus(undef, 5 * _CYP_BINS),
        _ch_device_vector(inverse),
        _ch_fourier(n),
        _CHStatus(undef, 7),
        ctx,
        dev,
        stream,
        Threads.Atomic{Bool}(false),
        false,
        0.0,
        0,
        nothing,
        _CIYOrigin,
    )
end

function _CH.cuda_implicit_yee_em_stepper(
    cells::Tuple,
    lengths::Tuple,
    species;
    dt::Real,
    variable_dt::Bool = false,
    max_crossings::Integer = 0,
    max_periods::Integer = 1,
    kinematics::Symbol = :nonrelativistic,
    c::Real = 1,
    background_charge = 0,
    mean_electric_x::Real = 0,
    E = nothing,
    B = nothing,
    atol::Real = 1e-13,
    rtol::Real = 1e-11,
    max_iterations::Integer = 48,
    response_frequency::Union{Nothing,Real} = nothing,
)
    Sys.WORD_SIZE == 64 &&
        length(cells) == 1 &&
        cells[1] isa Integer &&
        6 <= cells[1] <= _CH_INDEX_LIMIT &&
        lengths isa Tuple{Float64} || throw(
        ArgumentError("CUDA implicit Yee requires a periodic Float64 line of at least six cells"),
    )
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA implicit Yee requires nearest rounding and gradual underflow"))
    n = Int(only(cells))
    !(max_crossings isa Bool) && 0 <= max_crossings <= n ||
        throw(ArgumentError("CUDA implicit Yee max_crossings must be an integer from zero to n"))
    !(max_periods isa Bool) && 1 <= max_periods <= _CH_INDEX_LIMIT ÷ n ||
        throw(ArgumentError("CUDA implicit Yee period budget exceeds the lifted cell index range"))
    max_periods == 1 ||
        max_crossings == 0 ||
        throw(ArgumentError("choose either max_periods or a crossing limit within one period"))
    L = _ch_positive("implicit Yee length", only(lengths))
    dx = _ch_positive("implicit Yee spacing", L / n)
    _ch_positive("implicit Yee half cell", dx / 2)
    Q = _CH._exact_rational
    n * Q(dx) == Q(L) || throw(ArgumentError("CUDA implicit Yee requires exact periodic tiling"))
    h = _ch_positive("implicit Yee timestep", _ch_duration(dt))
    speed = _ch_positive("implicit Yee wave speed", _cye_signed(c, "wave speed"))
    c2 = _ch_positive("implicit Yee squared speed", _CH._from_exact(Float64, Q(speed)^2))
    absolute = _ch_positive("implicit Yee absolute tolerance", Float64(atol))
    relative = _ch_positive("implicit Yee relative tolerance", Float64(rtol))
    absolute + relative < 1 && 1 <= max_iterations <= typemax(Int) || throw(
        ArgumentError(
            "CUDA implicit Yee needs tolerances summing below one and a positive Int budget",
        ),
    )
    owners = _ch_populations(species isa _CHParticle ? _CHParticle[species] : species)
    original = Tuple((ps.q, ps.m) for ps in owners)
    (; electric, magnetic, kicks) = _ciy_coefficients(h, dx, speed, original)
    background_charge isa Union{Real,_CHF} || throw(
        ArgumentError(
            "CUDA implicit Yee needs a uniform charge density or a Float64 DeviceMemory profile",
        ),
    )
    cfg = (;
        n,
        L,
        dx,
        dt = h,
        c = speed,
        c2,
        electric,
        magnetic,
        background_charge = background_charge isa _CHF ? :nodal :
                            _cye_signed(background_charge, "background charge"),
        mean_electric_x = _cye_signed(mean_electric_x, "initial mean Ex"),
        species = original,
        kicks,
        atol = absolute,
        rtol = relative,
        max_iterations = Int(max_iterations),
        shape = _cye_shape_tag(_CH.PCS()),
        boundary = :periodic,
        motion = :nonrelativistic_midpoint,
        deposition = :ordered_cell_and_population_row,
        fields = :implicit_yee_maxwell_midpoint,
    )
    if kinematics === :relativistic
        cfg = (; cfg..., motion = :proper_velocity_discrete_gradient, relativistic_mover = speed)
    elseif kinematics !== :nonrelativistic
        throw(
            ArgumentError("CUDA implicit Yee kinematics must be :nonrelativistic or :relativistic"),
        )
    end
    variable_dt && (cfg = (; cfg..., variable_dt = true))
    max_crossings > 0 && (cfg = (; cfg..., max_crossings = Int(max_crossings)))
    if max_periods > 1
        cfg = (; cfg..., max_crossings = Int(max_periods) * n, max_periods = Int(max_periods))
    end
    if response_frequency !== nothing
        frequency = _cye_signed(response_frequency, "implicit response frequency")
        !(response_frequency isa Bool) && frequency >= 0 ||
            throw(ArgumentError("CUDA implicit Yee requires a nonnegative response frequency"))
        cfg = (; cfg..., response_frequency = frequency, response = _ciy_response(h, frequency))
    end
    CUDA.functional() && CUDA.cuFFT.functional() ||
        throw(ArgumentError("CUDA implicit Yee requires a functional CUDA device and cuFFT"))
    ctx, dev = CUDA.context(owners[1].x[1]), CUDA.device(owners[1].x[1])
    supplied = Any[]
    for ps in owners
        count = length(ps.weight)
        count <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("CUDA implicit Yee particle count exceeds its index domain"))
        leaves = _ch_particle_leaves(ps)
        foreach(a -> _ch_leaf(a, count, ctx, dev), leaves)
        append!(supplied, leaves)
    end
    for seed in (E, B)
        seed === nothing && continue
        seed isa NTuple{3,_CHF} ||
            throw(ArgumentError("CUDA implicit Yee seed needs three Float64 DeviceMemory vectors"))
        foreach(a -> _ch_leaf(a, n, ctx, dev), seed)
        append!(supplied, seed)
    end
    if background_charge isa _CHF
        _ch_leaf(background_charge, n, ctx, dev)
        push!(supplied, background_charge)
    end
    _ch_independent(supplied)
    CUDA.context()
    CUDA.stream()
    stream = CUDA.context!(ctx) do
        CUDA.CuStream()
    end
    return _ch_scope(ctx, stream) do
        fixed_charge = background_charge isa _CHF ? copy(background_charge) : nothing
        st = _ciy_allocate(cfg, owners, ctx, dev, stream, fixed_charge)
        fixed_charge === nothing ||
            _ch_launch!(st, "fixed nodal charge", _ch_vector_values!, n, (fixed_charge,))
        for (seed, out) in ((E, st.fields.E), (B, st.fields.B))
            if seed === nothing
                foreach(a -> fill!(a, 0.0), out)
            else
                foreach(copyto!, out, seed)
            end
        end
        fill!(st.fields.rho, 0.0)
        _ciy_storage(st, owners)
        _ces_particle_values(st, owners)
        _cye_field_values(st, st.fields)
        CUDA.synchronize(stream)
        st
    end
end

function _ciy_storage(st, species)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA implicit Yee requires nearest rounding and gradual underflow"))
    (; n) = st.configuration
    axes(species, 1) == Base.OneTo(length(st.configuration.species)) && all(
        length(a) == length(species) for
        a in (st.species, st.motion, st.opening_particles, st.counts, st.binding)
    ) || throw(ArgumentError("CUDA implicit Yee population or workspace inventory changed"))
    arrays = Any[
        _cye_arrays(st.fields)...,
        _cye_arrays(st.opening_fields)...,
        _cye_arrays(st.candidate)...,
        st.impulse...,
        st.candidate_impulse...,
        st.mid_E...,
        st.mid_B...,
        st.field_work...,
        st.g.ik,
        st.fourier.input,
        st.fourier.accumulator,
        st.inverse,
    ]
    st.fixed_charge === nothing || push!(arrays, st.fixed_charge)
    foreach(a -> _ch_leaf(a, n, st.context, st.device), arrays)
    for plan in (st.fourier.forward, st.fourier.inverse)
        plan.ctx == st.context &&
            plan.input_size == st.g.n &&
            plan.output_size == st.g.n &&
            plan.region == (1,) &&
            _cuda_fft_handle_active(plan.handle) ||
            throw(ArgumentError("CUDA implicit Yee FFT plan binding changed"))
    end
    _ch_leaf(st.status, 7, st.context, st.device)
    _ch_leaf(st.work_digits, 5 * _CYP_BINS, st.context, st.device)
    push!(arrays, st.status, st.work_digits)
    for (s, ps) in enumerate(species)
        ps === st.species[s] === st.owners[s] &&
            isequal((ps.q, ps.m), st.configuration.species[s]) ||
            throw(ArgumentError("CUDA implicit Yee population ownership or factors changed"))
        count, w = st.counts[s], st.motion[s]
        leaves = _ch_binding(ps)
        0 <= count <= _CH_INDEX_LIMIT &&
            all(i -> leaves[i] === st.binding[s][i], eachindex(leaves)) ||
            throw(ArgumentError("CUDA implicit Yee bound particle storage changed"))
        x, v = st.opening_particles[s]
        trial, velocity = w.orbit
        rows = (leaves..., x, v..., trial, velocity..., w.prediction..., w.work..., w.keys)
        foreach(a -> _ch_leaf(a, count, st.context, st.device), rows)
        _ch_vector_binding(w.data, count, st.context, st.device)
        _ch_leaf(w.offsets, n + 1, st.context, st.device)
        append!(arrays, rows)
        push!(arrays, w.data, w.offsets)
    end
    _ch_independent(arrays)
    return nothing
end

_ciy_public(species) = [(only(ps.x), ps.v) for ps in species]

# A PCS cloud on n >= 6 touches any one node at most once. At most
# 2^38 signed 24-bit digits including the background reach each bin.
# Tile an exceptional interval to bound temporary storage even on a
# long line. No charge or marker arrays leave device memory.
function _ciy_retry_charge!(st, rho, orbits, lower, upper)
    (; n, dx, L, background_charge, atol, rtol) = st.configuration
    budget = (1 << 38) - 1
    for count in st.counts
        budget -= count
        budget >= 0 || throw(ArgumentError("implicit Yee charge bin capacity exceeded"))
    end
    tile = min(upper - lower + 1, 8192)
    digits = _CHStatus(undef, tile * _CYP_BINS)
    label = "implicit Yee charge retry"
    try
        for start = lower:tile:upper
            width = min(tile, upper - start + 1)
            fill!(digits, Int64(0))
            fill!(st.status, Int64(0))
            source = st.fixed_charge === nothing ? background_charge : st.fixed_charge
            for (ps, w, (x, _)) in zip(st.species, st.motion, orbits)
                isempty(x) && continue
                _ch_enqueue!(
                    st,
                    label,
                    _ciy_charge_digits!,
                    width,
                    digits,
                    rho,
                    source,
                    start - 1,
                    x,
                    ps.weight,
                    ps.q,
                    w.keys,
                    w.offsets,
                    L,
                    dx,
                    n,
                )
                source = nothing
            end
            _ch_enqueue!(
                st,
                label,
                _ciy_charge_finish!,
                width,
                rho,
                digits,
                start - 1,
                dx,
                atol,
                rtol,
            )
            _ch_status!(st.status, st.stream, label)
        end
    finally
        CUDA.unsafe_free!(digits)
    end
    return nothing
end

function _ciy_charge!(st, rho, orbits)
    (; n, L, dx, background_charge, atol, rtol) = st.configuration
    # Deposits run before the trial or after the final Maxwell check.
    # The three midpoint electric arrays have no live values here.
    remaining = count(!iszero, st.counts)
    remaining > 0 && fill!(st.status, Int64(0))
    # The first nonempty population reads the seed directly. Later
    # populations continue in place in the existing deterministic order.
    source = st.fixed_charge === nothing ? background_charge : st.fixed_charge
    for (ps, w, (x, _)) in zip(st.species, st.motion, orbits)
        isempty(x) && continue
        _ch_enqueue!(st, "implicit Yee cells", _ciy_keys!, length(x), w.keys, x, L, dx, n)
        sort!(w.keys)
        _ch_enqueue!(st, "implicit Yee offsets", _cie_offsets!, n + 1, w.offsets, w.keys)
        _ch_enqueue!(
            st,
            "implicit Yee charge",
            _ciy_charge!,
            n,
            rho,
            source,
            st.mid_E,
            source !== rho,
            remaining == 1,
            x,
            ps.weight,
            ps.q,
            w.keys,
            w.offsets,
            L,
            dx,
            atol,
            rtol,
        )
        remaining -= 1
        source = rho
    end
    if source === rho
        upper, reversed = _ciy_norms(st, "implicit Yee charge")
        if upper > 0
            _ciy_retry_charge!(st, rho, orbits, n + 1 - Int(reversed), Int(upper))
        end
    else
        source isa Float64 ? fill!(rho, source) : copyto!(rho, source)
    end
    mean_charge = sum(rho) / n
    scale = max(1.0, dx * _cie_max(rho))
    isfinite(scale) &&
        isfinite(mean_charge) &&
        abs(dx * mean_charge) <= _cie_tolerance(st.configuration, scale) ||
        throw(ArgumentError("CUDA implicit Yee requires neutral periodic charge"))
    return nothing
end

function _ciy_norms(st, label; current = false)
    CUDA.synchronize(st.stream)
    record = Array(st.status)
    _ch_check_status(record, label)
    a, b = reinterpret(Float64, record[4]), reinterpret(Float64, record[5])
    isfinite(a) && isfinite(b) ||
        throw(ArgumentError("CUDA implicit Yee norm exceeds the native range"))
    return current ? (a, b, record[6], record[7]) : (a, b)
end

function _ciy_constraints!(st, opening, closing, impulse; work = false)
    (; n, dx, atol, rtol) = st.configuration
    fill!(st.status, Int64(0))
    work && _ciy_accumulate_work!(st)
    _ch_enqueue!(
        st,
        "implicit Yee Gauss and continuity",
        _ciy_endpoint_constraints!,
        n,
        opening.rho,
        closing.rho,
        closing.E[1],
        impulse[1],
        dx,
        atol,
        rtol,
        work ? st.work_digits : nothing,
    )
    # The device checks the local absolute residuals. Rounding the
    # scaled tolerance can admit a quotient one ulp above the limit
    # in the restart receipt. Check both before publishing any state.
    norms = _ciy_norms(st, "implicit Yee normalized Gauss and continuity"; current = true)
    max(norms[1], norms[2]) <= atol + rtol ||
        throw(ArgumentError("CUDA implicit Yee normalized Gauss or continuity exceeds tolerance"))
    return norms
end

# The signed base-2^24 digits start at the least Float64 subnormal bit.
# Keep the sum exact even when an intermediate exceeds the Float64 range.
function _ciy_digit_sum(digits, slot = 1, stride = 1, skipped = 0)
    total = BigInt(0)
    for k = 0:(length(digits)÷stride-1)
        word = digits[slot+k*stride]
        iszero(word) || (total += BigInt(word) << (k * _CYP_DIGIT))
    end
    exponent = skipped * _CYP_DIGIT - 1074
    return exponent < 0 ? total // (BigInt(1) << -exponent) : (total << exponent) // BigInt(1)
end

# Gauss fixes only differences. A large alternating field can swallow
# the entire prescribed bias while satisfying every local equation.
function _ciy_initial_mean_ok(st, f, mean_electric_x)
    (; n, atol, rtol) = st.configuration
    total = _cye_initial_electric_sum(st, f, n)
    Q = _CH._exact_rational
    target = Q(mean_electric_x)
    limit = Q(atol) + Q(rtol) * max(1, abs(target))
    resolved = iszero(target) || sign(total) == sign(target)
    return resolved && abs(total - n * target) <= n * limit
end

function _ciy_bootstrap!(st, f)
    _cye_bootstrap!(st, f)
    _ciy_initial_mean_ok(st, f, st.configuration.mean_electric_x) ||
        throw(ArgumentError("CUDA implicit Yee initial mean Ex exceeds tolerance"))
    return nothing
end

function _ciy_seed!(st)
    f = st.candidate
    foreach(copyto!, f.E, st.fields.E)
    foreach(copyto!, f.B, st.fields.B)
    _ciy_charge!(st, f.rho, _ciy_public(st.species))
    _ciy_bootstrap!(st, f)
    foreach(a -> fill!(a, 0.0), st.candidate_impulse)
    _ciy_constraints!(st, f, f, st.candidate_impulse)
    return nothing
end

function _CH.init!(st::_ResidentCUDAImplicitYee, species::AbstractVector = st.species)
    _ces_acquire(st)
    try
        _ces_scope(st) do
            _ciy_storage(st, species)
            _ces_particle_values(st, species)
            _cye_field_values(st, st.fields)
            _ciy_seed!(st)
            CUDA.synchronize(st.stream)
        end
        st.fields, st.candidate = st.candidate, st.fields
        st.impulse, st.candidate_impulse = st.candidate_impulse, st.impulse
        st.time, st.step, st.last, st.initialized = 0.0, 0, nothing, true
        st.interval = _CIYOrigin
        return st
    finally
        _ces_release(st)
    end
end

function _ciy_open!(st, orbits)
    _cye_field_values(st, st.fields)
    _ciy_charge!(st, st.candidate.rho, orbits)
    _ch_launch!(
        st,
        "implicit Yee opening charge",
        _cye_replay_fields!,
        st.configuration.n,
        (st.candidate.rho,),
        (st.fields.rho,),
    )
    foreach(a -> fill!(a, 0.0), st.candidate_impulse)
    _ciy_constraints!(st, st.fields, st.fields, st.candidate_impulse)
    return nothing
end

function _ciy_ready(st, species)
    _ciy_storage(st, species)
    st.initialized &&
        st.step >= 0 &&
        (st.step == 0) == (st.last === nothing) &&
        _ciy_clock(st.configuration, st.time, st.step, st.interval, st.reference_courant) ||
        throw(ArgumentError("CUDA implicit Yee requires an initialized integer-time boundary"))
    _ces_particle_values(st, species)
    openings = _ciy_public(st.species)
    _ciy_open!(st, openings)
    return openings
end

# A cut interval through at most one period can visit each node twice.
# Longer paths already fold whole turns into one contribution per node.
# Reuse the charge converter and bound temporary storage to one tile.
function _ciy_retry_current!(st, lower, upper)
    cfg, I = st.configuration, st.candidate_impulse
    budget = 1 << 37
    for count in st.counts
        budget -= count
        budget >= 0 || throw(ArgumentError("implicit Yee current bin capacity exceeded"))
    end
    long = _ciy_long(cfg)
    extra = long ? (cfg.max_crossings,) : ()
    tile = min(upper - lower + 1, 8192)
    digits = _CHStatus(undef, tile * _CYP_BINS)
    label = "implicit Yee current retry"
    try
        for start = lower:tile:upper, component = 1:3
            width = min(tile, upper - start + 1)
            acc = (; offset = start - 1, width, component, digits)
            fill!(digits, Int64(0))
            fill!(st.status, Int64(0))
            for w in st.motion
                isempty(w.data) && continue
                _ch_enqueue!(
                    st,
                    label,
                    long ? _ciy_long_impulse! : _ciy_impulse!,
                    width,
                    I,
                    w.data,
                    w.keys,
                    w.offsets,
                    acc,
                    extra...,
                )
            end
            _ch_enqueue!(
                st,
                label,
                _ciy_charge_finish!,
                width,
                I[component],
                digits,
                start - 1,
                1.0,
                cfg.atol,
                cfg.rtol,
            )
            _ch_status!(st.status, st.stream, label)
        end
    finally
        CUDA.unsafe_free!(digits)
    end
    return nothing
end

function _ciy_fields!(st, factors)
    n = st.configuration.n
    (; electric, magnetic, courant) = factors
    f, trial, I = st.fields, st.candidate, st.candidate_impulse
    label = "implicit Yee field solve (orbits, current and transverse RHS)"
    rhs!() = _ch_enqueue!(st, label, _ciy_rhs!, n, st.mid_E, f.E, f.B, I, electric / 2)
    rhs!()
    a, b, upper, reversed = _ciy_norms(st, label; current = true)
    magnitude = (a, b)
    if upper > 0
        _ciy_retry_current!(st, n + 1 - reversed, upper)
        fill!(st.status, Int64(0))
        rhs!()
        magnitude = _ciy_norms(st, label)
    end
    safe = _CH.SpectralOperators._fft_safe_magnitude(Float64, n, 1.0)
    fill!(st.status, Int64(0))
    for d = 2:3
        a = st.mid_E[d]
        scale = _CH.SpectralOperators._fft_input_scale(magnitude[d-1], safe)
        _ch_forward!(st, a, scale, _ch_enqueue!)
        _ch_enqueue!(
            st,
            "implicit Yee Helmholtz inverse",
            _ciy_filter!,
            n,
            st.fourier.accumulator,
            st.fourier.input,
            st.inverse,
            courant,
        )
        _ch_inverse_store!(st, a, scale, _ch_enqueue!)
    end
    _ch_enqueue!(st, "implicit Yee Faraday", _cye_magnetic!, n, trial.B, f.B, st.mid_E, magnetic, n)
    _ch_enqueue!(st, "implicit Yee magnetic midpoint", _ciy_midpoint!, n, st.mid_B, f.B, trial.B)
    _ch_enqueue!(
        st,
        "implicit Yee Ampere",
        _cye_electric!,
        n,
        trial.E,
        f.E,
        st.mid_B,
        I,
        electric,
        n,
    )
    _ch_enqueue!(st, "implicit Yee electric midpoint", _ciy_midpoint!, n, st.mid_E, f.E, trial.E)
    return nothing
end

# The endpoint upper bounds must pass the unrounded sum of tolerances.
# For positive a <= b, subtraction of b from their rounded sum is exact.
@inline function _ciy_endpoint_limit(cfg)
    a, b = minmax(cfg.atol, cfg.rtol)
    s = a + b
    return s - b > a ? prevfloat(s) : s
end

function _ciy_trial!(st, openings, factors, first_trial, response)
    (; n, L, dx) = st.configuration
    (; dt, kicks) = factors
    long = _ciy_long(st.configuration)
    extra = long ? (st.configuration.max_crossings,) : ()
    I = st.candidate_impulse
    fill!(st.status, Int64(0))
    remaining = count(!iszero, st.counts)
    iszero(remaining) && foreach(a -> fill!(a, 0.0), I)
    first = true
    for (ps, w, (x0, v0)) in zip(st.species, st.motion, openings)
        isempty(x0) && continue
        x1, candidate = w.orbit
        v1 = first_trial ? v0 : candidate
        _ch_enqueue!(
            st,
            "implicit Yee orbits",
            long ? _ciy_long_orbits! : _ciy_orbits!,
            length(x0),
            w.data,
            x1,
            x0,
            v0,
            v1,
            ps.weight,
            ps.q,
            dt,
            L,
            dx,
            n,
            _ciy_rel(st.configuration),
            extra...,
        )
        remaining -= 1
        acc = (;
            offset = 0,
            first,
            last = iszero(remaining),
            tail = st.mid_E,
            lo = st.mid_B,
            hi = st.candidate.E,
            st.configuration.atol,
            st.configuration.rtol,
        )
        first = false
        _ch_enqueue!(
            st,
            "implicit Yee ordered current",
            long ? _ciy_long_impulse! : _ciy_impulse!,
            n,
            I,
            w.data,
            w.keys,
            w.offsets,
            acc,
            extra...,
        )
    end
    _ciy_fields!(st, factors)
    # All Fourier and endpoint kernels write full arrays. Gather indices
    # depend on validated orbits only. The first failure survives every
    # species, including a failed electric or magnetic component.
    for (s, (ps, w, (_, v0))) in enumerate(zip(st.species, st.motion, openings))
        isempty(ps.weight) && continue
        _ch_enqueue!(
            st,
            "implicit Yee particle residual",
            _ciy_force!,
            length(ps.weight),
            w.prediction,
            w.work,
            w.data,
            v0,
            first_trial ? v0 : w.orbit[2],
            ps.weight,
            st.mid_E,
            st.mid_B,
            st.fields.E,
            st.fields.B,
            st.candidate.E,
            st.candidate.B,
            ps.q,
            ps.m,
            kicks[s],
            dt,
            n,
            _ciy_rel(st.configuration),
            response,
            _ciy_endpoint_limit(st.configuration),
        )
    end
    return _ciy_norms(st, "implicit Yee field solve and particle residual")
end

# A Float64 partial sum can overflow even if every work row is finite
# and opposing populations have exactly zero net work. Only that slot
# loses its historical value. The signed bins still contain every row.
function _ciy_previous_work(st)
    return ntuple(5) do d
        if d > 3
            value = sum(st.field_work[d-3])
            return isfinite(value) ? _CH._exact_rational(value) : nothing
        end
        total = zero(Rational{BigInt})
        for w in st.motion
            isempty(w.work[d]) && continue
            value = sum(w.work[d])
            isfinite(value) || return nothing
            total += _CH._exact_rational(value)
        end
        return total
    end
end

# The velocity and field kernels already checked all five per-row values.
# Opposing populations can cancel inside a single species, before the
# rational host sum. Retain historical receipts only for resolved sums.
function _ciy_accumulate_work!(st)
    digits = st.work_digits
    fill!(digits, Int64(0))
    label = "implicit Yee signed work"
    budget = 1 << 38
    for w in st.motion
        count = length(w.work[1])
        budget -= count
        budget >= 0 || throw(ArgumentError("implicit Yee work bin capacity exceeded"))
        _ch_enqueue!(st, label, _ciy_sum_digits!, count, digits, w.work, 0, 5)
    end
    _ch_enqueue!(st, label, _ciy_sum_digits!, st.configuration.n, digits, st.field_work, 3, 5)
    return nothing
end

function _ciy_work(st, reverse_first, last)
    # When all digits vanish the exact sum is zero. The historical
    # sign test can only return that same zero in each channel.
    iszero(last) && iszero(reverse_first) && return ntuple(_ -> zero(Rational{BigInt}), 5)
    skipped = _CYP_BINS - reverse_first
    0 <= skipped < last <= _CYP_BINS || error("Invalid implicit Yee work bin span")
    raw = Array(view(st.work_digits, (5skipped+1):(5last)))
    return ntuple(d -> _ciy_digit_sum(raw, d, 5, skipped), 5)
end

# Keep old streams on their original policy. Never choose between
# policies by comparing a recomputed answer with the saved value.
function _ciy_legacy_work(st, rows)
    previous = _ciy_previous_work(st)
    rate = _CH._exact_rational(min(16eps(Float64), _ciy_endpoint_limit(st.configuration)))
    return ntuple(5) do d
        exact = rows[d]
        prior = previous[d]
        prior === nothing && return exact
        prior == exact && return prior
        sign(prior) == sign(exact) &&
            abs(prior - exact) <= rate * max(1, abs(exact)) &&
            return prior
        return exact
    end
end

function _ciy_report(st, iteration, velocity, factors, legacy)
    (; n, dx, c2) = st.configuration
    limit = _ciy_endpoint_limit(st.configuration)
    (; electric, magnetic) = factors
    f, trial, I = st.fields, st.candidate, st.candidate_impulse
    fill!(st.status, Int64(0))
    _ch_enqueue!(
        st,
        "implicit Yee endpoint Maxwell residual",
        _ciy_maxwell!,
        n,
        st.field_work,
        f.E,
        f.B,
        trial.E,
        trial.B,
        st.mid_E,
        st.mid_B,
        I,
        electric,
        magnetic,
        c2,
        dx,
        limit,
    )
    ampere, faraday = _ciy_norms(st, "implicit Yee endpoint Maxwell residual")
    max(ampere, faraday) <= limit ||
        throw(ArgumentError("CUDA implicit Yee endpoint Maxwell rows failed tolerance"))
    _ciy_charge!(st, trial.rho, [w.orbit for w in st.motion])
    gauss, continuity, first, last = _ciy_constraints!(st, f, trial, I; work = true)
    report = (;
        iterations = iteration,
        velocity_residual = velocity,
        ampere_residual = ampere,
        faraday_residual = faraday,
        gauss,
        continuity,
        work = _ciy_work(st, first, last),
    )
    legacy && return merge(report, (; work = _ciy_legacy_work(st, report.work)))
    return (; report..., work_reduction = _CIY_WORK_POLICY)
end

# For every candidate velocity, solve the complete sourced Maxwell block
# before gathering the actual midpoint fields. Only velocities iterate.
function _ciy_solve!(st, openings, h; legacy = st.last isa _CIYReport)
    factors = _ciy_factors(st.configuration, h, st.reference_courant)
    response = _ciy_response_at(st.configuration, h)
    (; max_iterations) = st.configuration
    limit = _ciy_endpoint_limit(st.configuration)
    for iteration = 1:max_iterations
        first_trial = iteration == 1
        velocity, bound = _ciy_trial!(st, openings, factors, first_trial, response)
        if max(velocity, bound) <= limit
            # The first trial reads the immutable opening velocities directly.
            # Only a first-trial acceptance needs a distinct endpoint copy.
            # Every later trial already owns its predicted velocity vectors.
            if first_trial
                for (w, (_, v0)) in zip(st.motion, openings)
                    foreach(copyto!, w.orbit[2], v0)
                end
            end
            return _ciy_report(st, iteration, velocity, factors, legacy)
        end
        iteration == max_iterations && break
        # Both velocity buffers are private until acceptance. Exchange their
        # roles only after all species have completed the current trial.
        for w in st.motion
            x, velocity = w.orbit
            w.orbit = (x, w.prediction)
            w.prediction = velocity
        end
    end
    throw(ArgumentError("CUDA implicit Yee exhausted its midpoint iteration budget"))
end

function _CH.step!(
    st::_ResidentCUDAImplicitYee,
    species::AbstractVector = st.species;
    dt::Real = st.configuration.dt,
)
    _ces_acquire(st)
    try
        h = _ch_duration(dt, _ciy_variable(st.configuration) ? nothing : st.configuration.dt)
        next = _ces_scope(st) do
            openings = _ciy_ready(st, species)
            _ch_zero(h) && return nothing
            time, step = _CH._validated_step_clock(st.time, st.step, h)
            report = _ciy_solve!(st, openings, h)
            binding = map(st.species, st.motion) do ps, w
                (w.orbit[1], w.orbit[2]..., ps.weight, ps.id, ps.tag)
            end
            CUDA.synchronize(st.stream)
            (time, step, report, binding, openings)
        end
        next === nothing && return st
        time, step, report, binding, openings = next
        for (ps, w, spare) in zip(st.species, st.motion, st.opening_particles)
            ps.x, ps.v = (w.orbit[1],), w.orbit[2]
            w.orbit = spare
        end
        st.binding, st.opening_particles = binding, openings
        st.opening_fields, st.fields, st.candidate = st.fields, st.candidate, st.opening_fields
        st.impulse, st.candidate_impulse = st.candidate_impulse, st.impulse
        st.interval = (time = st.time, step = st.step, dt = h)
        st.time, st.step, st.last = time, step, report
        return st
    finally
        _ces_release(st)
    end
end

include("checkpoint.jl")
