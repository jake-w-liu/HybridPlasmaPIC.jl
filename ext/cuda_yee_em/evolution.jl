include("../resident_yee_subcycles.jl")
include("relativistic_kernels.jl")
include("certified_boris.jl")
include("current_correction.jl")

struct _CYEFields{T}
    E::NTuple{3,_CXVector{T}}
    B::NTuple{3,_CXVector{T}}
    rho::_CXVector{T}
end

struct _CUDAYeeEMMotion{T}
    x::_CXVector{T}
    v::NTuple{3,_CXVector{T}}
    Ep::NTuple{3,_CXVector{T}}
    Bp::NTuple{3,_CXVector{T}}
    scales::NTuple{4,_CXVector{T}}
end

struct _CYEGrid{T}
    n::Tuple{Int}
    L::Tuple{T}
    dx::Tuple{T}
    ik::_CHC
    gain::Float64
end

# The implicit solver uses only the original double precision layouts.
const _CUDAYeeEMFields = _CYEFields{Float64}
const _CUDAYeeEMGrid = _CYEGrid{Float64}
const _CYEParticle = Union{_CXParticle{1,Float32},_CHParticle}

struct _CUDAYeeOpeningPosition{T}
    accepted::Vector{_CXVector{T}}
    candidate::Vector{_CXVector{T}}
end

include("float32.jl")

mutable struct _ResidentCUDAYeeEM{T,F,C,S,K,A} <: _CH.CUDAYeeEMStepper
    const g::_CYEGrid{T}
    const dt::T
    const c::T
    const configuration::C
    const shape::S
    const species::Vector{_CXParticle{1,T}}
    const owners::Tuple{Vararg{_CXParticle{1,T}}}
    const factors::Vector{_CH._BorisSpeciesFactors{T}}
    counts::Vector{Int}
    binding::Vector{
        Tuple{_CXVector{T},_CXVector{T},_CXVector{T},_CXVector{T},_CXVector{T},_CHI,_CHT},
    }
    fields::_CYEFields{T}
    previous::_CYEFields{T}
    candidate::_CYEFields{T}
    previous_velocity::Vector{NTuple{3,_CXVector{T}}}
    motion::Vector{_CUDAYeeEMMotion{T}}
    last_impulse::NTuple{3,_CXVector{T}}
    candidate_impulse::NTuple{3,_CXVector{T}}
    cycles::K
    opening_position::Union{Nothing,_CUDAYeeOpeningPosition{T}}
    offsets::Union{Nothing,_CYEOffsets}
    const wide::A
    const projection::Union{Nothing,_CYEProjection{T}}
    const fourier::F
    const status::_CHStatus
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    initialized::Bool
    time::T
    step::Int
    last_dt::T
    const busy::Threads.Atomic{Bool}
end

_cye_arrays(f::_CYEFields) = (f.E..., f.B..., f.rho)
_cye_arrays(w::_CUDAYeeEMMotion) = (w.x, w.v..., w.Ep..., w.Bp..., w.scales...)
_cye_fields(n, T = Float64) =
    _CYEFields(_cx_vectors(T, (n,)), _cx_vectors(T, (n,)), _cx_array(T, (n,)))
_cye_position_velocity(n, T = Float64) = (_cx_array(T, (n,)), _cx_vectors(T, (n,)))
_cye_particle_certificate(cfg) = haskey(cfg, :boris_certificate)
_cye_orbit_replay(cfg) =
    cfg.dt isa Float32 || _cye_rel_policy(cfg) !== nothing || _cye_particle_certificate(cfg)
function _cye_motion(n, cfg)
    T = typeof(cfg.dt)
    scratch = _cye_particle_certificate(cfg) ? 0 : n
    return _CUDAYeeEMMotion(
        _cx_array(T, (n,)),
        _cx_vectors(T, (n,)),
        _cx_vectors(T, (scratch,)),
        _cx_vectors(T, (scratch,)),
        ntuple(_ -> _cx_array(T, (scratch,)), 4),
    )
end

function _cye_signed(value::Real, name, T = Float64)
    represented = _ch_round_input(T, value)
    isfinite(value) &&
        _ch_supported(represented) &&
        (_CH._particle_stored_zero(value) || !_ch_zero(represented)) ||
        throw(ArgumentError("CUDA Yee EM $name must be zero or normal $T"))
    return represented
end

function _cye_positive(name, x)
    _ch_supported(x) && x > 0 ||
        throw(ArgumentError("CUDA Yee EM $name must be positive and normal"))
    return x
end

_cye_duration(::Type{Float64}, dt, fixed = nothing) = _ch_duration(dt, fixed)
function _cye_duration(::Type{Float32}, dt, fixed = nothing)
    h = _cye_signed(dt, "dt", Float32)
    _CH._stored_nonnegative(dt) && (fixed === nothing || iszero(h) || h == fixed) ||
        throw(ArgumentError("CUDA Yee EM requires a nonnegative fixed dt"))
    return h
end

_cye_leaf(a, n, ctx, dev) = _ch_leaf(a, n, ctx, dev)
_cye_leaf(a::_CXVector{Float32}, n, ctx, dev) = _ch_vector_binding(a, n, ctx, dev)

_cye_phase(initialized, time, step, last, dt::Float64) =
    _ces_phase(initialized, time, step, last, dt)
function _cye_phase(initialized, time, step, last, dt::Float32)
    T = Float32
    initialized === true &&
        time isa T &&
        step isa Int &&
        last isa T &&
        isfinite(time) &&
        step >= 0 &&
        isequal(last, iszero(step) ? zero(T) : dt) &&
        isequal(time, _CH._fixed_step_replayed_time(dt, step)) ||
        throw(ArgumentError("CUDA Yee EM clock differs from its fixed step history"))
    return nothing
end

function _cye_factor(q, m)
    _ch_supported(q) && _ch_supported(m) && m > 0 ||
        throw(ArgumentError("CUDA Yee EM requires normal mass and normal or zero signed charge"))
    qm = q / m
    _ch_supported(qm) && (_ch_zero(q) || !_ch_zero(qm)) ||
        throw(ArgumentError("CUDA Yee EM original q/m exceeds the native range"))
    return _CH._BorisSpeciesFactors(q, m, qm)
end

function _cye_coefficients(h::T, c, dx) where {T}
    Q = _CH._exact_rational
    isless(Q(h) * Q(c), Q(dx)) ||
        throw(ArgumentError("CUDA Yee EM timestep must be strictly below its Maxwell CFL"))
    magnetic = _CH._from_exact(T, Q(h) / (2 * Q(dx)))
    electric = _CH._from_exact(T, Q(h) * Q(c)^2 / Q(dx))
    _cye_positive("magnetic factor", magnetic)
    _cye_positive("electric factor", electric)
    _cye_positive("half duration", h / 2)
    _cye_positive("half cell", dx / 2)
    return magnetic, electric
end

_cye_gauss_multiplier(n, dx::Float32) = _cye_gauss_multiplier(n, Float64(dx))
function _cye_gauss_multiplier(n, dx)
    half_dx = dx / 2
    out = Vector{ComplexF64}(undef, n)
    out[1] = zero(ComplexF64)
    for i = 2:n
        mode = i - 1
        if iseven(n) && mode == n ÷ 2
            out[i] = ComplexF64(half_dx, 0.0)
        else
            signed_mode = mode <= n ÷ 2 ? mode : mode - n
            phase = signed_mode / n
            sine = sinpi(phase)
            imag_part = -half_dx * (cospi(phase) / sine)
            _ch_supported(imag_part) && !_ch_zero(imag_part) ||
                throw(ArgumentError("CUDA Yee EM Gauss inverse mode exceeds the native range"))
            out[i] = ComplexF64(half_dx, imag_part)
        end
    end
    return out
end

_cye_shape_tag(::_CH.CIC) = :nodal_cic_face_top_hat
_cye_shape_tag(::_CH.TSC) = :nodal_tsc_face_linear
_cye_shape_tag(::_CH.PCS) = :nodal_pcs_face_quadratic

function _cye_configuration(g, h, c, background, mean, factors, magnetic, electric, shape)
    return (
        n = g.n,
        L = g.L,
        dx = g.dx,
        gain = g.gain,
        dt = h,
        c = c,
        background_charge = background,
        mean_electric_x = mean,
        factors = Tuple((f.q, f.m, f.qm) for f in factors),
        magnetic_factor = magnetic,
        electric_factor = electric,
        boundary = :periodic,
        shape = _cye_shape_tag(shape),
        source = :represented_endpoint_segment_impulse,
        fields = :synchronized_yee_kdk,
        motion = :synchronized_boris_half_drift_half,
        gauss_init = :backward_difference_dc_projected,
    )
end

_cye_rel_policy(cfg) = get(cfg, :relativistic_mover, nothing)

function _cye_rel_configuration(factors, fine, c)
    Q = _CH._exact_rational
    kicks = map(factors) do f
        factor = Q(f.q) * Q(fine) / (4 * Q(f.m))
        electric = _CH._from_exact(Float64, factor / Q(c))
        magnetic = _CH._from_exact(Float64, factor)
        all(x -> _ch_supported(x) && (_ch_zero(f.q) || !_ch_zero(x)), (electric, magnetic)) ||
            throw(ArgumentError("CUDA Yee relativistic Boris coefficients exceed the native range"))
        (; electric, magnetic)
    end
    power = Int32(exponent(c))
    return (
        policy = :normalized_proper_velocity_boris,
        beta2_max = _CYE_MAX_BETA2,
        light = ldexp(c, -power),
        power = power,
        kicks = Tuple(kicks),
    )
end

function _cye_opening_position(cfg, counts)
    _cye_orbit_replay(cfg) || return nothing
    bank() = map(n -> _cx_array(typeof(cfg.dt), (n,)), counts)
    return _CUDAYeeOpeningPosition(bank(), bank())
end

function _CH.cuda_yee_em_stepper(n::Tuple, L::Tuple, species; kwargs...)
    throw(ArgumentError("CUDA Yee EM requires Float32 or Float64 D1 DeviceMemory particles"))
end

"""
    cuda_yee_em_stepper(n, L, species; dt, c=1, background_charge=0,
                        mean_electric_x=0, E=nothing, B=nothing, shape=CIC(),
                        subcycles=1, relativistic=false, current_correction=:none, boris_certificate=:batch)

Create a resident periodic D1/3V electromagnetic Yee PIC state with matching
Float32 or Float64 particle, grid and field precision. Float32 uses
compensated drifts, wide device deposits and the classical mover.
Select nodal CIC, TSC or PCS with degree-lowered face
weights. Each shape uses matched trajectory currents and synchronized
Boris and Yee stages. Set `relativistic=true` for the proper-velocity
Boris mover. For classical motion use `boris_certificate=:particle` to
bound rounding errors independently during each half kick and save the
opening coordinates for replay. Use `current_correction=:longitudinal` to project face currents
before every electric update. For `subcycles>1`, each published step spans `dt` and runs
that many coupled fine intervals. See
`docs/CUDA_YEE_ELECTROMAGNETIC.md` for the numerical and phase contract.
"""
function _CH.cuda_yee_em_stepper(
    n::Tuple,
    L::Tuple,
    species::AbstractVector;
    dt::Real,
    c::Real = 1,
    background_charge::Real = 0,
    mean_electric_x::Real = 0,
    E = nothing,
    B = nothing,
    shape = _CH.CIC(),
    subcycles = 1,
    relativistic::Bool = false,
    current_correction = :none,
    boris_certificate = :batch,
)
    (boris_certificate === :batch || (boris_certificate === :particle && !relativistic)) || throw(
        ArgumentError("CUDA Yee EM requires :batch or a classical :particle Boris certificate"),
    )
    current_correction === :none ||
        current_correction === :longitudinal ||
        throw(ArgumentError("CUDA Yee EM current_correction must be :none or :longitudinal"))
    shape isa Union{_CH.CIC,_CH.TSC,_CH.PCS} ||
        throw(ArgumentError("CUDA Yee EM requires CIC(), TSC() or PCS() particle shape"))
    Sys.WORD_SIZE == 64 || throw(ArgumentError("CUDA Yee EM requires a 64-bit host"))
    length(n) == length(L) == 1 && n[1] isa Integer && L[1] isa _CXReal ||
        throw(ArgumentError("CUDA Yee EM needs one integer count and Float32 or Float64 length"))
    T = typeof(only(L))
    T === Float32 &&
        relativistic &&
        throw(ArgumentError("CUDA Yee EM relativistic particles require Float64"))
    2 <= n[1] <= _CH_INDEX_LIMIT && n[1] <= maxintfloat(T) ||
        throw(ArgumentError("CUDA Yee EM grid exceeds its index range"))
    grid = _CH.YeeGrid((Int(only(n)),), L; boundaries = (:periodic,))
    count, dx = only(grid.n), only(grid.dx)
    h = _cye_positive("dt", _cye_duration(T, dt))
    speed = _cye_positive("c", _cye_signed(c, "wave speed", T))
    fine, subcycles = _yee_fine_duration(h, subcycles, _CH, "CUDA Yee EM")
    magnetic, electric = _cye_coefficients(fine, speed, dx)
    # The independently rounded multipliers govern the Nyquist mode,
    # even when the exact product of the timestep and speed is below dx.
    Q = _CH._exact_rational
    2 * Q(magnetic) * Q(electric) < 1 || throw(
        ArgumentError(
            "CUDA Yee EM represented fine coefficients exceed the strict Yee stability bound",
        ),
    )
    background = _cye_signed(background_charge, "background charge", T)
    mean = _cye_signed(mean_electric_x, "initial mean Ex", T)
    multiplier = _cye_gauss_multiplier(count, dx)
    gain = maximum(abs, multiplier)
    isfinite(gain) || throw(ArgumentError("CUDA Yee EM Gauss inverse norm exceeds native range"))
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA Yee EM requires nearest rounding and gradual underflow"))
    P = _CXParticle{1,T}
    !isempty(species) &&
        axes(species, 1) == Base.OneTo(length(species)) &&
        all(ps -> ps isa P, species) ||
        throw(ArgumentError("CUDA Yee EM requires matching ordered D1 DeviceMemory populations"))
    owners = P[ps for ps in species]
    factors = [_cye_factor(ps.q, ps.m) for ps in owners]
    rel = relativistic ? _cye_rel_configuration(factors, fine, speed) : nothing
    counts = Int[length(ps.weight) for ps in owners]
    CUDA.functional() && CUDA.cuFFT.functional() ||
        throw(ArgumentError("CUDA Yee EM requires a functional CUDA device and cuFFT"))
    ctx, dev = CUDA.context(owners[1].x[1]), CUDA.device(owners[1].x[1])
    for (ps, k) in zip(owners, counts)
        0 <= k <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("CUDA Yee EM particle count exceeds its index range"))
        foreach(a -> _cye_leaf(a, k, ctx, dev), _cx_binding(ps))
    end
    _ch_independent(Any[a for ps in owners for a in _cx_binding(ps)])
    CUDA.context()
    CUDA.stream()
    return CUDA.context!(ctx) do
        stream = CUDA.CuStream()
        _ch_scope(ctx, stream) do
            ik = _ch_device_vector(multiplier)
            g = _CYEGrid(grid.n, grid.L, grid.dx, ik, gain)
            grid_storage = n -> _cye_fields(n, T)
            vector3 = n -> _cx_vectors(T, (n,))
            fields, previous, candidate =
                grid_storage(count), grid_storage(count), grid_storage(count)
            for a in _cye_arrays(fields)
                fill!(a, zero(eltype(a)))
            end
            cfg = _cye_configuration(
                g,
                h,
                speed,
                background,
                mean,
                factors,
                magnetic,
                electric,
                shape,
            )
            T === Float32 &&
                (cfg = merge(cfg, (; particle_coordinates = :compensated_rounded_endpoint_v1)))
            subcycles == 1 || (cfg = merge(cfg, (subcycles = subcycles, fine_dt = fine)))
            rel === nothing || (cfg = merge(cfg, (relativistic_mover = rel,)))
            boris_certificate === :particle &&
                (cfg = merge(cfg, (; boris_certificate = :particle_radius_v1)))
            if current_correction === :longitudinal
                cfg =
                    merge(cfg, (current_correction = :longitudinal, correction_rtol = sqrt(eps(T))))
            end
            cycles = _yee_cycle_banks(
                count,
                subcycles,
                counts,
                grid_storage,
                vector3,
                n -> _cye_position_velocity(n, T),
            )
            st = _ResidentCUDAYeeEM(
                g,
                h,
                speed,
                cfg,
                shape,
                owners,
                Tuple(owners),
                factors,
                counts,
                [_cx_binding(ps) for ps in owners],
                fields,
                previous,
                candidate,
                map(vector3, counts),
                map(n -> _cye_motion(n, cfg), counts),
                vector3(count),
                vector3(count),
                cycles,
                _cye_opening_position(cfg, counts),
                _cye_offsets(cfg, counts),
                T === Float32 ? (rho = _ch_float(count), impulse = _ch_vector3(count)) : nothing,
                current_correction === :none ? nothing : _cye_projection(count, subcycles, T),
                _ch_fourier(count),
                CUDA.CuArray{Int64,1,CUDA.DeviceMemory}(undef, 3),
                ctx,
                dev,
                stream,
                false,
                zero(T),
                0,
                zero(T),
                Threads.Atomic{Bool}(false),
            )
            _cye_storage(st, owners)
            _cye_particle_values(st, owners)
            for (seed, dest) in ((E, fields.E), (B, fields.B))
                seed === nothing && continue
                seed isa NTuple{3,_CXVector{T}} ||
                    throw(ArgumentError("CUDA Yee EM seed requires three ordinary device vectors"))
                foreach(a -> _cye_leaf(a, count, ctx, dev), seed)
                _ch_independent(Any[_cye_owned(st)..., seed...])
                foreach(copyto!, dest, seed)
            end
            _cye_field_values(st, fields)
            CUDA.synchronize(stream)
            st
        end
    end
end

_CH.cuda_yee_em_stepper(n::Tuple, L::Tuple, ps::_CYEParticle; kwargs...) =
    _CH.cuda_yee_em_stepper(n, L, [ps]; kwargs...)

function _cye_owned(st)
    arrays = Any[
        _cye_arrays(st.fields)...,
        _cye_arrays(st.previous)...,
        _cye_arrays(st.candidate)...,
        st.last_impulse...,
        st.candidate_impulse...,
        st.g.ik,
        st.fourier.input,
        st.fourier.accumulator,
        st.status,
    ]
    if st.cycles !== nothing
        for bank in (st.cycles.accepted, st.cycles.candidate)
            append!(arrays, _yee_cycle_grid_arrays(bank))
        end
        for (x, v) in st.cycles.alternate
            append!(arrays, (x, v...))
        end
    end
    opened = st.opening_position
    if opened !== nothing
        append!(arrays, opened.accepted)
        append!(arrays, opened.candidate)
    end
    append!(arrays, _cye_offset_arrays(st.offsets))
    append!(arrays, _cye_wide_arrays(st.wide))
    append!(arrays, _cye_projection_arrays(st))
    for (ps, motion, previous) in zip(st.species, st.motion, st.previous_velocity)
        append!(arrays, _cx_binding(ps))
        append!(arrays, _cye_arrays(motion))
        append!(arrays, previous)
    end
    return arrays
end

function _cye_storage(st, species; bound = true)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA Yee EM requires nearest rounding and gradual underflow"))
    species isa AbstractVector && axes(species, 1) == Base.OneTo(length(st.species)) ||
        throw(ArgumentError("CUDA Yee EM requires its ordered populations"))
    all(
        length(a) == length(st.species) for
        a in (st.owners, st.binding, st.counts, st.motion, st.previous_velocity, st.factors)
    ) || throw(ArgumentError("CUDA Yee EM workspace and population layout differ"))
    for (i, ps) in enumerate(species)
        f = st.factors[i]
        ps === st.species[i] === st.owners[i] &&
            ps isa _CXParticle{1,typeof(st.dt)} &&
            isequal((ps.q, ps.m), (f.q, f.m)) &&
            isequal((f.q, f.m, f.qm), st.configuration.factors[i]) ||
            throw(ArgumentError("CUDA Yee EM population binding or original factors changed"))
        leaves = _cx_binding(ps)
        np = length(ps.weight)
        0 <= np <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("CUDA Yee EM particle count exceeds its index range"))
        if bound
            np == st.counts[i] && all(j -> leaves[j] === st.binding[i][j], eachindex(leaves)) ||
                throw(ArgumentError("CUDA Yee EM particle leaves changed; call init! explicitly"))
        end
        foreach(a -> _cye_leaf(a, np, st.context, st.device), leaves)
        w = st.motion[i]
        for a in (w.x, w.v..., st.previous_velocity[i]...)
            _cye_leaf(a, bound ? np : length(a), st.context, st.device)
        end
        scratch = _cye_particle_certificate(st.configuration) ? 0 : np
        for a in (w.Ep..., w.Bp..., w.scales...)
            _cye_leaf(a, bound ? scratch : length(a), st.context, st.device)
        end
    end
    opened = st.opening_position
    _cye_orbit_replay(st.configuration) == (opened !== nothing) ||
        throw(ArgumentError("CUDA Yee EM opening-position policy differs"))
    if opened !== nothing
        length(opened.accepted) == length(opened.candidate) == length(species) ||
            throw(ArgumentError("CUDA Yee EM opening-position layout differs"))
        for (i, (accepted, candidate)) in enumerate(zip(opened.accepted, opened.candidate))
            _cye_leaf(accepted, bound ? st.counts[i] : length(accepted), st.context, st.device)
            _cye_leaf(candidate, bound ? st.counts[i] : length(candidate), st.context, st.device)
        end
    end
    n = only(st.g.n)
    _cye_offset_storage(st, species, bound)
    for a in _cye_wide_arrays(st.wide)
        _cye_leaf(a, n, st.context, st.device)
    end
    for a in _cye_projection_arrays(st)
        _cye_leaf(a, n, st.context, st.device)
    end
    if st.cycles !== nothing
        length(st.cycles.alternate) == length(species) ||
            throw(ArgumentError("CUDA Yee EM fine particle workspace differs"))
        for (i, (x, v)) in enumerate(st.cycles.alternate)
            for a in (x, v...)
                _cye_leaf(a, bound ? st.counts[i] : length(a), st.context, st.device)
            end
        end
        for bank in (st.cycles.accepted, st.cycles.candidate)
            length(bank.fields) == st.configuration.subcycles - 1 &&
                length(bank.impulses) == st.configuration.subcycles ||
                throw(ArgumentError("CUDA Yee EM fine field workspace differs"))
            for a in _yee_cycle_grid_arrays(bank)
                _cye_leaf(a, n, st.context, st.device)
            end
        end
    end
    for a in (
        _cye_arrays(st.fields)...,
        _cye_arrays(st.previous)...,
        _cye_arrays(st.candidate)...,
        st.last_impulse...,
        st.candidate_impulse...,
        st.g.ik,
        st.fourier.input,
        st.fourier.accumulator,
    )
        _cye_leaf(a, n, st.context, st.device)
    end
    for plan in (st.fourier.forward, st.fourier.inverse)
        plan.ctx == st.context &&
            plan.input_size == st.g.n &&
            plan.output_size == st.g.n &&
            plan.region == (1,) &&
            _cuda_fft_handle_active(plan.handle) ||
            throw(ArgumentError("CUDA Yee EM Gauss FFT plan binding changed"))
    end
    _cye_leaf(st.status, 3, st.context, st.device)
    _ch_independent(_cye_owned(st))
    return nothing
end

function _cye_field_values(st, f)
    _ch_launch!(st, "Yee EM fields", _ch_vector_values!, only(st.g.n), _cye_arrays(f))
    minimum(f.B[1]) == maximum(f.B[1]) ||
        throw(ArgumentError("CUDA Yee EM requires constant longitudinal B"))
    return nothing
end

function _cye_particle_values(st, species)
    _cye_rel_policy(st.configuration) === nothing && return _ces_particle_values(st, species)
    for ps in species
        _ch_launch!(
            st,
            "Yee EM relativistic particle values",
            _cye_rel_particle_values!,
            length(ps.weight),
            only(ps.x),
            ps.v,
            ps.weight,
            only(st.g.L),
            st.c,
        )
    end
    return nothing
end

function _cye_boundary(st, species)
    _cye_storage(st, species)
    _cye_phase(st.initialized, st.time, st.step, st.last_dt, st.dt)
    _cye_particle_values(st, species)
    _cye_check_offsets!(st, species)
    _cye_field_values(st, st.fields)
    return nothing
end

function _cye_check_pcs_locations!(st, x)
    st.shape isa _CH.PCS || return nothing
    _ch_launch!(
        st,
        "Yee EM PCS chart",
        _cye_pcs_locations!,
        length(x),
        x,
        only(st.g.L),
        only(st.g.dx),
        only(st.g.n),
    )
    return nothing
end

function _cye_deposit_charge!(st, rho, positions, species)
    n, L, dx = only(st.g.n), only(st.g.L), only(st.g.dx)
    output = rho
    rho = st.wide === nothing ? output : st.wide.rho
    fill!(rho, Float64(st.configuration.background_charge))
    for (x, ps) in zip(positions, species)
        if _ch_zero(ps.q)
            # The neutral shortcut bypasses both charged kernels. Still
            # enforce the PCS restart chart at the seed and each endpoint.
            _cye_check_pcs_locations!(st, x)
            continue
        end
        _ch_launch!(
            st,
            "Yee EM charge",
            _cye_deposit!,
            length(x),
            rho,
            x,
            ps.weight,
            ps.q,
            L,
            dx,
            n,
            st.shape,
        )
    end
    _cye_finish_deposit!(st, "Yee EM represented charge", (output,), (rho,), n)
    return nothing
end

function _cye_bootstrap!(st, f)
    n = only(st.g.n)
    scale = _ch_fft_scale(st, (f.rho,))
    _ch_forward!(st, f.rho, scale)
    _ch_launch!(
        st,
        "Yee Gauss inverse",
        _cye_gauss_mode!,
        n,
        st.fourier.accumulator,
        st.fourier.input,
        st.g.ik,
    )
    _ch_inverse_store!(st, f.E[1], scale)
    mean = Float64(st.configuration.mean_electric_x)
    if !_ch_zero(mean)
        _ch_launch!(st, "Yee Ex mean", _cye_electric_mean!, n, f.E[1], mean)
    end
    return nothing
end

# The longitudinal mean is a separate degree of freedom from Gauss.
# Sum the represented rows in signed bins on the device. A grid has
# fewer than 2^31 cells, so each 24-bit bin fits in an Int64.
function _cye_initial_electric_sum(st, f, n)
    digits = _CHStatus(undef, _CYP_BINS)
    return try
        fill!(digits, Int64(0))
        _ch_launch!(st, "Yee initial mean", _ciy_sum_digits!, n, digits, (f.E[1],), 0, 1)
        _ciy_digit_sum(Array(digits))
    finally
        CUDA.unsafe_free!(digits)
    end
end

function _cye_projected_bootstrap!(st, f)
    # Removing only the transformed DC coefficient can leave roundoff
    # from a large constant density in every other mode. Strip an exact
    # shift before cuFFT when the samples share a sign and lie within
    # a factor of two. Sterbenz subtraction then preserves every contrast.
    lo, hi = minimum(f.rho), maximum(f.rho)
    if lo == hi
        mean = Float64(st.configuration.mean_electric_x)
        fill!(f.E[1], iszero(mean) ? 0.0 : mean)
        return nothing
    elseif (lo > 0 && hi <= 2lo) || (hi < 0 && lo >= 2hi)
        # The forward transform consumes its input before the inverse
        # writes Ex. Keep the original deposit for diagnostics and replay.
        f.E[1] .= f.rho .- lo
        return _cye_bootstrap!(st, (; rho = f.E[1], E = f.E))
    end
    return _cye_bootstrap!(st, f)
end

function _cye_explicit_seed!(st, f)
    if st.wide === nothing
        _cye_projected_bootstrap!(st, f)
    else
        # Apply the inverse and bias in binary64, then check the stored
        # binary32 field itself, including its independent harmonic mode.
        w = st.wide
        w.rho .= f.rho
        _cye_projected_bootstrap!(st, (; rho = w.rho, E = w.impulse))
        _cye_finish_deposit!(st, "Yee initial Ex", (f.E[1],), (w.impulse[1],), only(st.g.n))
    end
    bias = st.configuration.mean_electric_x
    iszero(bias) && return nothing
    n = only(st.g.n)
    if st.wide !== nothing
        st.wide.impulse[1] .= f.E[1]
        f = (; E = st.wide.impulse)
    end
    total = _cye_initial_electric_sum(st, f, n)
    target = n * _CH._exact_rational(bias)
    abs(total - target) <= _CH._exact_rational(sqrt(eps(typeof(bias)))) * abs(target) ||
        throw(ArgumentError("CUDA Yee EM initial mean Ex is unresolved"))
    return nothing
end

function _cye_kick!(st, motion, input, x, fields, population, h)
    factor = st.factors[population]
    if _ch_zero(factor.q)
        foreach(copyto!, motion.v, input)
        return nothing
    end
    count = length(x)
    count == 0 && return nothing
    if _cye_particle_certificate(st.configuration)
        _ch_launch!(
            st,
            "Yee EM particle Boris certificate",
            _cye_particle_kick!,
            count,
            motion.v,
            input,
            x,
            fields.E,
            fields.B,
            only(st.g.L),
            only(st.g.dx),
            only(st.g.n),
            st.shape,
            factor.q,
            factor.m,
            h / 2,
        )
        return nothing
    end
    _ch_launch!(
        st,
        "Yee EM matched gather",
        _cye_gather!,
        count,
        motion.Ep,
        motion.Bp,
        fields.E,
        fields.B,
        x,
        only(st.g.L),
        only(st.g.dx),
        only(st.g.n),
        st.shape,
    )
    rel = _cye_rel_policy(st.configuration)
    if rel !== nothing
        (; electric, magnetic) = rel.kicks[population]
        _ch_launch!(
            st,
            "Yee EM relativistic proper-velocity Boris half kick",
            _cye_rel_boris!,
            count,
            motion.v,
            input,
            motion.Ep,
            motion.Bp,
            electric,
            magnetic,
            st.c,
            rel.light,
            rel.power,
        )
        return nothing
    end
    half = h / 2
    hk = factor.qm * half / 2
    scales = _ch_scales(st, motion, input, hk, Val(:boris))
    admitted, _ = _CH._boris_batch_admission(hk, factor, half, scales...)
    admitted ||
        throw(ArgumentError("CUDA Yee EM Boris half kick needs unavailable native completion"))
    _ch_launch!(
        st,
        "Yee EM Boris half kick",
        _cye_boris!,
        count,
        motion.v,
        input,
        motion.Ep,
        motion.Bp,
        factor.qm,
        half,
    )
    return nothing
end

function _cye_field_step!(st, n, fields, trial, impulse)
    B, E = fields.B, fields.E
    magnetic, electric = st.configuration.magnetic_factor, st.configuration.electric_factor
    _ch_launch!(st, "Yee magnetic half step", _cye_magnetic!, n, trial.B, B, E, magnetic, n)
    _ch_launch!(
        st,
        impulse === nothing ? "Yee vacuum electric step" : "Yee sourced electric step",
        _cye_electric!,
        n,
        trial.E,
        E,
        trial.B,
        impulse,
        electric,
        n,
    )
    _ch_launch!(
        st,
        "Yee magnetic final half step",
        _cye_magnetic!,
        n,
        trial.B,
        trial.B,
        trial.E,
        magnetic,
        n,
    )
    return nothing
end

function _cye_substep!(st, species, input, motion, old, next, impulse, h, stage)
    L, dx, n = only(st.g.L), only(st.g.dx), only(st.g.n)
    raw_impulse = st.wide === nothing ? impulse : st.wide.impulse
    foreach(a -> fill!(a, 0.0), raw_impulse)
    for (i, (ps, (x, v), w)) in enumerate(zip(species, input, motion))
        _cye_kick!(st, w, v, x, old, i, h)
        _ch_launch!(
            st,
            "Yee EM drift and trajectory impulse",
            _cye_drift_current!,
            length(x),
            w.x,
            raw_impulse,
            x,
            w.v,
            _cye_stage_offsets(st.offsets, i, stage),
            ps.weight,
            ps.q,
            h,
            L,
            dx,
            n,
            st.shape,
        )
    end
    _cye_deposit_charge!(st, next.rho, (w.x for w in motion), species)
    _cye_finish_deposit!(st, "Yee EM represented impulse", impulse, raw_impulse, n)
    if st.projection !== nothing
        raw = st.projection.trial[stage]
        copyto!(raw, impulse[1])
        _cye_project!(st, impulse[1], raw, old.rho, next.rho)
    end
    _cye_field_step!(st, n, old, next, impulse)
    for (i, w) in enumerate(motion)
        _ch_zero(st.factors[i].q) || _cye_kick!(st, w, w.v, w.x, next, i, h)
    end
    _cye_field_values(st, next)
    return nothing
end

function _cye_accumulate_impulse!(status, macro_impulse, fine, count)
    i = _ch_index()
    if i <= count
        @inbounds for d = 1:3
            combined = CUDA.add_rn(macro_impulse[d][i], fine[d][i])
            _ch_supported(combined) || _ch_flag!(status, 5, i, d)
            macro_impulse[d][i] = combined
        end
    end
    return nothing
end

function _cye_subcycle_proposal(st, species, input, impulse)
    cfg, cycles = st.configuration, st.cycles
    bank = cycles.candidate
    odd = st.motion
    even =
        [_CUDAYeeEMMotion(x, v, w.Ep, w.Bp, w.scales) for ((x, v), w) in zip(cycles.alternate, odd)]
    preceding = st.fields
    for k = 1:cfg.subcycles
        motion = isodd(k) ? odd : even
        next = k == cfg.subcycles ? st.candidate : bank.fields[k]
        fine_impulse = bank.impulses[k]
        _cye_substep!(st, species, input, motion, preceding, next, fine_impulse, cfg.fine_dt, k)
        if k == 1
            foreach(copyto!, impulse, fine_impulse)
        else
            _ch_launch!(
                st,
                "Yee EM macro current impulse",
                _cye_accumulate_impulse!,
                only(st.g.n),
                impulse,
                fine_impulse,
            )
        end
        preceding = next
        input = ((w.x, w.v) for w in motion)
    end
    final, spare = isodd(cfg.subcycles) ? (odd, even) : (even, odd)
    accepted =
        (accepted = bank, candidate = cycles.accepted, alternate = [(w.x, w.v) for w in spare])
    return final, accepted
end

function _cye_commit!(st, prepared)
    prepared.cycles isa typeof(st.cycles) ||
        throw(ArgumentError("CUDA Yee EM prepared fine workspace differs from its owner"))
    # All candidate writes and context/stream restoration precede these
    # prepared, ordinary typed host pointer stores.
    for (ps, leaves) in zip(st.species, prepared.binding)
        ps.x = (leaves[1],)
        ps.v = (leaves[2], leaves[3], leaves[4])
        ps.weight, ps.id, ps.tag = leaves[5], leaves[6], leaves[7]
    end
    st.fields, st.previous, st.candidate = prepared.fields, prepared.previous, prepared.candidate
    st.previous_velocity, st.motion = prepared.previous_velocity, prepared.motion
    st.last_impulse, st.candidate_impulse = prepared.last_impulse, st.last_impulse
    st.cycles, st.opening_position = prepared.cycles, prepared.opening_position
    st.offsets = prepared.offsets
    p = st.projection
    if p !== nothing && prepared.step > 0
        p.accepted, p.trial = p.trial, p.accepted
    end
    st.counts, st.binding = prepared.counts, prepared.binding
    st.time, st.step, st.last_dt = prepared.time, prepared.step, prepared.last_dt
    st.initialized = true
    return st
end

function _CH.init!(st::_ResidentCUDAYeeEM, species::AbstractVector = st.species)
    _ces_acquire(st)
    try
        prepared = _ces_scope(st) do
            _cye_storage(st, species; bound = false)
            _cye_particle_values(st, species)
            counts = Int[length(ps.weight) for ps in species]
            n = only(st.g.n)
            T = typeof(st.dt)
            previous = _cye_fields(n, T)
            previous_velocity = map(k -> _cx_vectors(T, (k,)), counts)
            offsets = _cye_offsets(st.configuration, counts)
            motion = map(n -> _cye_motion(n, st.configuration), counts)
            opening_position = _cye_opening_position(st.configuration, counts)
            cycles =
                st.cycles === nothing ? nothing :
                merge(st.cycles, (alternate = map(k -> _cye_position_velocity(k, T), counts),))
            arrays =
                Any[_cye_owned(st)..., _cye_arrays(previous)..., _cye_offset_arrays(offsets)...]
            for (v, w) in zip(previous_velocity, motion)
                append!(arrays, v)
                append!(arrays, _cye_arrays(w))
            end
            if cycles !== nothing
                for (x, v) in cycles.alternate
                    append!(arrays, (x, v...))
                end
            end
            if opening_position !== nothing
                append!(arrays, opening_position.accepted)
                append!(arrays, opening_position.candidate)
            end
            _ch_independent(arrays)
            if opening_position !== nothing
                for (x, ps) in zip(opening_position.accepted, species)
                    copyto!(x, only(ps.x))
                end
            end
            for (v, ps) in zip(previous_velocity, species)
                foreach(copyto!, v, ps.v)
            end
            fields = st.candidate
            for c = 2:3
                copyto!(fields.E[c], st.fields.E[c])
            end
            foreach(copyto!, fields.B, st.fields.B)
            _cye_deposit_charge!(st, fields.rho, (ps.x[1] for ps in species), species)
            _cye_explicit_seed!(st, fields)
            _cye_field_values(st, fields)
            foreach(copyto!, _cye_arrays(previous), _cye_arrays(fields))
            last_impulse = st.candidate_impulse
            foreach(a -> fill!(a, zero(eltype(a))), last_impulse)
            binding = [_cx_binding(ps) for ps in species]
            CUDA.synchronize(st.stream)
            (;
                fields,
                previous,
                candidate = st.fields,
                previous_velocity,
                motion,
                last_impulse,
                cycles,
                opening_position,
                offsets,
                counts,
                binding,
                time = zero(T),
                step = 0,
                last_dt = zero(T),
            )
        end
        return _cye_commit!(st, prepared)
    finally
        _ces_release(st)
    end
end

function _CH.step!(st::_ResidentCUDAYeeEM, species::AbstractVector = st.species; dt::Real = st.dt)
    _ces_acquire(st)
    try
        h = _cye_duration(typeof(st.dt), dt, st.dt)
        prepared = _ces_scope(st) do
            _cye_boundary(st, species)
            _ch_zero(h) && return nothing
            time, step = _CH._validated_step_clock(st.time, st.step, h)
            impulse = st.candidate_impulse
            input = ((only(ps.x), ps.v) for ps in species)
            final, cycles = if st.cycles === nothing
                _cye_substep!(st, species, input, st.motion, st.fields, st.candidate, impulse, h, 1)
                st.motion, nothing
            else
                _cye_subcycle_proposal(st, species, input, impulse)
            end
            binding =
                [(w.x, w.v..., ps.weight, ps.id, ps.tag) for (ps, w) in zip(species, final)]
            previous_velocity = [ps.v for ps in species]
            motion = [
                _CUDAYeeEMMotion(ps.x[1], old, w.Ep, w.Bp, w.scales) for
                (ps, old, w) in zip(species, st.previous_velocity, st.motion)
            ]
            opened = st.opening_position
            opening_position = if opened === nothing
                nothing
            else
                for (x, ps) in zip(opened.candidate, species)
                    copyto!(x, only(ps.x))
                end
                _CUDAYeeOpeningPosition(opened.candidate, opened.accepted)
            end
            CUDA.synchronize(st.stream)
            (;
                fields = st.candidate,
                previous = st.fields,
                candidate = st.previous,
                previous_velocity,
                motion,
                last_impulse = impulse,
                cycles,
                opening_position,
                offsets = _cye_advance_offsets(st.offsets, st.configuration),
                counts = st.counts,
                binding,
                time,
                step,
                last_dt = h,
            )
        end
        prepared === nothing && return st
        return _cye_commit!(st, prepared)
    finally
        _ces_release(st)
    end
end

_CH.init!(st::_ResidentCUDAYeeEM, ps::_CYEParticle) = _CH.init!(st, [ps])
_CH.step!(st::_ResidentCUDAYeeEM, dt::Real) = _CH.step!(st; dt)
_CH.step!(st::_ResidentCUDAYeeEM, species::AbstractVector, dt::Real) = _CH.step!(st, species; dt)
_CH.step!(st::_ResidentCUDAYeeEM, ps::_CYEParticle; dt::Real = st.dt) = _CH.step!(st, [ps]; dt)
_CH.step!(st::_ResidentCUDAYeeEM, ps::_CYEParticle, dt::Real) = _CH.step!(st, ps; dt)

include("vacuum.jl")
