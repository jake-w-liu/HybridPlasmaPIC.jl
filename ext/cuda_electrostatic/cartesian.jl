# Synchronized velocity Verlet with an optional endpoint source. Only the proposed particles and
# fields are written before the last status check. Accepted and proposed roles
# swap together, including the compensating Float32 displacement.
mutable struct _CartesianES{T,P,G,C,S,F,W,A,H,B,R} <: _CH.CUDAElectrostaticStepper
    const g::G
    const configuration::C
    const dt::T
    const shape::S
    const species::Vector{P}
    const owners::Tuple{Vararg{P}}
    bindings::Vector{Tuple}
    fields::F
    candidate::F
    motion::Vector{W}
    bath::B
    bath_binding::B
    bath_prior_weight::Bool
    coulomb::R
    pair_supply::Union{Nothing,_CESPairPhase}
    pair_origin::UInt64
    pair_prefix::Union{Nothing,NTuple{2,Tuple{_CXVector{T},_CHI,_CHT}}}
    photo_stock::Union{Nothing,_CESPhotoStock}
    const raw::A
    const fourier::H
    const status::_CHStatus
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    const busy::Threads.Atomic{Bool}
    initialized::Bool
    time::T
    step::Int
end

_cex_fields(T, n) = (; rho = _cx_array(T, n), E = _cx_vectors(T, n))
include("cartesian_relativistic.jl")
include("cartesian_coulomb.jl")
function _cex_motion(::Val{D}, T, k, cfg, s) where {D}
    w = (
        x = ntuple(_ -> _cx_array(T, (k,)), Val(D)),
        v = _cx_vectors(T, (k,)),
        offsets = T === Float32 ? _cx_offset_buffers(Val(D), k) : nothing,
        bath = _cex_bath_motion(T, k, _ces_bath(cfg), s),
        coulomb = _cex_coulomb_motion(T, k, cfg, s),
    )
    return _cexr(cfg) ? _cexr_motion(w, T, k) : w
end

_CH.cuda_electrostatic_stepper(n::Tuple, L::Tuple, ps::_CH.ParticleSet; kwargs...) =
    _CH.cuda_electrostatic_stepper(n, L, [ps]; kwargs...)

function _cex_scalar(T, x, name)
    y = _ch_round_input(T, x)
    isfinite(x) && _ch_supported(y) && (!iszero(y) || _CH._particle_stored_zero(x)) || throw(
        ArgumentError(
            "CUDA electrostatic $name must be represented by zero or a normal value in $T",
        ),
    )
    return y
end

function _cex_kick(ps, dt::T) where {T}
    _ch_supported(ps.q) && _ch_supported(ps.m) && ps.m > 0 ||
        throw(ArgumentError("invalid CUDA electrostatic species charge or mass"))
    Q = _CH._exact_rational
    coefficient = _CH._from_exact(T, Q(ps.q) * Q(dt) / (2 * Q(ps.m)))
    _ch_supported(coefficient) && (iszero(ps.q) || !iszero(coefficient)) ||
        throw(ArgumentError("CUDA electrostatic half kick outside normal range"))
    return coefficient
end

include("cartesian_signed.jl")
include("cartesian_growth.jl")

function _cex_stepper(
    n,
    L,
    species;
    dt,
    background_charge,
    shape,
    velocity_bath,
    coulomb,
    source_order,
    pair_supply,
    photoionization,
    charge_sum,
    relativistic_c,
)
    D = length(n)
    1 <= D <= 3 &&
        D == length(L) &&
        all(k -> k isa Integer && !(k isa Bool) && 2 <= k <= _CH_INDEX_LIMIT, n) || throw(
        ArgumentError("CUDA electrostatic requires one to three integer counts of at least two"),
    )
    T = typeof(first(L))
    T <: _CXReal && L isa NTuple{D,T} ||
        throw(ArgumentError("CUDA electrostatic lengths require matching Float32 or Float64"))
    n = map(Int, n)
    prod(big.(n)) <= _CH_INDEX_LIMIT && all(k -> k <= maxintfloat(T), n) ||
        throw(ArgumentError("CUDA electrostatic grid exceeds chart index limits"))
    shape isa Union{_CH.NGP,_CH.CIC,_CH.TSC,_CH.PCS} ||
        throw(ArgumentError("unsupported CUDA electrostatic shape"))
    h = _cex_scalar(T, dt, "dt")
    h > 0 || throw(ArgumentError("CUDA electrostatic requires a fixed positive dt"))
    bg = _cex_scalar(T, background_charge, "background charge")
    P = _CXParticle{D,T}
    axes(species, 1) == Base.OneTo(length(species)) &&
        !isempty(species) &&
        all(ps -> ps isa P, species) ||
        throw(ArgumentError("CUDA electrostatic requires matching DeviceMemory populations"))
    rows = P[ps for ps in species]
    ctx, dev = CUDA.context(rows[1].weight), CUDA.device(rows[1].weight)
    for ps in rows
        _cx_check_particles(ps, (ps.q, ps.m), ctx, dev)
    end
    _ch_independent(Any[a for ps in rows for a in _cx_binding(ps)])
    foreach(x -> _cx_normal(x, "domain length"), L)
    m = _CH.SpectralOperators._fourier_metadata(n, L)
    foreach(x -> _cx_normal(x, "cell width"), m.dx)
    volume = _cx_normal(_cx_cell_volume(m.dx), "cell volume")
    gain = zero(T)
    for axis in m.kvec, k in axis
        iszero(k) && continue
        _cx_normal(abs(k), "wave number")
        gain = max(gain, _cx_normal(inv(abs(k)), "inverse wave number"))
    end
    cfg = (;
        n,
        L,
        dx = m.dx,
        dt = h,
        background_charge = bg,
        shape = nameof(typeof(shape)),
        scalars = Tuple((ps.q, ps.m) for ps in rows),
        half_kick = Tuple(_cex_kick(ps, h) for ps in rows),
    )
    if charge_sum === :signed_bins || pair_supply !== nothing || photoionization !== nothing
        _cex_bin_layout(rows, cfg, shape)
        cfg = merge(cfg, (; charge_sum = :signed_bins_v1))
    end
    if relativistic_c !== nothing
        light = _cex_scalar(T, relativistic_c, "light speed")
        !(relativistic_c isa Bool) && light > 0 ||
            throw(ArgumentError("CUDA electrostatic light speed must be positive"))
        cfg = merge(cfg, (; relativistic_c = light, kinematics = :proper_verlet_v1))
    end
    bath = _ces_bath_configuration(velocity_bath, h, rows)
    bath === nothing || (cfg = merge(cfg, (; velocity_bath = bath)))
    collision = _ces_coulomb_configuration(coulomb, Float64(h), rows, m.dx)
    if collision !== nothing
        collision = merge(
            collision,
            (;
                cell_policy = :cartesian_closing_column_major_v1,
                endpoint_policy = :native_pair_and_reuse_endpoint_v1,
            ),
        )
        cfg = merge(cfg, (; coulomb = collision))
    end
    source_order === nothing || (cfg = merge(cfg, (; source_order)))
    cfg = _cex_growth_config(cfg, rows, shape, pair_supply, photoionization)
    CUDA.functional() && CUDA.cuFFT.functional() ||
        throw(ArgumentError("CUDA electrostatic requires CUDA and cuFFT"))
    CUDA.context()
    CUDA.stream()
    return CUDA.context!(ctx) do
        stream = CUDA.CuStream()
        _ch_scope(ctx, stream) do
            g = (; n, L, dx = m.dx, volume, gain, k = map(a -> _CXVector{T}(a), m.kvec))
            input = _cx_array(Complex{T}, n)
            accumulator = similar(input)
            dims = ntuple(identity, D)
            fft = (;
                input,
                accumulator,
                decision = _cx_array(T, (2,)),
                forward = CUDA.cuFFT.plan_fft!(input, dims),
                inverse = CUDA.cuFFT.plan_bfft!(accumulator, dims),
            )
            motion =
                [_cex_motion(Val(D), T, length(ps.weight), cfg, i) for (i, ps) in enumerate(rows)]
            initial_bath = bath === nothing ? nothing : _ces_zero_bath(zero(UInt64))
            st = _CartesianES(
                g,
                cfg,
                h,
                shape,
                rows,
                Tuple(rows),
                Tuple[_cx_binding(ps) for ps in rows],
                _cex_fields(T, n),
                _cex_fields(T, n),
                motion,
                initial_bath,
                initial_bath,
                false,
                collision === nothing ? nothing : _ces_zero_coulomb(zero(UInt64), collision),
                nothing,
                zero(UInt64),
                nothing,
                nothing,
                _cex_signed(cfg) ? _CHStatus(undef, _cex_bins(T) * prod(n)) : _cx_array(Float64, n),
                fft,
                _CHStatus(undef, 3),
                ctx,
                dev,
                stream,
                Threads.Atomic{Bool}(false),
                false,
                zero(T),
                0,
            )
            _cex_storage(st, rows)
            _cex_values(st, rows, motion, false; seed = true)
            return st
        end
    end
end

function _cex_storage(st, species; rebind = false)
    axes(species) == axes(st.species) == axes(st.bindings) == axes(st.motion) &&
        length(species) == length(st.owners) == length(st.configuration.scalars) ||
        throw(ArgumentError("CUDA electrostatic population layout changed"))
    settings = _ces_bath(st.configuration)
    _cex_bath_phase(st, st.bath, st.step)
    _cex_source_epochs(st.bath, st.coulomb)
    rebind || _ces_validate_coulomb(
        _ces_coulomb(st.configuration),
        st.coulomb,
        st.step,
        species,
        prod(st.g.n),
    )
    ctx, dev, n = st.context, st.device, st.g.n
    arrays = Any[]
    _cex_growth_storage!(arrays, st)
    for (i, ps) in enumerate(species)
        ps === st.species[i] === st.owners[i] ||
            throw(ArgumentError("CUDA electrostatic population order changed"))
        _cx_check_particles(ps, st.configuration.scalars[i], ctx, dev)
        leaves = _cx_binding(ps)
        rebind ||
            leaves === st.bindings[i] ||
            throw(ArgumentError("CUDA electrostatic particle leaves changed"))
        append!(arrays, leaves)
        w = st.motion[i]
        _cex_coulomb_storage!(arrays, st, w.coulomb, ps, i, rebind)
        if w.bath !== nothing
            k = _cex_bath_active(settings, i) ? length(ps.weight) : 0
            for a in (w.bath.before..., w.bath.spare..., w.bath.transfer)
                _ch_vector_binding(a, rebind ? length(a) : k, ctx, dev)
                push!(arrays, a)
            end
        end
        tails = w.offsets === nothing ? () : (w.offsets.accepted..., w.offsets.proposed...)
        proper = _cexr(st.configuration) ? _cexr_arrays(w) : ()
        for a in (w.x..., w.v..., tails..., proper...)
            _ch_vector_binding(a, rebind ? length(a) : length(ps.weight), ctx, dev)
            push!(arrays, a)
        end
    end
    f, c, fft = st.fields, st.candidate, st.fourier
    if _cex_signed(st.configuration)
        _cex_bin_layout(species, st.configuration, st.shape)
        _ch_vector_binding(st.raw, _cex_bins(typeof(st.dt)) * prod(n), ctx, dev)
    else
        _cx_check_array(st.raw, n, ctx, dev)
    end
    push!(arrays, st.raw)
    for a in (f.rho, f.E..., c.rho, c.E..., fft.input, fft.accumulator)
        _cx_check_array(a, n, ctx, dev)
        push!(arrays, a)
    end
    _ch_vector_binding(fft.decision, 2, ctx, dev)
    push!(arrays, fft.decision)
    for (axis, nk) in zip(st.g.k, n)
        _cx_check_array(axis, (nk,), ctx, dev)
        push!(arrays, axis)
    end
    for plan in (fft.forward, fft.inverse)
        plan.ctx == ctx &&
            plan.input_size == n &&
            plan.output_size == n &&
            Tuple(plan.region) == ntuple(identity, length(n)) &&
            _cuda_fft_handle_active(plan.handle) ||
            throw(ArgumentError("CUDA electrostatic FFT plan context/shape/handle changed"))
    end
    _ch_vector_binding(st.status, 3, ctx, dev)
    push!(arrays, st.status)
    _ch_independent(arrays)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA electrostatic requires nearest rounding and gradual underflow"))
    return nothing
end

function _cex_values(st, rows, motion, primed, f = nothing; seed = false)
    label = "electrostatic boundary"
    fill!(st.status, Int64(0))
    for (i, ps) in enumerate(rows)
        offsets = motion[i].offsets
        _ch_enqueue!(
            st,
            label,
            _cx_particles!,
            length(ps.weight),
            ps.x,
            ps.v,
            ps.weight,
            st.g.L,
            offsets === nothing ? nothing : offsets.accepted,
            primed,
        )
        if _cexr(st.configuration)
            w = motion[i]
            light = st.configuration.relativistic_c
            if seed
                _ch_enqueue!(st, label, _cexr_seed!, length(ps.weight), w.u, w.v, ps.v, light)
            else
                _ch_enqueue!(st, label, _cexr_check!, length(ps.weight), ps.v, w.u, light)
            end
        end
    end
    f === nothing ||
        _ch_enqueue!(st, label, _cex_field_values!, length(f.rho), f.rho, f.E, length(st.g.n))
    _ch_status!(st.status, st.stream, label)
    st.coulomb === nothing || _ces_coulomb_admit_weights(st, rows, motion)
    return nothing
end

function _cex_clock(st, time, step)
    time isa typeof(st.dt) &&
        step isa Int &&
        step >= 0 &&
        isequal(time, _CH._fixed_step_replayed_time(st.dt, step)) ||
        throw(ArgumentError("CUDA electrostatic clock differs from its fixed interval"))
    return nothing
end

function _cex_boundary(st, species)
    st.initialized || throw(ArgumentError("CUDA electrostatic is not initialized"))
    _cex_clock(st, st.time, st.step)
    _cex_storage(st, species)
    if st.bath !== nothing
        st.pair_supply === nothing ||
            _cex_bath_history(st.configuration, st.bath, st.pair_supply, st.bath_prior_weight)
        # The next step retires the only device replay witness. Check the
        # published receipt before its total can enter the older history.
        _ces_bound_bath(st)
    end
    _cex_values(st, species, st.motion, st.step != 0, st.fields)
    st.pair_supply === nothing && return nothing
    # Before the first birth no issued ID can witness a changed origin.
    # Retain the maximum validated at initialization or restore.
    st.pair_supply.initial_max_id == st.pair_origin ||
        throw(ArgumentError("Cartesian source ID origin differs from the loaded prefix"))
    return _cex_check_growth(
        st,
        species,
        st.motion,
        st.pair_supply,
        st.pair_prefix,
        st.photo_stock,
        st.time,
        st.step,
    )
end

# Charge replay shares all marker arithmetic with the solve. Atomic order
# is allowed to vary only in the nonnegative Float64 node reductions.
function _cex_scatter!(st, f, rows, positions; replay = false, source = nothing)
    g = st.g
    _cex_signed(st.configuration) &&
        return _cex_signed_scatter!(st, f, rows, positions, replay, source)
    label = "electrostatic scatter"
    count = length(f.rho)
    lower, upper = f.E[1], f.E[2]
    if replay
        fill!(lower, st.configuration.background_charge)
        fill!(upper, st.configuration.background_charge)
    else
        fill!(f.rho, st.configuration.background_charge)
    end
    fill!(st.status, Int64(0))
    for (ps, x) in zip(rows, positions)
        (iszero(ps.q) || isempty(ps.weight)) && continue
        fill!(st.raw, 0.0)
        np = length(ps.weight)
        _ch_enqueue!(st, label, _cex_deposit!, np, st.raw, x, ps.weight, g.dx, g.n, st.shape)
        if replay
            # Periodic folding can revisit the same cell on several axes.
            k = np * prod(m -> cld(_CH.width(st.shape), m), g.n)
            delta = k <= 2 ? 0.0 : 2k * eps(Float64)
            _ch_enqueue!(
                st,
                label,
                _ces_charge_interval!,
                count,
                lower,
                upper,
                st.raw,
                ps.q,
                g.volume,
                delta,
            )
        else
            _ch_enqueue!(st, label, _cex_assemble!, count, f.rho, st.raw, ps.q, g.volume)
        end
    end
    replay && _ch_enqueue!(st, label, _ces_check_charge!, count, lower, upper, f.rho)
    # Ordinary scatter and the following solve use the same error
    # record. A replay checks charge before overwriting its bounds.
    replay && _ch_status!(st.status, st.stream, label)
    return nothing
end

function _cex_fft_input!(st, charge)
    fft = st.fourier
    count = length(charge)
    safe = _CH.SpectralOperators._fft_safe_magnitude(eltype(charge), count, st.g.gain)
    partial, other = fft.accumulator, fft.input
    values = charge
    while true
        blocks = cld(count, _CEX_EXTENT_TILE)
        CUDA.@cuda fastmath = false threads = _CEX_EXTENT_TILE blocks = blocks _cex_extent_tile!(
            st.status,
            partial,
            fft.decision,
            values,
            safe,
            count,
        )
        blocks == 1 && break
        count = blocks
        values = partial
        partial, other = other, partial
    end
    _ch_enqueue!(
        st,
        "electrostatic FFT input",
        _cex_fft_copy!,
        length(charge),
        fft.input,
        charge,
        fft.decision,
    )
    return nothing
end

function _cex_poisson_solve!(st::_CartesianES{T}, f; finish = true) where {T}
    fft = st.fourier
    count = length(f.rho)
    _cex_fft_input!(st, f.rho)
    label = "electrostatic scatter and Poisson"
    LinearAlgebra.mul!(fft.input, fft.forward, fft.input)
    for d = 1:3
        if d > length(st.g.n)
            fill!(f.E[d], zero(T))
            continue
        end
        _ch_enqueue!(st, label, _cex_poisson!, count, fft.accumulator, fft.input, st.g.k, d)
        LinearAlgebra.mul!(fft.accumulator, fft.inverse, fft.accumulator)
        _ch_enqueue!(
            st,
            label,
            _cex_fft_store!,
            count,
            f.E[d],
            fft.accumulator,
            one(T) / count,
            fft.decision,
        )
    end
    finish && _ch_status!(st.status, st.stream, label)
    return nothing
end

function _cex_prepare(
    st,
    rows,
    motion,
    time,
    step,
    bath,
    coulomb = nothing,
    pair_supply = nothing,
    pair_prefix = nothing,
    photo_stock = nothing;
    bath_prior_weight = _cex_bath_next_prior(st),
)
    bindings = Tuple[_cx_binding(ps) for ps in rows]
    CUDA.synchronize(st.stream)
    return (;
        rows,
        motion,
        bindings,
        time,
        step,
        bath,
        bath_prior_weight,
        coulomb,
        pair_supply,
        pair_prefix,
        photo_stock,
    )
end

function _cex_publish!(st, prepared)
    prepared === nothing && return st
    for (ps, r) in zip(st.species, prepared.rows)
        ps.x, ps.v, ps.weight, ps.id, ps.tag = r.x, r.v, r.weight, r.id, r.tag
    end
    st.fields, st.candidate = st.candidate, st.fields
    st.bindings, st.motion = prepared.bindings, prepared.motion
    st.time, st.step, st.bath = prepared.time, prepared.step, prepared.bath
    st.bath_binding = prepared.bath
    st.bath_prior_weight = prepared.bath_prior_weight
    st.coulomb = prepared.coulomb
    st.pair_supply, st.pair_prefix, st.photo_stock =
        prepared.pair_supply, prepared.pair_prefix, prepared.photo_stock
    st.pair_supply === nothing || (st.pair_origin = st.pair_supply.initial_max_id)
    st.initialized = true
    return st
end

function _CH.init!(st::_CartesianES{T}, species::AbstractVector = st.species) where {T}
    _ces_acquire(st)
    try
        prepared = _ces_scope(st) do
            st.pair_supply === nothing ||
                throw(ArgumentError("CUDA Cartesian pair sources cannot be reinitialized"))
            _cex_storage(st, species; rebind = true)
            _ces_bound_bath(st)
            D = length(st.g.n)
            rows = st.species
            cfg = st.configuration
            motion = [
                _cex_motion(Val(D), T, length(ps.weight), cfg, i) for (i, ps) in enumerate(rows)
            ]
            _cex_values(st, rows, motion, false; seed = true)
            _cexr(cfg) && (rows = _cexr_initialize!(st, rows, motion))
            if st.coulomb !== nothing
                for (w, ps) in zip(motion, rows)
                    w.coulomb === nothing || foreach(copyto!, w.coulomb.before, ps.v)
                end
            end
            phase, prefix = _ces_pair_seed(st, rows, map(ps -> length(ps.weight), rows))
            stock = _ces_photo_new_stock(st, _ces_photo_config(cfg))
            bath_prior_weight =
                phase !== nothing && _cex_bath_initial_weight(_ces_bath(cfg), rows, phase)
            _cex_scatter!(st, st.candidate, rows, map(ps -> ps.x, rows))
            _cex_poisson_solve!(st, st.candidate)
            _cex_prepare(
                st,
                rows,
                motion,
                zero(T),
                0,
                _ces_bath_reinitialize(st),
                _ces_coulomb_reinitialize(st),
                phase,
                prefix,
                stock;
                bath_prior_weight,
            )
        end
        return _cex_publish!(st, prepared)
    finally
        _ces_release(st)
    end
end

function _cex_kick!(st, motion, f, opening)
    label =
        opening ? "electrostatic kick and drift" : "electrostatic scatter, Poisson and final kick"
    opening && fill!(st.status, Int64(0))
    for (s, ps) in enumerate(st.species)
        w = motion[s]
        x, v = opening ? (ps.x, ps.v) : (w.x, w.v)
        np = length(ps.weight)
        _ch_enqueue!(
            st,
            label,
            _cex_velocity!,
            np,
            w.v,
            v,
            x,
            f.E,
            st.g.dx,
            st.g.n,
            st.shape,
            st.configuration.half_kick[s],
        )
        opening &&
            _ch_enqueue!(st, label, _cex_drift!, np, w.x, ps.x, w.v, w.offsets, st.g.L, st.dt)
    end
    _ch_status!(st.status, st.stream, label)
    return nothing
end

function _cex_field_step!(st, motion)
    _cex_kick!(st, motion, st.fields, true)
    _cex_scatter!(st, st.candidate, st.species, map(w -> w.x, motion); source = st.pair_supply)
    _cex_poisson_solve!(st, st.candidate; finish = false)
    _cex_kick!(st, motion, st.candidate, false)
    return nothing
end

function _CH.step!(
    st::_CartesianES{T,P},
    species::AbstractVector = st.species;
    dt::Real = st.dt,
) where {T,P}
    _ces_acquire(st)
    try
        h = _cex_scalar(T, dt, "dt")
        iszero(h) ||
            h == st.dt ||
            throw(ArgumentError("CUDA electrostatic requires its fixed saved interval"))
        prepared = _ces_scope(st) do
            _cex_boundary(st, species)
            iszero(h) && return nothing
            time, step = _CH._validated_step_clock(st.time, st.step, h)
            _cexr(st.configuration) && return _cexr_prepare!(st, time, step)
            D = length(st.g.n)
            settings = _ces_bath(st.configuration)
            counter =
                settings === nothing ? nothing :
                _CH._counter_cell_word("CUDA electrostatic bath step", step, 1)
            collision_step =
                st.coulomb === nothing ? nothing :
                _CH._counter_cell_word("Cartesian CUDA Coulomb step", step, 1)
            phase =
                st.photo_stock === nothing ? _ces_pair_proposal(st, time) :
                _ces_photo_proposal(st, time)
            if phase !== nothing && phase.last_born > 0
                return _cex_growing_step!(st, phase, time, step)
            end
            _cex_field_step!(st, st.motion)
            collision_first = _cex_collision_first(st.configuration)
            coulomb =
                collision_first ? _ces_apply_coulomb!(st, st.species, collision_step) : nothing
            bath = if settings !== nothing
                total = _cex_bath_transfer!(st, st.species, st.motion, st.bath.epoch, counter)
                _ces_bath_update(st, total, counter)
            end
            collision_first || (coulomb = _ces_apply_coulomb!(st, st.species, collision_step))
            rows = Vector{P}(undef, length(st.species))
            recycled = similar(st.motion)
            for (i, (w, ps)) in enumerate(zip(st.motion, st.species))
                active = _cex_bath_active(settings, i)
                velocity = if active && (collision_first || w.coulomb === nothing)
                    w.bath.spare
                else
                    w.coulomb === nothing ? w.v : w.coulomb.after
                end
                rows[i] =
                    _CH.ParticleSet{D,T}(w.x, velocity, ps.weight, ps.id, ps.tag, ps.q, ps.m)
                m = merge(w, (; x = ps.x, offsets = _cx_recycle_offsets(w.offsets)))
                recycled[i] =
                    w.coulomb === nothing ? _cex_bath_recycle(m, ps.v, active) :
                    _cex_coulomb_recycle(m, ps.v, active, collision_first)
            end
            _cex_prepare(
                st,
                rows,
                recycled,
                time,
                step,
                bath,
                coulomb,
                phase,
                st.pair_prefix,
                st.photo_stock,
            )
        end
        return _cex_publish!(st, prepared)
    finally
        _ces_release(st)
    end
end

_CH.init!(st::_CartesianES, ps::_CH.ParticleSet) = _CH.init!(st, [ps])
_CH.step!(st::_CartesianES, ps::_CH.ParticleSet; kwargs...) = _CH.step!(st, [ps]; kwargs...)
