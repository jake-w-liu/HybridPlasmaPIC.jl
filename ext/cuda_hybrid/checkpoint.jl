import Serialization

# Isothermal schemas 3/4 and quadratic polytropic schemas 5/6 record
# the variable-interval policy for CIC/TSC respectively. Active dissipation
# adds four to the schema and records the latest frozen stability scales.
const _CH_SNAPSHOT_KEYS = (
    :integrator,
    :schema,
    :policy,
    :configuration,
    :metadata,
    :initialized,
    :primed,
    :time,
    :step,
    :last_dt,
    :interval_policy,
    :velocity_phase,
    :velocity_offset,
    :species,
    :fields,
    :floor_count,
    :runtime,
)
const _CH_LEGACY_SNAPSHOT_KEYS = Tuple(key for key in _CH_SNAPSHOT_KEYS if key !== :interval_policy)
const _CH_DISSIPATIVE_SNAPSHOT_KEYS = (_CH_SNAPSHOT_KEYS..., :last_dissipation)
const _CH_FRICTION_SNAPSHOT_KEYS = (_CH_DISSIPATIVE_SNAPSHOT_KEYS..., :friction)
const _CH_THERMAL_SNAPSHOT_KEYS = (_CH_SNAPSHOT_KEYS..., :latest_thermal)
const _CH_CGL_SNAPSHOT_KEYS = (_CH_SNAPSHOT_KEYS..., :gyrotropic)
const _CH_PARTICLE_KEYS = (:x, :v, :weight, :id, :tag, :q, :m)
const _CH_FIELD_KEYS = (:n, :ui, :B, :E, :J, :pe, :gradp, :ninv)
const _CH_RUNTIME_KEYS =
    (:julia, :cuda, :cufft, :spectraloperators, :device_name, :device_capability)

function _ch_keys(value, keys)
    value isa NamedTuple && Base.keys(value) == keys ||
        throw(ArgumentError("CUDA hybrid payload has unsupported keys or record type"))
    return nothing
end

function _ch_host_vector(a, ::Type{T}, n) where {T}
    a isa Vector{T} && length(a) == n ||
        throw(ArgumentError("CUDA hybrid payload requires ordinary matching host Vectors"))
    return nothing
end

function _ch_host_supported(arrays)
    all(a -> all(_ch_supported, a), arrays) || throw(
        ArgumentError("CUDA hybrid payload has nonfinite or nonzero subnormal physical values"),
    )
    return nothing
end

function _ch_validate_snapshot_pressure(f, closure)
    law = _ch_pressure_law(closure)
    ops = _CH._DefaultScalarOps()
    for i in eachindex(f.n)
        pressure, valid = _ch_pressure_result(law, f.n[i], ops)
        inverse = _CH._hybrid_density_inverse(f.n[i], Float64, ops)
        valid && isequal(f.pe[i], pressure) && isequal(f.ninv[i], inverse) ||
            throw(ArgumentError("CUDA hybrid checkpoint pressure or reciprocal differs at cell $i"))
    end
    return nothing
end

function _ch_host_friction(f, st)
    _ch_keys(f, (:field, :parts, :slips))
    f.field isa NTuple{3,Vector{Float64}} &&
        f.parts isa Vector{Vector{Float64}} &&
        f.slips isa Vector{NTuple{3,Vector{Float64}}} &&
        length(f.parts) == length(f.slips) == length(st.scalars) &&
        all(part -> all(>(0), part), f.parts) ||
        throw(ArgumentError("CUDA hybrid checkpoint friction differs from its species"))
    arrays = (f.field..., f.parts..., Iterators.flatten(f.slips)...)
    foreach(a -> _ch_host_vector(a, Float64, st.g.n[1]), arrays)
    _ch_host_supported(arrays)
    return arrays
end

_ch_recoil_configuration(st, config, direct) =
    direct && _ch_dissipative(st.model) ? (; config..., recoil = :direct_ideal) : config

function _ch_host_state(s, st; cyclic = false)
    dissipative = _ch_dissipative(st.model)
    rubbing = !iszero(_ch_friction_count(st.model, length(st.scalars)))
    legacy = s isa NamedTuple && keys(s) == _CH_LEGACY_SNAPSHOT_KEYS
    thermal = _cht_live(st.model.closure)
    cgl = _chg_active(st.model.closure)
    expected = if cgl
        _CH_CGL_SNAPSHOT_KEYS
    elseif thermal
        _CH_THERMAL_SNAPSHOT_KEYS
    elseif rubbing
        _CH_FRICTION_SNAPSHOT_KEYS
    elseif dissipative
        _CH_DISSIPATIVE_SNAPSHOT_KEYS
    else
        legacy ? _CH_LEGACY_SNAPSHOT_KEYS : _CH_SNAPSHOT_KEYS
    end
    direct =
        dissipative &&
        s isa NamedTuple &&
        get(s, :configuration, nothing) isa NamedTuple &&
        haskey(s.configuration, :recoil)
    direct && (expected = (expected..., :Eforce))
    _ch_keys(s, expected)
    old_fft = _ch_saved_fourier(s)
    direct && old_fft && throw(ArgumentError("CUDA hybrid direct recoil requires Fourier policy"))
    closure = st.model.closure
    polytropic = closure isa _CH.PolytropicElectrons{Float64}
    schema = legacy ? _ch_legacy_schema(st.shape) : _ch_schema(st)
    s.integrator === :cuda_hybrid_d1 &&
        s.schema === schema &&
        !(legacy && polytropic) &&
        (s.policy === _CH_POLICY || (cgl && s.policy === _CH_CGL_FORCE_POLICY)) ||
        throw(ArgumentError("unsupported CUDA hybrid checkpoint family/schema/policy"))
    legacy ||
        s.interval_policy === _CH_INTERVAL_POLICY ||
        throw(ArgumentError("unsupported CUDA hybrid checkpoint interval policy"))
    configuration = _ch_recoil_configuration(st, _ch_fft_configuration(st, old_fft), direct)
    typeof(s.configuration) === typeof(configuration) && isequal(s.configuration, configuration) ||
        throw(ArgumentError("CUDA hybrid checkpoint fixed configuration must match"))
    metadata = _CH.SpectralOperators._fourier_metadata(st.g.n, st.g.L)
    typeof(s.metadata) === typeof(metadata) && isequal(s.metadata, metadata) ||
        throw(ArgumentError("CUDA hybrid checkpoint Fourier metadata must match exactly"))
    _ch_phase(s.initialized, s.primed, s.time, s.step, s.last_dt)
    cyclic || _ch_rk4_clock(s.time, s.step, s.last_dt, s.configuration.NB)
    rates = get(s, :last_dissipation, nothing)
    _ch_dissipation_history(st, s.step, s.last_dt, rates)
    legacy &&
        s.step > 0 &&
        !isequal(s.last_dt, st.dt) &&
        throw(ArgumentError("CUDA hybrid legacy checkpoint last_dt must equal its fixed dt"))
    if legacy
        isequal(s.time, _CH._fixed_step_replayed_time(st.dt, s.step)) ||
            throw(ArgumentError("CUDA hybrid legacy clock differs from its fixed step history"))
    end
    s.velocity_offset isa Float64 &&
        isequal(s.velocity_offset, s.step == 0 ? 0.0 : -s.last_dt / 2) &&
        s.velocity_phase === (s.step == 0 ? :loaded_integer : :integer_fields_half_velocity) ||
        throw(ArgumentError("CUDA hybrid checkpoint velocity phase is inconsistent"))
    s.floor_count === 0 || throw(ArgumentError("CUDA hybrid requires inactive density floor"))
    _ch_keys(s.runtime, _CH_RUNTIME_KEYS)
    all(v -> v isa String && !isempty(v), values(s.runtime)) ||
        throw(ArgumentError("CUDA hybrid checkpoint version/device provenance must be strings"))
    s.species isa Vector && length(s.species) == length(st.species) ||
        throw(ArgumentError("CUDA hybrid checkpoint ordered population count differs"))
    arrays = AbstractArray[]
    positive_weight = false
    for (index, r) in enumerate(s.species)
        _ch_keys(r, _CH_PARTICLE_KEYS)
        r.q isa Float64 && r.m isa Float64 && isequal((r.q, r.m), st.scalars[index]) ||
            throw(ArgumentError("CUDA hybrid checkpoint original charges/masses differ"))
        r.weight isa Vector{Float64} ||
            throw(ArgumentError("CUDA hybrid checkpoint weight must be an ordinary Float64 Vector"))
        n = length(r.weight)
        0 <= n <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("CUDA hybrid checkpoint particle count exceeds index domain"))
        r.x isa Tuple{Vector{Float64}} && r.v isa NTuple{3,Vector{Float64}} ||
            throw(ArgumentError("CUDA hybrid checkpoint particle dimension/storage is unsupported"))
        for a in (r.x..., r.v..., r.weight)
            _ch_host_vector(a, Float64, n)
        end
        _ch_host_vector(r.id, UInt64, n)
        _ch_host_vector(r.tag, UInt32, n)
        physical = (r.x..., r.v..., r.weight)
        _ch_host_supported(physical)
        all(x -> 0 <= x < st.g.L[1], r.x[1]) && all(w -> w >= 0, r.weight) || throw(
            ArgumentError(
                "CUDA hybrid checkpoint positions/weights are outside their admitted domain",
            ),
        )
        positive_weight |= any(w -> w > 0, r.weight)
        append!(arrays, (physical..., r.id, r.tag))
    end
    positive_weight ||
        throw(ArgumentError("CUDA hybrid initialized checkpoint needs positive ion inventory"))
    _ch_keys(s.fields, _CH_FIELD_KEYS)
    n = st.g.n[1]
    for name in (:ui, :B, :E, :J)
        getproperty(s.fields, name) isa NTuple{3,Vector{Float64}} || throw(
            ArgumentError(
                "CUDA hybrid checkpoint vector fields require three ordinary host Vectors",
            ),
        )
    end
    s.fields.gradp isa Tuple{Vector{Float64}} ||
        throw(ArgumentError("CUDA hybrid checkpoint gradp must have one spatial component"))
    physical = (
        s.fields.n,
        s.fields.ui...,
        s.fields.B...,
        s.fields.E...,
        s.fields.J...,
        s.fields.pe,
        s.fields.gradp...,
        s.fields.ninv,
    )
    for a in physical
        _ch_host_vector(a, Float64, n)
    end
    _ch_host_supported(physical)
    all(x -> x >= st.model.nfloor, s.fields.n) &&
        all(x -> x > 0, s.fields.ninv) &&
        all(x -> x >= 0, s.fields.pe) ||
        throw(ArgumentError("CUDA hybrid checkpoint density/pressure/reciprocal is invalid"))
    thermal || cgl || _ch_validate_snapshot_pressure(s.fields, closure)
    all(x -> x == s.fields.B[1][1], s.fields.B[1]) ||
        throw(ArgumentError("CUDA hybrid checkpoint Bx must be spatially constant"))
    all(iszero, s.fields.J[1]) ||
        throw(ArgumentError("CUDA hybrid checkpoint Jx must vanish in one dimension"))
    if rates !== nothing
        isequal(rates.axial_field, abs(s.fields.B[1][1])) ||
            throw(ArgumentError("CUDA hybrid checkpoint axial field differs from its frozen rates"))
    end
    append!(arrays, physical)
    if direct
        s.Eforce isa NTuple{3,Vector{Float64}} ||
            throw(ArgumentError("invalid CUDA hybrid ideal force"))
        foreach(a -> _ch_host_vector(a, Float64, n), s.Eforce)
        _ch_host_supported(s.Eforce)
        append!(arrays, s.Eforce)
    end
    rubbing && append!(arrays, _ch_host_friction(s.friction, st))
    thermal && _cht_admit_history(s, st, arrays)
    cgl && _chg_admit_checkpoint(s, st, arrays)
    append!(arrays, (s.metadata.midx..., s.metadata.kfull..., s.metadata.ik..., s.metadata.kvec...))
    destination_metadata =
        (st.g.metadata.midx..., st.g.metadata.kfull..., st.g.metadata.ik..., st.g.metadata.kvec...)
    for i in eachindex(arrays)
        for j = 1:(i-1)
            _CH._particle_arrays_mightalias(arrays[i], arrays[j]) && throw(
                ArgumentError("CUDA hybrid payload physical/metadata arrays must be independent"),
            )
        end
        for a in destination_metadata
            _CH._particle_arrays_mightalias(arrays[i], a) && throw(
                ArgumentError("CUDA hybrid payload must be detached from destination metadata"),
            )
        end
    end
    return nothing
end

_CH._validate_checkpoint_state(s, st::_ResidentCUDAHybrid) = _ch_host_state(s, st)

# Every endpoint and its predictor share the same positions. Before the
# first kick the stored velocities also produced the integer moments.
# After that the predictor velocities are distinct and are not saved.
function _ch_checkpoint_scatter!(st::_ResidentCUDAHybrid, label, ps, raw = st.work.raw)
    _ch_enqueue!(
        st,
        label,
        _ch_deposit!,
        length(ps.weight),
        raw,
        only(ps.x),
        ps.v,
        ps.weight,
        only(st.g.L),
        only(st.g.dx),
        only(st.g.n),
        st.shape,
    )
end

# Each axis can visit the same node more than once on a short periodic
# grid. The raw accumulator is Float64 even on Float32 grids. For k terms
# k*eps <= 2^-18, so 2k*eps covers the relative difference between any
# two orders (each bounded by gamma_(k-1) with unit roundoff eps/2).
function _ch_charge_delta(st, rows)
    k = rows * prod(n -> cld(_CH.width(st.shape), n), st.g.n)
    return k <= 2 ? 0.0 : 2k * eps(Float64)
end

# Intersect the result of each operation with the values that the
# forward path can represent. A positive factor times a nonzero moment
# must stay normal even if the next population hides that contribution.
# A signed sum can still cancel exactly to zero.
@inline function _ch_replay_range(x::T, y, low, high) where {T}
    a = max(low > 0 ? floatmin(T) : -floatmax(T), x)
    b = min(high < 0 ? -floatmin(T) : floatmax(T), y)
    if isfinite(a) && !_ch_supported(a)
        a = signbit(a) ? zero(T) : floatmin(T)
    end
    if isfinite(b) && !_ch_supported(b)
        b = signbit(b) ? -floatmin(T) : zero(T)
    end
    return a, b
end

@inline function _ch_replay_product(status, i, k, low, high, q)
    a, b = _ch_replay_range(CUDA.mul_rn(q, low), CUDA.mul_rn(q, high), low, high)
    a <= b || _ch_flag!(status, 5, i, k)
    return a, b
end

@inline function _ch_replay_moment(status, i, k, low, high, q::T, volume) where {T}
    l = T(CUDA.div_rn(low, Float64(volume)))
    h = T(CUDA.div_rn(high, Float64(volume)))
    a, b = _ch_replay_range(l, h, low, high)
    a <= b || _ch_flag!(status, 5, i, k)
    return _ch_replay_product(status, i, k, a, b, q)
end

@inline function _ch_charge_interval(status, i, raw, q, volume, delta)
    iszero(raw) && return zero(q), zero(q)
    !isfinite(raw) && iszero(delta) && _ch_flag!(status, 5, i, 1)
    lo = CUDA.mul_rn(min(raw, floatmax(Float64)), 1.0 - delta)
    hi = CUDA.mul_rn(raw, 1.0 + delta)
    return _ch_replay_moment(status, i, 1, lo, hi, q, volume)
end

function _ch_density_bounds!(status, lower, upper, raw, q, volume, delta, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            a, b = _ch_charge_interval(status, i, raw[i], q, volume, delta)
            lower[i] = CUDA.add_rn(lower[i], a)
            upper[i] = CUDA.add_rn(upper[i], b)
        end
    end
    return nothing
end

function _ch_check_density!(status, lower, upper, density, count)
    i = _ch_index()
    if i <= count
        @inbounds lower[i] <= density[i] <= upper[i] || _ch_flag!(status, 5, i, 1)
    end
    return nothing
end

function _ch_replay_density!(st, species, f, volume)
    w = st.work
    lower, upper = w.frozen_n, w.frozen_ui[1]
    fill!(lower, zero(eltype(lower)))
    fill!(upper, zero(eltype(upper)))
    label = "checkpoint density replay"
    fill!(st.status, Int64(0))
    for ps in species
        isempty(ps.weight) && continue
        foreach(a -> fill!(a, 0.0), w.raw)
        _ch_checkpoint_scatter!(st, label, ps)
        _ch_enqueue!(
            st,
            label,
            _ch_density_bounds!,
            length(f.n),
            lower,
            upper,
            w.raw[1],
            ps.q,
            volume,
            _ch_charge_delta(st, length(ps.weight)),
        )
    end
    _ch_enqueue!(st, label, _ch_check_density!, length(f.n), lower, upper, f.n)
    return _ch_status!(st.status, st.stream, label)
end

# The stored Ohm field tests the sum of the species friction, but the next
# kick uses each species' share and slip separately. Rebuild the charge
# densities from the live endpoint positions. As in ES charge replay, two
# atomic orders of k positive terms can differ by at most 2k*eps when
# k*eps < 1e-6. The subsequent operations are monotone in each density.
function _ch_friction_bounds!(status, bounds, raw, q, ratio, dx, slip, n, delta, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            a, high_charge = _ch_charge_interval(status, i, raw[i], q, dx, delta)
            b = min(n[i], high_charge)
            a <= b || _ch_flag!(status, 5, i, 1)
            # Count occupied populations while the positive charge sums
            # are available. The unprimed velocity replay uses this grid.
            if b > 0
                bounds.common[i] =
                    iszero(bounds.active[i]) ? q : _ch_common_charge(bounds.common[i], q)
                bounds.active[i] = min(2, bounds.active[i] + one(q))
            end
            bounds.n[1][i] = CUDA.add_rn(bounds.n[1][i], a)
            bounds.n[2][i] = CUDA.add_rn(bounds.n[2][i], b)
            l, h = _ch_replay_product(status, i, 1, a, b, ratio)
            bounds.total[1][i] = CUDA.add_rn(bounds.total[1][i], l)
            bounds.total[2][i] = CUDA.add_rn(bounds.total[2][i], h)
            for c = 1:3
                s = slip[c][i]
                if iszero(b)
                    iszero(s) || _ch_flag!(status, 5, i, c + 1)
                    continue
                end
                bounds.spread[c][i] = max(bounds.spread[c][i], abs(s))
                # _ch_mix_friction! saves round(n*v) but accumulates
                # round(charge*v). Neighbors of the saved slip bracket
                # n*v even when the product rounded to zero.
                u = max(-floatmax(typeof(s)), CUDA.div_rn(prevfloat(s), n[i]))
                v = min(floatmax(typeof(s)), CUDA.div_rn(nextfloat(s), n[i]))
                low = CUDA.mul_rn(u < 0 ? b : a, u)
                high = CUDA.mul_rn(v < 0 ? a : b, v)
                lower, upper = bounds.field
                lower[c][i] = CUDA.add_rn(lower[c][i], low)
                upper[c][i] = CUDA.add_rn(upper[c][i], high)
            end
        end
    end
    return nothing
end

function _ch_check_friction!(status, bounds, n, field, part, ratio, charge, count)
    i = _ch_index()
    if i <= count
        @inbounds begin
            bounds.n[1][i] <= n[i] <= bounds.n[2][i] || _ch_flag!(status, 5, i, 1)
            numerator = CUDA.mul_rn(ratio, n[i])
            # The forward share requires this product even for an empty
            # species. Division by a small total can mask a subnormal.
            _ch_supported(numerator) && numerator > 0 || _ch_flag!(status, 5, i, 2)
            lo = CUDA.div_rn(numerator, bounds.total[2][i])
            hi = CUDA.div_rn(numerator, bounds.total[1][i])
            common = !bounds.legacy && bounds.active[i] == 2 && bounds.common[i] > 0
            unit = common && bounds.common[i] == charge
            (unit ? isone(part[i]) : lo <= part[i] <= hi) || _ch_flag!(status, 5, i, 2)
            for c = 1:3
                left, right = bounds.field[1][c][i], bounds.field[2][c][i]
                valid = left <= field[c][i] <= right
                if common
                    # G is exactly zero, but the saved slips use rounded
                    # species and bulk velocities. Their weighted residual
                    # can be O(eps*n*|u|) even for a much smaller drift.
                    bulk = CUDA.mul_rn(bounds.scale, Float64(n[i]))
                    radius = CUDA.add_rn(
                        CUDA.mul_rn(bulk, abs(Float64(bounds.ui[c][i]))),
                        CUDA.mul_rn(bounds.scale, Float64(bounds.spread[c][i])),
                    )
                    valid = iszero(field[c][i]) && left <= radius && right >= -radius
                end
                valid || _ch_flag!(status, 5, i, c + 2)
            end
        end
    end
    return nothing
end

function _ch_replay_charges!(st, species, f, legacy = st.legacy_recoil)
    dx = only(st.g.dx)
    f.friction === nothing && return _ch_replay_density!(st, species, f, dx)
    return _ch_replay_friction!(st, species, f, dx, _ch_charge_ratios(st.scalars), legacy)
end

function _ch_replay_friction!(st, species, f, volume, ratios, legacy)
    w, friction = st.work, f.friction
    bounds = (
        n = (w.frozen_n, w.frozen_ui[1]),
        total = (w.frozen_ui[2], w.frozen_ui[3]),
        field = (w.rates[1], w.rates[2]),
        active = w.pe,
        common = w.ninv,
        spread = w.rates[3],
        ui = f.ui,
        legacy = legacy,
        # Summing k densities and fluxes costs O(k*eps) relative to
        # their unsigned sums. For common q the absolute flux is bounded
        # by n*|u| + max|w_s| before rounding. Include the divisions,
        # share and slip products as in the initial velocity replay.
        scale = 8.0 * (length(species) + 2) * eps(eltype(f.n)),
    )
    for a in (
        bounds.n...,
        bounds.total...,
        bounds.field[1]...,
        bounds.field[2]...,
        bounds.active,
        bounds.spread...,
    )
        fill!(a, 0.0)
    end
    label = "checkpoint species friction replay"
    fill!(st.status, Int64(0))
    nx = length(f.n)
    for (ps, ratio, slip) in zip(species, ratios, friction.slips)
        foreach(a -> fill!(a, 0.0), w.raw)
        _ch_checkpoint_scatter!(st, label, ps)
        delta = _ch_charge_delta(st, length(ps.weight))
        _ch_enqueue!(
            st,
            label,
            _ch_friction_bounds!,
            nx,
            bounds,
            w.raw[1],
            ps.q,
            ratio,
            volume,
            slip,
            f.n,
            delta,
        )
    end
    for (part, ratio, ps) in zip(friction.parts, ratios, species)
        _ch_enqueue!(
            st,
            label,
            _ch_check_friction!,
            nx,
            bounds,
            f.n,
            friction.field,
            part,
            ratio,
            ps.q,
        )
    end
    _ch_status!(st.status, st.stream, label)
end

# Check the carried force before writing a file, as well as before using
# it on restore. All temporary fields belong to the private workspace.
function _ch_replay_force!(st, f, B = f.B, legacy = st.legacy_recoil)
    w, n = st.work, length(f.n)
    force = legacy || f.Eforce === nothing ? nothing : w.trial
    if st.cgl !== nothing
        stage = st.cgl.stage
        _chg_density_inverse!(st, w.ninv, f.n)
        _chg_stage!(st, stage, w.pe, w.gradp[1], w.E, w.J, B, f.n, f.ui, w.ninv, st.cgl.last_policy)
        _ch_launch!(
            st,
            "checkpoint CGL pressure replay",
            _cye_replay_fields!,
            n,
            _chg_field_arrays(stage),
            _chg_field_arrays(st.cgl.accepted),
        )
    else
        if st.thermal === nothing
            _ch_pressure_prepare!(st, w.pe, w.gradp, w.ninv, f.n)
        else
            copyto!(w.pe, f.pe)
            _cht_check_direction!(st, B)
            _cht_pressure_prepare!(st, w.pe, w.gradp, w.ninv, f.n)
        end
        _ch_constitutive!(st, w.E, w.J, B, f.ui, w.gradp, w.ninv, f.friction, force, legacy)
    end
    _ch_launch!(
        st,
        "checkpoint pressure, gradient or reciprocal does not replay",
        _cye_replay_fields!,
        n,
        (w.pe, w.gradp[1], w.ninv),
        (f.pe, f.gradp[1], f.ninv),
    )
    _ch_launch!(
        st,
        "checkpoint Ohm and current replay",
        _ch_same_ohm_fields!,
        n,
        w.E,
        w.J,
        f.E,
        f.J,
    )
    if force !== nothing
        _ch_launch!(st, "ideal force replay", _cye_replay_fields!, n, force, f.Eforce)
    end
end

function _CH._checkpoint_state(st::_ResidentCUDAHybrid, species::AbstractVector)
    saved = _ch_snapshot_locked(st, species)
    _ch_scope(st) do
        st.primed && _ch_fixed_step(st.last_dt, st.NB)
        _ch_replay_charges!(st, species, st.fields)
        st.primed || _ch_replay_initial_velocity!(st, species, st.fields, only(st.g.dx))
        _ch_replay_force!(st, st.fields)
        if st.primed
            if st.cgl !== nothing
                _chg_replay_stages!(st, st.cgl.previous, st.fields, st.last_dt, st.cgl.last_policy)
            elseif st.thermal !== nothing
                _cht_replay_stages!(st, st.thermal.accepted, st.fields, st.last_dt)
            end
        end
    end
    return saved
end

_ch_device_vector(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)

function _ch_restore_particles(records)
    return _CHParticle[
        _CH.ParticleSet{1,Float64}(
            map(_ch_device_vector, r.x),
            map(_ch_device_vector, r.v),
            _ch_device_vector(r.weight),
            _ch_device_vector(r.id),
            _ch_device_vector(r.tag),
            r.q,
            r.m,
        ) for r in records
    ]
end

function _ch_restore_fields(f, saved, force)
    friction = if saved === nothing
        nothing
    else
        _CUDAHybridFriction(
            map(_ch_device_vector, saved.field),
            fill!(_ch_float(length(f.n)), 0.0), # every deposit sums it again
            _CHF[_ch_device_vector(part) for part in saved.parts],
            NTuple{3,_CHF}[map(_ch_device_vector, slip) for slip in saved.slips],
        )
    end
    return _CUDAHybridFields(
        _ch_device_vector(f.n),
        map(_ch_device_vector, f.ui),
        map(_ch_device_vector, f.B),
        map(_ch_device_vector, f.E),
        map(_ch_device_vector, f.J),
        _ch_device_vector(f.pe),
        map(_ch_device_vector, f.gradp),
        _ch_device_vector(f.ninv),
        friction,
        force,
    )
end

_CH._restore_checkpoint_state!(st::_ResidentCUDAHybrid, species::AbstractVector, s) =
    _ch_restore_core!(st, species, s, nothing)

# CAM-CL can have a pending edit of the public B. Its carried force belongs
# to the last published magnetic average, which the cyclic replay verifies.
function _ch_restore_core!(st, species, s, cyclic_B)
    legacy = _ch_saved_fourier(s)
    prepared = _ch_fourier_scope(st, legacy) do
        _ch_storage(st, species; counts = false, binding = false)
        _ch_host_state(s, st; cyclic = cyclic_B !== nothing) # Original links must be rejected before detachment.
        saved = deepcopy(s)
        _ch_host_state(saved, st; cyclic = cyclic_B !== nothing)
        if cyclic_B === nothing && saved.step > 0
            _ch_fixed_step(saved.last_dt, st.NB)
        end
        _ch_device_metadata(st)
        particles = _ch_restore_particles(saved.species)
        force = if haskey(saved, :Eforce)
            map(_ch_device_vector, saved.Eforce)
        elseif _ch_dissipative(st.model)
            # A later init! starts a direct trajectory with the same workspace.
            ntuple(_ -> fill!(_ch_float(length(saved.fields.n)), 0.0), 3)
        end
        fields = _ch_restore_fields(saved.fields, get(saved, :friction, nothing), force)
        old = _ch_dissipative(st.model) && !haskey(saved.configuration, :recoil)
        counts = Int[length(ps.weight) for ps in particles]
        motion = _CUDAHybridMotion[_ch_motion(n) for n in counts]
        arrays = Any[
            _ch_owned(st)...,
            _ch_field_arrays(fields)...,
            something(fields.Eforce, ())...,
            _ch_friction_storage(fields.friction)...,
        ]
        for ps in particles
            append!(arrays, _ch_particle_leaves(ps))
        end
        for w in motion
            append!(arrays, _ch_motion_arrays(w))
        end
        _ch_independent(arrays)
        _ch_values(st, particles)
        _ch_fields_values(st, fields)
        _ch_replay_charges!(st, particles, fields, old)
        saved.primed || _ch_replay_initial_velocity!(st, particles, fields, only(st.g.dx))
        if st.thermal === nothing && st.cgl === nothing
            if cyclic_B !== nothing
                # Preserve the cyclic reader's check of the uploaded predictor moments.
                isequal(Array(fields.n), saved.fields.n) &&
                    isequal(map(Array, fields.ui), saved.fields.ui) ||
                    throw(ArgumentError("CUDA CAM-CL restored predictor moments differ"))
            end
            _ch_replay_force!(st, fields, something(cyclic_B, fields.B), old)
        end
        thermal_history = st.thermal === nothing ? nothing : _cht_replay!(st, saved, fields)
        cgl_update = st.cgl === nothing ? nothing : _chg_replay!(st, saved, fields)
        binding = [_ch_binding(ps) for ps in particles]
        CUDA.synchronize(st.stream)
        (
            particles,
            fields,
            counts,
            binding,
            motion,
            saved.time,
            saved.step,
            saved.last_dt,
            saved.primed,
            get(saved, :last_dissipation, nothing),
            thermal_history,
            cgl_update,
        )
    end
    st.legacy_recoil = _ch_dissipative(st.model) && !haskey(s.configuration, :recoil)
    st.fourier.legacy[] = legacy
    return _ch_commit!(st, prepared...)
end

"Save the complete detached CUDA physical state at an initialized ready boundary."
function _CH.save_checkpoint(
    path::AbstractString,
    st::_CH.CUDAHybridStepper,
    species::AbstractVector = st.species,
)
    _ch_acquire(st)
    try
        return _CH._save_checkpoint(path, st, _CH._checkpoint_state(st, species))
    finally
        _ch_release(st)
    end
end

"Restore the CUDA phase after the constitutive and replay checks required by its policy."
function _CH.load_checkpoint!(st::_CH.CUDAHybridStepper, path::AbstractString)
    return _CH.load_checkpoint!(st, st.species, path)
end
function _CH.load_checkpoint!(
    st::_CH.CUDAHybridStepper,
    species::AbstractVector,
    path::AbstractString,
)
    _ch_acquire(st)
    try
        return _CH._restore_checkpoint_state!(st, species, Serialization.deserialize(path))
    finally
        _ch_release(st)
    end
end

"Archive the same complete CUDA payload through the canonical checksummed run container."
function _CH.archive_run(
    path::AbstractString,
    st::_CH.CUDAHybridStepper,
    species::AbstractVector = st.species;
    kwargs...,
)
    _ch_acquire(st)
    try
        return _CH._archive_run(path, st, _CH._checkpoint_state(st, species); kwargs...)
    finally
        _ch_release(st)
    end
end

"Verify the run checksum and continue through the same complete CUDA restore owner."
function _CH.load_archive!(st::_CH.CUDAHybridStepper, path::AbstractString)
    return _CH.load_archive!(st, st.species, path)
end
function _CH.load_archive!(st::_CH.CUDAHybridStepper, species::AbstractVector, path::AbstractString)
    _ch_acquire(st)
    try
        loaded = _CH.load_run(path)
        return _CH._restore_checkpoint_state!(st, species, loaded.state)
    finally
        _ch_release(st)
    end
end

# On an unprimed checkpoint the velocity flux has a signed sum. Two
# accumulation orders can change a tiny residual by its entire magnitude.
# Bound the absolute change instead, using the sum of absolute terms from
# that same stencil and the Float64 order bound used for the density.
@inline _ch_initial_slip(part, n, d) = CUDA.mul_rn(n, CUDA.mul_rn(part, d))

# If a scatter interval crosses a rounding boundary we can still bound
# the centered mean. Use the saved u as a fixed origin on replay. The
# fused residual avoids subtracting large rounded velocity sums.
@inline function _ch_centered_interval(a, b, left, right, u)
    lo = CUDA.fma_rn(-u, u < 0 ? a : b, left)
    hi = CUDA.fma_rn(-u, u < 0 ? b : a, right)
    return prevfloat(lo), nextfloat(hi)
end

@inline function _ch_flux_reference!(policy, i, c, a, b, left, right, u)
    ref = policy.ref
    @inbounds begin
        first = iszero(ref.density[i])
        lo, hi = _ch_centered_interval(a, b, left, right, u)
        policy.lo[c][i] = first ? lo : prevfloat(CUDA.add_rn(policy.lo[c][i], lo))
        policy.hi[c][i] = first ? hi : nextfloat(CUDA.add_rn(policy.hi[c][i], hi))
        _ch_center!(ref, i, c, b, left, first, a != b || left != right)
    end
end

# A second scatter for an unprimed mixture compares each slip with
# the completed total flux. A unique scatter gets an exact comparison.
@inline function _ch_mixed_slip(
    policy,
    i,
    c,
    a,
    b,
    left,
    right,
    vmin,
    vmax,
    n,
    u,
    part,
    s,
    gl,
    gh,
    old,
)
    @inbounds uncertain = isinf(policy.ref.flux[c][i])
    if !uncertain && a == b && left == right && gl == gh
        delta, valid = _ch_mixed_velocity(policy.ref, i, c, left, a, gl, n, vmin, u)
        return valid && s == _ch_initial_slip(part, n, delta)
    end
    old && return true
    # A shift by at most four epsilons per new reference can make the
    # distance to the completed mean exceed the two-species threshold.
    # Bound (f - d*u)/d - Σ(f_j - d_j*u)/n directly. Rounding a centered
    # drift or the sum of densities costs a further O(k*eps) relative
    # to the spread, where k is the number of populations.
    spread = CUDA.mul_rn(policy.scale, abs(u))
    if CUDA.sub_rn(vmin, u) <= spread && CUDA.sub_rn(vmax, u) >= -spread
        l, h = _ch_centered_interval(a, b, left, right, u)
        @inbounds begin
            l = CUDA.sub_rn(CUDA.div_rn(l, l < 0 ? a : b), CUDA.div_rn(policy.hi[c][i], n))
            h = CUDA.sub_rn(CUDA.div_rn(h, h > 0 ? a : b), CUDA.div_rn(policy.lo[c][i], n))
        end
        pad = CUDA.mul_rn(policy.scale, spread)
        lo = _ch_initial_slip(part, n, prevfloat(CUDA.sub_rn(l, pad)))
        hi = _ch_initial_slip(part, n, nextfloat(CUDA.add_rn(h, pad)))
        lo <= s <= hi && return true
    end
    radius = _ch_drift_radius(u)
    (CUDA.sub_rn(vmin, u) > radius || CUDA.sub_rn(vmax, u) < -radius) && return false
    # Enclose the true difference for uncertain atomic sums. The two
    # outward-rounded velocity quotients bound the inputs. The scaled
    # determinant, denominator product, division and final conversion
    # use fewer than eight units of relative roundoff for normal drifts.
    l = CUDA.sub_rn(prevfloat(vmin), nextfloat(CUDA.div_rn(gh, n)))
    h = CUDA.sub_rn(nextfloat(vmax), prevfloat(CUDA.div_rn(gl, n)))
    margin = 8eps(typeof(n))
    lo = CUDA.sub_rn(l, CUDA.mul_rn(margin, abs(l)))
    hi = CUDA.add_rn(h, CUDA.mul_rn(margin, abs(h)))
    return _ch_initial_slip(part, n, lo) <= s <= _ch_initial_slip(part, n, hi)
end

function _ch_flux_bounds!(
    status,
    lower,
    upper,
    raw,
    q,
    volume,
    delta,
    n,
    ui,
    part,
    slip,
    policy,
    count,
)
    i = _ch_index()
    if i <= count
        @inbounds begin
            a, b = _ch_charge_interval(status, i, raw[1][i], q, volume, delta)
            for c = 1:3
                signed = raw[c+1][i]
                absolute = raw[c+4][i]
                if !isfinite(absolute)
                    _ch_flag!(status, 5, i, c + 1)
                    continue
                end
                if length(raw) == 10 && !isfinite(signed)
                    shifted = raw[c+7][i]
                    radius = CUDA.mul_rn(delta, absolute)
                    low = CUDA.mul_rn(0x1p40, CUDA.sub_rn(shifted, radius))
                    high = CUDA.mul_rn(0x1p40, CUDA.add_rn(shifted, radius))
                else
                    scale = length(raw) == 10 ? 0x1p40 : 1.0
                    radius = CUDA.mul_rn(scale * delta, absolute)
                    low = CUDA.sub_rn(signed, radius)
                    high = CUDA.add_rn(signed, radius)
                end
                low = max(low, -floatmax(Float64))
                high = min(high, floatmax(Float64))
                low <= high || _ch_flag!(status, 5, i, c + 1)
                left, right = _ch_replay_moment(status, i, c + 1, low, high, q, volume)
                if part === nothing
                    x = CUDA.add_rn(lower[c][i], left)
                    y = CUDA.add_rn(upper[c][i], right)
                    l, h = _ch_replay_range(x, y, x, y)
                    l <= h || _ch_flag!(status, 5, i, c + 1)
                    lower[c][i], upper[c][i] = l, h
                end
                if policy !== nothing && b > 0
                    if part === nothing
                        _ch_flux_reference!(policy, i, c, a, b, left, right, ui[c][i])
                        continue
                    end
                    iszero(a) && continue
                    vmin = CUDA.div_rn(left, left < 0 ? a : b)
                    vmax = CUDA.div_rn(right, right > 0 ? a : b)
                    s, u = slip[c][i], ui[c][i]
                    lo = _ch_initial_slip(part[i], n[i], CUDA.sub_rn(vmin, u))
                    hi = _ch_initial_slip(part[i], n[i], CUDA.sub_rn(vmax, u))
                    old = lo <= s <= hi
                    single = policy.active[i] == 1
                    prior = single ? isone(part[i]) && iszero(s) : old
                    current =
                        single ? prior :
                        _ch_mixed_slip(
                            policy,
                            i,
                            c,
                            a,
                            b,
                            left,
                            right,
                            vmin,
                            vmax,
                            n[i],
                            u,
                            part[i],
                            s,
                            lower[c][i],
                            upper[c][i],
                            old,
                        )
                    # One arithmetic policy must explain the entire grid,
                    # including files predating either zero-slip correction.
                    for (slot, ok) in enumerate((old, prior, current))
                        ok || CUDA.atomic_cas!(pointer(policy.rejected, slot), Int64(0), Int64(1))
                    end
                end
            end
        end
    end
    return nothing
end

function _ch_check_velocity!(status, lower, upper, n, ui, policy, count)
    i = _ch_index()
    if i == 1 && policy !== nothing
        @inbounds policy.rejected[1] == 1 &&
                  policy.rejected[2] == 1 &&
                  policy.rejected[3] == 1 &&
                  _ch_flag!(status, 5, i, 1)
    end
    if i <= count
        @inbounds begin
            inverse = CUDA.div_rn(one(eltype(n)), n[i])
            for c = 1:3
                # Match _ch_normalize! even when a nonzero signed flux
                # underflows only on multiplication by the reciprocal.
                lo, hi = _ch_replay_product(status, i, c + 1, lower[c][i], upper[c][i], inverse)
                lo <= ui[c][i] <= hi || _ch_flag!(status, 5, i, c + 1)
            end
        end
    end
    return nothing
end

function _ch_replay_initial_velocity!(st, species, f, volume)
    w = st.work
    # CAM-CL advances with one rate. During the initial charge and
    # velocity replay its trial and force arrays are idle. The friction
    # replay uses those arrays for other data and requires all four rates.
    rates = if length(w.rates) == 1
        f.friction === nothing || throw(ArgumentError("velocity replay needs four rates for drag"))
        (only(w.rates), w.trial, w.E, w.J)
    else
        w.rates
    end
    lower, upper = rates[1], rates[2]
    extra = eltype(f.n) === Float64 ? (rates[3]..., rates[4]...) : ntuple(_ -> similar(w.raw[1]), 3)
    raw = (w.raw..., extra...)
    label = "checkpoint initial velocity replay"
    # The charge replay just used w.pe for the occupancy count. It stays
    # live until all species have passed the flux and slip checks.
    policy = if f.friction !== nothing
        fill!(w.ninv, zero(eltype(w.ninv)))
        (
            active = w.pe,
            rejected = fill!(similar(st.status), Int64(0)),
            scale = (8 * (length(species) + 2)) * eps(eltype(f.n)),
            ref = _ch_friction_reference(w, w.frozen_ui),
            lo = w.E,
            hi = w.J,
        )
    end
    fill!(st.status, Int64(0))
    foreach(a -> fill!(a, zero(eltype(a))), (lower..., upper...))
    for pass = 1:(policy === nothing ? 1 : 2), (s, ps) in enumerate(species)
        isempty(ps.weight) && continue
        foreach(a -> fill!(a, 0.0), raw)
        _ch_checkpoint_scatter!(st, label, ps, raw)
        friction = pass == 1 ? nothing : f.friction
        _ch_enqueue!(
            st,
            label,
            _ch_flux_bounds!,
            length(f.n),
            lower,
            upper,
            raw,
            ps.q,
            volume,
            _ch_charge_delta(st, length(ps.weight)),
            f.n,
            f.ui,
            friction === nothing ? nothing : friction.parts[s],
            friction === nothing ? nothing : friction.slips[s],
            policy,
        )
    end
    _ch_enqueue!(st, label, _ch_check_velocity!, length(f.n), lower, upper, f.n, f.ui, policy)
    return _ch_status!(st.status, st.stream, label)
end
