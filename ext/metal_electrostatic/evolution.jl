const _MES = HybridPlasmaPIC
const _MESF = Metal.MtlArray{Float32,1,Metal.PrivateStorage}
const _MESI = Metal.MtlArray{UInt64,1,Metal.PrivateStorage}
const _MEST = Metal.MtlArray{UInt32,1,Metal.PrivateStorage}
const _MESFlag = Metal.MtlArray{UInt32,1,Metal.SharedStorage}
const _MESSharedF = Metal.MtlArray{Float32,1,Metal.SharedStorage}
const _MESParticle = _MES.ParticleSet{1,Float32,_MESF,_MESF,_MESF,_MESI,_MEST}
const _MESBinding = Tuple{_MESF,_MESF,_MESF,_MESF,_MESF,_MESI,_MEST}
const _MES_GRID_LIMIT = 1 << 23
const _MES_PARTICLE_LIMIT = Int(typemax(Int32)) - 256
const _MESShape = Union{_MES.CIC,_MES.TSC}

struct _MetalESFields
    rho::_MESF
    Ex::_MESF
end

struct _MetalESMotion
    x::_MESF
    vx::_MESF
end

include("velocity_bath.jl")
include("coulomb.jl")
include("pair_supply.jl")
include("photoionization.jl")

mutable struct _ResidentMetalES{C,D,S<:_MESShape} <: _MES.MetalElectrostaticStepper
    const configuration::C
    const device::D
    const shape::S
    const species::Vector{_MESParticle}
    const owners::Tuple{Vararg{_MESParticle}}
    counts::Vector{Int}
    binding::Vector{_MESBinding}
    fields::_MetalESFields
    previous::_MetalESFields
    candidate::_MetalESFields
    previous_vx::Vector{_MESF}
    motion::Vector{_MetalESMotion}
    bath::Union{Nothing,_MetalESBath}
    coulomb::Union{Nothing,_MetalESCoulomb}
    pair_supply::Union{Nothing,_MESPairPhase}
    pair_origin::UInt64
    pair_prefix::Union{Nothing,NTuple{2,_MESPairPrefix}}
    photo_stock::Union{Nothing,_MESPhotoStock}
    last_impulse::_MESF
    candidate_impulse::_MESF
    const work::_MESF
    const increment::_MESF
    const controls::_MESF
    const flag::_MESFlag
    initialized::Bool
    time::Float32
    step::Int
    last_dt::Float32
    const busy::Threads.Atomic{Bool}
end

_mes_float(n) = _MESF(undef, n)
_mes_fields(n) = _MetalESFields(_mes_float(n), _mes_float(n))
_mes_motion(n) = _MetalESMotion(_mes_float(n), _mes_float(n))
_mes_arrays(f::_MetalESFields) = (f.rho, f.Ex)
_mes_arrays(w::_MetalESMotion) = (w.x, w.vx)
_mes_binding(ps::_MESParticle) = (only(ps.x), ps.v..., ps.weight, ps.id, ps.tag)
_mes_shape_tag(::_MES.CIC) = :nodal_cic_face_top_hat
_mes_shape_tag(::_MES.TSC) = :nodal_tsc_face_linear
_mes_source_policy(::_MES.CIC) = :represented_endpoint_segment_impulse
_mes_source_policy(::_MES.TSC) = :represented_endpoint_quadratic_cloud_impulse
_mes_shape_kernels(::_MES.CIC) = (charge = _mes_charge!, drift = _mes_drift!, finish = _mes_finish!)
_mes_shape_kernels(::_MES.TSC) =
    (charge = _mes_tsc_charge!, drift = _mes_tsc_drift!, finish = _mes_tsc_finish!)

function _mes_acquire(st; owner = "Metal electrostatic")
    Threads.atomic_cas!(st.busy, false, true) == false ||
        throw(ArgumentError("$owner state already has an active operation"))
    return nothing
end

_mes_release(st) = (Threads.atomic_xchg!(st.busy, false); nothing)

function _mes_scalar(value, name)
    represented = Float32(value)
    isfinite(value) &&
        _mes_supported(represented) &&
        (_MES._particle_stored_zero(value) || !_mes_zero(represented)) ||
        throw(ArgumentError("Metal electrostatic $name must be zero or normal Float32"))
    return represented
end

function _mes_duration(dt, fixed = nothing)
    isfinite(dt) && _MES._stored_nonnegative(dt) ||
        throw(ArgumentError("Metal electrostatic dt must be finite and nonnegative"))
    h = _mes_scalar(dt, "dt")
    fixed === nothing ||
        _mes_zero(h) ||
        isequal(h, fixed) ||
        throw(ArgumentError("Metal electrostatic requires its fixed timestep"))
    return h
end

function _mes_half_kick(q, m, h)
    _mes_supported(q) && _mes_supported(m) && m > 0 || throw(
        ArgumentError("Metal electrostatic requires normal mass and normal or zero signed charge"),
    )
    Q = _MES._exact_rational
    kick = _MES._from_exact(Float32, Q(q) * Q(h) / (2 * Q(m)))
    _mes_supported(kick) && (_mes_zero(q) || !_mes_zero(kick)) ||
        throw(ArgumentError("Metal electrostatic original-factor half kick exceeds native range"))
    return kick
end

function _mes_storage_leaf(a, n, dev; owner = "Metal electrostatic")
    a isa Union{_MESF,_MESI,_MEST,_MESFlag,_MESSharedF} && a.offset == 0 ||
        throw(ArgumentError("$owner requires ordinary offset-zero Metal vectors"))
    axes(a, 1) == Base.OneTo(n) ||
        throw(DimensionMismatch("$owner device leaf has incorrect shape"))
    Metal.device(a) == dev || throw(ArgumentError("$owner arrays must reside on the bound device"))
    return nothing
end

function _mes_independent(arrays; owner = "Metal electrostatic")
    for i in eachindex(arrays), j = 1:(i-1)
        a, b = arrays[i], arrays[j]
        (a === b || a.data[] === b.data[] || Base.mightalias(a, b)) &&
            throw(ArgumentError("$owner device storage roles overlap"))
    end
    return nothing
end

function _mes_owned(st)
    arrays = Any[
        _mes_arrays(st.fields)...,
        _mes_arrays(st.previous)...,
        _mes_arrays(st.candidate)...,
        st.last_impulse,
        st.candidate_impulse,
        st.work,
        st.increment,
        st.controls,
        st.flag,
    ]
    for (ps, previous, motion) in zip(st.species, st.previous_vx, st.motion)
        append!(arrays, _mes_binding(ps))
        push!(arrays, previous)
        append!(arrays, _mes_arrays(motion))
    end
    _mes_bath_arrays!(arrays, st.bath)
    if st.pair_prefix !== nothing
        for leaves in st.pair_prefix
            append!(arrays, leaves)
        end
    end
    if st.photo_stock !== nothing
        push!(arrays, st.photo_stock.lifetimes, st.photo_stock.counts)
    end
    return _mes_coulomb_arrays!(arrays, st.coulomb)
end

function _mes_storage(st, species; bound = true)
    Metal.device() == st.device ||
        throw(ArgumentError("Metal electrostatic operation requires its bound task device"))
    _MES._boris_accuracy_mode() || throw(
        ArgumentError(
            "Metal electrostatic host arithmetic requires nearest rounding and gradual underflow",
        ),
    )
    st.configuration.shape === _mes_shape_tag(st.shape) &&
        st.configuration.source_policy === _mes_source_policy(st.shape) ||
        throw(ArgumentError("Metal electrostatic shape differs from its configured binding"))
    species isa AbstractVector &&
        axes(species, 1) == Base.OneTo(length(st.species)) == Base.OneTo(length(st.owners)) ||
        throw(ArgumentError("Metal electrostatic requires its original ordered populations"))
    all(
        length(a) == length(st.species) for a in (st.counts, st.binding, st.previous_vx, st.motion)
    ) || throw(ArgumentError("Metal electrostatic workspace and population layouts differ"))
    for (i, ps) in enumerate(species)
        ps === st.species[i] &&
            ps === st.owners[i] &&
            ps isa _MESParticle &&
            isequal((ps.q, ps.m), st.configuration.species[i]) || throw(
            ArgumentError(
                "Metal electrostatic population object, order or original factors changed",
            ),
        )
        n = length(ps.weight)
        0 <= n <= _MES_PARTICLE_LIMIT ||
            throw(ArgumentError("Metal electrostatic particle count exceeds its index range"))
        leaves = _mes_binding(ps)
        if bound
            n == st.counts[i] && all(j -> leaves[j] === st.binding[i][j], eachindex(leaves)) ||
                throw(ArgumentError("Metal electrostatic binding changed; call init! explicitly"))
        end
        foreach(a -> _mes_storage_leaf(a, n, st.device), leaves)
        for a in (st.previous_vx[i], _mes_arrays(st.motion[i])...)
            _mes_storage_leaf(a, bound ? n : length(a), st.device)
        end
    end
    _mes_bath_storage(st, st.counts, bound)
    _mes_coulomb_storage(st, st.counts, bound)
    pair_ready = _mes_growth_config(st.configuration) !== nothing && st.initialized
    pair_ready == (st.pair_supply !== nothing) == (st.pair_prefix !== nothing) ||
        throw(ArgumentError("Metal electrostatic paired source storage differs from its phase"))
    if pair_ready
        for (count, leaves) in zip(st.pair_supply.initial_counts, st.pair_prefix)
            foreach(a -> _mes_storage_leaf(a, count, st.device), leaves)
        end
    end
    photo = _mes_photo_config(st.configuration)
    stock = st.photo_stock
    (photo !== nothing && st.initialized) == (stock !== nothing) ||
        throw(ArgumentError("Metal electrostatic optical stock differs from its phase"))
    if stock !== nothing
        _mes_storage_leaf(stock.lifetimes, photo.capacity, st.device)
        _mes_storage_leaf(stock.counts, 2, st.device)
    end
    n = only(st.configuration.n)
    for a in (
        _mes_arrays(st.fields)...,
        _mes_arrays(st.previous)...,
        _mes_arrays(st.candidate)...,
        st.last_impulse,
        st.candidate_impulse,
        st.increment,
    )
        _mes_storage_leaf(a, n, st.device)
    end
    _mes_storage_leaf(st.work, st.configuration.scan_cells, st.device)
    _mes_storage_leaf(st.controls, 2, st.device)
    _mes_storage_leaf(st.flag, 1, st.device)
    _mes_independent(_mes_owned(st))
    return nothing
end

# Metal 1.11 uses its ordinary compiler mode and predates the fastmath keyword.
# For builds that expose the option, override even a caller's fast-math default.
@static if isdefined(Metal, :COMPILER_KWARGS) && :fastmath in Metal.COMPILER_KWARGS
    function _mes_enqueue!(flag, kernel, count, threads, groups, args...)
        Metal.@metal fastmath = false threads = threads groups = groups kernel(flag, count, args...)
        return nothing
    end
else
    function _mes_enqueue!(flag, kernel, count, threads, groups, args...)
        Metal.@metal threads = threads groups = groups kernel(flag, count, args...)
        return nothing
    end
end

function _mes_launch!(st, kernel, count, args...)
    count == 0 && return nothing
    threads, groups = _metal_launch_config(count)
    _mes_enqueue!(st.flag, kernel, count, threads, groups, args...)
    return nothing
end

function _mes_ready!(st, label; owner = "Metal electrostatic")
    Metal.synchronize()
    iszero(only(Array(st.flag))) ||
        throw(ArgumentError("$owner $label exceeds the native particle or field domain"))
    return nothing
end

# A failed compilation or device operation may follow earlier asynchronous
# kernels. Drain the current task before relinquishing the state's scratch.
function _mes_batch(f)
    try
        return f()
    catch
        Metal.synchronize()
        rethrow()
    end
end

function _mes_validate_particles(st, species)
    L = only(st.configuration.L)
    for ps in species
        _mes_launch!(
            st,
            _mes_validate_particles!,
            length(ps.weight),
            only(ps.x),
            ps.v,
            ps.weight,
            L,
        )
    end
    return nothing
end

function _MES.metal_electrostatic_stepper(n::Tuple, L::Tuple, species; kwargs...)
    throw(ArgumentError("Metal electrostatic requires private Float32 D1 Metal particles"))
end

"""
    metal_electrostatic_stepper(n, L, species; dt, background_charge=0, shape=CIC(),
        velocity_bath=nothing, coulomb=nothing, pair_supply=nothing, photoionization=nothing)

Create a resident periodic D1/3V Float32 kinetic electrostatic solver.
Nodal CIC or TSC charge supplies a work-efficient device Gauss prefix solve.
The electric face gather and trajectory impulse use the matched top-hat or
linear face basis, respectively. An optional Coulomb source supports self
scattering and one cross-species channel. Set `pairing=:reuse` in the cross
channel to scatter all rows in each occupied pair of cell lists. Set `weight_policy=:stochastic`
inside `coulomb` for unequal positive weights. The Coulomb source or a
prescribed velocity bath acts after the final electric kick.
`pair_supply=(rate=..., capacity=..., weight=...)` configures finite growth of
colocated opposite-charge rows at the same integer boundary.
`photoionization` instead creates those rows from a finite stationary neutral
stock with optical lifetime and photon recoil laws.
See `docs/METAL_ELECTROSTATIC.md`.
"""
function _MES.metal_electrostatic_stepper(
    n::Tuple,
    L::Tuple,
    species::AbstractVector;
    dt::Real,
    background_charge::Real = 0,
    shape = _MES.CIC(),
    velocity_bath = nothing,
    coulomb = nothing,
    pair_supply = nothing,
    photoionization = nothing,
)
    length(n) == length(L) == 1 && n[1] isa Integer && L[1] isa Float32 ||
        throw(ArgumentError("Metal electrostatic needs one integer count and Float32 length"))
    2 <= n[1] <= _MES_GRID_LIMIT ||
        throw(ArgumentError("Metal electrostatic grid exceeds its Float32 logical index range"))
    shape isa _MESShape || throw(ArgumentError("Metal electrostatic supports CIC() or TSC()"))
    _metal_functional() || throw(ArgumentError("Metal electrostatic requires a functional device"))
    _MES._boris_accuracy_mode() || throw(
        ArgumentError("Metal electrostatic requires nearest host rounding and gradual underflow"),
    )
    grid = _MES.YeeGrid((Int(only(n)),), L; boundaries = (:periodic,))
    count, dx = only(grid.n), only(grid.dx)
    _mes_supported(dx / 2.0f0) && dx / 2.0f0 > 0 ||
        throw(ArgumentError("Metal electrostatic half-cell width must be positive normal Float32"))
    h = _mes_duration(dt)
    !_mes_zero(h) || throw(ArgumentError("Metal electrostatic requires positive fixed dt"))
    background = _mes_scalar(background_charge, "fixed charge")
    !isempty(species) &&
        axes(species, 1) == Base.OneTo(length(species)) &&
        all(ps -> ps isa _MESParticle, species) || throw(
        ArgumentError(
            "Metal electrostatic requires a nonempty ordered array of private populations",
        ),
    )
    owners = _MESParticle[ps for ps in species]
    phases = Tuple(_mes_half_kick(ps.q, ps.m, h) for ps in owners)
    counts = Int[length(ps.weight) for ps in owners]
    dev = Metal.device()
    for (ps, k) in zip(owners, counts)
        0 <= k <= _MES_PARTICLE_LIMIT ||
            throw(ArgumentError("Metal electrostatic particle count exceeds its index range"))
        foreach(a -> _mes_storage_leaf(a, k, dev), _mes_binding(ps))
    end
    _mes_independent(Any[a for ps in owners for a in _mes_binding(ps)])
    padded = nextpow(2, count)
    configuration = (
        n = grid.n,
        L = grid.L,
        dx = grid.dx,
        dt = h,
        background_charge = background,
        scan_cells = padded,
        species = Tuple((ps.q, ps.m) for ps in owners),
        half_kick = phases,
        shape = _mes_shape_tag(shape),
        boundary = :periodic,
        field_policy = :blelloch_periodic_closed_prefix_zero_mean,
        motion_policy = :integer_velocity_verlet,
        source_policy = _mes_source_policy(shape),
        arithmetic = :native_normal_or_zero,
    )
    Base.count(!isnothing, (velocity_bath, coulomb, pair_supply, photoionization)) <= 1 ||
        throw(ArgumentError("Metal electrostatic accepts one particle or velocity source"))
    bath = _mes_bath_configuration(velocity_bath, h, owners)
    collision = _mes_coulomb_configuration(coulomb, h, owners)
    supply = _mes_pair_configuration(pair_supply, owners, counts)
    photo = _mes_photo_configuration(photoionization, owners, counts)
    bath === nothing || (configuration = merge(configuration, (; velocity_bath = bath)))
    collision === nothing || (configuration = merge(configuration, (; coulomb = collision)))
    supply === nothing || (configuration = merge(configuration, (pair_supply = supply,)))
    photo === nothing || (configuration = merge(configuration, (photoionization = photo,)))
    st = _ResidentMetalES(
        configuration,
        dev,
        shape,
        owners,
        Tuple(owners),
        counts,
        [_mes_binding(ps) for ps in owners],
        _mes_fields(count),
        _mes_fields(count),
        _mes_fields(count),
        map(_mes_float, counts),
        map(_mes_motion, counts),
        _mes_new_bath(bath, counts),
        _mes_new_coulomb(collision, counts, count),
        nothing,
        zero(UInt64),
        nothing,
        nothing,
        _mes_float(count),
        _mes_float(count),
        _mes_float(padded),
        _mes_float(count),
        _mes_float(2),
        _MESFlag(UInt32[0]),
        false,
        0.0f0,
        0,
        0.0f0,
        Threads.Atomic{Bool}(false),
    )
    _mes_storage(st, owners)
    _mes_batch() do
        foreach(a -> fill!(a, 0.0f0), _mes_arrays(st.fields))
        _mes_validate_particles(st, owners)
        _mes_coulomb_admit_weights!(st, st.coulomb, owners)
        _mes_ready!(st, "seed")
    end
    return st
end

_MES.metal_electrostatic_stepper(n::Tuple, L::Tuple, ps::_MESParticle; kwargs...) =
    _MES.metal_electrostatic_stepper(n, L, _MESParticle[ps]; kwargs...)

function _mes_phase(initialized, time, step, last, dt)
    initialized === true &&
        time isa Float32 &&
        step isa Int &&
        last isa Float32 &&
        isfinite(time) &&
        step >= 0 ||
        throw(ArgumentError("Metal electrostatic requires an initialized synchronized phase"))
    isequal(last, iszero(step) ? 0.0f0 : dt) ||
        throw(ArgumentError("Metal electrostatic clock differs from its fixed timestep"))
    isequal(time, _MES._fixed_step_replayed_time(dt, step)) ||
        throw(ArgumentError("Metal resident time differs from its fixed step history"))
    return nothing
end

function _mes_boundary!(st, species)
    _mes_storage(st, species)
    _mes_phase(st.initialized, st.time, st.step, st.last_dt, st.configuration.dt)
    bath = st.bath
    _mes_validate_bath_phase(
        _mes_bath_config(st.configuration),
        bath === nothing ? nothing : bath.phase,
        st.step,
    )
    coulomb = st.coulomb
    _mes_validate_coulomb_phase(
        _mes_coulomb_config(st.configuration),
        coulomb === nothing ? nothing : coulomb.phase,
        st.step,
        species,
        only(st.configuration.n),
    )
    # Before any birth the inventory cannot identify a changed ID origin.
    if st.pair_supply !== nothing
        st.pair_supply.initial_max_id == st.pair_origin ||
            throw(ArgumentError("Metal source ID origin differs from the loaded prefix"))
    end
    photo = _mes_photo_config(st.configuration)
    if photo === nothing
        _mes_pair_phase(
            _mes_pair_config(st.configuration),
            st.pair_supply,
            st.time,
            st.step,
            st.configuration.dt,
            st.counts,
        )
    else
        _mes_photo_phase(photo, st.pair_supply, st.time, st.step, st.configuration.dt, st.counts)
    end
    fill!(st.flag, UInt32(0))
    _mes_validate_particles(st, species)
    st.pair_supply === nothing || _mes_pair_inventory(st, species)
    _mes_coulomb_admit_weights!(st, coulomb, species)
    _mes_launch!(st, _mes_validate_fields!, only(st.configuration.n), _mes_arrays(st.fields))
    return nothing
end

function _mes_tree_up!(st)
    stride, padded = 1, st.configuration.scan_cells
    while stride < padded
        _mes_launch!(st, _mes_tree_up!, padded ÷ (2 * stride), st.work, stride)
        stride *= 2
    end
    return nothing
end

function _mes_mean!(st, field, slot)
    n, padded = only(st.configuration.n), st.configuration.scan_cells
    _mes_launch!(st, _mes_load_mean!, padded, st.work, field, n)
    _mes_tree_up!(st)
    _mes_launch!(st, _mes_tree_root!, 1, st.work, st.controls, padded, slot)
    return nothing
end

function _mes_solve!(st, field, positions, species)
    n, dx = only(st.configuration.n), only(st.configuration.dx)
    charge = _mes_shape_kernels(st.shape).charge
    source = st.pair_supply
    paired = source !== nothing && source.born > 0
    paired && (positions = Tuple(positions))
    fill!(field.rho, st.configuration.background_charge)
    for (s, (x, ps)) in enumerate(zip(positions, species))
        _mes_zero(ps.q) && continue
        if paired
            other = 3 - s
            _mes_launch!(
                st,
                _mes_pair_charge!,
                length(x),
                field.rho,
                x,
                ps.weight,
                positions[other],
                source.initial_counts[s],
                source.initial_counts[other],
                ps.q,
                dx,
                n,
                st.shape,
            )
        else
            _mes_launch!(st, charge, length(x), field.rho, x, ps.weight, ps.q, dx, n)
        end
    end
    _mes_launch!(st, _mes_validate_fields!, n, (field.rho,))
    return _mes_field_from_charge!(st, field.Ex, field.rho)
end

function _mes_field_from_charge!(st, Ex, rho)
    n, dx = only(st.configuration.n), only(st.configuration.dx)
    _mes_mean!(st, rho, 1)
    padded = st.configuration.scan_cells
    _mes_launch!(st, _mes_load_prefix!, padded, st.work, st.increment, rho, st.controls, n, dx)
    _mes_tree_up!(st)
    _mes_launch!(st, _mes_tree_root!, 1, st.work, st.controls, padded, 0)
    stride = padded ÷ 2
    while stride > 0
        _mes_launch!(st, _mes_tree_down!, padded ÷ (2 * stride), st.work, stride)
        stride ÷= 2
    end
    _mes_launch!(st, _mes_prefix_field!, n, Ex, st.work, st.increment)
    # Exact Gauss increments sum to zero. Distribute the native prefix tail
    # over all cells before fixing the mean, rather than putting it at the seam.
    _mes_launch!(st, _mes_tree_root!, 1, Ex, st.controls, n, 1)
    _mes_launch!(st, _mes_close_prefix!, n, Ex, st.controls)
    _mes_mean!(st, Ex, 2)
    _mes_launch!(st, _mes_center_field!, n, Ex, st.controls)
    return nothing
end

function _mes_commit!(st, prepared)
    # Every queued operation and all shape/allocation checks have completed.
    for (ps, leaves) in zip(st.owners, prepared.binding)
        ps.x = (leaves[1],)
        ps.v = (leaves[2], leaves[3], leaves[4])
        ps.weight, ps.id, ps.tag = leaves[5], leaves[6], leaves[7]
    end
    st.fields, st.previous, st.candidate = prepared.fields, prepared.previous, prepared.candidate
    st.previous_vx, st.motion = prepared.previous_vx, prepared.motion
    st.bath, st.coulomb = prepared.bath, prepared.coulomb
    st.pair_supply, st.pair_prefix = prepared.pair_supply, prepared.pair_prefix
    st.photo_stock = prepared.photo_stock
    st.pair_supply === nothing || (st.pair_origin = st.pair_supply.initial_max_id)
    st.last_impulse, st.candidate_impulse = prepared.last_impulse, st.last_impulse
    st.counts, st.binding = prepared.counts, prepared.binding
    st.time, st.step, st.last_dt = prepared.time, prepared.step, prepared.last_dt
    st.initialized = true
    return st
end

function _MES.init!(st::_ResidentMetalES, species::AbstractVector = st.species)
    _mes_acquire(st)
    try
        _mes_storage(st, species; bound = false)
        st.pair_supply === nothing ||
            throw(ArgumentError("Metal electrostatic pair supply already has an accepted phase"))
        prepared = _mes_batch() do
            counts = Int[length(ps.weight) for ps in species]
            motion, previous_vx = map(_mes_motion, counts), map(_mes_float, counts)
            previous = _mes_fields(only(st.configuration.n))
            cfg = _mes_bath_config(st.configuration)
            phase = if st.bath === nothing
                nothing
            else
                epoch = st.bath.phase.epoch
                _mes_zero_bath(st.initialized ? Base.checked_add(epoch, one(UInt64)) : epoch)
            end
            bath = _mes_new_bath(cfg, counts, phase)
            collision = _mes_coulomb_config(st.configuration)
            coulomb_phase = if st.coulomb === nothing
                nothing
            else
                epoch = st.coulomb.phase.transfer.epoch
                next_epoch = st.initialized ? Base.checked_add(epoch, one(UInt64)) : epoch
                _mes_zero_coulomb(next_epoch, _mes_coulomb_cross(collision))
            end
            coulomb =
                _mes_new_coulomb(collision, counts, only(st.configuration.n), coulomb_phase)
            arrays = Any[_mes_owned(st)..., _mes_arrays(previous)..., previous_vx...]
            for w in motion
                append!(arrays, _mes_arrays(w))
            end
            _mes_bath_arrays!(arrays, bath)
            _mes_independent(_mes_coulomb_arrays!(arrays, coulomb))
            fill!(st.flag, UInt32(0))
            _mes_validate_particles(st, species)
            _mes_coulomb_admit_weights!(st, coulomb, species)
            pair_supply, pair_prefix = _mes_pair_seed(st, species, counts)
            photo_stock = _mes_photo_stock(st, _mes_photo_config(st.configuration))
            if pair_prefix !== nothing
                for leaves in pair_prefix
                    append!(arrays, leaves)
                end
                if photo_stock !== nothing
                    push!(arrays, photo_stock.lifetimes, photo_stock.counts)
                end
                _mes_independent(arrays)
            end
            fields = st.candidate
            _mes_solve!(st, fields, (only(ps.x) for ps in species), species)
            _mes_ready!(st, "initialization")
            foreach(copyto!, _mes_arrays(previous), _mes_arrays(fields))
            for (v, ps) in zip(previous_vx, species)
                copyto!(v, ps.v[1])
            end
            _mes_bath_seed!(bath, species)
            _mes_coulomb_seed!(coulomb, species)
            last_impulse = st.candidate_impulse
            fill!(last_impulse, 0.0f0)
            binding = [_mes_binding(ps) for ps in species]
            Metal.synchronize()
            (;
                fields,
                previous,
                candidate = st.fields,
                previous_vx,
                motion,
                bath,
                coulomb,
                pair_supply,
                pair_prefix,
                photo_stock,
                last_impulse,
                counts,
                binding,
                time = 0.0f0,
                step = 0,
                last_dt = 0.0f0,
            )
        end
        return _mes_commit!(st, prepared)
    finally
        _mes_release(st)
    end
end

function _MES.step!(
    st::_ResidentMetalES,
    species::AbstractVector = st.species;
    dt::Real = st.configuration.dt,
)
    _mes_acquire(st)
    try
        h = _mes_duration(dt, st.configuration.dt)
        Metal.device() == st.device ||
            throw(ArgumentError("Metal electrostatic task device differs"))
        prepared = _mes_batch() do
            _mes_boundary!(st, species)
            if _mes_zero(h)
                _mes_ready!(st, "ready boundary")
                return nothing
            end
            time, step = _MES._validated_step_clock(st.time, st.step, h)
            pair_supply = _mes_pair_proposal(st, time)
            old_source = st.pair_supply
            paired = old_source !== nothing && old_source.born > 0
            cfg = st.configuration
            L, dx, n = only(cfg.L), only(cfg.dx), only(cfg.n)
            kernels = _mes_shape_kernels(st.shape)
            I = st.candidate_impulse
            fill!(I, 0.0f0)
            for (i, ps) in enumerate(species)
                w = st.motion[i]
                _mes_launch!(
                    st,
                    kernels.drift,
                    paired ? old_source.initial_counts[i] : length(ps.weight),
                    w.x,
                    w.vx,
                    I,
                    only(ps.x),
                    ps.v[1],
                    st.fields.Ex,
                    ps.weight,
                    ps.q,
                    cfg.half_kick[i],
                    h,
                    L,
                    dx,
                    n,
                )
            end
            paired && _mes_pair_paths!(st, species, I, h)
            _mes_launch!(st, _mes_validate_fields!, n, (I,))
            _mes_solve!(st, st.candidate, (w.x for w in st.motion), species)
            for (i, w) in enumerate(st.motion)
                _mes_launch!(
                    st,
                    kernels.finish,
                    length(w.x),
                    w.vx,
                    w.x,
                    st.candidate.Ex,
                    cfg.half_kick[i],
                    dx,
                    n,
                )
            end
            bath = _mes_advance_bath(st, species, step, st.bath)
            coulomb = _mes_advance_coulomb(st, species, step, st.coulomb)
            source = st.bath === nothing ? st.coulomb : st.bath
            source === nothing && _mes_ready!(st, "drift, deposition, Gauss scan or final kick")
            binding, previous_vx, motion, counts =
                if pair_supply === nothing || iszero(pair_supply.last_born)
                    leaves = _MESBinding[
                        (w.x, _mes_finish_velocity(ps, w, source, i)..., ps.weight, ps.id, ps.tag) for (i, (ps, w)) in enumerate(zip(species, st.motion))
                    ]
                    previous = [ps.v[1] for ps in species]
                    recycled = [
                        _MetalESMotion(only(ps.x), vx) for (ps, vx) in zip(species, st.previous_vx)
                    ]
                    leaves, previous, recycled, st.counts
                else
                    _mes_grow_pairs!(st, species, pair_supply)
                end
            (;
                fields = st.candidate,
                previous = st.fields,
                candidate = st.previous,
                previous_vx,
                motion,
                bath,
                coulomb,
                pair_supply,
                pair_prefix = st.pair_prefix,
                photo_stock = st.photo_stock,
                last_impulse = I,
                counts,
                binding,
                time,
                step,
                last_dt = h,
            )
        end
        prepared === nothing && return st
        return _mes_commit!(st, prepared)
    finally
        _mes_release(st)
    end
end

_MES.init!(st::_ResidentMetalES, ps::_MESParticle) = _MES.init!(st, _MESParticle[ps])
_MES.step!(st::_ResidentMetalES, dt::Real) = _MES.step!(st; dt)
_MES.step!(st::_ResidentMetalES, species::AbstractVector, dt::Real) = _MES.step!(st, species; dt)
_MES.step!(st::_ResidentMetalES, ps::_MESParticle; dt::Real = st.configuration.dt) =
    _MES.step!(st, _MESParticle[ps]; dt)
_MES.step!(st::_ResidentMetalES, ps::_MESParticle, dt::Real) = _MES.step!(st, ps; dt)
