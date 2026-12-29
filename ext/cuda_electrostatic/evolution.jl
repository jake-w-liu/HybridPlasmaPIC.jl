include("pair_supply.jl")
include("photoionization.jl")

struct _CUDAESFields
    rho::_CHF
    Ex::_CHF
end

struct _CUDAESMotion
    x::_CHF
    vx::_CHF
    bath::Union{Nothing,_CUDAESBathMotion}
    coulomb::Union{Nothing,_CUDAESCoulombMotion}
end

_ces_coulomb_opening(w::_CUDAESMotion, ps, configuration) = (w.vx, ps.v[2], ps.v[3])
_ces_coulomb_closing(::_CUDAESMotion, ps, configuration) = ps.v
_ces_coulomb_positions(w::_CUDAESMotion, ps, replay) = replay ? only(ps.x) : w.x

struct _CUDAESGrid
    n::Tuple{Int}
    L::Tuple{Float64}
    dx::Tuple{Float64}
    ik::_CHC
    gain::Float64
end

const _CESShape = Union{_CH.CIC,_CH.TSC}

mutable struct _ResidentCUDAElectrostatic{F,C,S<:_CESShape} <: _CH.CUDAElectrostaticStepper
    const g::_CUDAESGrid
    const dt::Float64
    const background::Float64
    const shape::S
    const configuration::C
    const species::Vector{_CHParticle}
    const kicks::Vector{Float64}
    counts::Vector{Int}
    binding::Vector{Tuple{_CHF,_CHF,_CHF,_CHF,_CHF,_CHI,_CHT}}
    fields::_CUDAESFields
    candidate::_CUDAESFields
    motion::Vector{_CUDAESMotion}
    const raw::_CHF
    const fourier::F
    const status::_CHStatus
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    initialized::Bool
    time::Float64
    step::Int
    last_dt::Float64
    bath::Union{Nothing,_CESBathPhase}
    bath_binding::Union{Nothing,_CESBathPhase}
    coulomb::Union{Nothing,_CESCoulombPhase,_CESCoulombWithCrossPhase}
    pair_supply::Union{Nothing,_CESPairPhase}
    pair_origin::UInt64
    pair_prefix::Union{Nothing,NTuple{2,_CESPairPrefix}}
    photo_stock::Union{Nothing,_CESPhotoStock}
    const busy::Threads.Atomic{Bool}
end

_ces_fields(n) = _CUDAESFields(_ch_float(n), _ch_float(n))
_ces_arrays(f::_CUDAESFields) = (f.rho, f.Ex)
function _ces_motion_rows(w::_CUDAESMotion)
    motion = w.bath === nothing ? (w.x, w.vx) : (w.x, w.vx, w.bath.transverse..., w.bath.transfer)
    return w.coulomb === nothing ? motion : (motion..., _ces_coulomb_rows(w.coulomb)...)
end
function _ces_arrays(w::_CUDAESMotion)
    rows = _ces_motion_rows(w)
    return w.coulomb === nothing ? rows : (rows..., w.coulomb.offsets, w.coulomb.receipt)
end
_ces_scope(f, st) = _ch_scope(f, st.context, st.stream)

function _ces_allocate_motion(configuration, counts)
    settings = _ces_bath(configuration)
    collision = _ces_coulomb(configuration)
    return map(eachindex(counts)) do s
        n = counts[s]
        bath =
            _ces_bath_active(settings, s) ?
            _CUDAESBathMotion((_ch_float(n), _ch_float(n)), _CESBathBuffer(undef, n)) : nothing
        coulomb = _ces_coulomb_motion(collision, s, n, only(configuration.n))
        _CUDAESMotion(_ch_float(n), _ch_float(n), bath, coulomb)
    end
end

function _ces_motion_publication(ps, staged)
    collision = staged.coulomb
    if collision !== nothing
        binding = (staged.x, collision.after..., ps.weight, ps.id, ps.tag)
        next = _CUDAESCoulombMotion(
            (staged.vx, ps.v[2], ps.v[3]),
            collision.before,
            collision.transfer,
            collision.keys,
            collision.offsets,
            collision.receipt,
        )
        return binding, _CUDAESMotion(ps.x[1], ps.v[1], nothing, next)
    end
    transverse = staged.bath === nothing ? (ps.v[2], ps.v[3]) : staged.bath.transverse
    binding = (staged.x, staged.vx, transverse..., ps.weight, ps.id, ps.tag)
    bath =
        staged.bath === nothing ? nothing :
        _CUDAESBathMotion((ps.v[2], ps.v[3]), staged.bath.transfer)
    return binding, _CUDAESMotion(ps.x[1], ps.v[1], bath, nothing)
end

function _ces_acquire(st)
    Threads.atomic_cas!(st.busy, false, true) == false ||
        throw(ArgumentError("CUDA electrostatic state already has an active operation"))
    return nothing
end

_ces_release(st) = (Threads.atomic_xchg!(st.busy, false); nothing)

function _ces_signed(value::Real, name)
    converted = _ch_round_input(Float64, value)
    isfinite(value) &&
        _ch_supported(converted) &&
        (_CH._particle_stored_zero(value) || !_ch_zero(converted)) ||
        throw(ArgumentError("CUDA electrostatic $name must be zero or normal Float64"))
    return converted
end

function _ces_kick_factor(q, m, dt)
    _ch_supported(q) && _ch_supported(m) && m > 0 || throw(
        ArgumentError("CUDA electrostatic requires finite normal mass and normal or zero charge"),
    )
    Q = _CH._exact_rational
    coefficient = _CH._from_exact(Float64, Q(q) * Q(dt) / (2 * Q(m)))
    _ch_supported(coefficient) && (_ch_zero(q) || !_ch_zero(coefficient)) || throw(
        ArgumentError("CUDA electrostatic original-factor half kick does not fit its native range"),
    )
    return coefficient
end

function _ces_metadata(n, L)
    metadata = _CH.SpectralOperators._fourier_metadata(n, L)
    k = metadata.kvec[1]
    multiplier = Vector{ComplexF64}(undef, only(n))
    for i in eachindex(multiplier, k)
        projected = i == 1 || (iseven(only(n)) && i == only(n) ÷ 2 + 1)
        if projected
            multiplier[i] = zero(ComplexF64)
        else
            _ch_supported(k[i]) && !_ch_zero(k[i]) ||
                throw(ArgumentError("CUDA electrostatic Fourier wavenumber exceeds native range"))
            value = -inv(k[i])
            _ch_supported(value) && !_ch_zero(value) ||
                throw(ArgumentError("CUDA electrostatic Poisson multiplier exceeds native range"))
            multiplier[i] = ComplexF64(0.0, value)
        end
    end
    return metadata.dx, multiplier
end

function _ces_configuration(g, dt, background, species, kicks, shape)
    return (
        n = g.n,
        L = g.L,
        dx = g.dx,
        gain = g.gain,
        dt = dt,
        background_charge = background,
        species = Tuple((ps.q, ps.m) for ps in species),
        half_kick = Tuple(kicks),
        shape = _ch_shape_tag(shape),
        boundary = :periodic,
        field_policy = :poisson_projected_dc_nyquist,
        motion_policy = :synchronized_velocity_verlet,
        arithmetic = :separate_rne_native_reject,
    )
end

function _CH.cuda_electrostatic_stepper(n::Tuple, L::Tuple, species; kwargs...)
    throw(ArgumentError("CUDA electrostatic requires Float64 D1 DeviceMemory particles"))
end

"""
    cuda_electrostatic_stepper(n, L, species; dt, background_charge=0, shape=CIC(),
        velocity_bath=nothing, coulomb=nothing, source_order=nothing,
        pair_supply=nothing, photoionization=nothing,
        relativistic_c=nothing, charge_sum=nothing)

Create a periodic resident single-device D1–D3/3V electrostatic solver
with Float32 or Float64 storage and matched NGP, CIC, TSC or PCS charge
deposition and electric force gathering. After the classical kick choose
a velocity bath, cell-local Coulomb scattering, pair supply or photoionization.
To combine a bath with Coulomb scattering supply both and set
`source_order=:bath_then_coulomb` or `:coulomb_then_bath`. The second
stage acts on the rounded output of the first. Both orders select the
Cartesian solver even for D1 Float64 CIC and TSC. Set
`source_order=:bath_then_birth` to relax existing markers before adding
pairs from either pair supply or photoionization. Each new pair first
participates in the bath on the following step. With
`source_order=:birth_then_bath`, insert each new pair after the two
field kicks and then apply the full bath update to all active rows.
The latter is a split endpoint impulse, including on the birth step.
Collisionless proper
velocity requires signed bins outside the specialized D1 Float64 CIC
or TSC solver.
Every positive step advances synchronized positions, velocities and fields
with velocity Verlet and an actual resident cuFFT Poisson solve. The electric
operator projects modes with no resolved derivative on any axis.
Their charge remains in storage. See `docs/CUDA_ELECTROSTATIC.md` for phase and admission.

Set `velocity_bath=(frequency=ν, temperature=θ, seed=seed)` to add a
resident Ornstein–Uhlenbeck source after each accepted field step.
`frequency` can be one value or a tuple matching the ordered species.
Use `coulomb=(gcoeff=..., u_floor=..., seed=...)` for a same-species elastic
cell collision stage on equal positive-weight particles. Add
`cross=(species=(a,b), gcoeff=...)` inside that configuration for one matched
interspecies channel with a common positive weight. Set `pairing=:reuse` in
the cross channel to scatter all rows in each occupied pair of cell lists.
For occupancy-dependent physical rates, set
`coulomb=(coulomb_log=Λ, epsilon0=ε, weight_to_number=W, u_floor=u, seed=s)`.
Supply a scalar or symmetric host matrix for the logarithm. Each diagonal
entry sets a self channel. At most one charged species pair can have
positive off-diagonal entries. That pair uses occupancy-corrected reuse.
Use `weight_policy=:stochastic`
inside `coulomb` to admit positive nonuniform weights for both stages.
When continuing an earlier specialized D1 run with fused longitudinal
self rotation, set `self_rotation=:longitudinal_fma` inside `coulomb`.
The reader checks the saved velocities and receipts exactly in this mode.
`pair_supply=(rate=..., capacity=..., weight=...)` adds a finite homogeneous
source of colocated opposite-charge pairs at the synchronized endpoint.
`photoionization` instead creates pairs by ionizing a finite stationary neutral reservoir
with a constant hazard and an explicitly prescribed photon and binding energy.
Use `charge_sum=:signed_bins` to accumulate signed Float64 stencil products
on the device and round their sum directly to field precision. This selects
Cartesian storage and supports each of the four classical sources.
For Cartesian pair supply and photoionization this summation is automatic.
Pass `relativistic_c` for collisionless relativistic proper-velocity evolution.
"""
function _CH.cuda_electrostatic_stepper(
    n::Tuple,
    L::Tuple,
    species::AbstractVector;
    dt::Real,
    background_charge::Real = 0,
    shape = _CH.CIC(),
    velocity_bath = nothing,
    coulomb = nothing,
    source_order = nothing,
    pair_supply = nothing,
    photoionization = nothing,
    relativistic_c::Union{Nothing,Real} = nothing,
    charge_sum = nothing,
)
    Sys.WORD_SIZE == 64 || throw(ArgumentError("CUDA electrostatic requires a 64-bit Julia host"))
    charge_sum === nothing ||
        charge_sum === :signed_bins ||
        throw(ArgumentError("CUDA electrostatic charge_sum requires :signed_bins"))
    if source_order !== nothing
        scattering =
            (source_order === :bath_then_coulomb || source_order === :coulomb_then_bath) &&
            coulomb !== nothing &&
            pair_supply === nothing &&
            photoionization === nothing
        birth =
            (source_order === :bath_then_birth || source_order === :birth_then_bath) &&
            coulomb === nothing &&
            xor(pair_supply !== nothing, photoionization !== nothing)
        velocity_bath !== nothing && relativistic_c === nothing && (scattering || birth) || throw(
            ArgumentError(
                "source_order requires a classical bath with Coulomb scattering (:bath_then_coulomb or :coulomb_then_bath) or one finite pair source (:bath_then_birth or :birth_then_bath)",
            ),
        )
    end
    if source_order !== nothing ||
       charge_sum !== nothing ||
       length(n) != 1 ||
       shape isa Union{_CH.NGP,_CH.PCS} ||
       (!isempty(L) && first(L) isa Float32)
        source_order !== nothing ||
            count(!isnothing, (velocity_bath, coulomb, pair_supply, photoionization)) <= 1 ||
            throw(ArgumentError("Cartesian electrostatic PIC allows only one endpoint source"))
        relativistic_c === nothing ||
            (
                charge_sum === :signed_bins &&
                all(isnothing, (velocity_bath, coulomb, pair_supply, photoionization))
            ) ||
            throw(ArgumentError("Cartesian relativistic motion requires signed bins and no source"))
        return _cex_stepper(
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
    end
    length(n) == length(L) == 1 && n[1] isa Integer && L[1] isa Float64 ||
        throw(ArgumentError("CUDA electrostatic requires one integer count and Float64 length"))
    2 <= n[1] <= _CH_INDEX_LIMIT ||
        throw(ArgumentError("CUDA electrostatic grid exceeds its D1 index domain"))
    shape isa _CESShape || throw(ArgumentError("CUDA electrostatic supports CIC() or TSC()"))
    _ch_positive("electrostatic L", only(L))
    h = _ch_positive("electrostatic dt", _ch_duration(dt))
    background = _ces_signed(background_charge, "background charge")
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA electrostatic requires nearest rounding and gradual underflow"))
    owners = _ch_populations(species)
    if relativistic_c !== nothing
        all(isnothing, (velocity_bath, coulomb, pair_supply, photoionization)) || throw(
            ArgumentError("CUDA relativistic electrostatic PIC requires the source-free policy"),
        )
        return _cesr_construct((Int(only(n)),), L, owners, h, background, shape, relativistic_c)
    end
    kicks = [_ces_kick_factor(ps.q, ps.m, h) for ps in owners]
    velocity_bath === nothing ||
        coulomb === nothing ||
        throw(
            ArgumentError("select either a CUDA electrostatic velocity bath or Coulomb scattering"),
        )
    count(!isnothing, (velocity_bath, coulomb, pair_supply, photoionization)) <= 1 ||
        throw(ArgumentError("CUDA electrostatic supports one completed-interval source policy"))
    bath = _ces_bath_configuration(velocity_bath, h, owners)
    counts = Int[length(ps.weight) for ps in owners]
    supply = _ces_pair_configuration(pair_supply, owners, counts)
    photo = _ces_photo_configuration(photoionization, owners, counts)
    dimensions = (Int(only(n)),)
    dx, multiplier = _ces_metadata(dimensions, L)
    _ch_positive("electrostatic dx", only(dx))
    collision = _ces_d1_coulomb_configuration(coulomb, h, owners, only(dx))
    CUDA.functional() && CUDA.cuFFT.functional() ||
        throw(ArgumentError("CUDA electrostatic requires a functional CUDA device and cuFFT"))
    ctx, dev = CUDA.context(owners[1].x[1]), CUDA.device(owners[1].x[1])
    for (ps, k) in zip(owners, counts)
        0 <= k <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("CUDA electrostatic particle count exceeds its index domain"))
        foreach(a -> _ch_leaf(a, k, ctx, dev), _ch_particle_leaves(ps))
    end
    _ch_independent(Any[a for ps in owners for a in _ch_particle_leaves(ps)])
    CUDA.context()
    CUDA.stream()
    return CUDA.context!(ctx) do
        stream = CUDA.CuStream()
        _ch_scope(ctx, stream) do
            count = only(dimensions)
            ik = _ch_device_vector(multiplier)
            g = _CUDAESGrid(dimensions, L, dx, ik, maximum(abs ∘ imag, multiplier))
            fields, candidate = _ces_fields(count), _ces_fields(count)
            for a in (_ces_arrays(fields)..., _ces_arrays(candidate)...)
                fill!(a, 0.0)
            end
            base = _ces_configuration(g, h, background, owners, kicks, shape)
            configuration = bath === nothing ? base : merge(base, (velocity_bath = bath,))
            collision === nothing || (configuration = merge(configuration, (; coulomb = collision)))
            supply === nothing || (configuration = merge(configuration, (pair_supply = supply,)))
            photo === nothing || (configuration = merge(configuration, (photoionization = photo,)))
            initial_bath = bath === nothing ? nothing : _ces_zero_bath(zero(UInt64))
            state = _ResidentCUDAElectrostatic(
                g,
                h,
                background,
                shape,
                configuration,
                owners,
                kicks,
                counts,
                [_ch_binding(ps) for ps in owners],
                fields,
                candidate,
                _ces_allocate_motion(configuration, counts),
                _ch_float(count),
                _ch_fourier(count),
                CUDA.CuArray{Int64,1,CUDA.DeviceMemory}(undef, 3),
                ctx,
                dev,
                stream,
                false,
                0.0,
                0,
                0.0,
                initial_bath,
                initial_bath,
                collision === nothing ? nothing : _ces_zero_coulomb(zero(UInt64), collision),
                nothing,
                zero(UInt64),
                nothing,
                nothing,
                Threads.Atomic{Bool}(false),
            )
            _ces_storage(state, owners)
            _ces_particle_values(state, owners)
            CUDA.synchronize(stream)
            state
        end
    end
end

_CH.cuda_electrostatic_stepper(n::Tuple, L::Tuple, ps::_CHParticle; kwargs...) =
    _CH.cuda_electrostatic_stepper(n, L, _CHParticle[ps]; kwargs...)

function _ces_owned(st)
    arrays = Any[
        _ces_arrays(st.fields)...,
        _ces_arrays(st.candidate)...,
        st.raw,
        st.g.ik,
        st.fourier.input,
        st.fourier.accumulator,
        st.status,
    ]
    for (ps, w) in zip(st.species, st.motion)
        append!(arrays, _ch_particle_leaves(ps))
        append!(arrays, _ces_arrays(w))
    end
    if st.pair_prefix !== nothing
        for leaves in st.pair_prefix
            append!(arrays, leaves)
        end
    end
    if st.photo_stock !== nothing
        push!(arrays, st.photo_stock.lifetimes, st.photo_stock.counts)
    end
    return arrays
end

function _ces_storage(st, species; bound = true)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA electrostatic requires nearest rounding and gradual underflow"))
    st.configuration.shape === _ch_shape_tag(st.shape) ||
        throw(ArgumentError("CUDA electrostatic shape differs from its configured binding"))
    settings = _ces_bath(st.configuration)
    collision = _ces_coulomb(st.configuration)
    (settings === nothing) == (st.bath === nothing) ||
        throw(ArgumentError("CUDA electrostatic bath phase differs from its configuration"))
    (collision === nothing) == (st.coulomb === nothing) ||
        throw(ArgumentError("CUDA electrostatic Coulomb phase differs from its configuration"))
    supply = _ces_growth_config(st.configuration)
    photo = _ces_photo_config(st.configuration)
    ready = supply !== nothing && st.initialized
    ready == (st.pair_supply !== nothing) == (st.pair_prefix !== nothing) || throw(
        ArgumentError("CUDA electrostatic paired source phase differs from its configuration"),
    )
    ((photo !== nothing && st.initialized) == (st.photo_stock !== nothing)) ||
        throw(ArgumentError("CUDA electrostatic photoionization stock differs from its phase"))
    if st.photo_stock !== nothing
        _ch_vector_binding(st.photo_stock.lifetimes, photo.capacity, st.context, st.device)
        _ch_leaf(st.photo_stock.counts, 2, st.context, st.device)
    end
    if ready
        for (count, leaves) in zip(st.pair_supply.initial_counts, st.pair_prefix)
            foreach(a -> _ch_leaf(a, count, st.context, st.device), leaves)
        end
    end
    species isa AbstractVector && axes(species, 1) == Base.OneTo(length(st.species)) ||
        throw(ArgumentError("CUDA electrostatic requires its bound ordered populations"))
    all(length(a) == length(st.species) for a in (st.counts, st.binding, st.motion, st.kicks)) ||
        throw(ArgumentError("CUDA electrostatic population owners and workspace layouts differ"))
    for (s, ps) in enumerate(species)
        ps === st.species[s] && ps isa _CHParticle ||
            throw(ArgumentError("CUDA electrostatic population object/order/type changed"))
        isequal((ps.q, ps.m), st.configuration.species[s]) &&
            isequal(st.kicks[s], st.configuration.half_kick[s]) ||
            throw(ArgumentError("CUDA electrostatic original particle factors changed"))
        np = length(ps.weight)
        0 <= np <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("CUDA electrostatic particle count exceeds its index domain"))
        leaves = _ch_binding(ps)
        if bound
            np == st.counts[s] && all(j -> leaves[j] === st.binding[s][j], eachindex(leaves)) ||
                throw(ArgumentError("CUDA electrostatic particle binding changed; call init!"))
        end
        foreach(a -> _ch_leaf(a, np, st.context, st.device), leaves)
        _ces_bath_active(settings, s) == (st.motion[s].bath !== nothing) ||
            throw(ArgumentError("CUDA electrostatic bath workspace differs from its configuration"))
        work = st.motion[s].coulomb
        _ces_coulomb_active(collision, s) == (work !== nothing) || throw(
            ArgumentError("CUDA electrostatic Coulomb workspace differs from its configuration"),
        )
        for a in _ces_motion_rows(st.motion[s])
            _ch_leaf(a, bound ? np : length(a), st.context, st.device)
        end
        if work !== nothing
            _ch_leaf(work.offsets, only(st.g.n) + 1, st.context, st.device)
            _ch_leaf(work.receipt, 2, st.context, st.device)
        end
    end
    n = only(st.g.n)
    for a in (
        _ces_arrays(st.fields)...,
        _ces_arrays(st.candidate)...,
        st.raw,
        st.g.ik,
        st.fourier.input,
        st.fourier.accumulator,
    )
        _ch_leaf(a, n, st.context, st.device)
    end
    for plan in (st.fourier.forward, st.fourier.inverse)
        plan.ctx == st.context &&
            plan.input_size == st.g.n &&
            plan.output_size == st.g.n &&
            plan.region == (1,) &&
            _cuda_fft_handle_active(plan.handle) ||
            throw(ArgumentError("CUDA electrostatic FFT plan binding changed"))
    end
    _ch_leaf(st.status, 3, st.context, st.device)
    _ch_independent(_ces_owned(st))
    return nothing
end

function _ces_particle_values(st, species)
    for (s, ps) in enumerate(species)
        _ch_launch!(
            st,
            "electrostatic population $s",
            _ch_particle_values!,
            length(ps.weight),
            ps.x[1],
            ps.v,
            ps.weight,
            only(st.g.L),
        )
    end
    return nothing
end

function _ces_phase(initialized, time, step, last, dt)
    initialized === true &&
        time isa Float64 &&
        step isa Int &&
        last isa Float64 &&
        isfinite(time) &&
        step >= 0 ||
        throw(ArgumentError("CUDA electrostatic requires an initialized synchronized phase"))
    isequal(last, iszero(step) ? 0.0 : dt) ||
        throw(ArgumentError("CUDA electrostatic clock and fixed timestep disagree"))
    # All resident fixed-step callers start at zero and add one represented
    # interval per step, even when the field solve uses internal subcycles.
    isequal(time, _CH._fixed_step_replayed_time(dt, step)) ||
        throw(ArgumentError("CUDA resident time differs from its fixed step history"))
    return nothing
end

function _ces_boundary(st, species)
    _ces_storage(st, species)
    _ces_phase(st.initialized, st.time, st.step, st.last_dt, st.dt)
    _ces_bath_phase(st, st.bath, st.step)
    _ces_bound_bath(st)
    cfg = _ces_coulomb(st.configuration)
    _ces_validate_coulomb(cfg, st.coulomb, st.step, species, only(st.g.n))
    # Before any birth the inventory cannot identify a changed ID origin.
    if st.pair_supply !== nothing
        st.pair_supply.initial_max_id == st.pair_origin ||
            throw(ArgumentError("CUDA source ID origin differs from the loaded prefix"))
    end
    if st.photo_stock === nothing
        _ces_pair_phase(
            _ces_pair_supply(st.configuration),
            st.pair_supply,
            st.time,
            st.step,
            st.dt,
            st.counts,
        )
    else
        _ces_photo_phase(
            _ces_photo_config(st.configuration),
            st.pair_supply,
            st.time,
            st.step,
            st.dt,
            st.counts,
        )
    end
    if st.pair_supply === nothing
        _ces_particle_values(st, species)
    else
        _ces_pair_inventory(st, species, st.pair_supply, st.pair_prefix)
    end
    _ces_coulomb_admit_weights(st, species, st.motion)
    _ch_launch!(
        st,
        "electrostatic fields",
        _ch_vector_values!,
        only(st.g.n),
        _ces_arrays(st.fields),
    )
    return nothing
end

function _ces_solve!(st, field, positions, species)
    g = st.g
    n, L, dx = only(g.n), only(g.L), only(g.dx)
    deposit_label = st.shape isa _CH.CIC ? "electrostatic CIC deposit" : "electrostatic TSC deposit"
    source = st.pair_supply
    paired = source !== nothing && source.born > 0
    if paired
        # Only a previously inserted pair needs access to both rows.
        positions = Tuple(positions)
    end
    fill!(field.rho, st.background)
    for (s, (x, ps)) in enumerate(zip(positions, species))
        _ch_zero(ps.q) && continue
        fill!(st.raw, 0.0)
        if paired
            other = 3 - s
            _ch_launch!(
                st,
                "electrostatic pair inventory deposit",
                _ces_deposit_pair_inventory!,
                length(x),
                st.raw,
                x,
                positions[other],
                ps.weight,
                source.initial_counts[s],
                source.initial_counts[other],
                L,
                dx,
                n,
                st.shape,
            )
        else
            _ch_launch!(
                st,
                deposit_label,
                _ces_deposit!,
                length(x),
                st.raw,
                x,
                ps.weight,
                L,
                dx,
                n,
                st.shape,
            )
        end
        _ch_launch!(
            st,
            "electrostatic charge assembly",
            _ces_accumulate!,
            n,
            field.rho,
            st.raw,
            ps.q,
            dx,
        )
    end
    return _ces_poisson!(st, field.Ex, field.rho)
end

# A large null mode can leak through forward FFT roundoff before the
# multiplier zeros it. Measure the within-class variation in the same
# reduction as the input magnitude. Center only when the variation is
# below half precision relative to the raw source. The ordinary solve
# and its replay keep the original input bits.
function _ces_fft_source!(st, scratch, charge)
    T = eltype(charge)
    rows = Base.Broadcast.broadcasted(_ces_extent, charge, CartesianIndices(charge), Ref(charge))
    peak, spread = mapreduce(
        identity,
        _ces_extent_merge,
        Base.Broadcast.instantiate(rows);
        init = (zero(T), zero(T)),
    )
    if !isfinite(peak)
        _ch_status!(st.status, st.stream, "electrostatic scatter")
        throw(ArgumentError("CUDA electrostatic charge must be finite"))
    end
    n = length(charge)
    if !iszero(peak) && spread <= sqrt(eps(T)) * peak
        # For |ref| > 2 spread the subtraction is exact by Sterbenz.
        # Every other class is already bounded by 3 spread. The first
        # electric component is available until the inverse transform.
        _ch_enqueue!(st, "electrostatic projection", _ces_center!, n, scratch, charge, 2spread)
        charge = scratch
        peak = 4spread
    end
    safe = _CH.SpectralOperators._fft_safe_magnitude(T, n, st.g.gain)
    return charge, _CH.SpectralOperators._fft_input_scale(peak, safe)
end

function _ces_poisson!(st, electric, charge)
    source, scale = _ces_fft_source!(st, electric, charge)
    _ch_forward!(st, source, scale)
    _ch_launch!(
        st,
        "electrostatic Poisson multiplier",
        _ces_poisson_mode!,
        only(st.g.n),
        st.fourier.accumulator,
        st.fourier.input,
        st.g.ik,
    )
    _ch_inverse_store!(st, electric, scale)
    return nothing
end

function _ces_commit!(st, prepared)
    # Every replacement is typed and prepared. Device and caller-scope work
    # completes before these host stores publish the new boundary.
    for (ps, leaves) in zip(st.species, prepared.binding)
        ps.x = (leaves[1],)
        ps.v = (leaves[2], leaves[3], leaves[4])
        ps.weight, ps.id, ps.tag = leaves[5], leaves[6], leaves[7]
    end
    st.fields, st.candidate = prepared.fields, st.fields
    st.motion, st.counts, st.binding = prepared.motion, prepared.counts, prepared.binding
    st.time, st.step, st.last_dt = prepared.time, prepared.step, prepared.last_dt
    st.bath = prepared.bath
    st.bath_binding = prepared.bath
    st.coulomb = prepared.coulomb
    st.pair_supply = prepared.pair_supply
    st.pair_prefix = prepared.pair_prefix
    st.photo_stock = prepared.photo_stock
    st.pair_supply === nothing || (st.pair_origin = st.pair_supply.initial_max_id)
    st.initialized = true
    return st
end

function _CH.init!(st::_ResidentCUDAElectrostatic, species::AbstractVector = st.species)
    _ces_acquire(st)
    try
        prepared = _ces_scope(st) do
            _ces_storage(st, species; bound = false)
            st.pair_supply === nothing || throw(
                ArgumentError("CUDA electrostatic neutral source already has an accepted phase"),
            )
            _ces_particle_values(st, species)
            _ces_bound_bath(st)
            bath = _ces_bath_reinitialize(st)
            coulomb = _ces_coulomb_reinitialize(st)
            counts = Int[length(ps.weight) for ps in species]
            pair_supply, pair_prefix = _ces_pair_seed(st, species, counts)
            photo_stock = _ces_photo_new_stock(st, _ces_photo_config(st.configuration))
            motion = _ces_allocate_motion(st.configuration, counts)
            arrays = Any[_ces_owned(st)..., (a for w in motion for a in _ces_arrays(w))...]
            if pair_prefix !== nothing
                for leaves in pair_prefix
                    append!(arrays, leaves)
                end
            end
            if photo_stock !== nothing
                push!(arrays, photo_stock.lifetimes, photo_stock.counts)
            end
            _ch_independent(arrays)
            _ces_coulomb_seed!(st, species, motion)
            _ces_solve!(st, st.candidate, (ps.x[1] for ps in species), species)
            binding = [_ch_binding(ps) for ps in species]
            CUDA.synchronize(st.stream)
            (;
                fields = st.candidate,
                motion,
                counts,
                binding,
                time = 0.0,
                step = 0,
                last_dt = 0.0,
                bath,
                coulomb,
                pair_supply,
                pair_prefix,
                photo_stock,
            )
        end
        return _ces_commit!(st, prepared)
    finally
        _ces_release(st)
    end
end

_CH.init!(st::_ResidentCUDAElectrostatic, ps::_CHParticle) = _CH.init!(st, _CHParticle[ps])

function _CH.step!(
    st::_ResidentCUDAElectrostatic,
    species::AbstractVector = st.species;
    dt::Real = st.dt,
)
    _ces_acquire(st)
    try
        h = _ch_duration(dt, st.dt)
        prepared = _ces_scope(st) do
            _ces_boundary(st, species)
            _ch_zero(h) && return nothing
            time, step = _CH._validated_step_clock(st.time, st.step, h)
            pair_supply =
                st.photo_stock === nothing ? _ces_pair_proposal(st, time) :
                _ces_photo_proposal(st, time)
            bath_step =
                st.bath === nothing ? nothing :
                _CH._counter_cell_word("CUDA electrostatic bath step", step, 1)
            coulomb_step =
                st.coulomb === nothing ? nothing :
                _CH._counter_cell_word("CUDA electrostatic Coulomb step", step, 1)
            L, dx, n = only(st.g.L), only(st.g.dx), only(st.g.n)
            for (s, ps) in enumerate(species)
                w = st.motion[s]
                _ch_launch!(
                    st,
                    "electrostatic half kick/drift",
                    _ces_kick_drift!,
                    length(ps.weight),
                    w.x,
                    w.vx,
                    ps.x[1],
                    ps.v[1],
                    st.fields.Ex,
                    st.kicks[s],
                    h,
                    L,
                    dx,
                    n,
                    st.shape,
                )
            end
            _ces_solve!(st, st.candidate, (w.x for w in st.motion), species)
            for (s, w) in enumerate(st.motion)
                _ch_launch!(
                    st,
                    "electrostatic final half kick",
                    _ces_finish_kick!,
                    length(w.x),
                    w.vx,
                    w.x,
                    st.candidate.Ex,
                    st.kicks[s],
                    L,
                    dx,
                    n,
                    st.shape,
                )
            end
            bath = _ces_apply_bath!(st, species, bath_step)
            coulomb = _ces_apply_coulomb!(st, species, coulomb_step)
            binding, motion, counts =
                if pair_supply === nothing || iszero(pair_supply.last_born)
                    leaves, recycled = similar(st.binding), similar(st.motion)
                    for (s, ps) in enumerate(species)
                        leaves[s], recycled[s] = _ces_motion_publication(ps, st.motion[s])
                    end
                    leaves, recycled, st.counts
                else
                    _ces_pair_grow!(st, species, pair_supply)
                end
            CUDA.synchronize(st.stream)
            (;
                fields = st.candidate,
                motion,
                counts,
                binding,
                time,
                step,
                last_dt = h,
                bath,
                coulomb,
                pair_supply,
                pair_prefix = st.pair_prefix,
                photo_stock = st.photo_stock,
            )
        end
        prepared === nothing && return st
        return _ces_commit!(st, prepared)
    finally
        _ces_release(st)
    end
end

_CH.step!(st::_ResidentCUDAElectrostatic, dt::Real) = _CH.step!(st; dt)
_CH.step!(st::_ResidentCUDAElectrostatic, species::AbstractVector, dt::Real) =
    _CH.step!(st, species; dt)
_CH.step!(st::_ResidentCUDAElectrostatic, ps::_CHParticle; dt::Real = st.dt) =
    _CH.step!(st, _CHParticle[ps]; dt)
_CH.step!(st::_ResidentCUDAElectrostatic, ps::_CHParticle, dt::Real) = _CH.step!(st, ps; dt)
