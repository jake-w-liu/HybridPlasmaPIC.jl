const _MHY_CONTEXT = "Metal hybrid"
const _MHYModel = Union{
    _MES.HybridModel{_MES.IsothermalElectrons{Float32}},
    _MES.HybridModel{_MES.PolytropicElectrons{Float32}},
}
const _MHY_QUADRATIC_PRESSURE_POLICY = :quadratic_scaled_ratio_residual_native_v1
# The friction of the electrons acts on the ions with the opposite sign. Several species share it
# by the squares of their charges, as in the serial model.
const _MHY_RESISTIVE_POLICY = :ion_recoil_v1
const _MHY_FRICTION_POLICY = :species_friction_v1
const _MHYVector = NTuple{3,_MESF}
# With the notation of src/electrons/species_friction.jl, the friction of species s is
# η (parts[s] J + slips[s]) for each unit of charge, and Ohm's law has the field η (J + field).
const _MHYFriction = @NamedTuple{
    field::_MHYVector,
    total::_MESF, # P, the sum of the charge densities times the charges
    parts::Vector{_MESF},
    slips::Vector{_MHYVector},
}
const _MHYFields = @NamedTuple{
    n::_MESF,
    ui::_MHYVector,
    B::_MHYVector,
    E::_MHYVector,
    J::_MHYVector,
    pe::_MESF,
    gradp::_MESF,
    ninv::_MESF,
    friction::Union{Nothing,_MHYFriction},
}
const _MHYMotion = @NamedTuple{x::_MESF, v::_MHYVector, midpoint::_MESF, predictor::_MHYVector}

mutable struct _ResidentMetalHybrid{C,D,W,R} <: _MES.MetalHybridStepper
    const configuration::C
    const shape::Union{_MES.CIC,_MES.TSC}
    const device::D
    const species::Vector{_MESParticle}
    const owners::Tuple{Vararg{_MESParticle}}
    const fft::_MetalHybridFFT
    const work::W
    const tableau::R
    const variable_dt::Bool
    const minimum_dt::Float32
    const flag::_MESFlag
    const busy::Threads.Atomic{Bool}
    fields::_MHYFields
    candidate::_MHYFields
    motion::Vector{_MHYMotion}
    binding::Vector{_MESBinding}
    time::Float32
    step::Int
    last_dt::Float32
    time_before::Float32
    initialized::Bool
end

_mhy_vector(n) = ntuple(_ -> _mes_float(n), 3)
# Storage for the friction of `count` species. Zero species need none.
_mhy_friction(n, count) =
    iszero(count) ? nothing :
    _MHYFriction((
        _mhy_vector(n),
        _mes_float(n),
        _MESF[_mes_float(n) for _ = 1:count],
        _MHYVector[_mhy_vector(n) for _ = 1:count],
    ))
_mhy_friction_arrays(::Nothing) = ()
_mhy_friction_arrays(w) = (w.field..., w.parts..., Iterators.flatten(w.slips)...)
_mhy_friction_count(cfg) = length(cfg.species) > 1 && !iszero(cfg.eta) ? length(cfg.species) : 0

_mhy_fields(n, rubbing, B = _mhy_vector(n)) = _MHYFields((
    n = _mes_float(n),
    ui = _mhy_vector(n),
    B = B,
    E = _mhy_vector(n),
    J = _mhy_vector(n),
    pe = _mes_float(n),
    gradp = _mes_float(n),
    ninv = _mes_float(n),
    friction = _mhy_friction(n, rubbing),
))
_mhy_fields_arrays(f) = (f.n, f.ui..., f.B..., f.E..., f.J..., f.pe, f.gradp, f.ninv)
_mhy_frozen_moments(n, rubbing) = (
    n = _mes_float(n),
    ui = _mhy_vector(n),
    E = _mhy_vector(n),
    J = _mhy_vector(n),
    pe = _mes_float(n),
    gradp = _mes_float(n),
    ninv = _mes_float(n),
    friction = _mhy_friction(n, rubbing),
)
_mhy_motion(n) =
    (x = _mes_float(n), v = _mhy_vector(n), midpoint = _mes_float(n), predictor = _mhy_vector(n))
_mhy_motion_arrays(w) = (w.x, w.v..., w.midpoint, w.predictor...)

function _mhy_owned_grid(st)
    w, fft = st.work, st.fft
    f = w.frozen
    frictions = filter(!isnothing, (st.fields.friction, st.candidate.friction, f.friction))
    return (
        _mhy_fields_arrays(st.fields)...,
        _mhy_fields_arrays(st.candidate)...,
        f.n,
        f.ui...,
        f.E...,
        f.J...,
        f.pe,
        f.gradp,
        f.ninv,
        Iterators.flatten(map(_mhy_friction_arrays, frictions))...,
        map(friction -> friction.total, frictions)...,
        w.raw...,
        w.trial...,
        Iterators.flatten(w.rates)...,
        w.lapJ...,
        fft.modes,
        fft.full,
        fft.forward...,
        fft.inverse...,
    )
end

function _mhy_storage(st, species; bound = true)
    dev, cfg = st.device, st.configuration
    cfg.coupling === _mhy_shape_tag(st.shape) ||
        throw(ArgumentError("$_MHY_CONTEXT fixed coupling differs"))
    Metal.device() == dev ||
        throw(ArgumentError("$_MHY_CONTEXT operation requires its bound task device"))
    _MES._boris_accuracy_mode() ||
        throw(ArgumentError("$_MHY_CONTEXT requires nearest host rounding and gradual underflow"))
    axes(species, 1) == Base.OneTo(length(st.species)) == Base.OneTo(length(cfg.species)) ||
        throw(ArgumentError("$_MHY_CONTEXT requires the original ordered populations"))

    n = only(cfg.n)
    count = _mhy_friction_count(cfg)
    for f in (st.fields, st.candidate, st.work.frozen)
        w = f.friction
        (
            iszero(count) ? w === nothing :
            w !== nothing && length(w.parts) == length(w.slips) == count
        ) || throw(ArgumentError("$_MHY_CONTEXT friction storage differs from its species"))
    end
    grid = _mhy_owned_grid(st)
    foreach(a -> _mes_storage_leaf(a, n, dev; owner = _MHY_CONTEXT), grid)
    fft = st.fft
    _mes_storage_leaf(fft.reverse, n, dev; owner = _MHY_CONTEXT)
    foreach(a -> _mes_storage_leaf(a, n ÷ 2, dev; owner = _MHY_CONTEXT), (fft.cosine, fft.sine))
    _mes_storage_leaf(st.flag, 1, dev; owner = _MHY_CONTEXT)
    arrays = Any[grid..., fft.reverse, fft.cosine, fft.sine, st.flag]
    length(st.motion) == length(st.binding) == length(species) ||
        throw(ArgumentError("$_MHY_CONTEXT particle workspace inventory differs"))
    for (i, ps) in enumerate(species)
        ps === st.species[i] && ps === st.owners[i] && isequal((ps.q, ps.m), cfg.species[i]) ||
            throw(
                ArgumentError("$_MHY_CONTEXT population object, order or original factors changed"),
            )
        count = length(ps.weight)
        count <= _MES_PARTICLE_LIMIT ||
            throw(ArgumentError("$_MHY_CONTEXT particle count exceeds its index range"))
        leaves = _mes_binding(ps)
        if bound
            all(j -> leaves[j] === st.binding[i][j], eachindex(leaves)) ||
                throw(ArgumentError("$_MHY_CONTEXT particle binding changed; call init!"))
        end
        motion = _mhy_motion_arrays(st.motion[i])
        foreach(a -> _mes_storage_leaf(a, count, dev; owner = _MHY_CONTEXT), leaves)
        foreach(
            a -> _mes_storage_leaf(a, bound ? count : length(a), dev; owner = _MHY_CONTEXT),
            motion,
        )
        append!(arrays, (leaves..., motion...))
    end
    _mes_independent(arrays; owner = _MHY_CONTEXT)
    return nothing
end

function _mhy_operation(f, st, species; bound = true)
    _mes_acquire(st; owner = _MHY_CONTEXT)
    try
        _mhy_storage(st, species; bound)
        return _mes_batch(f)
    finally
        _mes_release(st)
    end
end

function _mhy_fixed_history(cfg, time, step)
    time isa Float32 && _mes_supported(time) && step isa Int && step >= 0 ||
        throw(ArgumentError("$_MHY_CONTEXT clock or carried phase differs"))
    last = iszero(step) ? 0.0f0 : cfg.dt
    before = iszero(step) ? 0.0f0 : _MES._fixed_step_replayed_time(cfg.dt, step - 1)
    expected = before + last
    (iszero(step) || expected > before) && isequal(time, expected) ||
        throw(ArgumentError("$_MHY_CONTEXT clock differs from its fixed step history"))
    return last, before
end

function _mhy_check_history(st, history)
    isequal((st.last_dt, st.time_before), history) ||
        throw(ArgumentError("$_MHY_CONTEXT carried interval differs from its fixed step history"))
    return nothing
end

function _mhy_half_interval(h)
    half = h / 2.0f0
    _mes_supported(half) && half > 0.0f0 ||
        throw(ArgumentError("$_MHY_CONTEXT half interval must be positive normal Float32"))
    return half
end

function _mhy_interval_coefficients(cfg, h)
    isequal(h, cfg.dt) && return nothing
    _mhy_tableau(h, cfg.NB)
    _mhy_half_kicks(cfg.species, h)
    return nothing
end

# A positive normal half kick requires q*h/(2m) >= tiny - ulp/2.
# For the RK4 coefficient, the smallest represented magnetic interval
# whose sixth rounds to a normal is 6*tiny. Its predecessor is four
# ulps below it. Both halfway cases round to the even endpoint.
function _mhy_minimum_interval(cfg)
    Q = _MES._exact_rational
    tiny = Q(floatmin(Float32))
    ulp = Q(nextfloat(0.0f0))
    lower = cfg.NB * (6tiny - 2ulp)
    for (q, m) in cfg.species
        lower = max(lower, (2tiny - ulp) * Q(m) / Q(q))
    end
    h = _MES._from_exact(Float32, lower)
    return Q(h) < lower ? nextfloat(h) : h
end

function _mhy_opening_bound(minimum_dt, steps)
    # The first 2^22 minimum additions must advance. Even at that
    # count the accumulated clock is below 2^23 times the interval,
    # by the usual gamma bound for repeated Float32 addition.
    count = min(steps, 1 << 22)
    lower = _MES._fixed_step_replayed_time(minimum_dt, count)
    return nextfloat(lower, steps - count)
end

function _mhy_variable_phase(st, time, step, last, before)
    cfg = st.configuration
    time isa Float32 &&
        before isa Float32 &&
        last isa Float32 &&
        step isa Int &&
        step >= 0 &&
        _mes_supported(time) &&
        _mes_supported(before) ||
        throw(ArgumentError("$_MHY_CONTEXT variable clock or carried phase differs"))
    if iszero(step)
        all(x -> isequal(x, 0.0f0), (time, last, before)) ||
            throw(ArgumentError("$_MHY_CONTEXT unstepped interval phase must start at zero"))
    else
        _mhy_half_interval(last)
        # Check the stored opening itself. A large last interval can round
        # away the difference between a possible opening and a smaller one.
        lower =
            step <= 2 ? _MES._resolved_clock_lower_bound(Float32, step - 1) :
            _mhy_opening_bound(st.minimum_dt, step - 1)
        (step == 1 ? isequal(before, 0.0f0) : before >= lower) &&
            time > before &&
            isequal(time, before + last) ||
            throw(ArgumentError("$_MHY_CONTEXT clock does not replay its last interval"))
        _mhy_interval_coefficients(cfg, last)
        # After two steps the opening is the complete first interval.
        step == 2 && _mhy_interval_coefficients(cfg, before)
    end
    return nothing
end

function _mhy_tableau(h, nb)
    magnetic_dt = _MES._from_exact(Float32, _MES._exact_rational(h) / nb)
    tableau = map(divisor -> _MES._RK4Affine(magnetic_dt, divisor), (2, 1, 6))
    all(op -> _mes_supported(op.coefficient) && op.coefficient > 0.0f0, tableau) ||
        throw(ArgumentError("$_MHY_CONTEXT RK4 coefficient is outside its native range"))
    return tableau
end

function _mhy_half_kicks(factors, h)
    return map(factors) do (q, m)
        q > 0 || throw(ArgumentError("$_MHY_CONTEXT requires positive ion charges"))
        coefficient = _mes_half_kick(q, m, h)
        isfinite(2.0f0 * coefficient) ||
            throw(ArgumentError("$_MHY_CONTEXT Boris coefficient exceeds native range"))
        return coefficient
    end
end

_mhy_shape_tag(::_MES.CIC) = :nodal_cic
_mhy_shape_tag(::_MES.TSC) = :nodal_tsc

# Ohmic and hyper-resistive coefficients are exact Float64 model values. The
# native solver admits only a nonnegative zero or a normal Float32 that keeps a
# nonzero coefficient nonzero. Signed zero is normalized to +0 so a zero
# coefficient reproduces the former constant-zero operand bit for bit.
function _mhy_coefficient(name, value)
    represented = Float32(value)
    isfinite(value) &&
        _MES._stored_nonnegative(value) &&
        _mes_supported(represented) &&
        (_MES._particle_stored_zero(value) || !_mes_zero(represented)) ||
        throw(ArgumentError("$_MHY_CONTEXT $name must be zero or a nonnegative normal Float32"))
    return _mes_zero(represented) ? 0.0f0 : represented
end

function _mhy_closure_configuration(closure::_MES.IsothermalElectrons{Float32})
    Te = closure.Te
    _mes_supported(Te) && Te >= 0 ||
        throw(ArgumentError("$_MHY_CONTEXT requires nonnegative zero or normal Te"))
    return (; Te)
end

function _mhy_closure_configuration(closure::_MES.PolytropicElectrons{Float32})
    isequal(closure.γ, 2.0f0) ||
        throw(ArgumentError("$_MHY_CONTEXT polytropic electrons require represented gamma = 2"))
    _mes_supported(closure.pe0) && closure.pe0 >= 0.0f0 ||
        throw(ArgumentError("$_MHY_CONTEXT pe0 must be zero or positive normal Float32"))
    _mes_supported(closure.n0) && closure.n0 > 0.0f0 ||
        throw(ArgumentError("$_MHY_CONTEXT reference density n0 must be positive normal Float32"))
    return (
        pressure = (
            policy = _MHY_QUADRATIC_PRESSURE_POLICY,
            pe0 = closure.pe0,
            n0 = closure.n0,
            gamma = closure.γ,
        ),
    )
end

function _mhy_configuration(n, L, model, owners, dt, NB, shape = _MES.CIC())
    h = _mvm_parameter("hybrid dt", dt)
    NB > 0 && NB <= typemax(Int) || throw(ArgumentError("$_MHY_CONTEXT NB must be a positive Int"))
    nb = Int(NB)
    _MES._particle_stored_zero(model.de2) ||
        throw(ArgumentError("$_MHY_CONTEXT requires de2=0 (no electron inertia)"))
    eta = _mhy_coefficient("η", model.η)
    etaH = _mhy_coefficient("ηH", model.ηH)
    closure = _mhy_closure_configuration(model.closure)
    floor = _mvm_parameter("hybrid density floor", model.nfloor)
    floor < model.nfloor && (floor = nextfloat(floor))
    isfinite(floor) || throw(ArgumentError("$_MHY_CONTEXT density floor exceeds Float32 range"))
    _mhy_half_interval(h)
    tableau = _mhy_tableau(h, nb)
    grid = _MES.SpectralOperators._fourier_metadata((n,), (L,))
    modes = imag.(only(grid.ik))
    dx = only(grid.dx)
    # The Laplacian symbol -k² uses the full table, Nyquist included.
    full = only(grid.kfull)
    _mes_supported(dx) && dx > 0 && all(_mes_supported, modes) && all(_mes_supported, full) ||
        throw(ArgumentError("$_MHY_CONTEXT spectral grid exceeds its native range"))
    # Every admitted grid (n >= 2) has a nonzero Nyquist entry, so the squared
    # largest wavenumber must be a normal Float32: overflow, a subnormal and an
    # underflow to zero are all rejected.
    if !iszero(etaH)
        k2 = maximum(abs, full)^2
        _mes_supported(k2) && !_mes_zero(k2) || throw(
            ArgumentError(
                "$_MHY_CONTEXT hyper-resistive squared wavenumber is not a normal Float32",
            ),
        )
    end
    factors = Tuple((ps.q, ps.m) for ps in owners)
    half_kick = _mhy_half_kicks(factors, h)
    cfg = (;
        n = (n,),
        L = (L,),
        dx = (dx,),
        dt = h,
        NB = nb,
        closure...,
        eta = eta,
        etaH = etaH,
        nfloor = floor,
        original_nfloor = model.nfloor,
        species = factors,
        half_kick = half_kick,
        spectral = :radix2_collocated_odd_symbol,
        coupling = _mhy_shape_tag(shape),
        motion = :leapfrog_boris_frozen_midpoint_and_carried_euler,
    )
    if !iszero(_mhy_friction_count(cfg))
        all(r -> _mes_supported(r) && r > 0, _mhy_charge_ratios(cfg)) ||
            throw(ArgumentError("$_MHY_CONTEXT ratio of ion charges is not a normal Float32"))
        cfg = merge(cfg, (; resistive_policy = _MHY_FRICTION_POLICY))
    elseif !(iszero(eta) && iszero(etaH))
        cfg = merge(cfg, (; resistive_policy = _MHY_RESISTIVE_POLICY))
    end
    return cfg, tableau, modes, full
end

function _mhy_charge_ratios(cfg)
    largest = maximum(first, cfg.species)
    return map(((q, _),) -> q / largest, cfg.species)
end

function _mhy_seed(B, n, dev)
    if B isa NTuple{3,Vector{Float32}}
        _mes_host_physical(B, n; owner = _MHY_CONTEXT)
        return map(_mes_upload, B)
    end
    fields = _mhy_vector(n)
    if B === nothing
        foreach(a -> fill!(a, 0.0f0), fields)
    elseif B isa _MHYVector
        foreach(a -> _mes_storage_leaf(a, n, dev; owner = _MHY_CONTEXT), B)
        foreach(copyto!, fields, B)
    else
        throw(
            ArgumentError(
                "$_MHY_CONTEXT B requires three ordinary CPU or private Metal Float32 vectors",
            ),
        )
    end
    return fields
end

function _MES.metal_hybrid_stepper(n::Tuple, L::Tuple, model::_MES.HybridModel, species; kwargs...)
    throw(
        ArgumentError(
            "$_MHY_CONTEXT requires a Float32 D1 grid, isothermal or quadratic Float32 electrons and private Metal particles",
        ),
    )
end

function _MES.metal_hybrid_stepper(
    n::Tuple{Integer},
    L::Tuple{Float32},
    model::_MHYModel,
    species::AbstractVector;
    dt::Real,
    NB::Integer = 1,
    shape = _MES.CIC(),
    B = nothing,
    variable_dt::Bool = false,
)
    shape isa Union{_MES.CIC,_MES.TSC} || throw(ArgumentError("$_MHY_CONTEXT requires CIC or TSC"))
    cells, length_x = only(n), only(L)
    2 <= cells <= _MES_GRID_LIMIT && ispow2(cells) ||
        throw(ArgumentError("$_MHY_CONTEXT requires a power-of-two grid in its Metal index range"))
    _mes_supported(length_x) && length_x > 0 ||
        throw(ArgumentError("$_MHY_CONTEXT domain length must be positive normal Float32"))
    !isempty(species) &&
        axes(species, 1) == Base.OneTo(length(species)) &&
        all(ps -> ps isa _MESParticle, species) || throw(
        ArgumentError(
            "$_MHY_CONTEXT requires a nonempty ordered vector of ordinary private D1 populations",
        ),
    )
    _MES._boris_accuracy_mode() ||
        throw(ArgumentError("$_MHY_CONTEXT requires nearest host rounding and gradual underflow"))
    _metal_functional() || throw(ArgumentError("$_MHY_CONTEXT requires a functional Metal device"))
    dev, count = Metal.device(), Int(cells)
    owners = _MESParticle[ps for ps in species]
    for ps in owners
        particles = length(ps.weight)
        particles <= _MES_PARTICLE_LIMIT ||
            throw(ArgumentError("$_MHY_CONTEXT particle count exceeds its index range"))
        foreach(a -> _mes_storage_leaf(a, particles, dev; owner = _MHY_CONTEXT), _mes_binding(ps))
    end
    cfg, tableau, modes, full = _mhy_configuration(count, length_x, model, owners, dt, NB, shape)
    return _mes_batch() do
        rubbing = _mhy_friction_count(cfg)
        fields = _mhy_fields(count, rubbing, _mhy_seed(B, count, dev))
        fft = _mhy_fft(count, modes, full)
        work = (
            frozen = _mhy_frozen_moments(count, rubbing),
            raw = ntuple(_ -> _mes_float(count), 4),
            trial = _mhy_vector(count),
            rates = ntuple(_ -> _mhy_vector(count), 4),
            lapJ = _mhy_vector(count),
        )
        motion = _MHYMotion[_mhy_motion(length(ps.weight)) for ps in owners]
        st = _ResidentMetalHybrid(
            cfg,
            shape,
            dev,
            owners,
            Tuple(owners),
            fft,
            work,
            tableau,
            variable_dt,
            variable_dt ? _mhy_minimum_interval(cfg) : cfg.dt,
            _MESFlag(UInt32[0]),
            Threads.Atomic{Bool}(false),
            fields,
            _mhy_fields(count, rubbing),
            motion,
            map(_mes_binding, owners),
            0.0f0,
            0,
            0.0f0,
            0.0f0,
            false,
        )
        return _MES.init!(st)
    end
end

_MES.metal_hybrid_stepper(n::Tuple, L::Tuple, model::_MHYModel, ps::_MESParticle; kwargs...) =
    _MES.metal_hybrid_stepper(n, L, model, _MESParticle[ps]; kwargs...)

function _mhy_deposit_moments!(st, fields, positions, velocities, species)
    cfg = st.configuration
    n, dx = only(cfg.n), only(cfg.dx)
    raw, accumulated = st.work.raw, (fields.n, fields.ui...)
    foreach(a -> fill!(a, 0.0f0), accumulated)
    friction = fields.friction
    # The pressure and Ohm kernels overwrite these arrays after the
    # deposit. Keep all centering scratch off the accepted state.
    ref = (density = fields.ninv, weight = fields.gradp, flux = fields.J, shift = fields.E)
    if friction !== nothing
        fill!(friction.total, 0.0f0)
        foreach(a -> fill!(a, 0.0f0), _mhy_friction_arrays(friction))
    end
    ratios = _mhy_charge_ratios(cfg)
    for (s, (ps, x, v)) in enumerate(zip(species, positions, velocities))
        isempty(ps.weight) && continue
        foreach(a -> fill!(a, 0.0f0), raw)
        _mes_launch!(st, _mhy_deposit!, length(x), raw, x, v, ps.weight, dx, n, st.shape)
        _mes_launch!(st, _mhy_accumulate!, n, accumulated, raw, ps.q, dx)
        friction === nothing && continue
        (; total, parts, slips) = friction
        _mes_launch!(
            st,
            _mhy_species_moments!,
            n,
            parts[s],
            slips[s],
            total,
            raw,
            ps.q,
            ratios[s],
            dx,
            ref,
        )
    end
    current = friction === nothing ? nothing : Base.tail(raw)
    _mes_launch!(st, _mhy_normalize!, n, fields.n, fields.ui, cfg.nfloor, current)
    friction === nothing && return nothing
    (; field, total, parts, slips) = friction
    for (part, slip, ratio) in zip(parts, slips, ratios)
        _mes_launch!(
            st,
            _mhy_mix_friction!,
            n,
            part,
            slip,
            field,
            fields.n,
            fields.ui,
            total,
            ratio,
            ref,
            current,
        )
    end
    return nothing
end

function _mhy_prepare_pressure!(st, workspace, density)
    cfg = st.configuration
    _mes_launch!(
        st,
        _mhy_pressure!,
        only(cfg.n),
        workspace.pe,
        workspace.ninv,
        density,
        _mhy_pressure_law(cfg),
        cfg.nfloor,
    )
    _mhy_derivative!(st, workspace.gradp, nothing, workspace.pe, nothing, (1.0f0, 1.0f0))
    return nothing
end

# E = -u_i × B + (J × B)/n + η J - ηH ∇²J - ∇p_e/n with J = ∇×B. In D1,
# J_x = 0 and the even real symbol -k² maps one packed transform of
# J_y + i J_z to ∇²J_y + i ∇²J_z. A zero ηH passes no Laplacian operand. The friction of several
# species adds its field to the J of the Ohmic term.
function _mhy_ohm_fields!(st, workspace, B, ui)
    cfg = st.configuration
    _mhy_curl!(st, workspace.J, B, 1.0f0)
    lap = _mhy_current_laplacian!(st, workspace.J)
    _mes_launch!(
        st,
        _mhy_ohm!,
        only(cfg.n),
        workspace.E,
        ui,
        B,
        workspace.J,
        workspace.gradp,
        workspace.ninv,
        cfg.eta,
        cfg.etaH,
        lap,
        workspace.friction === nothing ? nothing : workspace.friction.field,
    )
    return nothing
end

function _mhy_current_laplacian!(st, J)
    iszero(st.configuration.etaH) && return nothing
    lap = st.work.lapJ
    fill!(lap[1], 0.0f0)
    _mhy_laplacian!(st, lap[2], lap[3], J[2], J[3])
    return lap
end

# The electric field that pushes the species s. The recoil of the friction on the electrons is
# removed from it, as in the serial model. The trial field of the magnetic steps holds it. `lap`
# is the Laplacian of the current, taken again because a refused step can have overwritten it.
function _mhy_ion_electric!(st, fields, lap, s)
    cfg, friction, out = st.configuration, fields.friction, st.work.trial
    iszero(cfg.eta) && iszero(cfg.etaH) && return fields.E
    # Without friction between species the first field serves all of them.
    s > 1 && friction === nothing && return out
    _mes_launch!(
        st,
        _mhy_remove_resistance!,
        only(cfg.n),
        out,
        fields.E,
        fields.J,
        cfg.eta,
        cfg.etaH,
        lap,
        friction === nothing ? nothing : friction.parts[s],
        friction === nothing ? nothing : friction.slips[s],
    )
    return out
end

function _mhy_field_rhs!(st, out, B)
    frozen = st.work.frozen
    _mhy_ohm_fields!(st, frozen, B, frozen.ui)
    _mhy_curl!(st, out, frozen.E, -1.0f0)
    return nothing
end

function _mhy_advance_B!(st, B, tableau)
    cfg, w = st.configuration, st.work
    n = only(cfg.n)
    half, whole, finish = tableau
    k1, k2, k3, k4 = w.rates
    for _ = 1:cfg.NB
        _mhy_field_rhs!(st, k1, B)
        _mes_launch!(st, _mhy_affine!, n, w.trial, B, (k1,), half)
        _mhy_field_rhs!(st, k2, w.trial)
        _mes_launch!(st, _mhy_affine!, n, w.trial, B, (k2,), half)
        _mhy_field_rhs!(st, k3, w.trial)
        _mes_launch!(st, _mhy_affine!, n, w.trial, B, (k3,), whole)
        _mhy_field_rhs!(st, k4, w.trial)
        _mes_launch!(st, _mhy_affine!, n, B, B, w.rates, finish)
    end
    return nothing
end

function _mhy_validate_fields!(st, fields)
    cfg = st.configuration
    _mes_launch!(st, _mes_validate_fields!, only(cfg.n), _mhy_fields_arrays(fields))
    _mes_launch!(st, _mhy_axial_and_density!, only(cfg.n), fields.B[1], fields.n, cfg.nfloor)
    friction = fields.friction
    friction === nothing && return nothing
    _mes_launch!(st, _mes_validate_fields!, only(cfg.n), friction.field)
    for (part, slip) in zip(friction.parts, friction.slips)
        _mes_launch!(st, _mes_validate_fields!, only(cfg.n), (part, slip...))
    end
    return nothing
end

function _mhy_publish!(st, fields, binding, motion, time, step, last_dt, time_before)
    for (ps, leaves) in zip(st.owners, binding)
        ps.x = (leaves[1],)
        ps.v = (leaves[2], leaves[3], leaves[4])
        ps.weight, ps.id, ps.tag = leaves[5], leaves[6], leaves[7]
    end
    st.fields, st.candidate = fields, st.fields
    st.binding, st.motion = binding, motion
    st.last_dt, st.time_before = last_dt, time_before
    st.time, st.step, st.initialized = time, step, true
    return st
end

function _MES.init!(st::_ResidentMetalHybrid, species::AbstractVector = st.species)
    return _mhy_operation(st, species; bound = false) do
        cfg, next = st.configuration, st.candidate
        motion = _MHYMotion[
            length(ps.weight) == length(w.x) ? w : _mhy_motion(length(ps.weight)) for
            (ps, w) in zip(species, st.motion)
        ]
        binding = map(_mes_binding, st.species)
        fill!(st.flag, UInt32(0))
        _mes_validate_particles(st, species)
        foreach(copyto!, next.B, st.fields.B)
        _mes_launch!(st, _mes_validate_fields!, only(cfg.n), next.B)
        _mes_launch!(st, _mhy_axial_and_density!, only(cfg.n), next.B[1], nothing, cfg.nfloor)
        _mhy_deposit_moments!(
            st,
            next,
            (only(ps.x) for ps in species),
            (ps.v for ps in species),
            species,
        )
        _mhy_prepare_pressure!(st, next, next.n)
        _mhy_ohm_fields!(st, next, next.B, next.ui)
        _mhy_validate_fields!(st, next)
        _mes_ready!(st, "initial phase"; owner = _MHY_CONTEXT)
        return _mhy_publish!(st, next, binding, motion, 0.0f0, 0, 0.0f0, 0.0f0)
    end
end

function _MES.step!(
    st::_ResidentMetalHybrid,
    species::AbstractVector = st.species;
    dt::Real = st.configuration.dt,
)
    return _mhy_operation(st, species) do
        cfg, next, current = st.configuration, st.candidate, st.fields
        st.initialized || throw(ArgumentError("$_MHY_CONTEXT must be initialized before stepping"))
        before = st.time
        if st.variable_dt
            _mhy_variable_phase(st, before, st.step, st.last_dt, st.time_before)
        else
            _mhy_check_history(st, _mhy_fixed_history(cfg, before, st.step))
        end
        h = _mes_duration(dt, st.variable_dt ? nothing : cfg.dt)
        trial = if _mes_zero(h)
            nothing
        else
            default_interval = isequal(h, cfg.dt)
            half = default_interval ? h / 2.0f0 : _mhy_half_interval(h)
            time, step = _MES._validated_step_clock(before, st.step, h)
            time > before || throw(ArgumentError("$_MHY_CONTEXT dt does not advance its clock"))
            # The priming kick uses the same factor as the first Boris kick.
            kick = (!st.variable_dt || iszero(st.step)) ? h : st.last_dt / 2.0f0 + half
            predictor = default_interval ? cfg.half_kick : _mhy_half_kicks(cfg.species, h)
            boris = if isequal(kick, h)
                predictor
            elseif isequal(kick, cfg.dt)
                cfg.half_kick
            else
                _mhy_half_kicks(cfg.species, kick)
            end
            tableau = default_interval ? st.tableau : _mhy_tableau(h, cfg.NB)
            (; time, step, predictor, boris, tableau)
        end
        n, dx, L = only(cfg.n), only(cfg.dx), only(cfg.L)
        fill!(st.flag, UInt32(0))
        _mes_validate_particles(st, species)
        _mhy_validate_fields!(st, current)
        if trial === nothing
            _mes_ready!(st, "completed boundary"; owner = _MHY_CONTEXT)
            return st
        end
        lap = _mhy_current_laplacian!(st, current.J)
        for (s, (ps, w)) in enumerate(zip(species, st.motion))
            electric = _mhy_ion_electric!(st, current, lap, s)
            _mes_launch!(
                st,
                _mhy_push!,
                length(ps.weight),
                w.x,
                w.v,
                w.midpoint,
                only(ps.x),
                ps.v,
                electric,
                current.B,
                trial.boris[s],
                h,
                L,
                dx,
                n,
                st.shape,
                Val(iszero(st.step)),
            )
        end
        frozen = st.work.frozen
        _mhy_deposit_moments!(
            st,
            frozen,
            (w.midpoint for w in st.motion),
            (w.v for w in st.motion),
            species,
        )
        _mhy_prepare_pressure!(st, frozen, frozen.n)
        foreach(copyto!, next.B, current.B)
        _mhy_advance_B!(st, next.B, trial.tableau)
        _mhy_deposit_moments!(st, next, (w.x for w in st.motion), (w.v for w in st.motion), species)
        _mhy_prepare_pressure!(st, next, next.n)
        _mhy_ohm_fields!(st, next, next.B, next.ui)
        lap = _mhy_current_laplacian!(st, next.J)
        for (s, w) in enumerate(st.motion)
            electric = _mhy_ion_electric!(st, next, lap, s)
            _mes_launch!(
                st,
                _mhy_predict!,
                length(w.x),
                w.predictor,
                w.v,
                w.x,
                electric,
                next.B,
                trial.predictor[s],
                dx,
                n,
                st.shape,
            )
        end
        _mhy_deposit_moments!(
            st,
            next,
            (w.x for w in st.motion),
            (w.predictor for w in st.motion),
            species,
        )
        _mhy_prepare_pressure!(st, next, next.n)
        _mhy_ohm_fields!(st, next, next.B, next.ui)
        _mhy_validate_fields!(st, next)
        binding = _MESBinding[
            (w.x, w.v..., ps.weight, ps.id, ps.tag) for (ps, w) in zip(species, st.motion)
        ]
        motion = _MHYMotion[
            (x = only(ps.x), v = ps.v, midpoint = w.midpoint, predictor = w.predictor) for
            (ps, w) in zip(species, st.motion)
        ]
        _mes_ready!(st, "complete hybrid candidate"; owner = _MHY_CONTEXT)
        return _mhy_publish!(st, next, binding, motion, trial.time, trial.step, h, before)
    end
end
