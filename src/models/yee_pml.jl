const _YEE_PML_LEDGER_FIELDS =
    (:initial_energy, :last_exchange, :total_exchange, :last_field_defect, :total_field_defect)

struct _YeePMLMemory{D,T}
    E::NTuple{3,NTuple{2,Union{Nothing,Array{T,D}}}}
    B::NTuple{3,NTuple{2,Union{Nothing,Array{T,D}}}}
end

struct _YeePMLCurrentWitness{T}
    opening::NTuple{3,Vector{T}}
    impulse::NTuple{3,Vector{T}}
end

struct _YeePMLCurrent{T}
    last_work::_YeeLayerQ
    total_work::_YeeLayerQ
    witness::Union{Nothing,_YeePMLCurrentWitness{T}}
end

_yp_empty_current(::Type{T}) where {T} =
    _YeePMLCurrent{T}(zero(_YeeLayerQ), zero(_YeeLayerQ), nothing)

_yp_current_arrays(::Nothing) = ()
_yp_current_arrays(current::_YeePMLCurrent) = _yp_current_arrays(current.witness)
_yp_current_arrays(witness::_YeePMLCurrentWitness) = (witness.opening..., witness.impulse...)
_yp_current_work(::Nothing) = (zero(_YeeLayerQ), zero(_YeeLayerQ))
_yp_current_work(current::_YeePMLCurrent) = (current.last_work, current.total_work)

# One staggered sample of an axis for one stage. `exact` multiplies the stored
# difference and memory in the field row, then in the memory row, and `words` holds
# the double-word images. With decay = delta*(lambda/kappa+alpha)/2 and
# drive = delta*lambda/kappa^2, the trapezoid of
# psi_dot = -(lambda/kappa+alpha)*psi - (lambda/kappa^2)*X with X frozen gives
# psi1 = ((1-decay)*psi0 - drive*X)/(1+decay) and the mean X/kappa + (psi0+psi1)/2.
struct _YeePMLEntry
    exact::NTuple{4,_YeeLayerQ}
    words::NTuple{4,_DoubleFloat64}
    stretch::_YeeLayerQ
    stretched::Bool
    # Products of the field sum with the differences, later scaled by `stretch`.
    exchange::_ExactProductSum
end

# The multipliers of one kind of stage. The configuration of a model fixes them, so they are built
# once. Samples outside every layer share one entry, whose difference multiplier also serves the
# vacuum rows. `idle` stands for a suppressed axis.
struct _YeePMLStage{D}
    delta::_YeeLayerQ
    vacuum::NTuple{D,NTuple{2,Vector{Bool}}}
    entries::NTuple{D,NTuple{2,Vector{_YeePMLEntry}}}
    idle::_YeePMLEntry
    words::NTuple{3,_DoubleFloat64}
end

"""
    YeePML(vacuum::MaxwellVacuum; dt, cells, peak_rate, profile=:quadratic,
           kappa_peak=nothing, alpha_peak=nothing, prescribed_current=false)

Serial Float32/64 directional ADE PML in D1–3 with the
complex-frequency-shifted stretch `kappa + lambda/(alpha + p)`. Each enabled
curl derivative retains its own causal memory at its E/B target staggering.
This is not the scalar-conductivity layer. `cells`, `peak_rate`, `kappa_peak`
and `alpha_peak` take one (lower,upper) pair per axis; periodic faces must be
disabled. `nothing` selects kappa=1 and alpha=0 on every face, the classical
stretch. Enabled faces need finite kappa>=1 and alpha>=0; disabled faces need
kappa exactly one and a stored-zero alpha. Kappa grades like the rate profile;
alpha is linear, maximal at the interior interface and zero at the outer wall.

Seed the unadvanced, exclusively borrowed vacuum and call `init!(pml)` to reset
all memories to zero, clock and budget. This declares zero prehistory, without
inferring prior radiation from seeded fields. Fixed positive converted steps
use original-duration midpoint B-half/E-full/B-half maps. Strict sub-CFL and
h*maximum_face(rate+alpha)/2<1 are admission policies, not a coupled PML
stability or finite-grid reflection theorem. Nearest rounding/gradual underflow
are required. D1 Ex/Bx have no derivative/memory and retain their original values.

Physical fields, memories, clock and signed exchange/defect budgets stage before
ordinary publication. Auxiliary exchange is not nonnegative heat. Conductivity
can change ordinary divergence in the artificial layer. In D1,
`prescribed_current=true` admits transverse time-integrated current through
`step_maxwell!(pml, dt, impulse)`. Signed current work is tracked separately.
Checkpoints retain each live memory and, for driven runs, the latest work witness.
Particle coupling, charge projection and material equations are outside this model.
One instance requires exclusive access; protected memory, custom setters,
resource exhaustion and concurrent external mutation are outside ordinary-copy
guarantees.
"""
mutable struct YeePML{D,T}
    const inner::MaxwellVacuum{D,T}
    const dt::T
    const cells::NTuple{D,Tuple{Int,Int}}
    const peak_rate::NTuple{D,Tuple{T,T}}
    const profile::Symbol
    const kappa_peak::NTuple{D,Tuple{T,T}}
    const alpha_peak::NTuple{D,Tuple{T,T}}
    const prescribed_current::Bool
    const _memory::_YeePMLMemory{D,T}
    const _candidate_memory::_YeePMLMemory{D,T}
    _axis_rate::NTuple{D,Tuple{Vector{_YeeLayerQ},Vector{_YeeLayerQ}}}
    _axis_kappa::NTuple{D,Tuple{Vector{_YeeLayerQ},Vector{_YeeLayerQ}}}
    _axis_alpha::NTuple{D,Tuple{Vector{_YeeLayerQ},Vector{_YeeLayerQ}}}
    const _stages::NTuple{2,_YeePMLStage{D}} # magnetic, then electric
    const busy::Threads.Atomic{Bool}
    phase::Symbol
    initialized::Bool
    ledger_step::Int
    initial_energy::_YeeLayerQ
    last_exchange::_YeeLayerQ
    total_exchange::_YeeLayerQ
    last_field_defect::_YeeLayerQ
    total_field_defect::_YeeLayerQ
    current::Union{Nothing,_YeePMLCurrent{T}}
end

function _yp_mode()
    _boris_accuracy_mode() ||
        throw(ArgumentError("YeePML requires nearest rounding and gradual underflow"))
    return nothing
end

# Validate one CFS (lower,upper) pair per axis after grid-T conversion. `nothing`
# is the classical stretch: kappa=1 and alpha=0 on every face.
function _yp_cfs_pairs(g::YeeGrid{D,T}, widths, values, kappa::Bool) where {D,T}
    name = kappa ? "kappa_peak" : "alpha_peak"
    if values === nothing
        neutral = kappa ? one(T) : zero(T)
        return ntuple(_ -> (neutral, neutral), D)
    end
    values isa Tuple && length(values) == D ||
        throw(ArgumentError("$name needs one (lower,upper) pair per axis"))
    return ntuple(D) do d
        pair = values[d]
        pair isa Tuple && length(pair) == 2 ||
            throw(ArgumentError("each $name must be a (lower,upper) pair"))
        all(x -> x isa Real, pair) || throw(ArgumentError("PML $name values must be real"))
        ntuple(2) do side
            active = widths[d][side] > 0
            if kappa
                v = _require_finite_real(name, pair[side], T)::T
                v >= one(T) ||
                    throw(ArgumentError("PML kappa_peak must be finite and at least one"))
                active ||
                    v == one(T) ||
                    throw(ArgumentError("disabled PML faces require kappa_peak exactly one"))
            else
                v = _require_finite_nonnegative_real(name, pair[side], T)::T
                active ||
                    _particle_stored_zero(v) ||
                    throw(ArgumentError("disabled PML faces require a zero alpha_peak"))
            end
            v
        end
    end
end

function _yp_config(g::YeeGrid{D,T}, dt, cells, rates, profile, kappa_peak, alpha_peak) where {D,T}
    h = _require_finite_positive_real("dt", dt, T)
    widths, peaks = _yee_profile_config(g, cells, rates, profile)
    kappas = _yp_cfs_pairs(g, widths, kappa_peak, true)
    alphas = _yp_cfs_pairs(g, widths, alpha_peak, false)
    # kappa>=1 and profile weights <=1 bound every midpoint decay by this face
    # maximum, so 1+decay stays in [1,2) and (1-decay)/(1+decay) in (0,1].
    face_bound(d, side) = _exact_rational(peaks[d][side]) + _exact_rational(alphas[d][side])
    bound = _exact_rational(h) * maximum(d -> max(face_bound(d, 1), face_bound(d, 2)), 1:D) / 2
    bound < 1 ||
        throw(ArgumentError("PML dt*maximum face (rate+alpha)/2 must be strictly below one"))
    return h, widths, peaks, kappas, alphas
end

# kappa = 1 + (kappa_peak-1)*eta^m with the rate profile's power m, and
# alpha = alpha_peak*(1-eta), for eta in (0,1]; kappa=1 and alpha=0 outside.
function _yp_cfs_entry(g, cells, kappa_peak, alpha_peak, profile, d, node, i)
    power = profile === :quadratic ? 2 : 3
    excess = _yee_layer_grading(g, cells, d, node, i) do side, eta
        (_exact_rational(kappa_peak[d][side]) - 1) * eta^power
    end
    alpha = _yee_layer_grading(g, cells, d, node, i) do side, eta
        _exact_rational(alpha_peak[d][side]) * (1 - eta)
    end
    return 1 + excess, alpha
end

# Exact (nodal, centered) kappa and alpha tables in the `_axis_rate` layout.
function _yp_axis_tables(g::YeeGrid{D}, cells, kappa_peak, alpha_peak, profile) where {D}
    sample(d, node, i, slot) =
        _yp_cfs_entry(g, cells, kappa_peak, alpha_peak, profile, d, node, i)[slot]
    function table(slot)
        return ntuple(D) do d
            nodes = g.n[d] + Int(!g.periodic[d])
            nodal = _YeeLayerQ[sample(d, true, i, slot) for i = 1:nodes]
            centered = _YeeLayerQ[sample(d, false, i, slot) for i = 1:g.n[d]]
            (nodal, centered)
        end
    end
    return table(1), table(2)
end

function _yp_cache_arrays(model::YeePML)
    tables = (model._axis_rate..., model._axis_kappa..., model._axis_alpha...)
    return Tuple(a for pair in tables for a in pair)
end

function _yp_make_memory(g::YeeGrid{D,T}, cells) where {D,T}
    families = map((true, false)) do electric
        ntuple(3) do c
            ntuple(2) do slot
                axis = mod1(c + slot, 3)
                axis <= D && any(>(0), cells[axis]) ? zeros(T, _yee_shape(g, electric, c)) : nothing
            end
        end
    end
    return _YeePMLMemory{D,T}(families[1], families[2])
end

_yp_arrays(memory::_YeePMLMemory) =
    Tuple(a for family in (memory.E, memory.B) for pair in family for a in pair if a !== nothing)

function _yp_memory_storage(memory::_YeePMLMemory{D,T}, g::YeeGrid{D,T}, cells) where {D,T}
    for (electric, family) in ((true, memory.E), (false, memory.B)), c = 1:3, slot = 1:2
        axis = mod1(c + slot, 3)
        a = family[c][slot]
        present = axis <= D && any(>(0), cells[axis])
        if present
            a isa Array{T,D} && size(a) == _yee_shape(g, electric, c) ||
                throw(DimensionMismatch("PML memory must match its target Yee component"))
        else
            a === nothing ||
                throw(ArgumentError("suppressed or disabled PML directions have no memory"))
        end
    end
    return nothing
end

function _yp_memory_values(memory, g, rates, step)
    for (electric, family) in ((true, memory.E), (false, memory.B)), c = 1:3, slot = 1:2
        a = family[c][slot]
        a === nothing && continue
        _yee_all_finite(a) || throw(ArgumentError("PML memories must be finite"))
        _yee_walls_zero(a, g, electric, c) ||
            throw(ArgumentError("PML memories must vanish on constrained PEC planes"))
        axis = mod1(c + slot, 3)
        table = rates[axis][_yee_node(electric, c, axis) ? 1 : 2]
        for I in CartesianIndices(a)
            if step == 0 || iszero(table[I[axis]])
                _particle_stored_zero(a[I]) || throw(
                    ArgumentError("PML memories must vanish at step zero and at zero-rate samples"),
                )
            end
        end
    end
    return nothing
end

function _yp_validate_config(model::YeePML{D}; cache::Bool = true) where {D}
    _yp_mode()
    model.prescribed_current &&
        D != 1 &&
        throw(ArgumentError("prescribed Yee PML currents support one spatial dimension"))
    inner = model.inner
    _require_finite_positive_real("c", inner.c, typeof(model.dt))
    isequal(maxwell_cfl(inner), _yee_cfl(inner.g, inner.c)) ||
        throw(ArgumentError("PML vacuum CFL cache must match its grid and speed"))
    _yp_config(
        inner.g,
        model.dt,
        model.cells,
        model.peak_rate,
        model.profile,
        model.kappa_peak,
        model.alpha_peak,
    )
    model.dt < maxwell_cfl(inner) || throw(ArgumentError("PML dt must be strictly sub-CFL"))
    if cache
        for d = 1:length(inner.g.n), slot = 1:2
            table = model._axis_rate[d][slot]
            kappas = model._axis_kappa[d][slot]
            alphas = model._axis_alpha[d][slot]
            expected_length = inner.g.n[d] + Int(slot == 1 && !inner.g.periodic[d])
            length(table) == length(kappas) == length(alphas) == expected_length ||
                throw(DimensionMismatch("PML axis cache has the wrong length"))
            for i in eachindex(table)
                expected = _yee_layer_axis_value(
                    inner.g,
                    model.cells,
                    model.peak_rate,
                    model.profile,
                    one(_YeeLayerQ),
                    d,
                    slot == 1,
                    i,
                )
                isequal(table[i], expected) ||
                    throw(ArgumentError("PML cache does not match its fixed profile"))
                kappa, alpha = _yp_cfs_entry(
                    inner.g,
                    model.cells,
                    model.kappa_peak,
                    model.alpha_peak,
                    model.profile,
                    d,
                    slot == 1,
                    i,
                )
                isequal(kappas[i], kappa) && isequal(alphas[i], alpha) ||
                    throw(ArgumentError("PML kappa/alpha cache does not match its fixed profile"))
            end
        end
    end
    return nothing
end

function _yp_validate_storage(model::YeePML; check_pec::Bool = true, cache::Bool = true)
    inner = model.inner
    _yee_validate_storage(inner; check_pec)
    _yp_memory_storage(model._memory, inner.g, model.cells)
    _yp_memory_storage(model._candidate_memory, inner.g, model.cells)
    caches = cache ? _yp_cache_arrays(model) : ()
    _yee_check_independent_arrays((
        inner.fields.E...,
        inner.fields.B...,
        inner._candidate.E...,
        inner._candidate.B...,
        _yp_arrays(model._memory)...,
        _yp_arrays(model._candidate_memory)...,
        _yp_current_arrays(model.current)...,
        caches...,
    ))
    return nothing
end

function YeePML(
    vacuum::MaxwellVacuum{D,T};
    dt,
    cells,
    peak_rate,
    profile::Symbol = :quadratic,
    kappa_peak = nothing,
    alpha_peak = nothing,
    prescribed_current::Bool = false,
) where {D,T}
    _yp_mode()
    h, widths, peaks, kappas, alphas =
        _yp_config(vacuum.g, dt, cells, peak_rate, profile, kappa_peak, alpha_peak)
    rate_tables = _yee_profile_axis_cache(vacuum.g, widths, peaks, profile, one(_YeeLayerQ))
    tables = (rate_tables, _yp_axis_tables(vacuum.g, widths, kappas, alphas, profile)...)
    z, duration, c2 = zero(_YeeLayerQ), _exact_rational(h), _exact_rational(vacuum.c)^2
    stages = (
        _yp_stage(vacuum.g, -one(_YeeLayerQ), duration / 2, tables),
        _yp_stage(vacuum.g, c2, duration, tables),
    )
    model = YeePML(
        vacuum,
        h,
        widths,
        peaks,
        profile,
        kappas,
        alphas,
        prescribed_current,
        _yp_make_memory(vacuum.g, widths),
        _yp_make_memory(vacuum.g, widths),
        tables...,
        stages,
        Threads.Atomic{Bool}(false),
        :uninitialized,
        false,
        0,
        z,
        z,
        z,
        z,
        z,
        prescribed_current ? _yp_empty_current(T) : nothing,
    )
    _yp_validate_config(model)
    _yp_validate_storage(model)
    _yee_validate_fields(vacuum.fields, vacuum.g)
    _particle_stored_zero(vacuum.time[]) && vacuum.step[] == 0 ||
        throw(ArgumentError("construct PML from an unadvanced vacuum"))
    return model
end

maxwell_cfl(model::YeePML) = maxwell_cfl(model.inner)

function _yp_validate_budget(s, energy, time, step, dt::T, ::Type{T}, current) where {T}
    last_work, total_work = _yp_current_work(current)
    denominator(last_work) > 0 && denominator(total_work) > 0 ||
        throw(ArgumentError("PML source work must be finite exact rational values"))
    s.phase === :ready && s.initialized === true ||
        throw(ArgumentError("PML requires an initialized completed boundary"))
    _validate_checkpoint_clock_state((; time, step), T)
    s.ledger_step isa Int && s.ledger_step == step ||
        throw(ArgumentError("PML ledger count must match its field clock"))
    for name in _YEE_PML_LEDGER_FIELDS
        value = getproperty(s, name)
        value isa _YeeLayerQ && denominator(value) > 0 ||
            throw(ArgumentError("PML ledgers must be finite exact rational values"))
    end
    s.initial_energy >= 0 || throw(ArgumentError("PML initial field norm must be nonnegative"))
    if step == 0
        _particle_stored_zero(time) &&
            iszero(last_work) &&
            iszero(total_work) &&
            all(name -> iszero(getproperty(s, name)), _YEE_PML_LEDGER_FIELDS[2:end]) ||
            throw(ArgumentError("unadvanced PML clock and exchange/defect ledgers must be zero"))
    else
        time > zero(T) && dt <= time || throw(ArgumentError("advanced PML time must be positive"))
        isequal(time, _fixed_step_replayed_time(dt, step)) ||
            throw(ArgumentError("PML clock differs from its fixed step"))
        if step == 1
            s.last_exchange == s.total_exchange &&
                s.last_field_defect == s.total_field_defect &&
                last_work == total_work ||
                throw(ArgumentError("first-step PML ledgers must match cumulative values"))
        end
    end
    energy + s.total_exchange + total_work - s.initial_energy == s.total_field_defect ||
        throw(ArgumentError("PML fields and exact budget ledgers are inconsistent"))
    return nothing
end

function _yp_validate_transverse_impulse(impulse, g::YeeGrid)
    _yee_validate_impulse(impulse, g)
    all(iszero, impulse[1]) || throw(ArgumentError("prescribed Yee PML current must be transverse"))
    return nothing
end

_yp_has_transverse_impulse(impulse) = !all(iszero, impulse[2]) || !all(iszero, impulse[3])

function _yp_validate_current(model::YeePML{D,T}, current, closing, step) where {D,T}
    if !model.prescribed_current
        current === nothing ||
            throw(ArgumentError("source-free PML carries prescribed current work"))
        return nothing
    end
    current isa _YeePMLCurrent{T} ||
        throw(ArgumentError("PML prescribed current phase must match its precision"))
    witness = current.witness
    if witness === nothing
        iszero(current.last_work) ||
            throw(ArgumentError("PML work without an impulse witness must be zero"))
    else
        step > 0 || throw(ArgumentError("unadvanced PML cannot carry a current witness"))
        g = model.inner.g
        _yee_validate_electric_data(witness.opening, g)
        _yp_validate_transverse_impulse(witness.impulse, g)
        _yp_has_transverse_impulse(witness.impulse) ||
            throw(ArgumentError("PML current witness must carry a nonzero transverse impulse"))
        work = _yee_source_work_rational(witness.opening, closing, witness.impulse, only(g.dx))
        work == current.last_work ||
            throw(ArgumentError("PML source work differs from its electric-stage witness"))
    end
    return nothing
end

function _yp_boundary(model::YeePML{D,T}) where {D,T}
    _yee_validate_fields(model.inner.fields, model.inner.g)
    _yp_memory_values(model._memory, model.inner.g, model._axis_rate, model.inner.step[])
    energy = _yee_layer_energy(model.inner.fields, model.inner)
    _yp_validate_budget(
        model,
        energy,
        model.inner.time[],
        model.inner.step[],
        model.dt,
        T,
        model.current,
    )
    _yp_validate_current(model, model.current, model.inner.fields.E, model.inner.step[])
    return energy
end

function _yp_acquire!(model::YeePML)
    Threads.atomic_cas!(model.busy, false, true) &&
        throw(ArgumentError("concurrent or reentrant PML operation"))
    return nothing
end

function _yp_copy_memory!(destination, source)
    for (out, input) in ((destination.E, source.E), (destination.B, source.B)), c = 1:3, slot = 1:2
        a = input[c][slot]
        a === nothing || copyto!(out[c][slot], a)
    end
    return nothing
end

function init!(model::YeePML{D,T}) where {D,T}
    _yp_acquire!(model)
    try
        _yp_validate_config(model; cache = false)
        _yp_validate_storage(model; cache = false)
        _yee_validate_fields(model.inner.fields, model.inner.g)
        energy = _yee_layer_energy(model.inner.fields, model.inner)
        rates = _yee_profile_axis_cache(
            model.inner.g,
            model.cells,
            model.peak_rate,
            model.profile,
            one(_YeeLayerQ),
        )
        kappas, alphas = _yp_axis_tables(
            model.inner.g,
            model.cells,
            model.kappa_peak,
            model.alpha_peak,
            model.profile,
        )
        z, time = zero(_YeeLayerQ), zero(T)
        for a in _yp_arrays(model._candidate_memory)
            fill!(a, time)
        end
        _yp_memory_values(model._candidate_memory, model.inner.g, rates, 0)
        budget = (
            phase = :ready,
            initialized = true,
            ledger_step = 0,
            initial_energy = energy,
            last_exchange = z,
            total_exchange = z,
            last_field_defect = z,
            total_field_defect = z,
        )
        current = model.prescribed_current ? _yp_empty_current(T) : nothing
        _yp_validate_budget(budget, energy, time, 0, model.dt, T, current)
        _yp_copy_memory!(model._memory, model._candidate_memory)
        model.inner.time[] = time
        model.inner.step[] = 0
        model._axis_rate = rates
        model._axis_kappa = kappas
        model._axis_alpha = alphas
        model.initial_energy = energy
        model.last_exchange = z
        model.total_exchange = z
        model.last_field_defect = z
        model.total_field_defect = z
        model.current = current
        model.ledger_step = 0
        model.initialized = true
        model.phase = :ready
        return model
    finally
        model.busy[] = false
    end
end

@inline _yp_slot_psi(::Type{T}, ::Nothing, I) where {T} = zero(T)
@inline _yp_slot_psi(::Type{T}, a::Array, I) where {T} = a[I]

# Double-word image of an exact multiplier. NaN marks a magnitude outside the range
# of the rounding bound and sends every row that uses it to the rational path. The low
# word is zero only if the high word is exact.
function _yp_double_word(exact::_YeeLayerQ)
    iszero(exact) && return (0.0, 0.0)
    high = _from_exact(Float64, exact)
    0x1p-900 <= abs(high) <= 0x1p900 || return (NaN, 0.0)
    rest = exact - _exact_rational(high)
    low = _from_exact(Float64, rest)
    return (high, iszero(low) && !iszero(rest) ? nextfloat(0.0) : low)
end

function _yp_entry(beta, delta, dx, lambda, kappa, alpha)
    decay = delta * (lambda / kappa + alpha) / 2
    drive = delta * lambda / kappa^2
    gain = inv(1 + decay)
    exact = (
        beta * delta * (inv(kappa) - drive * gain / 2) / dx,
        beta * delta * gain,
        -drive * gain / dx,
        (1 - decay) * gain,
    )
    stretch = (inv(kappa) - 1) / dx
    return _YeePMLEntry(
        exact,
        map(_yp_double_word, exact),
        stretch,
        !iszero(stretch),
        _ExactProductSum(),
    )
end

function _yp_stage(g::YeeGrid{D}, beta, delta, tables) where {D}
    z, o = zero(_YeeLayerQ), one(_YeeLayerQ)
    vacuum = _yp_vacuum_axes(tables...)
    entries = ntuple(Val(D)) do d
        dx = _exact_rational(g.dx[d])
        outside = _yp_entry(beta, delta, dx, z, o, z)
        ntuple(Val(2)) do slot
            rate, kappa, alpha = map(table -> table[d][slot], tables)
            map(eachindex(rate)) do i
                vacuum[d][slot][i] ? outside : _yp_entry(beta, delta, dx, rate[i], kappa[i], alpha[i])
            end
        end
    end
    words = ntuple(Val(3)) do d
        d > D ? (0.0, 0.0) : _yp_double_word(beta * delta / _exact_rational(g.dx[d]))
    end
    return _YeePMLStage{D}(delta, vacuum, entries, _yp_entry(z, delta, o, z, o, z), words)
end

@inline _yp_round_interval(::Type{Float64}, value, low, high) =
    low == value == high && isfinite(value) ? value : nothing
@inline function _yp_round_interval(::Type{Float32}, value, low, high)
    # The outward neighbors bracket the exact value despite Float64 rounding.
    result = Float32(prevfloat(low))
    accepted = result == Float32(nextfloat(high)) && isfinite(result) && !iszero(result)
    return accepted ? result : nothing
end

# `old + sum(k*(a-b))` times the power of two `scale`, over terms `(k, (a, b))` with
# double-word k: the rounded value, its tail and the size of the terms. For at most four
# terms the discarded parts and roundings stay below 2^-100 of `magnitude`, if that is
# large enough for underflow to be smaller still.
@inline function _yp_linear_sum(old, terms::NTuple{N,Any}, scale::Float64) where {N}
    total = scale * Float64(old)
    magnitude = abs(total)
    tail = 0.0
    empty = iszero(old)
    for (k, (a, b)) in terms
        difference, rest = _eft_two_sum(scale * Float64(a), -(scale * Float64(b)))
        empty &= iszero(difference)
        p, e = _eft_two_product(k[1], difference)
        e = fma(k[2], difference, fma(k[1], rest, e))
        magnitude += abs(p)
        total, carry = _eft_two_sum(total, p)
        tail += carry + e
    end
    value, tail = _eft_two_sum(total, tail)
    return value, tail, magnitude, empty
end

# Correctly rounded `old + sum(k*(a-b))`, or `nothing` if the error bound cannot decide
# the rounding.
@inline function _yp_linear_value(::Type{T}, old::T, terms::NTuple{N,Any}) where {T,N}
    value, tail, magnitude, empty = _yp_linear_sum(old, terms, 1.0)
    empty && return zero(T)
    T === Float64 && magnitude < 0x1p-900 && return _yp_small_value(old, terms)
    0x1p-900 <= magnitude <= 0x1p1000 || return nothing
    bound = 0x1p-98 * magnitude
    rounded = _yp_round_interval(T, value, value + (tail - bound), value + (tail + bound))
    return rounded === nothing ? _yp_short_value(T, old, terms, 1.0) : rounded
end

# The same for the faint front of a wave, where products lose bits to underflow. The power
# of two scales every value exactly, and scaling back rounds the outward neighbors of the
# sum once, also to a subnormal number.
@noinline function _yp_small_value(old::Float64, terms::NTuple{N,Any}) where {N}
    value, tail, magnitude, _ = _yp_linear_sum(old, terms, 0x1p700)
    0x1p-900 <= magnitude <= 0x1p1000 || return nothing
    bound = 0x1p-98 * magnitude
    low = 0x1p-700 * prevfloat(value + (tail - bound))
    high = 0x1p-700 * nextfloat(value + (tail + bound))
    return isequal(low, high) ? low : _yp_short_value(Float64, old, terms, 0x1p700)
end

# The same if no operation has a rounding error, or `nothing`. With a multiplier of few
# bits, such as 1/2, a sum often lies halfway between two numbers, and no error bound can
# decide that. The sum of an exact pair is then rounded once by the last operation.
@noinline function _yp_short_value(
    ::Type{T},
    old::T,
    terms::NTuple{N,Any},
    scale::Float64,
) where {T,N}
    total, tail = scale * Float64(old), 0.0
    for ((high, low), (a, b)) in terms
        difference, rest = _eft_two_sum(scale * Float64(a), -(scale * Float64(b)))
        (iszero(high) || iszero(difference)) && continue
        product, error = _eft_two_product(high, difference)
        small, lost = _eft_two_product(high, rest)
        # Larger products have errors above the smallest numbers.
        iszero(low) && iszero(lost) && abs(product) >= 0x1p-900 || return nothing
        iszero(rest) || abs(small) >= 0x1p-900 || return nothing
        total, carry = _eft_two_sum(total, product)
        for part in (carry, error, small)
            tail, lost = _eft_two_sum(tail, part)
            iszero(lost) || return nothing
        end
    end
    value, tail = _eft_two_sum(total, tail)
    rounded = T(inv(scale) * value)
    # Without a tail the conversion is the only rounding. Otherwise it must not be another one.
    iszero(tail) || scale * Float64(rounded) == value || return nothing
    return isfinite(rounded) && (iszero(value) || !iszero(rounded)) ? rounded : nothing
end

@inline function _yp_vacuum_pair(a::AbstractArray{T}, I, axis, g, forward) where {T}
    indices = _yee_difference_indices(I, axis, g, forward)
    indices === nothing && return (zero(T), zero(T))
    return (a[indices[1]], a[indices[2]])
end

function _yp_vacuum_axes(rates::NTuple{D,Any}, kappas, alphas) where {D}
    return ntuple(Val(D)) do d
        ntuple(Val(2)) do slot
            rate, kappa, alpha = rates[d][slot], kappas[d][slot], alphas[d][slot]
            Bool[iszero(rate[i]) && isone(kappa[i]) && iszero(alpha[i]) for i in eachindex(rate)]
        end
    end
end

# Exact `k1*(a-b) + k2*psi` for one derivative axis.
_yp_exact_terms(k1, (a, b), k2, psi) =
    k1 * (_exact_rational(a) - _exact_rational(b)) + k2 * _exact_rational(psi)

_yp_next_memory(::Type{T}, ::Nothing, entry, pair, psi) where {T} = zero(T)
function _yp_next_memory(::Type{T}, ::Array, entry, pair, psi) where {T}
    next = _yp_linear_value(T, zero(T), ((entry.words[3], pair), (entry.words[4], (psi, zero(T)))))
    next === nothing || return next
    exact = _from_exact(T, _yp_exact_terms(entry.exact[3], pair, entry.exact[4], psi))::T
    isfinite(exact) || throw(ArgumentError("PML stage produces a nonfinite memory"))
    return exact
end

# The non-vacuum part of a corrected derivative is X*(1/kappa-1) plus the mean of the
# opening and accepted memories. Accumulate its products with both stored fields.
@inline function _yp_add_exchange!(entry, memories, fields, (a, b), psis)
    for field in fields
        if entry.stretched
            _add_product!(entry.exchange, field, a)
            _add_product!(entry.exchange, field, -b)
        end
        for psi in psis
            _add_product!(memories, field, psi)
        end
    end
    return nothing
end

# A frozen-source midpoint subflow. Rows round the exact expression of the stored
# entries and dx once, and delta is Q(h) or Q(h)/2, never an independently rounded
# duration.
function _yp_stage!(
    out,
    old,
    source,
    out_memory,
    old_memory,
    model::YeePML{D,T},
    c2,
    volume,
    electric,
    impulse = nothing,
) where {D,T}
    g = model.inner.g
    # A prescribed impulse enters the same rounding, so driven rows stay rational.
    certified = impulse === nothing
    (; delta, vacuum, entries, idle, words) = model._stages[electric ? 2 : 1]
    for axis in entries, samples in axis, entry in samples
        entry.stretched && _reset_product_sum!(entry.exchange)
    end
    memories = _ExactProductSum()
    for c = 1:3
        ja, jb = mod1(c + 1, 3), mod1(c + 2, 3)
        if ja > D && jb > D
            # D1 longitudinal components have no derivative or memory. Preserve
            # original values directly, including their stored signed zeros.
            copyto!(out[c], old[c])
            continue
        end
        sa, sb = _yee_node(electric, c, ja) ? 1 : 2, _yee_node(electric, c, jb) ? 1 : 2
        opening_a, opening_b = old_memory[c]
        closing_a, closing_b = out_memory[c]
        for I in CartesianIndices(out[c])
            original = old[c][I]
            pair_a = _yp_vacuum_pair(source[jb], I, ja, g, !electric)
            pair_b = _yp_vacuum_pair(source[ja], I, jb, g, !electric)
            negated_b = (pair_b[2], pair_b[1])
            if certified && (ja > D || vacuum[ja][sa][I[ja]]) && (jb > D || vacuum[jb][sb][I[jb]])
                rounded =
                    _yp_linear_value(T, original, ((words[ja], pair_a), (words[jb], negated_b)))
                if rounded !== nothing
                    out[c][I] = rounded
                    closing_a === nothing || (closing_a[I] = zero(T))
                    closing_b === nothing || (closing_b[I] = zero(T))
                    continue
                end
            end
            a = ja > D ? idle : entries[ja][sa][I[ja]]
            b = jb > D ? idle : entries[jb][sb][I[jb]]
            psi_a, psi_b = _yp_slot_psi(T, opening_a, I), _yp_slot_psi(T, opening_b, I)
            rounded = if certified
                _yp_linear_value(
                    T,
                    original,
                    (
                        (a.words[1], pair_a),
                        (a.words[2], (psi_a, zero(T))),
                        (b.words[1], negated_b),
                        (b.words[2], (zero(T), psi_b)),
                    ),
                )
            end
            value = if rounded === nothing
                exact =
                    _exact_rational(original) +
                    _yp_exact_terms(a.exact[1], pair_a, a.exact[2], psi_a) -
                    _yp_exact_terms(b.exact[1], pair_b, b.exact[2], psi_b)
                _yee_source_row_exact(exact, impulse === nothing ? nothing : impulse[c], I, T)
            else
                rounded
            end
            next_a = _yp_next_memory(T, closing_a, a, pair_a, psi_a)
            next_b = _yp_next_memory(T, closing_b, b, pair_b, psi_b)
            fields = (original, value)
            _yp_add_exchange!(a, memories, fields, pair_a, (psi_a, next_a))
            _yp_add_exchange!(b, memories, fields, negated_b, (-psi_b, -next_b))
            out[c][I] = value
            closing_a === nothing || (closing_a[I] = next_a)
            closing_b === nothing || (closing_b[I] = next_b)
        end
    end
    total = _exact_rational(memories) / 2
    for axis in entries, samples in axis, entry in samples
        entry.stretched && (total += entry.stretch * _exact_rational(entry.exchange))
    end
    # Minus the field-norm change from the non-vacuum part of the update.
    return (electric ? -c2 : c2) * volume * delta * total / 2
end

step_maxwell!(model::YeePML, dt::Real) = _yp_step!(model, dt, nothing)

function step_maxwell!(model::YeePML, dt::Real, impulse)
    model.prescribed_current ||
        throw(ArgumentError("this Yee PML is configured for source-free evolution"))
    impulse === nothing && throw(ArgumentError("impulse must be a tuple of three current arrays"))
    return _yp_step!(model, dt, impulse)
end

function _yp_step!(model::YeePML{D,T}, dt::Real, impulse) where {D,T}
    h = _require_finite_positive_real("dt", dt, T)
    _yp_acquire!(model)
    try
        _yp_validate_config(model)
        _yp_validate_storage(model)
        h == model.dt || throw(ArgumentError("PML requires its fixed converted dt"))
        initial = _yp_boundary(model)
        inner = model.inner
        next_time, next_step = _validated_step_clock(inner.time[], inner.step[], h)
        if impulse !== nothing
            _yp_validate_transverse_impulse(impulse, inner.g)
            _yee_check_independent_arrays((
                inner.fields.E...,
                inner.fields.B...,
                inner._candidate.E...,
                inner._candidate.B...,
                _yp_arrays(model._memory)...,
                _yp_arrays(model._candidate_memory)...,
                _yp_current_arrays(model.current)...,
                impulse...,
            ))
            _yp_has_transverse_impulse(impulse) || (impulse = nothing)
        end
        c2 = _exact_rational(inner.c)^2
        volume = prod(_exact_rational, inner.g.dx)
        previous_phase = model.phase
        completed = false
        model.phase = :inflight
        try
            candidate, old = inner._candidate, inner.fields
            memory, staged = model._memory, model._candidate_memory
            if any(pair -> any(>(0), pair), model.cells)
                exchange = _yp_stage!(
                    candidate.B,
                    old.B,
                    old.E,
                    staged.B,
                    memory.B,
                    model,
                    c2,
                    volume,
                    false,
                )
                exchange += _yp_stage!(
                    candidate.E,
                    old.E,
                    candidate.B,
                    staged.E,
                    memory.E,
                    model,
                    c2,
                    volume,
                    true,
                    impulse,
                )
                exchange += _yp_stage!(
                    candidate.B,
                    candidate.B,
                    candidate.E,
                    staged.B,
                    staged.B,
                    model,
                    c2,
                    volume,
                    false,
                )
            else
                _yee_candidate_step!(candidate, old, inner.g, h, inner.c, impulse)
                exchange = zero(_YeeLayerQ)
            end
            _yp_memory_values(staged, inner.g, model._axis_rate, next_step)
            energy = _yee_layer_energy(candidate, inner)
            work =
                impulse === nothing ? zero(_YeeLayerQ) :
                _yee_source_work_rational(old.E, candidate.E, impulse, only(inner.g.dx))
            current = model.current
            if current !== nothing
                witness =
                    impulse === nothing ? nothing :
                    _YeePMLCurrentWitness(map(copy, old.E), map(copy, impulse))
                current = _YeePMLCurrent{T}(work, current.total_work + work, witness)
            end
            defect = energy - initial + exchange + work
            total_exchange = model.total_exchange + exchange
            total_defect = model.total_field_defect + defect
            budget = (
                phase = :ready,
                initialized = true,
                ledger_step = next_step,
                initial_energy = model.initial_energy,
                last_exchange = exchange,
                total_exchange = total_exchange,
                last_field_defect = defect,
                total_field_defect = total_defect,
            )
            _yp_validate_budget(budget, energy, next_time, next_step, model.dt, T, current)
            # Complete candidate fields/memories, clock and exact ledgers passed.
            # Only prevalidated fixed-size ordinary copies and typed stores follow.
            _yp_copy_memory!(memory, staged)
            _yee_publish_candidate!(inner, candidate, old, next_time, next_step)
            model.last_exchange = exchange
            model.total_exchange = total_exchange
            model.last_field_defect = defect
            model.total_field_defect = total_defect
            model.current = current
            model.ledger_step = next_step
            completed = true
            return model
        finally
            model.phase = completed ? :ready : previous_phase
        end
    finally
        model.busy[] = false
    end
end

function _yp_diagnostic(f, model::YeePML)
    _yp_acquire!(model)
    try
        _yp_validate_config(model)
        _yp_validate_storage(model)
        _yp_boundary(model)
        return f(model.inner)
    finally
        model.busy[] = false
    end
end

em_field_energy(model::YeePML) = _yp_diagnostic(em_field_energy, model)
yee_poynting(model::YeePML) = _yp_diagnostic(yee_poynting, model)
yee_poynting_flux(model::YeePML) = _yp_diagnostic(yee_poynting_flux, model)

"""
    pml_diagnostics(model::YeePML)

Return canonical E/B field norm, signed last/cumulative memory exchange and
physical field-balance defect, plus exact memory square sums. Driven models also
report the last and cumulative signed field-to-current work. The latter have
derivative units and are not positive augmented material energy or heat. The
exact bookkeeping residual does not imply zero field defect or finite-grid
reflectionlessness. Outer Poynting flux keeps actual PEC/periodic semantics.
"""
function pml_diagnostics(model::YeePML)
    _yp_acquire!(model)
    try
        _yp_validate_config(model)
        _yp_validate_storage(model)
        energy = _yp_boundary(model)
        memory_norm(family) =
            _field_square_sum_exact(Tuple(a for pair in family for a in pair if a !== nothing))
        _, total_work = _yp_current_work(model.current)
        result = (
            time = model.inner.time[],
            step = model.inner.step[],
            field_energy = em_field_energy(model.inner),
            field_energy_exact = energy,
            electric_memory_square_sum = memory_norm(model._memory.E),
            magnetic_memory_square_sum = memory_norm(model._memory.B),
            initial_energy = model.initial_energy,
            last_exchange = model.last_exchange,
            total_exchange = model.total_exchange,
            last_field_defect = model.last_field_defect,
            total_field_defect = model.total_field_defect,
            bookkeeping_residual = energy + model.total_exchange + total_work -
                                   model.initial_energy - model.total_field_defect,
        )
        return model.current === nothing ? result :
               merge(
            result,
            (last_source_work = model.current.last_work, total_source_work = total_work),
        )
    finally
        model.busy[] = false
    end
end
