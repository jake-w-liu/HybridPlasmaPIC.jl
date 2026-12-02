const _EMPICRadiationQ = Rational{BigInt}
const _EMPICRadiationTransfer = NamedTuple{
    (:energy, :momentum),
    Tuple{_EMPICRadiationQ,NTuple{3,_EMPICRadiationQ}},
}
const _EMPICRadiationLedger = NamedTuple{
    (:last, :total),
    Tuple{_EMPICRadiationTransfer,_EMPICRadiationTransfer},
}

_empty_empic_radiation_transfer() =
    (energy = zero(_EMPICRadiationQ), momentum = ntuple(_ -> zero(_EMPICRadiationQ), 3))
_empty_empic_radiation_ledger() =
    (last = _empty_empic_radiation_transfer(), total = _empty_empic_radiation_transfer())
_add_empic_radiation(a, b) =
    (energy = a.energy + b.energy, momentum = map(+, a.momentum, b.momentum))

function _validate_empic_radiation_ledger(ledger, count, active)
    ledger isa _EMPICRadiationLedger || throw(ArgumentError("invalid radiating EMPIC ledger"))
    for transfer in (ledger.last, ledger.total)
        all(x -> ispow2(denominator(x)), (transfer.energy, transfer.momentum...)) &&
            transfer.energy >= 0 &&
            (!iszero(transfer.energy) || all(iszero, transfer.momentum)) ||
            throw(ArgumentError("invalid radiating EMPIC transfer"))
    end
    if count == 0 || !active
        ledger == _empty_empic_radiation_ledger() ||
            throw(ArgumentError("inactive radiating EMPIC ledger must be zero"))
    else
        ledger.total.energy >= ledger.last.energy &&
            (count > 1 || ledger.last == ledger.total) &&
            (ledger.total.energy != ledger.last.energy || ledger.last == ledger.total) ||
            throw(ArgumentError("radiating EMPIC cumulative transfer differs from its history"))
    end
    return nothing
end

"""
    RadiatingEMPICStepper(inner::EMPIC, species; dt, radiation_coefficients)

Compose the reduced frozen-rate radiation drag with a relativistic periodic
spectral EMPIC collection. Supply one nonnegative coefficient `K` per species.
One fixed positive timestep uses the gathered old-position fields for the
Lorentz kick and then the radiation drag. The outgoing cooled half-time velocity
drives the drift, current, and field update. The drag covers half an interval
at startup and a full interval on each established step. `radiation_ledger`
returns the removed particle kinetic energy and signed momentum.

The first scope uses all-mobile unscheduled CPU Float32/64 populations,
standard particle vectors, one fast interval, zero background charge and
`neutrality=:require`. The particle/field/source values publish together. The
ledger is a mechanical drag sink. See `docs/RADIATING_EMPIC.md` for the model,
coefficient and accounting conventions.
"""
mutable struct RadiatingEMPICStepper{D,T,S<:EMPIC{D,T},G,SH,K<:Tuple,I<:Tuple}
    const inner::S
    const grid::G
    const species::Vector{_ElectrostaticHostParticle{D,T}}
    const identities::I
    const c::T
    const shape::SH
    const charge_rtol::T
    const dt::T
    const coefficients::K
    const busy::Threads.Atomic{Bool}
    initialized::Bool
    source_clock::Tuple{T,Int}
    ledger::_EMPICRadiationLedger
end

function _radiating_empic_model(inner::EMPIC{D,T}) where {D,T}
    T in (Float32, Float64) && _boris_accuracy_mode() || throw(
        ArgumentError(
            "radiating EMPIC requires CPU Float32/64 nearest rounding and gradual underflow",
        ),
    )
    work = _empic_collection(inner)
    inner.relativistic && inner.n_sub == 1 && work.schedule === nothing && all(work.mobile) ||
        throw(ArgumentError("radiating EMPIC requires unscheduled all-mobile relativistic n_sub=1"))
    _particle_stored_zero(inner.n0) && work.neutrality === :require ||
        throw(ArgumentError("radiating EMPIC requires zero background and neutrality=:require"))
    inner.shape isa Union{NGP,CIC,TSC} ||
        throw(ArgumentError("radiating EMPIC requires NGP, CIC or TSC"))
    _require_finite_positive_real("radiating EMPIC c", inner.c, T)
    return work
end

function _radiating_empic_coefficient(K, q, ::Type{T}) where {T}
    K isa Real && isfinite(K) && _stored_nonnegative(K) ||
        throw(ArgumentError("radiation coefficients must be finite and nonnegative"))
    value = _require_finite_nonnegative_real("radiation coefficient", K, T)
    iszero(value) && !_particle_stored_zero(K) &&
        throw(ArgumentError("positive radiation coefficients must survive precision conversion"))
    iszero(q) && !iszero(value) &&
        throw(ArgumentError("neutral populations require a zero radiation coefficient"))
    return value
end

function RadiatingEMPICStepper(
    inner::EMPIC{D,T},
    species::AbstractVector;
    dt::Real,
    radiation_coefficients::Union{Tuple,Vector},
) where {D,T}
    work = _radiating_empic_model(inner)
    _espic_validate_collection_type(species, inner.g)
    all(ps -> ps isa _ElectrostaticHostParticle{D,T}, species) ||
        throw(ArgumentError("radiating EMPIC requires ordinary Vector particle storage"))
    _empic_collection_validate_species(inner, species)
    _empic_collection_validate_phase(inner)
    inner.step[] == 0 ||
        throw(ArgumentError("construct radiating EMPIC before advancing its inner state"))
    h = _require_resolved_dt("radiating EMPIC dt", _require_finite_positive_real("dt", dt, T))
    length(radiation_coefficients) == length(species) ||
        throw(DimensionMismatch("radiating EMPIC needs one coefficient per population"))
    K = Tuple(
        _radiating_empic_coefficient(k, ps.q, T) for
        (k, ps) in zip(radiation_coefficients, species)
    )
    identities = Tuple((ps, nparticles(ps), ps.q, ps.m) for ps in species)
    st = RadiatingEMPICStepper(
        inner,
        inner.g,
        Vector{_ElectrostaticHostParticle{D,T}}(species),
        identities,
        inner.c,
        inner.shape,
        work.charge_rtol,
        h,
        K,
        Threads.Atomic{Bool}(false),
        false,
        (zero(T), 0),
        _empty_empic_radiation_ledger(),
    )
    _validate_radiating_empic_binding(st, species)
    return st
end

function _validate_radiating_empic_storage(st, work)
    inner, grid, stage = st.inner, st.grid, work.stage
    candidate = (
        (a for ps in work.staged for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))...,
        (a for mid in work.midpoints for a in mid)...,
    )
    roles = (
        _empic_transaction_fields(inner)...,
        _empic_transaction_fields(stage)...,
        _empic_electron_gathers(inner)...,
        _empic_ion_gathers(inner)...,
        _empic_electron_gathers(stage)...,
        _empic_ion_gathers(stage)...,
        grid.cbuf,
        grid.tbuf,
        grid.abuf,
        grid.sbuf,
        grid.midx...,
        grid.kfull...,
        grid.ik...,
        grid.kvec...,
        work.mobile.chunks,
    )
    for (i, a) in enumerate(candidate)
        for j = 1:(i-1)
            _particle_arrays_mightalias(a, candidate[j]) &&
                throw(ArgumentError("radiating EMPIC candidate arrays must be independent"))
        end
        for b in roles
            _particle_arrays_mightalias(a, b) && throw(
                ArgumentError("radiating EMPIC candidates must not alias other solver storage"),
            )
        end
    end
    for ps in st.species
        _mightalias_particle_storage(work.mobile.chunks, ps) &&
            throw(ArgumentError("radiating EMPIC particles must not alias mobility storage"))
    end
    return nothing
end

function _validate_radiating_empic_binding(
    st::RadiatingEMPICStepper{D,T},
    species;
    values::Bool = true,
) where {D,T}
    inner = st.inner
    inner.g === st.grid || throw(ArgumentError("radiating EMPIC grid is fixed"))
    work = _radiating_empic_model(inner)
    isequal((inner.c, inner.shape, work.charge_rtol), (st.c, st.shape, st.charge_rtol)) ||
        throw(ArgumentError("radiating EMPIC field configuration is fixed"))
    _require_resolved_dt("radiating EMPIC dt", _require_finite_positive_real("dt", st.dt, T))
    _espic_validate_collection_type(species, st.grid)
    length(species) == length(st.species) == length(st.identities) == length(st.coefficients) ||
        throw(DimensionMismatch("radiating EMPIC population count is fixed"))
    for (i, ps) in enumerate(species)
        owner, count, q, m = st.identities[i]
        ps === owner && ps === st.species[i] && nparticles(ps) == count ||
            throw(ArgumentError("radiating EMPIC population order, owners and counts are fixed"))
        values && !isequal((ps.q, ps.m), (q, m)) &&
            throw(ArgumentError("radiating EMPIC charges and masses are fixed"))
        K = st.coefficients[i]
        K isa T || throw(ArgumentError("radiating EMPIC requires grid-precision coefficients"))
        _radiating_empic_coefficient(K, q, T)
    end
    charges = if values
        _empic_collection_validate_species(inner, st.species)
    else
        _empic_collection_validate_storage(inner, st.species)
        nothing
    end
    _validate_radiating_empic_storage(st, work)
    return charges
end

function _validate_radiating_empic_boundary(st)
    inner = st.inner
    work = _empic_collection(inner)
    st.initialized && work.initialized[] ||
        throw(ArgumentError("initialize radiating EMPIC before use"))
    _empic_collection_bound(work, st.species)
    _empic_collection_validate_phase(inner)
    isequal(st.source_clock, (inner.time[], inner.step[])) ||
        throw(ArgumentError("radiating EMPIC source and field clocks differ"))
    st.source_clock[2] == 0 || isequal((inner.last_dt[], inner.last_sub_dt[]), (st.dt, st.dt)) ||
        throw(ArgumentError("radiating EMPIC requires its fixed timestep history"))
    return _validate_empic_radiation_ledger(
        st.ledger,
        st.source_clock[2],
        any(!iszero, st.coefficients),
    )
end

function _acquire_radiating_empic!(st)
    Threads.atomic_cas!(st.busy, false, true) &&
        throw(ArgumentError("concurrent or reentrant radiating EMPIC operation"))
    return nothing
end

function init!(st::RadiatingEMPICStepper{D,T}, species::AbstractVector) where {D,T}
    _acquire_radiating_empic!(st)
    try
        _validate_radiating_empic_binding(st, species)
        ledger = _empty_empic_radiation_ledger()
        init_empic!(st.inner, st.species)
        st.source_clock = (zero(T), 0)
        st.ledger = ledger
        st.initialized = true
        return st
    finally
        st.busy[] = false
    end
end

# Round the significand in the private ledger precision while keeping the
# original exponent in integer arithmetic. Dyadic endpoints make cumulative
# sums exact and avoid a growing product of unrelated denominators.
function _empic_radiation_round(x::_EMPICRadiationQ)
    iszero(x) && return x
    power = ndigits(abs(numerator(x)); base = 2) - ndigits(denominator(x); base = 2)
    value = _from_exact(BigFloat, _exact_binary_scale(x, -power))
    isfinite(value) && !iszero(value) ||
        throw(ArgumentError("MPFR cannot represent the radiation ledger significand"))
    return _exact_binary_scale(value, power)
end

function _empic_radiation_transfer(v0, v1, c2, mass)
    (iszero(mass) || v0 == v1) && return _empty_empic_radiation_transfer()
    before, after = map(_exact_rational, v0), map(_exact_rational, v1)
    s0, s1 = sum(abs2, before), sum(abs2, after)
    0 <= s1 < s0 < c2 || throw(ArgumentError("radiating EMPIC requires a subluminal speed loss"))
    root0 = _scaled_positive_rational_root(BigFloat, 1 - s0 / c2, RoundNearest)
    root1 = _scaled_positive_rational_root(BigFloat, 1 - s1 / c2, RoundNearest)
    root0 > 0 && root1 > 0 && denominator(root0) > 0 && denominator(root1) > 0 ||
        throw(ArgumentError("unresolved radiating EMPIC Lorentz root"))
    # Rationalize the gamma difference instead of subtracting rounded energies.
    loss = mass * (s0 - s1) / (root0 * root1 * (root0 + root1))
    recoil = map((a, b) -> mass * (a - b) / root0 + b * loss / c2, before, after)
    return (energy = _empic_radiation_round(loss), momentum = map(_empic_radiation_round, recoil))
end

function _empic_radiate_gathered!(stage::EMPIC{D,T}, ps, h, K) where {D,T}
    return _kinematics_bigfloat() do
        c2 = _exact_rational(stage.c)^2
        mass = _exact_rational(ps.m)
        transfer = _empty_empic_radiation_transfer()
        for p in eachindex(ps.weight)
            E = ntuple(c -> stage.Ep[c][p], 3)
            B = ntuple(c -> stage.Bp[c][p], 3)
            all(isfinite, (E..., B...)) ||
                throw(ArgumentError("radiating EMPIC gathered fields must be finite"))
            before = ntuple(c -> ps.v[c][p], 3)
            after = _radiation_velocity(before, _radiation_plan(T, E, B, K, h, stage.c))
            all(c -> abs(after[c]) <= abs(before[c]) &&
                     (iszero(after[c]) || signbit(after[c]) == signbit(before[c])), 1:3) ||
                throw(ArgumentError("radiating EMPIC drag must reduce each velocity magnitude"))
            if !iszero(ps.weight[p]) && before != after
                weighted_mass = mass * _exact_rational(ps.weight[p])
                row = _empic_radiation_transfer(before, after, c2, weighted_mass)
                transfer = _add_empic_radiation(transfer, row)
            end
            for c = 1:3
                ps.v[c][p] = after[c]
            end
        end
        return transfer
    end
end

function _radiating_empic_candidate!(st, work, charges, h, time, count)
    _empic_collection_prepare!(st.inner, st.species)
    stage = work.stage
    initial = stage.step[] == 0
    initial && _empic_collection_prime!(stage, work, h)
    # Priming backs up the Lorentz force only. The initial particle data are
    # physical at t=0, so no drag is applied to a fictitious earlier half step.
    source_dt = initial ? h / 2 : h
    target = _empic_collection_charge_target(st.inner, work, charges)
    parts = _empic_collection_begin_interval!(stage, work, target, h)
    transfer = _empty_empic_radiation_transfer()
    for (i, ps) in enumerate(work.staged)
        _empic_collection_gather!(stage, ps)
        _empic_collection_push_gathered!(stage, ps, h)
        K = st.coefficients[i]
        if !iszero(K)
            receipt = _empic_radiate_gathered!(stage, ps, source_dt, K)
            transfer = _add_empic_radiation(transfer, receipt)
        end
        _empic_collection_drift!(stage, work, i, h)
    end
    _empic_collection_finish_interval!(stage, work, parts, h, h, target)
    stage.time[], stage.step[] = time, count
    stage.last_dt[], stage.last_sub_dt[] = h, h
    return transfer
end

function step!(
    st::RadiatingEMPICStepper{D,T},
    species::AbstractVector,
    dt::Real = st.dt,
) where {D,T}
    _acquire_radiating_empic!(st)
    try
        charges = _validate_radiating_empic_binding(st, species)
        _validate_radiating_empic_boundary(st)
        inner = st.inner
        _empic_collection_require_finite_fields(inner)
        h = _require_resolved_dt(
            "radiating EMPIC step!",
            _validated_nonnegative_dt(T, dt; name = "radiating EMPIC step!"),
        )
        iszero(h) && !iszero(dt) &&
            throw(ArgumentError("nonzero radiating EMPIC dt must survive precision conversion"))
        iszero(h) && return st
        isequal(h, st.dt) || throw(ArgumentError("radiating EMPIC requires its fixed timestep"))
        time, count = _validated_step_clock(inner.time[], inner.step[], h)
        time > inner.time[] || throw(ArgumentError("radiating EMPIC clock must advance"))
        work = _empic_collection(inner)
        transfer = if all(iszero, st.coefficients)
            _empic_collection_advance_candidate!(
                inner, st.species, work, charges, h, h, time, count,
            )
            _empty_empic_radiation_transfer()
        else
            _radiating_empic_candidate!(st, work, charges, h, time, count)
        end
        ledger = (last = transfer, total = _add_empic_radiation(st.ledger.total, transfer))
        _empic_collection_publish!(inner, work; particles = true)
        st.source_clock = (time, count)
        st.ledger = ledger
        return st
    finally
        st.busy[] = false
    end
end

"Return the last and accumulated mechanical loss to the reduced radiation sink."
function radiation_ledger(st::RadiatingEMPICStepper)
    _acquire_radiating_empic!(st)
    try
        _validate_radiating_empic_boundary(st)
        return deepcopy(st.ledger)
    finally
        st.busy[] = false
    end
end

function electromagnetic_diagnostics(st::RadiatingEMPICStepper, species::AbstractVector)
    _acquire_radiating_empic!(st)
    try
        _validate_radiating_empic_binding(st, species)
        _validate_radiating_empic_boundary(st)
        diagnostic = electromagnetic_diagnostics(st.inner, st.species)
        return merge(diagnostic, (radiation = deepcopy(st.ledger), source_clock = st.source_clock))
    finally
        st.busy[] = false
    end
end
