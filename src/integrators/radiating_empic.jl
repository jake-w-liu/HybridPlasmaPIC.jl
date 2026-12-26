const _EMPICRadiationQ = Rational{BigInt}
const _EMPICRadiationTransfer =
    NamedTuple{(:energy, :momentum),Tuple{_EMPICRadiationQ,NTuple{3,_EMPICRadiationQ}}}
const _EMPICRadiationLedger =
    NamedTuple{(:last, :total),Tuple{_EMPICRadiationTransfer,_EMPICRadiationTransfer}}
const _EMPICRadiationPhase{T} = NamedTuple{
    (:public_before, :exact_before, :exact_after),
    Tuple{T,_EMPICRadiationQ,_EMPICRadiationQ},
}

_empty_empic_radiation_transfer() =
    (energy = zero(_EMPICRadiationQ), momentum = ntuple(_ -> zero(_EMPICRadiationQ), 3))
_empty_empic_radiation_ledger() =
    (last = _empty_empic_radiation_transfer(), total = _empty_empic_radiation_transfer())
_add_empic_radiation(a::_EMPICRadiationTransfer, b::_EMPICRadiationTransfer) =
    (energy = a.energy + b.energy, momentum = map(+, a.momentum, b.momentum))
_empty_empic_radiation_phase(::Type{T}) where {T} = (
    public_before = zero(T),
    exact_before = zero(_EMPICRadiationQ),
    exact_after = zero(_EMPICRadiationQ),
)

function _validate_empic_radiation_ledger(ledger, count, active; dyadic = true)
    ledger isa _EMPICRadiationLedger || throw(ArgumentError("invalid radiating EMPIC ledger"))
    for transfer in (ledger.last, ledger.total)
        all(
                x -> dyadic ? ispow2(denominator(x)) : denominator(x) > 0,
                (transfer.energy, transfer.momentum...),
            ) &&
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

include("empic_radiation_receiver.jl")

"""
    RadiatingEMPICStepper(inner::EMPIC, species; dt, radiation_coefficients,
                          variable_dt=false, radiation_receiver=nothing)

Compose the reduced frozen-rate radiation drag with a relativistic periodic
spectral EMPIC collection. Supply one nonnegative coefficient `K` per species.
Each positive macro timestep may contain multiple field intervals and
dividing species kicks. Set `variable_dt=true` to choose the interval per
step while retaining the prior kick centres. Each due Lorentz kick uses the gathered fields
before applying radiation drag. The cooled half-time velocity then drives
the drift, current, and field update. The first drag covers half the first
species interval. Later kicks use the elapsed interval between carried
velocity samples. `radiation_ledger`
returns the removed particle kinetic energy and signed momentum.
With a full-time coupled controller, the reduced radiation derivative
enters both projected Euler–Heun stages and the accepted Heun work rule.

The model uses CPU Float32/64 populations with standard particle vectors and
`neutrality=:require`. It supports synchronous, dividing and persistent
staggered kicks or projected Euler–Heun on the full-time collection. Fixed
populations contribute charge only and require zero stored velocity and a zero
radiation coefficient. A fixed uniform background may supply part of the
charge balance. The particle, field and source values publish together. The
ledger is a mechanical drag sink. To account for a passive calorimeter, set
`radiation_receiver=(capacity=U, fraction=η, cooling_power=P)`. The collection
fraction defaults to one and the cooling power to zero. Cooling draws from
opening storage before each accepted macro deposit.
See `docs/RADIATING_EMPIC.md` for the model,
coefficient and accounting conventions.
"""
mutable struct RadiatingEMPICStepper{D,T,S<:EMPIC{D,T},G,SH,K<:Tuple,I<:Tuple,M<:Tuple}
    const inner::S
    const grid::G
    const species::Vector{_ElectrostaticHostParticle{D,T}}
    const identities::I
    const c::T
    const shape::SH
    const charge_rtol::T
    const background_charge::T
    const mobile::M
    const dt::T
    const fast_dt::T
    const n_sub::Int
    const variable_dt::Bool
    const coefficients::K
    const receiver::Union{Nothing,_EMPICReceiver}
    const busy::Threads.Atomic{Bool}
    initialized::Bool
    source_clock::Tuple{T,Int}
    source_phase::Union{Nothing,_EMPICRadiationPhase{T}}
    ledger::_EMPICRadiationLedger
    receiver_history::Union{Nothing,_EMPICReceiverHistory}

    function RadiatingEMPICStepper(
        inner::S,
        grid::G,
        species::Vector{_ElectrostaticHostParticle{D,T}},
        identities::I,
        c::T,
        shape::SH,
        charge_rtol::T,
        background_charge::T,
        mobile::M,
        dt::T,
        fast_dt::T,
        n_sub::Int,
        variable_dt::Bool,
        coefficients::K,
        receiver::Union{Nothing,_EMPICReceiver},
    ) where {D,T,S<:EMPIC{D,T},G,SH,K<:Tuple,I<:Tuple,M<:Tuple{Vararg{Bool}}}
        return new{D,T,S,G,SH,K,I,M}(
            inner,
            grid,
            species,
            identities,
            c,
            shape,
            charge_rtol,
            background_charge,
            mobile,
            dt,
            fast_dt,
            n_sub,
            variable_dt,
            coefficients,
            receiver,
            Threads.Atomic{Bool}(false),
            false,
            (zero(T), 0),
            variable_dt ? _empty_empic_radiation_phase(T) : nothing,
            _empty_empic_radiation_ledger(),
            _empty_empic_receiver(receiver),
        )
    end
end

function _radiating_empic_model(inner::EMPIC{D,T}) where {D,T}
    T in (Float32, Float64) && _boris_accuracy_mode() || throw(
        ArgumentError(
            "radiating EMPIC requires CPU Float32/64 nearest rounding and gradual underflow",
        ),
    )
    work = _empic_collection(inner)
    schedule = work.schedule
    inner.relativistic &&
        schedule isa
        Union{Nothing,_EMPICSpeciesSchedule,_EMPICEventSchedule,_EMPICCoupledSchedule} ||
        throw(ArgumentError("radiating EMPIC requires a supported relativistic collection"))
    work.neutrality === :require ||
        throw(ArgumentError("radiating EMPIC requires neutrality=:require"))
    inner.shape isa Union{NGP,CIC,TSC,PCS} ||
        throw(ArgumentError("radiating EMPIC requires NGP, CIC, TSC or PCS"))
    _require_finite_positive_real("radiating EMPIC c", inner.c, T)
    return work
end

function _radiating_empic_coefficient(K, q, mobile::Bool, ::Type{T}) where {T}
    K isa Real && isfinite(K) && _stored_nonnegative(K) ||
        throw(ArgumentError("radiation coefficients must be finite and nonnegative"))
    value = _require_finite_nonnegative_real("radiation coefficient", K, T)
    iszero(value) &&
        !_particle_stored_zero(K) &&
        throw(ArgumentError("positive radiation coefficients must survive precision conversion"))
    (!mobile || iszero(q)) &&
        !iszero(value) &&
        throw(ArgumentError("fixed and neutral populations require a zero radiation coefficient"))
    return value
end

function _radiating_empic_fast_interval(h::T, n_sub) where {T}
    fast = _require_resolved_dt("radiating EMPIC dt/n_sub", h / n_sub)
    fast > zero(T) || throw(ArgumentError("radiating EMPIC dt/n_sub must be positive"))
    return fast
end

function RadiatingEMPICStepper(
    inner::EMPIC{D,T},
    species::AbstractVector;
    dt::Real,
    radiation_coefficients::Union{Tuple,Vector},
    variable_dt::Bool = false,
    radiation_receiver = nothing,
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
    fast =
        work.schedule isa Union{_EMPICEventSchedule,_EMPICCoupledSchedule} ? zero(T) :
        _radiating_empic_fast_interval(h, inner.n_sub)
    length(radiation_coefficients) == length(species) ||
        throw(DimensionMismatch("radiating EMPIC needs one coefficient per population"))
    K = Tuple(
        _radiating_empic_coefficient(k, ps.q, mobile, T) for
        (k, ps, mobile) in zip(radiation_coefficients, species, work.mobile)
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
        inner.n0,
        Tuple(work.mobile),
        h,
        fast,
        inner.n_sub,
        variable_dt,
        K,
        _empic_receiver(radiation_receiver),
    )
    _validate_radiating_empic_binding(st, species)
    work.schedule isa _EMPICCoupledSchedule && _ec_bind_radiation!(inner, K)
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
        _empic_collection_schedule_arrays(work.schedule)...,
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
    inner.n_sub == st.n_sub || throw(ArgumentError("radiating EMPIC field substep count is fixed"))
    isequal(
        (inner.c, inner.shape, work.charge_rtol, inner.n0),
        (st.c, st.shape, st.charge_rtol, st.background_charge),
    ) || throw(ArgumentError("radiating EMPIC field configuration is fixed"))
    length(work.mobile) == length(st.mobile) &&
        all(i -> work.mobile[i] === st.mobile[i], eachindex(work.mobile)) ||
        throw(ArgumentError("radiating EMPIC population mobility is fixed"))
    _require_resolved_dt("radiating EMPIC dt", _require_finite_positive_real("dt", st.dt, T))
    _espic_validate_collection_type(species, st.grid)
    length(species) == length(st.species) == length(st.identities) == length(st.coefficients) ||
        throw(DimensionMismatch("radiating EMPIC population count is fixed"))
    for (i, ps) in enumerate(species)
        owner, count, q, m = st.identities[i]
        ps === owner && ps === st.species[i] && nparticles(ps) == count ||
            throw(ArgumentError("radiating EMPIC population order, owners and counts are fixed"))
        values &&
            !isequal((ps.q, ps.m), (q, m)) &&
            throw(ArgumentError("radiating EMPIC charges and masses are fixed"))
        K = st.coefficients[i]
        K isa T || throw(ArgumentError("radiating EMPIC requires grid-precision coefficients"))
        _radiating_empic_coefficient(K, q, st.mobile[i], T)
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

function _validate_radiating_empic_boundary(st; advancing = false)
    inner = st.inner
    work = _empic_collection(inner)
    st.initialized && work.initialized[] ||
        throw(ArgumentError("initialize radiating EMPIC before use"))
    _boris_accuracy_mode() ||
        throw(ArgumentError("radiating EMPIC requires nearest rounding and gradual underflow"))
    inner.n_sub == st.n_sub || throw(ArgumentError("radiating EMPIC field substep count is fixed"))
    _empic_collection_bound(work, st.species)
    _empic_collection_validate_phase(inner)
    isequal(st.source_clock, (inner.time[], inner.step[])) ||
        throw(ArgumentError("radiating EMPIC source and field clocks differ"))
    if work.schedule isa _EMPICCoupledSchedule
        _validate_radiating_coupled_source(
            st,
            work.schedule.phase,
            st.source_phase,
            st.ledger,
            inner.step[],
            inner.last_dt[],
        )
    else
        event = work.schedule isa _EMPICEventSchedule ? work.schedule.phase : nothing
        # Check that the requested step fits the field counter before
        # replaying the existing fixed clock. Observations need no next step.
        if event === nothing && advancing
            Base.checked_mul(Base.checked_add(inner.step[], 1), st.n_sub)
        end
        _validate_radiating_empic_source_phase(
            st,
            st.source_phase,
            inner.time[],
            inner.step[],
            inner.last_dt[],
            inner.last_sub_dt[],
            event,
            st.ledger,
        )
        if work.schedule isa _EMPICSpeciesSchedule
            _radiating_stride_history(st.n_sub, inner.last_dt[], work.schedule.last_species_dt)
        end
    end
    return _validate_empic_receiver(
        st,
        st.receiver_history,
        st.ledger,
        inner.step[],
        inner.last_dt[],
        inner.last_sub_dt[],
        st.source_phase,
    )
end

# A collection can replace n_sub, but this wrapper fixes it even when
# proposals change. An incoming interval must have been full / kicks for
# some divisor of that fixed count. Use the original division, since
# multiplying a rounded fast interval by a stride can give a different h.
function _radiating_has_stride(n_sub, full, h)
    (h == full || h == full / n_sub) && return true
    # Find the first kick count giving at most h.
    lo, hi = 2, n_sub
    while lo < hi
        mid = lo + (hi - lo) ÷ 2
        if full / mid > h
            lo = mid + 1
        else
            hi = mid
        end
    end
    # Many counts can round to the same Float32 duration. For each
    # distinct integer quotient, only its last count can divide n_sub.
    while lo < n_sub && full / lo == h
        stride = n_sub ÷ lo
        stride == 1 && break  # n_sub itself was checked above
        right = n_sub ÷ stride
        full / right == h || break
        iszero(n_sub % right) && return true
        lo = right + 1
    end
    return false
end

function _radiating_stride_history(n_sub, full, history)
    for h in history
        iszero(h) || _radiating_has_stride(n_sub, full, h) ||
            throw(ArgumentError("radiating EMPIC prior kick interval has no admissible stride"))
    end
    return nothing
end

function _radiating_coupled_source_phase(st, coupled)
    st.variable_dt || return nothing
    report = coupled.report
    report === nothing && return _empty_empic_radiation_phase(typeof(st.dt))
    return (
        public_before = report.public_before,
        exact_before = report.start,
        exact_after = report.finish,
    )
end

function _validate_radiating_coupled_source(st, coupled, phase, ledger, count, full)
    schedule = _empic_collection(st.inner).schedule
    isequal(schedule.radiation, st.coefficients) && isequal(ledger, coupled.radiation) ||
        throw(ArgumentError("radiating EMPIC full-time source configuration or ledger differs"))
    isequal(phase, _radiating_coupled_source_phase(st, coupled)) ||
        throw(ArgumentError("radiating EMPIC full-time source clock differs"))
    if !st.variable_dt && count > 0
        isequal(full, st.dt) && coupled.time == count * _exact_rational(st.dt) || throw(
            ArgumentError("radiating EMPIC full-time clock differs from its fixed macro phase"),
        )
    end
    return nothing
end

# The latest interval binds the *difference* of the two exact endpoints.
# Bind their origin as well. After one macro interval the saved duration
# determines every fast step, including the rounded public clock. For older
# histories, all fast durations are multiples of the minimum admitted quantum.
# Only the first clock addition is exact by construction. Each later addition
# contributes at most half the spacing at the final (largest) clock value.
function _radiating_prior_clock(start, before::T, count, n_sub) where {T}
    count == 1 && return true
    sum_fast = start / n_sub
    minimum_fast = 2 * floatmin(T)
    if count == 2
        first_fast = _from_exact(T, sum_fast)
        return isfinite(first_fast) &&
               first_fast >= minimum_fast &&
               _exact_rational(first_fast) == sum_fast &&
               isequal(before, _fixed_step_replayed_time(first_fast, n_sub))
    end
    additions = Base.checked_mul(count - 1, n_sub)
    bound = (additions - 1) * _exact_rational(eps(before))
    return sum_fast >= (count - 1) * _exact_rational(minimum_fast) &&
           isinteger(sum_fast / _exact_rational(eps(minimum_fast))) &&
           2 * abs(start - _exact_rational(before)) <= bound
end

function _validate_radiating_empic_variable_clock(
    st,
    phase,
    time::T,
    count,
    full,
    fast,
    event,
) where {T}
    phase isa _EMPICRadiationPhase{T} ||
        throw(ArgumentError("invalid variable radiating EMPIC phase"))
    if iszero(count)
        isequal(time, zero(T)) && isequal(phase, _empty_empic_radiation_phase(T)) ||
            throw(ArgumentError("variable radiating EMPIC phase must start at zero"))
        return nothing
    end
    before, start, finish = phase
    initial = count == 1
    isfinite(before) &&
        before < time &&
        (initial ? isequal(before, zero(T)) && iszero(start) : before > zero(T) && start > 0) &&
        finish > start &&
        ispow2(denominator(start)) &&
        ispow2(denominator(finish)) ||
        throw(ArgumentError("variable radiating EMPIC clock cannot match its accepted macro phase"))
    if event === nothing
        _radiating_prior_clock(start, before, count, st.n_sub) ||
            throw(ArgumentError("variable radiating EMPIC prior clock differs from its history"))
        isequal(fast, _radiating_empic_fast_interval(full, st.n_sub)) &&
            finish - start == st.n_sub * _exact_rational(fast) &&
            isequal(time, _fixed_step_replayed_time(fast, st.n_sub, before)) || throw(
            ArgumentError("variable radiating EMPIC phase differs from its actual field intervals"),
        )
    else
        isequal(before, event.report.public_before) &&
            start == event.report.start &&
            finish == event.time || throw(
            ArgumentError("variable radiating EMPIC phase differs from its exact event calendar"),
        )
    end
    return nothing
end

function _validate_radiating_empic_source_phase(st, phase, time, count, full, fast, event, ledger)
    _validate_empic_radiation_ledger(ledger, count, any(!iszero, st.coefficients))
    if st.variable_dt
        _validate_radiating_empic_variable_clock(st, phase, time, count, full, fast, event)
    else
        phase === nothing ||
            throw(ArgumentError("fixed radiating EMPIC has an unexpected variable clock"))
        count == 0 ||
            isequal(full, st.dt) ||
            throw(ArgumentError("radiating EMPIC requires its fixed macro timestep history"))
        if event === nothing
            count == 0 ||
                isequal(fast, st.fast_dt) ||
                throw(ArgumentError("radiating EMPIC requires its fixed field timestep history"))
            intervals = Base.checked_mul(count, st.n_sub)
            isequal(time, _fixed_step_replayed_time(st.fast_dt, intervals)) || throw(
                ArgumentError("radiating EMPIC time differs from the fixed field interval count"),
            )
        else
            event.time == count * _exact_rational(st.dt) || throw(
                ArgumentError("radiating EMPIC exact event time differs from its macro count"),
            )
        end
    end
    if event !== nothing &&
       count > 0 &&
       !any(kick -> !iszero(st.coefficients[kick.species]), event.report.kicks)
        ledger.last == _empty_empic_radiation_transfer() ||
            throw(ArgumentError("radiating EMPIC received drag work without an active due kick"))
    end
    return nothing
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
        history = _empty_empic_receiver(st.receiver)
        phase = st.variable_dt ? _empty_empic_radiation_phase(T) : nothing
        schedule = _empic_collection(st.inner).schedule
        if schedule isa _EMPICCoupledSchedule
            isequal(schedule.radiation, st.coefficients) ||
                throw(ArgumentError("radiating EMPIC full-time source coefficients changed"))
        end
        init_empic!(st.inner, st.species)
        st.source_clock = (zero(T), 0)
        st.source_phase = phase
        st.ledger = ledger
        st.receiver_history = history
        st.initialized = true
        return st
    finally
        st.busy[] = false
    end
end

"""Replace future species or full-time controller proposals at a completed radiation boundary."""
function set_empic_schedule!(
    st::RadiatingEMPICStepper;
    species_stride = nothing,
    species_dt = nothing,
    species_adaptive = nothing,
    species_dt_min = nothing,
    schedule_limits = nothing,
    event_budget = nothing,
    error_control = nothing,
)
    _acquire_radiating_empic!(st)
    try
        _validate_radiating_empic_binding(st, st.species)
        st.initialized && _validate_radiating_empic_boundary(st)
        schedule = _empic_collection(st.inner).schedule
        schedule isa Union{_EMPICSpeciesSchedule,_EMPICEventSchedule,_EMPICCoupledSchedule} ||
            throw(ArgumentError("radiating EMPIC proposal changes require a scheduled collection"))
        set_empic_schedule!(
            st.inner;
            n_sub = st.n_sub,
            species_stride,
            species_dt,
            species_adaptive,
            species_dt_min,
            schedule_limits,
            event_budget,
            error_control,
        )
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
    isempty(ps.weight) && return _empty_empic_radiation_transfer()
    constants = _radiation_constants(T, K, h, stage.c)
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
            after = _radiation_velocity(before, _radiation_plan(constants, E, B))
            all(
                c ->
                    abs(after[c]) <= abs(before[c]) &&
                        (iszero(after[c]) || signbit(after[c]) == signbit(before[c])),
                1:3,
            ) || throw(ArgumentError("radiating EMPIC drag must reduce each velocity magnitude"))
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

function _radiating_empic_evolve!(st, work, charges, h; post_kick = nothing)
    inner = st.inner
    if work.schedule isa _EMPICEventSchedule
        return _empic_event_advance!(inner, st.species, work, charges, h; post_kick)
    end
    count = Base.checked_add(inner.step[], 1)
    fast = isequal(h, st.dt) ? st.fast_dt : _radiating_empic_fast_interval(h, st.n_sub)
    time = _fixed_step_replayed_time(fast, st.n_sub, inner.time[])
    return _empic_collection_advance_candidate!(
        inner,
        st.species,
        work,
        charges,
        h,
        fast,
        time,
        count;
        post_kick,
    )
end

function _radiating_empic_candidate!(st, work, charges, h)
    initial = st.inner.step[] == 0
    transfer = Ref(_empty_empic_radiation_transfer())
    function post_kick(stage, ps, i, interval, index)
        K = st.coefficients[i]
        if !iszero(K)
            # The initial Lorentz prime backs up the momentum only. Radiation
            # starts at the input physical time, halfway through that kick.
            source_dt = initial && index == 1 ? interval / 2 : interval
            receipt = _empic_radiate_gathered!(stage, ps, source_dt, K)
            transfer[] = _add_empic_radiation(transfer[], receipt)
        end
        return nothing
    end
    _radiating_empic_evolve!(st, work, charges, h; post_kick)
    return transfer[]
end

# Prepare all exact source values while the nonlinear candidate is private.
# The controller publishes only after the receiver and source clock agree.
function _radiating_coupled_trial(st, phase, stage)
    source_phase = _radiating_coupled_source_phase(st, phase)
    ledger = phase.radiation
    time, count = stage.time[], stage.step[]
    full, fast = stage.last_dt[], stage.last_sub_dt[]
    _validate_radiating_coupled_source(st, phase, source_phase, ledger, count, full)
    history = _empic_receiver_trial(st, ledger, full, fast)
    return (; clock = (time, count), source_phase, ledger, history)
end

function _radiating_publish!(st, accepted)
    st.source_clock = accepted.clock
    st.source_phase = accepted.source_phase
    st.ledger = accepted.ledger
    st.receiver_history = accepted.history
    return st
end

function step!(
    st::RadiatingEMPICStepper{D,T},
    species::AbstractVector,
    dt::Real = st.dt,
) where {D,T}
    _acquire_radiating_empic!(st)
    try
        charges = _validate_radiating_empic_binding(st, species)
        _validate_radiating_empic_boundary(st; advancing = !iszero(dt))
        inner = st.inner
        _empic_collection_require_finite_fields(inner)
        h = _require_resolved_dt(
            "radiating EMPIC step!",
            _validated_nonnegative_dt(T, dt; name = "radiating EMPIC step!"),
        )
        iszero(h) &&
            !iszero(dt) &&
            throw(ArgumentError("nonzero radiating EMPIC dt must survive precision conversion"))
        iszero(h) ||
            st.variable_dt ||
            isequal(h, st.dt) ||
            throw(ArgumentError("radiating EMPIC requires its fixed timestep"))
        work = _empic_collection(inner)
        if work.schedule isa _EMPICCoupledSchedule
            _empic_coupled_step!(inner, st.species, h; radiation_owner = st)
            return st
        end
        iszero(h) && return st
        transfer = if all(iszero, st.coefficients)
            _radiating_empic_evolve!(st, work, charges, h)
            _empty_empic_radiation_transfer()
        else
            _radiating_empic_candidate!(st, work, charges, h)
        end
        ledger = (last = transfer, total = _add_empic_radiation(st.ledger.total, transfer))
        stage = work.stage
        time, count = stage.time[], stage.step[]
        fast = stage.last_sub_dt[]
        event = work.schedule isa _EMPICEventSchedule ? work.schedule.candidate : nothing
        phase = if st.variable_dt
            start = st.source_phase.exact_after
            elapsed = event === nothing ? st.n_sub * _exact_rational(fast) : _exact_rational(h)
            (
                public_before = st.source_clock[1],
                exact_before = start,
                exact_after = start + elapsed,
            )
        else
            nothing
        end
        _validate_radiating_empic_source_phase(st, phase, time, count, h, fast, event, ledger)
        history = _empic_receiver_trial(st, ledger, h, fast)
        accepted = (; clock = (time, count), source_phase = phase, ledger, history)
        _empic_collection_publish!(inner, work; particles = true)
        return _radiating_publish!(st, accepted)
    finally
        st.busy[] = false
    end
end

"Return the last and accumulated mechanical loss to the reduced radiation sink."
function radiation_ledger(st::RadiatingEMPICStepper)
    _acquire_radiating_empic!(st)
    try
        _validate_radiating_empic_boundary(st)
        return _radiating_ledger_snapshot(st)
    finally
        st.busy[] = false
    end
end

"""
    radiation_ledger(observer, state::RadiatingEMPICStepper)

Call `observer` with a detached snapshot of the latest completed source clock,
phase and radiation ledger. The state lock is released before observation.
An exception propagates to the caller and does not retry or undo a step.
"""
function radiation_ledger(observer, st::RadiatingEMPICStepper)
    _acquire_radiating_empic!(st)
    snapshot = try
        _validate_radiating_empic_boundary(st)
        (
            source_clock = st.source_clock,
            source_phase = deepcopy(st.source_phase),
            radiation = _radiating_ledger_snapshot(st),
        )
    finally
        st.busy[] = false
    end
    return observer(snapshot)
end

function electromagnetic_diagnostics(st::RadiatingEMPICStepper, species::AbstractVector)
    _acquire_radiating_empic!(st)
    try
        _validate_radiating_empic_binding(st, species)
        _validate_radiating_empic_boundary(st)
        diagnostic = electromagnetic_diagnostics(st.inner, st.species)
        source = (radiation = _radiating_ledger_snapshot(st), source_clock = st.source_clock)
        st.variable_dt && (source = merge(source, (source_phase = deepcopy(st.source_phase),)))
        return merge(diagnostic, source)
    finally
        st.busy[] = false
    end
end
