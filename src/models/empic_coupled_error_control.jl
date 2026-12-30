# Full-time coupled projected Euler/Heun control. Legacy half phases are separate.
const _EMPICCoupledQ = Rational{BigInt}
const _EC_CONTROL_KEYS = (
    :pair,
    :metric,
    :domain,
    :atol,
    :rtol,
    :h_min,
    :h_max,
    :max_trials,
    :max_force_evals,
    :max_deposits,
    :max_fft_calls,
    :max_report_cells,
)
const _EC_COST_KEYS = (:trials, :force_evals, :deposits, :fft_calls, :report_cells)
const _EC_PHASE_KEYS = (
    :time,
    :elapsed,
    :interval,
    :last,
    :next,
    :next_h,
    :initial_energy,
    :field_defect,
    :particle_defect,
    :coupling_defect,
    :admission_control,
    :costs,
    :report,
)
const _EMPICEndpointCoulombTransfer =
    @NamedTuple{energy::_EMPICCoupledQ, momentum::NTuple{3,_EMPICCoupledQ}}
const _EMPICEndpointCoulombLedger = @NamedTuple{
    previous::_EMPICEndpointCoulombTransfer,
    last::_EMPICEndpointCoulombTransfer,
    total::_EMPICEndpointCoulombTransfer,
}
function _ec_zero_coulomb()
    z = zero(_EMPICCoupledQ)
    return (energy = z, momentum = (z, z, z))
end
_ec_add_coulomb(a, b) = (energy = a.energy + b.energy, momentum = map(+, a.momentum, b.momentum))
_ec_coulomb_total(::Nothing) = _ec_zero_coulomb()
_ec_coulomb_total(ledger::_EMPICEndpointCoulombLedger) = ledger.total
function _ec_endpoint_coulomb_transfer(before, after, mobile)
    length(before) == length(after) == length(mobile) ||
        throw(DimensionMismatch("endpoint Coulomb species count differs"))
    energy = zero(_EMPICCoupledQ)
    momentum = (energy, energy, energy)
    for (a, b, active) in zip(before, after, mobile)
        _ec_identical(
            (a.x, a.weight, a.id, a.tag, a.q, a.m),
            (b.x, b.weight, b.id, b.tag, b.q, b.m),
        ) || throw(ArgumentError("endpoint Coulomb changed nonvelocity particle data"))
        _ec_identical(a.v, b.v) && continue
        active || throw(ArgumentError("endpoint Coulomb changed a fixed population's velocity"))
        # The weights and mass are unchanged. Sum both moments exactly before subtracting,
        # so even a transfer much smaller than either moment needs fractions only per species.
        mass = _exact_rational(a.m)
        old = _weighted_velocity_sum(a.weight, a.v)
        new = _weighted_velocity_sum(a.weight, b.v)
        momentum = map((p, u, v) -> p + mass * (v - u), momentum, old, new)
        before_square = _weighted_speed_square_sum(a.weight, a.v)
        after_square = _weighted_speed_square_sum(a.weight, b.v)
        energy += mass * (after_square - before_square) / 2
    end
    return (energy = energy, momentum = momentum)
end

struct _EMPICCoupledPhase{T}
    time::_EMPICCoupledQ
    elapsed::_EMPICCoupledQ
    interval::Vector{T}
    last::Vector{_EMPICCoupledQ}
    next::Vector{_EMPICCoupledQ}
    next_h::T
    initial_energy::_EMPICCoupledQ
    field_defect::_EMPICCoupledQ
    particle_defect::_EMPICCoupledQ
    coupling_defect::_EMPICCoupledQ
    admission_control::NamedTuple
    costs::NamedTuple
    report::Union{Nothing,NamedTuple}
    radiation::_EMPICRadiationLedger
    coulomb::Union{Nothing,_EMPICEndpointCoulombLedger}

    function _EMPICCoupledPhase{T}(
        time::_EMPICCoupledQ,
        elapsed::_EMPICCoupledQ,
        interval::Vector{T},
        last::Vector{_EMPICCoupledQ},
        next::Vector{_EMPICCoupledQ},
        next_h::T,
        initial_energy::_EMPICCoupledQ,
        field_defect::_EMPICCoupledQ,
        particle_defect::_EMPICCoupledQ,
        coupling_defect::_EMPICCoupledQ,
        admission_control::NamedTuple,
        costs::NamedTuple,
        report::Union{Nothing,NamedTuple},
        radiation::_EMPICRadiationLedger,
        coulomb::Union{Nothing,_EMPICEndpointCoulombLedger},
    ) where {T}
        return new{T}(
            time,
            elapsed,
            interval,
            last,
            next,
            next_h,
            initial_energy,
            field_defect,
            particle_defect,
            coupling_defect,
            admission_control,
            costs,
            report,
            radiation,
            coulomb,
        )
    end
end
mutable struct _EMPICCoupledSchedule{T}
    proposal::NamedTuple
    control::NamedTuple
    phase::_EMPICCoupledPhase{T}
    candidate::_EMPICCoupledPhase{T}
    shadow::Any
    candidate_shadow::Any
    signature::Union{Nothing,String}
    radiation::Union{Nothing,Tuple{Vararg{T}}}
    endpoint_coulomb::Bool
    busy::Threads.Atomic{Bool}
end
mutable struct _EMPICCoupledMeter
    control::NamedTuple
    trials::Int
    force_evals::Int
    deposits::Int
    fft_calls::Int
    report_cells::Int
    continuity::Union{Nothing,NamedTuple}
end

include("empic_ngp_smooth.jl")
include("empic_coupled_particles.jl")

struct _EMPICCoupledReject <: Exception
    reason::Symbol
    stage::Symbol
    species::Int
    particle::Int
    defect::Union{Nothing,_EMPICCoupledQ}
end
Base.showerror(io::IO, e::_EMPICCoupledReject) = print(
    io,
    "coupled trial rejected: ",
    e.reason,
    " at ",
    e.stage,
    " species=",
    e.species,
    " particle=",
    e.particle,
    " defect=",
    e.defect,
)
_ec_q(x) = x isa _EMPICCoupledQ && denominator(x) > 0
function _ec_identical(left, right)
    typeof(left) === typeof(right) || return false
    if left isa NamedTuple || left isa Tuple
        return length(left) == length(right) &&
               all(pair -> _ec_identical(pair[1], pair[2]), zip(left, right))
    elseif left isa AbstractArray && right isa AbstractArray
        # At a checkpoint boundary one side can be an untyped value.
        # Establish both array interfaces before querying their axes.
        left isa AbstractArray{<:Number} &&
            isconcretetype(eltype(left)) &&
            return isequal(left, right)
        return axes(left) == axes(right) &&
               all(pair -> _ec_identical(pair[1], pair[2]), zip(left, right))
    end
    return isequal(left, right)
end
_ec_zero_costs() = (trials = 0, force_evals = 0, deposits = 0, fft_calls = 0, report_cells = 0)
_ec_meter(control) = _EMPICCoupledMeter(control, 0, 0, 0, 0, 0, nothing)
_ec_costs(m::_EMPICCoupledMeter) =
    NamedTuple{_EC_COST_KEYS}(Tuple(getfield(m, k) for k in _EC_COST_KEYS))
function _ec_costs_check(costs)
    costs isa NamedTuple &&
        keys(costs) == _EC_COST_KEYS &&
        all(x -> x isa Int && x >= 0, values(costs)) ||
        throw(ArgumentError("coupled cost layout differs"))
    return nothing
end
# The seed solve and its admission each deposit the entire population once.
_ec_seed_work(costs, deposits) =
    iszero(costs.trials) &&
    iszero(costs.force_evals) &&
    iszero(costs.report_cells) &&
    costs.deposits == deposits

function _ec_seed_transforms(es, control, seed, admission)
    # In range recovery the original seed fields affect the transform count.
    # Otherwise the two projections use 7 + 6 and initialization adds either
    # a planar Poisson solve or a vector Gauss projection.
    _ec_extended_range(control) && return admission <= seed
    return admission == 13 && seed == admission + (es isa EMPIC1D ? 2 : 7)
end

function _ec_prior_work(es, species, r)
    steps, prior, admission = widen(r.step_before), r.cost_before, r.admission_costs
    # The most recent execution is counted in full by the next admission.
    # Before that execution, each older step ran, verified and replayed at
    # least one accepted trial. The recent step also verified its own trial.
    remaining = 3 * (steps - 1) + 1
    admission.trials > 0 && prior.trials - admission.trials >= remaining ||
        throw(ArgumentError("coupled prior trial counters differ"))
    count = _ec_count_particles(species)
    mobile = _ec_count_particles(species, es.collection.mobile)
    # One accepted trial deposits three charges and two currents. A refusal
    # can stop after the opening charge, before the first force evaluation.
    deposits = 3count + (es isa EMPIC1D ? 4 : 6) * mobile
    # Each step also checks the old and new endpoints. Subtracting the
    # admission removes one of those checks. The seed had two charge
    # deposits and a constraint check. Each accepted trial checks both
    # branches. Only the native transforms have a fixed count per check.
    if !_ec_extended_range(r.control)
        admission.fft_calls >= 3 * 13 &&
            prior.fft_calls - admission.fft_calls >= 2 * 13 * (steps + remaining) ||
            throw(ArgumentError("coupled prior work counters differ"))
    end
    # Each additional trial at least deposits the opening charge. At
    # most it deposits all three densities and both currents. A nominal
    # decision can visit each mobile marker once per accepted interval.
    other_trials = prior.trials - admission.trials
    endpoints = (2 * steps + 1) * count
    minimum_visits = endpoints + remaining * deposits + (other_trials - remaining) * count
    maximum_visits = endpoints + widemul(other_trials, deposits)
    2mobile <= admission.force_evals <= widemul(admission.trials, 2mobile) &&
        widemul(admission.trials, count) + deposits <=
        admission.deposits <=
        count + widemul(admission.trials, deposits) &&
        prior.fft_calls >= admission.fft_calls &&
        (2 * remaining + 1) * mobile <=
        prior.force_evals - admission.force_evals <=
        widemul(other_trials, 3mobile) &&
        minimum_visits <= prior.deposits - admission.deposits <= maximum_visits &&
        prior.report_cells - admission.trials >= 6 * steps * length(species) + steps - 1 ||
        throw(ArgumentError("coupled prior work counters differ"))
    return nothing
end
_ec_cost_add(a, b) = NamedTuple{_EC_COST_KEYS}(
    Tuple(Base.checked_add(getproperty(a, k), getproperty(b, k)) for k in _EC_COST_KEYS),
)
_ec_cost_sub(a, b) =
    NamedTuple{_EC_COST_KEYS}(Tuple(getproperty(a, k) - getproperty(b, k) for k in _EC_COST_KEYS))
function _ec_charge!(meter::_EMPICCoupledMeter, role::Symbol, count::Int)
    count >= 0 || throw(ArgumentError("coupled work charge must be nonnegative"))
    role in _EC_COST_KEYS || throw(ArgumentError("unknown coupled work role"))
    limit = getproperty(meter.control, Symbol("max_", role))::Int
    next = Base.checked_add(getfield(meter, role)::Int, count)
    next <= limit ||
        throw(ArgumentError("coupled $(role) work budget exhausted: required=$next, cap=$limit"))
    setfield!(meter, role, next)
    return nothing
end
_empic_fft_charge!(meter::_EMPICCoupledMeter, count::Int) = _ec_charge!(meter, :fft_calls, count)
_ec_integer_range(control) = get(control, :extended_spectral_range, false) === :integer_fft_v1
_ec_extended_range(control) =
    get(control, :extended_spectral_range, false) === true || _ec_integer_range(control)
_ec_population_tolerances(control) =
    any(value -> value isa Tuple, (control.atol.x, control.atol.v, control.rtol.x, control.rtol.v))
_ec_iterated_maxwell(control) = control.pair === :projected_euler_heun_icn_v1
_ec_recover_horizon(control) = get(control, :event_growth, nothing) === :recover_horizon_v1
_ec_stable_projection(control) = get(control, :source_projection, nothing) === :stable_v1

function _ec_checkpoint_version(control)
    cubic = control.domain === :pcs_continuous_v1
    layout = Int(_ec_population_tolerances(control)) + 2 * Int(cubic)
    # Each of the original 32 layouts has a separate cancellation-aware
    # counterpart. Neither policy can replay a trial of the other.
    offset = _ec_stable_projection(control) ? 32 : 0
    _ec_fixed_radix(control) && return offset + 28 + layout + 4 * Int(_ec_iterated_maxwell(control))
    # The extra Maxwell correction changes both the operator and its receipts.
    # Keep the same twelve tolerance, shape and FFT choices within each pair.
    offset += _ec_iterated_maxwell(control) ? 12 : 0
    _ec_integer_range(control) && return offset + 12 + layout
    return offset + 4 + Int(_ec_extended_range(control)) + 2 * layout
end

_ec_same_control_policy(a, b) = _ec_checkpoint_version(a) == _ec_checkpoint_version(b)
_empic_extended_range(meter::_EMPICCoupledMeter) = _ec_extended_range(meter.control)
_empic_integer_range(meter::_EMPICCoupledMeter) = _ec_integer_range(meter.control)
_empic_stable_projection(meter::_EMPICCoupledMeter) = _ec_stable_projection(meter.control)
function _empic_continuity_observe!(meter::_EMPICCoupledMeter, absolute, scale)
    meter.continuity =
        isfinite(absolute) && isfinite(scale) ?
        (absolute = _exact_rational(absolute), scale = _exact_rational(scale)) : nothing
    return nothing
end
_ec_reject(reason, stage, s = 0, p = 0, defect = nothing) =
    throw(_EMPICCoupledReject(reason, stage, s, p, defect))
function _ec_mode(::Type{T}) where {T}
    rounding(T) === RoundNearest && rounding(Float64) === RoundNearest && !get_zero_subnormals() ||
        throw(ArgumentError("coupled control requires nearest rounding and gradual underflow"))
    return nothing
end
function _ec_tolerance(value, ::Type{T}, relative::Bool) where {T}
    name = relative ? "coupled relative tolerance" : "coupled absolute tolerance"
    result = _empic_event_scalar(name, value, T)
    if relative
        _stored_nonnegative(result) && result < one(T) ||
            throw(ArgumentError("coupled relative tolerances must be in [0,1)"))
    else
        _stored_positive(result) ||
            throw(ArgumentError("coupled absolute tolerances must be positive"))
    end
    return result
end

_ec_shape_domain(::Union{CIC,TSC}) = :cic_tsc_continuous_v1
_ec_shape_domain(::PCS) = :pcs_continuous_v1
_ec_continuous_domain(domain) = domain in (:cic_tsc_continuous_v1, :pcs_continuous_v1)

function _ec_tolerance_roles(record, ::Type{T}, domain, relative) where {T}
    roles = (:x, :v, :E, :B, :clock)
    record isa NamedTuple && keys(record) == roles ||
        throw(ArgumentError("coupled tolerances require x/v/E/B/clock roles"))
    tolerances = map(roles) do role
        value = getproperty(record, role)
        if value isa Tuple
            _ec_continuous_domain(domain) && role in (:x, :v) && !isempty(value) || throw(
                ArgumentError(
                    "coupled tolerance tuples require continuous x/v roles and at least one species",
                ),
            )
            return map(v -> _ec_tolerance(v, T, relative), value)
        end
        return _ec_tolerance(value, T, relative)
    end
    return NamedTuple{roles}(tolerances)
end

function _ec_check_population_tolerances(control, count)
    for record in (control.atol, control.rtol), value in (record.x, record.v)
        if value isa Tuple && length(value) != count
            throw(
                DimensionMismatch(
                    "coupled particle tolerance tuples require one entry per ordered population",
                ),
            )
        end
    end
    return nothing
end

_ec_species_tolerance(value::Real, species) = value
_ec_species_tolerance(value::Tuple, species) = value[species]

function _ec_control(proposal, ::Type{T}, domain::Symbol = :cic_tsc_continuous_v1) where {T}
    proposal isa NamedTuple ||
        throw(ArgumentError("coupled error_control requires the closed projected-pair proposal"))
    stable =
        _ec_continuous_domain(domain) &&
        _ec_stable_projection(proposal) &&
        last(keys(proposal)) === :source_projection
    options = stable ? Base.front(keys(proposal)) : keys(proposal)
    extended =
        options == (_EC_CONTROL_KEYS..., :extended_spectral_range) &&
        _ec_continuous_domain(domain) &&
        _ec_extended_range(proposal)
    radix =
        options == (_EC_CONTROL_KEYS..., :spectral_plan) &&
        _ec_continuous_domain(domain) &&
        _ec_fixed_radix(proposal)
    recover =
        domain === :ngp_planar_one_sided_v1 &&
        keys(proposal) == (_EC_CONTROL_KEYS..., :event_growth) &&
        _ec_recover_horizon(proposal)
    (options == _EC_CONTROL_KEYS || extended || recover || radix) ||
        throw(ArgumentError("coupled error_control requires a supported projected-pair proposal"))
    (
            proposal.pair === :projected_euler_heun_v1 ||
            (_ec_continuous_domain(domain) && _ec_iterated_maxwell(proposal))
        ) &&
        proposal.metric === :component_max_v1 &&
        proposal.domain === domain || throw(ArgumentError("unsupported coupled pair/metric/domain"))
    atols = _ec_tolerance_roles(proposal.atol, T, domain, false)
    rtols = _ec_tolerance_roles(proposal.rtol, T, domain, true)
    minimum = _empic_event_scalar("coupled h_min", proposal.h_min, T)
    maximum = _empic_event_scalar("coupled h_max", proposal.h_max, T)
    0 < minimum <= maximum ||
        throw(ArgumentError("coupled interval bounds must be positive and ordered"))
    _require_resolved_dt("coupled h_min", minimum, proposal.h_min)
    _require_resolved_dt("coupled h_max", maximum, proposal.h_max)
    names = (:max_trials, :max_force_evals, :max_deposits, :max_fft_calls, :max_report_cells)
    limits = NamedTuple{names}(
        map(names) do name
            v = getproperty(proposal, name)
            v isa Integer && !(v isa Bool) && 1 <= v <= typemax(Int) ||
                throw(ArgumentError("coupled work caps must be positive fitting Int values"))
            Int(v)
        end,
    )
    control = merge(
        (
            pair = proposal.pair,
            metric = proposal.metric,
            domain = proposal.domain,
            atol = atols,
            rtol = rtols,
            h_min = minimum,
            h_max = maximum,
        ),
        limits,
    )
    recover && return merge(control, (event_growth = proposal.event_growth,))
    selected = if radix
        merge(control, (spectral_plan = proposal.spectral_plan,))
    elseif extended
        merge(control, (extended_spectral_range = proposal.extended_spectral_range,))
    else
        control
    end
    return stable ? merge(selected, (source_projection = :stable_v1,)) : selected
end
function _ec_zero_phase(
    ::Type{T},
    count,
    control;
    energy = zero(_EMPICCoupledQ),
    costs = _ec_zero_costs(),
) where {T}
    z = zero(_EMPICCoupledQ)
    return _EMPICCoupledPhase{T}(
        z,
        z,
        zeros(T, count),
        fill(z, count),
        fill(z, count),
        control.h_max,
        energy,
        z,
        z,
        z,
        control,
        costs,
        nothing,
        _empty_empic_radiation_ledger(),
        nothing,
    )
end
function _empic_coupled_schedule(
    mobile,
    ns,
    stride,
    cap,
    adaptive,
    minimum,
    limits,
    budget,
    ::Type{T},
    control,
    shape,
) where {T}
    cap === nothing && throw(
        ArgumentError("coupled error control requires species_dt and event_budget at construction"),
    )
    stride === nothing || throw(ArgumentError("coupled control cannot use species_stride"))
    proposal = _empic_event_proposal(mobile, cap, adaptive, minimum, limits, budget, T)
    ns <= proposal.budget ||
        throw(ArgumentError("base field partition exceeds coupled event budget"))
    closed = _ec_control(control, T, _ec_shape_domain(shape))
    _ec_check_population_tolerances(closed, length(mobile))
    phase = _ec_zero_phase(T, length(mobile), closed)
    return _EMPICCoupledSchedule{T}(
        proposal,
        closed,
        phase,
        _ec_zero_phase(T, length(mobile), closed),
        nothing,
        nothing,
        nothing,
        nothing,
        false,
        Threads.Atomic{Bool}(false),
    )
end
_empic_coupled_bind!(es, schedule) = nothing
function _ec_spectral_signature(g)
    expected = SpectralOperators._fourier_metadata(g.n, g.L)
    for role in (:n, :L, :dx, :midx, :kfull, :ik, :kvec)
        isequal(getproperty(g, role), getproperty(expected, role)) ||
            throw(ArgumentError("coupled Fourier metadata is not canonical"))
    end
    bytes = UInt8[]
    for vector in
        (collect(g.n), collect(g.L), collect(g.dx), g.midx..., g.kfull..., g.ik..., g.kvec...)
        append!(bytes, reinterpret(UInt8, vector))
    end
    _ec_radix_grid(g) && append!(bytes, codeunits(_ec_radix_signature(g)))
    return bytes2hex(SHA.sha256(bytes))
end
function _empic_coupled_bind!(es, schedule::_EMPICCoupledSchedule)
    schedule.signature = _ec_spectral_signature(es.g)
    return nothing
end
function _ec_acquire(schedule)
    Threads.atomic_cas!(schedule.busy, false, true) == false ||
        throw(ArgumentError("coupled EMPIC already has an active operation"))
    return nothing
end
_ec_release(schedule) = (Threads.atomic_xchg!(schedule.busy, false); nothing)
# A caller can supply a view of the owner list or a lazy population vector.
# Resolve membership under the lock, before any publication, and retain the
# particle identities throughout validation, replay and copying.
function _ec_members(es, species)
    _espic_validate_collection_type(species, es.g)
    length(species) == length(es.collection.mobile) ||
        throw(ArgumentError("electromagnetic population count must match mobility flags"))
    species isa Vector && !Base.mightalias(species, es.collection.owners) && return species
    members = Vector{eltype(species)}(undef, length(species))
    copyto!(members, species)
    return members
end
function _ec_copy_fields(fields)
    return NamedTuple{keys(fields)}(map(v -> v isa Tuple ? map(copy, v) : copy(v), values(fields)))
end
function _ec_copy_species(species, ::Val{D}, ::Type{T}) where {D,T}
    result = _ElectrostaticHostParticle{D,T}[]
    _pic_prepare_species_stages!(result, species)
    return result
end
function _ec_new_stage(
    es::EMPIC{D,T};
    c = es.c,
    shape = es.shape,
    relativistic = es.relativistic,
    n_sub = es.n_sub,
) where {D,T}
    return _new_empic_state(es.g, 0, es.n0, c, shape, relativistic, false, one(T), n_sub, nothing)
end
function _ec_new_stage(
    es::EMPIC1D{T};
    c = es.c,
    shape = es.shape,
    relativistic = es.relativistic,
    n_sub = es.n_sub,
) where {T}
    return _new_empic1d_state(es.g, 0, es.n0, c, shape, relativistic, false, one(T), n_sub, nothing)
end
function _ec_restore_fields!(stage::EMPIC, fields::NamedTuple)
    _copy_checkpoint_fields!(_empic_event_fields(stage), fields)
    return stage
end
function _ec_restore_fields!(stage::EMPIC1D, fields::NamedTuple)
    _copy_checkpoint_fields!(_empic_event_fields(stage), fields)
    return stage
end
function _ec_snapshot(stage, species)
    return (
        species = NamedTuple[deepcopy(_checkpoint_particle_state(ps)) for ps in species],
        fields = _ec_copy_fields(_empic_event_fields(stage)),
    )
end
_ec_snapshot_populations(record, ::Val{D}, ::Type{T}) where {D,T} =
    _ElectrostaticHostParticle{D,T}[_checkpoint_species(ps, Val(D), T) for ps in record.species]
function _ec_energy(stage, species)
    U = _empic_event_energy(stage)
    K = if stage.relativistic
        value = first(_relativistic_particle_moments(species, stage.c))
        isfinite(value) ||
            throw(ArgumentError("coupled reported relativistic kinetic energy is nonfinite"))
        _exact_rational(value)
    else
        _kinetic_energy_rational(species)
    end
    return K, U
end
function _ec_count_particles(species, mobile = nothing)
    count = 0
    for (i, ps) in enumerate(species)
        mobile === nothing || mobile[i] || continue
        count = Base.checked_add(count, nparticles(ps))
    end
    return count
end
function _ec_source!(
    rho,
    stage::Union{EMPIC,EMPIC1D},
    species::AbstractVector,
    target,
    meter::_EMPICCoupledMeter,
)
    _ec_charge!(meter, :deposits, _ec_count_particles(species))
    # Accepted controller histories replay their original stage arithmetic.
    return _empic_charge_sum!(
        rho,
        stage.ne,
        species,
        stage.g,
        stage.shape,
        stage.n0,
        target;
        cancellation = _empic_stable_projection(meter),
    )
end
# A neutral drifting pair can leave a false transverse or mean current
# before the Fourier correction. Accumulate the signed contributions
# together. The fused kernel's charge slot is scratch, since the physical
# charge also includes fixed populations and the background.
function _ec_stable_current!(stage::EMPIC{D,T}, species, mobile) where {D,T}
    sums = ntuple(_ -> similar(stage.ne, _EMPICCoupledQ), Val(4))
    _charged_moments!(
        (k, x) -> k == 1 ? zero(T) : _from_exact(T, x),
        Returns(1),
        (stage.ne, stage.Jraw...),
        sums,
        view(species, mobile),
        stage.g,
        stage.shape,
        Val(:periodic),
        (prod(_exact_rational, stage.g.dx),),
    )
    all(a -> all(isfinite, a), stage.Jraw) ||
        throw(ArgumentError("electromagnetic deposited current exceeds numeric range"))
    return stage.Jraw
end
function _ec_current!(stage::EMPIC, species, mobile, meter)
    _ec_charge!(meter, :deposits, Base.checked_mul(3, _ec_count_particles(species, mobile)))
    if _empic_stable_projection(meter)
        _ec_stable_current!(stage, species, mobile)
    else
        midpoints = [map(_ -> eltype(stage.rho_n)[], ps.x) for ps in species]
        _empic_current_sum!(
            stage.Jraw,
            (work = stage.worke, density = stage.ne),
            species,
            midpoints,
            mobile,
            stage.g,
            stage.shape,
            Val(:stored_positions),
        )
    end
    return (current = map(copy, stage.Jraw), dc = nothing)
end
function _ec_current!(stage::EMPIC1D{T}, species, mobile, meter) where {T}
    _ec_charge!(meter, :deposits, Base.checked_mul(2, _ec_count_particles(species, mobile)))
    Jy = similar(stage.Jy)
    _empic_exact_current_sum!(
        Jy,
        species,
        fill(nothing, length(species)),
        mobile,
        stage.g,
        stage.shape,
        2,
        Val(:stored_positions),
    )
    all(isfinite, Jy) || throw(ArgumentError("coupled raw transverse current is nonfinite"))
    dc = if _empic_stable_projection(meter)
        exact = zero(_EMPICCoupledQ)
        for (i, ps) in enumerate(species)
            mobile[i] || continue
            exact += _exact_species_Jx0(ps, stage.g.L[1])
        end
        _from_exact(T, exact)
    else
        _empic1d_collection_Jx0(stage, (staged = species, mobile = mobile))
    end
    isfinite(dc) || throw(ArgumentError("coupled mean current is nonfinite"))
    return (current = (Jy,), dc = dc)
end
function _ec_average_current(a, b, ::Type{T}) where {T}
    current = map(a.current, b.current) do left, right
        map((x, y) -> _from_exact(T, (_exact_rational(x) + _exact_rational(y)) / 2), left, right)
    end
    if a.dc === nothing
        b.dc === nothing || throw(ArgumentError("coupled branch current layouts differ"))
        all(x -> all(isfinite, x), current) ||
            throw(ArgumentError("coupled averaged current is nonfinite"))
        return (current = current, dc = nothing)
    end
    b.dc === nothing && throw(ArgumentError("coupled branch current layouts differ"))
    dc = _from_exact(T, (_exact_rational(a.dc) + _exact_rational(b.dc)) / 2)
    all(x -> all(isfinite, x), current) && isfinite(dc) ||
        throw(ArgumentError("coupled averaged current is nonfinite"))
    return (current = current, dc = dc)
end
function _ec_correct!(stage::EMPIC, raw, h, meter, which)
    foreach(copyto!, stage.Jraw, raw.current)
    _empic_correct_current!(stage.J, stage.Jraw, stage.rho_n, stage.rho_np1, stage.g, h, meter)
    all(a -> all(isfinite, a), stage.J) || _ec_reject(:nonfinite_current, which)
    return nothing
end
function _ec_correct!(stage::EMPIC1D, raw, h, meter, which)
    copyto!(stage.Jy, only(raw.current))
    _zero_nyquist_mode!(stage.Jy)
    _esirkepov_Jx!(stage, raw.dc, h, meter)
    all(a -> all(isfinite, a), (stage.Jx, stage.Jy)) || _ec_reject(:nonfinite_current, which)
    return nothing
end
function _ec_force!(
    stage,
    species,
    mobile,
    H,
    meter,
    radiation = nothing;
    owners = nothing,
    compact = false,
)
    rows = Union{Nothing,NamedTuple}[]
    for (i, ps) in enumerate(species)
        if !mobile[i]
            push!(rows, nothing)
            continue
        end
        _ec_charge!(meter, :force_evals, nparticles(ps))
        if owners === nothing
            _empic_collection_gather!(stage, ps; initial = true)
        else
            _empic1d_ngp_gather!(stage, ps, owners[i])
        end
        T = eltype(ps)
        E, B = if stage isa EMPIC
            map(copy, stage.Ep), map(copy, stage.Bp)
        else
            (
                (copy(stage.Exp), copy(stage.Eyp), zeros(T, nparticles(ps))),
                (zeros(T, nparticles(ps)), zeros(T, nparticles(ps)), copy(stage.Bzp)),
            )
        end
        all(a -> all(isfinite, a), (E..., B...)) || _ec_reject(:nonfinite_gather, :force, i)
        if compact
            push!(rows, (E = E, B = B))
            continue
        end
        factor = _validated_boris_factor(ps)
        coefficient = radiation === nothing ? nothing : radiation[i]
        if coefficient === nothing || iszero(coefficient)
            increments = _ec_increments(stage, ps, factor, E, B, H)
            row = (E = E, B = B, increments = increments)
            if radiation !== nothing
                row = merge(row, (radiation = _empty_empic_radiation_transfer(),))
            end
            push!(rows, row)
            continue
        end

        increments = Vector{NamedTuple}(undef, nparticles(ps))
        transfer = _empty_empic_radiation_transfer()
        mass = _exact_rational(ps.m)
        for p in eachindex(ps.weight)
            packet = _em_lorentz_scaled_parts(
                ntuple(c -> ps.v[c][p], 3),
                ntuple(c -> E[c][p], 3),
                ntuple(c -> B[c][p], 3),
                factor,
                H,
                stage.c,
                Val(true);
                radiation = coefficient,
            )
            increment = get(packet, :packet, nothing)
            loss = get(packet, :transfer, nothing)
            increment isa NamedTuple && loss isa _EMPICRadiationTransfer ||
                throw(ArgumentError("coupled radiating force lacks its momentum and work packet"))
            increments[p] = increment::NamedTuple
            if !iszero(ps.weight[p])
                weight = mass * _exact_rational(ps.weight[p])
                transfer = _add_empic_radiation(
                    transfer,
                    (
                        energy = weight * loss.energy,
                        momentum = map(value -> weight * value, loss.momentum),
                    ),
                )
            end
        end
        push!(rows, (E = E, B = B, increments = increments, radiation = transfer))
    end
    return rows
end
function _ec_parts(derivative, parts)
    if parts === nothing
        all(isfinite, derivative) || _ec_reject(:nonfinite_derivative, :field)
        return [(copy(derivative), one(_EMPICCoupledQ))]
    end
    all(pair -> all(isfinite, first(pair)), parts) || _ec_reject(:nonfinite_derivative, :field)
    return [(copy(array), scale) for (array, scale) in parts]
end
function _ec_derivatives!(stage::EMPIC, meter)
    ep = _em_curl_parts!(stage.curlE, stage.E, stage.g, meter)
    bp = _em_curl_parts!(stage.curlB, stage.B, stage.g, meter)
    return (
        electric = ntuple(c -> _ec_parts(stage.curlE[c], ep === nothing ? nothing : ep[c]), 3),
        magnetic = ntuple(c -> _ec_parts(stage.curlB[c], bp === nothing ? nothing : bp[c]), 3),
    )
end
function _ec_derivatives!(stage::EMPIC1D{T}, meter) where {T}
    ep = _em_derivative_parts!(stage.dEy, stage.Ey, stage.g, 1, meter)
    bp = _em_derivative_parts!(stage.dBz, stage.Bz, stage.g, 1, meter)
    electric = (_ec_parts(stage.dEy, ep),)
    transverse = [(array, -scale) for (array, scale) in _ec_parts(stage.dBz, bp)]
    longitudinal = Tuple{Array{T,1},_EMPICCoupledQ}[]
    return (electric = electric, magnetic = (longitudinal, transverse))
end
function _ec_cut_receipt(x, y, L, dx, shape)
    Q = _exact_rational
    period = Q(L)
    spacing = Q(dx)
    iszero(y - x) && return (direction = 0, seam = false, segments = ())
    direction = y > x ? 1 : -1
    parameters = _EMPICCoupledQ[0, 1]
    first_plane = ceil(BigInt, min(x, y) / period)
    last_plane = floor(BigInt, max(x, y) / period)
    last_plane - first_plane <= 1 ||
        throw(ArgumentError("coupled branch crossed its admitted travel range"))
    for plane = first_plane:last_plane
        boundary = plane * period
        theta = (boundary - x) / (y - x)
        0 < theta < 1 && push!(parameters, theta)
    end
    sort!(unique!(parameters))
    # CIC and PCS change their lower anchor at integer cell coordinates.
    # TSC and the planar nearest-node chart change at half integers.
    offset = shape isa Union{CIC,PCS} ? zero(_EMPICCoupledQ) : BigInt(1) // BigInt(2)
    pieces = NamedTuple[]
    for j = 1:length(parameters)-1
        a, b = parameters[j], parameters[j+1]
        tile = floor(BigInt, (x + (a + b) * (y - x) / 2) / period)
        left = x + a * (y - x) - tile * period
        right = x + b * (y - x) - tile * period
        first = ceil(BigInt, min(left, right) / spacing - offset)
        last = floor(BigInt, max(left, right) / spacing - offset)
        push!(
            pieces,
            (
                tile = tile,
                start = left,
                finish = right,
                first = first,
                last = last,
                offset = offset,
            ),
        )
    end
    return (
        direction = direction,
        seam = floor(BigInt, x / period) != floor(BigInt, y / period),
        segments = Tuple(pieces),
    )
end
function _ec_stencil_receipt(ps, g, shape)
    D = length(g.n)
    return [
        ntuple(d -> begin
            coordinate = _particle_cell_position(ps, g, d, p)
            base, weights = _particle_stencil(shape, ps, g, d, p)
            (coordinate = coordinate, base = base, weights = weights)
        end, D) for p in eachindex(ps.weight)
    ]
end
function _ec_particle_branch!(
    destination,
    origin,
    euler,
    forces0,
    forces1,
    stage::Union{EMPIC,EMPIC1D},
    mobile,
    h,
    which,
)
    T = eltype(stage.rho_n)
    D = length(stage.g.n)
    H = _exact_rational(h)
    rows = Union{Nothing,NamedTuple}[]
    for (s, (before, after)) in enumerate(zip(origin, destination))
        if !mobile[s]
            push!(rows, nothing)
            continue
        end
        n = nparticles(before)
        force0 = forces0[s]
        force0 === nothing && throw(ArgumentError("coupled mobile species lacks its force row"))
        ideal = ntuple(_ -> Vector{_EMPICCoupledQ}(undef, n), D)
        lifted = ntuple(_ -> Vector{_EMPICCoupledQ}(undef, n), D)
        winding = ntuple(_ -> Vector{BigInt}(undef, n), D)
        defect = ntuple(_ -> Vector{_EMPICCoupledQ}(undef, n), D)
        wrapped = ntuple(_ -> Vector{T}(undef, n), D)
        cuts = Vector{NTuple{D,NamedTuple}}(undef, n)
        for p in eachindex(before.weight)
            v0 = ntuple(c -> before.v[c][p], 3)
            p1 = if forces1 === nothing
                nothing
            else
                force1 = forces1[s]
                force1 === nothing &&
                    throw(ArgumentError("coupled mobile species lacks its trial force row"))
                force1.increments[p]
            end
            output = _em_lorentz_pair_output(v0, force0.increments[p], p1, Val(stage.relativistic))
            all(isfinite, output) || _ec_reject(:nonfinite_velocity, which, s, p)
            stage.relativistic &&
                !_supported_relativistic_output(output, stage.c) &&
                _ec_reject(:unsupported_velocity, which, s, p)
            for c = 1:3
                after.v[c][p] = output[c]
            end
            for d = 1:D
                x = _exact_rational(before.x[d][p])
                velocity = if forces1 === nothing
                    _exact_rational(v0[d])
                else
                    euler === nothing && throw(
                        ArgumentError("coupled high particle branch requires a Euler stage"),
                    )
                    (_exact_rational(v0[d]) + _exact_rational(euler[s].v[d][p])) / 2
                end
                target = _particle_coordinate(x, velocity, H)
                represented = _periodic_represented_lift(target, stage.g.L[d])
                bound = _exact_rational(stage.g.L[d]) / 4
                max(abs(target - x), abs(represented.lifted - x)) < bound || _ec_reject(
                    :travel,
                    which,
                    s,
                    p,
                    max(abs(target - x), abs(represented.lifted - x)) / bound,
                )
                after.x[d][p] = represented.wrapped
                ideal[d][p], lifted[d][p] = target, represented.lifted
                winding[d][p], defect[d][p], wrapped[d][p] =
                    represented.winding, represented.defect, represented.wrapped
            end
            cuts[p] = ntuple(
                d -> _ec_cut_receipt(
                    _exact_rational(before.x[d][p]),
                    lifted[d][p],
                    stage.g.L[d],
                    stage.g.dx[d],
                    stage.shape,
                ),
                D,
            )
        end
        push!(
            rows,
            (
                ideal = ideal,
                lifted = lifted,
                winding = winding,
                defect = defect,
                wrapped = wrapped,
                cuts = cuts,
                stencil = _ec_stencil_receipt(after, stage.g, stage.shape),
            ),
        )
    end
    return rows
end
function _ec_constraint(stage::Union{EMPIC,EMPIC1D}, meter::_EMPICCoupledMeter)
    T = eltype(stage.rho_n)
    E = stage isa EMPIC ? stage.E : (stage.Ex, stage.Ey)
    B = stage isa EMPIC ? stage.B : (stage.Bz,)
    projectedE =
        stage isa EMPIC ? map(copy, E) : (copy(stage.Ex), copy(stage.Ey), zeros(T, stage.g.n))
    projectedB =
        stage isa EMPIC ? map(copy, B) : (zeros(T, stage.g.n), zeros(T, stage.g.n), copy(stage.Bz))
    _spectral_divergence_project!(projectedE, stage.rho_np1, stage.g, meter)
    _spectral_divergence_project!(projectedB, nothing, stage.g, meter)
    e = ntuple(
        c -> map((a, b) -> _exact_rational(a) - _exact_rational(b), projectedE[c], E[c]),
        length(E),
    )
    b = ntuple(
        c -> begin
            projected = stage isa EMPIC ? projectedB[c] : projectedB[3]
            map((a, x) -> _exact_rational(a) - _exact_rational(x), projected, B[c])
        end,
        length(B),
    )
    return (electric = e, magnetic = b)
end
function _ec_component_norm(difference, start, low, high, absolute, relative)
    result = zero(_EMPICCoupledQ)
    atol, rtol = _exact_rational(absolute), _exact_rational(relative)
    # With absolute tolerances every node shares the divisor. Empty populations
    # still have zero error. A zero difference never needs a relative scale.
    if iszero(rtol)
        return maximum(abs, difference; init = result) / atol
    end
    for i in eachindex(difference)
        iszero(difference[i]) && continue
        scale =
            atol +
            rtol * max(
                abs(_exact_rational(start[i])),
                abs(_exact_rational(low[i])),
                abs(_exact_rational(high[i])),
            )
        result = max(result, abs(difference[i]) / scale)
    end
    return result
end
function _ec_field_norm(difference, start, low, high, control, role)
    result = zero(_EMPICCoupledQ)
    for c in eachindex(difference)
        result = max(
            result,
            _ec_component_norm(
                difference[c],
                start[c],
                low[c],
                high[c],
                getproperty(control.atol, role),
                getproperty(control.rtol, role),
            ),
        )
    end
    return result
end
function _ec_observed_constraint_norm(constraint, origin, low, high, control)
    E0 = _empic_event_field_E(low, origin)
    B0 = _empic_event_field_B(low, origin)
    return (
        electric = _ec_field_norm(
            constraint.electric,
            E0,
            _empic_event_E(low),
            _empic_event_E(high),
            control,
            :E,
        ),
        magnetic = _ec_field_norm(
            constraint.magnetic,
            B0,
            _empic_event_B(low),
            _empic_event_B(high),
            control,
            :B,
        ),
    )
end
function _ec_position_scales(control, species, periods)
    Q = _exact_rational
    absolute = Q(_ec_species_tolerance(control.atol.x, species))
    relative = Q(_ec_species_tolerance(control.rtol.x, species))
    return map(period -> absolute + relative * period, periods)
end

function _ec_detailed_norm(origin, low, high, lifts, mobile, g, control)
    position, velocity = zero(_EMPICCoupledQ), zero(_EMPICCoupledQ)
    Q = _exact_rational
    periods = map(Q, g.L)
    half_periods = map(period -> period / 2, periods)
    for (s, (before, left, right)) in enumerate(zip(origin, low, high))
        mobile[s] || continue
        low_lift, high_lift = lifts.low[s], lifts.high[s]
        (low_lift === nothing || high_lift === nothing) &&
            throw(ArgumentError("coupled mobile species lacks a lift row"))
        scales = _ec_position_scales(control, s, periods)
        atol = Q(_ec_species_tolerance(control.atol.v, s))
        rtol = Q(_ec_species_tolerance(control.rtol.v, s))
        for p in eachindex(before.weight)
            for d in eachindex(before.x)
                delta = abs(high_lift.lifted[d][p] - low_lift.lifted[d][p])
                delta < half_periods[d] || _ec_reject(:ambiguous_position, :pair, s, p)
                position = max(position, delta / scales[d])
            end
            for c = 1:3
                u, v = Q(left.v[c][p]), Q(right.v[c][p])
                scale = atol + rtol * max(abs(Q(before.v[c][p])), abs(u), abs(v))
                velocity = max(velocity, abs(v - u) / scale)
            end
        end
    end
    return position, velocity
end
function _ec_continuity(stage, h, meter)
    meter.continuity = nothing
    relative = charge_conservation_residual(stage, h, meter)
    isfinite(relative) && relative >= 0 && meter.continuity !== nothing ||
        _ec_reject(:unresolved_continuity, :field)
    return merge((relative = relative,), meter.continuity)
end
function _ec_interval_radiation(forces0, forces1)
    transfer = _empty_empic_radiation_transfer()
    for forces in (forces0, forces1), row in forces
        row === nothing || (transfer = _add_empic_radiation(transfer, _ec_radiation_work(row)))
    end
    return (energy = transfer.energy / 2, momentum = map(p -> p / 2, transfer.momentum))
end
function _ec_interval_work(
    stage::Union{EMPIC,EMPIC1D},
    origin_species,
    low_species,
    high_species,
    origin_fields,
    forces0,
    forces1,
    raw,
    h,
    mobile,
    radiation,
)
    H = _exact_rational(h)
    volume = prod(_exact_rational, stage.g.dx)
    E0 = _empic_event_field_E(stage, origin_fields)
    E1 = _empic_event_E(stage)
    field_work(J, a, b) = volume * H * (_exact_array_dot(J, a) + _exact_array_dot(J, b)) / 2
    used = field_work(_empic_event_J(stage), E0, E1)
    rawwork =
        stage isa EMPIC ? field_work(raw.current, E0, E1) :
        field_work(only(raw.current), E0[2], E1[2])
    particle =
        H * (
            _ec_stage_power(origin_species, forces0, mobile) +
            _ec_stage_power(low_species, forces1, mobile)
        ) / 2
    K1, U1 = _ec_energy(stage, high_species)
    K0 =
        stage.relativistic ?
        begin
            value = first(_relativistic_particle_moments(origin_species, stage.c))
            isfinite(value) ||
                throw(ArgumentError("coupled initial reported kinetic energy is nonfinite"))
            _exact_rational(value)
        end : _kinetic_energy_rational(origin_species)
    U0 = _field_energy_rational(
        E0,
        _empic_event_field_B(stage, origin_fields),
        _exact_rational(stage.c)^2,
        stage.g.dx,
    )
    loss = radiation === nothing ? nothing : _ec_interval_radiation(forces0, forces1)
    delta_energy = U1 - U0 + K1 - K0
    df, dp, dc = U1 - U0 + used, K1 - K0 - particle, particle - used
    if loss !== nothing
        dp += loss.energy
        delta_energy += loss.energy
    end
    work = (
        work_used = used,
        work_raw = stage isa EMPIC ? rawwork : nothing,
        work_raw_transverse = stage isa EMPIC1D ? rawwork : nothing,
        particle_work = particle,
        field_before = U0,
        field_after = U1,
        kinetic_before = K0,
        kinetic_after = K1,
        field_defect = df,
        particle_defect = dp,
        coupling_defect = dc,
        total_defect = delta_energy,
    )
    return loss === nothing ? work : merge(work, (radiation = loss,))
end
function _ec_pair!(
    stage::Union{EMPIC,EMPIC1D},
    origin_species::AbstractVector,
    origin_fields::NamedTuple,
    mobile::BitVector,
    target,
    h,
    delta,
    time,
    next_time,
    source,
    elapsed,
    control,
    meter::Union{Nothing,_EMPICCoupledMeter};
    radiation = nothing,
    ngp::Union{Nothing,_EMPIC1DNGPChart} = nothing,
)
    meter === nothing && throw(ArgumentError("coupled pair requires an active work meter"))
    meter = meter::_EMPICCoupledMeter
    ngp === nothing || _empic1d_ngp_trial_context(stage, ngp, mobile, h, radiation)
    T = eltype(stage.rho_n)
    D = length(stage.g.n)
    H = _exact_rational(h)
    before_cost = _ec_costs(meter)
    _ec_charge!(meter, :trials, 1)
    _ec_restore_fields!(stage, origin_fields)
    rho0 = similar(stage.rho_n)
    _ec_trial_source!(rho0, stage, origin_species, target, meter, ngp)
    isequal(rho0, origin_fields.rho_np1) ||
        throw(ArgumentError("coupled origin charge differs from its committed source"))
    owners = ngp === nothing ? nothing : ngp.plan.phase.owners_before
    compact = ngp === nothing && radiation === nothing && _ec_can_compact(origin_species, stage.g.L)
    force0 = _ec_force!(stage, origin_species, mobile, H, meter, radiation; owners, compact)
    raw0 = _ec_trial_current!(stage, origin_species, mobile, meter, ngp)
    derivatives0 = _ec_derivatives!(stage, meter)
    low = _ec_new_stage(stage)
    _ec_restore_fields!(low, origin_fields)
    low_species = _ec_copy_species(origin_species, Val(D), T)
    push_branch! = compact ? _ec_compact_branch! : _ec_trial_particle_branch!
    low_lift = push_branch!(
        low_species,
        origin_species,
        nothing,
        force0,
        nothing,
        stage,
        mobile,
        h,
        :low,
        ngp,
    )
    copyto!(low.rho_n, rho0)
    _ec_trial_source!(low.rho_np1, low, low_species, target, meter, ngp)
    _ec_trial_current_projection!(low, raw0, h, meter, :low, ngp)
    low_rows = _empic_full_time_field_update!(
        low,
        origin_fields,
        (derivatives0,),
        (one(_EMPICCoupledQ),),
        h,
    )
    low_rows === nothing && _ec_reject(:nonfinite_field, :low)
    all(
        a -> all(isfinite, a),
        (_empic_event_E(low)..., _empic_event_B(low)..., _empic_event_J(low)...),
    ) || _ec_reject(:nonfinite_field, :low)
    constraint_low = _ec_constraint(low, meter)
    cl = _ec_observed_constraint_norm(constraint_low, origin_fields, low, low, control)
    max(cl.electric, cl.magnetic) <= 1 ||
        _ec_reject(:field_constraint, :low, 0, 0, max(cl.electric, cl.magnetic))
    continuity_low = _ec_trial_continuity(low, h, meter, ngp)
    force1 = _ec_force!(low, low_species, mobile, H, meter, radiation; owners, compact)
    raw1 = _ec_trial_current!(low, low_species, mobile, meter, ngp)
    derivatives1 = _ec_derivatives!(low, meter)
    # Gathering/current scratch cannot replace the low branch's consumed current.
    low_snapshot = _ec_snapshot(low, low_species)
    if low isa EMPIC
        foreach(copyto!, low.Jraw, raw0.current)
        low_snapshot = merge(
            low_snapshot,
            (fields = merge(low_snapshot.fields, (Jraw = map(copy, raw0.current),)),),
        )
    end
    high_species = _ec_copy_species(origin_species, Val(D), T)
    high_lift = push_branch!(
        high_species,
        origin_species,
        low_species,
        force0,
        force1,
        stage,
        mobile,
        h,
        :high,
        ngp,
    )
    rawhigh = _ec_average_current(raw0, raw1, T)
    copyto!(stage.rho_n, rho0)
    _ec_trial_source!(stage.rho_np1, stage, high_species, target, meter, ngp)
    _ec_trial_current_projection!(stage, rawhigh, h, meter, :high, ngp)
    weights = (BigInt(1) // BigInt(2), BigInt(1) // BigInt(2))
    stages = (derivatives0, derivatives1)
    high_rows = _empic_full_time_field_update!(stage, origin_fields, stages, weights, h)
    high_rows === nothing && _ec_reject(:nonfinite_field, :high)
    rows = if _ec_iterated_maxwell(control)
        # A second trapezoidal correction uses the curl of the first
        # corrected fields. Keep the high branch's projected current fixed.
        # On a vacuum mode z = -im*c*|k|*h this adds z^3/4 to Heun.
        curls = _ec_derivatives!(stage, meter)
        corrected = _empic_full_time_field_update!(
            stage,
            origin_fields,
            (derivatives0, curls),
            weights,
            h,
        )
        corrected === nothing && _ec_reject(:nonfinite_field, :high)
        (low = low_rows, high = corrected, predictor = high_rows, curls = curls)
    else
        (low = low_rows, high = high_rows)
    end
    all(
        a -> all(isfinite, a),
        (_empic_event_E(stage)..., _empic_event_B(stage)..., _empic_event_J(stage)...),
    ) || _ec_reject(:nonfinite_field, :high)
    constraint_high = _ec_constraint(stage, meter)
    continuity_high = _ec_trial_continuity(stage, h, meter, ngp)
    lifts = (low = low_lift, high = high_lift)
    particle_norm = compact ? _ec_particle_norm : _ec_detailed_norm
    nx, nv =
        particle_norm(origin_species, low_species, high_species, lifts, mobile, stage.g, control)
    E0 = _empic_event_field_E(stage, origin_fields)
    B0 = _empic_event_field_B(stage, origin_fields)
    ne = _ec_stored_field_norm(E0, _empic_event_E(low), _empic_event_E(stage), control, :E)
    nb = _ec_stored_field_norm(B0, _empic_event_B(low), _empic_event_B(stage), control, :B)
    scale =
        _exact_rational(control.atol.clock) +
        _exact_rational(control.rtol.clock) * max(
            abs(_exact_rational(time)),
            abs(_exact_rational(next_time)),
            abs(source),
            abs(source + delta),
        )
    duration_defect = H - delta
    addition_defect = _exact_rational(next_time) - _exact_rational(time) - H
    nc =
        max(abs(duration_defect), abs(addition_defect), abs(duration_defect + addition_defect)) /
        scale
    ch = _ec_observed_constraint_norm(constraint_high, origin_fields, low, stage, control)
    norms = (
        x = nx,
        v = nv,
        E = ne,
        B = nb,
        clock = nc,
        constraint_E_low = cl.electric,
        constraint_B_low = cl.magnetic,
        constraint_E_high = ch.electric,
        constraint_B_high = ch.magnetic,
    )
    norm = maximum(values(norms))
    norm <= 1 || _ec_reject(:embedded_defect, :pair, 0, 0, norm)
    work = _ec_interval_work(
        stage,
        origin_species,
        low_species,
        high_species,
        origin_fields,
        force0,
        force1,
        rawhigh,
        h,
        mobile,
        radiation,
    )
    interval = (
        dt = h,
        source_before = source,
        source_after = source + delta,
        elapsed_before = elapsed,
        elapsed_after = elapsed + H,
        public_before = time,
        public_after = next_time,
        duration_defect = duration_defect,
        addition_defect = addition_defect,
        origin = (
            species = NamedTuple[deepcopy(_checkpoint_particle_state(ps)) for ps in origin_species],
            fields = _ec_copy_fields(origin_fields),
        ),
        low = low_snapshot,
        high = _ec_snapshot(stage, high_species),
        stage0 = _ec_stage_record(stage, origin_species, force0, raw0, derivatives0, ngp, compact),
        stage1 = _ec_stage_record(stage, low_species, force1, raw1, derivatives1, ngp, compact),
        raw_effective = rawhigh,
        lifts = lifts,
        norms = norms,
        norm = norm,
        constraint_low = constraint_low,
        constraint_high = constraint_high,
        continuity = (low = continuity_low, high = continuity_high),
        rows = rows,
        work = work,
        costs = _ec_cost_sub(_ec_costs(meter), before_cost),
    )
    return high_species, interval
end
function _ec_role_arrays(value, result = AbstractArray[], descended = IdDict{Any,Bool}(); depth = 0)
    depth <= 32 || throw(ArgumentError("coupled closed receipt exceeds its schema nesting bound"))
    if value isa AbstractArray
        push!(result, value)
        # Repeated roles remain visible to independence checks, but a cycle
        # must not recursively enumerate the same container forever.
        haskey(descended, value) && return result
        descended[value] = true
        if !(eltype(value) <: Number)
            for entry in value
                _ec_role_arrays(entry, result, descended; depth = depth + 1)
            end
        end
    elseif value isa NamedTuple || value isa Tuple
        for entry in value
            _ec_role_arrays(entry, result, descended; depth = depth + 1)
        end
    elseif value isa ParticleSet
        append!(result, _empic_event_arrays(value))
    end
    return result
end
function _ec_independent(arrays)
    # The standard receipt uses dense arrays. Packed flags own their chunk array, including
    # when an ID vector holds the same storage. Keep the full parent walk for custom views.
    if all(a -> a isa Union{Array,BitArray}, arrays)
        stores = AbstractArray[a isa BitArray ? a.chunks : a for a in arrays]
        _particle_arrays_overlap(stores) &&
            throw(ArgumentError("coupled particle/field/controller/report storage roles overlap"))
        return nothing
    end
    for (i, a) in enumerate(arrays), j = 1:i-1
        b = arrays[j]
        left, right = _checkpoint_packed_chunks(a), _checkpoint_packed_chunks(b)
        (
            _particle_arrays_mightalias(a, b) ||
            (left !== nothing && _particle_arrays_mightalias(left, b)) ||
            (right !== nothing && _particle_arrays_mightalias(a, right)) ||
            (left !== nothing && right !== nothing && _particle_arrays_mightalias(left, right))
        ) && throw(ArgumentError("coupled particle/field/controller/report storage roles overlap"))
    end
    return nothing
end
function _ec_report_cells(value)
    count = 0
    for array in _ec_role_arrays(value)
        count = Base.checked_add(count, length(array))
    end
    return count
end
function _empic_collection_schedule_arrays(schedule::_EMPICCoupledSchedule)
    arrays =
        AbstractArray[schedule.proposal.cap, schedule.proposal.adaptive, schedule.proposal.minimum]
    for phase in (schedule.phase, schedule.candidate)
        append!(arrays, (phase.interval, phase.last, phase.next))
        append!(arrays, _ec_role_arrays(phase.report))
    end
    append!(arrays, _empic_event_shadow_arrays(schedule.shadow))
    append!(arrays, _empic_event_shadow_arrays(schedule.candidate_shadow))
    return arrays
end
_empic_collection_schedule_axes(::_EMPICCoupledSchedule, array, count) = nothing
function _ec_validate_radiation(es, coefficients)
    es isa EMPIC && es.relativistic ||
        throw(ArgumentError("coupled radiation requires relativistic EMPIC"))
    mobile = es.collection.mobile
    length(coefficients) == length(mobile) ||
        throw(DimensionMismatch("coupled radiation requires one coefficient per population"))
    for (active, k) in zip(mobile, coefficients)
        isfinite(k) && _stored_nonnegative(k) ||
            throw(ArgumentError("coupled radiation coefficients must be finite and nonnegative"))
        active ||
            iszero(k) ||
            throw(ArgumentError("fixed populations require a zero radiation coefficient"))
    end
    return nothing
end
function _empic_collection_validate_schedule(es, schedule::_EMPICCoupledSchedule{T}) where {T}
    _ec_mode(T)
    radiation = schedule.radiation
    radiation === nothing || _ec_validate_radiation(es, radiation)
    if schedule.endpoint_coulomb
        es isa EMPIC && !es.relativistic && radiation === nothing || throw(
            ArgumentError("endpoint Coulomb requires nonrelativistic EMPIC without radiation"),
        )
    end
    es.shape isa Union{CIC,TSC,PCS} ||
        throw(ArgumentError("coupled error control admits CIC, TSC or PCS"))
    _ec_identical(schedule.control, _ec_control(schedule.control, T, _ec_shape_domain(es.shape))) ||
        throw(ArgumentError("coupled control representation changed"))
    _ec_fixed_radix(schedule.control) == _ec_radix_grid(es.g) ||
        throw(ArgumentError("coupled spectral plan policy changed"))
    _ec_check_population_tolerances(schedule.control, length(es.collection.mobile))
    p = schedule.proposal
    _ec_identical(
        p,
        _empic_event_proposal(
            es.collection.mobile,
            p.cap,
            p.adaptive,
            p.minimum,
            p.limits,
            p.budget,
            T,
        ),
    ) || throw(ArgumentError("coupled nominal proposal representation changed"))
    es.n_sub isa Int && 1 <= es.n_sub <= p.budget ||
        throw(ArgumentError("coupled base/event budget differs"))
    schedule.signature isa String && schedule.signature == _ec_spectral_signature(es.g) ||
        throw(ArgumentError("coupled spectral symbol changed"))
    for phase in (schedule.phase, schedule.candidate)
        all(
            a -> axes(a, 1) == Base.OneTo(length(es.collection.mobile)),
            (phase.interval, phase.last, phase.next),
        ) || throw(ArgumentError("coupled calendar row layout changed"))
        phase.report === nothing ||
            phase.report isa NamedTuple ||
            throw(ArgumentError("coupled report container differs"))
    end
    return nothing
end
function _ec_configuration(
    es;
    proposal = es.collection.schedule.proposal,
    control = es.collection.schedule.control,
    n_sub = es.n_sub,
    c = es.c,
    relativistic = es.relativistic,
    signature = es.collection.schedule.signature,
)
    configuration = merge(
        _empic_event_configuration(es; c, relativistic),
        (
            n_sub = n_sub,
            proposal = (
                cap = Tuple(proposal.cap),
                adaptive = Tuple(proposal.adaptive),
                minimum = Tuple(proposal.minimum),
                limits = proposal.limits,
                budget = proposal.budget,
            ),
            control = control,
            signature = signature,
        ),
    )
    schedule = es.collection.schedule
    radiation = schedule.radiation
    radiation === nothing || return merge(configuration, (radiation = radiation,))
    return schedule.endpoint_coulomb ? merge(configuration, (endpoint_coulomb = true,)) :
           configuration
end
function _ec_bind_radiation!(es, coefficients)
    schedule = es.collection.schedule
    _ec_acquire(schedule)
    try
        schedule.radiation === nothing && !schedule.endpoint_coulomb && es.step[] == 0 ||
            throw(ArgumentError("full-time radiation must bind before advancing the controller"))
        _ec_validate_radiation(es, coefficients)
        if es.collection.initialized[]
            _ec_shadow_matches(es, schedule)
        end
        shadow = schedule.shadow
        if shadow !== nothing
            configuration = merge(shadow.configuration, (radiation = coefficients,))
            shadow = merge(shadow, (configuration = configuration,))
        end
        schedule.radiation = coefficients
        schedule.shadow = shadow
        return nothing
    finally
        _ec_release(schedule)
    end
end
function _ec_bind_endpoint_coulomb!(es, schedule::_EMPICCoupledSchedule)
    _ec_acquire(schedule)
    try
        !schedule.endpoint_coulomb && schedule.radiation === nothing && es.step[] == 0 ||
            throw(ArgumentError("endpoint Coulomb must bind an unadvanced unowned controller"))
        es.collection.initialized[] && _ec_shadow_matches(es, schedule)
        shadow = schedule.shadow
        if shadow !== nothing
            configuration = merge(shadow.configuration, (endpoint_coulomb = true,))
            shadow = merge(shadow, (configuration = configuration,))
        end
        schedule.endpoint_coulomb = true
        schedule.shadow = shadow
        return nothing
    finally
        _ec_release(schedule)
    end
end
function _ec_shadow(es, populations, fields, bindings, clock; kwargs...)
    return _empic_event_shadow_values(
        es,
        populations,
        fields,
        bindings,
        _ec_configuration(es; kwargs...),
        clock,
    )
end
function _ec_shadow_matches(es, schedule)
    shadow = schedule.shadow
    work = es.collection
    shadow isa NamedTuple &&
        keys(shadow) == (:species, :fields, :bindings, :configuration, :clock) ||
        throw(ArgumentError("coupled committed shadow is absent"))
    _ec_identical(shadow.configuration, _ec_configuration(es)) &&
        isequal(shadow.clock, (es.time[], es.step[], es.last_dt[], es.last_sub_dt[])) &&
        isequal(shadow.fields, _empic_event_fields(es)) &&
        length(shadow.species) == length(shadow.bindings) == length(work.owners) || throw(
        ArgumentError(
            "coupled source/configuration/physical field/clock changed; initialize full-time data",
        ),
    )
    for (ps, saved, binding) in zip(work.owners, shadow.species, shadow.bindings)
        length(binding) == length(_empic_event_arrays(ps)) &&
            all(p -> p[1] === p[2], zip(_empic_event_arrays(ps), binding)) &&
            isequal((ps.q, ps.m), (saved.q, saved.m)) &&
            all(p -> isequal(p[1], p[2]), zip(_empic_event_arrays(ps), _empic_event_arrays(saved))) ||
            throw(
                ArgumentError(
                    "coupled source/provenance/component identity changed; initialize full-time data",
                ),
            )
    end
    return nothing
end
# Completed macros start at zero. The exact source clock adds the represented
# requests and elapsed adds the represented smooth intervals. Individual
# source gaps (for example, thirds of a request) need not be representable.
function _ec_clock_totals(time::T, steps, source, elapsed, trials) where {T}
    0 < steps <= trials && isfinite(time) && time > 0 || return false
    Q = _exact_rational
    _empic_valid_macro_sum(source, steps, T) &&
        elapsed >= steps * Q(2floatmin(T)) &&
        _empic_valid_interval_sum(elapsed, T) || return false
    # A source gap rounds to nearest for a coupled trial and down for NGP.
    # At an interior NGP crossing both clocks add the same stored flight.
    abs(source - elapsed) <= Q(eps(T)) * elapsed || return false
    # Each positive addition costs a trial. The first addition is exact and
    # the final predecessor gap bounds every earlier rounding error, including
    # a sum rounded down to a power of two.
    return abs(Q(time) - elapsed) <= (trials - 1) * (Q(time) - Q(prevfloat(time)))
end

function _ec_phase_scalar_check(es, phase, population_count::Int, initialized, clock)
    T = eltype(es.rho_n)
    time, step, full, fast = clock
    phase isa _EMPICCoupledPhase{T} && initialized isa Bool ||
        throw(ArgumentError("coupled phase type differs"))
    _validate_empic_clock_phase(time, step, full, fast)
    all(
            _ec_q,
            (
                phase.time,
                phase.elapsed,
                phase.initial_energy,
                phase.field_defect,
                phase.particle_defect,
                phase.coupling_defect,
                phase.last...,
                phase.next...,
            ),
        ) &&
        phase.time >= 0 &&
        phase.elapsed >= 0 &&
        phase.initial_energy >= 0 &&
        isfinite(phase.next_h) &&
        _stored_positive(phase.next_h) || throw(ArgumentError("coupled phase exact scalars differ"))
    _require_resolved_dt("coupled next interval", phase.next_h)
    _ec_costs_check(phase.costs)
    radiation = es.collection.schedule.radiation
    active = radiation !== nothing && any(!iszero, radiation)
    _validate_empic_radiation_ledger(phase.radiation, step, active; dyadic = false)
    coulomb = phase.coulomb
    if es.collection.schedule.endpoint_coulomb && step > 0
        coulomb isa _EMPICEndpointCoulombLedger ||
            throw(ArgumentError("coupled endpoint Coulomb history is missing"))
        all(_dyadic_collision_budget, values(coulomb)) ||
            throw(ArgumentError("coupled endpoint Coulomb work requires power-of-two denominators"))
        coulomb.total == _ec_add_coulomb(coulomb.previous, coulomb.last) &&
            (step > 1 || coulomb.previous == _ec_zero_coulomb()) ||
            throw(ArgumentError("coupled endpoint Coulomb cumulative transfer does not close"))
    else
        coulomb === nothing || throw(ArgumentError("unexpected coupled endpoint Coulomb history"))
    end
    admission = _ec_control(phase.admission_control, T, _ec_shape_domain(es.shape))
    _ec_identical(phase.admission_control, admission) &&
        _ec_same_control_policy(phase.admission_control, es.collection.schedule.control) ||
        throw(ArgumentError("coupled historical admission control differs"))
    count = length(es.collection.mobile)
    _ec_check_population_tolerances(phase.admission_control, count)
    population_count == count &&
        all(a -> axes(a, 1) == Base.OneTo(count), (phase.interval, phase.last, phase.next)) ||
        throw(ArgumentError("coupled phase population rows differ"))
    all(isfinite, phase.interval) || throw(ArgumentError("coupled nominal intervals are nonfinite"))
    if step == 0
        _particle_stored_zero(time) &&
            iszero(phase.time) &&
            iszero(phase.elapsed) &&
            phase.report === nothing &&
            all(_particle_stored_zero, phase.interval) &&
            all(iszero, (phase.last..., phase.next...)) &&
            all(iszero, (phase.field_defect, phase.particle_defect, phase.coupling_defect)) ||
            throw(ArgumentError("coupled step-zero phase is advanced"))
    else
        initialized && phase.report !== nothing && phase.time > 0 && phase.elapsed > 0 ||
            throw(ArgumentError("coupled advanced phase lacks a complete report"))
        _ec_clock_totals(time, step, phase.time, phase.elapsed, phase.costs.trials) ||
            throw(ArgumentError("coupled clocks differ from represented interval history"))
        for i in eachindex(es.collection.mobile)
            if es.collection.mobile[i]
                phase.interval[i] >= 2floatmin(T) &&
                    _empic_valid_interval_sum(phase.last[i], T) &&
                    phase.last[i] < phase.time <= phase.next[i] &&
                    phase.next[i] - phase.last[i] == _exact_rational(phase.interval[i]) ||
                    throw(ArgumentError("coupled nominal deadline history differs"))
            else
                _particle_stored_zero(phase.interval[i]) &&
                    iszero(phase.last[i]) &&
                    iszero(phase.next[i]) ||
                    throw(ArgumentError("fixed coupled population has an active calendar"))
            end
        end
    end
    return nothing
end
# Current inventory by saved field keys. The coupled stage and the saved field
# inventory are correlated at every call site but not in inference; keying this
# access on the saved `NamedTuple` keeps each union split valid.
_ec_phase_currents(fields::NamedTuple{(:E, :B, :J, :rho_n, :rho_np1, :Jraw)}) =
    (fields.J..., fields.Jraw...)
_ec_phase_currents(fields::NamedTuple{(:Ex, :Ey, :Bz, :Jx, :Jy, :rho_n, :rho_np1)}) =
    (fields.Jx, fields.Jy)
function _ec_seed_fields(fields)
    _ec_identical(fields.rho_n, fields.rho_np1) &&
        all(array -> all(_particle_stored_zero, array), _ec_phase_currents(fields)) || throw(
        ArgumentError(
            "initialized coupled step-zero source/current inventory differs from full-time initialization",
        ),
    )
    return nothing
end
function _ec_validate_phase(
    es::Union{EMPIC,EMPIC1D},
    phase::_EMPICCoupledPhase,
    species::AbstractVector,
    fields::NamedTuple,
    initialized::Bool,
    clock::Tuple,
    meter::_EMPICCoupledMeter;
    recording_verification::Bool = false,
)
    before = _ec_costs(meter)
    _ec_phase_scalar_check(es, phase, length(species), initialized, clock)
    extra_replay = _ec_zero_costs()
    coefficients = es.collection.schedule.radiation
    if coefficients !== nothing
        length(coefficients) == length(species) ||
            throw(DimensionMismatch("coupled radiation population rows differ"))
        emits = false
        for (ps, K, mobile) in zip(species, coefficients, es.collection.mobile)
            _radiating_empic_coefficient(K, ps.q, mobile, eltype(es.rho_n))
            emits |= !iszero(K) && any(!iszero, ps.weight)
        end
        # Coupled intervals preserve every marker weight. Check availability
        # independently of the receiver and the matching energy defect.
        emits ||
            iszero(phase.radiation.total.energy) ||
            throw(ArgumentError("inactive radiating EMPIC ledger must be zero"))
    end
    if initialized
        iszero(clock[2]) && _ec_seed_fields(fields)
        probe = _ec_new_stage(es)
        _ec_restore_fields!(probe, fields)
        K, U = _ec_energy(probe, species)
        energy_change = K + U - phase.initial_energy
        if coefficients !== nothing
            energy_change += phase.radiation.total.energy
        end
        if phase.coulomb !== nothing
            energy_change -= phase.coulomb.total.energy
        end
        energy_change == phase.field_defect + phase.particle_defect + phase.coupling_defect ||
            throw(ArgumentError("coupled cumulative measured-energy ledger differs"))
        # Field and particle work use stored binary values and exact
        # trapezoidal sums. Only the particle defect includes radiation,
        # whose exact loss can have a nonbinary denominator.
        all(
            x -> ispow2(denominator(x)),
            (phase.initial_energy, phase.field_defect, phase.coupling_defect),
        ) || throw(ArgumentError("coupled cumulative work requires power-of-two denominators"))
        charges = _pic_collection_charges(es.g, es.n0, species)
        target = _empic_collection_charge_target(es, es.collection, charges)
        rho = similar(probe.rho_np1)
        _ec_source!(rho, probe, species, target, meter)
        isequal(rho, fields.rho_np1) || throw(ArgumentError("coupled ending charge/source differs"))
        constraint = _ec_constraint(probe, meter)
        control = phase.admission_control
        observed = _ec_observed_constraint_norm(constraint, fields, probe, probe, control)
        max(observed.electric, observed.magnetic) <= 1 ||
            throw(ArgumentError("coupled ending field constraint differs"))
        if phase.report !== nothing
            extra_replay =
                _ec_report_check(es, phase, species, fields, clock, meter; recording_verification)
        end
    end
    verification = _ec_cost_sub(_ec_costs(meter), before)
    if initialized && phase.report === nothing && !recording_verification
        control = phase.admission_control
        _ec_seed_work(phase.costs, Base.checked_mul(2, verification.deposits)) &&
            phase.costs.deposits <= control.max_deposits &&
            phase.costs.fft_calls <= control.max_fft_calls &&
            _ec_seed_transforms(es, control, phase.costs.fft_calls, verification.fft_calls) ||
            throw(ArgumentError("coupled step-zero work counters differ"))
    elseif phase.report !== nothing && !recording_verification
        phase.report.verification_costs == _ec_cost_sub(verification, extra_replay) ||
            throw(ArgumentError("coupled saved verification costs differ from replay"))
    end
    return verification
end
function _empic_collection_validate_species_history(es, schedule::_EMPICCoupledSchedule)
    # Public controlled operations own the full observed/replayed admission.
    count =
        es.collection.initialized[] ? length(es.collection.owners) : length(es.collection.mobile)
    _ec_phase_scalar_check(
        es,
        schedule.phase,
        count,
        es.collection.initialized[],
        (es.time[], es.step[], es.last_dt[], es.last_sub_dt[]),
    )
    es.collection.initialized[] && _ec_shadow_matches(es, schedule)
    return nothing
end
function _ec_ready(es::Union{EMPIC,EMPIC1D}, species::AbstractVector, meter::_EMPICCoupledMeter)
    charges = _empic_collection_validate_species(es, species)
    work = es.collection
    work.initialized[] ||
        throw(ArgumentError("initialize coupled full-time data before evolution or observation"))
    _empic_collection_bound(work, species)
    _ec_shadow_matches(es, work.schedule)
    _empic_collection_require_finite_fields(es)
    _ec_validate_phase(
        es,
        work.schedule.phase,
        species,
        _empic_event_fields(es),
        true,
        (es.time[], es.step[], es.last_dt[], es.last_sub_dt[]),
        meter,
    )
    return charges
end
function _ec_sync_magnetic!(stage::EMPIC)
    foreach(copyto!, stage.Bc, stage.B)
    return nothing
end
function _ec_sync_magnetic!(stage::EMPIC1D)
    copyto!(stage.Bzc, stage.Bz)
    return nothing
end
function _ec_publish!(es, work, phase, shadow; particles)
    schedule = work.schedule
    reset = _ec_zero_phase(eltype(es.rho_n), length(work.mobile), schedule.control)
    schedule.candidate, schedule.candidate_shadow = phase, shadow
    if particles
        for (ps, private) in zip(work.owners, work.staged)
            foreach(copyto!, ps.x, private.x)
            foreach(copyto!, ps.v, private.v)
        end
    end
    foreach(copyto!, _empic_transaction_fields(es), _empic_transaction_fields(work.stage))
    es.time[], es.step[] = work.stage.time[], work.stage.step[]
    es.last_dt[], es.last_sub_dt[] = work.stage.last_dt[], work.stage.last_sub_dt[]
    schedule.phase, schedule.shadow = phase, shadow
    schedule.candidate, schedule.candidate_shadow = reset, nothing
    return es
end
function _ec_initialize_fields!(stage::EMPIC, meter)
    return _empic_collection_initialize_fields!(stage, meter)
end
function _ec_initialize_fields!(stage::EMPIC1D, meter)
    Ex = stage.Ex
    n = length(Ex)
    odd_mean, even_mean = if iseven(n)
        # On an even grid the span of DC and Nyquist is exactly the span of
        # the two parity indicators. Retain their means without rounding.
        ntuple(i -> _exact_float_sum(view(Ex, i:2:n)) / (n ÷ 2), Val(2))
    else
        mean = _exact_float_sum(Ex) / n
        (mean, mean)
    end
    if _empic_extended_range(meter)
        seed_modes = iseven(n) ? [odd_mean, even_mean] : [odd_mean]
        return _empic_collection_initialize_fields!(stage, meter; null_modes = seed_modes)
    end
    _empic_collection_initialize_fields!(stage, meter)
    # The legacy charge solve fills only the nonzero-k modes. Add the seed
    # null modes to that result before rounding each complete field value.
    if odd_mean == even_mean
        iszero(odd_mean) || _empic_complete_charge_shift!(Ex, -odd_mean)
    else
        iszero(odd_mean) || _empic_complete_charge_shift!(view(Ex, 1:2:n), -odd_mean)
        iszero(even_mean) || _empic_complete_charge_shift!(view(Ex, 2:2:n), -even_mean)
    end
    all(isfinite, Ex) || throw(ArgumentError("coupled initialized longitudinal field is nonfinite"))
    return stage
end
function _empic_coupled_init!(
    es::Union{EMPIC,EMPIC1D},
    species::AbstractVector;
    endpoint_owner = false,
)
    work = es.collection
    schedule = work.schedule
    _ec_acquire(schedule)
    try
        schedule.endpoint_coulomb == endpoint_owner ||
            throw(ArgumentError("initialize endpoint Coulomb through its collisional owner"))
        species = _ec_members(es, species)
        T = eltype(es.rho_n)
        all(ps -> ps isa eltype(work.owners), species) ||
            throw(ArgumentError("coupled population storage type differs"))
        charges = _empic_collection_validate_species(es, species)
        all(a -> all(isfinite, a), _empic_collection_seed_fields(es)) ||
            throw(ArgumentError("coupled full-time seed fields must be finite"))
        _empic_collection_prepare!(es, species)
        meter = _ec_meter(schedule.control)
        stage = work.stage
        target = _empic_collection_charge_target(es, work, charges)
        _ec_source!(stage.rho_n, stage, work.staged, target, meter)
        _ec_initialize_fields!(stage, meter)
        stage.time[], stage.step[] = zero(T), 0
        stage.last_dt[], stage.last_sub_dt[] = zero(T), zero(T)
        K, U = _ec_energy(stage, work.staged)
        phase = _ec_zero_phase(
            T,
            length(species),
            schedule.control;
            energy = K + U,
            costs = _ec_costs(meter),
        )
        _ec_validate_phase(
            es,
            phase,
            work.staged,
            _empic_event_fields(stage),
            true,
            (zero(T), 0, zero(T), zero(T)),
            meter;
            recording_verification = true,
        )
        phase = _EMPICCoupledPhase{T}(
            phase.time,
            phase.elapsed,
            phase.interval,
            phase.last,
            phase.next,
            phase.next_h,
            phase.initial_energy,
            phase.field_defect,
            phase.particle_defect,
            phase.coupling_defect,
            phase.admission_control,
            _ec_costs(meter),
            nothing,
            phase.radiation,
            phase.coulomb,
        )
        shadow = _ec_shadow(
            es,
            work.staged,
            _empic_event_fields(stage),
            species,
            (zero(T), 0, zero(T), zero(T)),
        )
        _ec_independent(
            vcat(
                _ec_role_arrays(phase.report),
                _empic_event_shadow_arrays(shadow),
                _ec_role_arrays((phase.interval, phase.last, phase.next)),
            ),
        )
        _empic_collection_validate_storage(es, species)
        sizehint!(work.owners, length(species))
        _ec_publish!(es, work, phase, shadow; particles = false)
        empty!(work.owners)
        append!(work.owners, species)
        work.initialized[] = true
        return es
    finally
        _ec_release(schedule)
    end
end
function _empic_coupled_set!(es, n_sub, stride, cap, adaptive, minimum, limits, budget, control)
    schedule = es.collection.schedule
    _ec_acquire(schedule)
    try
        stride === nothing || throw(ArgumentError("coupled control cannot use species_stride"))
        n_sub isa Integer && !(n_sub isa Bool) && 1 <= n_sub <= typemax(Int) ||
            throw(ArgumentError("coupled n_sub must fit a positive Int"))
        T = eltype(es.rho_n)
        old = schedule.proposal
        proposed = _empic_event_proposal(
            es.collection.mobile,
            cap === nothing ? old.cap : cap,
            adaptive === nothing ? old.adaptive : adaptive,
            minimum === nothing ? old.minimum : minimum,
            limits === nothing ? old.limits : limits,
            budget === nothing ? old.budget : budget,
            T,
        )
        n_sub <= proposed.budget ||
            throw(ArgumentError("coupled base field partition exceeds event budget"))
        closed =
            control === nothing ? schedule.control :
            _ec_control(control, T, _ec_shape_domain(es.shape))
        _ec_same_control_policy(closed, schedule.control) || throw(
            ArgumentError(
                "coupled pair, spectral plan, projection, range and tolerance policies must match construction",
            ),
        )
        _ec_check_population_tolerances(closed, length(es.collection.mobile))
        _empic_collection_validate_schedule(es, schedule)
        es.collection.initialized[] &&
            _ec_ready(es, es.collection.owners, _ec_meter(schedule.phase.admission_control))
        phase = schedule.phase
        next_h = _ec_future_hint(phase, closed)
        candidate = _EMPICCoupledPhase{T}(
            phase.time,
            phase.elapsed,
            copy(phase.interval),
            deepcopy(phase.last),
            deepcopy(phase.next),
            next_h,
            phase.initial_energy,
            phase.field_defect,
            phase.particle_defect,
            phase.coupling_defect,
            phase.admission_control,
            phase.costs,
            deepcopy(phase.report),
            phase.radiation,
            phase.coulomb,
        )
        shadow =
            es.collection.initialized[] ?
            _ec_shadow(
                es,
                es.collection.owners,
                _empic_event_fields(es),
                es.collection.owners,
                (es.time[], es.step[], es.last_dt[], es.last_sub_dt[]);
                proposal = proposed,
                control = closed,
                n_sub = Int(n_sub),
            ) : nothing
        _ec_independent(
            vcat(
                _ec_role_arrays((
                    proposed,
                    candidate.interval,
                    candidate.last,
                    candidate.next,
                    candidate.report,
                )),
                _empic_event_shadow_arrays(shadow),
            ),
        )
        es.n_sub = Int(n_sub)
        schedule.proposal, schedule.control = proposed, closed
        schedule.phase, schedule.shadow = candidate, shadow
        return es
    finally
        _ec_release(schedule)
    end
end
function _ec_recommend(h, norm, control)
    exact = norm <= BigInt(1) // BigInt(4) ? 2 * _exact_rational(h) : _exact_rational(h)
    return _empic_event_floor(
        typeof(h),
        min(_exact_rational(control.h_max), max(_exact_rational(control.h_min), exact)),
    )
end
function _ec_future_hint(phase, control)
    hint =
        phase.report === nothing ? phase.admission_control.h_max :
        _ec_recommend(
            last(phase.report.intervals).dt,
            last(phase.report.intervals).norm,
            phase.report.control,
        )
    return min(control.h_max, max(control.h_min, hint))
end
const _EC_REPORT_KEYS = (
    :kind,
    :control,
    :event_proposal,
    :configuration,
    :n_sub,
    :start,
    :finish,
    :requested,
    :elapsed_before,
    :elapsed_after,
    :public_before,
    :public_after,
    :step_before,
    :step_after,
    :initial_calendar,
    :initial_next_h,
    :cost_before,
    :costs,
    :cost_after,
    :admission_costs,
    :verification_costs,
    :initial_energy,
    :defects_before,
    :intervals,
    :rejections,
    :decisions,
    :work_used,
    :work_raw,
    :work_raw_transverse,
    :particle_work,
    :field_before,
    :field_after,
    :kinetic_before,
    :kinetic_after,
    :field_defect,
    :particle_defect,
    :coupling_defect,
    :total_defect,
    :clock_defect,
)
const _EC_INTERVAL_KEYS = (
    :dt,
    :source_before,
    :source_after,
    :elapsed_before,
    :elapsed_after,
    :public_before,
    :public_after,
    :duration_defect,
    :addition_defect,
    :origin,
    :low,
    :high,
    :stage0,
    :stage1,
    :raw_effective,
    :lifts,
    :norms,
    :norm,
    :constraint_low,
    :constraint_high,
    :continuity,
    :rows,
    :work,
    :costs,
)
function _ec_nominal_decision!(
    stage,
    species,
    mobile,
    proposal,
    i,
    time,
    previous,
    bootstrap,
    meter,
)
    ps = species[i]
    _ec_charge!(meter, :force_evals, nparticles(ps))
    _empic_collection_gather!(stage, ps; initial = true)
    choice = _empic_event_interval_choice(stage, proposal, ps, i, previous, bootstrap)
    return merge((species = i, time = time, previous = previous, bootstrap = bootstrap), choice)
end
function _ec_radiation_work(work)
    transfer = get(work, :radiation, nothing)
    transfer isa _EMPICRadiationTransfer ||
        throw(ArgumentError("coupled radiation work is missing from its accepted interval"))
    return transfer
end

function _ec_sum_work(intervals, kind, radiation)
    first_work = first(intervals).work
    last_work = last(intervals).work
    total(name) = sum(i -> getproperty(i.work, name), intervals; init = zero(_EMPICCoupledQ))
    work = (
        work_used = total(:work_used),
        work_raw = kind === :vector ? total(:work_raw) : nothing,
        work_raw_transverse = kind === :planar ? total(:work_raw_transverse) : nothing,
        particle_work = total(:particle_work),
        field_before = first_work.field_before,
        field_after = last_work.field_after,
        kinetic_before = first_work.kinetic_before,
        kinetic_after = last_work.kinetic_after,
        field_defect = total(:field_defect),
        particle_defect = total(:particle_defect),
        coupling_defect = total(:coupling_defect),
        total_defect = total(:total_defect),
    )
    radiation === nothing && return work
    transfer = _empty_empic_radiation_transfer()
    for interval in intervals
        transfer = _add_empic_radiation(transfer, _ec_radiation_work(interval.work))
    end
    return merge(work, (radiation = transfer,))
end
function _empic_coupled_step!(
    es::Union{EMPIC,EMPIC1D},
    species::AbstractVector,
    dt::Real;
    endpoint = nothing,
    radiation_owner = nothing,
)
    work = es.collection
    schedule = work.schedule
    _ec_acquire(schedule)
    try
        if radiation_owner !== nothing
            radiation_owner isa RadiatingEMPICStepper &&
                radiation_owner.inner === es &&
                radiation_owner.species === species &&
                radiation_owner.busy[] &&
                schedule.radiation === radiation_owner.coefficients ||
                throw(ArgumentError("coupled radiation owner or coefficient binding differs"))
        end
        schedule.endpoint_coulomb == (endpoint !== nothing) ||
            throw(ArgumentError("advance endpoint Coulomb through its collisional owner"))
        species = _ec_members(es, species)
        T = eltype(es.rho_n)
        D = length(es.g.n)
        duration = _require_resolved_dt(
            "coupled step",
            _validated_nonnegative_dt(T, dt; name = "coupled EMPIC"),
        )
        isfinite(dt) && dt >= 0 && (iszero(dt) || !_particle_stored_zero(duration)) ||
            throw(ArgumentError("coupled nonzero duration must survive conversion"))
        _require_original_dt("coupled step", duration, dt)
        meter = _ec_meter(iszero(duration) ? schedule.phase.admission_control : schedule.control)
        charges = _ec_ready(es, species, meter)
        _particle_stored_zero(duration) && return es
        original = schedule.phase
        radiation = schedule.radiation
        control = schedule.control
        proposal = schedule.proposal
        admission_costs = _ec_costs(meter)
        _empic_collection_prepare!(es, species)
        symmetric = endpoint !== nothing && endpoint.owner.split === :coulomb_field_coulomb
        half = symmetric && endpoint.active ? _collisional_empic_half_duration(duration) : duration
        opening_coulomb = if symmetric && endpoint.active
            before = NamedTuple[deepcopy(_checkpoint_particle_state(ps)) for ps in work.staged]
            _ec_charge!(meter, :report_cells, _ec_report_cells(before))
            _collisional_empic_coupled_candidate!(endpoint, work.staged, half)
            transfer = _ec_endpoint_coulomb_transfer(before, work.staged, work.mobile)
            (; before, transfer)
        elseif symmetric
            (before = nothing, transfer = _ec_zero_coulomb())
        else
            nothing
        end
        stage = work.stage
        start, finish = original.time, original.time + _exact_rational(duration)
        source, elapsed, clock_value = start, original.elapsed, stage.time[]
        H = copy(original.interval)
        a = deepcopy(original.last)
        b = deepcopy(original.next)
        _ec_charge!(meter, :report_cells, Base.checked_mul(6, length(work.mobile)))
        historical_proposal = deepcopy(proposal)
        initial_calendar = (interval = copy(H), last = deepcopy(a), next = deepcopy(b))
        intervals = NamedTuple[]
        rejections = NamedTuple[]
        decisions = NamedTuple[]
        base = 1
        next_h = original.next_h
        target = _empic_collection_charge_target(es, work, charges)
        while source < finish
            origin_species = _ec_copy_species(work.staged, Val(D), T)
            origin_fields = _ec_copy_fields(_empic_event_fields(stage))
            for i in eachindex(work.mobile)
                work.mobile[i] || continue
                bootstrap = es.step[] == 0 && isempty(intervals) && iszero(H[i])
                if bootstrap || b[i] == source
                    _ec_restore_fields!(stage, origin_fields)
                    decision = _ec_nominal_decision!(
                        stage,
                        origin_species,
                        work.mobile,
                        proposal,
                        i,
                        source,
                        H[i],
                        bootstrap,
                        meter,
                    )
                    length(decisions) < proposal.budget - length(intervals) ||
                        throw(ArgumentError("coupled nominal decision/event budget exhausted"))
                    _ec_charge!(meter, :report_cells, 1)
                    push!(decisions, decision)
                    H[i], a[i], b[i] =
                        decision.selected, source, source + _exact_rational(decision.selected)
                end
            end
            calendar = (time = start, next = b)
            edge, base = _empic_event_next(calendar, work.mobile, source, finish, base, es.n_sub)
            delta = min(_exact_rational(next_h), edge - source)
            while true
                delta >= _exact_rational(control.h_min) ||
                    throw(ArgumentError("coupled source gap fell below h_min"))
                h = _empic_event_interval(T, delta)
                control.h_min <= h <= control.h_max ||
                    throw(ArgumentError("coupled actual interval is outside h_min/h_max"))
                next_public, _ = _validated_step_clock(clock_value, es.step[], h)
                next_public > clock_value ||
                    throw(ArgumentError("coupled public clock cannot advance"))
                before = _ec_costs(meter)
                outcome = try
                    _ec_pair!(
                        stage,
                        origin_species,
                        origin_fields,
                        work.mobile,
                        target,
                        h,
                        delta,
                        clock_value,
                        next_public,
                        source,
                        elapsed,
                        control,
                        meter;
                        radiation,
                    )
                catch failure
                    failure isa _EMPICCoupledReject || rethrow()
                    rejected = (
                        dt = h,
                        source = source,
                        delta = delta,
                        clock_value = clock_value,
                        reason = failure.reason,
                        stage = failure.stage,
                        species = failure.species,
                        particle = failure.particle,
                        defect = failure.defect,
                        costs = _ec_cost_sub(_ec_costs(meter), before),
                    )
                    _ec_charge!(meter, :report_cells, 1)
                    push!(rejections, rejected)
                    nothing
                end
                if outcome === nothing
                    delta /= 2
                    continue
                end
                high, interval = outcome
                length(intervals) < proposal.budget - length(decisions) ||
                    throw(ArgumentError("coupled accepted interval/event budget exhausted"))
                cells = Base.checked_add(1, _ec_interval_cells(interval))
                _ec_charge!(meter, :report_cells, cells)
                push!(intervals, interval)
                empty!(work.staged)
                append!(work.staged, high)
                source, elapsed, clock_value =
                    source + delta, elapsed + _exact_rational(h), next_public
                stage.time[] = clock_value
                next_h = _ec_recommend(h, interval.norm, control)
                break
            end
        end
        _, count = _validated_step_clock(es.time[], es.step[], zero(T))
        stage.step[], stage.last_dt[], stage.last_sub_dt[] = count, duration, last(intervals).dt
        _ec_sync_magnetic!(stage)
        kind = es isa EMPIC ? :vector : :planar
        summary = _ec_sum_work(intervals, kind, radiation)
        report = (
            kind = kind,
            control = control,
            event_proposal = historical_proposal,
            configuration = _empic_event_configuration(es),
            n_sub = es.n_sub,
            start = start,
            finish = finish,
            requested = duration,
            elapsed_before = original.elapsed,
            elapsed_after = elapsed,
            public_before = es.time[],
            public_after = clock_value,
            step_before = es.step[],
            step_after = count,
            initial_calendar = initial_calendar,
            initial_next_h = original.next_h,
            cost_before = original.costs,
            costs = _ec_costs(meter),
            cost_after = _ec_cost_add(original.costs, _ec_costs(meter)),
            admission_costs = admission_costs,
            verification_costs = _ec_zero_costs(),
            initial_energy = original.initial_energy,
            defects_before = (
                field = original.field_defect,
                particle = original.particle_defect,
                coupling = original.coupling_defect,
            ),
            intervals = intervals,
            rejections = rejections,
            decisions = decisions,
            work_used = summary.work_used,
            work_raw = summary.work_raw,
            work_raw_transverse = summary.work_raw_transverse,
            particle_work = summary.particle_work,
            field_before = summary.field_before,
            field_after = summary.field_after,
            kinetic_before = summary.kinetic_before,
            kinetic_after = summary.kinetic_after,
            field_defect = summary.field_defect,
            particle_defect = summary.particle_defect,
            coupling_defect = summary.coupling_defect,
            total_defect = summary.total_defect,
            clock_defect = _exact_rational(clock_value) - _exact_rational(es.time[]) -
                           _exact_rational(duration),
        )
        opening_coulomb === nothing || (report = merge(report, (; opening_coulomb)))
        ledger = original.radiation
        if radiation !== nothing
            transfer = _ec_radiation_work(summary)
            report = merge(report, (radiation_before = ledger.total, radiation = transfer))
            ledger = (last = transfer, total = _add_empic_radiation(ledger.total, transfer))
        end
        coulomb = nothing
        if endpoint !== nothing
            # The accepted high-stage row in the field report stays pre-source.
            # Scatter only staged endpoint velocities. This consumes neither
            # another field-time interval nor a trajectory current row.
            _collisional_empic_coupled_candidate!(endpoint, work.staged, half)
            previous = _ec_coulomb_total(original.coulomb)
            transfer = _ec_endpoint_coulomb_transfer(
                last(intervals).high.species,
                work.staged,
                work.mobile,
            )
            if opening_coulomb !== nothing
                transfer = _ec_add_coulomb(opening_coulomb.transfer, transfer)
            end
            coulomb =
                (previous = previous, last = transfer, total = _ec_add_coulomb(previous, transfer))
        end
        _ec_published_cells(report) == meter.report_cells ||
            throw(ArgumentError("coupled report-cell reservation differs"))
        phase = _EMPICCoupledPhase{T}(
            finish,
            elapsed,
            H,
            a,
            b,
            next_h,
            original.initial_energy,
            original.field_defect + summary.field_defect,
            original.particle_defect + summary.particle_defect,
            original.coupling_defect + summary.coupling_defect,
            control,
            report.cost_after,
            report,
            ledger,
            coulomb,
        )
        verification = _ec_validate_phase(
            es,
            phase,
            work.staged,
            _empic_event_fields(stage),
            true,
            (clock_value, count, duration, last(intervals).dt),
            meter;
            recording_verification = true,
        )
        report = merge(
            report,
            (
                costs = _ec_costs(meter),
                cost_after = _ec_cost_add(original.costs, _ec_costs(meter)),
                verification_costs = verification,
            ),
        )
        phase = _EMPICCoupledPhase{T}(
            finish,
            elapsed,
            H,
            a,
            b,
            next_h,
            original.initial_energy,
            phase.field_defect,
            phase.particle_defect,
            phase.coupling_defect,
            control,
            report.cost_after,
            report,
            ledger,
            coulomb,
        )
        _ec_report_check(
            es,
            phase,
            work.staged,
            _empic_event_fields(stage),
            (clock_value, count, duration, last(intervals).dt),
            nothing;
            replay = false,
        )
        shadow = _ec_shadow(
            es,
            work.staged,
            _empic_event_fields(stage),
            species,
            (clock_value, count, duration, last(intervals).dt),
        )
        arrays = vcat(
            _ec_role_arrays((phase.interval, phase.last, phase.next, phase.report)),
            _empic_event_shadow_arrays(shadow),
        )
        _ec_independent(arrays)
        _empic_collection_validate_storage(es, species)
        for array in arrays, ps in species
            _mightalias_particle_storage(array, ps) &&
                throw(ArgumentError("coupled candidate/report aliases public particles"))
        end
        if radiation_owner === nothing
            _ec_publish!(es, work, phase, shadow; particles = true)
        else
            accepted = _radiating_coupled_trial(radiation_owner, phase, stage)
            _ec_publish!(es, work, phase, shadow; particles = true)
            _radiating_publish!(radiation_owner, accepted)
        end
        return es
    finally
        _ec_release(schedule)
    end
end
function _ec_closed(value, arrays = IdDict{Any,Bool}(); depth = 0)
    # Schema4 has a fixed nonrecursive packet hierarchy;32 exceeds its actual
    # stage/particle/cut nesting while bounding malformed input traversal.
    depth <= 32 || throw(ArgumentError("coupled receipt exceeds its closed schema nesting bound"))
    if value === nothing || value isa Union{Bool,Symbol,String,Int,UInt64,UInt32,BigInt,CIC,TSC,PCS}
        return nothing
    elseif value isa _EMPICCoupledQ
        _ec_q(value) || throw(ArgumentError("coupled exact numeric receipt is invalid"))
    elseif value isa Union{Float32,Float64}
        isfinite(value) || throw(ArgumentError("coupled numeric receipt is nonfinite"))
    elseif value isa NamedTuple || value isa Tuple
        foreach(entry -> _ec_closed(entry, arrays; depth = depth + 1), value)
    elseif value isa Array || value isa BitVector
        haskey(arrays, value) &&
            throw(ArgumentError("coupled receipt repeats an array role or contains a cycle"))
        arrays[value] = true
        eltype(value) in (Bool, Int, UInt64, UInt32) && return nothing
        if eltype(value) in (Float32, Float64)
            all(isfinite, value) || throw(ArgumentError("coupled numeric receipt is nonfinite"))
            return nothing
        end
        all(i -> isassigned(value, i), eachindex(value)) ||
            throw(ArgumentError("coupled receipt has unassigned entries"))
        foreach(entry -> _ec_closed(entry, arrays; depth = depth + 1), value)
    else
        throw(ArgumentError("coupled receipt contains an unsupported value type $(typeof(value))"))
    end
    return nothing
end
function _ec_snapshot_check(es, record)
    T = eltype(es.rho_n)
    D = length(es.g.n)
    record isa NamedTuple &&
        keys(record) == (:species, :fields) &&
        record.species isa Vector &&
        length(record.species) == length(es.collection.mobile) ||
        throw(ArgumentError("coupled stage snapshot layout differs"))
    for ps in record.species
        ps isa NamedTuple &&
            keys(ps) == _CHECKPOINT_PARTICLE_FIELDS &&
            ps.x isa NTuple{D,Vector{T}} &&
            ps.v isa NTuple{3,Vector{T}} &&
            ps.weight isa Vector{T} &&
            ps.id isa Vector{UInt64} &&
            ps.tag isa Vector{UInt32} &&
            ps.q isa T &&
            ps.m isa T || throw(
            ArgumentError("coupled stage particle record requires canonical ordinary vectors"),
        )
        count = length(ps.weight)
        all(a -> axes(a, 1) == Base.OneTo(count), (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)) ||
            throw(DimensionMismatch("coupled stage particle sizes differ"))
    end
    _validate_checkpoint_fields(record.fields, _empic_event_fields(es))
    keys(record.fields) == keys(_empic_event_fields(es)) ||
        throw(ArgumentError("coupled stage field inventory has extra fields"))
    for value in values(record.fields), array in (value isa Tuple ? value : (value,))
        array isa Array{T,D} && size(array) == es.g.n && all(isfinite, array) ||
            throw(ArgumentError("coupled stage fields are invalid"))
    end
    populations = _ec_snapshot_populations(record, Val(D), T)
    _empic_collection_validate_population_values(es, populations, es.c, es.relativistic)
    return populations
end
function _ec_install_samples!(stage::EMPIC, ps, sample)
    _ensure_empic_electron_buffers!(stage, nparticles(ps))
    foreach(copyto!, stage.Ep, sample.E)
    foreach(copyto!, stage.Bp, sample.B)
    return nothing
end
function _ec_install_samples!(stage::EMPIC1D, ps, sample)
    _ensure_electron_buffers!(stage, nparticles(ps))
    copyto!(stage.Exp, sample.E[1])
    copyto!(stage.Eyp, sample.E[2])
    copyto!(stage.Bzp, sample.B[3])
    return nothing
end
function _ec_report_check(
    es::Union{EMPIC,EMPIC1D},
    phase::_EMPICCoupledPhase,
    species::AbstractVector,
    fields::NamedTuple,
    clock::Tuple,
    meter::Union{Nothing,_EMPICCoupledMeter};
    replay::Bool = true,
    recording_verification::Bool = false,
)
    r = phase.report
    T = eltype(es.rho_n)
    D = length(es.g.n)
    r isa NamedTuple || throw(ArgumentError("coupled report is absent"))
    r = r::NamedTuple
    radiation = es.collection.schedule.radiation
    opening_transfer = _ec_zero_coulomb()
    report_keys = if radiation !== nothing
        (_EC_REPORT_KEYS..., :radiation_before, :radiation)
    elseif es.collection.schedule.endpoint_coulomb && haskey(r, :opening_coulomb)
        (_EC_REPORT_KEYS..., :opening_coulomb)
    else
        _EC_REPORT_KEYS
    end
    keys(r) == report_keys || throw(ArgumentError("coupled report has noncanonical fields"))
    _ec_closed(r)
    r.kind === (es isa EMPIC ? :vector : :planar) &&
        _ec_identical(r.control, _ec_control(r.control, T, _ec_shape_domain(es.shape))) &&
        _ec_identical(r.control, phase.admission_control) &&
        _ec_identical(r.configuration, _empic_event_configuration(es)) ||
        throw(ArgumentError("coupled historical report policy/source differs"))
    p = r.event_proposal
    p isa NamedTuple &&
        keys(p) == (:cap, :adaptive, :minimum, :limits, :budget) &&
        p.cap isa Vector{T} &&
        p.minimum isa Vector{T} &&
        p.adaptive isa BitVector ||
        throw(ArgumentError("coupled historical calendar proposal differs"))
    proposal = _empic_event_proposal(
        es.collection.mobile,
        p.cap,
        p.adaptive,
        p.minimum,
        p.limits,
        p.budget,
        T,
    )
    _ec_identical(proposal, p) ||
        throw(ArgumentError("coupled historical calendar proposal differs"))
    r.n_sub isa Int &&
        1 <= r.n_sub <= p.budget &&
        r.requested isa T &&
        r.requested > 0 &&
        r.public_before isa T &&
        r.public_after isa T &&
        r.public_before >= 0 &&
        r.public_after > r.public_before &&
        r.step_before isa Int &&
        r.step_after isa Int &&
        0 <= r.step_before < r.step_after &&
        r.step_after == Base.checked_add(r.step_before, 1) &&
        all(
            _ec_q,
            (
                r.start,
                r.finish,
                r.elapsed_before,
                r.elapsed_after,
                r.initial_energy,
                r.clock_defect,
            ),
        ) &&
        0 <= r.start < r.finish &&
        r.finish - r.start == _exact_rational(r.requested) &&
        0 <= r.elapsed_before < r.elapsed_after &&
        iszero(r.step_before) ==
        iszero(r.start) ==
        iszero(r.public_before) ==
        iszero(r.elapsed_before) || throw(ArgumentError("coupled report clocks differ"))
    time, step, full, fast = clock
    isequal((r.public_after, r.step_after, r.requested), (time, step, full)) &&
        r.finish == phase.time &&
        r.elapsed_after == phase.elapsed &&
        r.initial_energy == phase.initial_energy ||
        throw(ArgumentError("coupled report differs from complete phase"))
    r.initial_calendar isa NamedTuple &&
        keys(r.initial_calendar) == (:interval, :last, :next) &&
        r.initial_calendar.interval isa Vector{T} &&
        r.initial_calendar.last isa Vector{_EMPICCoupledQ} &&
        r.initial_calendar.next isa Vector{_EMPICCoupledQ} &&
        all(a -> axes(a, 1) == Base.OneTo(length(species)), values(r.initial_calendar)) &&
        r.initial_next_h isa T &&
        r.control.h_min <= r.initial_next_h <= r.control.h_max ||
        throw(ArgumentError("coupled report initial calendar/controller differs"))
    for costs in (r.cost_before, r.costs, r.cost_after, r.admission_costs, r.verification_costs)
        _ec_costs_check(costs)
    end
    r.cost_after == phase.costs == _ec_cost_add(r.cost_before, r.costs) ||
        throw(ArgumentError("coupled cumulative work counters differ"))
    # Admission reads the previous report. Only the new report reserves cells.
    iszero(r.admission_costs.report_cells) && iszero(r.verification_costs.report_cells) ||
        throw(ArgumentError("coupled replay cannot reserve report cells"))
    if r.step_before == 0
        count = _ec_count_particles(species)
        _ec_seed_work(r.cost_before, Base.checked_mul(2, count)) &&
            _ec_seed_work(r.admission_costs, count) &&
            _ec_seed_transforms(es, r.control, r.cost_before.fft_calls, r.admission_costs.fft_calls) ||
            throw(ArgumentError("coupled first-step work counters differ"))
    else
        _ec_prior_work(es, species, r)
        _ec_clock_totals(
            r.public_before,
            r.step_before,
            r.start,
            r.elapsed_before,
            r.cost_before.trials,
        ) || throw(ArgumentError("coupled prior clocks differ from represented interval history"))
    end
    for name in _EC_COST_KEYS
        getproperty(r.costs, name) <= getproperty(r.control, Symbol("max_", name)) ||
            throw(ArgumentError("coupled operation exceeded its historical work cap"))
    end
    r.intervals isa Vector{NamedTuple} &&
        !isempty(r.intervals) &&
        r.rejections isa Vector{NamedTuple} &&
        r.decisions isa Vector{NamedTuple} ||
        throw(ArgumentError("coupled trial history containers differ"))
    isequal(phase.next_h, _ec_future_hint(phase, es.collection.schedule.control)) ||
        throw(ArgumentError("coupled future interval hint differs from historical admission"))
    length(r.intervals) + length(r.decisions) <= p.budget &&
        _ec_published_cells(r) == r.costs.report_cells ||
        throw(ArgumentError("coupled report event/cell bound differs"))
    _ec_independent(_ec_role_arrays(r))
    if haskey(r, :opening_coulomb)
        opening = r.opening_coulomb
        opening isa NamedTuple &&
            keys(opening) == (:before, :transfer) &&
            opening.transfer isa _EMPICEndpointCoulombTransfer ||
            throw(ArgumentError("coupled opening Coulomb receipt has invalid storage"))
        if opening.before === nothing
            opening.transfer == _ec_zero_coulomb() ||
                throw(ArgumentError("inactive coupled opening Coulomb source has a transfer"))
        else
            origin = first(r.intervals).origin
            _ec_snapshot_check(es, (species = opening.before, fields = origin.fields))
            opening.transfer ==
            _ec_endpoint_coulomb_transfer(opening.before, origin.species, es.collection.mobile) ||
                throw(ArgumentError("coupled opening Coulomb represented transfer differs"))
        end
        opening_transfer = opening.transfer
    end
    H = copy(r.initial_calendar.interval)
    a = deepcopy(r.initial_calendar.last)
    b = deepcopy(r.initial_calendar.next)
    for i in eachindex(es.collection.mobile)
        if r.step_before == 0 || !es.collection.mobile[i]
            _particle_stored_zero(H[i]) && iszero(a[i]) && iszero(b[i]) ||
                throw(ArgumentError("coupled initial inactive calendar differs"))
        else
            H[i] >= 2floatmin(T) &&
                _empic_valid_interval_sum(a[i], T) &&
                a[i] < r.start <= b[i] &&
                b[i] - a[i] == _exact_rational(H[i]) ||
                throw(ArgumentError("coupled initial pending calendar differs"))
        end
    end
    source, elapsed, clock_value = r.start, r.elapsed_before, r.public_before
    hint = r.initial_next_h
    base = 1
    dcursor = 1
    rcursor = 1
    trial_cost = _ec_zero_costs()
    extra_replay = _ec_zero_costs()
    decision_force = 0
    previous_high = nothing
    probe = _ec_new_stage(es)
    reasons = (
        :nonfinite_gather,
        :nonfinite_derivative,
        :nonfinite_velocity,
        :unsupported_velocity,
        :travel,
        :ambiguous_position,
        :nonfinite_current,
        :nonfinite_field,
        :field_constraint,
        :unresolved_continuity,
        :embedded_defect,
    )
    for interval in r.intervals
        interval isa NamedTuple && keys(interval) == _EC_INTERVAL_KEYS ||
            throw(ArgumentError("coupled interval fields differ"))
        before = _ec_snapshot_check(es, interval.origin)
        # A trial overwrites rho_n and the incoming currents. Replaying the
        # first trial alone therefore cannot verify those seed fields.
        previous_high === nothing &&
            iszero(r.step_before) &&
            _ec_seed_fields(interval.origin.fields)
        _ec_snapshot_check(es, interval.low)
        _ec_snapshot_check(es, interval.high)
        previous_high === nothing ||
            isequal(previous_high, interval.origin) ||
            throw(ArgumentError("coupled accepted physical history is discontinuous"))
        interval.source_before == source &&
            interval.elapsed_before == elapsed &&
            isequal(interval.public_before, clock_value) ||
            throw(ArgumentError("coupled interval origins differ"))
        for i in eachindex(es.collection.mobile)
            es.collection.mobile[i] || continue
            bootstrap = r.step_before == 0 && source == r.start && iszero(H[i])
            if bootstrap || b[i] == source
                dcursor <= length(r.decisions) ||
                    throw(ArgumentError("coupled report omitted a due nominal decision"))
                decision = r.decisions[dcursor]
                keys(decision) == (
                        :species,
                        :time,
                        :previous,
                        :bootstrap,
                        :selected,
                        :cap,
                        :upper,
                        :minimum,
                        :adaptive,
                        :limits,
                        :q,
                        :m,
                        :E1,
                        :B1,
                        :V1,
                        :halvings,
                    ) &&
                    decision.species == i &&
                    decision.time == source &&
                    isequal(decision.previous, H[i]) &&
                    decision.bootstrap === bootstrap ||
                    throw(ArgumentError("coupled nominal decision ordering differs"))
                sample = interval.stage0.forces[i]
                sample === nothing && throw(
                    ArgumentError("coupled nominal decision has no actual force-stage sample"),
                )
                _ec_install_samples!(probe, before[i], sample)
                choice = _empic_event_interval_choice(probe, p, before[i], i, H[i], bootstrap)
                expected = merge(
                    (species = i, time = source, previous = H[i], bootstrap = bootstrap),
                    choice,
                )
                _ec_identical(decision, expected) || throw(
                    ArgumentError("coupled nominal decision differs from canonical sampled policy"),
                )
                decision_force = Base.checked_add(decision_force, nparticles(before[i]))
                H[i], a[i], b[i] =
                    decision.selected, source, source + _exact_rational(decision.selected)
                dcursor += 1
            end
        end
        edge, base = _empic_event_next(
            (time = r.start, next = b),
            es.collection.mobile,
            source,
            r.finish,
            base,
            r.n_sub,
        )
        delta = min(_exact_rational(hint), edge - source)
        target = if replay
            charges = _pic_collection_charges(es.g, es.n0, before)
            _empic_collection_charge_target(es, es.collection, charges)
        else
            nothing
        end
        while rcursor <= length(r.rejections)
            rejected = r.rejections[rcursor]
            haskey(rejected, :source) && _ec_q(rejected.source) ||
                throw(ArgumentError("coupled rejected-trial receipt differs"))
            rejected.source == source || break
            keys(rejected) == (
                    :dt,
                    :source,
                    :delta,
                    :clock_value,
                    :reason,
                    :stage,
                    :species,
                    :particle,
                    :defect,
                    :costs,
                ) &&
                rejected.dt isa T &&
                r.control.h_min <= rejected.dt <= r.control.h_max &&
                _ec_q(rejected.delta) &&
                rejected.delta == delta &&
                isequal(rejected.dt, _empic_event_interval(T, delta)) &&
                rejected.clock_value isa T &&
                isequal(rejected.clock_value, clock_value) &&
                rejected.reason in reasons &&
                rejected.stage isa Symbol &&
                rejected.species isa Int &&
                rejected.particle isa Int &&
                rejected.species >= 0 &&
                rejected.particle >= 0 &&
                (rejected.defect === nothing || _ec_q(rejected.defect)) ||
                throw(ArgumentError("coupled rejected-trial receipt differs"))
            _ec_costs_check(rejected.costs)
            rejected.costs.trials == 1 && rejected.costs.report_cells == 0 ||
                throw(ArgumentError("coupled rejected-trial counters differ"))
            rejected.reason in (:embedded_defect, :field_constraint) &&
                !(rejected.defect !== nothing && rejected.defect > 1) &&
                throw(ArgumentError("coupled rejection has no failed measured defect"))
            rejected.reason === :travel &&
                !(rejected.defect !== nothing && rejected.defect >= 1) &&
                throw(ArgumentError("coupled travel rejection has no failed travel ratio"))
            # The creating call just ran these trials. Its historical verification
            # counters include a second execution of rejections only for radiation.
            # A later reader must replay every rejection and pay for it on its meter.
            if replay && (!recording_verification || radiation !== nothing)
                meter === nothing &&
                    throw(ArgumentError("coupled rejection replay requires a cost meter"))
                next_clock, _ = _validated_step_clock(clock_value, r.step_before, rejected.dt)
                prior_cost = _ec_costs(meter)
                failure = try
                    _ec_pair!(
                        probe,
                        before,
                        interval.origin.fields,
                        es.collection.mobile,
                        target,
                        rejected.dt,
                        delta,
                        clock_value,
                        next_clock,
                        source,
                        elapsed,
                        r.control,
                        meter;
                        radiation,
                    )
                    nothing
                catch error
                    error isa _EMPICCoupledReject || rethrow()
                    error
                end
                expected = (
                    rejected.reason,
                    rejected.stage,
                    rejected.species,
                    rejected.particle,
                    rejected.defect,
                )
                failure isa _EMPICCoupledReject &&
                    (
                        failure.reason,
                        failure.stage,
                        failure.species,
                        failure.particle,
                        failure.defect,
                    ) == expected &&
                    _ec_cost_sub(_ec_costs(meter), prior_cost) == rejected.costs ||
                    throw(ArgumentError("coupled rejected trial differs from canonical replay"))
                if radiation === nothing
                    extra_replay = _ec_cost_add(extra_replay, rejected.costs)
                end
            end
            trial_cost = _ec_cost_add(trial_cost, rejected.costs)
            delta /= 2
            rcursor += 1
        end
        delta >= _exact_rational(r.control.h_min) &&
            interval.source_after == source + delta &&
            interval.dt isa T &&
            isequal(interval.dt, _empic_event_interval(T, delta)) &&
            r.control.h_min <= interval.dt <= r.control.h_max &&
            interval.norm isa _EMPICCoupledQ &&
            0 <= interval.norm <= 1 &&
            interval.norm == maximum(values(interval.norms)) ||
            throw(ArgumentError("coupled accepted trial/halving/defect differs"))
        next_clock, _ = _validated_step_clock(clock_value, r.step_before, interval.dt)
        isequal(next_clock, interval.public_after) &&
            next_clock > clock_value &&
            interval.duration_defect == _exact_rational(interval.dt) - delta &&
            interval.addition_defect ==
            _exact_rational(next_clock) - _exact_rational(clock_value) -
            _exact_rational(interval.dt) &&
            interval.elapsed_after == elapsed + _exact_rational(interval.dt) ||
            throw(ArgumentError("coupled actual interval clock/materialization differs"))
        _ec_costs_check(interval.costs)
        interval.costs.trials == 1 && interval.costs.report_cells == 0 ||
            throw(ArgumentError("coupled accepted-trial work counters differ"))
        if replay
            fresh = try
                _, packet = _ec_pair!(
                    probe,
                    before,
                    interval.origin.fields,
                    es.collection.mobile,
                    target,
                    interval.dt,
                    delta,
                    clock_value,
                    next_clock,
                    source,
                    elapsed,
                    r.control,
                    meter;
                    radiation,
                )
                packet
            catch failure
                failure isa _EMPICCoupledReject || rethrow()
                throw(
                    ArgumentError(
                        "saved coupled accepted trial now fails its own historical admission: $(failure.reason)",
                    ),
                )
            end
            if interval.stage0 isa NamedTuple && haskey(interval.stage0, :stencil)
                fresh = _ec_expand_interval(es, fresh)
            end
            _ec_identical(interval, fresh) || throw(
                ArgumentError(
                    "coupled accepted trial differs from canonical source/force/field/rounding replay",
                ),
            )
        end
        trial_cost = _ec_cost_add(trial_cost, interval.costs)
        source, elapsed, clock_value = source + delta, interval.elapsed_after, next_clock
        hint = _ec_recommend(interval.dt, interval.norm, r.control)
        previous_high = interval.high
    end
    dcursor == length(r.decisions) + 1 &&
        rcursor == length(r.rejections) + 1 &&
        source == r.finish &&
        elapsed == r.elapsed_after &&
        isequal(clock_value, r.public_after) &&
        isequal(last(r.intervals).dt, fast) &&
        H == phase.interval &&
        a == phase.last &&
        b == phase.next ||
        throw(ArgumentError("coupled final clock/calendar/retry history differs"))
    previous_high !== nothing && isequal(previous_high.fields, fields) ||
        throw(ArgumentError("coupled report ending physical fields differ"))
    coulomb = phase.coulomb
    if coulomb === nothing
        _ec_species_records_equal(previous_high.species, species) ||
            throw(ArgumentError("coupled report ending particles differ"))
    else
        closing_transfer =
            _ec_endpoint_coulomb_transfer(previous_high.species, species, es.collection.mobile)
        coulomb.last == _ec_add_coulomb(opening_transfer, closing_transfer) ||
            throw(ArgumentError("coupled endpoint Coulomb represented transfer differs"))
    end
    expected_cost = _ec_cost_add(_ec_cost_add(r.admission_costs, r.verification_costs), trial_cost)
    expected_cost = merge(
        expected_cost,
        (
            force_evals = Base.checked_add(expected_cost.force_evals, decision_force),
            report_cells = r.costs.report_cells,
        ),
    )
    expected_cost == r.costs || throw(
        ArgumentError(
            "coupled operation counters omit actual admission/verification/trial/decision work",
        ),
    )
    summary = _ec_sum_work(r.intervals, r.kind, radiation)
    for name in keys(summary)
        _ec_identical(getproperty(r, name), getproperty(summary, name)) ||
            throw(ArgumentError("coupled accepted work aggregate differs"))
    end
    prior_loss = zero(_EMPICCoupledQ)
    if radiation !== nothing
        previous = r.radiation_before
        transfer = _ec_radiation_work(summary)
        previous isa _EMPICRadiationTransfer &&
            phase.radiation.last == transfer &&
            phase.radiation.total == _add_empic_radiation(previous, transfer) ||
            throw(ArgumentError("coupled cumulative radiation receipt differs"))
        _validate_empic_radiation_ledger(
            (last = previous, total = previous),
            r.step_before,
            any(!iszero, radiation);
            dyadic = false,
        )
        prior_loss = previous.energy
    end
    if coulomb !== nothing
        prior_loss -= coulomb.previous.energy + opening_transfer.energy
    end
    r.defects_before isa NamedTuple &&
        keys(r.defects_before) == (:field, :particle, :coupling) &&
        all(_ec_q, values(r.defects_before)) &&
        (r.step_before > 0 || all(iszero, values(r.defects_before))) &&
        r.field_before + r.kinetic_before - r.initial_energy + prior_loss ==
        sum(values(r.defects_before)) &&
        r.total_defect == r.field_defect + r.particle_defect + r.coupling_defect &&
        phase.field_defect == r.defects_before.field + r.field_defect &&
        phase.particle_defect == r.defects_before.particle + r.particle_defect &&
        phase.coupling_defect == r.defects_before.coupling + r.coupling_defect &&
        r.clock_defect ==
        _exact_rational(r.public_after) - _exact_rational(r.public_before) -
        _exact_rational(r.requested) ||
        throw(ArgumentError("coupled cumulative work/clock receipt differs"))
    return extra_replay
end
function _ec_species_records_equal(records, species)
    length(records) == length(species) || return false
    return all(zip(records, species)) do pair
        record, ps = pair
        isequal((record.q, record.m), (ps.q, ps.m)) && all(
            p -> isequal(p[1], p[2]),
            zip(
                (record.x..., record.v..., record.weight, record.id, record.tag),
                _empic_event_arrays(ps),
            ),
        )
    end
end
