const _IONIZING_ES_CHECKPOINT_KEYS = (
    :integrator,
    :schema_version,
    :source_policy,
    :inner,
    :runtime,
    :rng,
    :initial_neutral,
    :cross_section,
    :E_iz,
    :time,
    :step,
    :initial_counts,
    :initial_nextid,
    :nextid,
    :last,
    :total,
)
const _MOVING_IONIZING_ES_CHECKPOINT_KEYS = (_IONIZING_ES_CHECKPOINT_KEYS..., :neutral_velocity)
const _STREAM_IONIZING_ES_CHECKPOINT_KEYS =
    (_IONIZING_ES_CHECKPOINT_KEYS..., :neutral_streams, :birth_targets, :last_bath_work, :bath_work)
const _CELL_STOCK_IONIZING_ES_CHECKPOINT_KEYS = (
    _IONIZING_ES_CHECKPOINT_KEYS...,
    :cell_stock,
    :birth_targets,
    :last_bath_work,
    :bath_work,
    :cell_batch_rng_before,
    :cell_witnesses,
)
const _EXHAUSTED_CELL_STOCK_IONIZING_ES_CHECKPOINT_KEYS =
    (_CELL_STOCK_IONIZING_ES_CHECKPOINT_KEYS..., :cell_exhaust_configuration, :cell_exhaust_phase)
const _SUPPLIED_CELL_STOCK_IONIZING_ES_CHECKPOINT_KEYS = (
    _CELL_STOCK_IONIZING_ES_CHECKPOINT_KEYS...,
    :cell_supply_configuration,
    :cell_exhaust_configuration,
    :cell_reservoir_phase,
)
const _TRANSPORTED_CELL_STOCK_IONIZING_ES_CHECKPOINT_KEYS = (
    _SUPPLIED_CELL_STOCK_IONIZING_ES_CHECKPOINT_KEYS...,
    :cell_transport_configuration,
    :cell_transport_opening,
)
include("ionizing_es_impact_recoil_checkpoint.jl")
include("ionizing_es_maxwellian_target_checkpoint.jl")
include("ionizing_es_cell_maxwellian_checkpoint.jl")
const _ELASTIC_IONIZING_ES_CHECKPOINT_KEYS = (
    :integrator,
    :schema_version,
    :source_policy,
    :ionization,
    :elastic_configuration,
    :elastic_rng,
    :last_elastic,
    :total_elastic,
)
const _RECOMBINING_IONIZING_ES_CHECKPOINT_KEYS = (
    :integrator,
    :schema_version,
    :source_policy,
    :source,
    :configuration,
    :rng,
    :events,
    :last,
    :total,
)
const _PARTIAL_RECOMBINING_IONIZING_ES_CHECKPOINT_KEYS =
    (_RECOMBINING_IONIZING_ES_CHECKPOINT_KEYS..., :seeds, :births)
const _BALLISTIC_IONIZING_ES_CHECKPOINT_KEYS =
    (_PARTIAL_RECOMBINING_IONIZING_ES_CHECKPOINT_KEYS..., :transport)
const _REUSED_PRODUCT_IONIZING_ES_CHECKPOINT_KEYS =
    (_BALLISTIC_IONIZING_ES_CHECKPOINT_KEYS..., :product_uses)
const _RESIDENCE_IONIZING_ES_CHECKPOINT_KEYS =
    (_REUSED_PRODUCT_IONIZING_ES_CHECKPOINT_KEYS..., :residence_budget)

_ionizing_es_recombination_checkpoint_policy(::_IonizingESRecombination, ::Nothing) =
    (9, :cell_recombination_before_ionization_post_drift, _RECOMBINING_IONIZING_ES_CHECKPOINT_KEYS)
function _ionizing_es_recombination_checkpoint_policy(
    rec::_IonizingESPartialRecombination,
    ::Nothing,
)
    if rec.transport !== nothing
        return (
            11,
            :cell_partial_recombination_with_ballistic_products,
            _BALLISTIC_IONIZING_ES_CHECKPOINT_KEYS,
        )
    end
    return (
        10,
        :cell_partial_recombination_before_ionization_post_drift,
        _PARTIAL_RECOMBINING_IONIZING_ES_CHECKPOINT_KEYS,
    )
end
function _ionizing_es_recombination_checkpoint_policy(
    ::_IonizingESPartialRecombination,
    stock::_IonizingESProductStock,
)
    if _ionizing_es_residence(stock)
        return (
            14,
            :ballistic_residence_neutral_product_reuse_v2,
            _RESIDENCE_IONIZING_ES_CHECKPOINT_KEYS,
        )
    end
    if _ionizing_es_cell_local(stock)
        return (
            13,
            :cell_local_ballistic_neutral_product_reuse_v2,
            _REUSED_PRODUCT_IONIZING_ES_CHECKPOINT_KEYS,
        )
    end
    return (12, :ballistic_neutral_product_reuse_v2, _REUSED_PRODUCT_IONIZING_ES_CHECKPOINT_KEYS)
end

# A hazard interval includes its lower endpoint and excludes its upper
# endpoint. Scalar Xoshiro draws use precision(T) bits. Unequal-weight
# recombination instead scales a complete UInt64. Test the first grid
# point at or above the lower endpoint without rounding either hazard.
function _ionizing_es_possible_quantile(lower, upper, total, bits)
    upper > lower || return false
    iszero(lower) && return true
    count = BigInt(1) << bits
    draw = ceil(BigInt, count * lower / total)
    return draw * total < count * upper
end

include("ionizing_es_product_reuse_checkpoint.jl")

function _ionizing_es_checkpoint_policy(st)
    if st.impact_recoil !== nothing
        if st.stream_history !== nothing
            return st.cross_section isa _IonizingESTabulatedSection ?
                   (
                18,
                :finite_mass_jacobi_tabulated_stream_impact_post_drift,
                _STREAM_IMPACT_IONIZING_ES_CHECKPOINT_KEYS,
            ) :
                   (
                17,
                :finite_mass_jacobi_stream_impact_post_drift,
                _STREAM_IMPACT_IONIZING_ES_CHECKPOINT_KEYS,
            )
        end
        if st.cross_section isa _IonizingESTabulatedSection
            return (
                16,
                :finite_mass_jacobi_tabulated_impact_post_drift,
                _IMPACT_IONIZING_ES_CHECKPOINT_KEYS,
            )
        end
        return (15, :finite_mass_jacobi_impact_post_drift, _IMPACT_IONIZING_ES_CHECKPOINT_KEYS)
    end
    tabulated = st.cross_section isa _IonizingESTabulatedSection
    if st.thermal_bath isa _IonizingESCellMaxwellBath
        return _ionizing_es_cell_maxwell_checkpoint_policy(st, tabulated)
    elseif st.thermal_bath isa _IonizingESMaxwellBath
        return _ionizing_es_maxwell_checkpoint_policy(st.thermal_bath, tabulated)
    end
    if st.neutral_streams isa _IonizingESCellStock
        single_axis = length(st.inner.g.n) == 1
        version = single_axis ? (tabulated ? 26 : 25) : (tabulated ? 28 : 27)
        policy = if single_axis
            tabulated ? :tabulated_cold_cell_stock_post_drift : :cold_cell_stock_post_drift
        else
            tabulated ? :tabulated_cold_cartesian_stock_post_drift : :cold_cartesian_stock_post_drift
        end
        reservoir = st.neutral_streams.reservoir
        if reservoir !== nothing
            if reservoir.transport !== nothing
                return (
                    version + 24,
                    :cold_cell_stock_periodic_overlap_before_sources_v2,
                    _TRANSPORTED_CELL_STOCK_IONIZING_ES_CHECKPOINT_KEYS,
                )
            end
            if reservoir.supply !== nothing
                # Supply alone is exact and unrounded. Only its combination with
                # exhaust follows the rounded drain.
                supplied =
                    reservoir.exhaust === nothing ?
                    :cold_cell_stock_supplied_before_post_drift_ionization_v1 :
                    :cold_cell_stock_supplied_before_post_drift_ionization_v2
                return (version + 20, supplied, _SUPPLIED_CELL_STOCK_IONIZING_ES_CHECKPOINT_KEYS)
            end
            return (
                version + 16,
                :cold_cell_stock_post_reaction_residence_exhaust_v2,
                _EXHAUSTED_CELL_STOCK_IONIZING_ES_CHECKPOINT_KEYS,
            )
        end
        return (version, policy, _CELL_STOCK_IONIZING_ES_CHECKPOINT_KEYS)
    end
    if st.neutral_streams !== nothing
        return tabulated ?
               (
            8,
            :tabulated_neutral_quadrature_post_drift_backprime,
            _STREAM_IONIZING_ES_CHECKPOINT_KEYS,
        ) : (3, :neutral_quadrature_post_drift_backprime, _STREAM_IONIZING_ES_CHECKPOINT_KEYS)
    elseif _ionizing_es_moving(st)
        return tabulated ?
               (
            7,
            :tabulated_moving_cold_post_drift_backprime,
            _MOVING_IONIZING_ES_CHECKPOINT_KEYS,
        ) : (2, :moving_cold_post_drift_backprime, _MOVING_IONIZING_ES_CHECKPOINT_KEYS)
    end
    return tabulated ? (6, :tabulated_cold_post_drift_backprime, _IONIZING_ES_CHECKPOINT_KEYS) :
           (1, :cold_post_drift_backprime, _IONIZING_ES_CHECKPOINT_KEYS)
end

_ionizing_es_elastic_checkpoint_policy(::_IonizingESElasticNeutral) =
    (4, :cold_elastic_then_ionization_post_drift)
_ionizing_es_elastic_checkpoint_policy(::_IonizingESRecoilNeutral) =
    (5, :recoiling_elastic_then_ionization_post_drift)

const _IONIZING_ES_EXACT_COLD_RATE = :cold_exact_subnormal_rate_post_drift_backprime
const _IONIZING_ES_EXACT_COLD_DEPTH = :cold_exact_subnormal_depth_post_drift_backprime
const _IONIZING_ES_RESOLVED_THERMAL_DRIFT = :maxwellian_resolved_thermal_drift_v1
const _IONIZING_ES_EXACT_ELASTIC_DEPTH = :elastic_exact_subnormal_depth_then_ionization_post_drift
const _IONIZING_ES_RELATIVE_DEPTH = :elastic_exact_relative_depth_then_ionization_post_drift
_ionizing_es_depth_tag(policy) =
    policy === _IONIZING_ES_EXACT_ELASTIC_DEPTH || policy === _IONIZING_ES_RELATIVE_DEPTH

function _ionizing_es_checkpoint_snapshot(st::IonizingElectrostaticPIC, species::AbstractVector)
    _ionizing_es_validate_binding(st, species)
    _ionizing_es_boundary(st)
    version, policy, _ = _ionizing_es_checkpoint_policy(st)
    if st.exact_ionization_depth
        policy = _IONIZING_ES_EXACT_COLD_DEPTH
    elseif st.resolved_thermal_drift
        policy = _IONIZING_ES_RESOLVED_THERMAL_DRIFT
    elseif st.exact_subnormal_rate
        policy = version == 15 ? _IONIZING_ES_EXACT_IMPACT_RATE : _IONIZING_ES_EXACT_COLD_RATE
    end
    state = (
        integrator = :ionizing_espic,
        schema_version = version,
        source_policy = policy,
        inner = _checkpoint_state(st.inner, st.species),
        runtime = _collisional_runtime(),
        rng = deepcopy(st.rng),
        initial_neutral = st.initial_neutral,
        cross_section = _ionizing_es_cross_section_config(st.cross_section),
        E_iz = st.E_iz,
        time = st.time,
        step = st.step,
        initial_counts = st.initial_counts,
        initial_nextid = st.initial_nextid,
        nextid = st.nextid,
        last = st.last,
        total = st.total,
    )
    history = st.stream_history
    impact = st.impact_recoil
    cell_stock = st.neutral_streams
    if cell_stock isa _IonizingESCellStock
        state = merge(
            state,
            (
                cell_stock = copy(cell_stock.rows),
                birth_targets = copy(history.targets),
                last_bath_work = deepcopy(history.last_bath_work),
                bath_work = deepcopy(history.bath_work),
                cell_batch_rng_before = deepcopy(cell_stock.batch_rng_before),
                cell_witnesses = copy(cell_stock.witnesses),
            ),
        )
        reservoir = cell_stock.reservoir
        if reservoir !== nothing
            transport = reservoir.transport
            transport_opening = transport === nothing ? nothing : transport.opening
            _ionizing_es_validate_cell_reservoir(
                reservoir.phase,
                reservoir,
                cell_stock,
                history,
                st.inner.g,
                transport_opening,
                st.time,
                st.step,
                st.inner.last_dt[],
            )
            exhaust = deepcopy(_ionizing_es_cell_exhaust_record(reservoir.exhaust))
            phase = deepcopy(reservoir.phase)
            if reservoir.supply === nothing && transport === nothing
                state =
                    merge(state, (cell_exhaust_configuration = exhaust, cell_exhaust_phase = phase))
            else
                state = merge(
                    state,
                    (
                        cell_supply_configuration = deepcopy(
                            _ionizing_es_cell_supply_record(reservoir.supply),
                        ),
                        cell_exhaust_configuration = exhaust,
                        cell_reservoir_phase = phase,
                    ),
                )
            end
            if transport !== nothing
                config = _ionizing_es_cell_transport_record(transport)
                state = merge(
                    state,
                    (
                        cell_transport_configuration = config,
                        cell_transport_opening = deepcopy(transport_opening),
                    ),
                )
            end
        end
    elseif history !== nothing
        state = merge(
            state,
            (
                neutral_streams = deepcopy(st.neutral_streams),
                birth_targets = copy(history.targets),
                last_bath_work = deepcopy(history.last_bath_work),
                bath_work = deepcopy(history.bath_work),
            ),
        )
    elseif impact !== nothing ||
           st.thermal_bath isa _IonizingESMaxwellBath ||
           _ionizing_es_moving(st)
        state = merge(state, (neutral_velocity = st.neutral_velocity,))
    end
    thermal_bath = st.thermal_bath
    if thermal_bath isa _IonizingESCellMaxwellBath
        state = merge(state, _ionizing_es_cell_maxwell_checkpoint_fields(thermal_bath))
    elseif thermal_bath isa _IonizingESMaxwellBath
        state = merge(state, _ionizing_es_maxwell_checkpoint_fields(st, thermal_bath))
    end
    if impact !== nothing
        state = merge(
            state,
            (
                impact_configuration = _ionizing_es_impact_config(impact),
                impact_witnesses = deepcopy(impact.witnesses),
                impact_batch_rng_before = deepcopy(impact.batch_rng_before),
                last_impact = deepcopy(impact.last),
                total_impact = deepcopy(impact.total),
            ),
        )
    end
    elastic = st.elastic
    if elastic !== nothing
        elastic_version, elastic_policy = _ionizing_es_elastic_checkpoint_policy(elastic)
        if st.exact_elastic_depth
            elastic_policy =
                st.rounded_elastic_difference ? _IONIZING_ES_EXACT_ELASTIC_DEPTH :
                _IONIZING_ES_RELATIVE_DEPTH
        end
        state = (
            integrator = :ionizing_espic,
            schema_version = elastic_version,
            source_policy = elastic_policy,
            ionization = state,
            elastic_configuration = _ionizing_es_elastic_configuration(elastic),
            elastic_rng = deepcopy(elastic.rng),
            last_elastic = deepcopy(elastic.last),
            total_elastic = deepcopy(elastic.total),
        )
    end
    rec = st.recombination
    rec === nothing && return state
    product_stock = st.product_stock
    rec_version, rec_policy, _ = _ionizing_es_recombination_checkpoint_policy(rec, product_stock)
    record = (
        integrator = :ionizing_espic,
        schema_version = rec_version,
        source_policy = rec_policy,
        source = state,
        configuration = _ionizing_es_recombination_config(rec),
        rng = deepcopy(rec.rng),
        events = copy(rec.events),
        last = deepcopy(rec.last),
        total = deepcopy(rec.total),
    )
    if rec isa _IonizingESPartialRecombination
        record = merge(record, (seeds = map(copy, rec.seeds), births = copy(rec.births)))
        transport = rec.transport
        if transport !== nothing
            # Several products can share the live exact birth time. Each saved
            # rational must own its BigInts for the configuration codec.
            phase = (
                elapsed = deepcopy(transport.elapsed),
                intervals = copy(transport.intervals),
                origins = map(deepcopy, transport.origins),
            )
            record = merge(record, (transport = phase,))
        end
    end
    if product_stock !== nothing
        if _ionizing_es_residence(product_stock)
            record = merge(
                record,
                (
                    product_uses = map(deepcopy, product_stock.uses),
                    residence_budget = product_stock.residence_budget,
                ),
            )
        else
            record = merge(record, (product_uses = copy(product_stock.uses),))
        end
    end
    return record
end

# A direct request for the record must also check the recombination history. The two file
# writers already validate the complete snapshot before publication, including every donor
# trajectory and withdrawal, so they need only one replay.
function _checkpoint_state(st::IonizingElectrostaticPIC, species::AbstractVector)
    record = _ionizing_es_checkpoint_snapshot(st, species)
    st.recombination === nothing || _validate_checkpoint_state(record, st)
    return record
end

# These receipts are differences of sums of squared binary field values times
# the represented cell volume. No derivative mode exists on a one- or two-point axis.
function _ionizing_es_validate_field_work(work, g)
    ispow2(denominator(work)) && (iszero(work) || any(>(2), g.n)) ||
        throw(ArgumentError("source field work is impossible on this electrostatic grid"))
    return nothing
end

function _validate_ionizing_es_exchange(exchange, st::IonizingElectrostaticPIC)
    exchange isa _IonizingESExchange || throw(ArgumentError("invalid ionization receipt types"))
    x = exchange
    all(
            q -> denominator(q) > 0,
            (
                x.neutral,
                x.binding,
                x.kinetic_loss,
                x.birth_phase_energy,
                x.field_rounding,
                x.recoil...,
                x.birth_phase_momentum...,
            ),
        ) &&
        x.events >= 0 &&
        x.neutral >= 0 &&
        (st.impact_recoil !== nothing || x.kinetic_loss >= 0) &&
        x.binding == _exact_rational(st.E_iz) * x.neutral ||
        throw(ArgumentError("invalid represented ionization exchange"))
    _ionizing_es_validate_field_work(x.field_rounding, st.inner.g)
    if iszero(x.events)
        x == _zero_ionizing_es_exchange() ||
            throw(ArgumentError("a zero-event ionization receipt must be empty"))
    else
        x.neutral > 0 || throw(ArgumentError("ionization events require positive neutral debit"))
    end
    return nothing
end

# For a prescribed or sampled target U, each represented cooled component
# stays between its incident value and U. Thus |v-v'|² <= |v-U|²-|v'-U|².
# Apply Cauchy to the velocity changes and to their covariance with U.
# The latter reduces to exact frame work for a single target velocity.
function _ionizing_es_check_cooling(mass, loss, recoil, stock, work, binding)
    iszero(mass) && return nothing
    iszero(binding) &&
        !iszero(loss) &&
        throw(ArgumentError("zero binding energy cannot cool an ionizing primary"))
    # Rounding a component toward its target moves it at most twice as
    # far as the exact change. The stationary shortcut also rounds the
    # subtraction in the scale and the squared speed ratio. See the
    # derivation in IONIZING_ELECTROSTATIC.md.
    loss <= 16 * binding ||
        throw(ArgumentError("ionization kinetic loss exceeds the binding energy bound"))
    spread = 2 * mass * loss - sum(abs2, recoil)
    spread >= 0 || throw(ArgumentError("ionization recoil exceeds the primary kinetic loss"))
    if work !== nothing
        thermal = 2 * stock.mass * stock.energy - sum(abs2, stock.momentum)
        covariance = stock.mass * work - sum(map(*, recoil, stock.momentum))
        covariance^2 <= spread * thermal ||
            throw(ArgumentError("ionization target work exceeds the recorded velocity spread"))
    end
    return nothing
end

# Above the last interval with nonzero area, a table can forbid an
# entire earlier history. A single cooling event bounds its incident
# energy more tightly than its loss L. For relative velocity v, change
# d and mass M, M v⋅d = L + M |d|²/2 and M d is the recorded recoil.
function _ionizing_es_check_earlier_area(st, mass, count, loss, recoil, relative, uniform)
    section = st.cross_section
    section isa _IonizingESTabulatedSection || return nothing
    law = section.law
    last = something(findlast(!iszero, law.cross_section))
    held = last == length(law.energy) && law.above_table === :hold
    limit = law.energy[min(last + 1, length(law.energy))]
    weight = mass / _exact_rational(st.factors[1][2])
    if relative !== nothing
        # The mean relative energy may fall in a gap in the table,
        # unless all impacts had the same relative velocity.
        mean = relative / weight
        first = something(findfirst(!iszero, law.cross_section))
        low = law.energy[max(first - 1, 1)]
        if uniform || mean <= low || (!held && mean >= limit)
            _ionization_cross_section_at(law, mean) > 0 ||
                throw(ArgumentError("earlier impact energy has no available cross section"))
        end
    elseif !held
        minimum = loss
        if count == 1 && loss > 0
            change = sum(abs2, recoil) / mass
            minimum = (loss + change / 2)^2 / (2 * change)
        end
        limit > _exact_rational(st.E_iz) && (
            minimum < weight * limit || (minimum == weight * limit && law.cross_section[end] > 0)
        ) || throw(ArgumentError("earlier cooling exceeds the available cross section"))
    end
    return nothing
end

function _ionizing_es_check_earlier_births(
    s,
    st,
    last_stock,
    total_stock,
    history,
    maxwell,
    replay,
    feedback,
)
    last, total = s.last, s.total
    m = _exact_rational(st.factors[1][2])
    bath = maxwell === nothing ? history : maxwell
    # Product reuse replays all primary velocities with rational donor velocities.
    if replay === nothing && st.product_stock === nothing
        work = bath === nothing ? nothing : bath.last_bath_work
        _ionizing_es_check_cooling(
            m * last.neutral,
            last.kinetic_loss,
            last.recoil,
            last_stock,
            work,
            last.binding,
        )
    end
    total.events > last.events || return nothing
    stock = _ionizing_es_maxwell_combine(-, total_stock, last_stock)
    mass = m * (total.neutral - last.neutral)
    count = total.events - last.events
    loss = total.kinetic_loss - last.kinetic_loss
    recoil = map(-, total.recoil, last.recoil)
    work = bath === nothing ? nothing : bath.bath_work - bath.last_bath_work
    energy, momentum = stock.energy, stock.momentum
    if replay !== nothing
        frame_work =
            work === nothing ? sum(map(*, map(_exact_rational, st.neutral_velocity), recoil)) : work
        energy, momentum = _ionizing_es_check_impact_stock(
            st,
            replay.previous,
            stock,
            mass,
            total.binding - last.binding,
            count,
            loss,
            recoil,
            frame_work,
        )
    elseif st.product_stock === nothing
        _ionizing_es_check_cooling(mass, loss, recoil, stock, work, total.binding - last.binding)
        count == 1 &&
            loss > 0 &&
            all(iszero, recoil) &&
            throw(ArgumentError("a single cooling loss requires nonzero recoil"))
        _ionizing_es_check_earlier_area(st, mass, count, loss, recoil, nothing, false)
    end
    carried = map(+, momentum, map(-, total.birth_phase_momentum, last.birth_phase_momentum))
    kinetic = energy + total.birth_phase_energy - last.birth_phase_energy
    sum(abs2, carried) <= 2 * stock.mass * kinetic ||
        throw(ArgumentError("earlier newborn momentum exceeds the carried kinetic energy"))
    # The zero and Nyquist modes have no derivative. Back-priming
    # leaves momentum on these axes unchanged. With no active axis
    # anywhere, it leaves the whole represented kinetic energy unchanged.
    if feedback !== nothing
        momentum = feedback.earlier_births.momentum
        energy = feedback.earlier_births.energy
    end
    shape = st.inner.g.n
    for d = 1:3
        (d <= length(shape) && shape[d] > 2) ||
            carried[d] == momentum[d] ||
            throw(ArgumentError("earlier birth impulse requires an active electric component"))
    end
    any(>(2), shape) ||
        kinetic == energy ||
        throw(ArgumentError("earlier birth energy change requires a nonzero electric mode"))
    return nothing
end

function _ionizing_es_checkpoint_stream_history(s, st, e, recombination)
    s.birth_targets isa Vector{Int} && length(s.birth_targets) == s.total.events ||
        throw(ArgumentError("invalid ionizing ES target provenance"))
    s.last_bath_work isa _IonizingESQ &&
        s.bath_work isa _IonizingESQ &&
        denominator(s.last_bath_work) > 0 &&
        denominator(s.bath_work) > 0 &&
        (!iszero(s.last.events) || iszero(s.last_bath_work)) &&
        (!iszero(s.total.events) || iszero(s.bath_work)) &&
        (s.last.events != s.total.events || s.last_bath_work == s.bath_work) ||
        throw(ArgumentError("invalid ionizing ES target-frame work receipt"))
    old_events = s.total.events - s.last.events
    old_targets = view(s.birth_targets, 1:old_events)
    last_targets = view(s.birth_targets, old_events+1:s.total.events)
    old_weights, last_weights = if st.recombination === nothing
        start = s.initial_counts[1]
        (
            view(e.weight, start+1:start+old_events),
            view(e.weight, start+old_events+1:length(e.weight)),
        )
    elseif st.recombination isa _IonizingESPartialRecombination
        births = recombination.births
        (
            (record.weight for record in view(births, 1:old_events)),
            (record.weight for record in view(births, old_events+1:length(births))),
        )
    else
        weight = st.recombination.weight
        (Iterators.repeated(weight, old_events), Iterators.repeated(weight, s.last.events))
    end
    old_used, last_used = if _ionizing_es_cell_redistribution(st.neutral_streams)
        # The cell reservoir replay checks these birth debits against the
        # available supply and the saved opening inventory.
        (
            _ionizing_es_stream_debits(st, old_targets, old_weights),
            _ionizing_es_stream_debits(st, last_targets, last_weights),
        )
    else
        zeros_used = fill(zero(_IonizingESQ), length(st.neutral_streams))
        prior = _ionizing_es_stream_debits(st, old_targets, old_weights, zeros_used)
        prior, _ionizing_es_stream_debits(st, last_targets, last_weights, prior)
    end
    return _IonizingESStreamHistory(
        copy(s.birth_targets),
        map(+, old_used, last_used),
        last_used,
        deepcopy(s.last_bath_work),
        deepcopy(s.bath_work),
    )
end

_ionizing_es_cell_saved_phase(s, reservoir) =
    reservoir.supply === nothing && reservoir.transport === nothing ? s.cell_exhaust_phase :
    s.cell_reservoir_phase

_ionizing_es_cell_saved_transport(s, reservoir) =
    reservoir.transport === nothing ? nothing : s.cell_transport_opening

function _ionizing_es_replay_cell_stock(
    s,
    st,
    stock::_IonizingESCellStock{T},
    e,
    last_e,
    history,
) where {T}
    witnesses = s.cell_witnesses
    before = s.cell_batch_rng_before
    witnesses isa Vector{_IonizationCellWitness{T}} && length(witnesses) == s.last.events ||
        throw(ArgumentError("ionizing ES cell-stock witnesses differ from the accepted births"))
    opening_rows = first(last_e) - 1
    reservoir = stock.reservoir
    opening_inventory = if reservoir === nothing
        nothing
    else
        _ionizing_es_validate_cell_reservoir(
            _ionizing_es_cell_saved_phase(s, reservoir),
            reservoir,
            stock,
            history,
            st.inner.g,
            _ionizing_es_cell_saved_transport(s, reservoir),
            s.time,
            s.step,
            s.inner.last_dt,
        )
    end
    populated = if opening_inventory === nothing
        s.total.neutral - s.last.neutral < st.initial_neutral
    else
        any(>(0), opening_inventory)
    end
    if !_ionizing_es_cell_active(st, s.step, opening_rows, populated)
        before === nothing && isempty(witnesses) ||
            throw(ArgumentError("inactive ionizing ES cell stock contains batch operands"))
        return nothing
    end
    before isa Random.Xoshiro && before !== s.rng ||
        throw(ArgumentError("ionizing ES cell stock requires a detached opening Xoshiro state"))
    _validate_collisional_rng(before)
    replay = deepcopy(before)
    if opening_inventory === nothing
        opening_used = map(-, history.used, history.last_used)
        opening_inventory = _ionizing_es_cell_inventory(st, opening_used)
    end
    batch = _ionizing_es_cell_batch(st, stock, e.x, opening_inventory)
    me, dt = st.factors[1][2], s.inner.last_dt
    first_birth = s.total.events - s.last.events
    z = zero(_IonizingESQ)
    cooling = _IonizingESCooling(z, (z, z, z), z)
    k = 1
    # Source cooling changes only selected primary velocities. Closing positions
    # and other velocities are the original inputs to the latest selection.
    for p = 1:opening_rows
        witness = k <= length(witnesses) ? witnesses[k] : nothing
        selected = witness !== nothing && witness.primary_id == e.id[p]
        final = ntuple(c -> e.v[c][p], 3)
        incoming = selected ? witness.incoming : final
        all(isfinite, incoming) ||
            throw(ArgumentError("ionizing ES cell-stock replay requires finite primary velocity"))
        accepted = _ionization_select_target!(batch, incoming, me, st.E_iz, zero(T), dt, replay, p)
        accepted == selected ||
            throw(ArgumentError("ionizing ES cell-stock primary differs from RNG replay"))
        selected || continue
        newborn = last_e[k]
        batch.targets[k] == history.targets[first_birth+k] &&
            all(x -> isequal(x[newborn], x[p]), e.x) &&
            isequal(e.weight[newborn], e.weight[p]) ||
            throw(ArgumentError("ionizing ES cell-stock donor or newborn differs from replay"))
        frame = _ionization_event_frame(batch, k)
        cooled = _ionization_primary_after(frame, incoming, me, st.E_iz, zero(T))
        isequal(cooled, final) ||
            throw(ArgumentError("ionizing ES cell-stock cooled primary differs from replay"))
        _record_ionization_cooling!(cooling, incoming, cooled, me, e.weight[p], frame)
        k += 1
    end
    k == length(witnesses) + 1 &&
        cooling.kinetic_loss == s.last.kinetic_loss &&
        cooling.recoil == s.last.recoil &&
        cooling.bath_work == s.last_bath_work &&
        all(f -> isequal(getfield(replay, f), getfield(s.rng, f)), fieldnames(Random.Xoshiro)) ||
        throw(ArgumentError("ionizing ES cell-stock work or final RNG differs from batch replay"))
    return nothing
end

# Without recombination, earlier births are still in electron order but
# their step numbers are absent. Take the longest matching prefix in each
# step. Moving a possible birth earlier only makes more primaries available
# in later steps. The resulting partition needs the fewest intervals.
function _ionizing_es_previous_primaries(weights::Vector{T}, seeds, earlier, step) where {T}
    iszero(earlier) && return nothing
    stop = seeds + earlier
    # For a single weight the population growth bound already suffices.
    all(==(weights[1]), view(weights, 1:stop)) && return nothing
    positions = Dict{T,Vector{Int}}()
    for birth = (seeds+1):stop
        get!(Vector{Int}, positions, weights[birth])
    end
    for p = 1:stop
        rows = get(positions, weights[p], nothing)
        rows === nothing || push!(rows, p)
    end
    opening, previous, batch = seeds, 0, 1
    for birth = (seeds+1):stop
        rows = positions[weights[birth]]
        k = searchsortedlast(rows, previous) + 1
        if k > length(rows) || rows[k] > opening
            opening, k = birth - 1, 1
            batch += 1
        end
        rows[k] <= opening && batch < step || throw(
            ArgumentError("ionizing ES earlier births lack ordered primaries of their weights"),
        )
        previous = rows[k]
    end
    return nothing
end

# The old sampler already used the full squared speed when its norm
# was subnormal or out of range. For normal speeds the new depth tag
# is required exactly when the old probability would have been zero.
function _ionizing_es_depth_possible(
    rate::T,
    speed::T,
    dt::T,
    v,
    exact_depth,
    u = nothing,
) where {T}
    if isfinite(speed) && speed >= floatmin(T)
        old_zero = _collision_new_depth(rate, speed, dt)
        exact_depth || return !old_zero
        return old_zero && _collision_exact_probability(v, rate, dt, u) > 0
    end
    return !exact_depth && _collision_exact_probability(v, rate, dt, u) > 0
end

# A recovered incident velocity fixes the categorical probabilities as
# well as the combined probability. Competing streams retain their opening
# stock throughout the batch, including weights consumed on this step.
function _ionizing_es_cold_batch(st, phase, history)
    used = history === nothing ? nothing : map(-, history.used, history.last_used)
    remaining = phase.initial_neutral - phase.total.neutral + phase.last.neutral
    scale, law = _ionizing_es_target_law(st, st.cross_section)
    return _ionizing_es_target_batch(st, scale, law, remaining, used)
end

function _ionizing_es_stream_interval(batch, incoming, chosen)
    lower = upper = total = zero(_IonizingESQ)
    for j in eachindex(batch.rates)
        j == chosen && (lower = total)
        total += _ionization_velocity_hazard(batch, incoming, j)
        j == chosen && (upper = total)
    end
    return lower, upper, total
end

function _ionizing_es_stream_draw(batch, dt::T, velocity, chosen) where {T}
    # An interval at least one draw wide always contains a quantile.
    bounds, v = batch.bounds, map(_enclose, velocity)
    target, rate = bounds.velocities[chosen], bounds.rates[chosen]
    hazard = _bounded_hazard(T, bounds, v, target, rate)
    spacing = one(T) - prevfloat(one(T))
    width = _ionization_limit(bounds, v, 1) * _enclose(spacing)
    if _surely_draws(T, hazard * _enclose(dt)) && hazard.lower >= width.upper
        return true
    end
    incoming = map(_exact_rational, velocity)
    lower, upper, total = _ionizing_es_stream_interval(batch, incoming, chosen)
    return _ionization_hazard_probability(T, dt, total) > 0 &&
           _ionizing_es_possible_quantile(lower, upper, total, precision(T))
end

function _ionizing_es_recoil_velocity(m::T, final, last) where {T}
    Q = _exact_rational
    mass = Q(m) * last.neutral
    incoming = map((v, r) -> Q(v) + r / mass, final, last.recoil)
    stored = map(x -> _from_exact(T, x), incoming)
    all(isfinite, stored) && map(Q, stored) == incoming || return nothing
    return stored
end

# In a batch of one the entire recoil belongs to one primary. For each
# possible row, recover its stored incoming velocity before testing the
# threshold, the area at that energy, cooling and the target-frame loss.
function _ionizing_es_single_primary(st, e, p, history, phase, before)
    Q = _exact_rational
    T = typeof(e.m)
    last = phase.last
    final = map(v -> v[p], e.v)
    stored = _ionizing_es_recoil_velocity(e.m, final, last)
    stored === nothing && return false
    before === nothing || before == stored || return false
    n = history === nothing ? 0 : length(history.targets)
    _ionizing_es_primary_transition(st, e.m, stored, final, history, n, last) || return false

    # A positive cross section can still give zero probability at the
    # represented duration. Replay the opening rate without taking a draw.
    dt = phase.inner.last_dt
    remaining = phase.initial_neutral - phase.total.neutral + last.neutral
    section = st.cross_section
    if history === nothing && section isa Real
        rate, _ = _ionizing_es_target_rates(st, section, remaining)
        # Schemas 1 and 2 originally rounded the density times area to T.
        # Near half a subnormal unit this can change a zero probability
        # to a positive one or the reverse. The saved policy decides.
        if phase.source_policy === _IONIZING_ES_EXACT_COLD_RATE
            rate isa _IonizingESQ || return false
        elseif rate isa _IonizingESQ
            phase.source_policy === _IONIZING_ES_EXACT_COLD_DEPTH && return false
            rate = _from_exact(T, rate)
        end
        frame = _ionizing_es_moving(st) ? map(Q, st.neutral_velocity) : nothing
        if frame === nothing && rate isa T
            tagged = phase.source_policy === _IONIZING_ES_EXACT_COLD_DEPTH
            return _ionizing_es_depth_possible(rate, hypot(stored...), dt, stored, tagged)
        end
        probability = _ionization_candidate_probability(frame, stored, e.m, st.E_iz, rate, dt)
        return probability !== nothing && probability > 0
    end
    batch = _ionizing_es_cold_batch(st, phase, history)
    chosen = history === nothing ? 1 : history.targets[n]
    return _ionizing_es_stream_draw(batch, dt, stored, chosen)
end

function _ionizing_es_primary_transition(st, m::T, stored, final, history, n, last) where {T}
    Q = _exact_rational
    drift =
        history === nothing ? st.neutral_velocity : st.neutral_streams[history.targets[n]].velocity
    frame = map(Q, drift)
    energy = Q(m) * sum(abs2, map(-, map(Q, stored), frame)) / 2
    energy > Q(st.E_iz) || return false
    section = st.cross_section
    if section isa _IonizingESTabulatedSection
        iszero(_ionization_cross_section_at(section.law, energy)) && return false
    end
    if last !== nothing
        remaining = Q(m) * sum(abs2, map(-, map(Q, final), frame)) / 2
        (energy - remaining) * last.neutral == last.kinetic_loss || return false
    end
    if history === nothing && section isa Real && !_ionizing_es_moving(st)
        threshold = sqrt(T(2)) * sqrt(st.E_iz) / sqrt(m)
        return _ionization_primary_after(nothing, stored, m, st.E_iz, threshold) == final
    end
    return _ionization_primary_after(frame, stored, m, st.E_iz, zero(T)) == final
end

# No surviving parent moves after recombination. Only a later ionization
# can change its velocity, and only for an electron. Match such changes
# to distinct births in order, including their recorded target velocities.
function _ionizing_es_partial_survivors(st, phase, saved, e, i, last_e, history, uses)
    iszero(saved.last.events) && return nothing
    records = Dict{UInt64,Int}()
    for j = (length(saved.events)-saved.last.events+1):length(saved.events)
        event = saved.events[j]
        for s = 1:2
            iszero(event.after[s]) || (records[event.ids[s]] = j)
        end
    end
    isempty(records) && return nothing
    # For a partially removed electron the event records the incident
    # velocity. The surviving weight participates in any subsequent birth.
    known = changed = 0
    sums = uses === nothing && length(last_e) > 1 ? _IonizingESBinaryCooling() : nothing
    k = 0
    for (s, ps) in enumerate((e, i)), p in eachindex(ps.id)
        j = get(records, ps.id[p], 0)
        iszero(j) && continue
        event = saved.events[j]
        if haskey(saved, :transport)
            origin = saved.transport.origins[j]
            start = s == 1 ? origin.electron_position : origin.ion_position
            isequal(map(x -> x[p], ps.x), start) ||
                throw(ArgumentError("recombination survivor differs from the product origin"))
        end
        before = s == 1 ? event.electron_velocity : event.ion_velocity
        after = map(v -> v[p], ps.v)
        s == 1 && (known += 1)
        isequal(before, after) && continue
        s == 1 || throw(ArgumentError("recombination ion survivor changed velocity"))
        if sums !== nothing
            _record_ionization_cooling!(sums, before, after, e.m, e.weight[p], nothing)
            changed += 1
        end
        while true
            k += 1
            k <= length(last_e) ||
                throw(ArgumentError("recombination electron survivor lacks a matching birth"))
            birth = last_e[k]
            e.weight[p] == e.weight[birth] && all(x -> isequal(x[p], x[birth]), e.x) || continue
            n = phase.total.events - length(last_e) + k
            if uses !== nothing
                row = uses[n]
                isequal(before, row.before) && isequal(after, row.after) || continue
            else
                if length(last_e) == 1
                    Q = _exact_rational
                    mass = Q(e.m) * phase.last.neutral
                    recoil = map((u, v) -> mass * (Q(u) - Q(v)), before, after)
                    recoil == phase.last.recoil || continue
                end
                _ionizing_es_primary_transition(st, e.m, before, after, history, n, nothing) ||
                    continue
            end
            break
        end
    end
    # If every primary is known, or all births are already accounted
    # for by these changes, the lab loss and recoil are determined even
    # when several streams could have supplied the targets.
    if sums !== nothing && (known == first(last_e) - 1 || changed == length(last_e))
        lab = _ionizing_es_finish_cooling(sums, e.m)
        work =
            history === nothing ?
            sum(map(*, map(_exact_rational, st.neutral_velocity), phase.last.recoil)) :
            history.last_bath_work
        lab.recoil == phase.last.recoil && lab.kinetic_loss == phase.last.kinetic_loss + work ||
            throw(ArgumentError("ionization loss or recoil differs from recombination survivors"))
    end
    return (; records, events = saved.events)
end

# A survivor with a certain hit and a partially removed electron
# whose velocity changed must each occupy a row of the *same*
# ordered matching. Try the earliest match, reserving a birth for
# every remaining mandatory primary. Ambiguous repeated sites can
# require skipping an earlier optional match.
function _ionizing_es_ordered_births(matches, required, births, forced = nothing)
    budget = births - count(required)
    budget < 0 && return false
    k = 0
    for p in eachindex(required)
        if (required[p] || budget > 0) && matches(p, k + 1)
            k += 1
            required[p] || (budget -= 1)
        elseif required[p] || (forced !== nothing && forced(p, k))
            iszero(k) && return false
            return _ionizing_es_birth_prefixes(matches, required, births, forced)
        end
    end
    return k == births
end

# Keep disjoint intervals of reachable birth counts. An optional row
# can extend an interval by just one. A mandatory row advances every
# matching prefix by one and discards all others, possibly splitting
# the interval. Only two frontiers are needed.
function _ionizing_es_birth_prefixes(matches, required, births, forced = nothing)
    ranges = [0:0]
    next = UnitRange{Int}[]
    limit = births - count(required)
    for p in eachindex(required)
        empty!(next)
        minimum = births - (length(required) - p)
        must = required[p]
        limit += must
        for interval in ranges
            a, b = first(interval), last(interval)
            # Smaller prefixes have more stock. Once a miss is possible,
            # every larger prefix in the interval may also skip this row.
            a = max(a, minimum - 1)
            while a <= b && (must || (forced !== nothing && forced(p, a)))
                a < limit && matches(p, a + 1) && _ionizing_es_extend_prefix!(next, a + 1, a + 1)
                a += 1
            end
            a <= b || continue
            b < limit && matches(p, b + 1) && (b += 1)
            a = max(a, minimum)
            a <= b && _ionizing_es_extend_prefix!(next, a, b)
        end
        isempty(next) && return false
        ranges, next = next, ranges
    end
    return last(last(ranges)) == births
end

function _ionizing_es_extend_prefix!(ranges, a, b)
    if !isempty(ranges) && last(last(ranges)) + 1 >= a
        ranges[end] = first(last(ranges)):b
    else
        push!(ranges, a:b)
    end
    return nothing
end

# Unreacted primaries still have their incident velocities. A closing
# velocity with probability one therefore needs a corresponding birth.
# This is a necessary condition even when cooling changed that velocity.
function _ionizing_es_cold_survivors(st, phase, e, history)
    births = phase.last.events
    n = length(e.id) - births
    n > births && phase.step > 0 || return nothing
    remaining = phase.initial_neutral - phase.total.neutral + phase.last.neutral
    section = st.cross_section
    remaining > 0 && _ionizing_es_has_cross_section(section) || return nothing

    # Bound all relative speeds by four times the largest absolute
    # component. Allow a factor of two for rounding a subnormal rate.
    # Ordinary dilute cases need no per-primary hazard reconstruction.
    T = typeof(e.m)
    Q = _exact_rational
    h = phase.inner.last_dt
    u = maximum(v -> maximum(abs, view(v, 1:n)), e.v)
    if history === nothing
        u = max(u, maximum(abs, st.neutral_velocity))
    else
        u = max(u, maximum(row -> maximum(abs, row.velocity), st.neutral_streams))
    end
    scale, law = _ionizing_es_target_law(st, section)
    area = law === nothing ? 1 : maximum(law.cross_section)
    upper = 8Q(u) * scale * area * remaining
    _ionization_hazard_probability(T, h, upper) < 1 && return nothing

    rate, batch = if history === nothing && section isa Real
        _ionizing_es_target_rates(st, section, remaining)
    else
        used = history === nothing ? nothing : map(-, history.used, history.last_used)
        zero(T), _ionizing_es_target_batch(st, scale, law, remaining, used)
    end
    frame = _ionizing_es_moving(st) ? map(Q, st.neutral_velocity) : nothing
    required = falses(n)
    for p = 1:n
        v = map(a -> a[p], e.v)
        if batch === nothing
            probability = _ionization_candidate_probability(frame, v, e.m, st.E_iz, rate, h)
            probability === one(T) || continue
            # Files without the exact-rate tag can use the earlier rounded
            # scalar rate. Require certainty under both interpretations.
            if rate isa _IonizingESQ && phase.source_policy !== _IONIZING_ES_EXACT_COLD_RATE
                rounded = _from_exact(T, rate)
                _ionization_candidate_probability(frame, v, e.m, st.E_iz, rounded, h) === one(T) ||
                    continue
            end
        else
            incoming = map(Q, v)
            _, _, hazard = _ionizing_es_stream_interval(batch, incoming, 0)
            _ionization_hazard_probability(T, h, hazard) == 1 || continue
        end
        required[p] = true
    end
    return required
end

# A multi-birth scalar batch has no tag for its rate or depth rounding.
# Known incident velocities already passed the threshold check, except
# with zero binding where we must exclude zero relative speed here.
function _ionizing_es_scalar_draw(rate, dt::T, velocity, drift) where {T}
    speed = maximum(abs, map(-, velocity, drift))
    iszero(speed) && return false
    rounded = rate isa T ? rate : _from_exact(T, rate)
    # A single component suffices to prove a positive ordinary depth.
    # Near underflow test both current and historical rounding conventions.
    isfinite(speed) && rounded * speed * dt >= floatmin(T) && return true
    _collision_exact_probability(velocity, rate, dt, drift) > 0 && return true
    if all(iszero, drift)
        return _ionizing_es_depth_possible(rounded, hypot(velocity...), dt, velocity, false)
    end
    return rate isa _IonizingESQ && _collision_exact_probability(velocity, rounded, dt, drift) > 0
end

# Undo the latest cooling on any set containing every reacting primary.
# Unchanged electrons contribute the same moments before and after.
function _ionizing_es_incident_moments(st, e, rows, last, history)
    Q = _exact_rational
    weights = view(e.weight, rows)
    velocities = map(v -> view(v, rows), e.v)
    m = Q(e.m)
    mass = m * _exact_float_sum(weights)
    momentum = map(p -> m * p, _weighted_velocity_sum(weights, velocities))
    energy = m * _weighted_speed_square_sum(weights, velocities) / 2
    work =
        history === nothing ? sum(map(*, map(Q, st.neutral_velocity), last.recoil)) :
        history.last_bath_work
    return mass, map(+, momentum, last.recoil), energy + last.kinetic_loss + work
end

# Write a cooling loss per mass as |delta|²/2 + (after - drift)⋅delta.
# Each term of the dot product is nonnegative. If a whole component
# lies beyond every target, even the closest endpoint costs energy.
function _ionizing_es_recoil_floor(st, e, rows, last, history)
    Q = _exact_rational
    work = zero(_IonizingESQ)
    for d = 1:3
        r = last.recoil[d]
        iszero(r) && continue
        lo, hi = extrema(view(e.v[d], rows))
        a, b = if history === nothing
            st.neutral_velocity[d], st.neutral_velocity[d]
        else
            extrema(
                st.neutral_streams[j].velocity[d] for
                j in eachindex(history.last_used) if history.last_used[j] > 0
            )
        end
        (r > 0 ? hi >= a : lo <= b) ||
            throw(ArgumentError("primary recoil points away from every possible incident velocity"))
        work += r * clamp(zero(_IonizingESQ), Q(lo) - Q(b), Q(hi) - Q(a))
    end
    mass = Q(e.m) * last.neutral
    gap = 2 * mass * (last.kinetic_loss - work) - sum(abs2, last.recoil)
    gap >= 0 || throw(ArgumentError("primary recoil requires more than the recorded cooling"))
    # Equality in the weighted sum of squares forces every reacting
    # primary to have one common change and the same loss per mass.
    return iszero(gap) ? (; velocity = nothing, changed = nothing) : nothing
end

# A legacy multi-birth record lacks incoming velocities. Only rows at
# a birth site with the newborn weight could have reacted. Keep every
# candidate at repeated sites so no particular matching is assumed.
function _ionizing_es_cold_incident(st, e, last_e, last, history, residuals)
    n = first(last_e) - 1
    rows = if n == length(last_e)
        Base.OneTo(n)
    else
        key(p) = (e.weight[p], map(x -> x[p], e.x))
        sites = Set(key(p) for p in last_e)
        filter(p -> key(p) in sites, Base.OneTo(n))
    end
    length(rows) >= length(last_e) ||
        throw(ArgumentError("ionizing ES newborn lacks a matching ordered primary"))
    mass, momentum, energy = _ionizing_es_incident_moments(st, e, rows, last, history)
    spread = 2 * mass * energy - sum(abs2, momentum)
    spread >= 0 || throw(ArgumentError("incident primary momentum exceeds the energy budget"))
    iszero(spread) || return _ionizing_es_recoil_floor(st, e, rows, last, history)

    # At equality every candidate had one common, representable velocity.
    # A candidate with another closing velocity cannot have skipped its turn.
    velocity = map(x -> _from_exact(typeof(e.m), x / mass), momentum)
    all(isfinite, velocity) && map(x -> mass * _exact_rational(x), velocity) == momentum ||
        throw(ArgumentError("incident primary velocity is not representable"))
    changed = falses(n)
    for p in rows
        if residuals !== nothing
            j = get(residuals.records, e.id[p], 0)
            iszero(j) ||
                residuals.events[j].electron_velocity == velocity ||
                throw(ArgumentError("incident primary velocity differs from recombination"))
        end
        changed[p] = map(v -> v[p], e.v) != velocity
    end
    return (; velocity, changed)
end

# Schemas 1–14 have no primary IDs for ionization. The surviving primaries
# still precede the newborns, which were appended in primary order. Matching
# the first possible row leaves all later choices open, even at repeated
# positions. Product reuse also records each cooled primary velocity.
function _ionizing_es_validate_legacy_primaries(st, e, last_e, uses, history, phase, residuals)
    earlier = uses === nothing ? 0 : length(uses) - length(last_e)
    # Each component cools toward its target. With positive weights a
    # zero total loss fixes every incoming velocity, even when positive
    # binding is too small to change the stored values.
    unchanged = iszero(phase.last.kinetic_loss)
    multiple = uses === nothing && length(last_e) > 1
    incident = if multiple && !unchanged
        _ionizing_es_cold_incident(st, e, last_e, phase.last, history, residuals)
    end
    uniform_recoil = incident !== nothing && incident.velocity === nothing
    batch = if multiple && (residuals !== nothing || unchanged || incident !== nothing)
        if history === nothing && st.cross_section isa Real
            remaining = phase.initial_neutral - phase.total.neutral + phase.last.neutral
            first(_ionizing_es_target_rates(st, st.cross_section, remaining))
        else
            _ionizing_es_cold_batch(st, phase, history)
        end
    end
    # The opening hazards stay fixed throughout this batch. Reuse one
    # successful check for identical velocities, particularly on table knots.
    previous = Ref((0, st.neutral_velocity, st.neutral_velocity))
    function matches(primary, k)
        birth = last_e[k]
        isequal(e.weight[primary], e.weight[birth]) || return false
        all(x -> isequal(x[primary], x[birth]), e.x) || return false
        # A partial removal fixes the incoming velocity even when the
        # saved row appears unchanged after ionization.
        before = incident === nothing ? nothing : incident.velocity
        if residuals !== nothing && before === nothing
            j = get(residuals.records, e.id[primary], 0)
            iszero(j) || (before = residuals.events[j].electron_velocity)
        end
        if uses !== nothing
            before === nothing || isequal(before, uses[earlier+k].before) || return false
            isequal(map(v -> v[primary], e.v), uses[earlier+k].after) || return false
        elseif length(last_e) == 1
            _ionizing_es_single_primary(st, e, primary, history, phase, before) || return false
        elseif batch !== nothing && (before !== nothing || unchanged || uniform_recoil)
            after = map(v -> v[primary], e.v)
            event = phase.total.events - length(last_e) + k
            target = history === nothing ? 1 : history.targets[event]
            if uniform_recoil
                prev_target, prev_incoming, prev_after = previous[]
                if target == prev_target && after == prev_after
                    return before === nothing || before == prev_incoming
                end
                stored = _ionizing_es_recoil_velocity(e.m, after, phase.last)
                stored === nothing && return false
                before === nothing || before == stored || return false
                before = stored
            end
            incoming = something(before, after)
            unchanged && incoming != after && return false
            previous[] === (target, incoming, after) && return true
            if before !== nothing || !iszero(st.E_iz)
                _ionizing_es_primary_transition(
                    st,
                    e.m,
                    incoming,
                    after,
                    history,
                    event,
                    uniform_recoil ? phase.last : nothing,
                ) || return false
            end
            if batch isa Real
                _ionizing_es_scalar_draw(
                    batch,
                    phase.inner.last_dt,
                    incoming,
                    st.neutral_velocity,
                ) || return false
            else
                _ionizing_es_stream_draw(batch, phase.inner.last_dt, incoming, target) ||
                    return false
            end
            previous[] = (target, incoming, after)
        end
        return true
    end
    _ionizing_es_greedy_match(matches, first(last_e) - 1, length(last_e))
    return matches, incident === nothing ? nothing : incident.changed
end

# Specialize the walk on the selected matcher. Otherwise the scalar
# batch can box both indices on every row of a large checkpoint.
function _ionizing_es_greedy_match(matches, n, births)
    k = 0
    for primary = 1:n
        k == births && break
        matches(primary, k + 1) && (k += 1)
    end
    k == births || throw(ArgumentError("ionizing ES newborn lacks a matching ordered primary"))
    return nothing
end

function _ionizing_es_check_survivors(matches, e, last_e, required, residuals, source, forced)
    n = first(last_e) - 1
    if required === nothing
        residuals === nothing && forced === nothing && return nothing
        required = falses(n)
    end
    if residuals !== nothing
        for p = 1:n
            j = get(residuals.records, e.id[p], 0)
            iszero(j) && continue
            before = residuals.events[j].electron_velocity
            isequal(before, map(v -> v[p], e.v)) || (required[p] = true)
        end
    end
    forced === nothing && !any(required) && return nothing
    _ionizing_es_ordered_births(matches, required, length(last_e), forced) || throw(
        ArgumentError("$source survivors require a chance to escape ionization in birth order"),
    )
    return nothing
end

# FFTW plans are not part of the saved configuration. Their roundoff can
# differ even when a mode cancels. For component d the magnitude of the
# Poisson multiplier is bounded by 1/k_min[d]. Use the deposited variation
# as the source scale, independent of the field presented for validation.
function _ionizing_es_field_tolerance(replay, ne, g::FourierGrid{D,T}, d) where {D,T}
    (d > D || g.n[d] <= 2) && return zero(_IonizingESQ)
    lo, hi = extrema(ne)
    Q = _exact_rational
    scale = max(Q(maximum(abs, replay)), (Q(hi) - Q(lo)) / Q(g.kvec[d][2]))
    return Q(256eps(T)) * scale
end

function _ionizing_es_field_matches(saved, replay, ne, g, d)
    saved == replay && return true
    error = maximum(j -> abs(saved[j] - replay[j]), eachindex(saved, replay))
    return isfinite(error) &&
           _exact_rational(error) <= _ionizing_es_field_tolerance(replay, ne, g, d)
end

function _ionizing_es_before_births(ps::ParticleSet{D,T}, count) where {D,T}
    rows = Base.OneTo(nparticles(ps) - count)
    head(a) = view(a, rows)
    return ParticleSet{D,T}(
        map(head, ps.x),
        map(head, ps.v),
        head(ps.weight),
        head(ps.id),
        head(ps.tag),
        ps.q,
        ps.m,
    )
end

function _ionizing_es_replay_field_work(saved, es, species, last)
    # The survivors still occupy their post-removal positions. Cooling
    # changed velocities only, so omitting the tails recovers the density
    # just before the birth deposit.
    before = map(ps -> _ionizing_es_before_births(ps, last.events), species)
    work = _espic_collection_fields!(es, before)
    if work.ne == saved.ne
        iszero(last.field_rounding) ||
            throw(ArgumentError("ionization field work changed without a change in charge"))
        return nothing
    end
    g = es.g
    prior = _ionizing_es_field_energy(saved.E, g) - last.field_rounding
    return _ionizing_es_replay_energy(
        g,
        work,
        prior,
        "ionization field work differs from the pre-birth field",
    )
end

function _ionizing_es_replay_energy(g, work, prior, message)
    replay = _ionizing_es_field_energy(work.E, g)
    prior == replay && return nothing
    # The file may come from another FFT plan. The reverse triangle
    # inequality bounds |sqrt(prior) - sqrt(replay)|² by the field-error
    # energy. Square only when both sides are positive to avoid a root.
    error2 = sum(d -> _ionizing_es_field_tolerance(work.E[d], work.ne, g, d)^2, 1:3)
    bound = length(work.ne) * prod(_exact_rational, g.dx) * error2 / 2
    delta = prior + replay - bound
    delta <= 0 || delta^2 <= 4 * prior * replay || throw(ArgumentError(message))
    return nothing
end

# Ballistic products retain the two parent positions. Restore the weights
# before removal and insert the deleted rows in their original deposition
# order. No charged particle moved again after those events.
function _ionizing_es_before_removal!(prior, ps, s, phase, saved)
    recent = (length(saved.events)-saved.last.events+1):length(saved.events)
    earlier = phase.total.events - phase.last.events
    slots = Dict(saved.events[j].ids[s] => j for j in recent)
    stop = nparticles(ps) - phase.last.events
    count_before = stop + count(j -> iszero(saved.events[j].after[s]), recent)
    for a in (prior.x..., prior.v..., prior.weight, prior.id, prior.tag)
        resize!(a, count_before)
    end
    seeds = (first(row) for row in saved.seeds[s])
    births = (phase.initial_nextid + 2UInt64(b - 1) + UInt64(s - 1) for b = 1:earlier)
    p, row = 1, 0
    for id in Iterators.flatten((seeds, births))
        j = get(slots, id, 0)
        retained = p <= stop && ps.id[p] == id
        retained || !iszero(j) || continue
        row += 1
        if iszero(j)
            prior.weight[row] = ps.weight[p]
            for d in eachindex(ps.x)
                prior.x[d][row] = ps.x[d][p]
            end
        else
            prior.weight[row] = saved.events[j].before[s]
            origin = saved.transport.origins[j]
            position = s == 1 ? origin.electron_position : origin.ion_position
            for d in eachindex(ps.x)
                prior.x[d][row] = position[d]
            end
        end
        retained && (p += 1)
    end
    row == count_before && p == stop + 1 ||
        throw(ArgumentError("recombination replay lost a charged parent"))
    return nothing
end

function _ionizing_es_replay_removal_work(es, species, phase, saved)
    work = _espic_prepare_stages!(es, species)
    after = copy(work.ne)
    for s in eachindex(species)
        _ionizing_es_before_removal!(work.staged[s], species[s], s, phase, saved)
    end
    _espic_collection_fields!(es, work.staged)
    if work.ne == after
        iszero(saved.last.field_work) ||
            throw(ArgumentError("recombination field work changed without a change in charge"))
        return nothing
    end
    opening =
        _ionizing_es_field_energy(phase.inner.E, es.g) - phase.last.field_rounding -
        saved.last.field_work
    return _ionizing_es_replay_energy(
        es.g,
        work,
        opening,
        "recombination field work differs from the pre-removal field",
    )
end

# The ionizing owner always deposits the closing populations, including
# after a birth or removal. Verify in the solver's trial arrays only. The
# caller restores the original field bits and never publishes this replay.
function _ionizing_es_replay_fields(
    saved,
    es::ElectrostaticPIC{D,T},
    last = nothing,
    removal = nothing,
) where {D,T}
    g, work = es.g, _espic_collection(es)
    species = _checkpoint_populations(saved.species, Val(D), T)
    scratch = (work.ne, work.E..., work.density, g.cbuf, g.tbuf, g.abuf, g.sbuf)
    for field in (saved.ne, saved.E...)
        any(a -> _particle_arrays_mightalias(field, a), scratch) &&
            throw(ArgumentError("ionizing ES saved fields must not alias solver scratch"))
        any(ps -> _mightalias_particle_storage(field, ps), work.staged) &&
            throw(ArgumentError("ionizing ES saved fields must not alias staged particles"))
        any(ps -> _mightalias_particle_storage(field, ps), species) &&
            throw(ArgumentError("ionizing ES saved fields must not alias particles"))
    end
    _espic_collection_fields!(es, species)
    isequal(saved.ne, work.ne) ||
        throw(ArgumentError("ionizing ES saved charge differs from the closing populations"))
    for d = 1:3
        _ionizing_es_field_matches(saved.E[d], work.E[d], work.ne, g, d) ||
            throw(ArgumentError("ionizing ES saved electric field differs from Poisson replay"))
    end
    if last !== nothing && last.events > 0
        _ionizing_es_replay_field_work(saved, es, species, last)
    end
    removal === nothing ||
        _ionizing_es_replay_removal_work(es, species, removal.phase, removal.record)
    return nothing
end

function _validate_ionizing_es_checkpoint(
    s,
    st::IonizingElectrostaticPIC{D,T},
    elastic_rng,
    recombination = nothing,
) where {D,T}
    version, policy, expected = _ionizing_es_checkpoint_policy(st)
    _validate_checkpoint_container(s, expected)
    keys(s) == expected && s.integrator === :ionizing_espic && s.schema_version === version ||
        throw(ArgumentError("unsupported ionizing ES checkpoint schema or birth phase"))
    s.source_policy === policy ||
        (
            st.thermal_bath !== nothing &&
            s.source_policy === _IONIZING_ES_RESOLVED_THERMAL_DRIFT &&
            s.bath_batch_rng_before isa Random.Xoshiro
        ) ||
        (version == 15 && s.source_policy === _IONIZING_ES_EXACT_IMPACT_RATE) ||
        (
            version in (1, 2) &&
            (
                s.source_policy === _IONIZING_ES_EXACT_COLD_RATE ||
                (version == 1 && s.source_policy === _IONIZING_ES_EXACT_COLD_DEPTH)
            ) &&
            st.product_stock === nothing &&
            s.last isa _IonizingESExchange &&
            s.last.events == 1
        ) ||
        throw(
            ArgumentError(
                "unsupported ionizing ES checkpoint source policy $(repr(s.source_policy)); " *
                "this source requires $(repr(policy))",
            ),
        )
    streamed = st.stream_history !== nothing
    impact = st.impact_recoil
    cell_stock = st.neutral_streams
    if cell_stock isa _IonizingESCellStock
        typeof(s.cell_stock) === typeof(cell_stock.rows) &&
            isequal(s.cell_stock, cell_stock.rows) ||
            throw(ArgumentError("ionizing ES checkpoint prescribed cell stock differs"))
        reservoir = cell_stock.reservoir
        if reservoir !== nothing
            expected_exhaust = _ionizing_es_cell_exhaust_record(reservoir.exhaust)
            typeof(s.cell_exhaust_configuration) === typeof(expected_exhaust) &&
                isequal(s.cell_exhaust_configuration, expected_exhaust) ||
                throw(ArgumentError("ionizing ES checkpoint cell exhaust configuration differs"))
            if reservoir.supply !== nothing || reservoir.transport !== nothing
                expected_supply = _ionizing_es_cell_supply_record(reservoir.supply)
                typeof(s.cell_supply_configuration) === typeof(expected_supply) &&
                    isequal(s.cell_supply_configuration, expected_supply) ||
                    throw(ArgumentError("ionizing ES checkpoint cell supply configuration differs"))
            end
            if reservoir.transport !== nothing
                expected_transport = _ionizing_es_cell_transport_record(reservoir.transport)
                typeof(s.cell_transport_configuration) === typeof(expected_transport) &&
                    isequal(s.cell_transport_configuration, expected_transport) || throw(
                    ArgumentError("ionizing ES checkpoint cell transport configuration differs"),
                )
            end
        end
    elseif streamed
        typeof(s.neutral_streams) === typeof(st.neutral_streams) &&
            isequal(s.neutral_streams, st.neutral_streams) ||
            throw(ArgumentError("ionizing ES checkpoint neutral velocity quadrature differs"))
    elseif impact !== nothing ||
           st.thermal_bath isa _IonizingESMaxwellBath ||
           _ionizing_es_moving(st)
        s.neutral_velocity isa NTuple{3,T} && isequal(s.neutral_velocity, st.neutral_velocity) ||
            throw(ArgumentError("ionizing ES checkpoint neutral velocity differs"))
    end
    isequal(s.runtime, _collisional_runtime()) && s.rng isa Random.Xoshiro ||
        throw(ArgumentError("ionizing ES checkpoint requires its Xoshiro runtime and platform"))
    _validate_collisional_rng(s.rng)
    owned = (inner = s.inner, species = st.species, rng = st.rng, candidate_rng = st.candidate_rng)
    streams = (s.rng,)
    if elastic_rng !== nothing
        elastic_rng !== s.rng || throw(ArgumentError("saved source RNGs must be independent"))
        owned = merge(owned, (elastic = st.elastic,))
        streams = (s.rng, elastic_rng)
    end
    if recombination !== nothing
        owned = merge(owned, (recombination = st.recombination,))
    end
    _ionizing_es_validate_streams(
        s.rng,
        elastic_rng,
        recombination === nothing ? nothing : recombination.rng,
    )
    thermal_bath = st.thermal_bath
    if thermal_bath isa _IonizingESCellMaxwellBath
        typeof(s.neutral_cell_baths) === typeof(thermal_bath.rows) &&
            isequal(s.neutral_cell_baths, thermal_bath.rows) ||
            throw(ArgumentError("ionizing ES checkpoint cell Maxwellian configuration differs"))
        owned = merge(owned, (thermal_bath = thermal_bath,))
        streams = (
            streams...,
            s.neutral_cell_baths,
            s.cell_bath_remaining,
            s.birth_cell_targets,
            s.bath_witnesses,
            s.bath_batch_rng_before,
        )
        thermal_bath.transport === nothing ||
            (streams = (streams..., s.cell_bath_transport_opening))
    elseif thermal_bath isa _IonizingESMaxwellBath
        owned = merge(owned, (thermal_bath = thermal_bath,))
        streams = (streams..., s.birth_target_velocities, s.bath_witnesses, s.bath_batch_rng_before)
    end
    if cell_stock isa _IonizingESCellStock
        owned = merge(owned, (; cell_stock))
        streams = (streams..., s.cell_stock, s.cell_batch_rng_before, s.cell_witnesses)
    end
    if streamed
        _validate_checkpoint_configuration(
            merge(owned, (stream_history = st.stream_history,)),
            st.inner,
            (streams..., s.birth_targets),
        )
    else
        _validate_checkpoint_configuration(owned, st.inner, streams)
    end
    section = _ionizing_es_cross_section_config(st.cross_section)
    s.initial_neutral isa _IonizingESQ &&
        typeof(s.cross_section) === typeof(section) &&
        s.E_iz isa T &&
        isequal(
            (s.initial_neutral, s.cross_section, s.E_iz),
            (st.initial_neutral, section, st.E_iz),
        ) || throw(ArgumentError("ionizing ES checkpoint source configuration differs"))
    _validate_checkpoint_state(s.inner, st.inner)
    s.time isa T && s.step isa Int && s.inner.initialized === true ||
        throw(ArgumentError("ionizing ES checkpoint must be an initialized completed boundary"))
    _validate_ionizing_es_clock(s.time, s.step, s.inner.primed, s.inner.last_dt)
    _validate_ionizing_es_exchange(s.last, st)
    _validate_ionizing_es_exchange(s.total, st)
    product_stock = st.product_stock
    saved_exhaust = if thermal_bath isa _IonizingESMaxwellBath && thermal_bath.exhaust !== nothing
        _ionizing_es_maxwell_validate_removed(s.bath_total_exhaust)
    else
        nothing
    end
    s.last.events <= s.total.events &&
        s.last.neutral <= s.total.neutral &&
        (
            product_stock !== nothing ||
            _ionizing_es_cell_has_supply(cell_stock) ||
            s.total.neutral <= _ionizing_es_neutral_supply(st, s.time, saved_exhaust)
        ) &&
        (impact !== nothing || s.last.kinetic_loss <= s.total.kinetic_loss) &&
        (s.step != 0 || iszero(s.total.events)) ||
        throw(ArgumentError("ionizing ES source exchanges disagree with its history"))
    s.initial_counts isa NTuple{2,Int} && s.initial_nextid isa UInt64 && s.nextid isa UInt64 ||
        throw(ArgumentError("ionizing ES checkpoint id metadata differs"))
    length(s.inner.species) == 2 ||
        throw(ArgumentError("ionizing ES checkpoint requires both populations"))
    e, i = s.inner.species
    for (k, p) in enumerate((e, i))
        isequal((p.q, p.m), st.factors[k]) &&
            all(a -> a isa Vector, (p.x..., p.v..., p.weight, p.id, p.tag)) &&
            all(w -> isfinite(w) && w > 0, p.weight) ||
            throw(ArgumentError("saved ionizing ES particles differ from the fixed configuration"))
    end
    iszero(_espic_charges(st.inner, s.inner.species).net) ||
        throw(ArgumentError("saved ionizing ES charge must be exactly neutral"))
    if recombination === nothing
        _ionizing_es_history(
            e,
            i,
            s.initial_counts,
            s.initial_nextid,
            s.nextid,
            s.total.events,
            s.total.neutral,
        )
    else
        _validate_ionizing_es_removed_checkpoint(st, s, e, i, recombination)
    end
    _ionizing_es_validate_batch(st, s.step, s.initial_counts, s.last, s.total, length(e.weight))
    history = streamed ? _ionizing_es_checkpoint_stream_history(s, st, e, recombination) : nothing
    feedback, forced_products =
        product_stock === nothing ? (nothing, nothing) :
        _ionizing_es_replay_products(st, s, recombination)
    last_e = length(e.weight)-s.last.events+1:length(e.weight)
    last_i = length(i.weight)-s.last.events+1:length(i.weight)
    residuals = if st.recombination isa _IonizingESPartialRecombination
        uses = feedback === nothing ? nothing : recombination.product_uses
        _ionizing_es_partial_survivors(st, s, recombination, e, i, last_e, history, uses)
    end
    first_birth = s.total.events - s.last.events
    if recombination === nothing
        _ionizing_es_previous_primaries(e.weight, s.initial_counts[1], first_birth, s.step)
    end
    maxwell = if thermal_bath isa _IonizingESCellMaxwellBath
        _ionizing_es_replay_cell_maxwell_bath(s, st, thermal_bath, e, last_e)
    elseif thermal_bath isa _IonizingESMaxwellBath
        _ionizing_es_replay_maxwell_bath(s, st, thermal_bath, e, last_e)
    else
        nothing
    end
    last_stock, total_stock = if feedback !== nothing
        (feedback.last_stock, feedback.total_stock)
    elseif maxwell !== nothing
        (maxwell.last_debit, maxwell.total_debit)
    elseif history === nothing
        (_ionizing_es_bulk(st, s.last.neutral), _ionizing_es_bulk(st, s.total.neutral))
    else
        (_ionizing_es_stream_bulk(st, history.last_used), _ionizing_es_stream_bulk(st, history.used))
    end
    if impact === nothing
        s.last.birth_phase_energy >= -last_stock.energy &&
            s.total.birth_phase_energy - s.last.birth_phase_energy >=
            last_stock.energy - total_stock.energy ||
            throw(ArgumentError("ionizing ES source phase energy exceeds its physical birth stock"))
    end
    fields = (s.inner.E..., s.inner.ne)
    for (a, field) in enumerate(fields)
        field isa Array{T,D} || throw(ArgumentError("ionizing ES requires ordinary saved fields"))
        any(b -> _particle_arrays_mightalias(field, fields[b]), 1:(a-1)) &&
            throw(ArgumentError("ionizing ES saved fields must be independent"))
    end
    first_id = _ionization_pairs_after(s.initial_nextid, first_birth)
    for (k, (p, q)) in enumerate(zip(last_e, last_i))
        id = first_id + 2UInt64(k - 1)
        e.id[p] == id &&
            i.id[q] == id + one(UInt64) &&
            all(d -> isequal(e.x[d][p], i.x[d][q]), 1:D) || throw(
            ArgumentError("ionizing ES last birth pairs must retain their IDs and co-location"),
        )
    end
    _exact_float_sum(view(e.weight, last_e)) == s.last.neutral ||
        throw(ArgumentError("ionizing ES last neutral debit differs from saved birth weights"))
    if cell_stock isa _IonizingESCellStock
        _ionizing_es_replay_cell_stock(s, st, cell_stock, e, last_e, history)
    end
    replay =
        impact === nothing ? nothing :
        _ionizing_es_replay_impact(s, st, impact, e, i, last_e, last_i, history)
    matches = changed = nothing
    if s.last.events > 0
        # The energy before redepositing the newborns cannot be negative.
        s.last.field_rounding <= 0 ||
            s.last.field_rounding <= _ionizing_es_field_energy(s.inner.E, st.inner.g) ||
            throw(ArgumentError("ionization field work exceeds the closing field energy"))
        if replay === nothing && maxwell === nothing && !(cell_stock isa _IonizingESCellStock)
            uses = feedback === nothing ? nothing : recombination.product_uses
            matches, changed =
                _ionizing_es_validate_legacy_primaries(st, e, last_e, uses, history, s, residuals)
        end
        newborns = (
            _ionizing_es_birth_tail(_checkpoint_species(e, Val(D), T), first(last_e) - 1),
            _ionizing_es_birth_tail(_checkpoint_species(i, Val(D), T), first(last_i) - 1),
        )
        velocity = if replay !== nothing
            (pop, k) -> pop == 1 ? replay.outcomes[k].secondary : replay.outcomes[k].ion
        elseif feedback !== nothing
            (_, k) -> feedback.velocities[k]
        elseif maxwell isa _IonizingESCellMaxwellReplay
            (_, k) -> maxwell.targets[first_birth+k].velocity
        elseif maxwell !== nothing
            (_, k) -> maxwell.targets[first_birth+k]
        elseif history === nothing
            (_, k) -> st.neutral_velocity
        else
            (_, k) -> st.neutral_streams[history.targets[first_birth+k]].velocity
        end
        _validate_ionizing_es_birth_phase(
            st.inner.g,
            st.inner.shape,
            s.inner.E,
            s.inner.last_dt,
            newborns,
            velocity,
        )
        phase =
            _ionizing_es_birth_phase(newborns, replay === nothing ? last_stock : replay.reference)
        phase.energy == s.last.birth_phase_energy &&
            phase.momentum == s.last.birth_phase_momentum ||
            throw(ArgumentError("ionizing ES last newborn phase receipt differs from saved rows"))
    end
    if impact === nothing && thermal_bath === nothing && !(cell_stock isa _IonizingESCellStock)
        required = feedback === nothing ? _ionizing_es_cold_survivors(st, s, e, history) : nothing
        if changed !== nothing
            required = required === nothing ? changed : required .| changed
        end
        source = feedback === nothing ? "cold target" : "neutral product"
        _ionizing_es_check_survivors(
            matches,
            e,
            last_e,
            required,
            residuals,
            source,
            forced_products,
        )
    end
    _ionizing_es_check_earlier_births(
        s,
        st,
        last_stock,
        total_stock,
        history,
        maxwell,
        replay,
        feedback,
    )
    removal =
        if recombination !== nothing &&
           haskey(recombination, :transport) &&
           recombination.last.events > 0
            (phase = s, record = recombination)
        end
    _ionizing_es_replay_fields(s.inner, st.inner, s.last, removal)
    feedback === nothing || return feedback
    return maxwell === nothing ? history : maxwell
end

# A beam with one incident velocity and a cold gas has one centre of
# mass and one scattering radius. Untouched electrons lie on that sphere
# too. The mean squared distance from its centre follows from the outgoing
# kinetic energy and momentum, even when the directions differ.
function _ionizing_es_check_elastic_radius(st, velocity, drift, momentum, kinetic, mass)
    Q = _exact_rational
    T = eltype(velocity)
    m, n = Q(st.factors[1][2]), Q(st.elastic.mass)
    fraction = n / (m + n)
    relative = map((v, u) -> Q(v) - Q(u), velocity, drift)
    center = map((v, w) -> Q(v) - fraction * w, velocity, relative)
    radius2 = fraction^2 * sum(abs2, relative)
    measured2 = 2 * (kinetic - sum(map(*, momentum, center))) / mass + sum(abs2, center)
    # Include the absolute roundoff of the lab-frame centre, relative
    # norm, angular components and final sum, also in earlier files.
    # The floor allows subnormal spacing even for a beam near rest.
    scale = max(maximum(abs, velocity), maximum(abs, drift), floatmin(T))
    tolerance = Q(128eps(T)) * Q(scale)
    # |sqrt(measured2) - sqrt(radius2)| <= tolerance, without rounding.
    excess = measured2 + radius2 - tolerance^2
    excess <= 0 ||
        excess^2 <= 4 * measured2 * radius2 ||
        throw(ArgumentError("cold elastic beam disagrees with its scattering radius"))
    return nothing
end

# Undo the latest ionization and removal in moment space. The surviving
# primaries no longer contain the removed electron weight, while their
# cooling recoil and target-frame energy loss exclude the target work.
function _ionizing_es_check_elastic_moments(
    st,
    phase,
    rec,
    history,
    transfer,
    count,
    drift,
    depth_policy,
)
    transfer == _zero_ionizing_es_elastic_exchange() && return nothing
    Q = _exact_rational
    e, last = phase.inner.species[1], phase.last
    rows = Base.OneTo(length(e.weight) - last.events)
    mass, after, kinetic = _ionizing_es_incident_moments(st, e, rows, last, history)
    if rec !== nothing && rec.last.events > 0
        # A surviving residual is already in the primary sum above.
        m = Q(e.m)
        mass += m * rec.last.neutral
        linear = ntuple(_ -> _ExactProductSum(), 3)
        square = _ExactTripleSum()
        for j = (length(rec.events)-rec.last.events+1):length(rec.events)
            event = rec.events[j]
            w = haskey(event, :debit) ? event.debit : rec.configuration.weight
            for c = 1:3
                v = event.electron_velocity[c]
                _add_product!(linear[c], w, v)
                _add_product!(square, w, v, v)
            end
        end
        after = map((p, a) -> p + m * Q(a), after, linear)
        kinetic += m * Q(square) / 2
    end
    before = map(+, after, transfer.bath_momentum)
    for (p, k, incident) in
        ((after, kinetic, false), (before, kinetic + transfer.bath_energy, true))
        spread = 2 * mass * k - sum(abs2, p)
        spread >= 0 || throw(ArgumentError("elastic exchange exceeds the electron energy budget"))
        if count == 1 || iszero(spread)
            # Positive weights force every marker to share one represented
            # velocity at equality. A single marker always gives equality.
            stored = map(x -> _from_exact(typeof(e.m), x / mass), p)
            iszero(spread) && all(isfinite, stored) && map(x -> mass * Q(x), stored) == p ||
                throw(ArgumentError("elastic exchange cannot come from one electron velocity"))
            if incident && drift !== nothing
                # A cold reservoir fixes the incident speed. Earlier
                # recoiling baths rounded the velocity difference and,
                # initially, the density times area. Their subnormal rate
                # records have no sampler version, so check each law.
                g = map(-, stored, drift)
                speed = hypot(g...)
                rate = _ionizing_es_elastic_rate(st.elastic, st.inner.g)
                dt = phase.inner.last_dt
                isfinite(speed) && speed > 0 ||
                    throw(ArgumentError("elastic exchange requires a possible collision"))
                exact_depth = _ionizing_es_depth_tag(depth_policy)
                possible = if rate isa _IonizingESQ
                    !exact_depth && (
                        _collision_exact_probability(stored, rate, dt, drift) > 0 ||
                        _collision_probability(rate, speed, dt, g) > 0 ||
                        _ionizing_es_depth_possible(st.elastic.nσ, speed, dt, g, false)
                    )
                elseif depth_policy === _IONIZING_ES_EXACT_ELASTIC_DEPTH
                    # The first exact-depth sampler squared the rounded
                    # relative velocity. Replay only that law for its tag.
                    _ionizing_es_depth_possible(rate, speed, dt, g, true)
                else
                    _ionizing_es_depth_possible(rate, speed, dt, stored, exact_depth, drift)
                end
                possible || throw(ArgumentError("elastic exchange requires a possible collision"))
                _ionizing_es_check_elastic_radius(st, stored, drift, after, kinetic, mass)
            end
        end
    end
    return nothing
end

function _validate_ionizing_es_source_checkpoint(s, st, recombination)
    elastic = st.elastic
    elastic === nothing && return _validate_ionizing_es_checkpoint(s, st, nothing, recombination)
    expected = _ELASTIC_IONIZING_ES_CHECKPOINT_KEYS
    _validate_checkpoint_container(s, expected)
    version, policy = _ionizing_es_elastic_checkpoint_policy(elastic)
    exact_depth = _ionizing_es_depth_tag(s.source_policy)
    keys(s) == expected &&
        s.integrator === :ionizing_espic &&
        s.schema_version === version &&
        (s.source_policy === policy || exact_depth) ||
        throw(ArgumentError("unsupported ionizing ES elastic checkpoint schema or source order"))
    config = _ionizing_es_elastic_configuration(elastic)
    typeof(s.elastic_configuration) === typeof(config) &&
        isequal(s.elastic_configuration, config) ||
        throw(ArgumentError("ionizing ES elastic reservoir configuration differs"))
    s.elastic_rng isa Random.Xoshiro ||
        throw(ArgumentError("ionizing ES elastic restart requires a saved Xoshiro stream"))
    _validate_collisional_rng(s.elastic_rng)
    for receipt in (s.last_elastic, s.total_elastic)
        receipt isa _IonizingESElasticExchange &&
            all(q -> ispow2(denominator(q)), (receipt.bath_energy, receipt.bath_momentum...)) ||
            throw(ArgumentError("invalid ionizing ES elastic exchange receipt"))
    end
    phase = s.ionization
    history = _validate_ionizing_es_checkpoint(phase, st, s.elastic_rng, recombination)
    z = _zero_ionizing_es_elastic_exchange()
    removed_last = if recombination === nothing
        0
    elseif st.recombination isa _IonizingESPartialRecombination
        count(event -> event.step == phase.step && iszero(event.after[1]), recombination.events)
    else
        recombination.last.events
    end
    previous_count =
        Base.checked_add(length(phase.inner.species[1].weight) - phase.last.events, removed_last)
    (phase.step != 0 && previous_count > 0 || s.last_elastic == z) &&
        (phase.step != 0 && phase.initial_counts[1] > 0 || s.total_elastic == z) &&
        (phase.step != 1 || s.last_elastic == s.total_elastic) ||
        throw(ArgumentError("ionizing ES elastic exchange disagrees with its phase or inventory"))
    drift = _ionizing_es_cold_elastic_drift(elastic, s.last_elastic, s.total_elastic)
    if exact_depth
        # Only a normal incident speed can acquire this tag. Even for a
        # mixed beam, the smallest normal speed must give zero in the old law.
        rate = _ionizing_es_elastic_rate(elastic, st.inner.g)
        dt = phase.inner.last_dt
        drift !== nothing &&
            s.last_elastic != z &&
            rate isa typeof(dt) &&
            _collision_new_depth(rate, floatmin(typeof(dt)), dt) ||
            throw(ArgumentError("invalid elastic depth policy"))
    end
    _ionizing_es_check_elastic_moments(
        st,
        phase,
        recombination,
        history,
        s.last_elastic,
        previous_count,
        drift,
        s.source_policy,
    )
    return history
end

function _validate_checkpoint_state(s, st::IonizingElectrostaticPIC)
    rec = st.recombination
    rec === nothing && return _validate_ionizing_es_source_checkpoint(s, st, nothing)
    product_stock = st.product_stock
    version, policy, expected = _ionizing_es_recombination_checkpoint_policy(rec, product_stock)
    _validate_checkpoint_container(s, expected)
    keys(s) == expected &&
        s.integrator === :ionizing_espic &&
        s.schema_version === version &&
        s.source_policy === policy || throw(
        ArgumentError("unsupported ionizing ES recombination checkpoint schema or source order"),
    )
    config = _ionizing_es_recombination_config(rec)
    typeof(s.configuration) === typeof(config) &&
        isequal(s.configuration, config) &&
        s.rng isa Random.Xoshiro ||
        throw(ArgumentError("ionizing ES recombination settings or RNG differ"))
    _validate_collisional_rng(s.rng)
    records =
        rec isa _IonizingESPartialRecombination ? (s.rng, s.events, s.seeds, s.births) :
        (s.rng, s.events)
    if _ionizing_es_recombination_transport(rec) !== nothing
        records = (records..., s.transport)
    end
    owned = (source = s.source, recombination = rec, species = st.species)
    if product_stock !== nothing
        if _ionizing_es_residence(product_stock)
            s.residence_budget === product_stock.residence_budget ||
                throw(ArgumentError("ballistic residence checkpoint segment budget differs"))
        end
        records = (records..., s.product_uses)
        owned = (; owned..., product_stock)
    end
    _validate_checkpoint_configuration(owned, st.inner, records)
    return _validate_ionizing_es_source_checkpoint(s.source, st, s)
end

function _validate_ionizing_es_ballistic(
    st,
    phase,
    events,
    saved,
    transport::_IonizingESBallisticProducts{D,T},
) where {D,T}
    required = (:elapsed, :intervals, :origins)
    _validate_checkpoint_container(saved, required)
    keys(saved) == required &&
        saved.elapsed isa _IonizingESQ &&
        saved.intervals isa typeof(transport.intervals) &&
        saved.origins isa typeof(transport.origins) &&
        length(saved.origins) == length(events) ||
        throw(ArgumentError("ballistic product checkpoint layout differs"))

    Q = _exact_rational
    time = previous_dt = zero(T)
    elapsed = zero(_IonizingESQ)
    step = 0
    for run in saved.intervals
        run.count > 0 &&
            run.count <= phase.step - step &&
            isfinite(run.dt) &&
            run.dt >= 2floatmin(T) &&
            run.dt != previous_dt ||
            throw(ArgumentError("ballistic product checkpoint duration run is invalid"))
        time = _fixed_step_replayed_time(run.dt, run.count, time)
        elapsed += run.count * Q(run.dt)
        step += run.count
        previous_dt = run.dt
    end
    step == phase.step &&
        isequal(time, phase.time) &&
        isequal(previous_dt, phase.inner.last_dt) &&
        elapsed == saved.elapsed || throw(
        ArgumentError("ballistic product checkpoint clock differs from its accepted intervals"),
    )

    cursor = _ionizing_es_product_time_cursor()
    g = st.inner.g
    strides = _particle_cell_strides(g)
    for (event, origin) in zip(events, saved.origins)
        cursor, elapsed_at_birth =
            _ionizing_es_replay_product_time(saved.intervals, cursor, event.step)
        origin.ids == event.ids && origin.elapsed == elapsed_at_birth ||
            throw(ArgumentError("ballistic product checkpoint birth does not match its reaction"))
        _ionizing_es_product_charts(g, origin, strides)
    end
    return nothing
end

# Common-weight records lack step numbers. The latest receipt fixes the
# last batch. In each batch seed electrons may be unsorted, but precede
# all births, whose IDs increase in storage order.
function _ionizing_es_removal_batches(phase, events, latest)
    isempty(events) && return nothing
    first_id = phase.initial_nextid
    ordered(a, b) = a < first_id || a < b
    earlier = length(events) - latest
    for j = (earlier+2):length(events)
        ordered(events[j-1].ids[1], events[j].ids[1]) ||
            throw(ArgumentError("common-weight recombination events violate electron order"))
    end
    iszero(earlier) && return nothing

    # Pack each earlier step from the end with the longest ordered suffix.
    # Postponing a removal preserves its IDs and only increases the number
    # of primaries available to preceding steps. Thus if any assignment
    # works, this one does. Skip the empty prefix without iterating the clock.
    steps = phase.step - 1
    needed = phase.total.events - phase.last.events
    seeds = phase.initial_counts[1]
    while earlier > 0
        steps > 0 || throw(ArgumentError("too few steps for ordered recombination batches"))
        stop = earlier
        highest = zero(UInt64)
        while earlier > 0
            ids = events[earlier].ids
            earlier == stop || ordered(ids[1], events[earlier+1].ids[1]) || break
            highest = max(highest, ids...)
            earlier -= 1
        end
        # B pairs born before this step leave seeds+B-stop electrons
        # after removal, each able to ionize once. Both removed IDs must
        # already exist, including the higher ordinal of two different pairs.
        ordinal = highest < first_id ? 0 : Int((highest - first_id) >> 1) + 1
        needed = max(ordinal, Int(cld(widen(needed) + stop - seeds, 2)))
        steps -= 1
    end
    # Each of the remaining steps can at most double the population.
    iszero(needed) ||
        (seeds > 0 && (steps >= 8sizeof(Int) - 1 || cld(needed, seeds) < (1 << steps))) ||
        throw(ArgumentError("common-weight recombination needs births before their removal"))
    return nothing
end

# A pair at a known cell contributes max(w_e, w_i) to the hazard. A
# partner of unknown location may have shared that cell. For a removal
# at an unknown cell use the most favorable *single* cell, since the
# ions whose positions are known could not all have moved to one place.
function _ionizing_es_partner_sum(weights, we)
    sum = _ExactProductSum()
    for wi in weights
        _add_product!(sum, max(we, wi), one(we))
    end
    return _exact_rational(sum)
end

function _ionizing_es_possible_removal!(bins, cell, before, depth, weak = true)
    we, wi = before
    T = typeof(we)
    push!(get!(() -> T[], bins, cell), wi)
    weak || return nothing
    !iszero(_from_exact(T, depth * _exact_rational(max(we, wi)))) && return nothing
    if iszero(cell)
        weight = zero(_IonizingESQ)
        for (c, partners) in bins
            iszero(c) || (weight = max(weight, _ionizing_es_partner_sum(partners, we)))
        end
    else
        weight = _ionizing_es_partner_sum(bins[cell], we)
    end
    haskey(bins, 0) && (weight += _ionizing_es_partner_sum(bins[0], we))
    _ionizing_es_recombination_probability(T, depth * weight) > 0 ||
        throw(ArgumentError("recombination removal requires a positive probability"))
    return nothing
end

# Only ballistic histories retain all durations. If a single pair was
# too light to contribute a represented probability, recover that step's
# eligible ions from the validated seed, birth and removal lists. The
# earlier cells of untouched ions are unknown.
function _ionizing_es_earlier_removals(g, rate::T, phase, saved) where {T}
    stop = length(saved.events) - saved.last.events
    iszero(stop) && return nothing
    runs = saved.transport.intervals
    shortest = minimum(run -> run.dt, runs)
    lightest = minimum(row -> max(row.before...), view(saved.events, 1:stop))
    min_depth = _ionizing_es_recombination_depth(g, rate, shortest)
    !iszero(_from_exact(T, min_depth * _exact_rational(lightest))) && return nothing

    ions = Dict(saved.seeds[2])
    b = run = j = 1
    finish = runs[run].count
    while j <= stop
        step = saved.events[j].step
        while step > finish
            run += 1
            finish += runs[run].count
        end
        while b <= length(saved.births) && saved.births[b].step < step
            id = phase.initial_nextid + 2UInt64(b - 1) + one(UInt64)
            ions[id] = saved.births[b].weight
            b += 1
        end
        start = j
        while j <= stop && saved.events[j].step == step
            delete!(ions, saved.events[j].ids[2])
            j += 1
        end
        depth = _ionizing_es_recombination_depth(g, rate, runs[run].dt)
        if iszero(_from_exact(T, depth * _exact_rational(lightest)))
            bins = Dict(0 => collect(values(ions)))
            for k = (j-1):-1:start
                cell = saved.transport.origins[k].cell
                _ionizing_es_possible_removal!(bins, cell, saved.events[k].before, depth)
            end
        end
        for k = start:(j-1)
            row = saved.events[k]
            iszero(row.after[2]) || (ions[row.ids[2]] = row.after[2])
        end
    end
    return nothing
end

# Between two removals in a given cell, every untouched electron saw
# the same ion inventory. Only the heaviest needs to be tested.
function _ionizing_es_possible_escape!(bins, largest::Dict{Int,T}, cell, depth) where {T}
    we = pop!(largest, cell, zero(T))
    iszero(we) && return nothing
    lower = depth * _ionizing_es_partner_sum(bins[cell], we)
    _ionizing_es_recombination_probability(T, lower) < 1 ||
        throw(ArgumentError("unpaired survivors require a chance to escape recombination"))
    return nothing
end

function _ionizing_es_possible_draws(g::FourierGrid{D,T}, rec, phase, saved, e, i) where {D,T}
    ne, ni = length(e.id) - phase.last.events, length(i.id) - phase.last.events
    n = saved.last.events
    recent = view(saved.events, (length(saved.events)-n+1):length(saved.events))
    common = rec isa _IonizingESRecombination
    depth = _ionizing_es_recombination_depth(g, rec.rate, phase.inner.last_dt)
    low = common ? rec.weight : minimum(row -> max(row.before...), recent; init = T(Inf))
    weak = n > 0 && iszero(_from_exact(T, depth * _exact_rational(low)))
    # Count even the later, completely removed ions in the upper bound.
    high = if common
        rec.weight
    else
        max(
            maximum(view(e.weight, 1:ne); init = zero(T)),
            maximum(view(i.weight, 1:ni); init = zero(T)),
            maximum(row -> row.before[2], recent; init = zero(T)),
        )
    end
    upper = depth * (ni + n) * _exact_rational(high)
    certain = ne > 0 && _ionizing_es_recombination_probability(T, upper) == 1
    weak || certain || return nothing

    strides = _particle_cell_strides(g)
    electrons = _checkpoint_species(e, Val(D), T)
    ions = _checkpoint_species(i, Val(D), T)
    if common
        # The positions of common-weight removals are absent. For the
        # final draw no other removed ions were available. Earlier draws
        # can only have had more partners.
        counts = Dict{Int,Int}()
        for p = 1:ni
            cell = _particle_linear_cell(ions, g, p, strides)
            counts[cell] = get(counts, cell, 0) + 1
        end
        unit = depth * _exact_rational(rec.weight)
        if weak
            bound = 1 + maximum(values(counts); init = 0)
            _ionizing_es_recombination_probability(T, unit * bound) > 0 ||
                throw(ArgumentError("recombination removal requires a positive probability"))
        end
        if certain
            for p = 1:ne
                cell = _particle_linear_cell(electrons, g, p, strides)
                count = pop!(counts, cell, 0)
                iszero(count) && continue
                _ionizing_es_recombination_probability(T, unit * count) < 1 || throw(
                    ArgumentError("unpaired survivors require a chance to escape recombination"),
                )
            end
        end
        return nothing
    end

    # A surviving member fixes the collision cell even without ballistic
    # origins. A partially consumed ion is ineligible after its collision.
    slots = Dict(id => j for (j, row) in enumerate(recent) for id in row.ids)
    cells = fill(length(g.cbuf) == 1 ? 1 : 0, n)
    if haskey(saved, :transport)
        for j = 1:n
            cells[j] = saved.transport.origins[end-n+j].cell
        end
    end
    bins = Dict{Int,Vector{T}}()
    for p = 1:ni
        cell = _particle_linear_cell(ions, g, p, strides)
        j = get(slots, i.id[p], 0)
        if iszero(j)
            push!(get!(() -> T[], bins, cell), i.weight[p])
        else
            cells[j] = cell
        end
    end
    # Walk backwards through seed order and the earlier appended births.
    # At a removal, restore its ion's full opening weight before checking
    # that draw and any preceding electrons. Unknown cells give no lower
    # bound for the escape probability check.
    seeds = (first(row) for row in Iterators.reverse(saved.seeds[1]))
    earlier = phase.total.events - phase.last.events
    births = (phase.initial_nextid + 2UInt64(b - 1) for b = earlier:-1:1)
    p = ne
    largest = Dict{Int,T}()
    for id in Iterators.flatten((births, seeds))
        j = get(slots, id, 0)
        retained = p > 0 && e.id[p] == id
        if !iszero(j)
            cell = retained ? _particle_linear_cell(electrons, g, p, strides) : cells[j]
            _ionizing_es_possible_escape!(bins, largest, cell, depth)
            _ionizing_es_possible_removal!(bins, cell, recent[j].before, depth, weak)
        elseif retained && certain
            cell = _particle_linear_cell(electrons, g, p, strides)
            if haskey(bins, cell)
                largest[cell] = max(get(largest, cell, zero(T)), e.weight[p])
            end
        end
        retained && (p -= 1)
    end
    for cell in keys(bins)
        _ionizing_es_possible_escape!(bins, largest, cell, depth)
    end
    return nothing
end

# Rebuild the opening ion bins only when a selected partner could have
# a share below 2^-64. A surviving parent or a ballistic origin fixes the
# collision cell. An untouched ion has a known position only at the latest
# step. Without all cells there may be more than one admissible partition.
function _ionizing_es_partner_draws(
    g::FourierGrid{D,T},
    phase,
    saved,
    e,
    i,
    live,
    order,
    rows,
    limit,
) where {D,T}
    single = length(g.cbuf) == 1
    cells = Dict{UInt64,Int}()
    if !single && haskey(saved, :transport)
        for k in rows
            cells[saved.events[k].ids[2]] = saved.transport.origins[k].cell
        end
    end
    if !single && saved.events[first(rows)].step == phase.step
        strides = _particle_cell_strides(g)
        ions = _checkpoint_species(i, Val(D), T)
        for p = 1:(length(i.id)-phase.last.events)
            cells[i.id[p]] = _particle_linear_cell(ions, g, p, strides)
        end
        if !haskey(saved, :transport)
            partners = Dict(saved.events[k].ids for k in rows)
            electrons = _checkpoint_species(e, Val(D), T)
            for p = 1:(length(e.id)-phase.last.events)
                id = get(partners, e.id[p], zero(UInt64))
                iszero(id) || (cells[id] = _particle_linear_cell(electrons, g, p, strides))
            end
        end
    end
    single || length(cells) == length(live) || return nothing
    bins = Dict{Int,Vector{UInt64}}()
    for id in order
        haskey(live, id) || continue
        push!(get!(Vector{UInt64}, bins, single ? 1 : cells[id]), id)
    end
    for k in rows
        event = saved.events[k]
        id = event.ids[2]
        bin = bins[single ? 1 : cells[id]]
        slot = findfirst(==(id), bin)::Int
        weight = _exact_rational(max(event.before...))
        if slot != 1 && weight < limit
            we = event.before[1]
            total = _ionizing_es_partner_sum((live[j] for j in bin), we)
            lower = _ionizing_es_partner_sum((live[bin[j]] for j = 1:(slot-1)), we)
            _ionizing_es_possible_quantile(lower, lower + weight, total, 64) ||
                throw(ArgumentError("recombination partner has no possible draw"))
        end
        # The forward sampler swaps the last slot into the selected slot.
        # Even an ion with residual weight has no second turn in this batch.
        bin[slot] = last(bin)
        pop!(bin)
    end
    return nothing
end

function _ionizing_es_check_partners(g, phase, saved, e, i)
    events, births, ions = saved.events, saved.births, saved.seeds[2]
    isempty(events) && return nothing
    T = eltype(i.weight)
    # If the electron outweighs every ion the partition is uniform.
    # Otherwise each hazard is bounded by the largest initial or born ion.
    largest =
        max(maximum(last, ions; init = zero(T)), maximum(row -> row.weight, births; init = zero(T)))
    limit = _exact_rational(largest) * (length(ions) + length(births)) / (BigInt(1) << 64)
    _exact_rational(minimum(row -> max(row.before...), events)) >= limit && return nothing

    order, live = first.(ions), Dict(ions)
    k = b = 1
    while k <= length(events)
        start, step = k, events[k].step
        while b <= length(births) && births[b].step < step
            id = phase.initial_nextid + 2UInt64(b - 1) + one(UInt64)
            push!(order, id)
            live[id] = births[b].weight
            b += 1
        end
        lightest = T(Inf)
        while k <= length(events) && events[k].step == step
            lightest = min(lightest, max(events[k].before...))
            k += 1
        end
        rows = start:(k-1)
        if _exact_rational(lightest) < limit
            _ionizing_es_partner_draws(g, phase, saved, e, i, live, order, rows, limit)
        end
        for j in rows
            id, rest = events[j].ids[2], events[j].after[2]
            iszero(rest) ? delete!(live, id) : (live[id] = rest)
        end
    end
    return nothing
end

function _validate_ionizing_es_removed_checkpoint(st, phase, e, i, saved)
    events, last, total = saved.events, saved.last, saved.total
    rec = st.recombination
    events isa typeof(rec.events) &&
        last isa _IonizingESRecombinationExchange &&
        total isa _IonizingESRecombinationExchange &&
        0 <= last.events <= total.events == length(events) &&
        (phase.step != 0 || iszero(total.events)) &&
        (phase.step != 1 || last == total) ||
        throw(ArgumentError("recombination checkpoint phase does not match its history"))
    phase.last.events <= min(length(e.id), length(i.id)) ||
        throw(ArgumentError("recombination checkpoint cannot remove the same step's births"))
    if rec isa _IonizingESPartialRecombination
        saved.seeds isa typeof(rec.seeds) && saved.births isa typeof(rec.births) ||
            throw(ArgumentError("partial recombination checkpoint weight provenance differs"))
        _ionizing_es_partial_history(phase, e, i, saved.seeds, saved.births, events)
        count(event -> event.step == phase.step, events) == last.events ||
            throw(ArgumentError("partial recombination last receipt differs from its event steps"))
        rec.transport === nothing ||
            _validate_ionizing_es_ballistic(st, phase, events, saved.transport, rec.transport)
    else
        _ionizing_es_removed_history(
            st,
            e,
            i,
            phase.initial_counts,
            phase.initial_nextid,
            phase.nextid,
            phase.total.events,
            phase.total.neutral,
            events;
            full = true,
        )
        first_last_id =
            _ionization_pairs_after(phase.initial_nextid, phase.total.events - phase.last.events)
        all(event -> all(<(first_last_id), event.ids), events) || throw(
            ArgumentError("recombination event removed an ID allocated in the final birth batch"),
        )
        _ionizing_es_removal_batches(phase, events, last.events)
    end
    recent = view(events, length(events)-last.events+1:length(events))
    for (receipt, records) in ((last, recent), (total, events))
        denominator(receipt.field_work) > 0 &&
            (!isempty(records) || iszero(receipt.field_work)) &&
            isequal(receipt, _ionizing_es_removal_exchange(st, rec, records, receipt.field_work)) ||
            throw(
                ArgumentError(
                    "recombination work or particle moments disagree with the removed rows",
                ),
            )
    end
    _ionizing_es_validate_field_work(last.field_work, st.inner.g)
    _ionizing_es_validate_field_work(total.field_work, st.inner.g)
    last.events != total.events ||
        last.field_work == total.field_work ||
        throw(ArgumentError("no earlier removals can account for the cumulative field work"))
    if !isempty(recent)
        energy_after =
            _ionizing_es_field_energy(phase.inner.E, st.inner.g) - phase.last.field_rounding
        energy_after >= 0 && energy_after - last.field_work >= 0 || throw(
            ArgumentError("recombination field work is inconsistent with the final field energy"),
        )
    end
    if phase.step > 0
        g = st.inner.g
        _ionizing_es_possible_draws(g, rec, phase, saved, e, i)
        rec isa _IonizingESPartialRecombination &&
            _ionizing_es_check_partners(g, phase, saved, e, i)
        if haskey(saved, :transport)
            _ionizing_es_earlier_removals(g, rec.rate, phase, saved)
        end
    end
    return nothing
end

function _validate_ionizing_es_birth_phase(
    g::FourierGrid{D,T},
    shape,
    E,
    dt,
    newborns,
    birth_velocity,
) where {D,T}
    count = nparticles(first(newborns))
    sampled = ntuple(_ -> Vector{T}(undef, count), 3)
    velocity = ntuple(_ -> Vector{T}(undef, count), 3)
    for (pop, ps) in enumerate(newborns)
        for k = 1:count
            v = birth_velocity(pop, k)
            for c = 1:3
                velocity[c][k] = v[c]
            end
        end
        expected = ParticleSet{D,T}(ps.x, velocity, ps.weight, ps.id, ps.tag, ps.q, ps.m)
        _prime_ionizing_es_births!(sampled, E, g, expected, dt, shape)
        isequal(expected.v, ps.v) ||
            throw(ArgumentError("ionizing ES newborn velocity differs from the carried half step"))
    end
    return nothing
end

function _restore_checkpoint_state!(
    st::IonizingElectrostaticPIC{D,T},
    species::AbstractVector,
    s,
) where {D,T}
    _ionizing_es_validate_binding(st, species; values = false)
    history = _validate_checkpoint_state(s, st)
    snapshot = deepcopy(s)
    rec = st.recombination
    source = rec === nothing ? snapshot : snapshot.source
    elastic = st.elastic
    saved = elastic === nothing ? source : source.ionization
    inventory = if rec isa _IonizingESPartialRecombination
        _ionizing_es_weight_inventory(saved.inner.species)
    elseif rec isa _IonizingESRecombination
        _ionizing_es_common_ids(saved.inner.species)
    end
    product_stock = st.product_stock
    thermal_bath = st.thermal_bath
    maxwell_phase = if thermal_bath isa _IonizingESCellMaxwellBath
        history isa _IonizingESCellMaxwellReplay{T} ||
            throw(ArgumentError("invalid detached cell Maxwellian ionization checkpoint phase"))
        history::_IonizingESCellMaxwellReplay
    elseif thermal_bath isa _IonizingESMaxwellBath
        history isa _IonizingESMaxwellReplay{T} ||
            throw(ArgumentError("invalid detached Maxwellian ionization bath checkpoint phase"))
        # The parametric check above does not narrow a static-parameter type.
        history::_IonizingESMaxwellReplay
    else
        nothing
    end
    stream_phase, product_phase = if product_stock === nothing
        history isa Union{
            Nothing,
            _IonizingESStreamHistory,
            _IonizingESMaxwellReplay{T},
            _IonizingESCellMaxwellReplay{T},
        } || throw(ArgumentError("invalid detached ionization stream checkpoint phase"))
        (history isa _IonizingESStreamHistory ? history : nothing), nothing
    else
        history isa _IonizingESProductReplay{T} &&
            snapshot.product_uses isa typeof(product_stock.uses) ||
            throw(ArgumentError("invalid detached neutral product checkpoint phase"))
        replay = history::_IonizingESProductReplay
        nothing,
        (
            stock = product_stock,
            available = replay.available,
            uses = snapshot.product_uses,
            last_bath_work = replay.last_bath_work,
            bath_work = replay.bath_work,
        )
    end
    impact = st.impact_recoil
    impact_phase = if impact === nothing
        nothing
    else
        (
            witnesses = saved.impact_witnesses::Vector{_IonizingESImpactWitness{T}},
            last = saved.last_impact::_IonizingESImpactExchange,
            total = saved.total_impact::_IonizingESImpactExchange,
            batch_rng_before = saved.impact_batch_rng_before::Union{Nothing,Random.Xoshiro},
        )
    end
    cell_stock = st.neutral_streams
    cell_phase = if cell_stock isa _IonizingESCellStock
        reservoir = cell_stock.reservoir
        phase =
            reservoir === nothing ? nothing :
            _ionizing_es_cell_saved_phase(saved, reservoir)::_IonizingESCellReservoirPhase{T}
        transport_opening = if reservoir === nothing || reservoir.transport === nothing
            nothing
        else
            _ionizing_es_cell_saved_transport(saved, reservoir)::Vector{_IonizingESQ}
        end
        (
            witnesses = saved.cell_witnesses::Vector{_IonizationCellWitness{T}},
            rng_before = saved.cell_batch_rng_before::Union{Nothing,Random.Xoshiro},
            reservoir = phase,
            transport_opening = transport_opening,
        )
    else
        nothing
    end
    # The canonical ES collection loader validates both destination populations, then
    # copies the carried fields, phase and particles verbatim.
    _restore_checkpoint_state!(st.inner, st.species, saved.inner)
    copy!(st.rng, saved.rng)
    st.time, st.step = saved.time, saved.step
    st.initial_counts = saved.initial_counts
    st.initial_nextid, st.nextid = saved.initial_nextid, saved.nextid
    st.last, st.total = saved.last, saved.total
    st.exact_ionization_depth = saved.source_policy === _IONIZING_ES_EXACT_COLD_DEPTH
    st.resolved_thermal_drift = saved.source_policy === _IONIZING_ES_RESOLVED_THERMAL_DRIFT
    st.exact_elastic_depth = _ionizing_es_depth_tag(source.source_policy)
    st.rounded_elastic_difference = source.source_policy === _IONIZING_ES_EXACT_ELASTIC_DEPTH
    st.exact_subnormal_rate =
        saved.source_policy === _IONIZING_ES_EXACT_IMPACT_RATE ||
        saved.source_policy === _IONIZING_ES_EXACT_COLD_RATE
    if cell_phase !== nothing
        cell_stock.witnesses = cell_phase.witnesses
        cell_stock.batch_rng_before = cell_phase.rng_before
        if cell_stock.reservoir !== nothing
            cell_stock.reservoir.phase = cell_phase.reservoir
            if cell_stock.reservoir.transport !== nothing
                cell_stock.reservoir.transport.opening = cell_phase.transport_opening
            end
        end
    end
    if impact !== nothing && impact_phase !== nothing
        impact.witnesses = impact_phase.witnesses
        impact.last, impact.total = impact_phase.last, impact_phase.total
        impact.batch_rng_before = impact_phase.batch_rng_before
    end
    if thermal_bath isa _IonizingESCellMaxwellBath && maxwell_phase isa _IonizingESCellMaxwellReplay
        _ionizing_es_restore_cell_maxwell!(thermal_bath, maxwell_phase)
    end
    if thermal_bath isa _IonizingESMaxwellBath && maxwell_phase isa _IonizingESMaxwellReplay
        thermal_bath.targets = maxwell_phase.targets
        thermal_bath.last_debit = maxwell_phase.last_debit
        thermal_bath.total_debit = maxwell_phase.total_debit
        thermal_bath.last_bath_work = maxwell_phase.last_bath_work
        thermal_bath.bath_work = maxwell_phase.bath_work
        thermal_bath.witnesses = maxwell_phase.witnesses
        thermal_bath.batch_rng_before = maxwell_phase.batch_rng_before
        thermal_bath.previous_time = maxwell_phase.previous_time
        thermal_bath.last_exhaust = maxwell_phase.last_exhaust
        thermal_bath.total_exhaust = maxwell_phase.total_exhaust
    end
    if product_phase === nothing
        st.stream_history = stream_phase
    else
        stock = product_phase.stock
        stock.available = product_phase.available
        stock.uses = product_phase.uses
        stock.last_bath_work = product_phase.last_bath_work
        stock.bath_work = product_phase.bath_work
    end
    if elastic !== nothing
        copy!(elastic.rng, source.elastic_rng)
        elastic.last, elastic.total = source.last_elastic, source.total_elastic
    end
    if rec !== nothing
        copy!(rec.rng, snapshot.rng)
        rec.events, rec.last, rec.total = snapshot.events, snapshot.last, snapshot.total
    end
    if rec isa _IonizingESRecombination
        rec.inventory = inventory
    elseif rec isa _IonizingESPartialRecombination
        rec.seeds, rec.births, rec.inventory = snapshot.seeds, snapshot.births, inventory
        if rec.transport !== nothing
            transport = snapshot.transport
            rec.transport.elapsed = transport.elapsed
            rec.transport.intervals = transport.intervals
            rec.transport.origins = transport.origins
        end
    end
    st.initialized = true
    return st
end

function save_checkpoint(
    path::AbstractString,
    st::IonizingElectrostaticPIC,
    species::AbstractVector,
)
    _ionizing_es_acquire!(st)
    try
        return _save_checkpoint(path, st, _ionizing_es_checkpoint_snapshot(st, species))
    finally
        st.busy[] = false
    end
end

function load_checkpoint!(
    st::IonizingElectrostaticPIC,
    species::AbstractVector,
    path::AbstractString,
)
    _ionizing_es_acquire!(st)
    try
        return _restore_checkpoint_state!(st, species, deserialize(path))
    finally
        st.busy[] = false
    end
end

function archive_run(
    path::AbstractString,
    st::IonizingElectrostaticPIC,
    species::AbstractVector;
    kwargs...,
)
    _ionizing_es_acquire!(st)
    try
        return _archive_run(path, st, _ionizing_es_checkpoint_snapshot(st, species); kwargs...)
    finally
        st.busy[] = false
    end
end

function load_archive!(st::IonizingElectrostaticPIC, species::AbstractVector, path::AbstractString)
    _ionizing_es_acquire!(st)
    try
        return _restore_checkpoint_state!(st, species, load_run(path).state)
    finally
        st.busy[] = false
    end
end
