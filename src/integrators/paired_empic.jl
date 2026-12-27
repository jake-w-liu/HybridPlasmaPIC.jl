const _PairedEMPICQ = Rational{BigInt}

struct _PairedEMPICBirthReport{T}
    opening_time::T
    born::Int
    carried_energy_change::_PairedEMPICQ
    carried_momentum_change::NTuple{3,_PairedEMPICQ}
end

function _paired_empic_zero_report(time::T) where {T}
    z = zero(_PairedEMPICQ)
    return _PairedEMPICBirthReport(time, 0, z, (z, z, z))
end

# Reuse the native mover and Maxwell transaction, with signed deposition
# specialized for a source whose opposite charge rows must cancel before rounding.
struct _PairedEMPICWork{S,V,X,D}
    stage::S
    staged::V
    midpoints::X
    mobile::BitVector
    neutrality::Symbol
    schedule::Nothing
    charge::Array{_PairedEMPICQ,D}
end

"""
    PairedEMPICStepper(g, species; pair_rate, pair_capacity, pair_weight,
                      seed=0, velocity=(0,0,0), birth_limit=typemax(Int),
                      birth_tag=0, id_namespace=:shared, c=5, shape=CIC(), n_sub=1,
                      background_charge=0, neutrality=:require)

Add colocated equal-weight pairs to two mobile populations with opposite
charges. The external reservoir supplies at most `pair_capacity` pairs at a
constant total domain rate. Crossed source deadlines are served at accepted
integer-time endpoints with homogeneous counter-generated positions and
the prescribed common full-time velocity. New rows enter the previous fast
half phase using the accepted endpoint fields. Set initial E and B before
`init!`. The solver owns the physical fields after initialization.
See `docs/PAIRED_EMPIC.md`.
"""
mutable struct PairedEMPICStepper{D,T,M,P,W} <: AbstractIntegrator
    const inner::M
    const species::Vector{P}
    const rows::NTuple{2,P}
    const new_rows::NTuple{2,P}
    const work::W
    const initial::NTuple{
        2,
        NamedTuple{(:weight, :id, :tag),Tuple{Vector{T},Vector{UInt64},Vector{UInt32}}},
    }
    const qm::NTuple{2,NTuple{2,T}}
    const fields_policy::NamedTuple{(:c, :shape, :n_sub, :background),Tuple{T,DataType,Int,T}}
    const pair_rate::T
    const pair_capacity::Int
    const pair_weight::T
    const velocity::NTuple{3,T}
    const seed::UInt64
    const birth_limit::Int
    const birth_tag::UInt32
    const id_namespace::Symbol
    const id_origin::NTuple{2,UInt64}
    const busy::Threads.Atomic{Bool}
    initialized::Bool
    clock::Tuple{T,Int,T,T}
    field_sha256::NTuple{32,UInt8}
    born::Int
    last_birth::_PairedEMPICBirthReport{T}
end

_paired_empic_initial(ps) = (weight = copy(ps.weight), id = copy(ps.id), tag = copy(ps.tag))

function _paired_empic_integer(value, name, ::Type{I}) where {I<:Integer}
    value isa Integer && !(value isa Bool) && 0 <= value <= typemax(I) ||
        throw(ArgumentError("$name must be a nonnegative integer within $I range"))
    return I(value)
end

function _paired_empic_origins(rows, capacity, namespace)
    namespace in (:shared, :per_species) ||
        throw(ArgumentError("paired EMPIC id_namespace must be :shared or :per_species"))
    ids = Set{UInt64}()
    maxima = map(rows) do ps
        namespace === :per_species && empty!(ids)
        high = zero(UInt64)
        for id in ps.id
            !iszero(id) && !(id in ids) || throw(
                ArgumentError("paired EMPIC requires positive unique IDs in each namespace"),
            )
            push!(ids, id)
            high = max(high, id)
        end
        high
    end
    largest = max(maxima...)
    stride = namespace === :shared ? 2 : 1
    # Check the entire future range in wide arithmetic, including the final ID.
    BigInt(largest) + stride * BigInt(capacity) <= typemax(UInt64) ||
        throw(ArgumentError("paired EMPIC reservoir overflows its particle ID namespace"))
    return namespace === :shared ? (largest, largest) : maxima
end

function PairedEMPICStepper(
    g::FourierGrid{D,T},
    species::AbstractVector;
    pair_rate::Real,
    pair_capacity::Integer,
    pair_weight::Real,
    seed::Integer = 0,
    velocity = (0, 0, 0),
    birth_limit::Integer = typemax(Int),
    birth_tag::Integer = 0,
    id_namespace::Symbol = :shared,
    c = 5,
    shape::ShapeFunction = CIC(),
    n_sub::Integer = 1,
    background_charge = zero(T),
    neutrality::Symbol = :require,
    charge_rtol = 64eps(T),
) where {D,T<:Union{Float32,Float64}}
    _boris_accuracy_mode() ||
        throw(ArgumentError("paired EMPIC requires nearest rounding and gradual underflow"))
    Base.require_one_based_indexing(species)
    length(species) == 2 && all(ps -> ps isa _ElectrostaticHostParticle{D,T}, species) ||
        throw(ArgumentError("paired EMPIC requires two host Vector-backed populations"))
    rows = (species[1], species[2])
    rows[1].q < 0 && rows[2].q == -rows[1].q ||
        throw(ArgumentError("paired EMPIC requires negative and equal opposite positive charge"))
    capacity = _paired_empic_integer(pair_capacity, "pair capacity", Int)
    quota = _paired_empic_integer(birth_limit, "per-step birth limit", Int)
    ns = _paired_empic_integer(n_sub, "n_sub", Int)
    ns > 0 || throw(ArgumentError("n_sub must be positive"))
    rate = _require_finite_nonnegative_real("pair rate", pair_rate, T)
    (iszero(pair_rate) || _stored_positive(rate)) ||
        throw(ArgumentError("positive pair rate underflows in grid precision"))
    weight = _require_finite_positive_real("pair weight", pair_weight, T)
    velocity isa NTuple{3,Real} ||
        throw(ArgumentError("paired EMPIC velocity requires three Cartesian components"))
    drift = map(v -> _require_finite_real("source velocity", v, T), velocity)
    rng_seed = _paired_empic_integer(seed, "source seed", UInt64)
    tag = _paired_empic_integer(birth_tag, "birth tag", UInt32)
    origins = _paired_empic_origins(rows, capacity, id_namespace)
    foreach(ps -> _validate_particle_growth(ps, capacity, "paired EMPIC reservoir"), rows)
    owners = _ElectrostaticHostParticle{D,T}[rows...]
    inner = EMPIC(g, owners; c, shape, n_sub = ns, background_charge, neutrality, charge_rtol)
    native = _empic_collection(inner)
    work = _PairedEMPICWork(
        native.stage,
        native.staged,
        native.midpoints,
        native.mobile,
        native.neutrality,
        nothing,
        zeros(_PairedEMPICQ, g.n),
    )
    newborns = map(ps -> ParticleSet{D,T}(0; q = ps.q, m = ps.m), rows)
    return PairedEMPICStepper{D,T,typeof(inner),eltype(owners),typeof(work)}(
        inner,
        owners,
        rows,
        newborns,
        work,
        map(_paired_empic_initial, rows),
        map(ps -> (ps.q, ps.m), rows),
        (c = inner.c, shape = typeof(inner.shape), n_sub = ns, background = inner.n0),
        rate,
        capacity,
        weight,
        drift,
        rng_seed,
        quota,
        tag,
        id_namespace,
        origins,
        Threads.Atomic{Bool}(false),
        false,
        (zero(T), 0, zero(T), zero(T)),
        ntuple(_ -> 0x00, 32),
        0,
        _paired_empic_zero_report(zero(T)),
    )
end

function _paired_empic_acquire!(st)
    Threads.atomic_cas!(st.busy, false, true) &&
        throw(ArgumentError("paired EMPIC state is already in use"))
    return nothing
end

_paired_empic_clock(es) = (es.time[], es.step[], es.last_dt[], es.last_sub_dt[])
_paired_empic_arrays(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)

# The native physical arrays have fixed axes and precision. Hash their
# represented bits in checkpoint order, including signed zeros. Scratch
# arrays can change during diagnostics or an unsuccessful trial.
function _paired_empic_field_sha256(fields)
    context = SHA.SHA2_256_CTX()
    for a in (fields.E..., fields.B..., fields.J..., fields.rho_n, fields.rho_np1)
        SHA.update!(context, reinterpret(UInt8, vec(a)))
    end
    digest = SHA.digest!(context)
    return ntuple(i -> digest[i], Val(32))
end

function _paired_empic_check_fields(fields, expected)
    expected === _paired_empic_field_sha256(fields) ||
        throw(ArgumentError("paired EMPIC physical fields differ from the accepted state"))
    return nothing
end

function _paired_empic_id(st, pair, row)
    offset = st.id_namespace === :shared ? 2 * UInt64(pair - 1) + UInt64(row) : UInt64(pair)
    return st.id_origin[row] + offset
end

function _paired_empic_due(st, time)
    count = floor(BigInt, _exact_rational(st.pair_rate) * _exact_rational(time))
    return Int(min(count, st.pair_capacity))
end

function _paired_empic_inventory(st, species, born)
    0 <= born <= st.pair_capacity ||
        throw(ArgumentError("paired EMPIC birth count exceeds reservoir"))
    for (row, ps) in enumerate(species)
        opening = st.initial[row]
        n = length(opening.id)
        isequal((ps.q, ps.m), st.qm[row]) && nparticles(ps) == n + born ||
            throw(ArgumentError("paired EMPIC inventory or species factors differ"))
        for name in (:weight, :id, :tag)
            values = getproperty(ps, name)
            start = getproperty(opening, name)
            all(i -> isequal(values[i], start[i]), eachindex(start)) ||
                throw(ArgumentError("paired EMPIC initial marker metadata changed"))
        end
        for p = 1:born
            i = n + p
            ps.id[i] == _paired_empic_id(st, p, row) &&
                isequal(ps.weight[i], st.pair_weight) &&
                ps.tag[i] == st.birth_tag ||
                throw(ArgumentError("paired EMPIC newborn ID, weight or tag differs"))
        end
    end
    return nothing
end

function _paired_empic_storage(st, native, initial)
    es, work = st.inner, st.work
    work.stage === native.stage &&
        work.staged === native.staged &&
        work.midpoints === native.midpoints &&
        work.mobile === native.mobile &&
        work.neutrality === native.neutrality &&
        size(work.charge) == es.g.n || throw(ArgumentError("paired EMPIC staging layout differs"))
    !_particle_sets_mightalias(st.new_rows...) ||
        throw(ArgumentError("paired EMPIC newborn scratch populations must be independent"))
    for (i, ps) in enumerate(st.new_rows)
        _validate_particle_growth(ps, 0, "paired EMPIC newborn scratch")
        isequal((ps.q, ps.m), st.qm[i]) ||
            throw(ArgumentError("paired EMPIC newborn scratch species factors differ"))
        for a in (native.mobile.chunks, initial...)
            !_mightalias_particle_storage(a, ps) ||
                throw(ArgumentError("paired EMPIC newborn scratch aliases source metadata"))
        end
        for owner in st.rows
            !_particle_sets_mightalias(ps, owner) ||
                throw(ArgumentError("paired EMPIC newborn scratch aliases live particles"))
        end
        for stage in native.staged
            !_particle_sets_mightalias(ps, stage) ||
                throw(ArgumentError("paired EMPIC newborn scratch aliases staged particles"))
        end
        for midpoint in native.midpoints, a in midpoint
            !_mightalias_particle_storage(a, ps) ||
                throw(ArgumentError("paired EMPIC newborn scratch aliases midpoint storage"))
        end
        for model in (es, native.stage)
            for a in (
                _empic_transaction_fields(model)...,
                _empic_electron_gathers(model)...,
                _empic_ion_gathers(model)...,
            )
                !_mightalias_particle_storage(a, ps) ||
                    throw(ArgumentError("paired EMPIC newborn scratch aliases field storage"))
            end
        end
        g = es.g
        for a in (g.cbuf, g.abuf, g.tbuf, g.sbuf, g.midx..., g.kfull..., g.kvec..., g.ik...)
            !_mightalias_particle_storage(a, ps) ||
                throw(ArgumentError("paired EMPIC newborn scratch aliases FFT storage"))
        end
    end
    return nothing
end

function _paired_empic_binding(st, species; values = true)
    _boris_accuracy_mode() ||
        throw(ArgumentError("paired EMPIC requires nearest rounding and gradual underflow"))
    Base.require_one_based_indexing(species, st.species)
    length(species) == length(st.species) == 2 &&
        all(i -> species[i] === st.species[i] && st.species[i] === st.rows[i], 1:2) ||
        throw(ArgumentError("paired EMPIC populations must retain identity and order"))
    es = st.inner
    native = _empic_collection(es)
    !es.relativistic &&
        native.schedule === nothing &&
        es.c === st.fields_policy.c &&
        typeof(es.shape) === st.fields_policy.shape &&
        es.n_sub == st.fields_policy.n_sub &&
        es.n0 === st.fields_policy.background &&
        all(native.mobile) &&
        native.initialized[] == st.initialized &&
        isequal(_paired_empic_clock(es), st.clock) ||
        throw(ArgumentError("paired EMPIC inner phase or numerical configuration changed"))
    for ps in st.rows
        # Growth only writes ordinary independent Vector backing stores.
        _validate_particle_growth(ps, 0, "paired EMPIC destination")
    end
    # Birth replay resizes the newborn rows. Neither replay nor trial staging
    # may change the initial markers used to check the two ID namespaces.
    initial = (st.initial[1]..., st.initial[2]...)
    _paired_empic_storage(st, native, initial)
    if st.initialized
        _empic_collection_bound(native, st.species)
    else
        isempty(native.owners) ||
            throw(ArgumentError("paired EMPIC uninitialized state retains live owners"))
    end
    values || return _empic_collection_validate_storage(es, st.species, initial)
    charges = _empic_collection_validate_species(es, st.species, initial)
    _paired_empic_inventory(st, st.rows, st.born)
    st.born == _paired_empic_due(st, st.clock[1]) ||
        throw(ArgumentError("paired EMPIC physical clock and reservoir differ"))
    _empic_collection_validate_phase(es)
    if st.initialized
        _empic_collection_require_finite_fields(es)
        _paired_empic_check_fields(es, st.field_sha256)
    end
    return charges
end

function _paired_empic_charge!(rho::Array{T}, sums, stage, species, target) where {T}
    Q = _exact_rational
    fill!(sums, zero(_PairedEMPICQ))
    g = stage.g
    for ps in species
        number = fill(zero(_PairedEMPICQ), g.n)
        _add_exact_deposit!(number, ps, (ps.weight,), g, stage.shape)
        sums .+= Q(ps.q) .* number
    end
    # Reconcile the exact represented stencil sum to the collection's DC
    # target before rounding. The spatially constant background drops out.
    volume = prod(Q, g.dx)
    mean = (sum(sums) - target * volume) / length(sums)
    for i in eachindex(rho, sums)
        value = _from_exact(T, (sums[i] - mean) / volume)
        isfinite(value) ||
            throw(ArgumentError("paired EMPIC signed charge density exceeds the numeric range"))
        rho[i] = value
    end
    return rho
end

function _empic_collection_charge!(rho, stage, work::_PairedEMPICWork, target)
    _paired_empic_charge!(rho, work.charge, stage, work.staged, target)
    if rho === stage.rho_n && !isequal(rho, stage.rho_np1)
        throw(ArgumentError("paired EMPIC opening rows differ from accepted charge"))
    end
    return rho
end

# A colocated pair can hide the earlier plasma current when opposite
# populations are rounded separately. Compare each midpoint component to
# the unsigned contributions at the same node, including cancellation
# within a population. Keep the ordinary arithmetic on unaffected nodes.
function _empic_collection_current!(stage::EMPIC{D,T}, work::_PairedEMPICWork) where {D,T}
    g, shape = stage.g, stage.shape
    current = _empic_current_sum!(
        stage.Jraw,
        stage,
        work.staged,
        work.midpoints,
        work.mobile,
        g,
        shape,
        Val(:recorded_midpoints),
    )
    # The ordinary owner already replays every component on range loss.
    volume = _moment_volume(g)
    scale = abs(first(work.staged).q) / volume.volume
    (volume.lost || _deposition_range_lost(scale) || iszero(scale)) && return current
    rows = ntuple(Val(2)) do i
        ps = work.staged[i]
        ParticleSet{D,T}(work.midpoints[i], ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)
    end
    magnitudes = map(similar, current)
    pending = zeros(UInt8, g.n)
    for ps in rows
        # The gather buffers are idle between the kick and the field solve.
        _ensure_empic_electron_buffers!(stage, nparticles(ps))
        foreach((out, v) -> out .= abs.(v), stage.Ep, ps.v)
        factors = map(v -> (ps.weight, v), stage.Ep)
        _deposit_moments_kernel!(magnitudes, ps, factors, g, shape, Val(false))
        for c = 1:3, I in eachindex(pending)
            bound = scale * magnitudes[c][I]
            if !iszero(bound) && abs(current[c][I]) <= sqrt(eps(T)) * bound
                pending[I] |= UInt8(1) << (c - 1)
            end
        end
    end
    any(!iszero, pending) || return current
    sums = ntuple(_ -> zeros(_PairedEMPICQ, g.n), Val(4))
    for ps in rows
        _deposit_exact_charged_moments!(
            sums,
            ps,
            g,
            shape,
            Val(:periodic),
            node -> !iszero(pending[node...]),
        )
    end
    exact_volume = prod(_exact_rational, g.dx)
    for c = 1:3, I in eachindex(pending)
        iszero(pending[I] & (UInt8(1) << (c - 1))) && continue
        value = _from_exact(T, sums[c+1][I] / exact_volume)
        isfinite(value) ||
            throw(ArgumentError("paired EMPIC signed current exceeds the numeric range"))
        current[c][I] = value
    end
    return current
end

function init!(st::PairedEMPICStepper, species::AbstractVector = st.species)
    _paired_empic_acquire!(st)
    try
        st.initialized && throw(ArgumentError("paired EMPIC already has an accepted phase"))
        charges = _paired_empic_binding(st, species)
        es = st.inner
        all(a -> all(isfinite, a), _empic_collection_seed_fields(es)) ||
            throw(ArgumentError("paired EMPIC initial fields must be finite"))
        native = _empic_collection_prepare!(es, st.species)
        stage = native.stage
        target = _empic_collection_charge_target(es, native, charges)
        _paired_empic_charge!(stage.rho_n, st.work.charge, stage, st.work.staged, target)
        _empic_collection_initialize_fields!(stage)
        digest = _paired_empic_field_sha256(stage)
        sizehint!(native.owners, 2; shrink = false)
        _empic_collection_publish!(es, native; particles = false)
        append!(native.owners, st.species)
        st.field_sha256 = digest
        native.initialized[] = true
        st.initialized = true
        return st
    finally
        st.busy[] = false
    end
end

function _paired_empic_position(st::PairedEMPICStepper{D,T}, id) where {D,T}
    seed = st.seed
    key = (seed % UInt32, (seed >> 32) % UInt32)
    return ntuple(Val(D)) do d
        # One Philox counter per (pair ID, direction) in this source namespace.
        words = _philox4x32_10((id % UInt32, (id >> 32) % UInt32, UInt32(d), 0x50414952), key)
        unit = _counter_unit((UInt64(words[1]) << 32) | UInt64(words[2]), T)
        period = st.inner.g.L[d]
        return _periodic_coordinate(unit * period, zero(T), period, period)
    end
end

function _paired_empic_fill_births!(st, opening, born)
    count = born - opening
    for ps in st.new_rows
        foreach(a -> resize!(a, count), _paired_empic_arrays(ps))
    end
    for p = 1:count
        pair = opening + p
        position = _paired_empic_position(st, _paired_empic_id(st, pair, 1))
        for (row, ps) in enumerate(st.new_rows)
            for d in eachindex(position)
                ps.x[d][p] = position[d]
            end
            for c in eachindex(st.velocity)
                ps.v[c][p] = st.velocity[c]
            end
            ps.weight[p] = st.pair_weight
            ps.id[p] = _paired_empic_id(st, pair, row)
            ps.tag[p] = st.birth_tag
        end
    end
    return count
end

function _paired_empic_prime_births!(
    st::PairedEMPICStepper{D,T},
    stage,
    fast,
    time,
    count,
) where {D,T}
    iszero(count) && return _paired_empic_zero_report(time)
    half = fast / 2
    _stored_positive(half) || throw(ArgumentError("paired EMPIC newborn half interval underflows"))
    _empic_center_magnetic!(stage, stage.g, fast)
    all(a -> all(isfinite, a), stage.Bc) ||
        throw(ArgumentError("paired EMPIC closing centered magnetic field is nonfinite"))
    Q = _exact_rational
    energy = zero(_PairedEMPICQ)
    momentum = ntuple(_ -> zero(_PairedEMPICQ), 3)
    velocity = map(Q, st.velocity)
    speed_squared = sum(abs2, velocity)
    for ps in st.new_rows
        _empic_collection_gather!(stage, ps)
        _prime_leapfrog!(
            ps.v,
            stage.Ep,
            stage.Bp,
            _validated_boris_factor(ps),
            half,
            count,
            false,
            stage.c,
        )
        _require_finite_particle_velocities(ps, "paired EMPIC newborn priming")
        # All rows enter at the same velocity. Subtract the full-time contribution
        # after summing the stored dyadic products, with no per-marker fractions.
        mass, weight = Q(ps.m), count * Q(st.pair_weight)
        square = _weighted_speed_square_sum(ps.weight, ps.v)
        linear = _weighted_velocity_sum(ps.weight, ps.v)
        energy += mass * (square - weight * speed_squared) / 2
        previous = momentum
        momentum = ntuple(c -> previous[c] + mass * (linear[c] - weight * velocity[c]), 3)
    end
    return _PairedEMPICBirthReport(time, count, energy, momentum)
end

function _paired_empic_report_values(report)
    return (
        report.opening_time,
        report.born,
        report.carried_energy_change,
        report.carried_momentum_change,
    )
end

function _paired_empic_batch_start(st, inner, born, report)
    opened = report.opening_time
    isfinite(opened) && 0 <= opened <= inner.time && born == _paired_empic_due(st, inner.time) ||
        throw(ArgumentError("paired EMPIC checkpoint clock or accepted birth count differs"))
    if inner.step == 0
        iszero(opened) && iszero(inner.time) && iszero(born) && iszero(report.born) ||
            throw(ArgumentError("paired EMPIC initial phase cannot contain births"))
        return 0
    end
    fast = _require_resolved_dt("paired EMPIC checkpoint fast interval", inner.last_sub_dt)
    _require_resolved_dt("paired EMPIC checkpoint macro interval", inner.last_dt)
    # Each earlier macro step advanced from zero by n_sub resolved additions.
    # Saturating the count keeps the lower bound conservative even on 32-bit hosts.
    previous = widemul(inner.step - 1, inner.n_sub)
    lower = _resolved_clock_lower_bound(typeof(opened), Int(min(previous, typemax(Int))))
    opened < inner.time &&
        opened >= lower &&
        (inner.step == 1 ? iszero(opened) : opened > 0) &&
        isequal(fast, inner.last_dt / inner.n_sub) &&
        isequal(
            _validated_step_clock(opened, inner.step - 1, fast, inner.n_sub),
            (inner.time, inner.step),
        ) || throw(ArgumentError("paired EMPIC checkpoint latest fast-clock transition differs"))
    start = _paired_empic_due(st, opened)
    # The opening count must fit the earlier macro steps. The default
    # per-step limit is typemax(Int), so multiply in a wider integer type.
    start <= widemul(inner.step - 1, st.birth_limit) ||
        throw(ArgumentError("paired EMPIC earlier batches exceed their birth limit"))
    report.born == born - start <= st.birth_limit ||
        throw(ArgumentError("paired EMPIC checkpoint batch exceeds its birth limit"))
    return start
end

function _paired_empic_replay_births!(st, populations, born, opened, reported, fast)
    stage = st.work.stage
    count = born - opened
    if !iszero(count)
        _paired_empic_fill_births!(st, opened, born)
    end
    actual = _paired_empic_prime_births!(st, stage, fast, reported.opening_time, count)
    isequal(_paired_empic_report_values(actual), _paired_empic_report_values(reported)) ||
        throw(ArgumentError("paired EMPIC checkpoint birth transfer differs from replay"))
    if !iszero(count)
        for (ps, newborn) in zip(populations, st.new_rows)
            tail = (nparticles(ps)-count+1):nparticles(ps)
            for (saved, replay) in zip(_paired_empic_arrays(ps), _paired_empic_arrays(newborn))
                all(i -> isequal(saved[tail[i]], replay[i]), eachindex(replay)) ||
                    throw(ArgumentError("paired EMPIC checkpoint newborn differs from replay"))
            end
        end
    end
    return nothing
end

# The most recent batch is still at its birth positions. Use the accepted E and
# B to check both rows and the transfer before observing or replacing the receipt.
# The binding and field checks precede any writes to private replay storage.
function _paired_empic_live_births!(st)
    es, stage = st.inner, st.work.stage
    time, step, last_dt, last_sub_dt = st.clock
    inner = (; time, step, last_dt, last_sub_dt, n_sub = es.n_sub)
    opened = _paired_empic_batch_start(st, inner, st.born, st.last_birth)
    if st.born != opened
        stage.c, stage.shape = es.c, es.shape
        foreach(copyto!, stage.E, es.E)
        foreach(copyto!, stage.B, es.B)
    end
    return _paired_empic_replay_births!(st, st.rows, st.born, opened, st.last_birth, last_sub_dt)
end

function _paired_empic_publish!(st, native, born, report)
    digest = _paired_empic_field_sha256(native.stage)
    if !iszero(report.born)
        for (ps, staged) in zip(st.rows, native.staged), a in _paired_empic_arrays(ps)
            sizehint!(a, nparticles(staged); shrink = false)
        end
        for (ps, staged) in zip(st.rows, native.staged)
            for (out, input) in zip(_paired_empic_arrays(ps), _paired_empic_arrays(staged))
                resize!(out, length(input))
                copyto!(out, input)
            end
        end
    end
    _empic_collection_publish!(st.inner, native; particles = iszero(report.born))
    st.field_sha256 = digest
    st.clock = _paired_empic_clock(st.inner)
    st.born = born
    st.last_birth = report
    return st
end

function step!(st::PairedEMPICStepper{D,T}, species::AbstractVector, dt::Real) where {D,T}
    _paired_empic_acquire!(st)
    try
        charges = _paired_empic_binding(st, species)
        st.initialized || throw(ArgumentError("initialize paired EMPIC before stepping"))
        es, work = st.inner, st.work
        _paired_empic_live_births!(st)
        context = "paired EMPIC step"
        full = _require_resolved_dt(context, _validated_nonnegative_dt(T, dt; name = context))
        dt >= 0 && (iszero(dt) || !iszero(full)) ||
            throw(ArgumentError("paired EMPIC requires a represented nonnegative duration"))
        iszero(full) && return st
        fast = _require_resolved_dt("paired EMPIC fast interval", full / es.n_sub)
        fast > zero(T) || throw(ArgumentError("paired EMPIC fast interval underflows"))
        time, step = _validated_step_clock(st.clock[1], st.clock[2], fast, es.n_sub)
        born = _paired_empic_due(st, time)
        count = born - st.born
        count <= st.birth_limit ||
            throw(ArgumentError("paired EMPIC endpoint batch exceeds its per-step birth limit"))
        if !iszero(count)
            foreach(ps -> _validate_particle_growth(ps, count, "paired EMPIC birth"), st.rows)
            fast / 2 > zero(T) ||
                throw(ArgumentError("paired EMPIC newborn half interval underflows"))
        end
        native = _empic_collection(es)
        stage = _empic_collection_advance_candidate!(
            es,
            st.species,
            work,
            charges,
            full,
            fast,
            time,
            step,
        )
        if !iszero(count)
            _paired_empic_fill_births!(st, st.born, born)
        end
        report = _paired_empic_prime_births!(st, stage, fast, st.clock[1], count)
        if !iszero(count)
            for (staged, new) in zip(work.staged, st.new_rows)
                foreach(append!, _paired_empic_arrays(staged), _paired_empic_arrays(new))
            end
        end
        return _paired_empic_publish!(st, native, born, report)
    finally
        st.busy[] = false
    end
end

step!(st::PairedEMPICStepper, dt::Real) = step!(st, st.species, dt)

function _paired_empic_transfer(st, count)
    Q = _exact_rational
    mass = Q(st.pair_weight) * count * sum(qm -> Q(qm[2]), st.qm)
    velocity = map(Q, st.velocity)
    return (
        weight_per_species = Q(st.pair_weight) * count,
        kinetic_energy = mass * sum(abs2, velocity) / 2,
        momentum = map(v -> mass * v, velocity),
    )
end

function electromagnetic_diagnostics(st::PairedEMPICStepper, species::AbstractVector = st.species)
    _paired_empic_acquire!(st)
    try
        _paired_empic_binding(st, species)
        st.initialized || throw(ArgumentError("initialize paired EMPIC before diagnostics"))
        _paired_empic_live_births!(st)
        report = st.last_birth
        return merge(
            electromagnetic_diagnostics(st.inner, st.species),
            (
                source = (
                    born = st.born,
                    remaining = st.pair_capacity - st.born,
                    transfer = _paired_empic_transfer(st, st.born),
                    last_transfer = _paired_empic_transfer(st, report.born),
                    last_birth = deepcopy(report),
                ),
            ),
        )
    finally
        st.busy[] = false
    end
end
