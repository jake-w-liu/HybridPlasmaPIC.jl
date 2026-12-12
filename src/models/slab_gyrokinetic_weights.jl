const _SlabGyroWeightQ = Rational{BigInt}
const _SlabGyroWeightTransfer = @NamedTuple{
    parallel_energy::_SlabGyroWeightQ,
    perpendicular_energy::_SlabGyroWeightQ,
    field_energy::_SlabGyroWeightQ,
    parallel_momentum::_SlabGyroWeightQ,
}

struct _SlabGyroWeightRow{T}
    rate::T
    temperature::T
    drift::T
    quantum::T
    quanta::Int64
    volume::Vector{T}
    ids::Vector{UInt64}
end

mutable struct _SlabGyroWeightBath{T}
    const rows::Vector{Union{Nothing,_SlabGyroWeightRow{T}}}
    const candidate::Vector{Vector{T}}
    const previous::Vector{Vector{T}}
    const pending_phi::Array{T,3}
    const previous_phi::Array{T,3}
    const scores::Vector{_SlabGyroWeightQ}
    prior::_SlabGyroWeightTransfer
    last::_SlabGyroWeightTransfer
end

function _sg_zero_weight_transfer()
    z = zero(_SlabGyroWeightQ)
    return (parallel_energy = z, perpendicular_energy = z, field_energy = z, parallel_momentum = z)
end

function _sg_add_weight_transfer(a::_SlabGyroWeightTransfer, b::_SlabGyroWeightTransfer)
    return (
        parallel_energy = a.parallel_energy + b.parallel_energy,
        perpendicular_energy = a.perpendicular_energy + b.perpendicular_energy,
        field_energy = a.field_energy + b.field_energy,
        parallel_momentum = a.parallel_momentum + b.parallel_momentum,
    )
end

const _SG_WEIGHT_ROW_KEYS = (:rate, :temperature, :drift, :quantum, :phase_volumes)

function _sg_weight_quanta(weight, unit::_SlabGyroWeightQ)
    units = _exact_rational(weight) / unit
    denominator(units) == 1 && 0 <= numerator(units) <= typemax(Int64) || throw(
        ArgumentError("gyrokinetic marker weight must be a nonnegative multiple of its quantum"),
    )
    return Int64(numerator(units))
end

function _sg_weight_row(::Type{T}, config, population) where {T}
    config isa NamedTuple &&
        length(config) == length(_SG_WEIGHT_ROW_KEYS) &&
        all(k -> haskey(config, k), _SG_WEIGHT_ROW_KEYS) || throw(
        ArgumentError(
            "gyrokinetic weight bath rows require rate, temperature, drift, quantum and phase_volumes",
        ),
    )
    all(k -> getproperty(config, k) isa Real, (:rate, :temperature, :drift, :quantum)) ||
        throw(ArgumentError("gyrokinetic weight bath scalar parameters must be real"))
    rate = _require_finite_positive_real("gyrokinetic weight bath rate", config.rate, T)
    temperature =
        _require_finite_positive_real("gyrokinetic weight bath temperature", config.temperature, T)
    drift = _require_finite_real("gyrokinetic weight bath parallel drift", config.drift, T)
    quantum = _require_finite_positive_real("gyrokinetic weight bath quantum", config.quantum, T)
    first(frexp(quantum)) == T(0.5) ||
        throw(ArgumentError("gyrokinetic weight quantum must be a power of two"))
    indices = eachindex(population.weight)
    config.phase_volumes isa AbstractVector{<:Real} &&
        axes(config.phase_volumes) == axes(population.weight) &&
        !isempty(indices) || throw(
        ArgumentError("gyrokinetic weight bath requires one positive phase volume per marker"),
    )
    volume = T[
        _require_finite_positive_real("gyrokinetic marker phase volume", a, T) for
        a in config.phase_volumes
    ]
    ids = copy(population.id)
    all(!iszero, ids) && allunique(ids) || throw(
        ArgumentError("gyrokinetic weight bath requires distinct positive marker IDs per row"),
    )
    unit = _exact_rational(quantum)
    total = sum(w -> BigInt(_sg_weight_quanta(w, unit)), population.weight)
    0 < total <= (Int64(1) << precision(T)) && isfinite(_from_exact(T, unit * total)) || throw(
        ArgumentError(
            "gyrokinetic weight bath number exceeds its exact represented quantum budget",
        ),
    )
    return _SlabGyroWeightRow(rate, temperature, drift, quantum, Int64(total), volume, ids)
end

function _sg_weight_bath_setup(::Type{T}, config, owners, g) where {T}
    config isa Union{Tuple,AbstractVector} && length(config) == length(owners) || throw(
        ArgumentError("gyrokinetic weight bath requires one declaration per ordered population"),
    )
    config isa AbstractVector && Base.require_one_based_indexing(config)
    rows = Union{Nothing,_SlabGyroWeightRow{T}}[
        declaration === nothing ? nothing : _sg_weight_row(T, declaration, ps) for
        (declaration, ps) in zip(config, owners)
    ]
    any(!isnothing, rows) ||
        throw(ArgumentError("gyrokinetic weight bath requires at least one active population"))
    largest = maximum(i -> rows[i] === nothing ? 0 : nparticles(owners[i]), eachindex(rows))
    z = _sg_zero_weight_transfer()
    return _SlabGyroWeightBath(
        rows,
        [similar(p.weight) for p in owners],
        [similar(p.weight) for p in owners],
        zeros(T, g.n),
        zeros(T, g.n),
        zeros(_SlabGyroWeightQ, largest),
        z,
        z,
    )
end

function _sg_weight_storage!(arrays, bath)
    append!(arrays, bath.candidate)
    append!(arrays, bath.previous)
    push!(arrays, bath.pending_phi, bath.previous_phi, bath.scores)
    for row in bath.rows
        row === nothing || push!(arrays, row.volume, row.ids)
    end
    return nothing
end

function _sg_weight_bath_geometry(st, bath)
    _sg_kinetic_electrons(st) &&
        st.work.rho_exact !== nothing &&
        st.mirror === nothing &&
        st.polarization !== nothing &&
        st.flr === nothing &&
        st.electromagnetic === nothing &&
        _sg_collision(st) === nothing || throw(
        ArgumentError(
            "gyrokinetic weight bath requires uniform collisionless kinetic electrostatics",
        ),
    )
    length(bath.rows) == length(bath.candidate) == length(bath.previous) == length(st._counts) &&
        size(bath.pending_phi) == size(bath.previous_phi) == st.g.n ||
        throw(DimensionMismatch("gyrokinetic weight bath work layout differs"))
    for (i, row) in enumerate(bath.rows)
        length(bath.candidate[i]) == length(bath.previous[i]) == st._counts[i] ||
            throw(DimensionMismatch("gyrokinetic weight bath marker work layout differs"))
        row === nothing && continue
        length(row.volume) == st._counts[i] <= length(bath.scores) &&
            all(v -> isfinite(v) && _stored_positive(v), row.volume) &&
            isequal(row.ids, st.owners[i].id) ||
            throw(ArgumentError("gyrokinetic weight bath quadrature or marker IDs changed"))
    end
    return nothing
end

# A positive homogeneous Maxwellian sampled on the current represented support.
# The minimum energy shift cancels in the normalization, and makes at least
# one exponential exactly one even for very cold or fast represented states.
function _sg_weight_scores!(scores, row, vpar, mu, mass, B)
    Q = _exact_rational
    drift, temperature = Q(row.drift), Q(row.temperature)
    for i in eachindex(vpar)
        scores[i] = mass * (Q(vpar[i]) - drift)^2 / 2 + Q(mu[i]) * B
    end
    minimum_energy = minimum(@view scores[eachindex(vpar)])
    total = zero(_SlabGyroWeightQ)
    for i in eachindex(vpar)
        exponent = _from_exact(Float64, (scores[i] - minimum_energy) / temperature)
        # A large quadrature volume can make a term matter even when its
        # bare exponential underflows. Split the exponent into eight normal
        # factors up to 4096. Beyond that the whole omitted tail is smaller
        # than 2^-3600 quanta even at Float64 volume contrast (<2^2098),
        # Int64 row count and the maximum 2^53 quantum budget.
        thermal = if exponent <= 512
            Q(exp(-exponent))
        elseif exponent <= 4096
            Q(exp(-exponent / 8))^8
        else
            zero(_SlabGyroWeightQ)
        end
        score = Q(row.volume[i]) * thermal
        scores[i] = score
        total += score
    end
    return total
end

function _sg_weight_relax_row!(
    out::Vector{T},
    scores,
    row,
    previous,
    vpar,
    mu,
    mass,
    B,
    h,
) where {T}
    Q = _exact_rational
    fraction = Q(-expm1(-_from_exact(Float64, Q(row.rate) * Q(h))))
    # Every exact prefix shifts by at most fraction*N. An integer prefix
    # cannot round differently before that bound reaches half a quantum.
    if fraction * row.quanta < 1 // 2
        copyto!(out, previous)
        return _sg_zero_weight_transfer(), false
    end
    normalizer = _sg_weight_scores!(scores, row, vpar, mu, mass, B)
    # Rounding successive exact prefix sums is monotone, preserves the last
    # prefix exactly, and gives each slot an error of at most one quantum.
    unit = Q(row.quantum)
    old_factor = (1 - fraction) / unit
    target_factor = fraction * row.quanta / normalizer
    prefix = Kpar = Kmu = impulse = zero(_SlabGyroWeightQ)
    assigned = Int64(0)
    changed = false
    for i in eachindex(out)
        old = Q(previous[i])
        prefix += old_factor * old + target_factor * scores[i]
        rounded = round(Int64, prefix)
        quanta = rounded - assigned
        assigned = rounded
        weight = unit * quanta
        out[i] = previous[i]
        if weight != old
            represented = _from_exact(T, weight)
            isfinite(represented) && Q(represented) == weight ||
                throw(ArgumentError("gyrokinetic weight bath lost a represented quantum"))
            out[i] = represented
            changed = true
            change = weight - old
            v = Q(vpar[i])
            Kpar += change * mass * v^2 / 2
            Kmu += change * Q(mu[i]) * B
            impulse += change * mass * v
        end
    end
    assigned == row.quanta ||
        throw(ArgumentError("gyrokinetic weight bath failed its exact number constraint"))
    return (
        parallel_energy = Kpar,
        perpendicular_energy = Kmu,
        field_energy = zero(_SlabGyroWeightQ),
        parallel_momentum = impulse,
    ),
    changed
end

function _sg_weight_candidate!(st, stage, previous, h)
    bath = st.weight_bath
    Q = _exact_rational
    B = Q(st.B0)
    xfer = _sg_zero_weight_transfer()
    changed = false
    for (i, row) in enumerate(bath.rows)
        output = bath.candidate[i]
        if row === nothing
            copyto!(output, previous[i])
        else
            receipt, row_changed = _sg_weight_relax_row!(
                output,
                bath.scores,
                row,
                previous[i],
                stage[i].vpar,
                st._mu[i],
                Q(st._qm[i][2]),
                B,
                h,
            )
            changed |= row_changed
            xfer = _sg_add_weight_transfer(xfer, receipt)
        end
    end
    return xfer, changed
end

function _sg_finish_weight_bath!(st, stage, h, report)
    bath = st.weight_bath
    copyto!(bath.pending_phi, st.work.phi)
    source, changed = _sg_weight_candidate!(st, stage, st._weight, h)
    if changed
        before = sum(_sg_field_energy(st, one(st.B0)))
        _sg_deposit_exact!(st, stage, st._radius, st._mu, false, bath.candidate)
        report = _sg_field!(st)
        after = sum(_sg_field_energy(st, one(st.B0)))
        source = merge(source, (field_energy = after - before,))
    end
    candidate = (
        weights = bath.candidate,
        previous = st._weight,
        previous_phi = bath.pending_phi,
        prior = _sg_add_weight_transfer(bath.prior, bath.last),
        last = source,
    )
    return report, candidate
end

function _sg_publish_weight_bath!(st, candidate, step)
    bath = st.weight_bath
    if candidate !== nothing
        if step > 0
            foreach(copyto!, bath.previous, candidate.previous)
            copyto!(bath.previous_phi, candidate.previous_phi)
        end
        for (k, weights) in enumerate(candidate.weights)
            copyto!(st.owners[k].weight, weights)
            copyto!(st._weight[k], weights)
        end
        bath.prior = candidate.prior
        bath.last = candidate.last
    elseif iszero(step)
        z = _sg_zero_weight_transfer()
        bath.prior = z
        bath.last = z
    end
    return nothing
end
