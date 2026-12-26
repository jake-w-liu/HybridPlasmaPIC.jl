struct _SlabPairReport
    relaxed_pairs::NTuple{2,Int}
    kinetic_rounding::_SlabPitchQ
    field_energy_change::_SlabPitchQ
    parallel_rounding::_SlabPitchQ

    function _SlabPairReport(
        relaxed_pairs::NTuple{2,Int},
        kinetic_rounding::_SlabPitchQ,
        field_energy_change::_SlabPitchQ,
        parallel_rounding::_SlabPitchQ,
    )
        return new(relaxed_pairs, kinetic_rounding, field_energy_change, parallel_rounding)
    end
end

struct _SlabWeightedParallelPairReport
    relaxed_pairs::NTuple{2,Int}
    kinetic_rounding::_SlabPitchQ
    field_energy_change::_SlabPitchQ
    parallel_rounding::_SlabPitchQ
    sampled_pairs::Int
    representation_rejected_pairs::Int

    function _SlabWeightedParallelPairReport(
        relaxed_pairs::NTuple{2,Int},
        kinetic_rounding::_SlabPitchQ,
        field_energy_change::_SlabPitchQ,
        parallel_rounding::_SlabPitchQ,
        sampled_pairs::Int,
        representation_rejected_pairs::Int,
    )
        return new(
            relaxed_pairs,
            kinetic_rounding,
            field_energy_change,
            parallel_rounding,
            sampled_pairs,
            representation_rejected_pairs,
        )
    end
end

struct _SlabMirrorPairReport
    relaxed_pairs::NTuple{2,Int}
    kinetic_rounding::_SlabPitchQ
    field_energy_change::_SlabPitchQ
    parallel_rounding::_SlabPitchQ
    perpendicular_energy_transfer::_SlabPitchQ

    function _SlabMirrorPairReport(
        relaxed_pairs::NTuple{2,Int},
        kinetic_rounding::_SlabPitchQ,
        field_energy_change::_SlabPitchQ,
        parallel_rounding::_SlabPitchQ,
        perpendicular_energy_transfer::_SlabPitchQ,
    )
        return new(
            relaxed_pairs,
            kinetic_rounding,
            field_energy_change,
            parallel_rounding,
            perpendicular_energy_transfer,
        )
    end
end

struct _SlabCoupledRingParallelPairReport
    relaxed_pairs::NTuple{2,Int}
    kinetic_energy_change::_SlabPitchQ
    field_energy_change::_SlabPitchQ
    mechanical_parallel_impulse::_SlabPitchQ
    energy_work_bound::_SlabPitchQ
    canonical_momentum_rounding::_SlabPitchQ
    sampled_pairs::Int
    rejected_pairs::Int
end

const _SlabRingChannel{T} = @NamedTuple{populations::NTuple{2,Int}, rate::T}
const _SlabRingChannelLedger = @NamedTuple{
    accepted::Int,
    sampled::Int,
    rejected::Int,
    kinetic_energy_change::_SlabPitchQ,
    field_energy_change::_SlabPitchQ,
    mechanical_parallel_impulse::_SlabPitchQ,
    energy_work_bound::_SlabPitchQ,
    canonical_momentum_rounding::_SlabPitchQ,
}
const _SlabRingCrossReceipt = @NamedTuple{populations::NTuple{2,Int}, work::_SlabRingChannelLedger}

struct _SlabCoupledRingChannelReport
    total::_SlabRingChannelLedger
    same_population::_SlabRingChannelLedger
    cross_population::Tuple{Vararg{_SlabRingCrossReceipt}}
end

function _sg_ring_zero_ledger()
    z = zero(_SlabPitchQ)
    return _SlabRingChannelLedger((0, 0, 0, z, z, z, z, z))
end

function _sg_ring_channel_report(channels, scopes)
    same, cross = first(scopes), Base.tail(scopes)
    total = foldl(cross; init = same) do a, b
        _SlabRingChannelLedger((
            Base.checked_add(a.accepted, b.accepted),
            Base.checked_add(a.sampled, b.sampled),
            Base.checked_add(a.rejected, b.rejected),
            a.kinetic_energy_change + b.kinetic_energy_change,
            a.field_energy_change + b.field_energy_change,
            a.mechanical_parallel_impulse + b.mechanical_parallel_impulse,
            a.energy_work_bound + b.energy_work_bound,
            a.canonical_momentum_rounding + b.canonical_momentum_rounding,
        ))
    end
    cross_receipts = map((channel, work) -> (; channel.populations, work), channels, cross)
    return _SlabCoupledRingChannelReport(total, same, cross_receipts)
end

function _sg_ring_zero_channel_report(channels)
    zero_work = _sg_ring_zero_ledger()
    return _sg_ring_channel_report(channels, (zero_work, map(_ -> zero_work, channels)...))
end

_sg_ring_work_report(report::_SlabCoupledRingParallelPairReport) = report
_sg_ring_work_report(report::_SlabCoupledRingChannelReport) = report.total

struct _SlabEMPairInputs{T}
    X::Vector{NTuple{3,Vector{T}}}
    mu::Vector{Vector{T}}
    rng::Random.Xoshiro
end

struct _SlabEMParallelPairInputs{T}
    canonical::Vector{Vector{T}}
    rng::Random.Xoshiro

    function _SlabEMParallelPairInputs(canonical::Vector{Vector{T}}, rng::Random.Xoshiro) where {T}
        return new{T}(canonical, rng)
    end
end

struct _SlabPairRelaxation{T,R,W}
    rate::T
    weighted::Bool
    thermal::Bool
    populations::Union{Nothing,NTuple{2,Int}}
    channels::Tuple{Vararg{_SlabRingChannel{T}}}
    rng::Random.Xoshiro
    trial_rng::Random.Xoshiro
    mu::Vector{Vector{T}}
    radius::Vector{Vector{T}}
    cells::Vector{Int}
    order::Vector{Int}
    inverse_cell_length::NTuple{3,_SlabPitchQ}
    report::Base.RefValue{R}
    opening::W

    function _SlabPairRelaxation(
        rate::T,
        weighted::Bool,
        thermal::Bool,
        populations::Union{Nothing,NTuple{2,Int}},
        channels::Tuple{Vararg{_SlabRingChannel{T}}},
        rng::Random.Xoshiro,
        trial_rng::Random.Xoshiro,
        mu::Vector{Vector{T}},
        radius::Vector{Vector{T}},
        cells::Vector{Int},
        order::Vector{Int},
        inverse_cell_length::NTuple{3,_SlabPitchQ},
        report::Base.RefValue{R},
        opening::W,
    ) where {T,R,W}
        return new{T,R,W}(
            rate,
            weighted,
            thermal,
            populations,
            channels,
            rng,
            trial_rng,
            mu,
            radius,
            cells,
            order,
            inverse_cell_length,
            report,
            opening,
        )
    end
end

_sg_parallel_em_pairs(::Nothing) = false
_sg_parallel_em_pairs(pair::_SlabPairRelaxation) = pair.opening isa _SlabEMParallelPairInputs
_sg_coupled_em_pairs(::Nothing) = false
_sg_coupled_em_pairs(::_SlabPairRelaxation{T,R}) where {T,R} =
    R === _SlabCoupledRingParallelPairReport || R === _SlabCoupledRingChannelReport

_sg_zero_pair_report(::Type{_SlabPairReport}) =
    _SlabPairReport((0, 0), zero(_SlabPitchQ), zero(_SlabPitchQ), zero(_SlabPitchQ))
function _sg_zero_pair_report(::Type{_SlabWeightedParallelPairReport})
    z = zero(_SlabPitchQ)
    return _SlabWeightedParallelPairReport((0, 0), z, z, z, 0, 0)
end
function _sg_zero_pair_report(::Type{_SlabCoupledRingParallelPairReport})
    z = zero(_SlabPitchQ)
    return _SlabCoupledRingParallelPairReport((0, 0), z, z, z, z, z, 0, 0)
end
_sg_zero_pair_report(::Type{_SlabMirrorPairReport}) = _SlabMirrorPairReport(
    (0, 0),
    zero(_SlabPitchQ),
    zero(_SlabPitchQ),
    zero(_SlabPitchQ),
    zero(_SlabPitchQ),
)
_sg_zero_collision_report(::_SlabPairRelaxation{T,R}) where {T,R} = _sg_zero_pair_report(R)
_sg_zero_collision_report(pair::_SlabPairRelaxation{T,_SlabCoupledRingChannelReport}) where {T} =
    _sg_ring_zero_channel_report(pair.channels)

function _sg_pair_population_indices(
    selection::Tuple{Integer,Integer},
    owners;
    require_weights = true,
)
    a, b = selection
    !(a isa Bool || b isa Bool) && 1 <= a <= length(owners) && 1 <= b <= length(owners) && a != b ||
        throw(
            ArgumentError("gyrocentre interspecies pairs require two distinct population indices"),
        )
    indices = (Int(a), Int(b))
    (!require_weights || all(k -> any(_stored_positive, owners[k].weight), indices)) ||
        throw(ArgumentError("both pair populations must contain a positive-weight gyrocentre"))
    return indices
end

_sg_pair_workspace_length(counts, ::Nothing) = maximum(counts)
_sg_pair_workspace_length(counts, populations::NTuple{2,Int}) =
    Base.checked_add(counts[populations[1]], counts[populations[2]])

function _sg_pair_workspace_length(counts, populations, channels)
    count = _sg_pair_workspace_length(counts, populations)
    for channel in channels
        count = max(count, _sg_pair_workspace_length(counts, channel.populations))
    end
    return count
end

_sg_ring_listed(channels, k) = any(channel -> k in channel.populations, channels)

function _sg_ring_channels(::Type{T}, declarations, owners) where {T}
    declarations isa Union{Tuple,AbstractVector} ||
        throw(ArgumentError("gyrocentre pair channels must be an ordered tuple or vector"))
    isempty(declarations) && return ()
    channels = _SlabRingChannel{T}[]
    selected = Set{Int}()
    for channel in declarations
        channel isa NamedTuple &&
            length(channel) == 2 &&
            haskey(channel, :populations) &&
            haskey(channel, :rate) &&
            channel.populations isa Tuple{Integer,Integer} &&
            channel.rate isa Real ||
            throw(ArgumentError("each gyrocentre pair channel requires populations=(i,j) and rate"))
        rate = _require_finite_nonnegative_real("gyrocentre pair channel rate", channel.rate, T)
        (iszero(channel.rate) || _stored_positive(rate)) ||
            throw(ArgumentError("positive gyrocentre pair channel rate underflowed"))
        pair = _sg_pair_population_indices(
            channel.populations,
            owners;
            require_weights = !iszero(rate),
        )
        iszero(rate) && continue
        populations = minmax(pair...)
        any(k -> k in selected, populations) &&
            throw(ArgumentError("active gyrocentre pair channels must have disjoint populations"))
        union!(selected, populations)
        push!(channels, (; populations, rate))
    end
    return Tuple(channels)
end

function _sg_pair_setup(
    ::Type{T},
    rate,
    rng,
    owners,
    counts,
    g,
    mirror,
    weighted::Bool,
    selection,
    channels,
    fixed_canonical::Bool,
    parallel_exchange::Bool,
    coupled_exchange::Bool,
    thermal::Bool,
) where {T}
    stored = if isempty(channels)
        isfinite(rate) && _stored_positive(rate) ||
            throw(ArgumentError("gyrocentre pair collision rate must be finite and positive"))
        _require_finite_positive_real("gyrocentre pair collision rate", rate, T)
    else
        value = _require_finite_nonnegative_real("gyrocentre same-population pair rate", rate, T)
        (iszero(rate) || _stored_positive(value)) ||
            throw(ArgumentError("positive gyrocentre same-population pair rate underflowed"))
        value
    end
    rng isa Random.Xoshiro ||
        throw(ArgumentError("active gyrocentre pair relaxation requires an explicit Xoshiro"))
    _validate_collisional_rng(rng)
    populations = selection === nothing ? nothing : _sg_pair_population_indices(selection, owners)
    if coupled_exchange && populations !== nothing
        populations = minmax(populations...)
    end
    if !weighted && populations === nothing && !iszero(stored)
        for (k, population) in enumerate(owners)
            _sg_ring_listed(channels, k) && continue
            first_positive = findfirst(_stored_positive, population.weight)
            first_positive === nothing && continue
            weight = population.weight[first_positive]
            all(w -> iszero(w) || w == weight, population.weight) || throw(
                ArgumentError(
                    "gyrocentre pair relaxation requires equal positive weights within each population",
                ),
            )
        end
    end
    count = _sg_pair_workspace_length(counts, populations, channels)
    inverse_cell_length = map((n, length) -> n / _exact_rational(length), g.n, g.L)
    # The mirror thermal law relaxes parallel velocities with the shared receipt.
    perpendicular = (mirror !== nothing && !thermal) || fixed_canonical
    report = if !isempty(channels)
        _sg_ring_zero_channel_report(channels)
    elseif coupled_exchange
        _sg_zero_pair_report(_SlabCoupledRingParallelPairReport)
    elseif parallel_exchange && weighted
        _sg_zero_pair_report(_SlabWeightedParallelPairReport)
    elseif perpendicular
        _sg_zero_pair_report(_SlabMirrorPairReport)
    else
        _sg_zero_pair_report(_SlabPairReport)
    end
    opening = if parallel_exchange
        _SlabEMParallelPairInputs([zeros(T, n) for n in counts], deepcopy(rng))
    elseif fixed_canonical
        _SlabEMPairInputs(
            [ntuple(_ -> zeros(T, n), 3) for n in counts],
            [zeros(T, n) for n in counts],
            deepcopy(rng),
        )
    else
        nothing
    end
    return _SlabPairRelaxation(
        stored,
        weighted,
        thermal,
        populations,
        channels,
        deepcopy(rng),
        deepcopy(rng),
        [zeros(T, n) for n in counts],
        [zeros(T, n) for n in counts],
        Vector{Int}(undef, count),
        Vector{Int}(undef, count),
        inverse_cell_length,
        Ref(report),
        opening,
    )
end

# A scalar Xoshiro draw is the lower endpoint of a uniform interval of
# width 2^-precision(T). Subdivide only if the represented event probability
# lies strictly inside it. Then p-u is exact: u is zero or p ≤ 2u. The
# power-of-two scaling is exact too, even when p starts subnormal. Every
# refinement removes another precision(T) binary places from a finite dyadic.
@inline function _sg_pair_event(rng::Random.Xoshiro, probability::T, legacy = false) where {T}
    u = rand(rng, T)
    legacy && return u < probability
    width = eps(T) / 2
    while u < probability
        fraction = probability - u
        fraction >= width && return true
        probability = fraction / width
        u = rand(rng, T)
    end
    return false
end

function _sg_ring_probability(::Type{T}, rate, h) where {T}
    rate_time = _exact_rational(rate) * _exact_rational(h)
    probability = -expm1(-_from_exact(T, 2rate_time)) / 2
    0 < probability <= 1 ||
        throw(ArgumentError("gyrocentre ring exchange probability is not representable"))
    return probability
end

function _sg_collision_law(::Type{T}, work::_SlabPairRelaxation, h) where {T}
    # The exchange is an involution, so sample the odd Poisson events.
    _sg_parallel_em_pairs(work) && return _sg_ring_probability(T, work.rate, h)
    rate_time = _exact_rational(work.rate) * _exact_rational(h)
    probability = -expm1(-_from_exact(T, rate_time / 2))
    0 < probability <= 1 ||
        throw(ArgumentError("gyrocentre pair relaxation probability is not representable"))
    return probability
end

function _sg_weighted_ring_exchange(
    va::T,
    vb::T,
    weight_a::T,
    weight_b::T,
    mass::T,
    shift::_SlabEMQ,
) where {T<:Union{Float32,Float64}}
    Q = _exact_rational
    ua, ub, wa, wb = Q(va), Q(vb), Q(weight_a), Q(weight_b)
    twice_mean = 2 * (wa * ua + wb * ub) / (wa + wb)
    a, b = _from_exact(T, twice_mean - ua), _from_exact(T, twice_mean - ub)
    isfinite(a) && isfinite(b) && !isequal((a, b), (va, vb)) || return nothing
    # Equal ring rows keep the current up to this rounding, so the potential stays, and the Ampère
    # check of the endpoint includes the rounding. The receipt holds the stored mechanical changes.
    before_a, before_b = _from_exact(T, ua - shift), _from_exact(T, ub - shift)
    after_a, after_b = _from_exact(T, Q(a) - shift), _from_exact(T, Q(b) - shift)
    all(isfinite, (before_a, before_b, after_a, after_b)) || return nothing
    ma, mb, na, nb = Q(before_a), Q(before_b), Q(after_a), Q(after_b)
    rounding = Q(mass) * (wa * (na^2 - ma^2) + wb * (nb^2 - mb^2)) / 2
    momentum = Q(mass) * (wa * (na - ma) + wb * (nb - mb))
    return (; a, b, rounding, momentum)
end

function _sg_parallel_ring_pairs!(
    em::_SlabGyroEM{T},
    owners::Vector{GyrocentreSet{T}},
    magnetic_moments::Vector{Vector{T}},
    stage::Vector{_SlabGyroStage{T}},
    work::_SlabPairRelaxation{T,R},
    probability::T,
    legacy = false,
) where {T,R}
    rng = work.trial_rng
    weighted = R === _SlabWeightedParallelPairReport
    count = sampled = rejected = 0
    kinetic_rounding = parallel_rounding = zero(_SlabPitchQ)
    for (k, population) in enumerate(owners)
        state, moments = stage[k], magnetic_moments[k]
        charge_to_mass =
            weighted ? _exact_rational(population.q) / _exact_rational(population.m) :
            zero(_SlabEMQ)
        groups = Vector{Vector{Int}}()
        by_ring = Dict{Vector{Tuple{Int,_SlabEMQ}},Int}()
        for p in eachindex(population.weight)
            population.weight[p] > 0 && moments[p] > 0 || continue
            row = em.rows[k][p]
            # Ring insertion order depends on the gyrocentre. The complete
            # exact sparse adjoint weights define equality of the coupling.
            key = sort!(collect(zip(row.nodes, row.weights)); by = first)
            group = get!(by_ring, key) do
                push!(groups, Int[])
                length(groups)
            end
            push!(groups[group], p)
        end
        for members in groups
            length(members) >= 2 || continue
            Random.shuffle!(rng, members)
            shift = nothing
            for i = 1:2:(length(members)-1)
                a, b = members[i], members[i+1]
                unequal = weighted && population.weight[a] != population.weight[b]
                # An equal-weight exchange at one phase position only relabels markers.
                if !unequal && moments[a] == moments[b] && all(x -> x[a] == x[b], state.X)
                    continue
                end
                _sg_pair_event(rng, probability, legacy) || continue
                weighted && (sampled = Base.checked_add(sampled, 1))
                va, vb = state.vpar[a], state.vpar[b]
                isequal(va, vb) && continue
                if unequal
                    wa, wb = population.weight[a], population.weight[b]
                    if shift === nothing
                        shift = charge_to_mass * _sg_em_ring_value(em.rows[k][a], em.projected)
                    end
                    exchange = _sg_weighted_ring_exchange(va, vb, wa, wb, population.m, shift)
                    if exchange === nothing
                        rejected = Base.checked_add(rejected, 1)
                        continue
                    end
                    state.vpar[a], state.vpar[b] = exchange.a, exchange.b
                    kinetic_rounding += exchange.rounding
                    parallel_rounding += exchange.momentum
                else
                    state.vpar[a], state.vpar[b] = vb, va
                end
                count = Base.checked_add(count, 1)
            end
        end
    end
    z = zero(_SlabPitchQ)
    if weighted
        return _SlabWeightedParallelPairReport(
            (0, count),
            kinetic_rounding,
            z,
            parallel_rounding,
            sampled,
            rejected,
        )
    end
    return _SlabPairReport((0, count), z, z, z)
end

# Conditioning dv₁ dv₂ dμ₁ dμ₂ on the two pair invariants leaves a
# projected parallel coordinate with density proportional to 1-x².
function _sg_pair_sample(rng, ::Type{T}) where {T}
    Q = _exact_rational
    while true
        x = 2Q(rand(rng, T)) - 1
        Q(rand(rng, T)) < 1 - x^2 && return x, Q(rand(rng, T))
    end
end

# Exact `m/q` of each marker with its frozen full-vector local field.
const _SlabBstarJacobian = Tuple{_SlabPitchQ,_SlabGyroVectorField,_SlabPitchQ,_SlabGyroVectorField}

# Restrict [lo, hi] to points x where offset + slope*x > 0. An empty result
# has lo >= hi and stays empty under further restriction.
function _sg_positive_affine_interval(lo, hi, offset, slope)
    iszero(slope) && return offset > 0 ? (lo, hi) : (hi, lo)
    zero_point = -offset / slope
    return slope > 0 ? (max(lo, zero_point), hi) : (lo, min(hi, zero_point))
end

# Enclose the exact support of one affine factor. The smaller of B and
# sqrt(squared_B) sets the sign boundary. When B rounded up, bracket that
# root from above in units of |slope| * resolution. This puts the outer
# endpoint at most resolution beyond the true cutoff, even for tiny slopes.
function _sg_outer_pair_interval(lo, hi, field, offset, slope, resolution)
    upper = field.B
    if !iszero(slope) && upper^2 > field.squared_B
        unit = abs(slope) * resolution
        scaled = field.squared_B / unit^2
        lower = isqrt(numerator(scaled) ÷ denominator(scaled))
        upper = min(upper, (lower + 1) * unit)
    end
    return _sg_positive_affine_interval(lo, hi, upper + offset, slope)
end

# Compare a uniform stream with density/bound directly in rational units.
# A threshold inside the current digit interval needs the next digit.
function _sg_pair_density_accept(rng, ::Type{T}, density, bound) where {T}
    radix = UInt64(1) << precision(T)
    unit = bound / radix
    while true
        residual = density - _exact_rational(rand(rng, T)) * bound
        residual <= 0 && return false
        residual >= unit && return true
        density = radix * residual
    end
end

# Propose uniformly over an outer enclosure, then reject with the full
# shell density. Multiplying separate maxima gives a valid envelope even
# if the affine factors peak at opposite ends. A halo on either side is
# at most 1/8 of the certified inner width. The middle half of the true
# interval therefore has at least 2/5 of the proposal mass. On that half
# each nonnegative concave factor reaches at least 1/5 of its envelope
# maximum, so acceptance stays bounded away from zero as the shell shrinks.
function _sg_narrow_pair_sample(rng, ::Type{T}, factors, width) where {T}
    Q = _exact_rational
    lo, hi = -one(width), one(width)
    for (field, offset, slope) in factors
        lo, hi = _sg_outer_pair_interval(lo, hi, field, offset, slope, width / 8)
    end
    bound = 1 - clamp(zero(width), lo, hi)^2
    for (field, offset, slope) in factors
        bound *= field.B + offset + slope * (slope > 0 ? hi : lo)
    end
    (field_a, offset_a, slope_a), (field_b, offset_b, slope_b) = factors
    half_digit = Q(eps(T)) / 4
    while true
        x = lo + (hi - lo) * (Q(rand(rng, T)) + half_digit)
        a, b = offset_a + slope_a * x, offset_b + slope_b * x
        _sg_parallel_Bstar_admits(field_a, a) && _sg_parallel_Bstar_admits(field_b, b) || continue
        density = (1 - x^2) * (field_a.B + a) * (field_b.B + b)
        _sg_pair_density_accept(rng, T, density, bound) && return x, Q(rand(rng, T))
    end
end

# At frozen positions each marker's velocity measure is (2π/mᵢ)*B*parᵢ dvpar dmu
# with B*parᵢ = Bᵢ + (mᵢ/qᵢ)*τᵢ*vparᵢ affine in vparᵢ. On the line of fixed
# momentum the parallel velocities are mean + scale_a*x and mean - scale_b*x,
# so the shell density in x is (1-x²)*J(x) with J = B*par_a*B*par_b. Each
# wide-shell trial draws the flat-law (x, split) and then r, accepting when both factors
# pass the exact admission and r*Jmax < J(x). Each factor is affine in x, so
# the product of the endpoint maxima over [-1, 1] bounds J where both are positive.
function _sg_jacobian_pair_sample(
    rng::Random.Xoshiro,
    ::Type{T},
    jacobian::_SlabBstarJacobian,
    mean::_SlabPitchQ,
    scale_a::_SlabPitchQ,
    scale_b::_SlabPitchQ,
) where {T}
    Q = _exact_rational
    coefficient_a, field_a, coefficient_b, field_b = jacobian
    torsion_a, torsion_b = coefficient_a * field_a.torsion, coefficient_b * field_b.torsion
    offset_a, slope_a = torsion_a * mean, torsion_a * scale_a
    offset_b, slope_b = torsion_b * mean, -torsion_b * scale_b
    # With B the represented and |B| the exact magnitude, min(B, |B|²/B) never
    # exceeds min(B, |B|). A torsion change above its negative therefore passes
    # both the rounded-magnitude factor and the exact squared comparison.
    # This conservative inner interval certifies admission. It cannot be
    # used as proposal support because it can omit physically allowed points.
    lo, hi = -one(_SlabPitchQ), one(_SlabPitchQ)
    factors = ((field_a, offset_a, slope_a), (field_b, offset_b, slope_b))
    for (field, offset, slope) in factors
        floor_B = min(field.B, field.squared_B / field.B)
        lo, hi = _sg_positive_affine_interval(lo, hi, floor_B + offset, slope)
    end
    width = hi - lo
    width > 4 * Q(eps(T)) || throw(
        ArgumentError("mirror thermal gyrocentre pair has no admissible positive B*par shell"),
    )
    width < 1 && return _sg_narrow_pair_sample(rng, T, factors, width)
    bound = (field_a.B + offset_a + abs(slope_a)) * (field_b.B + offset_b + abs(slope_b))
    while true
        x, split = _sg_pair_sample(rng, T)
        r = Q(rand(rng, T))
        change_a = offset_a + slope_a * x
        change_b = offset_b + slope_b * x
        _sg_parallel_Bstar_admits(field_a, change_a) &&
            _sg_parallel_Bstar_admits(field_b, change_b) &&
            r * bound < (field_a.B + change_a) * (field_b.B + change_b) &&
            return x, split
    end
end

function _sg_pair_parallel(::Type{T}, mean, target_a, target_b, max_difference_squared) where {T}
    Q = _exact_rational
    a, b = _from_exact(T, target_a), _from_exact(T, target_b)
    isfinite(a) && isfinite(b) ||
        throw(ArgumentError("relaxed gyrocentre pair velocity is not representable"))
    if (Q(a) - Q(b))^2 > max_difference_squared
        # Both nearest stores are at most one representable step outwards.
        # Adjacent stores have no distinct inward pair. Use the rounded mean.
        lo, hi = nextfloat(min(a, b)), prevfloat(max(a, b))
        if lo > hi
            a = b = _from_exact(T, mean)
        elseif a >= b
            a, b = hi, lo
        else
            a, b = lo, hi
        end
    end
    return a, b
end

function _sg_pair_moments(::Type{T}, target_a, target_b) where {T}
    ma, mb = _from_exact(T, target_a), _from_exact(T, target_b)
    isfinite(ma) && isfinite(mb) && ma >= 0 && mb >= 0 ||
        throw(ArgumentError("relaxed gyrocentre pair moment is not representable"))
    return ma, mb
end

function _sg_pair_row(::Type{T}, va, vb, B, mass, internal, rng) where {T}
    Q = _exact_rational
    x, split = _sg_pair_sample(rng, T)
    mean = (Q(va) + Q(vb)) / 2
    offset = x * _scaled_positive_rational_root(T, internal, RoundDown)
    a, b = _sg_pair_parallel(T, mean, mean + offset, mean - offset, 4 * internal)
    leftover = mass * (internal - ((Q(a) - Q(b)) / 2)^2) / B
    leftover >= 0 ||
        throw(ArgumentError("gyrocentre pair exceeds its original relative kinetic energy"))
    ma, mb = _sg_pair_moments(T, split * leftover, (1 - split) * leftover)
    return a, b, ma, mb
end

function _sg_weighted_pair_row(
    ::Type{T},
    velocity_a::T,
    velocity_b::T,
    moment_a::T,
    moment_b::T,
    mass_a::_SlabPitchQ,
    mass_b::_SlabPitchQ,
    magnetic_a::_SlabPitchQ,
    magnetic_b::_SlabPitchQ,
    rng::Random.Xoshiro;
    jacobian::Union{Nothing,_SlabBstarJacobian} = nothing,
) where {T<:Union{Float32,Float64}}
    Q = _exact_rational
    va, vb, mua, mub = Q(velocity_a), Q(velocity_b), Q(moment_a), Q(moment_b)
    total_mass = mass_a + mass_b
    mean = (mass_a * va + mass_b * vb) / total_mass
    # The centre energy is fixed by momentum. The reduced macro mass gives
    # the coefficient of half the squared separation in the remaining energy.
    parallel_scale = mass_a * mass_b / (2 * total_mass)
    internal = parallel_scale * (va - vb)^2 + magnetic_a * mua + magnetic_b * mub
    max_difference_squared = internal / parallel_scale
    root = _scaled_positive_rational_root(T, max_difference_squared, RoundDown)
    x, split = if jacobian === nothing
        _sg_pair_sample(rng, T)
    else
        _sg_jacobian_pair_sample(
            rng,
            T,
            jacobian,
            mean,
            mass_b * root / total_mass,
            mass_a * root / total_mass,
        )
    end
    difference = x * root
    a, b = _sg_pair_parallel(
        T,
        mean,
        mean + mass_b * difference / total_mass,
        mean - mass_a * difference / total_mass,
        max_difference_squared,
    )
    aq, bq = Q(a), Q(b)
    if jacobian !== nothing
        # Rounding to the stores can move a sampled velocity across the
        # admitted boundary. Reject the step rather than publish it.
        coefficient_a, field_a, coefficient_b, field_b = jacobian
        _sg_parallel_Bstar(field_a, coefficient_a * aq)
        _sg_parallel_Bstar(field_b, coefficient_b * bq)
    end
    leftover = internal - parallel_scale * (aq - bq)^2
    leftover >= 0 ||
        throw(ArgumentError("gyrocentre pair exceeds its original relative kinetic energy"))
    ma, mb = _sg_pair_moments(T, split * leftover / magnetic_a, (1 - split) * leftover / magnetic_b)
    energy =
        (mass_a * (aq^2 - va^2) + mass_b * (bq^2 - vb^2)) / 2 +
        magnetic_a * (Q(ma) - mua) +
        magnetic_b * (Q(mb) - mub)
    impulse = mass_a * (aq - va) + mass_b * (bq - vb)
    return a, b, ma, mb, energy, impulse
end

# Fixed parallel velocities keep each marker's spatial symplectic term and
# parallel B* unchanged. The local magnetic factors (including any unequal
# weights) give a constant Jacobian for the uniform perpendicular-energy share.
function _sg_perpendicular_pair_row(
    ::Type{T},
    mirror,
    base_field::T,
    period::T,
    za::T,
    zb::T,
    mua::T,
    mub::T,
    wa::_SlabPitchQ,
    wb::_SlabPitchQ,
    rng::Random.Xoshiro,
) where {T}
    Q = _exact_rational
    field_a =
        mirror === nothing ? Q(base_field) : _sg_mirror_field(mirror, za, period, base_field).B
    field_b =
        mirror === nothing || za == zb ? field_a :
        _sg_mirror_field(mirror, zb, period, base_field).B
    magnetic_a, magnetic_b, factor = if wa == wb
        field_a, field_b, wa
    else
        wa * field_a, wb * field_b, one(_SlabPitchQ)
    end
    available = magnetic_a * Q(mua) + magnetic_b * Q(mub)
    share = Q(rand(rng, T))
    ma = _from_exact(T, share * available / magnetic_a)
    mb = _from_exact(T, (1 - share) * available / magnetic_b)
    isfinite(ma) && isfinite(mb) && ma >= 0 && mb >= 0 ||
        throw(ArgumentError("relaxed mirror gyrocentre pair moment is not representable"))
    delta_a = magnetic_a * (Q(ma) - Q(mua))
    delta_b = magnetic_b * (Q(mb) - Q(mub))
    residual = delta_a + delta_b
    energy = factor * residual
    # Only the loss matched by a gain is a transfer.
    transfer = factor * (abs(delta_a) + abs(delta_b) - abs(residual)) / 2
    return (; ma, mb, field_a, field_b, energy, transfer)
end

function _sg_mirror_pair_radius_changed(::Type{T}, population, B, old_mu, new_mu) where {T}
    isequal(old_mu, new_mu) && return false
    q, m = population.q, population.m
    return !isequal(_sg_radius(T, q, m, B, old_mu), _sg_radius(T, q, m, B, new_mu))
end

# Local fields of a mirror thermal pair at its frozen positions. The full-vector
# guide also returns the exact operands of the B*par phase-space Jacobian.
function _sg_thermal_mirror_fields(st, mirror, za, zb, population_a, population_b)
    Q = _exact_rational
    field_a = _sg_mirror_field(mirror, za, st.g.L[3], st.B0)
    field_b = za == zb ? field_a : _sg_mirror_field(mirror, zb, st.g.L[3], st.B0)
    jacobian = if mirror isa _SlabGyroVectorMirror
        (Q(population_a.m) / Q(population_a.q), field_a, Q(population_b.m) / Q(population_b.q), field_b)
    else
        nothing
    end
    return field_a, field_b, jacobian
end

function _sg_pair_cell!(cells, order, positions, weights, n, inverse_cell_length, moments = nothing)
    Q = _exact_rational
    linear = LinearIndices(n)
    used = 0
    for p in eachindex(weights)
        iszero(weights[p]) && continue
        moments !== nothing && iszero(moments[p]) && continue
        node = ntuple(d -> floor(Int, Q(positions[d][p]) * inverse_cell_length[d]) + 1, 3)
        cells[p] = linear[node...]
        used += 1
        order[used] = p
    end
    active = view(order, 1:used)
    sort!(active; by = p -> (cells[p], p))
    return active
end

function _sg_pair_cell_end(cells, order, lo, cell)
    hi = lo
    while hi < lastindex(order) && cells[order[hi+1]] == cell
        hi += 1
    end
    return hi
end

function _sg_stage_interspecies!(
    st,
    stage::Vector{_SlabGyroStage{T}},
    work::_SlabPairRelaxation{T},
    populations::NTuple{2,Int},
    probability,
    legacy,
) where {T}
    Q = _exact_rational
    B = Q(st.B0)
    mirror = st.mirror
    fixed_parallel = (mirror !== nothing && !work.thermal) || work.opening !== nothing
    ka, kb = populations
    pa, pb = st.owners[ka], st.owners[kb]
    row_a, row_b = stage[ka], stage[kb]
    mu_a, mu_b = work.mu[ka], work.mu[kb]
    radius_a, radius_b = work.radius[ka], work.radius[kb]
    mass_a, mass_b = Q(pa.m), Q(pb.m)
    # Each slice uses that population's local marker indices, even when the
    # other population has a marker with the same index.
    stop_a = length(pa.weight)
    range_a, range_b = 1:stop_a, (stop_a+1):length(work.cells)
    cells_a, cells_b = view(work.cells, range_a), view(work.cells, range_b)
    order_a = _sg_pair_cell!(
        cells_a,
        view(work.order, range_a),
        row_a.X,
        pa.weight,
        st.g.n,
        work.inverse_cell_length,
    )
    order_b = _sg_pair_cell!(
        cells_b,
        view(work.order, range_b),
        row_b.X,
        pb.weight,
        st.g.n,
        work.inverse_cell_length,
    )

    count = 0
    radius_changed = false
    energy = impulse = transfer = zero(_SlabPitchQ)
    rng = work.trial_rng
    lo_a, lo_b = firstindex(order_a), firstindex(order_b)
    while lo_a <= lastindex(order_a) && lo_b <= lastindex(order_b)
        cell_a, cell_b = cells_a[order_a[lo_a]], cells_b[order_b[lo_b]]
        if cell_a < cell_b
            lo_a = _sg_pair_cell_end(cells_a, order_a, lo_a, cell_a) + 1
            continue
        elseif cell_b < cell_a
            lo_b = _sg_pair_cell_end(cells_b, order_b, lo_b, cell_b) + 1
            continue
        end
        hi_a = _sg_pair_cell_end(cells_a, order_a, lo_a, cell_a)
        hi_b = _sg_pair_cell_end(cells_b, order_b, lo_b, cell_b)
        group_a, group_b = view(order_a, lo_a:hi_a), view(order_b, lo_b:hi_b)
        hi_a > lo_a && Random.shuffle!(rng, group_a)
        hi_b > lo_b && Random.shuffle!(rng, group_b)
        for (a, b) in zip(group_a, group_b)
            va, vb, mua, mub = row_a.vpar[a], row_b.vpar[b], mu_a[a], mu_b[b]
            iszero(mua) && iszero(mub) && (fixed_parallel || va == vb) && continue
            _sg_pair_event(rng, probability, legacy) || continue
            wa, wb = Q(pa.weight[a]), Q(pb.weight[b])
            next_parallel = if !fixed_parallel && mirror !== nothing
                field_a, field_b, jacobian =
                    _sg_thermal_mirror_fields(st, mirror, row_a.X[3][a], row_b.X[3][b], pa, pb)
                na, nb, ma, mb, de, dp = _sg_weighted_pair_row(
                    T,
                    va,
                    vb,
                    mua,
                    mub,
                    mass_a * wa,
                    mass_b * wb,
                    wa * field_a.B,
                    wb * field_b.B,
                    rng;
                    jacobian,
                )
                energy += de
                impulse += dp
                # Equal rounded reference radii can hide different local rings.
                radius_changed =
                    radius_changed ||
                    _sg_mirror_pair_radius_changed(T, pa, field_a.B, mua, ma) ||
                    _sg_mirror_pair_radius_changed(T, pb, field_b.B, mub, mb)
                (na, nb)
            elseif !fixed_parallel
                na, nb, ma, mb, de, dp = _sg_weighted_pair_row(
                    T,
                    va,
                    vb,
                    mua,
                    mub,
                    mass_a * wa,
                    mass_b * wb,
                    B * wa,
                    B * wb,
                    rng,
                )
                energy += de
                impulse += dp
                (na, nb)
            else
                exchange = _sg_perpendicular_pair_row(
                    T,
                    mirror,
                    st.B0,
                    st.g.L[3],
                    row_a.X[3][a],
                    row_b.X[3][b],
                    mua,
                    mub,
                    wa,
                    wb,
                    rng,
                )
                ma, mb = exchange.ma, exchange.mb
                energy += exchange.energy
                transfer += exchange.transfer
                if mirror !== nothing
                    radius_changed =
                        radius_changed ||
                        _sg_mirror_pair_radius_changed(T, pa, exchange.field_a, mua, ma) ||
                        _sg_mirror_pair_radius_changed(T, pb, exchange.field_b, mub, mb)
                end
                nothing
            end
            ra = _sg_radius(T, pa.q, pa.m, st.B0, ma)
            rb = _sg_radius(T, pb.q, pb.m, st.B0, mb)
            if next_parallel !== nothing
                if mirror === nothing
                    radius_changed |= !isequal(ra, radius_a[a]) || !isequal(rb, radius_b[b])
                end
                row_a.vpar[a], row_b.vpar[b] = next_parallel
            end
            mu_a[a], mu_b[b], radius_a[a], radius_b[b] = ma, mb, ra, rb
            count = Base.checked_add(count, 1)
        end
        lo_a, lo_b = hi_a + 1, hi_b + 1
    end
    return (; count, energy, impulse, transfer, radius_changed)
end

function _sg_stage_collision!(
    st,
    stage,
    work::_SlabPairRelaxation{T},
    probability,
    legacy = false,
) where {T}
    populations = work.populations
    if populations !== nothing
        return _sg_stage_interspecies!(st, stage, work, populations, probability, legacy)
    end
    Q = _exact_rational
    B = Q(st.B0)
    mirror = st.mirror
    fixed_parallel = (mirror !== nothing && !work.thermal) || work.opening !== nothing
    count = 0
    radius_changed = false
    energy = impulse = transfer = zero(_SlabPitchQ)
    rng = work.trial_rng
    for (k, population) in enumerate(st.owners)
        row, mu, radius = stage[k], work.mu[k], work.radius[k]
        order = _sg_pair_cell!(
            work.cells,
            work.order,
            row.X,
            population.weight,
            st.g.n,
            work.inverse_cell_length,
        )
        mass = Q(population.m)
        lo = firstindex(order)
        while lo <= lastindex(order)
            cell = work.cells[order[lo]]
            hi = _sg_pair_cell_end(work.cells, order, lo, cell)
            hi > lo && Random.shuffle!(rng, view(order, lo:hi))
            for i = lo:2:(hi-1)
                a, b = order[i], order[i+1]
                va, vb, mua, mub = row.vpar[a], row.vpar[b], mu[a], mu[b]
                if iszero(mua) && iszero(mub) && (fixed_parallel || va == vb)
                    continue
                end
                _sg_pair_event(rng, probability, legacy) || continue
                weight = Q(population.weight[a])
                if !fixed_parallel
                    if mirror !== nothing
                        # Thermal mirror pairs always use their local factors.
                        other_weight = Q(population.weight[b])
                        field_a, field_b, jacobian = _sg_thermal_mirror_fields(
                            st,
                            mirror,
                            row.X[3][a],
                            row.X[3][b],
                            population,
                            population,
                        )
                        na, nb, ma, mb, de, dp = _sg_weighted_pair_row(
                            T,
                            va,
                            vb,
                            mua,
                            mub,
                            mass * weight,
                            mass * other_weight,
                            weight * field_a.B,
                            other_weight * field_b.B,
                            rng;
                            jacobian,
                        )
                        energy += de
                        impulse += dp
                        # Equal rounded reference radii can hide different local rings.
                        radius_changed =
                            radius_changed ||
                            _sg_mirror_pair_radius_changed(T, population, field_a.B, mua, ma) ||
                            _sg_mirror_pair_radius_changed(T, population, field_b.B, mub, mb)
                    elseif work.weighted && population.weight[a] != population.weight[b]
                        other_weight = Q(population.weight[b])
                        na, nb, ma, mb, de, dp = _sg_weighted_pair_row(
                            T,
                            va,
                            vb,
                            mua,
                            mub,
                            mass * weight,
                            mass * other_weight,
                            B * weight,
                            B * other_weight,
                            rng,
                        )
                        energy += de
                        impulse += dp
                    else
                        internal = ((Q(va) - Q(vb)) / 2)^2 + B * (Q(mua) + Q(mub)) / mass
                        na, nb, ma, mb = _sg_pair_row(T, va, vb, B, mass, internal, rng)
                        energy +=
                            weight * (
                                mass * (Q(na)^2 + Q(nb)^2 - Q(va)^2 - Q(vb)^2) / 2 +
                                B * (Q(ma) + Q(mb) - Q(mua) - Q(mub))
                            )
                        impulse += weight * mass * (Q(na) + Q(nb) - Q(va) - Q(vb))
                    end
                    row.vpar[a], row.vpar[b] = na, nb
                else
                    za, zb = row.X[3][a], row.X[3][b]
                    unequal_weights = work.weighted && population.weight[a] != population.weight[b]
                    other_weight = unequal_weights ? Q(population.weight[b]) : weight
                    exchange = _sg_perpendicular_pair_row(
                        T,
                        mirror,
                        st.B0,
                        st.g.L[3],
                        za,
                        zb,
                        mua,
                        mub,
                        weight,
                        other_weight,
                        rng,
                    )
                    ma, mb = exchange.ma, exchange.mb
                    energy += exchange.energy
                    transfer += exchange.transfer
                    if mirror !== nothing
                        # Equal rounded reference radii can hide different local rings.
                        radius_changed =
                            radius_changed ||
                            _sg_mirror_pair_radius_changed(
                                T,
                                population,
                                exchange.field_a,
                                mua,
                                ma,
                            ) ||
                            _sg_mirror_pair_radius_changed(T, population, exchange.field_b, mub, mb)
                    end
                end
                ra = _sg_radius(T, population.q, population.m, st.B0, ma)
                rb = _sg_radius(T, population.q, population.m, st.B0, mb)
                if !fixed_parallel && mirror === nothing
                    radius_changed |= !isequal(ra, radius[a]) || !isequal(rb, radius[b])
                end
                mu[a], mu[b], radius[a], radius[b] = ma, mb, ra, rb
                count = Base.checked_add(count, 1)
            end
            lo = hi + 1
        end
    end
    return (; count, energy, impulse, transfer, radius_changed)
end

function _sg_collision_receipt(
    ::_SlabPairRelaxation{T,_SlabPairReport},
    first,
    second,
    field_change,
) where {T}
    return _SlabPairReport(
        (first.count, second.count),
        first.energy + second.energy,
        field_change,
        first.impulse + second.impulse,
    )
end

function _sg_collision_receipt(
    ::_SlabPairRelaxation{T,_SlabMirrorPairReport},
    first,
    second,
    field_change,
) where {T}
    return _SlabMirrorPairReport(
        (first.count, second.count),
        first.energy + second.energy,
        field_change,
        first.impulse + second.impulse,
        first.transfer + second.transfer,
    )
end

function _sg_em_pair_source_arrays(opening)
    arrays = Any[opening.X, opening.mu]
    append!(arrays, opening.mu)
    for X in opening.X
        append!(arrays, X)
    end
    return arrays
end

_sg_em_pair_source_arrays(opening::_SlabEMParallelPairInputs) =
    Any[opening.canonical, opening.canonical...]

function _sg_em_parallel_publish_opening!(opening::_SlabEMParallelPairInputs, canonical, rng)
    for k in eachindex(opening.canonical)
        copyto!(opening.canonical[k], canonical[k])
    end
    copy!(opening.rng, rng)
    return nothing
end

function _sg_em_pair_publish_opening!(opening::_SlabEMPairInputs, positions, moments, rng)
    for k in eachindex(opening.X)
        foreach(copyto!, opening.X[k], positions[k])
        copyto!(opening.mu[k], moments[k])
    end
    copy!(opening.rng, rng)
    return nothing
end
