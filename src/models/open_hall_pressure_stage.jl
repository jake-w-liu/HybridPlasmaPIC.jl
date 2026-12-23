# Electron heat conduction and the electron pressure rate of one centered stage. The
# serial and the distributed model share these kernels, so equal inputs give equal bits.
#
# Every edge holds one heat transfer as a Float64 pair. Both of its cells read that pair,
# with opposite signs, so conduction conserves energy exactly. Each pressure rate is the
# correctly rounded exact stage law. Double-double sums with an error bound settle almost
# every cell, and the others use rational arithmetic.

const _ZERO_PAIR = (0.0, 0.0)

# Nearest pair of a rational. An infinite leading part has no remainder.
function _dd_pair(x::_OpenHallQ)
    head = _from_exact(Float64, x)
    isfinite(head) || return (head, 0.0)
    return (head, _from_exact(Float64, x - _exact_rational(head)))
end

# Products of a few operands and their double-double remainders stay normal.
@inline _dd_operand(x::Float64) = 0x1p-200 <= abs(x) <= 0x1p200
@inline _dd_in_range(x::Float64) = 0x1p-800 <= abs(x) <= 0x1p800

# Exact sum of Float64 pairs. `rest` takes terms that were computed as rationals.
mutable struct _ExactPairSum
    const pairs::_ExactProductSum
    rest::_OpenHallQ
end
_ExactPairSum() = _ExactPairSum(_ExactProductSum(), zero(_OpenHallQ))

@inline function _add_pair!(total::_ExactPairSum, pair::_DoubleFloat64)
    _add_product!(total.pairs, pair[1], 1.0)
    _add_product!(total.pairs, pair[2], 1.0)
    return nothing
end
_exact_rational(total::_ExactPairSum) = _exact_rational(total.pairs) + total.rest

# Round one rational heat or entropy term to 128 bits, so that sums over cells with
# unrelated temperature denominators stay short.
_open_hall_heat_term(x::_OpenHallQ) = _round_significant(x, 128)

# --- Conduction along fixed grid axes -----------------------------------------------------

# Conductance of one edge per axis, at the x faces and in the interior.
struct _OpenHallFixedHeat{D}
    exact::NTuple{D,NTuple{2,_OpenHallQ}}
    pairs::NTuple{D,NTuple{2,_DoubleFloat64}}
end

_open_hall_heat_law(op, conductivity) = _open_hall_fixed_heat(op.n, op, conductivity)
function _open_hall_fixed_heat(n::NTuple{D,Int}, op, conductivity) where {D}
    Q = _exact_rational
    spacing = map(Q, op.dx)
    area = prod(Base.tail(spacing))
    κ = _open_hall_conductivity_axes(conductivity, Val(D))
    weights = (Q(op.sbp.H[1]), Q(op.sbp.H[2]))
    exact = ntuple(Val(D)) do d
        n[d] == 1 && return (zero(_OpenHallQ), zero(_OpenHallQ))
        axial = area * κ[d] / spacing[d]
        return d == 1 ? (axial, axial) : map(H -> H * axial / spacing[d], weights)
    end
    return _OpenHallFixedHeat(exact, map(faces -> map(_dd_pair, faces), exact))
end

# Heat G*(q/m - p/n) that a cell with pressure p and density n gains from its neighbor
# (q, m), the entropy it creates, and whether both are accurate pairs. The exact products
# q*n and p*m give the difference, so nearly equal temperatures lose no accuracy.
@inline function _open_hall_edge_heat(
    conductance::_DoubleFloat64,
    p::Float64,
    n::Float64,
    q::Float64,
    m::Float64,
)
    all(_dd_operand, (conductance[1], p, n, q, m)) || return _ZERO_PAIR, _ZERO_PAIR, false
    a, a_low = _eft_two_product(q, n)
    b, b_low = _eft_two_product(p, m)
    difference = _eft_sum_dd((a, -b, a_low, -b_low))
    iszero(difference[1]) && return _ZERO_PAIR, _ZERO_PAIR, true
    jump = _dd_div(difference, _eft_two_product(n, m))
    transfer = _dd_mul(conductance, jump)
    affinity = _dd_div(difference, _eft_two_product(p, q))
    entropy = _dd_mul(transfer, affinity)
    return transfer, entropy, all(_dd_in_range, (jump[1], transfer[1], affinity[1], entropy[1]))
end

function _open_hall_exact_edge_heat(conductance::_OpenHallQ, p, n, q, m)
    Q = _exact_rational
    left, right = Q(p) / Q(n), Q(q) / Q(m)
    jump = right - left
    transfer = conductance * jump
    return _dd_pair(transfer), _open_hall_heat_term(transfer * jump / (left * right))
end

# Position of a cell in the plane normal to `axis`, in storage order.
@inline function _open_hall_plane_slot(shape::NTuple{D,Int}, I::CartesianIndex{D}, axis) where {D}
    slot, stride = 1, 1
    for d = 1:D
        d == axis && continue
        slot += (I[d] - 1) * stride
        stride *= shape[d]
    end
    return slot
end

# Pressure and density of the next cell along `axis`. A `halo` holds the planes received
# from the lower and the upper neighbor process as alternating values.
@inline function _open_hall_heat_neighbor(p, n, halo, I, axis, direction)
    count = size(p, axis)
    j = I[axis] + direction
    if halo === nothing || 1 <= j <= count
        J = Base.setindex(I, j < 1 ? count : j > count ? 1 : j, axis)
        return Float64(p[J]), Float64(n[J])
    end
    received = halo.recv[direction < 0 ? 1 : 2]
    slot = _open_hall_plane_slot(size(p), I, axis)
    return Float64(received[2*slot-1]), Float64(received[2*slot])
end

_open_hall_finite_transfer(pair, I) =
    isfinite(first(pair)) ? pair : throw(_OpenHallRetry(:conductive_rate_range, I))

# Fill `transfer[I]`, the heat that cell I gains from its upper neighbor, and `below`, the
# same quantity for the edges under the first owned plane. Both owners of an edge between
# processes evaluate it in this one orientation.
function _open_hall_fixed_axis!(entropy, transfer, below, exact, pairs, p, n, halo, axis)
    fast = _boris_accuracy_mode()
    nx, count = size(p, 1), size(p, axis)
    for I in CartesianIndices(p)
        # There is no exterior x edge. Transverse edges wrap.
        axis == 1 && I[1] == count && continue
        region = _open_hall_end_node(I[1], nx) ? 1 : 2
        own = (Float64(p[I]), Float64(n[I]))
        next = _open_hall_heat_neighbor(p, n, halo, I, axis, 1)
        pair, created, settled = _open_hall_edge_heat(pairs[region], own..., next...)
        if fast && settled
            _add_pair!(entropy, created)
        else
            exact_pair, term = _open_hall_exact_edge_heat(exact[region], own..., next...)
            pair = _open_hall_finite_transfer(exact_pair, I)
            entropy.rest += term
        end
        transfer[I] = pair
    end
    halo === nothing && return nothing
    for I in CartesianIndices(p)
        I[axis] == 1 || continue
        region = _open_hall_end_node(I[1], nx) ? 1 : 2
        own = (Float64(p[I]), Float64(n[I]))
        previous = _open_hall_heat_neighbor(p, n, halo, I, axis, -1)
        pair, _, settled = _open_hall_edge_heat(pairs[region], previous..., own...)
        if !(fast && settled)
            exact_pair, _ = _open_hall_exact_edge_heat(exact[region], previous..., own...)
            pair = _open_hall_finite_transfer(exact_pair, I)
        end
        below[_open_hall_plane_slot(size(p), I, axis)] = pair
    end
    return nothing
end

# Evaluate every owned edge and return the entropy created by conduction.
function _open_hall_heat_edges!(
    transfer,
    below,
    law::_OpenHallFixedHeat{D},
    pressure,
    density,
    B,
    halos,
) where {D}
    entropy = _ExactPairSum()
    for d = 1:D
        # Edges of an inactive axis keep their initial zero transfer.
        iszero(first(law.exact[d])) && continue
        _open_hall_fixed_axis!(
            entropy,
            transfer[d],
            below[d],
            law.exact[d],
            law.pairs[d],
            pressure,
            density,
            halos[d],
            d,
        )
    end
    return entropy
end

# --- Conduction along the magnetic field --------------------------------------------------

# Constants of the field-aligned law, exact and as pairs. `settled` says that every
# constant is inside the range where pairs are accurate.
struct _OpenHallAlignedHeat{D,T,E,P}
    active::NTuple{D,Bool}
    exact::E
    pairs::P
    settled::Bool
end

@inline _open_hall_aligned_operand(x::Float64) = 0x1p-60 <= abs(x) <= 0x1p60
@inline _open_hall_aligned_term(x::Float64) = iszero(x) || _open_hall_aligned_operand(x)
_open_hall_aligned_limit(::Nothing) = true
_open_hall_aligned_limit((alpha, mass)) =
    _open_hall_aligned_operand(alpha) && 0x1p-120 <= mass <= 0x1p120

_open_hall_heat_law(op, config::NamedTuple) = _open_hall_aligned_heat(op.n, op, config)
function _open_hall_aligned_heat(n::NTuple{D,Int}, op, config) where {D}
    Q = _exact_rational
    T = typeof(config.parallel)
    spacing = map(Q, op.dx)
    half_area = prod(Base.tail(spacing)) / 2
    half_volume = (half_area * Q(op.sbp.H[1]), half_area * Q(op.sbp.H[2]))
    exact = (
        coefficients = _open_hall_aligned_coefficients(config),
        limit = _open_hall_heat_limit(config),
        spacing = spacing,
        inverse_spacing = map(inv, spacing),
        half_volume = half_volume,
    )
    parallel, perpendicular = Float64(config.parallel), Float64(config.perpendicular)
    magnetic = Float64(config.magnetic_scale)
    magnetic2 = _eft_two_product(magnetic, magnetic)
    limited = haskey(config, :alpha)
    pairs = (
        gradient = map(h -> _dd_pair(2 / h), spacing),
        parallel_field = _dd_mul(magnetic2, parallel),
        perpendicular = perpendicular,
        difference = _eft_two_sum(parallel, -perpendicular),
        magnetic2 = magnetic2,
        reference = Float64(config.reference_temperature),
        half_volume = map(_dd_pair, half_volume),
        path = map(V -> map(h -> _dd_pair(h / V), spacing), half_volume),
        limit = limited ? (Float64(config.alpha), Float64(config.electron_mass)) : nothing,
    )
    used = (
        parallel,
        magnetic,
        pairs.reference,
        map(first, pairs.gradient)...,
        map(first, pairs.half_volume)...,
        map(h -> Float64(h), op.dx)...,
    )
    settled =
        all(_open_hall_aligned_operand, used) &&
        _open_hall_aligned_term(perpendicular) &&
        _open_hall_aligned_term(pairs.difference[1]) &&
        _open_hall_aligned_limit(pairs.limit)
    return _OpenHallAlignedHeat{D,T,typeof(exact),typeof(pairs)}(
        map(>(1), n),
        exact,
        pairs,
        settled,
    )
end

# Largest T at or below sqrt(p/(n*c)). A root too close to a stored number is recomputed
# exactly, because the law rounds it down.
function _open_hall_root_down(::Type{T}, p::Float64, n::Float64, c::Float64) where {T}
    head, tail = _dd_sqrt(_dd_div((p, 0.0), _eft_two_product(n, c)))
    root = T(head)
    stored = Float64(root) == head
    if stored && abs(tail) < 0x1p-96 * head
        Q = _exact_rational
        return _from_exact(
            Float64,
            _scaled_positive_rational_root(T, Q(p) / (Q(n) * Q(c)), RoundDown),
        )
    end
    above = Float64(root) > head || (stored && tail < 0)
    return Float64(above ? prevfloat(root) : root)
end

# Spitzer factor min(1, Θ/Θref)^(5/2), or zero below the range where pairs are accurate.
@inline function _open_hall_temperature_factor(::Type{T}, p, n, reference) where {T}
    limit, limit_low = _eft_two_product(n, reference)
    (p > limit || (p == limit && limit_low <= 0)) && return (1.0, 0.0)
    ratio = _dd_div((p, 0.0), (limit, limit_low))
    ratio[1] >= 0x1p-60 || return _ZERO_PAIR
    return _dd_mul(_dd_mul(ratio, ratio), _open_hall_root_down(T, p, n, reference))
end

# Factor cap/(cap + |q|_1) that keeps the node flux below alpha*p*sqrt(Θ/m_e).
@inline _open_hall_saturation(::Type, ::Nothing, args...) = (1.0, 0.0)
@inline function _open_hall_saturation(
    ::Type{T},
    (alpha, mass)::NTuple{2,Float64},
    p,
    n,
    edges::NTuple{D},
    fluxes,
    path,
) where {T,D}
    demand = _ZERO_PAIR
    for d = 1:D
        part = _dd_mul(_dd_mul(edges[d][1], fluxes[d]), path[d])
        demand = part[1] < 0 ? _dd_sub(demand, part) : _dd_add(demand, part)
    end
    iszero(demand[1]) && return (1.0, 0.0)
    cap = _dd_mul(_eft_two_product(alpha, p), _open_hall_root_down(T, p, n, mass))
    return _dd_div(cap, _dd_add(cap, demand))
end

# Heat that cell I gains along each axis from one set of neighbors, and the entropy this
# creates. `neighbors[d]` holds a direction (0 without an edge), a pressure and a density.
@inline function _open_hall_aligned_sample(
    law::_OpenHallAlignedHeat{D,T},
    region,
    p::Float64,
    n::Float64,
    field::NTuple{3,Float64},
    neighbors::NTuple{D,Tuple{Int,Float64,Float64}},
) where {D,T}
    none = ntuple(_ -> _ZERO_PAIR, Val(D))
    settled =
        law.settled &&
        _open_hall_aligned_operand(p) &&
        _open_hall_aligned_operand(n) &&
        all(_open_hall_aligned_term, field) &&
        all(neighbors) do (direction, q, m)
            iszero(direction) || (_open_hall_aligned_operand(q) && _open_hall_aligned_operand(m))
        end
    settled || return none, _ZERO_PAIR, false
    constants = law.pairs
    # m*G(-1/Θ) with m = 2Θ_iΘ_j/(Θ_i+Θ_j), written with the products q*n and p*m.
    edges = ntuple(Val(D)) do d
        direction, q, m = neighbors[d]
        iszero(direction) && return _ZERO_PAIR, _ZERO_PAIR
        warm, cold = _eft_two_product(q, n), _eft_two_product(p, m)
        difference = _eft_sum_dd((warm[1], -cold[1], warm[2], -cold[2]))
        scale = _dd_div(constants.gradient[d], _dd_add(warm, cold))
        direction < 0 && (scale = (-scale[1], -scale[2]))
        return _dd_mul(scale, _eft_two_product(p, q)), _dd_mul(scale, difference)
    end
    all(edge -> iszero(edge[2][1]), edges) && return none, _ZERO_PAIR, true
    norm2 = _ZERO_PAIR
    for b in field
        norm2 = _dd_add(norm2, _eft_two_product(b, b))
    end
    total = _dd_add(norm2, constants.magnetic2)
    # The isotropic part (κ∥ b² + κ⊥ |B|²)/(|B|² + b²) has no cancellation.
    isotropic =
        _dd_div(_dd_add(constants.parallel_field, _dd_mul(norm2, constants.perpendicular)), total)
    along = _dd_div(constants.difference, total)
    projection = slope2 = _ZERO_PAIR
    for d = 1:D
        projection = _dd_add(projection, _dd_mul(edges[d][2], field[d]))
        slope2 = _dd_add(slope2, _dd_mul(edges[d][2], edges[d][2]))
    end
    pull = _dd_mul(along, projection)
    factor = _open_hall_temperature_factor(T, p, n, constants.reference)
    iszero(factor[1]) && return none, _ZERO_PAIR, false
    measure = _dd_mul(constants.half_volume[region], factor)
    classical = ntuple(Val(D)) do d
        iszero(first(neighbors[d])) && return _ZERO_PAIR
        axial = _dd_add(_dd_mul(isotropic, edges[d][2]), _dd_mul(pull, field[d]))
        return _dd_mul(measure, axial)
    end
    dissipation = _dd_add(_dd_mul(isotropic, slope2), _dd_mul(pull, projection))
    path = constants.path[region]
    saturation = _open_hall_saturation(T, constants.limit, p, n, edges, classical, path)
    transfers = map(edges, classical) do edge, flux
        _dd_mul(edge[1], _dd_mul(saturation, flux))
    end
    entropy = _dd_mul(saturation, _dd_mul(measure, dissipation))
    return transfers, entropy, all(t -> isfinite(t[1]), transfers) && _dd_in_range(entropy[1])
end

function _open_hall_exact_aligned_sample(
    law::_OpenHallAlignedHeat{D,T},
    region,
    p,
    n,
    B,
    I,
    neighbors,
) where {D,T}
    Q = _exact_rational
    exact = law.exact
    temperature = Q(p) / Q(n)
    edges = ntuple(Val(D)) do d
        direction, q, m = neighbors[d]
        iszero(direction) && return (weight = zero(_OpenHallQ), gradient = zero(_OpenHallQ))
        _open_hall_entropy_edge(temperature, Q(q) / Q(m), direction, exact.inverse_spacing[d])
    end
    tensor = _open_hall_aligned_tensor(T, temperature, B, I, exact.coefficients)
    half_volume = exact.half_volume[region]
    classical = _open_hall_aligned_fluxes(edges, tensor, half_volume)
    fluxes = if exact.limit === nothing
        classical
    else
        cap = _open_hall_heat_cap(T, exact.limit, p, temperature)
        _open_hall_limited_fluxes(edges, classical, half_volume, exact.spacing, cap)
    end
    transfers = map(edges, fluxes) do edge, flux
        _open_hall_finite_transfer(_dd_pair(edge.weight * flux), I)
    end
    entropy = sum(map((edge, flux) -> edge.gradient * flux, edges, fluxes))
    return transfers, _open_hall_heat_term(entropy)
end

# Every node samples its backward and its forward neighbors. An x end node samples its
# inner neighbor twice. `transfer` and `below` add the samples of both nodes of an edge;
# the part seen by another process is still missing for edges between processes.
function _open_hall_heat_edges!(
    transfer,
    below,
    law::_OpenHallAlignedHeat{D},
    pressure,
    density,
    B,
    halos,
) where {D}
    foreach(edge -> fill!(edge, _ZERO_PAIR), transfer)
    foreach(edge -> edge === nothing || fill!(edge, _ZERO_PAIR), below)
    fast = _boris_accuracy_mode()
    shape = size(pressure)
    entropy = _ExactPairSum()
    for I in CartesianIndices(pressure), side in (-1, 1)
        region = _open_hall_end_node(I[1], shape[1]) ? 1 : 2
        p, n = Float64(pressure[I]), Float64(density[I])
        neighbors = ntuple(Val(D)) do d
            law.active[d] || return (0, 0.0, 0.0)
            direction = _open_hall_heat_direction(I[d], shape[d], d, side)
            return (
                direction,
                _open_hall_heat_neighbor(pressure, density, halos[d], I, d, direction)...,
            )
        end
        field = map(b -> Float64(b[I]), B)
        gains, created, settled = _open_hall_aligned_sample(law, region, p, n, field, neighbors)
        if fast && settled
            _add_pair!(entropy, created)
        else
            gains, term = _open_hall_exact_aligned_sample(law, region, p, n, B, I, neighbors)
            entropy.rest += term
        end
        for d = 1:D
            gain = gains[d]
            iszero(gain[1]) && continue
            if first(neighbors[d]) > 0
                transfer[d][I] = _dd_add(transfer[d][I], gain)
                continue
            end
            lost = (-gain[1], -gain[2])
            if I[d] == 1 && halos[d] !== nothing
                slot = _open_hall_plane_slot(shape, I, d)
                below[d][slot] = _dd_add(below[d][slot], lost)
            else
                J = Base.setindex(I, I[d] == 1 ? shape[d] : I[d] - 1, d)
                transfer[d][J] = _dd_add(transfer[d][J], lost)
            end
        end
    end
    return entropy
end

# Heat gained by cell I through its upper and lower edge on every axis.
@inline function _open_hall_cell_heat(transfer::NTuple{D}, below, I) where {D}
    return ntuple(Val(D)) do d
        upper = transfer[d][I]
        lower = if I[d] > 1
            transfer[d][Base.setindex(I, I[d] - 1, d)]
        elseif d == 1
            _ZERO_PAIR
        elseif below[d] === nothing
            transfer[d][Base.setindex(I, size(transfer[d], d), d)]
        else
            below[d][_open_hall_plane_slot(size(transfer[d]), I, d)]
        end
        return upper, (-lower[1], -lower[2])
    end
end

# --- Electron pressure rate ---------------------------------------------------------------

@inline function _open_hall_electron_velocity(ui, w, d, I)
    return _open_hall_electron_velocity(ui[d][I], w.J[d][I], w.ninv[I])
end

@inline function _open_hall_electron_velocity(ion, current, reciprocal)
    Q = _exact_rational
    return Q(ion) - Q(current) * Q(reciprocal)
end

# The electron velocity ui - J/n as a double-double, with the size of its terms.
@inline function _open_hall_velocity_pair(ion, current, reciprocal)
    product, low = _eft_two_product(Float64(current), Float64(reciprocal))
    velocity, rest = _eft_two_sum(Float64(ion), -product)
    return velocity, rest - low, abs(Float64(ion)) + abs(product)
end

# The flux p*(ui - J/n), with whether it is certainly rounded once from the exact
# value. Neglected roundings stay below 81 * 2^-106 times the size of the terms
# while products are far from the ends of the range. `bound` is four times that.
@inline function _open_hall_certified_flux(
    pressure::T,
    ion::T,
    current::T,
    reciprocal::T,
) where {T<:Union{Float32,Float64}}
    _boris_accuracy_mode() || return zero(T), false
    velocity, rest, size = _open_hall_velocity_pair(ion, current, reciprocal)
    factor = Float64(pressure)
    magnitude = abs(factor) * size
    iszero(magnitude) && return zero(T), iszero(pressure) || (iszero(ion) && iszero(current))
    0x1p-400 <= magnitude <= 0x1p500 && abs(factor) <= 0x1p500 || return zero(T), false
    head, low = _eft_two_product(factor, velocity)
    value, tail = _eft_two_sum(head, fma(factor, rest, low))
    bound = 4 * 81 * 0x1p-106 * magnitude
    return _certain_rounding(T, value, value + (tail - bound), value + (tail + bound))
end
_open_hall_certified_flux(pressure::T, ion, current, reciprocal) where {T} = zero(T), false

@inline function _open_hall_pressure_flux(pressure::T, ion, current, reciprocal) where {T}
    value, certified = _open_hall_certified_flux(pressure, ion, current, reciprocal)
    certified && return value
    velocity = _open_hall_electron_velocity(ion, current, reciprocal)
    return _from_exact(T, _exact_rational(pressure) * velocity)
end

# A rate under construction: head, tail and a bound on the error of head + tail. Each
# bound is four times the sum of neglected roundings. An infinite bound is unresolved.
const _OpenHallRateSum = NTuple{3,Float64}
const _UNRESOLVED_RATE = (0.0, 0.0, Inf)

@inline function _open_hall_append(sum::_OpenHallRateSum, head, tail, bound)
    value, carry = _eft_two_sum(sum[1], head)
    return value, sum[2] + (carry + tail), sum[3] + bound
end

@inline function _open_hall_round_rate(::Type{T}, sum::_OpenHallRateSum) where {T}
    head, tail, bound = sum
    iszero(bound) && return zero(T), iszero(head) && iszero(tail)
    value, rest = _eft_two_sum(head, tail)
    return _certain_rounding(T, value, value + (rest - bound), value + (rest + bound))
end

# The advective rate -γ*divergence + (γ - 1)*sum(ue .* gradient). Roundings stay below
# (D + 8)^2 * 2^-106 times the size of the terms.
@inline function _open_hall_advective_rate(
    gamma::Float64,
    divergence,
    ions::NTuple{D},
    currents::NTuple{D},
    reciprocal,
    gradients::NTuple{D},
) where {D}
    1 < gamma <= 0x1p20 || return _UNRESOLVED_RATE
    head = tail = size = largest = 0.0
    resting = true
    for d = 1:D
        velocity, rest, terms = _open_hall_velocity_pair(ions[d], currents[d], reciprocal)
        gradient = Float64(gradients[d])
        product, low = _eft_two_product(velocity, gradient)
        head, carry = _eft_two_sum(head, product)
        tail += carry + fma(rest, gradient, low)
        size += terms * abs(gradient)
        largest = max(largest, abs(gradient))
        resting &= iszero(gradient) || (iszero(ions[d]) && iszero(currents[d]))
    end
    factor, factor_rest = _eft_two_sum(gamma, -1.0)
    work, work_low = _eft_two_product(factor, head)
    work_rest = fma(factor, tail, fma(factor_rest, head, work_low))
    flow, flow_rest = _eft_two_product(-gamma, Float64(divergence))
    magnitude = abs(flow) + factor * size
    iszero(magnitude) && return resting && iszero(divergence) ? (0.0, 0.0, 0.0) : _UNRESOLVED_RATE
    0x1p-400 <= magnitude <= 0x1p500 && size <= 0x1p500 && largest <= 0x1p500 ||
        return _UNRESOLVED_RATE
    total, low = _eft_two_sum(flow, work)
    return total, low + (flow_rest + work_rest), 4 * (D + 8)^2 * 0x1p-106 * magnitude
end

@inline _open_hall_rate_magnitude(x) = iszero(x) || 0x1p-400 <= x <= 0x1p500

# At an x face, replace the stored normal flux by the upwind reservoir trace: add
# normal*γ/H*(flux - velocity*trace). Also return whether the reservoir supplies it.
@inline function _open_hall_upwind_rate(sum, scale, normal, row, pressure, inflow, flux)
    velocity, rest, size = _open_hall_velocity_pair(row...)
    resting = iszero(row[1]) && iszero(row[2])
    resting || abs(velocity) > 0x1p-90 * size || return _UNRESOLVED_RATE, false
    entering = normal * velocity < 0
    trace = Float64(entering ? inflow : pressure)
    product, low = _eft_two_product(-velocity, trace)
    excess, carry = _eft_two_sum(Float64(flux), product)
    tail = carry + fma(-rest, trace, low)
    magnitude = scale[1] * (abs(Float64(flux)) + size * trace)
    _open_hall_rate_magnitude(magnitude) && trace <= 0x1p200 || return _UNRESOLVED_RATE, false
    head, head_low = _eft_two_product(scale[1], excess)
    correction = fma(scale[1], tail, fma(scale[2], excess, head_low))
    bound = 4 * 64 * 0x1p-106 * magnitude
    return _open_hall_append(sum, normal * head, normal * correction, bound), entering
end

# Add the conduction (γ - 1)/V * sum(transfers) of one cell.
@inline function _open_hall_conductive_rate(sum, scale, transfers::NTuple{D}) where {D}
    head = tail = size = 0.0
    for edges in transfers, (transfer, low) in edges
        head, carry = _eft_two_sum(head, transfer)
        tail += carry + low
        size += abs(transfer)
    end
    magnitude = scale[1] * size
    _open_hall_rate_magnitude(magnitude) || return _UNRESOLVED_RATE
    rate, low = _eft_two_product(scale[1], head)
    rest = fma(scale[1], tail, fma(scale[2], head, low))
    return _open_hall_append(sum, rate, rest, 4 * (2 * D + 8)^2 * 0x1p-106 * magnitude)
end

# Add the heating (γ - 1)/V * W of a cell at an x face. A bath with the temperature Θ
# supplies W = G*(Θ - p/n), and a prescribed flux supplies a given W.
@inline function _open_hall_bath_rate(sum, scale, face, pressure, density)
    if haskey(face, :inward)
        iszero(face.inward) && return sum
        power = face.power
        size = abs(power[1])
    else
        (conductance, temperature), p, n = face.pairs, Float64(pressure), Float64(density)
        all(_dd_operand, (conductance[1], temperature[1], p, n)) || return _UNRESOLVED_RATE
        ratio = _dd_div((p, 0.0), (n, 0.0))
        jump = _dd_sub(temperature, ratio)
        if iszero(jump[1])
            product, low = _eft_two_product(temperature[1], n)
            return face.stored && product == p && iszero(low) ? sum : _UNRESOLVED_RATE
        end
        power = _dd_mul(conductance, jump)
        size = conductance[1] * (temperature[1] + ratio[1])
    end
    magnitude = scale[1] * size
    0x1p-400 <= magnitude <= 0x1p500 && size <= 0x1p500 || return _UNRESOLVED_RATE
    return _open_hall_append(sum, _dd_mul(scale, power)..., 4 * 64 * 0x1p-106 * magnitude)
end

# Add the relaxation ν*(Θ*n - p) towards the temperature Θ, and return its sign.
@inline function _open_hall_relaxation_rate(sum, frequency, temperature, density, pressure)
    ν, n, p = Float64(frequency), Float64(density), Float64(pressure)
    iszero(ν) && return sum, 0
    product, product_low = _eft_two_product(Float64(temperature), n)
    excess, carry = _eft_two_sum(product, -p)
    excess, excess_low = _eft_two_sum(excess, carry + product_low)
    size = product + p
    magnitude = ν * size
    0x1p-400 <= magnitude <= 0x1p500 && 0x1p-400 <= product <= 0x1p500 || return _UNRESOLVED_RATE, 0
    iszero(excess) && return sum, 0
    abs(excess) > 0x1p-90 * size || return _UNRESOLVED_RATE, 0
    rate, low = _eft_two_product(ν, excess)
    bound = 4 * 32 * 0x1p-106 * magnitude
    return _open_hall_append(sum, rate, fma(ν, excess_low, low), bound), excess > 0 ? 1 : -1
end

@inline _open_hall_advective_pressure_rate(gamma, gamma_minus_one, divergence, work) =
    -gamma * _exact_rational(divergence) + gamma_minus_one * work

@inline function _open_hall_upwind_pressure(
    gamma,
    velocity,
    pressure,
    inflow,
    stored_flux,
    weight,
    normal,
)
    outward = normal * velocity
    boundary = outward * _exact_rational(outward < 0 ? inflow : pressure)
    interior = normal * _exact_rational(stored_flux)
    return gamma * (interior - boundary) / weight
end

# Constants of one rate evaluation. Pairs hold the values at the x faces and in the
# interior. Outside the safe range, or in another rounding mode, the double-double
# scales are NaN, which leaves every sum unresolved.
struct _OpenHallRateConstants{T}
    closure::Float64
    gamma::_OpenHallQ
    gamma_minus_one::_OpenHallQ
    area::_OpenHallQ
    weights::NTuple{2,_OpenHallQ}
    inflow::NTuple{2,T}
    source::NTuple{2,_DoubleFloat64}
    energy::NTuple{2,_DoubleFloat64}
    face::_DoubleFloat64
    walls::NTuple{2,Bool}
end

# Normal ion velocity and pressure of entering electrons at a face. No ion crosses a specular wall,
# and the electrons that a current carries through it have the local pressure.
@inline function _open_hall_face_inflow(constants, cell)
    constants.walls[cell.side] && return zero(cell.pressure), cell.pressure
    return cell.row[1][1], constants.inflow[cell.side]
end

function _open_hall_rate_constants(
    op,
    closure,
    inflow::NTuple{2,T},
    walls::NTuple{2,Bool} = (false, false),
) where {T}
    Q = _exact_rational
    fast = _boris_accuracy_mode()
    function scale(x)
        pair = _dd_pair(x)
        return fast && _dd_operand(pair[1]) ? pair : (NaN, NaN)
    end
    gamma = Q(closure)
    gamma_minus_one = gamma - 1
    area = prod(Q, Base.tail(op.dx))
    weights = (Q(op.sbp.H[1]), Q(op.sbp.H[2]))
    return _OpenHallRateConstants{T}(
        fast && closure isa Union{Float32,Float64} ? Float64(closure) : NaN,
        gamma,
        gamma_minus_one,
        area,
        weights,
        inflow,
        map(H -> scale(gamma_minus_one / (area * H)), weights),
        map(H -> scale(area * H / gamma_minus_one), weights),
        scale(gamma / weights[1]),
        walls,
    )
end

# Rates of one cell after advection, conduction, boundary heat and relaxation, with whether
# they all are certainly the rounded exact values.
@inline function _open_hall_certified_cell(
    ::Type{T},
    constants,
    cell,
    transfers,
    face,
    thermostat,
) where {T}
    sum = _open_hall_advective_rate(constants.closure, cell.divergence, cell.row...)
    entering = false
    if cell.side != 0
        ion, inflow = _open_hall_face_inflow(constants, cell)
        sum, entering = _open_hall_upwind_rate(
            sum,
            constants.face,
            cell.side == 1 ? -1 : 1,
            (ion, cell.row[2][1], cell.row[3]),
            cell.pressure,
            inflow,
            cell.flux,
        )
    end
    advective, settled = _open_hall_round_rate(T, sum)
    conducted = advective
    if transfers !== nothing
        sum = _open_hall_conductive_rate(sum, constants.source[cell.region], transfers)
        conducted, certified = _open_hall_round_rate(T, sum)
        settled &= certified
    end
    heated = conducted
    if face !== nothing
        scale = constants.source[cell.region]
        sum = _open_hall_bath_rate(sum, scale, face, cell.pressure, cell.density)
        heated, certified = _open_hall_round_rate(T, sum)
        settled &= certified
    end
    relaxed, direction = heated, 0
    if thermostat !== nothing
        frequency = _open_hall_thermostat_value(thermostat.rate, cell.index)
        temperature = _open_hall_thermostat_value(thermostat.temperature, cell.index)
        sum, direction =
            _open_hall_relaxation_rate(sum, frequency, temperature, cell.density, cell.pressure)
        relaxed, certified = _open_hall_round_rate(T, sum)
        settled &= certified
    end
    return (; advective, conducted, heated, relaxed, entering, direction), settled
end

function _open_hall_exact_rate(::Type{T}, rate, reason, index) where {T}
    value = _from_exact(T, rate)
    isfinite(value) || throw(_OpenHallRetry(reason, index))
    return value
end

# The same cell in rational arithmetic.
function _open_hall_exact_cell(::Type{T}, constants, cell, transfers, face, thermostat) where {T}
    Q = _exact_rational
    gamma, gamma_minus_one = constants.gamma, constants.gamma_minus_one
    ions, currents, reciprocal, gradients = cell.row
    weight = constants.weights[cell.region]
    volume = constants.area * weight
    velocity = map((u, J) -> _open_hall_electron_velocity(u, J, reciprocal), ions, currents)
    work = sum(map((v, g) -> v * Q(g), velocity, gradients))
    rate = _open_hall_advective_pressure_rate(gamma, gamma_minus_one, cell.divergence, work)
    entering = false
    if cell.side != 0
        ion, inflow = _open_hall_face_inflow(constants, cell)
        normal = cell.side == 1 ? -1 : 1
        crossing = _open_hall_electron_velocity(ion, currents[1], reciprocal)
        entering = normal * crossing < 0
        rate += _open_hall_upwind_pressure(
            gamma,
            crossing,
            cell.pressure,
            inflow,
            cell.flux,
            weight,
            normal,
        )
    end
    advective = _open_hall_exact_rate(T, rate, :pressure_rate_range, cell.index)
    conducted = advective
    if transfers !== nothing
        power = sum(edges -> sum(pair -> Q(pair[1]) + Q(pair[2]), edges), transfers)
        rate += gamma_minus_one * power / volume
        conducted = _open_hall_exact_rate(T, rate, :conductive_rate_range, cell.index)
    end
    heated = conducted
    if face !== nothing
        inward = if haskey(face, :inward)
            face.inward
        else
            jump = face.temperature - Q(cell.pressure) / Q(cell.density)
            _open_hall_heat_term(face.conductance * jump)
        end
        rate += gamma_minus_one * inward / volume
        heated = _open_hall_exact_rate(T, rate, :bath_rate_range, cell.index)
    end
    relaxed, direction = heated, 0
    if thermostat !== nothing
        source = _open_hall_thermostat_source(thermostat, cell.index, cell.density, cell.pressure)
        relaxed = _open_hall_exact_rate(T, rate + source, :thermostat_rate_range, cell.index)
        direction = Int(sign(source))
    end
    return (; advective, conducted, heated, relaxed, entering, direction)
end

# Exact sums of ue .* grad(pe) and of the stored pressure rate, over both x faces
# and over the interior. Cells in one region share their quadrature weight.
struct _OpenHallPressureSums
    work::NTuple{2,_ExactTripleSum}
    rate::NTuple{2,_ExactProductSum}
end
_OpenHallPressureSums() = _OpenHallPressureSums(
    (_ExactTripleSum(), _ExactTripleSum()),
    (_ExactProductSum(), _ExactProductSum()),
)

@inline function _open_hall_add_pressure!(
    sums,
    face::Bool,
    ions::NTuple{D,T},
    currents::NTuple{D,T},
    reciprocal::T,
    gradients::NTuple{D,T},
    rate::T,
) where {D,T}
    region = face ? 1 : 2
    for d = 1:D
        _add_product!(sums.work[region].products, ions[d], gradients[d])
        _add_product!(sums.work[region], -currents[d], reciprocal, gradients[d])
    end
    _add_product!(sums.rate[region], rate, one(T))
    return nothing
end

# Exact running totals of one rate evaluation. Pairs are per face for the enthalpy trace
# and per region otherwise.
struct _OpenHallStageSums
    pressure::_OpenHallPressureSums
    trace::NTuple{2,_ExactTripleSum}
    conducted::NTuple{2,_ExactProductSum}
    conductive_entropy::_ExactPairSum
    heating::NTuple{2,_ExactTripleSum}
    cooling::NTuple{2,_ExactTripleSum}
    relaxed::NTuple{2,_ExactProductSum}
end
function _OpenHallStageSums()
    triples() = (_ExactTripleSum(), _ExactTripleSum())
    products() = (_ExactProductSum(), _ExactProductSum())
    return _OpenHallStageSums(
        _OpenHallPressureSums(),
        triples(),
        products(),
        _ExactPairSum(),
        triples(),
        triples(),
        products(),
    )
end

# Both rates are stored numbers, so their difference enters exactly.
@inline function _open_hall_add_change!(total::_ExactProductSum, after::T, before::T) where {T}
    after == before && return nothing
    _add_product!(total, after, one(T))
    _add_product!(total, -before, one(T))
    return nothing
end

# Entropy of the conductive energy that the rounded rates represent, divided by p/n.
@inline function _open_hall_add_represented_entropy!(
    total::_ExactPairSum,
    constants,
    region,
    after,
    before,
    pressure,
    density,
)
    after == before && return nothing
    change = _eft_two_sum(Float64(after), -Float64(before))
    p, n = Float64(pressure), Float64(density)
    energy = _dd_mul(constants.energy[region], change)
    scaled = _dd_mul(energy, n)
    entropy = _dd_div(scaled, (p, 0.0))
    if _dd_operand(p) &&
       _dd_operand(n) &&
       all(_dd_in_range, (change[1], energy[1], scaled[1], entropy[1]))
        _add_pair!(total, entropy)
    else
        Q = _exact_rational
        capacity = constants.area * constants.weights[region] / constants.gamma_minus_one
        total.rest += _open_hall_heat_term(capacity * (Q(after) - Q(before)) * Q(n) / Q(p))
    end
    return nothing
end

# Net thermostat source ν*(Θ*n - p) of a cell that is heated (sign 1) or cooled (sign -1).
@inline function _open_hall_add_relaxation!(
    sums,
    region,
    direction,
    ν::T,
    Θ::T,
    n::T,
    p::T,
) where {T}
    iszero(direction) && return nothing
    total = direction > 0 ? sums.heating[region] : sums.cooling[region]
    rate = direction > 0 ? ν : -ν
    _add_product!(total, rate, Θ, n)
    _add_product!(total.products, -rate, p)
    return nothing
end

# Exact receipts of the baths. Pairs are per x face. Every heat or entropy term has 128 bits
# and a power of two as its denominator. `stored` adds the changes of the rounded rates.
struct _OpenHallBathSums
    inward::NTuple{2,_DyadicSum}
    outward::NTuple{2,_DyadicSum}
    stored::NTuple{2,_ExactProductSum}
    ideal_entropy::_DyadicSum
    represented_entropy::_DyadicSum
end
_OpenHallBathSums() = _OpenHallBathSums(
    (_DyadicSum(), _DyadicSum()),
    (_DyadicSum(), _DyadicSum()),
    (_ExactProductSum(), _ExactProductSum()),
    _DyadicSum(),
    _DyadicSum(),
)

# The sum overwrites the integer that it adds, so it gets a new one.
_open_hall_add_term!(total::_DyadicSum, x::_OpenHallQ) =
    _dyadic_add!(total, 1 * numerator(x), -trailing_zeros(denominator(x)))

# Add the heat of one cell and the entropy that it creates. Integers with one common divisor
# per term replace a chain of fractions. A prescribed flux is the same in all cells of a face
# and creates no entropy here.
function _open_hall_add_bath!(sums, side, face, finite, capacity, cell, rates)
    _open_hall_add_change!(sums.stored[side], rates.heated, rates.conducted)
    haskey(face, :inward) && return nothing
    (p, p_power), (n, n_power) = _dyadic_parts(cell.pressure), _dyadic_parts(cell.density)
    common = min(p_power, n_power)
    warm, cold = numerator(face.temperature), denominator(face.temperature)
    # The bath temperature Θ = warm/cold gives Θ - p/n = excess/(cold*n) and
    # n/p - 1/Θ = excess/(warm*p), with p and n in units of 2^common.
    density, pressure = BigInt(n) << (n_power - common), BigInt(p) << (p_power - common)
    excess = warm * density - cold * pressure
    iszero(excess) && return nothing
    conductance = face.conductance
    inward = _open_hall_heat_term(
        (numerator(conductance) * excess) // (denominator(conductance) * cold * density),
    )
    affinity(heat) =
        _open_hall_heat_term((numerator(heat) * excess) // (denominator(heat) * warm * pressure))
    _open_hall_add_term!(inward > 0 ? sums.inward[side] : sums.outward[side], abs(inward))
    _open_hall_add_term!(sums.ideal_entropy, affinity(inward))
    gained = capacity * (_exact_rational(rates.heated) - _exact_rational(rates.conducted))
    _open_hall_add_term!(sums.represented_entropy, affinity(gained))
    finite || return nothing
    # The gas receives the rounded work. The bath loses the ideal power that its
    # evolution uses.
    lost = _open_hall_heat_term((gained - inward) / face.temperature)
    _open_hall_add_term!(sums.represented_entropy, lost)
    return nothing
end

function _open_hall_bath_ledger(sums, faces, cells, capacity)
    prescribed = map(faces) do face
        face !== nothing && haskey(face, :inward) ? cells * face.inward : zero(_OpenHallQ)
    end
    return _OpenHallBathLedger(
        map((total, heat) -> _exact_rational(total) + max(heat, 0), sums.inward, prescribed),
        map((total, heat) -> _exact_rational(total) + max(-heat, 0), sums.outward, prescribed),
        map(total -> capacity * _exact_rational(total), sums.stored),
        _exact_rational(sums.ideal_entropy),
        _exact_rational(sums.represented_entropy),
    )
end

# Fill `out` with the pressure rate of every owned cell and return the exact totals.
# `stage` holds the owned stage fields, `bath` the x-face baths with their stage values.
function _open_hall_pressure_cells!(
    out::AbstractArray{T,D},
    stage,
    constants,
    transfer,
    below,
    bath,
    bath_faces,
    thermostat,
) where {T,D}
    Q = _exact_rational
    nx = size(out, 1)
    sums = _OpenHallStageSums()
    bath_sums = bath_faces === nothing ? nothing : _OpenHallBathSums()
    capacity = constants.area * constants.weights[1] / constants.gamma_minus_one
    for I in CartesianIndices(out)
        side = I[1] == 1 ? 1 : I[1] == nx ? 2 : 0
        region = side == 0 ? 2 : 1
        cell = (;
            index = I,
            side,
            region,
            row = (
                ntuple(d -> stage.ions[d][I], Val(D)),
                ntuple(d -> stage.currents[d][I], Val(D)),
                stage.reciprocal[I],
                ntuple(d -> stage.gradients[d][I], Val(D)),
            ),
            divergence = stage.divergence[I],
            flux = stage.flux[1][I],
            pressure = stage.pressure[I],
            density = stage.density[I],
        )
        transfers = transfer === nothing ? nothing : _open_hall_cell_heat(transfer, below, I)
        face = side == 0 || bath_faces === nothing ? nothing : bath_faces[side]
        rates, settled = _open_hall_certified_cell(T, constants, cell, transfers, face, thermostat)
        settled || (rates = _open_hall_exact_cell(T, constants, cell, transfers, face, thermostat))
        if face !== nothing
            finite = _open_hall_finite_bath(bath[side])
            _open_hall_add_bath!(bath_sums, side, face, finite, capacity, cell, rates)
        end
        out[I] = rates.relaxed
        _open_hall_add_pressure!(sums.pressure, side != 0, cell.row..., rates.relaxed)
        if side != 0
            normal = side == 1 ? -one(T) : one(T)
            ion, inflow = _open_hall_face_inflow(constants, cell)
            trace = rates.entering ? inflow : cell.pressure
            current, reciprocal = cell.row[2][1], cell.row[3]
            _add_product!(sums.trace[side].products, normal * ion, trace)
            _add_product!(sums.trace[side], -normal * current, reciprocal, trace)
        end
        if transfers !== nothing
            _open_hall_add_change!(sums.conducted[region], rates.conducted, rates.advective)
            _open_hall_add_represented_entropy!(
                sums.conductive_entropy,
                constants,
                region,
                rates.conducted,
                rates.advective,
                cell.pressure,
                cell.density,
            )
        end
        if thermostat !== nothing
            _open_hall_add_relaxation!(
                sums,
                region,
                rates.direction,
                _open_hall_thermostat_value(thermostat.rate, I),
                _open_hall_thermostat_value(thermostat.temperature, I),
                cell.density,
                cell.pressure,
            )
            _open_hall_add_change!(sums.relaxed[region], rates.relaxed, rates.heated)
        end
    end
    volumes = map(H -> constants.area * H, constants.weights)
    weighted(pair) = volumes[1] * Q(pair[1]) + volumes[2] * Q(pair[2])
    γm1 = constants.gamma_minus_one
    enthalpy = constants.area * constants.gamma / γm1
    return (
        power = weighted(sums.pressure.rate) / γm1,
        work = weighted(sums.pressure.work),
        faces = map(total -> enthalpy * Q(total), sums.trace),
        conduction = transfer === nothing ? nothing :
                     (
            energy = weighted(sums.conducted) / γm1,
            entropy = Q(sums.conductive_entropy),
        ),
        bath = bath_faces === nothing ? nothing :
               _open_hall_bath_ledger(bath_sums, bath_faces, length(out) ÷ nx, capacity),
        thermostat = thermostat === nothing ? nothing :
                     _OpenHallThermostatLedger(
            weighted(sums.heating) / γm1,
            weighted(sums.cooling) / γm1,
            weighted(sums.relaxed) / γm1,
        ),
    )
end
