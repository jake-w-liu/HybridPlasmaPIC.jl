# Heat along and across the magnetic field for the multidimensional donor transport.
#
# Links join two cells along one axis or along a diagonal of two axes. With the conductivity
# K = θ*(κ⊥ + (κ∥ - κ⊥)*(b0^2 + B*B')/(b0^2 + B^2)), θ = min(1, Θ/Θref)^(5/2) and the spacing h
# of a cell, the strength of a diagonal link is |K[d,e]|/(h[d]*h[e]), and that of a link along
# one axis is K[d,d]/h[d]^2 minus the strengths of its diagonals. No strength may be negative, so
# that heat always flows to the colder cell. A link conducts the mean strength of both cells
# times its part of the volume.

function _open_hall_multidim_tensor_link_count(op::MixedShockOperators{D}, graph) where {D}
    cells = length(graph.volume)
    interior_x = cells - cells ÷ op.n[1]
    count = length(graph.faces)
    for d = 1:D, e = (d+1):D
        (isone(op.n[d]) || isone(op.n[e])) && continue
        diagonal = Base.checked_mul(2, d == 1 ? interior_x : cells)
        count = Base.checked_add(count, diagonal)
    end
    return count
end

function _open_hall_multidim_tensor_faces(op::MixedShockOperators{D}, graph) where {D}
    dx = map(_exact_rational, op.dx)
    full_volume = prod(dx)
    faces = map(graph.faces) do face
        i, j, d, area = face
        return (i, j, d, 0, 0, area * dx[d])
    end
    sizehint!(faces, _open_hall_multidim_tensor_link_count(op, graph))
    sites = LinearIndices(op.n)
    for d = 1:D, e = (d+1):D
        (isone(op.n[d]) || isone(op.n[e])) && continue
        for orientation in (-1, 1), I in CartesianIndices(op.n)
            i, j = I[d], I[e]
            d == 1 && i == op.n[d] && continue
            across = i == op.n[d] ? 1 : i + 1
            shift = j + orientation
            along = shift < 1 ? op.n[e] : shift > op.n[e] ? 1 : shift
            index = Base.setindex(Base.setindex(Tuple(I), across, d), along, e)
            J = CartesianIndex(index)
            # x-crossing links use the full SBP cell measure. Links staying
            # in one x plane use its (possibly half-weight) dual volume.
            measure = d == 1 ? full_volume : graph.volume[I]
            push!(faces, (sites[I], sites[J], d, e, orientation, measure))
        end
    end
    return faces
end

# The constants of the law, each as an integer and a power of two. The width of an axis is the
# product of the other spacings, which is the volume of a cell over h[d].
struct _OpenHallTensorLaw{D,T}
    reference::T
    perpendicular::Tuple{Int64,Int}
    difference::Tuple{BigInt,Int}
    scale::Tuple{BigInt,Int}
    product::Tuple{BigInt,Int}
    widths::NTuple{D,BigInt}
    squares::NTuple{D,BigInt}
    width_power::Int
end

function _open_hall_dyadic(x::_OpenHallQ)
    parts = _BinaryFraction(x)
    isone(parts.den) || throw(ArgumentError("open Hall tensor heat requires binary coefficients"))
    return parts.num, parts.power
end

function _OpenHallTensorLaw(config, spacing::NTuple{D,_OpenHallQ}, ::Type{T}) where {D,T}
    Q = _exact_rational
    parallel, perpendicular = Q(config.parallel), Q(config.perpendicular)
    scale = Q(config.magnetic_scale)^2
    widths = map(h -> _open_hall_dyadic(prod(spacing) / h), spacing)
    lowest = minimum(last, widths)
    integers = map(((width, power),) -> width << (power - lowest), widths)
    return _OpenHallTensorLaw{D,T}(
        config.reference_temperature,
        _dyadic_parts(config.perpendicular),
        _open_hall_dyadic(parallel - perpendicular),
        _open_hall_dyadic(scale),
        _open_hall_dyadic(parallel * scale),
        integers,
        map(width -> width^2, integers),
        lowest,
    )
end

# Strengths of the links from each cell, first along the axes and then along the diagonals, with
# the sign of K[d,e]. A strength times the square of the volume of a full cell is
# strength/den*2^power. `row` is `den` times the odd part of the density. The bounds are at
# least as large as the strengths and have their signs.
struct _OpenHallTensorCells
    strength::Matrix{BigInt}
    bound::Matrix{Float64}
    den::Vector{BigInt}
    row::Vector{BigInt}
    power::Vector{Int}
end

function _OpenHallTensorCells(kinds::Int, cells::Int)
    integers(shape...) = [BigInt() for _ in CartesianIndices(shape)]
    strength = integers(kinds, cells)
    bound, power = zeros(kinds, cells), zeros(Int, cells)
    return _OpenHallTensorCells(strength, bound, integers(cells), integers(cells), power)
end

@inline _open_hall_link_kind(d, e, ::Val{D}) where {D} = iszero(e) ? d : D + d + e - 2
# A link that stays in an x face of the box has half of the volume of the other ones.
@inline _open_hall_link_halved(nodes, i, d) = d != 1 && _open_hall_layer(nodes, i) == 1
# A diagonal carries heat for one sign of K[d,e]. Links along an axis have the direction 0.
@inline _open_hall_link_open(strength, direction) = direction < 0 ? strength < 0 : strength > 0

# The common free flow of all links that leave a cell. `flow` is its coefficient times the volume
# of a full cell, and `lengths` holds the length of each kind of link.
struct _OpenHallTensorLimit{T}
    mass::T
    flow::_OpenHallQ
    lengths::Vector{Tuple{Int64,Int}}
    outgoing::Vector{_DyadicSum}
    free::Vector{BigInt}
    _OpenHallTensorLimit{T}(
        mass::T,
        flow::_OpenHallQ,
        lengths::Vector{Tuple{Int64,Int}},
        outgoing::Vector{_DyadicSum},
        free::Vector{BigInt},
    ) where {T} = new{T}(mass, flow, lengths, outgoing, free)
end

function _open_hall_tensor_limit(
    config,
    spacing::NTuple{D,_OpenHallQ},
    cells,
    ::Type{T},
) where {D,T}
    haskey(config, :alpha) || return nothing
    parts(length) = (x = _BinaryFraction(length); (Int64(x.num), x.power))
    lengths = Tuple{Int64,Int}[parts(length) for length in spacing]
    for d = 1:D, e = (d+1):D
        diagonal = _scaled_positive_rational_root(T, spacing[d]^2 + spacing[e]^2, RoundUp)
        push!(lengths, parts(diagonal))
    end
    return _OpenHallTensorLimit{T}(
        config.electron_mass,
        _exact_rational(config.alpha) * prod(spacing),
        lengths,
        [_DyadicSum() for _ = 1:cells],
        [BigInt() for _ = 1:cells],
    )
end

# The sum of the bounds of all links of a cell times its factor over its density is the largest
# fraction of its energy that conduction can drain in a unit of time.
mutable struct _OpenHallTensorDiffusion{D,T,F,L}
    const faces::F
    const nodes::Int
    const resolved::NTuple{D,Bool}
    const law::_OpenHallTensorLaw{D,T}
    const limit::L
    const density::Array{T,D}
    const cells::_OpenHallTensorCells
    const volume::_OpenHallQ
    const factors::NTuple{2,_OpenHallQ}
    const factor_bounds::NTuple{2,Float64}
    const sums::Vector{Float64}
    rates::Union{Nothing,Vector{_OpenHallQ}}
end

function _open_hall_tensor_diffusion(st, work, graph, density::Array{T,D}) where {T,D}
    Q = _exact_rational
    config, spacing, count = work.coefficient, map(Q, st.op.dx), length(density)
    volume = prod(spacing)
    excess = Q(st.model.closure.γ) - 1
    factors = ntuple(layer -> excess / (2 * volume * graph.volume[layer]), Val(2))
    limit = _open_hall_tensor_limit(config, spacing, count, T)
    return _OpenHallTensorDiffusion{D,T,typeof(work.faces),typeof(limit)}(
        work.faces,
        st.op.n[1],
        map(>(1), st.op.n),
        _OpenHallTensorLaw(config, spacing, T),
        limit,
        density,
        _OpenHallTensorCells(D + D * (D - 1) ÷ 2, count),
        volume,
        factors,
        map(_open_hall_float_up, factors),
        zeros(count),
        nothing,
    )
end

_open_hall_multidim_stage_diffusion(diffusion, pressure, B) = diffusion
function _open_hall_multidim_stage_diffusion(diffusion::_OpenHallTensorDiffusion, pressure, B)
    _open_hall_tensor_strengths!(diffusion, pressure, B)
    _open_hall_tensor_sums!(diffusion)
    diffusion.rates = nothing
    return diffusion
end

# Whether p/n is at least the reference temperature.
@inline function _open_hall_warm(p, n, reference)
    a, b, c = Float64(p), Float64(n), Float64(reference)
    limit = b * c
    if _boris_accuracy_mode() && 0x1p-900 <= limit < floatmax(Float64)
        return a == limit ? fma(b, c, -limit) <= 0 : a > limit
    end
    return _exact_rational(p) >= _exact_rational(n) * _exact_rational(reference)
end

# The first 53 bits of a positive integer, and the number of the others.
@inline function _leading_bits!(scratch::BigInt, x::BigInt)
    dropped = max(Base.GMP.MPZ.sizeinbase(x, 2) - 53, 0)
    return Float64(Base.GMP.MPZ.fdiv_q_2exp!(scratch, x, dropped) % Int64), dropped
end

function _open_hall_tensor_strengths!(
    diffusion::_OpenHallTensorDiffusion{D,T},
    pressure::Array{T,D},
    B::NTuple{3,Any},
) where {D,T}
    mpz = Base.GMP.MPZ
    (; law, resolved, density, cells) = diffusion
    (; strength, bound, den, row, power) = cells
    field, lengths = ntuple(_ -> BigInt(), Val(3)), ntuple(_ -> BigInt(), Val(D))
    square, isotropic, difference, total, term = ntuple(_ -> BigInt(), Val(5))
    kinds = axes(strength, 1)
    for i in eachindex(pressure)
        p, n = pressure[i], density[i]
        (n_odd, n_power) = _dyadic_parts(n)
        if iszero(p)
            # A cell without temperature conducts nothing.
            for k in kinds
                mpz.set_ui!(strength[k, i], 0)
                bound[k, i] = 0
            end
            mpz.set_ui!(den[i], 1)
            _set_int64!(row[i], n_odd)
            power[i] = 0
            continue
        end
        # The field is an integer vector times 2^field_power.
        parts = (_dyadic_parts(B[1][i]), _dyadic_parts(B[2][i]), _dyadic_parts(B[3][i]))
        field_power = minimum(part -> iszero(part[1]) ? typemax(Int) : part[2], parts)
        field_power == typemax(Int) && (field_power = 0)
        mpz.set_ui!(square, 0)
        for c = 1:3
            _set_int64!(field[c], abs(parts[c][1]))
            iszero(parts[c][1]) || mpz.mul_2exp!(field[c], parts[c][2] - field_power)
            mpz.add!(square, mpz.mul!(term, field[c], field[c]))
        end
        # den = b0^2 + B^2, isotropic = κ∥*b0^2 + κ⊥*B^2, and difference = κ∥ - κ⊥.
        mpz.set!(den[i], law.scale[1])
        den_power = _align_powers!(den[i], law.scale[2], square, 2field_power)
        mpz.add!(den[i], square)
        _mul_int64!(isotropic, square, law.perpendicular[1])
        mpz.set!(term, law.product[1])
        base = den_power + law.perpendicular[2]
        base = _align_powers!(isotropic, base, term, law.product[2])
        mpz.add!(isotropic, term)
        mpz.set!(difference, law.difference[1])
        slope = law.difference[2] + 2field_power
        base = _align_powers!(isotropic, base, difference, slope)
        # The length of an axis is its component of the field times its width.
        mpz.set_ui!(total, 0)
        for d = 1:D
            resolved[d] || continue
            mpz.add!(total, mpz.mul!(lengths[d], field[d], law.widths[d]))
        end
        for d = 1:D
            value = strength[d, i]
            if !resolved[d]
                mpz.set_ui!(value, 0)
                continue
            end
            # isotropic*width^2 + difference*(length^2 - length*(sum of the other lengths))
            mpz.sub!(mpz.mul_2exp!(term, lengths[d], 1), total)
            mpz.mul!(mpz.mul!(term, lengths[d]), difference)
            mpz.add!(mpz.mul!(value, isotropic, law.squares[d]), term)
            value < 0 && throw(_OpenHallRetry(:donor_tensor_row, (axis = d, index = i)))
        end
        for d = 1:D, e = (d+1):D
            value = strength[_open_hall_link_kind(d, e, Val(D)), i]
            if !(resolved[d] && resolved[e])
                mpz.set_ui!(value, 0)
                continue
            end
            mpz.mul!(mpz.mul!(value, lengths[d], lengths[e]), difference)
            (parts[d][1] < 0) == (parts[e][1] < 0) || mpz.neg!(value)
        end
        exponent = base + 2 * law.width_power - den_power
        if !_open_hall_warm(p, n, law.reference)
            # θ = p^2*root/(n*Θref)^2, where the root is that of p/(n*Θref) rounded down.
            (p_odd, p_power), (hot, hot_power) = _dyadic_parts(p), _dyadic_parts(law.reference)
            root, root_power = _open_hall_free_speed(T, p, n, law.reference)
            _mul_int64!(term, _mul_int64!(term, _set_int64!(term, p_odd), p_odd), root)
            foreach(k -> mpz.mul!(strength[k, i], term), kinds)
            _mul_int64!(term, _set_int64!(term, n_odd), hot)
            mpz.mul!(mpz.mul!(den[i], term), term)
            exponent += 2 * (p_power - n_power - hot_power) + root_power
        end
        _mul_int64!(row[i], den[i], n_odd)
        power[i] = exponent
        below, below_shift = _leading_bits!(term, den[i])
        for k in kinds
            value = strength[k, i]
            if iszero(value)
                bound[k, i] = 0
                continue
            end
            negative = value < 0
            above, above_shift = _leading_bits!(term, negative ? mpz.neg!(term, value) : value)
            shift = above_shift - below_shift + exponent
            # Dropped bits add less than one unit to the first ones.
            above += above_shift > 0
            size = nextfloat(ldexp(nextfloat(above / below), shift))
            bound[k, i] = negative ? -size : size
        end
    end
    return nothing
end

function _open_hall_tensor_sums!(diffusion::_OpenHallTensorDiffusion{D}) where {D}
    (; faces, nodes, sums) = diffusion
    bound = diffusion.cells.bound
    fill!(sums, 0.0)
    for (i, j, d, e, direction, _) in faces
        kind, sign = _open_hall_link_kind(d, e, Val(D)), direction < 0 ? -1.0 : 1.0
        value = max(0.0, sign * bound[kind, i]) + max(0.0, sign * bound[kind, j])
        _open_hall_link_halved(nodes, i, d) && (value /= 2)
        sums[i] += value
        sums[j] += value
    end
    return nothing
end

# The factor covers the rounding of the sums, which have at most 18 terms.
@inline function _open_hall_face_rate_bound(diffusion::_OpenHallTensorDiffusion, i)
    factor = diffusion.factor_bounds[_open_hall_layer(diffusion.nodes, i)]
    return diffusion.sums[i] * factor / Float64(diffusion.density[i]) * (1 + 0x1p-44)
end

function _open_hall_face_rate(diffusion::_OpenHallTensorDiffusion, i)
    rates = diffusion.rates
    if rates === nothing
        rates = diffusion.rates = _open_hall_tensor_rates(diffusion)
    end
    return rates[i]
end

function _open_hall_tensor_rates(diffusion::_OpenHallTensorDiffusion{D}) where {D}
    (; faces, nodes, cells, density, factors) = diffusion
    rates = zeros(_OpenHallQ, length(density))
    for (i, j, d, e, direction, _) in faces
        kind = _open_hall_link_kind(d, e, Val(D))
        for k in (i, j)
            strength = cells.strength[kind, k]
            _open_hall_link_open(strength, direction) || continue
            halved = _open_hall_link_halved(nodes, i, d)
            value = _exact_binary_scale(abs(strength) // cells.den[k], cells.power[k] - halved)
            rates[i] += value
            rates[j] += value
        end
    end
    return map(eachindex(rates)) do i
        rates[i] * factors[_open_hall_layer(nodes, i)] / _exact_rational(density[i])
    end
end

function _open_hall_face_heats(diffusion::_OpenHallTensorDiffusion{D}, pressure, duration) where {D}
    (; faces, nodes, density) = diffusion
    factor = _BinaryFraction(duration / (2 * diffusion.volume))
    integers = _OpenHallHeatIntegers()
    transfers = Vector{_OpenHallShortHeat}(undef, length(faces))
    for k in eachindex(faces)
        i, j, d, e, direction, _ = faces[k]
        transfers[k] = _open_hall_link_heat!(
            integers,
            factor,
            diffusion.cells,
            _open_hall_link_kind(d, e, Val(D)),
            direction,
            (i, j),
            (pressure[i], pressure[j]),
            (density[i], density[j]),
            Int(_open_hall_link_halved(nodes, i, d)),
        )
    end
    limit = diffusion.limit
    limit === nothing || _open_hall_limit_heats!(transfers, limit, diffusion, pressure, duration)
    return transfers
end

# Heat of one link: `factor` times the strengths of both cells and the difference of their
# temperatures, divided by 2^halved.
function _open_hall_link_heat!(
    integers::_OpenHallHeatIntegers,
    factor::_BinaryFraction,
    cells::_OpenHallTensorCells,
    kind::Int,
    direction::Int,
    (i, j)::NTuple{2,Int},
    p::NTuple{2,T},
    n::NTuple{2,T},
    halved::Int,
) where {T}
    mpz = Base.GMP.MPZ
    (; difference, other, capacity, product) = integers
    (; strength, den, row) = cells
    left, right = strength[kind, i], strength[kind, j]
    from_left, from_right = map(x -> _open_hall_link_open(x, direction), (left, right))
    from_left || from_right || return _NO_HEAT
    power, negative = _open_hall_temperature_jump!(integers, p, n)
    iszero(difference) && return _NO_HEAT
    from_left ? mpz.mul!(product, left, den[j]) : mpz.set_ui!(product, 0)
    from_right ? mpz.mul!(other, right, den[i]) : mpz.set_ui!(other, 0)
    power += _align_powers!(product, cells.power[i], other, cells.power[j])
    mpz.add!(product, other)
    direction < 0 && mpz.neg!(product)
    mpz.mul!(mpz.mul!(product, difference), factor.num)
    mpz.mul!(mpz.mul!(capacity, row[i], row[j]), factor.den)
    return _short_quotient!(product, capacity, power + factor.power - halved, negative)
end

# All links that leave a cell share its free flow c: each heat gets the factor c/(c + q), where q
# sums |heat|*length/volume over these links. Both are compared here for a full cell.
function _open_hall_limit_heats!(
    transfers,
    limit::_OpenHallTensorLimit,
    diffusion::_OpenHallTensorDiffusion{D,T},
    pressure,
    duration,
) where {D,T}
    mpz = Base.GMP.MPZ
    (; faces, nodes, density) = diffusion
    (; lengths, outgoing, free) = limit
    foreach(total -> mpz.set_ui!(total.integer, 0), outgoing)
    amount, divisor = BigInt(), BigInt()
    for k in eachindex(faces)
        heat = transfers[k]
        iszero(heat) && continue
        i, j, d, e, _, _ = faces[k]
        length, length_power = lengths[_open_hall_link_kind(d, e, Val(D))]
        _mul_int64!(amount, _set_uint128!(amount, heat.significand), length)
        power = heat.power + length_power + _open_hall_link_halved(nodes, i, d)
        _dyadic_add!(outgoing[heat.negative ? j : i], amount, power)
    end
    flow = _BinaryFraction(duration * limit.flow)
    for i in eachindex(outgoing)
        total = outgoing[i]
        iszero(total.integer) && continue
        # Only a cell with a temperature gives heat away.
        p, p_power = _dyadic_parts(pressure[i])
        speed, speed_power = _open_hall_free_speed(T, pressure[i], density[i], limit.mass)
        _mul_int64!(free[i], _mul_int64!(free[i], flow.num, p), speed)
        mpz.mul!(total.integer, flow.den)
        _align_powers!(free[i], flow.power + p_power + speed_power, total.integer, total.power)
        mpz.add!(total.integer, free[i])
    end
    for k in eachindex(faces)
        heat = transfers[k]
        iszero(heat) && continue
        hot = heat.negative ? faces[k][2] : faces[k][1]
        mpz.mul!(_set_uint128!(amount, heat.significand), free[hot])
        mpz.set!(divisor, outgoing[hot].integer)
        transfers[k] = _short_quotient!(amount, divisor, heat.power, heat.negative)
    end
    return nothing
end
