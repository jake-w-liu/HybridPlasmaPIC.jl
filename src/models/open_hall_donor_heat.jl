# Heat of one stage of the multidimensional donor transport.
#
# Every face between two cells and every link to a bath holds one amount of heat: the exact law
# of the stored stage values, truncated to 128 bits. Both sides take the same amount, so
# conduction conserves energy exactly. Without the truncation, the exact energy of a finite bath
# would need more digits after every step. A smaller heat still satisfies the bound of its row,
# so a cell that gives all of its energy away cannot end below zero.

# significand*2^power with the leading bit of the significand set, or zero.
struct _OpenHallShortHeat
    significand::UInt128
    power::Int
    negative::Bool
end
const _NO_HEAT = _OpenHallShortHeat(UInt128(0), 0, false)
@inline Base.iszero(heat::_OpenHallShortHeat) = iszero(heat.significand)

# The leading 128 bits of num/den*2^power. This overwrites both positive integers.
function _short_quotient!(num::BigInt, den::BigInt, power::Int, negative::Bool)
    mpz = Base.GMP.MPZ
    # The shifted quotient lies between 2^127 and 2^129.
    shift = 128 - mpz.sizeinbase(num, 2) + mpz.sizeinbase(den, 2)
    shift >= 0 ? mpz.mul_2exp!(num, shift) : mpz.mul_2exp!(den, -shift)
    mpz.tdiv_q!(num, den)
    if mpz.sizeinbase(num, 2) == 129
        mpz.fdiv_q_2exp!(num, 1)
        shift -= 1
    end
    return _OpenHallShortHeat(num % UInt128, power - shift, negative)
end

function _short_heat(x::_OpenHallQ)
    iszero(x) && return _NO_HEAT
    set = Base.GMP.MPZ.set
    num = set(numerator(x))
    x < 0 && Base.GMP.MPZ.neg!(num)
    return _short_quotient!(num, set(denominator(x)), 0, x < 0)
end

function _exact_rational(heat::_OpenHallShortHeat)
    iszero(heat) && return zero(_OpenHallQ)
    shift = trailing_zeros(heat.significand)
    num, den, power = BigInt(heat.significand >> shift), BigInt(1), heat.power + shift
    Base.GMP.MPZ.mul_2exp!(power >= 0 ? num : den, abs(power))
    heat.negative && Base.GMP.MPZ.neg!(num)
    return Base.unsafe_rational(BigInt, num, den)
end

# A pair within 2^-105 of the heat. An infinite one marks a heat that the bounds do not cover.
@inline function _dd_pair(heat::_OpenHallShortHeat)
    iszero(heat) && return _ZERO_PAIR
    abs(heat.power + 127) <= 400 || return (Inf, 0.0)
    high, low = (heat.significand >> 64) % UInt64, heat.significand % UInt64
    # The first 53 bits and the next 53. The other 22 bits are dropped.
    first, second = Float64(high >> 11), Float64((high & 0x7ff) << 42 | low >> 22)
    unit = _ieee_from_bits(UInt64(heat.power + 22 + 1023) << 52)
    heat.negative && (unit = -unit)
    return _eft_fast_two_sum(first * 0x1p53 * unit, second * unit)
end

# num/den*2^power with odd integers, or zero.
struct _BinaryFraction
    num::BigInt
    den::BigInt
    power::Int
end
function _BinaryFraction(x::_OpenHallQ)
    num, den = numerator(x), denominator(x)
    iszero(num) && return _BinaryFraction(num, den, 0)
    above, below = trailing_zeros(num), trailing_zeros(den)
    return _BinaryFraction(num >> above, den >> below, above - below)
end

@inline function _set_uint128!(x::BigInt, a::UInt128)
    mpz = Base.GMP.MPZ
    # GMP takes a C long, which has 32 bits on Windows.
    Clong === Int64 || return mpz.set!(x, BigInt(a))
    mpz.set_ui!(x, (a >> 64) % UInt64)
    return mpz.add_ui!(mpz.mul_2exp!(x, 64), a % UInt64)
end

# Give two integers with their own powers of two the lower power.
@inline function _align_powers!(a::BigInt, power_a::Int, b::BigInt, power_b::Int)
    power_a > power_b && Base.GMP.MPZ.mul_2exp!(a, power_a - power_b)
    power_b > power_a && Base.GMP.MPZ.mul_2exp!(b, power_b - power_a)
    return min(power_a, power_b)
end

# The root sqrt(p/(n*mass)), rounded down to the digits of T, as an integer times a power of two.
function _open_hall_free_speed(::Type{T}, p::T, n::T, mass::T) where {T}
    operands = map(Float64, (p, n, mass))
    if _boris_accuracy_mode() &&
       all(_dd_operand, operands) &&
       _dd_operand(operands[1] / (operands[2] * operands[3]))
        return _dyadic_parts(_open_hall_root_down(T, operands...))
    end
    Q = _exact_rational
    root = _BinaryFraction(_scaled_positive_rational_root(T, Q(p) / (Q(n) * Q(mass)), RoundDown))
    return Int64(root.num), root.power
end

struct _OpenHallHeatIntegers
    difference::BigInt
    other::BigInt
    capacity::BigInt
    free::BigInt
    product::BigInt
end
_OpenHallHeatIntegers() = _OpenHallHeatIntegers(ntuple(_ -> BigInt(), 5)...)

# The difference of two temperatures p/n is ±difference*2^power over the odd parts of both n.
# Returns the power and whether the second cell is warmer.
@inline function _open_hall_temperature_jump!(integers, p::NTuple{2,T}, n::NTuple{2,T}) where {T}
    (; difference, other) = integers
    (p1, p1_power), (p2, p2_power) = map(_dyadic_parts, p)
    (n1, n1_power), (n2, n2_power) = map(_dyadic_parts, n)
    _mul_int64!(difference, _set_int64!(difference, p1), n2)
    _mul_int64!(other, _set_int64!(other, p2), n1)
    power = _align_powers!(difference, p1_power + n2_power, other, p2_power + n1_power)
    Base.GMP.MPZ.sub!(difference, other)
    negative = difference < 0
    negative && Base.GMP.MPZ.neg!(difference)
    return power - n1_power - n2_power, negative
end

# Heat q*c/(c + |q|) from the first cell to the second one. Here q is `conductance` times the
# difference of the temperatures. The free flow c of the warmer cell is `flow*p` times its free
# speed. Without `flow` the heat is q. Both factors contain the duration.
function _open_hall_face_heat!(
    integers::_OpenHallHeatIntegers,
    conductance::_BinaryFraction,
    flow::Union{Nothing,_BinaryFraction},
    mass,
    p::NTuple{2,T},
    n::NTuple{2,T},
) where {T}
    mpz = Base.GMP.MPZ
    (; difference, other, capacity, free, product) = integers
    power, negative = _open_hall_temperature_jump!(integers, p, n)
    iszero(difference) && return _NO_HEAT
    # |q| = difference*2^power/capacity.
    mpz.mul!(difference, conductance.num)
    power += conductance.power
    n1, n2 = first(_dyadic_parts(n[1])), first(_dyadic_parts(n[2]))
    _mul_int64!(capacity, _mul_int64!(capacity, conductance.den, n1), n2)
    flow === nothing && return _short_quotient!(difference, capacity, power, negative)
    # c = free/flow.den, and the heat is difference*free/(free*capacity + difference*flow.den).
    hot = negative ? 2 : 1
    pressure, pressure_power = _dyadic_parts(p[hot])
    speed, speed_power = _open_hall_free_speed(T, p[hot], n[hot], mass)
    _mul_int64!(free, _mul_int64!(free, flow.num, pressure), speed)
    free_power = flow.power + pressure_power + speed_power
    mpz.mul!(product, difference, free)
    mpz.mul!(capacity, free)
    mpz.mul!(other, difference, flow.den)
    lower = _align_powers!(capacity, free_power, other, power)
    mpz.add!(capacity, other)
    return _short_quotient!(product, capacity, power + free_power - lower, negative)
end

# --- Conduction with one conductivity -----------------------------------------------------

# The conductance and the area of a face depend only on its axis and on whether it lies in an x
# face of the box. `rates[k]` divided by the density of a cell is the fraction of its energy that
# conduction can drain in a unit of time, for k = 1 at the x faces and k = 2 in the interior.
struct _OpenHallScalarDiffusion{D,T,F,L,S}
    faces::F
    nodes::Int
    conductance::NTuple{D,NTuple{2,_OpenHallQ}}
    flow::L
    mass::S
    density::Array{T,D}
    rates::NTuple{2,_OpenHallQ}
    bounds::NTuple{2,Float64}
end

# An upper bound of an exact value.
@inline _open_hall_float_up(x::_OpenHallQ) = nextfloat(_from_exact(Float64, x))

@inline _open_hall_layer(nodes::Int, i::Int) = _open_hall_end_node(mod1(i, nodes), nodes) ? 1 : 2

function _open_hall_scalar_diffusion(st, work, graph, density::Array{T,D}) where {D,T}
    Q = _exact_rational
    op = st.op
    conductance = _open_hall_heat_law(op, work.coefficient::Real).exact
    dx, κ = map(Q, op.dx), Q(work.coefficient)
    limit = work.saturation
    # A face with the area A conducts κ*A/dx.
    flow =
        limit === nothing ? nothing :
        ntuple(d -> map(value -> value * dx[d] / κ * Q(limit.alpha), conductance[d]), Val(D))
    excess = Q(st.model.closure.γ) - 1
    # The first two cells of the first row lie in the x face and in the interior.
    rates = ntuple(Val(2)) do layer
        total = zero(_OpenHallQ)
        for (i, j, d, _) in work.faces
            layer in (i, j) && (total += conductance[d][_open_hall_layer(op.n[1], i)])
        end
        excess * total / graph.volume[layer]
    end
    mass = limit === nothing ? nothing : limit.electron_mass
    return _OpenHallScalarDiffusion(
        work.faces,
        op.n[1],
        conductance,
        flow,
        mass,
        density,
        rates,
        map(_open_hall_float_up, rates),
    )
end

function _open_hall_face_heats(diffusion::_OpenHallScalarDiffusion, pressure, duration)
    (; faces, nodes, density, mass) = diffusion
    integers = _OpenHallHeatIntegers()
    fractions(values) = map(layers -> map(x -> _BinaryFraction(duration * x), layers), values)
    conductance = fractions(diffusion.conductance)
    flow = diffusion.flow === nothing ? nothing : fractions(diffusion.flow)
    transfers = Vector{_OpenHallShortHeat}(undef, length(faces))
    for e in eachindex(faces)
        i, j, d, _ = faces[e]
        layer = _open_hall_layer(nodes, i)
        transfers[e] = _open_hall_face_heat!(
            integers,
            conductance[d][layer],
            flow === nothing ? nothing : flow[d][layer],
            mass,
            (pressure[i], pressure[j]),
            (density[i], density[j]),
        )
    end
    return transfers
end

_open_hall_face_rate(diffusion::_OpenHallScalarDiffusion, i) =
    diffusion.rates[_open_hall_layer(diffusion.nodes, i)] / _exact_rational(diffusion.density[i])
@inline function _open_hall_face_rate_bound(diffusion::_OpenHallScalarDiffusion, i)
    bound = diffusion.bounds[_open_hall_layer(diffusion.nodes, i)]
    return nextfloat(bound / Float64(diffusion.density[i]))
end

_open_hall_face_rate(::Nothing, i) = zero(_OpenHallQ)
@inline _open_hall_face_rate_bound(::Nothing, i) = 0.0

function _open_hall_multidim_diffusion(st, graph, density)
    work = _open_hall_conduction(st)
    work === nothing && return nothing
    work isa _OpenHallMultidimTensorConduction &&
        return _open_hall_tensor_diffusion(st, work, graph, density)
    return _open_hall_scalar_diffusion(st, work, graph, density)
end

# --- Exchange with a finite bath behind each x face ---------------------------------------

# Each link holds its cell, the heat per unit of time and pressure that the cell loses, and the
# part of the bath's energy that the bath loses in a unit of time. `rates` are the fractions of
# the energy of each cell that the baths can drain, with upper bounds.
function _open_hall_multidim_bath_geometry(st, graph, density)
    bath = _open_hall_electron_bath(st)
    bath === nothing && return nothing
    Q = _exact_rational
    excess = Q(st.model.closure.γ) - 1
    rates = zeros(_OpenHallQ, length(graph.volume))
    faces = ntuple(Val(2)) do side
        face = bath.faces[side]
        face === nothing && return nothing
        coefficient, capacity = Q(face.coefficient), Q(face.heat_capacity)
        links = Tuple{Int,_OpenHallQ,_OpenHallQ}[]
        for (i, face_side, signed_area) in graph.boundary_faces
            face_side == side || continue
            conductance = coefficient * abs(signed_area)
            loss = conductance / Q(density[i])
            rates[i] += loss * excess / graph.volume[i]
            push!(links, (i, loss, conductance / capacity))
        end
        (; links, reservoir_loss = sum(last, links))
    end
    bounds = map(rate -> iszero(rate) ? 0.0 : _open_hall_float_up(rate), rates)
    return (; faces, rates, bounds)
end

function _open_hall_multidim_thermal_geometry(st, graph, density)
    return (
        diffusion = _open_hall_multidim_diffusion(st, graph, density),
        bath = _open_hall_multidim_bath_geometry(st, graph, density),
    )
end

function _open_hall_check_bath_leg(bath, duration)
    bath === nothing && return nothing
    for side = 1:2
        face = bath.faces[side]
        face === nothing && continue
        drain = duration * face.reservoir_loss
        drain < 1 || throw(_OpenHallRetry(:donor_bath_bound, (side = side, drain = drain)))
    end
    return nothing
end

# Heat of every link from its bath to its cell, the receipt of both baths and their energies
# after the leg.
function _open_hall_bath_heats(bath, pressure, energy::NTuple{2,Any}, duration)
    Q, z = _exact_rational, zero(_OpenHallQ)
    exchanges = ntuple(Val(2)) do side
        face = bath.faces[side]
        face === nothing &&
            return (inward = z, outward = z, energy = nothing, heats = _OpenHallShortHeat[])
        opening = energy[side]
        heats = map(face.links) do (i, loss, reservoir_loss)
            _short_heat(duration * (reservoir_loss * opening - loss * Q(pressure[i])))
        end
        # Keep gross directions before summing. A single face can cool a
        # hot node and supply heat to a cold node in the same leg.
        inward = sum(heat -> heat.negative ? z : Q(heat), heats)
        outward = -sum(heat -> heat.negative ? Q(heat) : z, heats)
        closing = opening + outward - inward
        closing > 0 || throw(_OpenHallRetry(:bath_energy, (side = side, energy = closing)))
        return (; inward, outward, energy = closing, heats)
    end
    receipt = _OpenHallPlanarBathLedger(
        map(face -> face.inward, exchanges),
        map(face -> face.outward, exchanges),
    )
    return map(face -> face.heats, exchanges), receipt, map(face -> face.energy, exchanges)
end

function _open_hall_multidim_bath_integral(opening, a, b, c, d)
    opening === nothing && return nothing
    integrate(w, x, y, z) = (w + x + y) / 3 + z
    receipt = _OpenHallPlanarBathLedger(
        map(integrate, a.bath.inward, b.bath.inward, c.bath.inward, d.bath.inward),
        map(integrate, a.bath.outward, b.bath.outward, c.bath.outward, d.bath.outward),
    )
    _open_hall_advance_bath(opening, receipt, 1) == d.bath_energy ||
        throw(ArgumentError("open Hall mixed donor bath work does not close"))
    return receipt
end

# --- The sum in each cell -----------------------------------------------------------------

# What every cell gains in one leg. `sums` are double-doubles in units of energy, and `sizes`
# the sums of their absolute terms. `scale` turns the energy of a cell into its pressure. Only a
# cell whose new pressure these numbers leave in doubt asks for the exact sums.
mutable struct _OpenHallLegHeat{F,B}
    const diffusion::F
    const bath::B
    const transfers::Vector{_OpenHallShortHeat}
    const received::NTuple{2,Vector{_OpenHallShortHeat}}
    const duration::_OpenHallQ
    const duration_bound::Float64
    const nodes::Int
    const scale::NTuple{2,_OpenHallQ}
    const scale_pairs::NTuple{2,_DoubleFloat64}
    const sums::Vector{_DoubleFloat64}
    const sizes::Vector{Float64}
    exact::Union{Nothing,Vector{_OpenHallQ}}
end

@inline function _open_hall_book_heat!(sums, sizes, i, heat::_DoubleFloat64)
    sums[i] = _dd_add(sums[i], heat)
    sizes[i] += abs(heat[1])
    return nothing
end

# The heat of one leg by conduction and by the baths, the heat of each face, and the receipt and
# the new energies of the baths.
function _open_hall_multidim_heat(
    st,
    pressure::Array,
    graph,
    duration,
    diffusion,
    bath_energy,
    bath,
    entropy,
    divisor,
)
    diffusion === nothing && bath === nothing && return nothing, nothing, (nothing, nothing)
    count = length(pressure)
    sums, sizes = fill(_ZERO_PAIR, count), zeros(count)
    transfers = if diffusion === nothing
        _OpenHallShortHeat[]
    else
        _open_hall_face_heats(diffusion, pressure, duration)
    end
    for e in eachindex(transfers)
        iszero(transfers[e]) && continue
        face, pair = diffusion.faces[e], _dd_pair(transfers[e])
        _open_hall_book_heat!(sums, sizes, face[1], (-pair[1], -pair[2]))
        _open_hall_book_heat!(sums, sizes, face[2], pair)
    end
    received, receipt, closing =
        bath === nothing ? ((_OpenHallShortHeat[], _OpenHallShortHeat[]), nothing, nothing) :
        _open_hall_bath_heats(bath, pressure, bath_energy, duration)
    for side = 1:2, k in eachindex(received[side])
        i = bath.faces[side].links[k][1]
        _open_hall_book_heat!(sums, sizes, i, _dd_pair(received[side][k]))
    end
    excess = _exact_rational(st.model.closure.γ) - 1
    scale = (excess / graph.volume[1], excess / graph.volume[2])
    scale_pairs = map(scale) do value
        pair = _dd_pair(value)
        # An infinite scale leaves every cell that uses it unresolved.
        _dd_operand(pair[1]) ? pair : (Inf, 0.0)
    end
    heat = _OpenHallLegHeat(
        diffusion,
        bath,
        transfers,
        received,
        duration,
        _open_hall_float_up(duration),
        st.op.n[1],
        scale,
        scale_pairs,
        sums,
        sizes,
        nothing,
    )
    entropy === nothing || _open_hall_leg_entropy!(entropy, heat, pressure, bath_energy, divisor)
    return heat, diffusion === nothing ? nothing : transfers, (receipt, closing)
end

# Gain of cell i in units of the pressure, the size of its terms, and an upper bound on the
# fraction of its energy that conduction and the baths can drain. Transport alone has neither.
@inline _open_hall_donor_heat(::Nothing, i) = _ZERO_PAIR, 0.0, 0.0
@inline function _open_hall_donor_heat(heat::_OpenHallLegHeat, i)
    rate = _open_hall_face_rate_bound(heat.diffusion, i)
    heat.bath === nothing || (rate = nextfloat(rate + heat.bath.bounds[i]))
    loss = nextfloat(heat.duration_bound * rate)
    iszero(heat.sizes[i]) && return _ZERO_PAIR, 0.0, loss
    scale = heat.scale_pairs[_open_hall_layer(heat.nodes, i)]
    return _dd_mul(heat.sums[i], scale), heat.sizes[i] * scale[1], loss
end

_open_hall_donor_heat_exact(::Nothing, i) = zero(_OpenHallQ), zero(_OpenHallQ)
function _open_hall_donor_heat_exact(heat::_OpenHallLegHeat, i)
    sums = heat.exact
    if sums === nothing
        sums = heat.exact = _open_hall_exact_gains(heat)
    end
    rate = _open_hall_face_rate(heat.diffusion, i)
    heat.bath === nothing || (rate += heat.bath.rates[i])
    return heat.scale[_open_hall_layer(heat.nodes, i)] * sums[i], heat.duration * rate
end

function _open_hall_exact_gains(heat::_OpenHallLegHeat)
    sums = zeros(_OpenHallQ, length(heat.sums))
    for e in eachindex(heat.transfers)
        iszero(heat.transfers[e]) && continue
        face, amount = heat.diffusion.faces[e], _exact_rational(heat.transfers[e])
        sums[face[1]] -= amount
        sums[face[2]] += amount
    end
    for side = 1:2, k in eachindex(heat.received[side])
        sums[heat.bath.faces[side].links[k][1]] += _exact_rational(heat.received[side][k])
    end
    return sums
end

function _open_hall_leg_entropy!(entropy, heat::_OpenHallLegHeat, pressure, bath_energy, divisor)
    Q = _exact_rational
    energy = map(eachindex(pressure)) do i
        Q(pressure[i]) / heat.scale[_open_hall_layer(heat.nodes, i)]
    end
    _open_hall_interior_entropy!(entropy, energy, map(Q, heat.transfers), heat.diffusion, divisor)
    for side = 1:2, k in eachindex(heat.received[side])
        i = heat.bath.faces[side].links[k][1]
        amount = Q(heat.received[side][k])
        _open_hall_bath_entropy!(entropy, side, i, bath_energy[side], energy[i], amount, divisor)
    end
    return nothing
end

# --- Receipts -----------------------------------------------------------------------------

# Heat of the four legs of one half step.
struct _OpenHallStepHeat
    legs::NTuple{4,Vector{_OpenHallShortHeat}}
    _OpenHallStepHeat(legs::NTuple{4,Vector{_OpenHallShortHeat}}) = new(legs)
end
_open_hall_conduction_add(
    ::Union{Nothing,_OpenHallStepHeat},
    ::Union{Nothing,_OpenHallStepHeat},
) = throw(ArgumentError("open Hall half steps must share their conduction policy"))

# Sum of the heat of two half steps for each face and direction. The first three legs of a step
# count one third.
function _open_hall_conduction_add(a::_OpenHallStepHeat, b::_OpenHallStepHeat)
    count = length(a.legs[1])
    legs = (a.legs..., b.legs...)
    forward, backward = zeros(_OpenHallQ, count), zeros(_OpenHallQ, count)
    for e = 1:count
        heats = map(leg -> leg[e], legs)
        any(heat -> !iszero(heat) && !heat.negative, heats) &&
            (forward[e] = _open_hall_one_way_heat(heats, false))
        any(heat -> heat.negative, heats) && (backward[e] = _open_hall_one_way_heat(heats, true))
    end
    return _OpenHallPlanarHeatLedger(forward, backward)
end

function _open_hall_one_way_heat(heats::NTuple{8,_OpenHallShortHeat}, negative::Bool)
    thrice = _DyadicSum()
    for (k, heat) in enumerate(heats)
        (iszero(heat) || heat.negative != negative) && continue
        term = BigInt(heat.significand)
        k in (4, 8) && Base.GMP.MPZ.mul_ui!(term, 3)
        _dyadic_add!(thrice, term, heat.power)
    end
    return _exact_rational(thrice) / 3
end
