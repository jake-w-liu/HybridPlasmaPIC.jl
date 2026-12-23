# Tensor Whitney 0, 1 and 2 forms on an all-PEC Yee grid. Coordinates
# passed to these stencils are in cell units, with the upper wall included.
_my_cell(g::YeeGrid{D}, x) where {D} = ntuple(d -> min(floor(Int, x[d]) + 1, g.n[d]), D)
# The cell of a stored place. A rounded quotient never passes a whole number, so only a whole
# quotient has to be compared with the exact place.
function _my_cell(g::YeeGrid{D,T}, x::NTuple{D,T}) where {D,T<:AbstractFloat}
    return ntuple(Val(D)) do d
        quotient = x[d] / g.dx[d]
        k = floor(Int, quotient)
        k == quotient && _exact_rational(x[d]) < k * _exact_rational(g.dx[d]) && (k -= 1)
        min(k + 1, g.n[d])
    end
end

# Grid crossings and contacts inside of a step divide by the velocity of their particle. Sums
# over many particles would grow with every new divisor, so such numbers keep 128 bits. This
# rounding keeps the order of all places and moves none that is stored or on a grid plane. The
# rounded path is therefore still connected and has every piece in one cell, which is all that
# the exact balance of charge needs.
_my_short(x::_CompositeQ) = _round_significant(x, 128)

function _my_tensor_nodes(cell::NTuple{D,Int}, nodal) where {D}
    return CartesianIndices(ntuple(d -> cell[d]:(cell[d]+Int(nodal[d])), D))
end

# The shares of the lower and the upper node of a cell along each axis.
_my_shares(x::NTuple{D,_CompositeQ}, cell) where {D} =
    map((u, k) -> (k - u, u - (k - 1)), x, cell)
_my_shares(x::NTuple{D,_BoundedDouble}, cell) where {D} =
    map((u, k) -> (_bounded(Float64(k)) - u, u - _bounded(Float64(k - 1))), x, cell)

@inline function _my_weight(shares::NTuple{D,NTuple{2,N}}, cell, node, nodal) where {D,N}
    value = one(N)
    for d = 1:D
        nodal[d] || continue
        value *= shares[d][node[d]-cell[d]+1]
    end
    return value
end

function _my_deposit!(charge, cfg, point, amount)
    iszero(amount) && return nothing
    x = map(/, point, cfg.dx)
    cell = _my_cell(cfg.g, x)
    shares, nodal = _my_shares(x, cell), map(_ -> true, cell)
    for I in _my_tensor_nodes(cell, nodal)
        charge[I] += amount * _my_weight(shares, cell, I, nodal)
    end
    return nothing
end

function _my_gather(number, fields, cell, shares::NTuple{D,NTuple{2,N}}, electric) where {D,N}
    return ntuple(Val(3)) do c
        nodal = ntuple(d -> _yee_node(electric, c, d), Val(D))
        value = zero(N)
        for I in _my_tensor_nodes(cell, nodal)
            value += number(fields[c][I]) * _my_weight(shares, cell, I, nodal)
        end
        value
    end
end

# Both fields at a stored place.
function _my_point_fields(number, g, fields, x)
    cell = _my_cell(g, x)
    shares = _my_shares(map((a, h) -> number(a) / number(h), x, g.dx), cell)
    gather(components, electric) = _my_gather(number, components, cell, shares, electric)
    return gather(fields.E, true), gather(fields.B, false)
end

# Each transverse basis is at most quadratic along a D2/3 straight piece.
# Simpson integrates it exactly. In D2 the z current is the velocity-time
# integral, while the in-plane currents use the represented displacement.
function _my_piece!(current, cfg, start, finish, ztravel, charge)
    D = length(start)
    mid = map((a, b) -> (a + b) / 2, start, finish)
    cell = _my_cell(cfg.g, mid)
    shares = map(point -> _my_shares(point, cell), (start, mid, finish))
    for c = 1:3
        travel = c <= D ? (finish[c] - start[c]) * cfg.dx[c] : ztravel
        iszero(travel) && continue
        scale = charge * travel / 6
        nodal = ntuple(d -> d != c, D)
        for I in _my_tensor_nodes(cell, nodal)
            opening, middle, closing = map(s -> _my_weight(s, cell, I, nodal), shares)
            current[c][I] += scale * (opening + 4 * middle + closing)
        end
    end
    return nothing
end

# The share of a path from `x` by `delta` at the next grid plane after `first`, or one. Strictly
# future planes exclude a piece without length at an opening grid knot in either direction.
function _my_next_crossing(first, x, delta)
    stop = one(_CompositeQ)
    for d in eachindex(first)
        iszero(delta[d]) && continue
        plane = delta[d] > 0 ? floor(Int, first[d]) + 1 : ceil(Int, first[d]) - 1
        stop = min(stop, (plane - x[d]) / delta[d])
    end
    return stop
end

# Advance all tied axes at once.
function _my_leg!(current, cfg, a, b, duration, velocity, charge, budget)
    iszero(duration) && return budget
    x, y = map(/, a, cfg.dx), map(/, b, cfg.dx)
    delta = map(-, y, x)
    zway = _my_short(duration * _exact_rational(velocity[3]))
    first = x
    elapsed = passed = zero(_CompositeQ)
    while elapsed < 1
        budget > 0 || throw(ArgumentError("material Yee cell-crossing budget exhausted"))
        budget -= 1
        stop = _my_next_crossing(first, x, delta)
        stop > elapsed || throw(ArgumentError("material Yee grid crossing did not advance"))
        last = if stop == 1
            y
        else
            map((u, du) -> iszero(du) ? u : _my_short(u + stop * du), x, delta)
        end
        share = _my_short(stop)
        _my_piece!(current, cfg, first, last, zway * (share - passed), charge)
        first, elapsed, passed = last, stop, share
    end
    return budget
end

_my_wall(g, I) = any(d -> I[d] == 1 || I[d] == g.n[d] + 1, eachindex(g.n))
_my_charge_grid(g) = fill(zero(_CompositeQ), map(n -> n + 1, g.n))

function _my_charge(cfg, species)
    Q = _exact_rational
    grid = copy(cfg.fixed)
    for ps in species, i in eachindex(ps.weight)
        point = map(a -> Q(a[i]), ps.x)
        _my_deposit!(grid, cfg, point, Q(ps.q) * Q(ps.weight[i]))
    end
    return grid
end

# The unprojected integrated current is extensive (charge times length).
# Only the Ampère update divides by cell volume and projects PEC entries.
function _my_divergence(cfg, components, I)
    total = zero(_CompositeQ)
    for d in eachindex(cfg.dx)
        outward = I[d] <= cfg.g.n[d] ? _exact_rational(components[d][I]) : zero(total)
        J = CartesianIndex(Base.setindex(Tuple(I), I[d] - 1, d))
        inward = I[d] > 1 ? _exact_rational(components[d][J]) : zero(total)
        total += (outward - inward) / cfg.dx[d]
    end
    return total
end

function _my_continuity(cfg, current, before, after, surface0, surface1)
    for I in CartesianIndices(after)
        balance = after[I] - before[I] + surface1[I] - surface0[I]
        iszero(balance + _my_divergence(cfg, current, I)) ||
            throw(ArgumentError("material Yee wall-inclusive continuity failed"))
    end
    return nothing
end

function _my_ampere(g::YeeGrid{D,T}, cfg, current) where {D,T}
    return ntuple(Val(3)) do c
        out = zeros(T, size(current[c]))
        for I in CartesianIndices(out)
            any(d -> d != c && (I[d] == 1 || I[d] == g.n[d] + 1), 1:D) && continue
            out[I] = _from_exact(T, current[c][I] / cfg.volume)
            isfinite(out[I]) || throw(ArgumentError("material Yee current overflows the grid"))
        end
        out
    end
end

# A Gauss-compatible seed on each interior x line. The free constant
# minimizes its electric energy. A caller-supplied seed is checked instead.
function _my_seed!(g::YeeGrid{D,T}, cfg, fields, charge) where {D,T}
    line = Vector{_CompositeQ}(undef, g.n[1])
    for J in CartesianIndices(map(n -> 2:n, Base.tail(g.n)))
        line[1] = zero(_CompositeQ)
        for i = 2:g.n[1]
            line[i] = line[i-1] + cfg.dx[1] * charge[i, J] / cfg.volume
        end
        mean = sum(line) / length(line)
        for i in eachindex(line)
            fields.E[1][i, J] = _from_exact(T, line[i] - mean)
        end
    end
    return fields
end

function _my_gauss(cfg, fields, charge, surface)
    residual = scale = zero(_CompositeQ)
    induced = _my_charge_grid(cfg.g)
    for I in CartesianIndices(charge)
        flux = cfg.volume * _my_divergence(cfg, fields.E, I)
        if _my_wall(cfg.g, I)
            induced[I] = flux - charge[I] - surface[I]
        else
            residual = max(residual, abs(flux - charge[I]))
            scale = max(scale, abs(flux), abs(charge[I]))
        end
    end
    for d in eachindex(cfg.dx)
        peak = maximum(abs, fields.E[d])
        scale = max(scale, _exact_rational(peak) * cfg.volume / cfg.dx[d])
    end
    return (; residual, scale, induced)
end

function _my_magnetic_error(cfg, fields)
    worst = zero(_CompositeQ)
    for I in CartesianIndices(cfg.g.n)
        total = zero(_CompositeQ)
        for d in eachindex(cfg.dx)
            J = CartesianIndex(Base.setindex(Tuple(I), I[d] + 1, d))
            b = fields.B[d]
            total += (_exact_rational(b[J]) - _exact_rational(b[I])) / cfg.dx[d]
        end
        worst = max(worst, abs(total))
    end
    return worst
end

function _my_field_energy(cfg, fields)
    e = _field_square_sum_exact(fields.E)
    b = _field_square_sum_exact(fields.B)
    return cfg.volume * (e + _exact_rational(cfg.c)^2 * b) / 2
end

function _my_current_work(current, before, after)
    result = zero(_CompositeQ)
    for c = 1:3, i in eachindex(current[c])
        iszero(current[c][i]) && continue
        result +=
            current[c][i] * (_exact_rational(before.E[c][i]) + _exact_rational(after.E[c][i])) / 2
    end
    return result
end
