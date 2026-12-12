# Tensor Whitney 0, 1 and 2 forms on an all-PEC Yee grid. Coordinates
# passed to these stencils are in cell units, with the upper wall included.
_my_cell(g::YeeGrid{D}, x) where {D} = ntuple(d -> min(floor(Int, x[d]) + 1, g.n[d]), D)

function _my_tensor_nodes(cell::NTuple{D,Int}, nodal) where {D}
    return CartesianIndices(ntuple(d -> cell[d]:(cell[d]+Int(nodal[d])), D))
end

@inline function _my_weight(x, cell, node, nodal)
    value = one(_CompositeQ)
    for d in eachindex(cell)
        nodal[d] || continue
        value *= node[d] == cell[d] ? cell[d] - x[d] : x[d] - cell[d] + 1
    end
    return value
end

function _my_deposit!(charge, cfg, point, amount)
    iszero(amount) && return nothing
    x = map(/, point, cfg.dx)
    cell = _my_cell(cfg.g, x)
    nodal = map(_ -> true, cell)
    for I in _my_tensor_nodes(cell, nodal)
        charge[I] += amount * _my_weight(x, cell, I, nodal)
    end
    return nothing
end

function _my_gather(fields, cell, x, electric)
    return ntuple(Val(3)) do c
        nodal = ntuple(d -> _yee_node(electric, c, d), length(cell))
        value = zero(_CompositeQ)
        for I in _my_tensor_nodes(cell, nodal)
            value += _exact_rational(fields[c][I]) * _my_weight(x, cell, I, nodal)
        end
        value
    end
end

# Each transverse basis is at most quadratic along a D2/3 straight piece.
# Simpson integrates it exactly. In D2 the z current is the velocity-time
# integral, while the in-plane currents use the represented displacement.
function _my_piece!(current, cfg, start, finish, ztravel, charge)
    D = length(start)
    mid = map((a, b) -> (a + b) / 2, start, finish)
    cell = _my_cell(cfg.g, mid)
    for c = 1:3
        travel = c <= D ? (finish[c] - start[c]) * cfg.dx[c] : ztravel
        iszero(travel) && continue
        scale = charge * travel / 6
        nodal = ntuple(d -> d != c, D)
        for I in _my_tensor_nodes(cell, nodal)
            mean6 =
                _my_weight(start, cell, I, nodal) +
                4 * _my_weight(mid, cell, I, nodal) +
                _my_weight(finish, cell, I, nodal)
            current[c][I] += scale * mean6
        end
    end
    return nothing
end

# Advance all tied axes at once. Strictly future planes exclude a zero
# length piece at an opening grid knot in either direction.
function _my_leg!(current, cfg, a, b, duration, velocity, charge, budget)
    iszero(duration) && return budget
    x, y = map(/, a, cfg.dx), map(/, b, cfg.dx)
    delta = map(-, y, x)
    first = x
    elapsed = zero(_CompositeQ)
    while elapsed < 1
        budget > 0 || throw(ArgumentError("material Yee cell-crossing budget exhausted"))
        budget -= 1
        stop = one(_CompositeQ)
        for d in eachindex(first)
            iszero(delta[d]) && continue
            plane = delta[d] > 0 ? floor(Int, first[d]) + 1 : ceil(Int, first[d]) - 1
            stop = min(stop, (plane - x[d]) / delta[d])
        end
        stop > elapsed || throw(ArgumentError("material Yee grid crossing did not advance"))
        last = stop == 1 ? y : map((u, du) -> u + stop * du, x, delta)
        ztravel = duration * (stop - elapsed) * _exact_rational(velocity[3])
        _my_piece!(current, cfg, first, last, ztravel, charge)
        first, elapsed = last, stop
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
