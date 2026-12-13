_pyee_pec(::NonuniformYeeGrid) = true
_pyee_charge_shape(g::NonuniformYeeGrid) = (g.n[1] + 1,)
_pyee_period(g::NonuniformYeeGrid) = map(_exact_rational, g.L)
_pyee_orbit_initial_phase(::Nothing, ::NonuniformYeeGrid) = nothing

function _pyee_stepper_geometry(g::NonuniformYeeGrid{T}, shape) where {T}
    _implicit_em_mode(T)
    shape isa YeeTriangularCloud ||
        throw(ArgumentError("nonuniform implicit PEC requires one triangular cloud"))
    n, Q = g.n[1], _exact_rational
    length(g._nodes) == length(g._x) == length(g._dual) == n + 1 &&
        length(g._width) == n &&
        iszero(first(g._nodes)) &&
        last(g._nodes) == g.L[1] || throw(ArgumentError("nonuniform Yee geometry layout differs"))
    for i = 1:(n+1)
        node = g._nodes[i]
        isfinite(node) && Q(node) == g._x[i] || throw(
            ArgumentError("nonuniform Yee exact node differs from the represented coordinate"),
        )
        left = i == 1 ? zero(_PyeeRational) : g._width[i-1]
        right = i > n ? zero(_PyeeRational) : g._width[i]
        if i <= n
            right > 0 && right == g._x[i+1] - g._x[i] ||
                throw(ArgumentError("nonuniform Yee cell width differs from its vertices"))
        end
        g._dual[i] == (left + right) / 2 ||
            throw(ArgumentError("nonuniform Yee dual width differs from its incident cells"))
    end
    return nothing
end

_pyee_tile_count(::Nothing) = 1
_pyee_tile_count(tiles::Vector{_PyeeNonuniformTile}) = length(tiles)

_pyee_node_word(x::Float32) = reinterpret(UInt32, x)
_pyee_node_word(x::Float64) = reinterpret(UInt64, x)

function _pyee_nonuniform_configuration(g::NonuniformYeeGrid, tiles)
    buffer = IOBuffer()
    for x in g._nodes
        write(buffer, Base.htol(_pyee_node_word(x)))
    end
    return (
        geometry = :nonuniform_closed_pec_metric_v1,
        path = :event_free_nonuniform_cloud_midpoint_v1,
        nodes_bits = String(take!(buffer)),
        orbit_tiles = tiles,
    )
end

_pyee_nonuniform_work(::YeeGrid, tiles) = nothing
function _pyee_nonuniform_work(g::NonuniformYeeGrid, tiles::Int)
    n = g.n[1]
    return _PyeeNonuniformTile[
        _PyeeNonuniformTile(
            zeros(_PyeeRational, n + 1),
            ntuple(c -> zeros(_PyeeRational, _yee_shape(g, true, c)), 3),
            zeros(_PyeeRational, n + 1),
        ) for _ = 1:tiles
    ]
end

_pyee_nonuniform_arrays(::YeeGrid, work) = ()
_pyee_nonuniform_tile_arrays(tile) = (tile.charge, tile.current..., tile.rounding)

function _pyee_nonuniform_arrays(g::NonuniformYeeGrid, work)
    work === nothing && throw(ArgumentError("nonuniform Yee requires private orbit tiles"))
    return (
        g._nodes,
        g._x,
        g._width,
        g._dual,
        Iterators.flatten(map(_pyee_nonuniform_tile_arrays, work))...,
    )
end

function _pyee_nonuniform_storage(::YeeGrid, work)
    work === nothing || throw(ArgumentError("uniform Yee has unexpected nonuniform orbit tiles"))
    return nothing
end

function _pyee_nonuniform_storage(g::NonuniformYeeGrid, work)
    work isa Vector{_PyeeNonuniformTile} && !isempty(work) ||
        throw(ArgumentError("nonuniform Yee requires at least one private orbit tile"))
    for tile in work
        length(tile.charge) == length(tile.rounding) == g.n[1] + 1 &&
            all(c -> size(tile.current[c]) == _yee_shape(g, true, c), 1:3) ||
            throw(DimensionMismatch("nonuniform Yee orbit tile has the wrong grid layout"))
    end
    return nothing
end

# Tile indices own reductions independently of Julia task migration.
function _pyee_nonuniform_tiles(f, work, particles)
    active = min(length(work), particles)
    active == 0 && return active
    if active == 1
        f(first(work), 1:particles)
        return active
    end
    base, remainder = divrem(particles, active)
    Threads.@threads :dynamic for i = 1:active
        before = (i - 1) * base + min(i - 1, remainder)
        finish = i * base + min(i, remainder)
        f(work[i], (before+1):finish)
    end
    return active
end

function _pyee_nonuniform_particles(f, species, range)
    before, finish = first(range), last(range)
    offset = 0
    for ps in species
        count = nparticles(ps)
        rows = max(1, before - offset):min(count, finish - offset)
        for p in rows
            f(ps, p, offset + p)
        end
        offset += count
    end
    return nothing
end

function _pyee_nonuniform_span(g, x, y, a)
    first_edge = clamp(searchsortedlast(g._x, min(x, y) - a), 1, g.n[1])
    last_edge = clamp(searchsortedlast(g._x, max(x, y) + a), 1, g.n[1])
    return first_edge:last_edge
end

function _pyee_nonuniform_charge!(out, species, st)
    g, Q = st.g, _exact_rational
    a = Q(st.shape.half_width)
    fill!(out, zero(_PyeeRational))
    total = foldl((n, ps) -> Base.checked_add(n, nparticles(ps)), species; init = 0)
    count = _pyee_nonuniform_tiles(st.work.nonuniform, total) do tile, range
        charge = fill!(tile.charge, zero(_PyeeRational))
        _pyee_nonuniform_particles(species, range) do ps, p, _
            weight = Q(ps.q) * Q(ps.weight[p])
            iszero(weight) && return nothing
            x = Q(ps.x[1][p])
            edges = _pyee_nonuniform_span(g, x, x, a)
            left = one(_PyeeRational)
            for i in edges
                right = first(_yee_cloud_edge(x, g._x[i], g._width[i], a))
                charge[i] += weight * (left - right)
                left = right
            end
            charge[last(edges)+1] += weight * left
            return nothing
        end
    end
    for i = 1:count, node in eachindex(out)
        out[node] += st.work.nonuniform[i].charge[node]
    end
    return out
end

@inline function _pyee_nonuniform_coefficients(x, y, lower, width, a)
    A0, g0 = _yee_cloud_edge(x, lower, width, a)
    x == y && return A0, g0
    A1 = first(_yee_cloud_edge(y, lower, width, a))
    average =
        (
            _yee_cloud_integrated_edge(y, lower, width, a) -
            _yee_cloud_integrated_edge(x, lower, width, a)
        ) / (y - x)
    return average, (A1 - A0) / (y - x)
end

@inline function _pyee_nonuniform_tangential!(w, current, g, marker, i, A, charge, velocity)
    1 < i <= g.n[1] || return nothing
    for c = 2:3
        current[c][i] += charge * velocity[c] * A / g._dual[i]
        w.Ep[c][marker] += A * w.mean_E[c][i]
    end
    return nothing
end

function _pyee_couple_nonuniform!(st, g)
    w, Q = st.work, _exact_rational
    a = Q(st.shape.half_width)
    z = zero(_PyeeRational)
    foreach(row -> fill!(row, z), (w.exact_current..., w.Ep..., w.Bp..., w.kinematic_bound))
    count = _pyee_nonuniform_tiles(w.nonuniform, length(w.Ep[1])) do tile, range
        foreach(row -> fill!(row, z), (tile.current..., tile.rounding))
        _pyee_nonuniform_particles(w.old_species, range) do ps, p, marker
            x, y = Q(ps.x[1][p]), w.lift[1][marker]
            charge = Q(ps.q) * Q(ps.weight[p])
            velocity = ntuple(c -> w.average_velocity[c][marker], Val(3))
            defect = abs(charge * w.path_error[1][marker])
            edges = _pyee_nonuniform_span(g, x, y, a)
            left = one(_PyeeRational)
            for i in edges
                width = g._width[i]
                right, coefficient = _pyee_nonuniform_coefficients(x, y, g._x[i], width, a)
                tile.current[1][i] += charge * velocity[1] * coefficient
                gather = width * coefficient
                w.Ep[1][marker] += gather * w.mean_E[1][i]
                w.Bp[2][marker] += gather * w.mean_B[2][i]
                w.Bp[3][marker] += gather * w.mean_B[3][i]
                bound = defect * coefficient
                tile.rounding[i] += bound
                tile.rounding[i+1] += bound
                _pyee_nonuniform_tangential!(
                    w,
                    tile.current,
                    g,
                    marker,
                    i,
                    left - right,
                    charge,
                    velocity,
                )
                left = right
            end
            _pyee_nonuniform_tangential!(
                w,
                tile.current,
                g,
                marker,
                last(edges) + 1,
                left,
                charge,
                velocity,
            )
            return nothing
        end
    end
    for i = 1:count
        tile = w.nonuniform[i]
        for c = 1:3, node in eachindex(w.exact_current[c])
            w.exact_current[c][node] += tile.current[c][node]
        end
        for node in eachindex(w.kinematic_bound)
            w.kinematic_bound[node] += tile.rounding[node]
        end
    end
    return nothing
end

function _pyee_ex_mean(g::NonuniformYeeGrid, row)
    Q = _exact_rational
    return sum(i -> Q(row[i]) * g._width[i], eachindex(row)) / Q(g.L[1])
end

function _pyee_charge_scale(g::NonuniformYeeGrid, fields, species, charge)
    Q = _exact_rational
    magnitude =
        sum((abs(Q(ps.q) * Q(w)) for ps in species for w in ps.weight); init = zero(_PyeeRational))
    incidence = maximum(i -> abs(_pyee_pec_incidence(fields.E[1], i)), 2:g.n[1])
    return max(one(_PyeeRational), magnitude, maximum(abs, charge), incidence)
end

struct _PyeeNonuniformBackground
    density::_PyeeRational
    total_charge::_PyeeRational
end

_pyee_background(::NonuniformYeeGrid, ::Nothing) = nothing
function _pyee_background(
    g::NonuniformYeeGrid,
    density::Union{Integer,Rational,Float16,Float32,Float64,BigFloat},
)
    isfinite(density) || throw(ArgumentError("nonuniform Yee background density must be finite"))
    _particle_stored_zero(density) && return nothing
    value = deepcopy(_exact_rational(density))
    return _PyeeNonuniformBackground(value, value * _exact_rational(g.L[1]))
end

function _pyee_background(g::NonuniformYeeGrid{T}, density::Vector{T}) where {T}
    Base.require_one_based_indexing(density)
    size(density) == _pyee_charge_shape(g) && all(isfinite, density) ||
        throw(ArgumentError("nonuniform Yee fixed density must match the finite nodal array"))
    all(_particle_stored_zero, density) && return nothing
    packed = IOBuffer()
    U, Q = _pyee_background_word(T), _exact_rational
    for value in density
        write(packed, Base.htol(reinterpret(U, value)))
    end
    total = sum(i -> Q(density[i]) * g._dual[i], eachindex(density))
    return _PyeeNodalBackground{T}(String(take!(packed)), total)
end

_pyee_background_total(background::_PyeeNonuniformBackground) = background.total_charge
_pyee_background_configuration(background::_PyeeNonuniformBackground) = (
    background = :fixed_uniform_dual_density_v1,
    background_numerator = string(numerator(background.density)),
    background_denominator = string(denominator(background.density)),
)
function _pyee_add_background!(out, background::_PyeeNonuniformBackground, g::NonuniformYeeGrid)
    for i in eachindex(out)
        out[i] += background.density * g._dual[i]
    end
    return nothing
end

function _pyee_add_background!(out, background::_PyeeNodalBackground, g::NonuniformYeeGrid)
    Q = _exact_rational
    for i in eachindex(out)
        density = _pyee_nodal_background_value(background, i)
        out[i] += Q(density) * g._dual[i]
    end
    return nothing
end
