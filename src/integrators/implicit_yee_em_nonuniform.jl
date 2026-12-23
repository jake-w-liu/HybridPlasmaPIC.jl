_pyee_pec(::NonuniformYeeGrid) = true
_pyee_charge_shape(g::NonuniformYeeGrid) = (g.n[1] + 1,)
_pyee_period(g::NonuniformYeeGrid) = map(_exact_rational, g.L)
_pyee_make_orbit_work(::NonuniformYeeGrid, particles, slots, ::Type{N}) where {N} =
    _pyee_line_orbit_work(particles, slots, N)
_pyee_orbit_initial_phase(schedule, ::NonuniformYeeGrid{T}) where {T} =
    schedule === nothing ? nothing : _PyeeOrbitPhase{T}(_PyeeRational[], nothing)

function _pyee_stepper_geometry(g::NonuniformYeeGrid, shape)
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
_pyee_tile_count(work) = length(work.tiles)

_pyee_node_word(x::Float32) = reinterpret(UInt32, x)
_pyee_node_word(x::Float64) = reinterpret(UInt64, x)

function _pyee_nonuniform_configuration(g::NonuniformYeeGrid, tiles, max_wall_contacts)
    buffer = IOBuffer()
    for x in g._nodes
        write(buffer, Base.htol(_pyee_node_word(x)))
    end
    return (
        geometry = :nonuniform_closed_pec_metric_v1,
        path = max_wall_contacts === nothing ? :event_free_nonuniform_cloud_midpoint_v1 :
               :nonuniform_unfolded_specular_midpoint_v1,
        nodes_bits = String(take!(buffer)),
        orbit_tiles = tiles,
    )
end

_pyee_nonuniform_work(::YeeGrid, shape, tiles, ::Type) = nothing
function _pyee_nonuniform_work(g::NonuniformYeeGrid, shape, tiles::Int, ::Type{N}) where {N}
    n, Q = g.n[1], _number_maker(N)
    row() = zeros(N, n + 1)
    current() = ntuple(c -> zeros(N, _yee_shape(g, true, c)), 3)
    geometry = _PyeeUnequalCavity(
        n,
        map(Q, g._x),
        map(Q, g._width),
        map(Q, g._dual),
        Q(shape.half_width),
        Q(g.L[1]),
    )
    tile() = _PyeeNonuniformTile(row(), current(), row())
    return _PyeeNonuniformWork(geometry, [tile() for _ = 1:tiles])
end

_pyee_nonuniform_arrays(::YeeGrid, work) = ()
_pyee_nonuniform_tile_arrays(tile) = (tile.charge, tile.current..., tile.rounding)
_pyee_nonuniform_private_arrays(::Nothing) = ()
_pyee_nonuniform_private_arrays(work) = (
    work.geometry.nodes,
    work.geometry.widths,
    work.geometry.duals,
    Iterators.flatten(map(_pyee_nonuniform_tile_arrays, work.tiles))...,
)

function _pyee_nonuniform_arrays(g::NonuniformYeeGrid, work)
    work === nothing && throw(ArgumentError("nonuniform Yee requires private orbit tiles"))
    return (g._nodes, g._x, g._width, g._dual, _pyee_nonuniform_private_arrays(work)...)
end

function _pyee_nonuniform_storage(::YeeGrid, work)
    work === nothing || throw(ArgumentError("uniform Yee has unexpected nonuniform orbit tiles"))
    return nothing
end

function _pyee_nonuniform_storage(g::NonuniformYeeGrid, work)
    work isa _PyeeNonuniformWork && !isempty(work.tiles) ||
        throw(ArgumentError("nonuniform Yee requires at least one private orbit tile"))
    N, geometry = eltype(work.geometry.nodes), work.geometry
    Q = _number_maker(N)
    all(
        ((stored, original),) -> isequal(stored, map(Q, original)),
        ((geometry.nodes, g._x), (geometry.widths, g._width), (geometry.duals, g._dual)),
    ) || throw(ArgumentError("nonuniform Yee private geometry differs from its grid"))
    for tile in work.tiles
        length(tile.charge) == length(tile.rounding) == g.n[1] + 1 &&
            all(c -> size(tile.current[c]) == _yee_shape(g, true, c), 1:3) ||
            throw(DimensionMismatch("nonuniform Yee orbit tile has the wrong grid layout"))
    end
    return nothing
end

# Tile indices own reductions independently of Julia task migration.
function _pyee_nonuniform_tiles(f::F, work, particles) where {F}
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

function _pyee_nonuniform_span(geometry, x, y)
    edge(place) = clamp(searchsortedlast(geometry.nodes, place), 1, geometry.cells)
    return edge(min(x, y) - geometry.width):edge(max(x, y) + geometry.width)
end

function _pyee_cavity_deposit!(out, geometry::_PyeeUnequalCavity, x, charge)
    edges = _pyee_nonuniform_span(geometry, x, x)
    left = one(x)
    for i in edges
        right = first(_yee_cloud_edge(x, geometry.nodes[i], geometry.widths[i], geometry.width))
        out[i] += charge * (left - right)
        left = right
    end
    out[last(edges)+1] += charge * left
    return nothing
end

function _pyee_nonuniform_charge!(out::Vector{N}, species, w) where {N}
    Q = _number_maker(N)
    (; geometry, tiles) = w.nonuniform::_PyeeNonuniformWork
    fill!(out, zero(N))
    total = foldl((n, ps) -> Base.checked_add(n, nparticles(ps)), species; init = 0)
    count = _pyee_nonuniform_tiles(tiles, total) do tile, range
        charge = fill!(tile.charge, zero(N))
        _pyee_nonuniform_particles(species, range) do ps, p, _
            weight = Q(ps.q) * Q(ps.weight[p])
            iszero(weight) || _pyee_cavity_deposit!(charge, geometry, Q(ps.x[1][p]), weight)
            return nothing
        end
    end
    for i = 1:count, node in eachindex(out)
        out[node] += tiles[i].charge[node]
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

@inline function _pyee_nonuniform_tangential!(w, current, geometry, marker, i, A, charge, velocity)
    1 < i <= geometry.cells || return nothing
    for c = 2:3
        current[c][i] += charge * velocity[c] * A / geometry.duals[i]
        w.Ep[c][marker] += A * w.mean_E[c][i]
    end
    return nothing
end

function _pyee_couple_nonuniform!(w)
    Q = _pyee_number(w)
    (; geometry, tiles) = w.nonuniform::_PyeeNonuniformWork
    a, z = geometry.width, Q(false)
    _pyee_clear_coupling!(w)
    count = _pyee_nonuniform_tiles(tiles, length(w.Ep[1])) do tile, range
        foreach(row -> fill!(row, z), (tile.current..., tile.rounding))
        _pyee_nonuniform_particles(w.old_species, range) do ps, p, marker
            x, y = Q(ps.x[1][p]), w.lift[1][marker]
            charge = Q(ps.q) * Q(ps.weight[p])
            velocity = ntuple(c -> w.average_velocity[c][marker], Val(3))
            defect = abs(charge * w.path_error[1][marker])
            edges = _pyee_nonuniform_span(geometry, x, y)
            left = one(x)
            for i in edges
                width = geometry.widths[i]
                right, coefficient =
                    _pyee_nonuniform_coefficients(x, y, geometry.nodes[i], width, a)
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
                    geometry,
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
                geometry,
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
        tile = tiles[i]
        for c = 1:3, node in eachindex(w.exact_current[c])
            w.exact_current[c][node] += tile.current[c][node]
        end
        for node in eachindex(w.kinematic_bound)
            w.kinematic_bound[node] += tile.rounding[node]
        end
    end
    return nothing
end

function _pyee_cavity_path!(w, geometry::_PyeeUnequalCavity, x, y, charge, parity, velocity)
    a, z = geometry.width, zero(x)
    ex = ey = ez = by = bz = z
    vx, vy, vz = velocity
    edges = _pyee_nonuniform_span(geometry, x, y)
    left = one(x)
    # Node i takes the share between the cumulative clouds of its two cells. The node after
    # the last edge takes the remainder.
    for i = first(edges):(last(edges)+1)
        right = z
        if i <= last(edges)
            width = geometry.widths[i]
            right, coefficient = _pyee_nonuniform_coefficients(x, y, geometry.nodes[i], width, a)
            w.exact_current[1][i] += charge * (parity * vx) * coefficient
            gather = width * coefficient
            ex += gather * w.mean_E[1][i]
            by += gather * w.mean_B[2][i]
            bz += gather * w.mean_B[3][i]
        end
        if 1 < i <= geometry.cells
            weight = left - right
            w.exact_current[2][i] += charge * vy * weight / geometry.duals[i]
            w.exact_current[3][i] += charge * vz * weight / geometry.duals[i]
            ey += weight * w.mean_E[2][i]
            ez += weight * w.mean_E[3][i]
        end
        left = right
    end
    return ex, ey, ez, by, bz
end

function _pyee_specular_rounding!(w, geometry::_PyeeUnequalCavity, x, y, defect)
    iszero(defect) && return nothing
    (; nodes, widths, width) = geometry
    for i in _pyee_nonuniform_span(geometry, x, y)
        bound = defect * _pyee_specular_edge(x, y, nodes[i], widths[i], width)
        w.kinematic_bound[i] += bound
        w.kinematic_bound[i+1] += bound
    end
    return nothing
end

_pyee_ex_mean(g::NonuniformYeeGrid, row, Q) =
    sum(i -> Q(row[i]) * Q(g._width[i]), eachindex(row)) / Q(g.L[1])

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
