# ToroidalGrid uses (r,θ,φ) with e_r × e_θ = -e_φ. Fluxes below point in
# the positive *physical* normal direction. Vertices are at the lower
# angular half nodes and on radial faces. The first radial face collapses.
const _TGTriplet{T} = NTuple{3,Array{T,3}}
const _TGVector{T} = NTuple{3,T}

_tg_dot(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
_tg_cross(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
_tg_next(j, n) = j == n ? 1 : j + 1
_tg_prev(j, n) = j == 1 ? n : j - 1
_tg_zero(::Type{T}) where {T} = (zero(T), zero(T), zero(T))

function _tg_validate_grid(g::ToroidalGrid{T}) where {T}
    T in (Float32, Float64) || throw(ArgumentError("toroidal fluxes need Float32 or Float64"))
    _mixed_mode(T)
    n, m, l = gridsize(g)
    min(n, m, l) >= 3 &&
        isfinite(g.R0) &&
        g.R0 > n * g.dr > zero(T) &&
        g.dθ == T(2) * T(π) / m &&
        g.dφ == T(2) * T(π) / l &&
        all(i -> g.r[i] == (i - T(0.5)) * g.dr, eachindex(g.r)) &&
        all(j -> g.θ[j] == (j - 1) * g.dθ, eachindex(g.θ)) &&
        all(k -> g.φ[k] == (k - 1) * g.dφ, eachindex(g.φ)) &&
        first(g.r) > 0 &&
        last(g.r) < n * g.dr &&
        last(g.θ) < T(2) * T(π) &&
        last(g.φ) < T(2) * T(π) &&
        all(_toroidal_increasing, (g.r, g.θ, g.φ)) ||
        throw(ArgumentError("inconsistent or unresolved ToroidalGrid coordinates"))
    return nothing
end

"""
    toroidal_metrics(g::ToroidalGrid)

Cell volume, positive face areas and diagonal magnetic Hodge weights
(dual length divided by area). Each array omits the invariant φ dimension.
The radial face arrays have an extra row, with a zero at the collapsed axis.
Angular faces lie half a spacing below their cell centres.
"""
function toroidal_metrics(g::ToroidalGrid{T}) where {T}
    _tg_validate_grid(g)
    n, m, _ = gridsize(g)
    dr, dt, dp = g.dr, g.dθ, g.dφ
    volume = zeros(T, n, m)
    area = (zeros(T, n + 1, m), similar(volume), similar(volume))
    hodge = map(zero, area)
    for j = 1:m
        integral = 2sin(dt / 2) * cos(g.θ[j])
        lower = cos(g.θ[j] - dt / 2)
        for i = 1:n
            r, outer = g.r[i], i * dr
            # Integrate r (R0 + r cos θ) exactly over the cell.
            volume[i, j] = dr * dp * (r * g.R0 * dt + (r^2 + dr^2 / 12) * integral)
            area[1][i+1, j] = outer * dp * (g.R0 * dt + outer * integral)
            area[2][i, j] = dr * dp * (g.R0 + r * lower)
            area[3][i, j] = dr * r * dt
            hodge[1][i+1, j] = (i == n ? dr / 2 : dr) / area[1][i+1, j]
            hodge[2][i, j] = r * dt / area[2][i, j]
            hodge[3][i, j] = (g.R0 + r * cos(g.θ[j])) * dp / area[3][i, j]
        end
    end
    for a in (volume, area..., hodge...)
        rows = size(a, 1) == n ? (1:n) : (2:n+1)
        all(x -> isfinite(x) && x > 0, view(a, rows, :)) ||
            throw(ArgumentError("toroidal volume or face metric is outside its range"))
    end
    return (; volume, area, hodge)
end

function _tg_edges(g::ToroidalGrid{T}) where {T}
    n, m, l = gridsize(g)
    return (zeros(T, n, m, l), zeros(T, n + 1, m, l), zeros(T, n + 1, m, l))
end

function _tg_validate_edges(g::ToroidalGrid{T}, edges; conductor = true) where {T}
    n, m, l = gridsize(g)
    edges isa _TGTriplet{T} &&
        size(edges[1]) == (n, m, l) &&
        size(edges[2]) == size(edges[3]) == (n + 1, m, l) &&
        all(a -> all(isfinite, a), edges) ||
        throw(ArgumentError("toroidal edge layout, precision or values differ"))
    _, et, ep = edges
    all(iszero, view(et, 1, :, :)) && all(k -> all(==(ep[1, 1, k]), view(ep, 1, :, k)), 1:l) ||
        throw(ArgumentError("inconsistent collapsed toroidal axis"))
    if conductor
        all(a -> all(iszero, view(a, n + 1, :, :)), (et, ep)) ||
            throw(ArgumentError("toroidal PEC requires zero tangential wall integrals"))
    end
    return nothing
end

"""
    toroidal_curl(g::ToroidalGrid, edges)

Physical flux of curl through each face, from line integrals on edges along
increasing r, θ and φ. For `gridsize(g) == (n,m,l)` the inputs have sizes
`(n,m,l), (n+1,m,l), (n+1,m,l)`. Axis θ edges vanish and each φ edge at
the axis has one value repeated for all θ. The outputs have sizes
`(n+1,m,l), (n,m,l), (n,m,l)`. This is a circulation, without area division.
"""
function toroidal_curl(g::ToroidalGrid, edges)
    _tg_validate_grid(g)
    _tg_validate_edges(g, edges; conductor = false)
    return _tg_curl(g, edges)
end

function _tg_curl(g, edges)
    n, m, l = gridsize(g)
    er, et, ep = edges
    br, bt, bp = similar(et), similar(er), similar(er)
    for k = 1:l, j = 1:m
        kp, jp = _tg_next(k, l), _tg_next(j, m)
        for i = 1:n+1
            br[i, j, k] = (et[i, j, kp] - et[i, j, k]) - (ep[i, jp, k] - ep[i, j, k])
            i == n + 1 && continue
            bt[i, j, k] = (ep[i+1, j, k] - ep[i, j, k]) - (er[i, j, kp] - er[i, j, k])
            bp[i, j, k] = (er[i, jp, k] - er[i, j, k]) - (et[i+1, j, k] - et[i, j, k])
        end
    end
    all(a -> all(isfinite, a), (br, bt, bp)) ||
        throw(ArgumentError("toroidal curl is outside its range"))
    return br, bt, bp
end

# K converts Cartesian cell values to oriented edge integrals. Each entry
# uses the Cartesian chord of its edge and is shared by K and Kᵀ.
@inline function _tg_entry!(edges, field, d, edge, cell, coefficient, ::Val{false})
    edges[d][edge] += _tg_dot(coefficient, field[cell])
end
@inline function _tg_entry!(edges, field, d, edge, cell, coefficient, ::Val{true})
    field[cell] = field[cell] .+ coefficient .* edges[d][edge]
end

# Tangential interpolation at interior edge b uses cells b-1:b+3. PEC
# deletes the wall edge, so the base shares alone give about half of a
# smooth tangential current at the last centre. Build the radial part of
# K once for every radius and use exactly the same entries for Kᵀ.
function _tg_tangential_rows(::Type{T}, n, legacy) where {T}
    rows = zeros(T, 2, 5, n - 1)
    for b = 1:n-1
        # Split the φ dual annulus by area. Equal shares give 5/4 of
        # a constant axial current in the first ring.
        shift = one(T) / (8b)
        rows[1, 2, b] = rows[1, 3, b] = T(0.5)
        rows[2, 2, b] = T(0.5) - shift
        rows[2, 3, b] = T(0.5) + shift
    end
    legacy && return rows
    # Add -λ Pᵀ W D / 4. D takes a second difference in enclosed
    # meridional area for θ and in radius for φ. Continue linearly
    # through a zero tangential field at the wall in each coordinate.
    # See docs/TOROIDAL_GRID_HYBRID.md for the two normalizations.
    ghost = (n + T(0.25)) / (n - T(0.25))
    theta_scale = 2 / (1 + ghost * (1 - one(T) / (2n - 1)) + one(T) / (2n - 3))
    phi_scale = one(T) - one(T) / (4 * (n - 1))
    for i = 2:n
        r = i - T(0.5)
        s = (r / (n - T(0.5)))^2
        weight = s * (3 - s * (3 - s))
        for d = 1:2
            theta = d == 1
            scale = theta ? theta_scale : phi_scale
            offset = theta ? one(T) / (2i - 1) : zero(T)
            diagonal = i == n ? -2 - (theta ? ghost : one(T)) * (1 - offset) : -T(2)
            # P reconstructs the load per radial measure in r². The
            # θ stencil straddles the centre up to the last cell. The
            # φ stencil takes the two inner annuli where available.
            lo = theta && i < n ? i - 1 : max(1, i - 2)
            upper = !theta && i == 2 ? zero(T) : (r - lo) * (r + lo) / (2lo + 1)
            for b = lo:lo+1
                p = (b == lo ? 1 - upper : upper) * r / b
                f = -scale * weight * p / 4
                slot = i - b + 2
                rows[d, slot-1, b] += f * (1 + offset)
                rows[d, slot, b] += f * diagonal
                i < n && (rows[d, slot+1, b] += f * (1 - offset))
            end
        end
    end
    return rows
end

function _tg_transfer!(edges, field, g::ToroidalGrid{T}, transpose, legacy) where {T}
    n, m, l = gridsize(g)
    rows = _tg_tangential_rows(T, n, legacy)
    for k = 1:l
        km = _tg_prev(k, l)
        sp, cp = sincos(g.φ[k] - g.dφ / 2)
        tangent = (-sin(g.φ[k]), cos(g.φ[k]), zero(T))
        chord = 2sin(g.dφ / 2)
        for j = 1:m
            jm = _tg_prev(j, m)
            sl, cl = sincos(g.θ[j] - g.dθ / 2)
            st, ct = sincos(g.θ[j])
            radial = (cl * cp, cl * sp, sl) .* (g.dr / 4)
            poloidal = (-st * cp, -st * sp, ct) .* (2sin(g.dθ / 2) / 4)
            # A single φ edge is shared by the entire first ring.
            _tg_entry!(
                edges,
                field,
                3,
                CartesianIndex(1, 1, k),
                CartesianIndex(1, j, k),
                tangent .* (g.R0 * chord / m),
                transpose,
            )
            for i = 1:n
                e = CartesianIndex(i, j, k)
                for b in (km, k), a in (jm, j)
                    _tg_entry!(edges, field, 1, e, CartesianIndex(i, a, b), radial, transpose)
                end
                i == 1 && continue
                r = (i - 1) * g.dr
                theta = poloidal .* r
                phi = tangent .* ((g.R0 + r * cl) * chord / 2)
                cells = legacy ? (i-1:i) : (max(1, i - 2):min(n, i + 2))
                for p in cells
                    t = 2rows[1, p-i+3, i-1]
                    share = rows[2, p-i+3, i-1]
                    if !iszero(t)
                        for b in (km, k)
                            _tg_entry!(
                                edges,
                                field,
                                2,
                                e,
                                CartesianIndex(p, j, b),
                                theta .* t,
                                transpose,
                            )
                        end
                    end
                    iszero(share) && continue
                    for a in (jm, j)
                        _tg_entry!(
                            edges,
                            field,
                            3,
                            e,
                            CartesianIndex(p, a, k),
                            phi .* share,
                            transpose,
                        )
                    end
                end
            end
        end
    end
    return nothing
end

function _tg_integrals(g, field, legacy = false)
    edges = _tg_edges(g)
    _tg_transfer!(edges, field, g, Val(false), legacy)
    for k in eachindex(g.φ)
        edges[3][1, :, k] .= edges[3][1, 1, k]
    end
    return edges
end

# J = V⁻¹ Kᵀ curlᵀ H Φ / μ. Axis φ has only one degree of freedom.
function _tg_ampere(g::ToroidalGrid{T}, metrics, flux, mu, legacy = false) where {T}
    n, m, l = gridsize(g)
    hr, ht, hp = map((f, h) -> f .* h ./ mu, flux, metrics.hodge)
    jr, jt, jp = _tg_edges(g)
    for k = 1:l, j = 1:m
        km, jm = _tg_prev(k, l), _tg_prev(j, m)
        jp[1, 1, k] -= ht[1, j, k]
        for i = 1:n
            jr[i, j, k] = (hp[i, jm, k] - hp[i, j, k]) - (ht[i, j, km] - ht[i, j, k])
            i == 1 && continue
            jt[i, j, k] = (hr[i, j, km] - hr[i, j, k]) - (hp[i-1, j, k] - hp[i, j, k])
            jp[i, j, k] = (ht[i-1, j, k] - ht[i, j, k]) - (hr[i, jm, k] - hr[i, j, k])
        end
    end
    current = fill(_tg_zero(T), gridsize(g))
    _tg_transfer!((jr, jt, jp), current, g, Val(true), legacy)
    for k = 1:l, j = 1:m, i = 1:n
        current[i, j, k] = current[i, j, k] ./ metrics.volume[i, j]
    end
    return current
end

function _tg_magnetic(g::ToroidalGrid{T}, metrics, flux) where {T}
    n, m, l = gridsize(g)
    b = Array{_TGVector{T}}(undef, n, m, l)
    fr, ft, fp = flux
    ar, at, ap = metrics.area
    for k = 1:l, j = 1:m
        kp, jp = _tg_next(k, l), _tg_next(j, m)
        st, ct = sincos(g.θ[j])
        sp, cp = sincos(g.φ[k])
        for i = 1:n
            outer = fr[i+1, j, k] / ar[i+1, j]
            br = i == 1 ? outer : (outer + fr[i, j, k] / ar[i, j]) / 2
            bt = (ft[i, jp, k] / at[i, jp] + ft[i, j, k] / at[i, j]) / 2
            bp = (fp[i, j, kp] + fp[i, j, k]) / (2ap[i, j])
            major = ct * br - st * bt
            b[i, j, k] = (cp * major - sp * bp, sp * major + cp * bp, st * br + ct * bt)
        end
    end
    return b
end
