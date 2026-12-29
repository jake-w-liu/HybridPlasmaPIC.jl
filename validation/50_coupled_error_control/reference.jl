# The motion of markers and fields on a periodic grid with continuous time, without the simulated
# model. The speed of light and the vacuum permittivity are one.

"""
    _periodic_plasma(species, n, L, spline; relativistic)

Return the constants of the equations of motion. `spline(r)` is the share of a marker for a node at
the distance `r` in units of the cells. Without a spline each marker belongs to one node.
"""
function _periodic_plasma(species, n, L, spline; relativistic)
    D = length(n)
    nodes = [I[d] - 1 for I in vec(CartesianIndices(n)), d = 1:D]
    # The derivatives cannot see a wave that alternates from node to node, so it counts as zero.
    wave(m, d) = 2m == n[d] ? 0.0 : 2π / L[d] * (2m < n[d] ? m : m - n[d])
    k = [d <= D ? wave(nodes[m, d], d) : 0.0 for m in axes(nodes, 1), d = 1:3]
    size2 = vec(sum(abs2, k; dims = 2))
    each(f) = reduce(vcat, [fill(f(ps), length(ps.weight)) for ps in species])
    return (;
        nodes,
        k,
        n,
        L,
        spline,
        relativistic,
        spacing = L ./ n,
        inverse = [s > 0 ? 1 / s : 0.0 for s in size2],
        evolving = size2 .> 0 .|| (1:length(size2)) .== 1,
        transform = [cispi(-2 * sum(a .* b ./ n)) for a in eachrow(nodes), b in eachrow(nodes)],
        charge = reduce(vcat, [ps.q .* ps.weight for ps in species]),
        ratio = each(ps -> ps.q / ps.m),
    )
end

_inverse_transform(plasma, modes) = real.(plasma.transform' * modes) ./ prod(plasma.n)
function _cross(a, b)
    entry(i, j) = a[:, i] .* b[:, j] .- a[:, j] .* b[:, i]
    return [entry(2, 3) entry(3, 1) entry(1, 2)]
end

# A periodic node can have several images inside a spline. The widest
# shape here is cubic, with zero weight at and beyond two cell widths.
function _periodic_share(spline, r, n)
    distance = abs(r - n * round(r / n))
    value = spline(distance)
    # Even a one-cell axis needs at most two images on either side.
    for image = 1:2
        shift = image * n
        shift - distance < 2 || break
        value += spline(shift - distance) + spline(shift + distance)
    end
    return value
end

# The share of each marker that belongs to each node.
function _shares(plasma, x, owners)
    (; nodes, n) = plasma
    owners === nothing || return Float64.(mod.(owners, n[1]) .== nodes[:, 1]')
    return _spline_shares(plasma, x, n)
end

# Wrap before division so large finite positions cannot overflow or lose
# the cell index when the spacing is inexact.
_cell_coordinate(x, period, spacing) = rem(x, period) / spacing

function _spline_shares(plasma, x, n::Tuple{Integer})
    (; nodes, L, spacing, spline) = plasma
    shares = ones(size(x, 1), size(nodes, 1))
    for i in axes(shares, 1)
        cell = _cell_coordinate(x[i, 1], L[1], spacing[1])
        for j in axes(shares, 2)
            shares[i, j] *= _periodic_share(spline, cell - nodes[j, 1], n[1])
        end
    end
    return shares
end

function _spline_shares(plasma, x, n)
    (; nodes, L, spacing, spline) = plasma
    shares = Matrix{Float64}(undef, size(x, 1), size(nodes, 1))
    shares[:, 1] .= 1.0
    # Build the tensor product one axis at a time. The first block holds
    # the products from the preceding axes. Fill the other blocks before
    # overwriting that one, so each axis weight is evaluated only once.
    stride = 1
    for d in eachindex(n)
        for i in axes(shares, 1)
            cell = _cell_coordinate(x[i, d], L[d], spacing[d])
            for k = (n[d]-1):-1:0
                weight = _periodic_share(spline, cell - k, n[d])
                for j = 1:stride
                    shares[i, k*stride+j] = shares[i, j] * weight
                end
            end
        end
        stride *= n[d]
    end
    return shares
end

# The Fourier modes of the electric field after its part along k follows from the charge.
function _gauss_modes(plasma, E, shares)
    (; transform, k, inverse) = plasma
    modes = transform * E
    density = transform * (shares' * plasma.charge) ./ prod(plasma.spacing)
    return modes .- k .* inverse .* (sum(k .* modes; dims = 2) .+ im .* density)
end

"The rates of change of the positions, the velocities and both fields."
function _rates(plasma, (x, v, E, B), owners)
    (; transform, k, inverse) = plasma
    shares = _shares(plasma, x, owners)
    modes = _gauss_modes(plasma, E, shares)
    e, b = shares * _inverse_transform(plasma, modes), shares * B
    force = e .+ _cross(v, b)
    if plasma.relativistic
        force .-= v .* sum(v .* e; dims = 2)
        force .*= sqrt.(1 .- sum(abs2, v; dims = 2))
    end
    # Charge conservation decides the current along k, which the law of Gauss already contains.
    current = transform * (shares' * (plasma.charge .* v)) ./ prod(plasma.spacing)
    current .-= k .* inverse .* sum(k .* current; dims = 2)
    current .*= plasma.evolving
    return (
        v[:, axes(x, 2)],
        plasma.ratio .* force,
        _inverse_transform(plasma, im .* _cross(k, transform * B) .- current),
        _inverse_transform(plasma, -im .* _cross(k, modes)),
    )
end

function _runge_kutta(plasma, y, h, owners)
    a = _rates(plasma, y, owners)
    b = _rates(plasma, y .+ h / 2 .* a, owners)
    c = _rates(plasma, y .+ h / 2 .* b, owners)
    d = _rates(plasma, y .+ h .* c, owners)
    return y .+ h / 6 .* (a .+ 2 .* b .+ 2 .* c .+ d)
end

# A flight ending exactly on a cut transfers the charge then, even on the
# final output step. On the other side of the same cut the velocity now
# points into the new cell, so a second transfer would be spurious.
function _node_shift(plasma, y, i, owner)
    offset = y[1][i, 1] / plasma.spacing[1] - owner
    vx = y[2][i, 1]
    (offset > 1 / 2 || (offset == 1 / 2 && vx > 0)) && return 1
    (offset < -1 / 2 || (offset == -1 / 2 && vx < 0)) && return -1
    return 0
end

_outside(plasma, y, owners) = any(i -> _node_shift(plasma, y, i, owners[i]) != 0, eachindex(owners))

# A trajectory can leave its node and return before the end of the step.
# Split the search at the extrema of the cubic Hermite interpolants. The
# cubic only suggests probe times. Use fresh RK4 solutions to test ownership.
function _crossing_bracket(plasma, y, endpoint, owners, h)
    probes = Float64[]
    for i in eachindex(owners)
        delta = endpoint[1][i, 1] - y[1][i, 1]
        u, v = h * y[2][i, 1], h * endpoint[2][i, 1]
        # In fractional time s the interpolated displacement is u*s + b*s² + a*s³.
        a, b = u + v - 2delta, 3delta - 2u - v
        if iszero(a)
            iszero(b) && continue
            s = -u / (2b)
            0 < s < 1 && push!(probes, s * h)
        else
            discriminant = b^2 - 3a * u
            discriminant > 0 || continue
            # Use the product of the roots for the one susceptible to cancellation.
            q = -b - copysign(sqrt(discriminant), b)
            for s in (q / (3a), u / q)
                0 < s < 1 && push!(probes, s * h)
            end
        end
    end
    low = 0.0
    for high in sort!(probes)
        low < high < h || continue
        trial = _runge_kutta(plasma, y, high, owners)
        _outside(plasma, trial, owners) && return (low, high)
        low = high
    end
    return _outside(plasma, endpoint, owners) ? (low, h) : nothing
end

# Every marker keeps its node until the first detected change of ownership.
function _cross_nodes!(owners, plasma, y, h)
    iszero(h) && return y
    while true
        # Also handles a leftward flight starting on an upward tie. Keep
        # the incoming owner on a stationary tie and throughout bisection.
        for i in eachindex(owners)
            owners[i] += _node_shift(plasma, y, i, owners[i])
        end
        iszero(h) && return y
        next = _runge_kutta(plasma, y, h, owners)
        bracket = _crossing_bracket(plasma, y, next, owners, h)
        bracket === nothing && return next
        low, high = bracket
        for _ = 1:52
            middle = (low + high) / 2
            crossed = _outside(plasma, _runge_kutta(plasma, y, middle, owners), owners)
            low, high = crossed ? (low, middle) : (middle, high)
        end
        y = _runge_kutta(plasma, y, high, owners)
        h -= high
    end
end

"""
    _continuous_motion(plasma, start, duration, steps)

Advance the positions, the velocities, E and B from `start` with the method of Runge and Kutta of
the fourth order. The positions of the result are not wrapped into the box.
"""
function _continuous_motion(plasma, start, duration, steps)
    y, h = start, duration / steps
    owners = if plasma.spline === nothing
        round.(Int, start[1][:, 1] ./ plasma.spacing[1], RoundNearestTiesUp)
    else
        nothing
    end
    for _ = 1:steps
        y = if owners === nothing
            _runge_kutta(plasma, y, h, nothing)
        else
            _cross_nodes!(owners, plasma, y, h)
        end
    end
    x, v, E, B = y
    return x, v, _inverse_transform(plasma, _gauss_modes(plasma, E, _shares(plasma, x, owners))), B
end
