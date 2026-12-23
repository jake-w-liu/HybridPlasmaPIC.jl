# Currents of markers that fly straight through several intervals which follow one another.
#
# The velocities do not change while captures divide a drift into intervals. Until a knot of its
# cloud meets a node, the charge that a marker carries past an edge is a cubic of the time, and the
# integral of its weight on a node is a quartic. The coefficients of such a run enter exact sums
# once, and each interval then only evaluates the sums of every node. An interval in which a marker
# passes a knot takes the formulas for a single flight.
#
# For the place i*h of a node and a cloud that starts at X, u = a - |X + V*t - i*h| is the length of
# the cloud beyond the place, or zero. It is U + s*V*t with s = 1 before and s = -1 behind the
# place. All lengths and velocities along the line are integers over one denominator.
struct _YeeRunSums
    cubes::Array{BigInt,3} # of U^3, s*U^2*V, U*V^2 and s*V^3 for each factor and place
    lines::Array{BigInt,3} # of 1, X - i*h and V for each factor and cell
end
_YeeRunSums(cells::Int) = _YeeRunSums(
    [BigInt() for _ = 1:4, _ = 1:3, _ = 0:cells],
    [BigInt() for _ = 1:3, _ = 1:3, _ = 0:(cells-1)],
)

# A marker between two of its knots during the intervals `first` to `last`.
struct _YeeFlightRun
    population::Int
    slot::Int
    first::Int
    last::Int
    knots::NTuple{3,Int}
end

# A marker during one interval in which it passes a knot, from its place `start` to `finish`.
struct _YeeFlightPiece
    population::Int
    slot::Int
    start::Rational{BigInt}
    finish::Rational{BigInt}
end

# A place on a straight flight, whose exact value is made only on demand.
struct _YeeFlightPoint{T}
    start::T
    speed::T
    time::_PreparedRational
    bounded::_BoundedDouble
end
function _YeeFlightPoint(start::T, speed::T, time::_PreparedRational) where {T}
    bounded = _bounded(start) + _bounded(speed) * time.bounded
    return _YeeFlightPoint{T}(start, speed, time, bounded)
end
(::_ExactNumber)(x::_YeeFlightPoint) =
    _exact_rational(x.start) + x.time.exact * _exact_rational(x.speed)

# Divide the first `count` intervals of a flight into runs and pieces. Knots are passed in order,
# so bisection finds the last time before the next one.
function _yee_divide_flight!(runs, pieces, path, (s, p), start, speed, times, count)
    point(k) = _YeeFlightPoint(start, speed, times[k+1])
    knots(k) = _yee_last_knots(path, point(k))
    final = knots(count)
    k = 0 # The time at which the present run starts.
    while k < count
        present = knots(k)
        low, high = k, count
        present == final && (low = count)
        while low < count && high - low > 1
            middle = (low + high) ÷ 2
            knots(middle) == present ? (low = middle) : (high = middle)
        end
        low > k && push!(runs, _YeeFlightRun(s, p, k + 1, low, present))
        low == count && break
        ends = map(_ExactNumber() ∘ point, (low, low + 1))
        push!(pieces[low+1], _YeeFlightPiece(s, p, ends...))
        k = low + 1
    end
    return nothing
end

# Add the coefficients of a run to the sums, or take them out. `factors` are the charge and its
# products with the two transverse velocities.
@noinline function _yee_add_run!(
    sums::_YeeRunSums,
    cloud::_YeeCloudIntegers,
    factors::NTuple{3,BigInt},
    start::BigInt,
    speed::BigInt,
    (near, cell, far)::NTuple{3,Int},
    scratch,
    remove::Bool,
)
    mpz = Base.GMP.MPZ
    term, u, square, speed_square, speed_cube = scratch
    products = ntuple(j -> scratch[5+j], Val(4))
    add!(total) = remove ? mpz.sub!(total, term) : mpz.add!(total, term)
    mpz.mul!(speed_square, speed, speed)
    mpz.mul!(speed_cube, speed_square, speed)
    for i = max(0, far + 1):min(cloud.cells, near)
        mpz.mul_si!(u, cloud.cell, i)
        behind = i <= cell
        behind ? mpz.sub!(u, start) : mpz.sub!(u, start, u)
        mpz.add!(u, cloud.half_width)
        mpz.mul!(square, u, u)
        mpz.mul!(products[1], square, u)
        mpz.mul!(products[2], square, speed)
        mpz.mul!(products[3], u, speed_square)
        mpz.set!(products[4], speed_cube)
        if behind
            mpz.neg!(products[2])
            mpz.neg!(products[4])
        end
        for f = 1:3
            iszero(factors[f]) && continue
            for j = 1:4
                mpz.mul!(term, products[j], factors[f])
                add!(sums.cubes[j, f, i+1])
            end
        end
    end
    if 0 <= cell < cloud.cells
        mpz.mul_si!(u, cloud.cell, cell)
        mpz.sub!(u, start, u)
        for f = 1:3
            iszero(factors[f]) && continue
            mpz.set!(term, factors[f])
            add!(sums.lines[1, f, cell+1])
            mpz.mul!(term, factors[f], u)
            add!(sums.lines[2, f, cell+1])
            mpz.mul!(term, factors[f], speed)
            add!(sums.lines[3, f, cell+1])
        end
    end
    return nothing
end

struct _YeeStraightFlights{S,T}
    species::S
    times::Vector{_PreparedRational} # The first one starts all flights.
    starting::Vector{Vector{_YeeFlightRun}} # by the first interval
    ending::Vector{Vector{_YeeFlightRun}} # by the last interval
    pieces::Vector{Vector{_YeeFlightPiece}} # by their interval
    grid::YeeGrid{1,T}
    shape::YeeTriangularCloud{T}
    path::_YeeCloudPath
    cloud::_YeeCloudIntegers
    charge_power::Int
    velocity_power::Int
    sums::_YeeRunSums
    scratch::NTuple{14,BigInt}
end

# Marker p of population s starts at x and flies through its first counts[s][p] intervals between
# the exact `times`.
function _YeeStraightFlights(species, counts, times, g::YeeGrid{1}, shape)
    path, intervals = _YeeCloudPath(g, shape), length(times) - 1
    prepared = map(_PreparedRational, times)
    starting, ending = ntuple(_ -> [_YeeFlightRun[] for _ = 1:intervals], 2)
    pieces, runs = [_YeeFlightPiece[] for _ = 1:intervals], _YeeFlightRun[]
    for (s, ps) in enumerate(species), p in eachindex(ps.weight)
        (iszero(ps.q) || iszero(ps.weight[p])) && continue
        place = (ps.x[1][p], ps.v[1][p])
        _yee_divide_flight!(runs, pieces, path, (s, p), place..., prepared, counts[s][p])
    end
    for run in runs
        push!(starting[run.first], run)
        push!(ending[run.last], run)
    end
    lengths = Iterators.flatten((ps.x[1], ps.v[1]) for ps in species)
    across = Iterators.flatten((ps.v[2], ps.v[3]) for ps in species)
    velocity_power = trailing_zeros(foldl(_yee_common_denominator, across; init = BigInt(1)))
    charge_power = _yee_least_charge_power(species)
    return _YeeStraightFlights(
        species,
        prepared,
        starting,
        ending,
        pieces,
        g,
        shape,
        path,
        _YeeCloudIntegers(g, shape, lengths),
        charge_power,
        velocity_power,
        _YeeRunSums(g.n[1]),
        ntuple(_ -> BigInt(), Val(14)),
    )
end

function _yee_change_runs!(flights::_YeeStraightFlights, runs, remove::Bool)
    mpz = Base.GMP.MPZ
    (; cloud, scratch) = flights
    start, speed = scratch[10], scratch[11]
    factors = ntuple(j -> scratch[11+j], Val(3))
    for run in runs
        ps, p = flights.species[run.population], run.slot
        _yee_cloud_integer!(start, ps.x[1][p], cloud)
        _yee_cloud_integer!(speed, ps.v[1][p], cloud)
        q, weight, power = _yee_charge_power(ps, p)
        _mul_int64!(factors[1], _set_int64!(factors[1], q), weight)
        mpz.mul_2exp!(factors[1], power - flights.charge_power)
        for c = 2:3
            significand, exponent = _odd_power(ps.v[c][p])
            _mul_int64!(factors[c], factors[1], significand)
            mpz.mul_2exp!(factors[c], flights.velocity_power + exponent)
        end
        _yee_add_run!(flights.sums, cloud, factors, start, speed, run.knots, scratch, remove)
    end
    return nothing
end

# The exact currents of the present runs from one time to another. The integral of a power of the
# time gives the weight of each coefficient, all times 4 over one denominator.
function _yee_run_currents!(edges, nodes, flights::_YeeStraightFlights, before, after)
    (; cubes, lines) = flights.sums
    (; cells, cell, slope, unit) = flights.cloud
    (from, to), common = _common_integers((before, after))
    d1, d2, d3, d4 = ntuple(j -> (to^j - from^j) * common^(4 - j), Val(4))
    denominator = 4 * unit * common^4
    past, across = (12d1, 12d2, 4d3), (4d1, 6d2, 4d3, d4)
    charge(i) = sum(j -> past[j] * cubes[j+1, 1, i+1], 1:3)
    power = flights.charge_power
    for e = 0:(cells-1)
        total = charge(e) - charge(e + 1) + 4 * slope * d1 * lines[3, 1, e+1]
        iszero(total) || (edges[e+1] += _exact_binary_scale(total // denominator, power))
    end
    power -= flights.velocity_power
    dx = _exact_rational(flights.grid.dx[1])
    for c = 1:2
        weight(i) = sum(j -> across[j] * cubes[j, c+1, i+1], 1:4)
        # Weight that a cell gives to its upper node. The lower one gets the rest.
        upper(e) = slope * (4d1 * lines[2, c+1, e+1] + 2d2 * lines[3, c+1, e+1])
        for i = 1:(cells-1)
            total = weight(i - 1) + weight(i + 1) - 2 * weight(i) + upper(i - 1) - upper(i)
            total += 4 * slope * cell * d1 * lines[1, c+1, i+1]
            iszero(total) ||
                (nodes[c][i+1] += _exact_binary_scale(total // denominator, power) / dx)
        end
    end
    return nothing
end

# The rounded currents of all flights in interval k. The intervals must be taken in order.
function _yee_flight_impulse!(impulse, work, flights::_YeeStraightFlights{S,T}, k::Int) where {S,T}
    g, path = flights.grid, flights.path
    n = g.n[1]
    k > 1 && _yee_change_runs!(flights, flights.ending[k-1], true)
    _yee_change_runs!(flights, flights.starting[k], false)
    edges, sums = zeros(Rational{BigInt}, n + 1), _YeeTransverseSums(n)
    before, after = flights.times[k].exact, flights.times[k+1].exact
    _yee_run_currents!(edges, sums.rest, flights, before, after)
    pieces = flights.pieces[k]
    if !isempty(pieces)
        time = (after - before) / _exact_rational(g.dx[1])
        selected = map(eachindex(flights.species)) do s
            filter(piece -> piece.population == s, pieces)
        end
        singles = map(flights.species, selected) do ps, list
            (; q = ps.q, weight = [ps.weight[piece.slot] for piece in list])
        end
        starts = map(list -> [piece.start for piece in list], selected)
        ends = map(list -> [piece.finish for piece in list], selected)
        shape = flights.shape
        _yee_charge_kernel!(edges, singles, starts, ends, g, Val(true), Val(:impulse), shape)
        for (ps, list) in zip(flights.species, selected)
            rate = _PreparedRational(_exact_rational(ps.q) * time)
            for piece in list
                ends_of_piece = (piece.start, piece.finish)
                _yee_add_transverse_flight!(sums, path, rate, ps, ps, piece.slot, ends_of_piece...)
            end
        end
    end
    _yee_charge_store_exact_candidate!(work, edges, n)
    copyto!(impulse[1], 1, work.candidate, 1, n)
    return _yee_store_transverse_impulse!(impulse, sums, T)
end
