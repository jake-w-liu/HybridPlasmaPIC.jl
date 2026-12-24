# Currents along the line of markers that fly straight through several intervals in a row.
#
# The velocities do not change while captures divide a drift into intervals. Until a knot of its
# cloud meets a node, the charge that a marker carries past an edge is a cubic of the time. The
# coefficients of such a run enter exact sums once, and each interval then only evaluates the sums
# of every edge. An interval in which a marker passes a knot takes the formula for a single flight.
#
# For the place i*h of a node and a cloud that starts at X, u = a - |X + V*t - i*h| is the length of
# the cloud beyond the place, or zero. It is U + s*V*t with s = 1 before and s = -1 behind the
# place. All lengths and velocities along the line are integers over one denominator.
struct _YeeRunSums
    cubes::Matrix{BigInt} # of s*U^2*V, U*V^2 and s*V^3 for each place
    lines::Vector{BigInt} # of V for each cell
end
_YeeRunSums(cells::Int) =
    _YeeRunSums([BigInt() for _ = 1:3, _ = 0:cells], [BigInt() for _ = 1:cells])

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

# Add the coefficients of a run to the sums, or take them out.
@noinline function _yee_add_run!(
    sums::_YeeRunSums,
    cloud::_YeeCloudIntegers,
    charge::BigInt,
    start::BigInt,
    speed::BigInt,
    (near, cell, far)::NTuple{3,Int},
    scratch,
    remove::Bool,
)
    mpz = Base.GMP.MPZ
    term, u, speed_square, speed_cube = scratch
    products = ntuple(j -> scratch[4+j], Val(3))
    add!(total) = remove ? mpz.sub!(total, term) : mpz.add!(total, term)
    mpz.mul!(speed_square, speed, speed)
    mpz.mul!(speed_cube, speed_square, speed)
    for i = max(0, far + 1):min(cloud.cells, near)
        mpz.mul_si!(u, cloud.cell, i)
        behind = i <= cell
        behind ? mpz.sub!(u, start) : mpz.sub!(u, start, u)
        mpz.add!(u, cloud.half_width)
        mpz.mul!(products[1], u, u)
        mpz.mul!(products[1], speed)
        mpz.mul!(products[2], u, speed_square)
        mpz.set!(products[3], speed_cube)
        if behind
            mpz.neg!(products[1])
            mpz.neg!(products[3])
        end
        for j = 1:3
            mpz.mul!(term, products[j], charge)
            add!(sums.cubes[j, i+1])
        end
    end
    if 0 <= cell < cloud.cells
        mpz.mul!(term, charge, speed)
        add!(sums.lines[cell+1])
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
    sums::_YeeRunSums
    scratch::NTuple{10,BigInt}

    function _YeeStraightFlights(
        species::S,
        times::Vector{_PreparedRational},
        starting::Vector{Vector{_YeeFlightRun}},
        ending::Vector{Vector{_YeeFlightRun}},
        pieces::Vector{Vector{_YeeFlightPiece}},
        grid::YeeGrid{1,T},
        shape::YeeTriangularCloud{T},
        path::_YeeCloudPath,
    ) where {S,T}
        lengths = Iterators.flatten((ps.x[1], ps.v[1]) for ps in species)
        return new{S,T}(
            species,
            times,
            starting,
            ending,
            pieces,
            grid,
            shape,
            path,
            _YeeCloudIntegers(grid, shape, lengths),
            _yee_least_charge_power(species),
            _YeeRunSums(grid.n[1]),
            ntuple(_ -> BigInt(), Val(10)),
        )
    end
end

# Marker p of population s starts at x and flies through its first counts[s][p] intervals between
# the exact `times`.
function _YeeStraightFlights(species, counts, times, g::YeeGrid{1}, shape)
    path, intervals = _YeeCloudPath(g, shape), length(times) - 1
    prepared = _PreparedRational[_PreparedRational(time) for time in times]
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
    return _YeeStraightFlights(species, prepared, starting, ending, pieces, g, shape, path)
end

function _yee_change_runs!(flights::_YeeStraightFlights, runs, remove::Bool)
    (; cloud, scratch) = flights
    start, speed, charge = scratch[8], scratch[9], scratch[10]
    for run in runs
        ps, p = flights.species[run.population], run.slot
        _yee_cloud_integer!(start, ps.x[1][p], cloud)
        _yee_cloud_integer!(speed, ps.v[1][p], cloud)
        q, weight, power = _yee_charge_power(ps, p)
        _mul_int64!(charge, _set_int64!(charge, q), weight)
        Base.GMP.MPZ.mul_2exp!(charge, power - flights.charge_power)
        _yee_add_run!(flights.sums, cloud, charge, start, speed, run.knots, scratch, remove)
    end
    return nothing
end

# The exact currents of the present runs from one time to another, all times over one denominator.
function _yee_run_currents!(edges, flights::_YeeStraightFlights, before, after)
    (; cubes, lines) = flights.sums
    (; cells, slope, unit) = flights.cloud
    (from, to), common = _common_integers((before, after))
    d1, d2, d3 = ntuple(j -> (to^j - from^j) * common^(3 - j), Val(3))
    past = (3d1, 3d2, d3)
    charge(i) = sum(j -> past[j] * cubes[j, i+1], 1:3)
    denominator = unit * common^3
    for e = 0:(cells-1)
        total = charge(e) - charge(e + 1) + slope * d1 * lines[e+1]
        iszero(total) ||
            (edges[e+1] += _exact_binary_scale(total // denominator, flights.charge_power))
    end
    return nothing
end

# The exact current of all flights in interval k. The intervals must be taken in order.
function _yee_flight_charge!(flights::_YeeStraightFlights, k::Int)
    g = flights.grid
    k > 1 && _yee_change_runs!(flights, flights.ending[k-1], true)
    _yee_change_runs!(flights, flights.starting[k], false)
    edges = zeros(Rational{BigInt}, g.n[1] + 1)
    _yee_run_currents!(edges, flights, flights.times[k].exact, flights.times[k+1].exact)
    pieces = flights.pieces[k]
    isempty(pieces) && return edges
    selected = map(eachindex(flights.species)) do s
        filter(piece -> piece.population == s, pieces)
    end
    singles = map(flights.species, selected) do ps, list
        (; q = ps.q, weight = [ps.weight[piece.slot] for piece in list])
    end
    starts = map(list -> [piece.start for piece in list], selected)
    ends = map(list -> [piece.finish for piece in list], selected)
    _yee_charge_kernel!(edges, singles, starts, ends, g, Val(true), Val(:impulse), flights.shape)
    return edges
end
