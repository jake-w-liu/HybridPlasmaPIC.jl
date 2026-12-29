# In step k an extra crossing contributes weight when a*k mod q lies in
# [lo,hi] modulo q. Use BigInt throughout. The exact product velocity and
# represented duration can give a period much larger than the run itself.
const _IonizingESResidenceWindow =
    @NamedTuple{a::BigInt, q::BigInt, lo::BigInt, hi::BigInt, weight::Int}
const _IonizingESFaceTimes = @NamedTuple{start::_IonizingESQ, spacing::_IonizingESQ, sign::Int}

# Corner and edge hits change a donor's cell just once. Intersect the
# two face clocks by solving d*j - c*k = d*(y-x)/h for integer j,k.
# Their spacings are h and (c/d)*h, with c,d coprime.
function _ionizing_es_shared_face!(faces, row, start, spacing)
    ratio = spacing / row.spacing
    c, d = numerator(ratio), denominator(ratio)
    delta = d * (start - row.start) / row.spacing
    isinteger(delta) || return
    index = isone(c) ? big(0) : mod(numerator(delta) * invmod(d, c), c)
    push!(faces, (row.start + index * row.spacing, c * row.spacing, -row.sign))
end

# Count hits strictly between the two step boundaries. At rate b+a/q
# the count is b plus a wrap strictly past the next integer, except at
# integer rate on a face, where both endpoints are excluded. If the
# starting phase lies on the 1/q grid, exactly one residue lands on a
# face at the end of its step and the extra window has width a-1.
function _ionizing_es_face_window!(windows, row)
    rate = inv(row.spacing)
    q = denominator(rate)
    base, a = divrem(numerator(rate), q)
    iszero(a) && return row.sign * (base - iszero(row.start))
    phase = -row.start * rate * q
    width = a - isinteger(phase)
    iszero(width) && return row.sign * base
    lo = -floor(BigInt, phase) - width
    if row.sign < 0
        # Subtract the constant and add the complementary window.
        base = -base - 1
        lo += width
        width = q - width
    end
    if 2a > q
        a = q - a
        lo = 1 - lo - width
    end
    lo = mod(lo, q)
    push!(windows, (a, q, lo, lo + width - 1, 1))
    return base
end

function _ionizing_es_residence_crossings!(windows, cells, position, frame, widths, duration, count)
    # Inclusion-exclusion within one donor only. At most seven arithmetic
    # progressions in three dimensions, regardless of the speed or run length.
    faces = _IonizingESFaceTimes[]
    for d in eachindex(cells)
        v = frame[d]
        (cells[d] == 1 || iszero(v)) && continue
        spacing = widths[d] / (duration * abs(v))
        start = mod(-sign(v) * position[d] / widths[d], 1) * spacing
        start >= count && continue
        for j in eachindex(faces)
            _ionizing_es_shared_face!(faces, faces[j], start, spacing)
        end
        push!(faces, (start, spacing, 1))
    end
    return sum(row -> _ionizing_es_face_window!(windows, row), faces; init = big(0))
end

# Sweep endpoints once per fractional speed. Equal and complementary
# displacements then share a single list of disjoint constant counts.
function _ionizing_es_residence_groups(windows)
    changes = Dict{Tuple{BigInt,BigInt},Dict{BigInt,Int}}()
    for w in windows
        group = get!(Dict{BigInt,Int}, changes, (w.a, w.q))
        group[w.lo] = get(group, w.lo, 0) + 1
        stop = w.hi >= w.q ? w.hi + 1 - w.q : w.hi + 1
        group[stop] = get(group, stop, 0) - 1
        w.hi >= w.q && (group[big(0)] = get(group, big(0), 0) + 1)
    end
    groups = Vector{_IonizingESResidenceWindow}[]
    for ((a, q), group) in changes
        # A stop at q falls beyond the last residue.
        value = 0
        intervals = _IonizingESResidenceWindow[]
        points = sort!(collect(keys(group)))
        for (i, lo) in enumerate(points)
            value += group[lo]
            hi = i == length(points) ? q - 1 : points[i+1] - 1
            value > 0 && push!(intervals, (a, q, lo, hi, value))
        end
        isempty(intervals) || push!(groups, sort!(intervals; by = w -> w.weight, rev = true))
    end
    return sort!(groups; by = g -> first(g).weight, rev = true)
end

# In coordinates x=(k,r1,...), with 0 <= k < count and lo_i <= r_i <= hi_i,
# all selected windows overlap iff y=(k,(a1*k-r1)/q1,...) is integral.
# A*x/scale = y and B*y = x. Integer row additions and the inverse column
# operations preserve the set of candidate points. Shorter rows give tighter
# bounds for long runs, e.g. subtracting two nearly equal crossing rates
# exposes only the accumulated difference. Every change strictly decreases
# an integer squared length. Correctness does not require optimal shortening.
function _ionizing_es_residence_box(windows, count, work)
    d = length(windows) + 1
    scale = foldl(lcm, (w.q for w in windows); init = big(1))
    A = zeros(BigInt, d, d)
    B = zeros(BigInt, d, d)
    lower = zeros(BigInt, d)
    upper = zeros(BigInt, d)
    A[1, 1] = scale
    B[1, 1] = 1
    upper[1] = count - 1
    for (i, w) in enumerate(windows)
        j = i + 1
        scale_i = div(scale, w.q)
        A[j, 1], A[j, j] = scale_i * w.a, -scale_i
        B[j, 1], B[j, j] = w.a, -w.q
        lower[j], upper[j] = w.lo, w.hi
    end
    widths = (upper .- lower .+ 1) .^ 2
    inner(i, j) = sum(k -> widths[k] * A[i, k] * A[j, k], 1:d)
    lengths = [inner(i, i) for i = 1:d]
    changed = true
    while changed
        work[] -= d^3
        work[] < 0 && return nothing
        changed = false
        for j in sortperm(lengths), i = 1:d
            (i == j || lengths[i] < lengths[j]) && continue
            projection = inner(i, j)
            2abs(projection) > lengths[j] || continue
            t = div(projection, lengths[j], RoundNearest)
            for k = 1:d
                A[i, k] -= t * A[j, k]
                B[k, j] += t * B[k, i]
            end
            lengths[i] = inner(i, i)
            changed = true
        end
    end
    lo = [cld(sum(k -> A[i, k] * (A[i, k] < 0 ? upper[k] : lower[k]), 1:d), scale) for i = 1:d]
    hi = [fld(sum(k -> A[i, k] * (A[i, k] < 0 ? lower[k] : upper[k]), 1:d), scale) for i = 1:d]
    return (; B, lower, upper), lo, hi
end

# Bound each coordinate of x = B*y and use that row to narrow the
# individual y intervals, keeping all feasible integer vectors.
function _ionizing_es_residence_tighten!(box, lo, hi)
    any(i -> lo[i] > hi[i], eachindex(lo)) && return false
    B = box.B
    for i in eachindex(lo)
        low = sum(j -> B[i, j] * (B[i, j] < 0 ? hi[j] : lo[j]), eachindex(lo))
        high = sum(j -> B[i, j] * (B[i, j] < 0 ? lo[j] : hi[j]), eachindex(lo))
        low <= box.upper[i] && high >= box.lower[i] || return false
        for j in eachindex(lo)
            a = B[i, j]
            iszero(a) && continue
            top = box.upper[i] - low
            bottom = box.lower[i] - high
            l, h = lo[j], hi[j]
            if a > 0
                lo[j] = max(l, h + cld(bottom, a))
                hi[j] = min(h, l + fld(top, a))
            else
                lo[j] = max(l, h + cld(top, a))
                hi[j] = min(h, l + fld(bottom, a))
            end
            lo[j] <= hi[j] || return false
        end
    end
    return true
end

_ionizing_es_residence_contains(w, k) = mod(w.a * k - w.lo, w.q) <= w.hi - w.lo

function _ionizing_es_residence_overlap(windows, count, work, witness = nothing)
    bounds = _ionizing_es_residence_box(windows, count, work)
    bounds === nothing && return nothing
    box, lower, upper = bounds
    pending = [(lower, upper)]
    while !isempty(pending)
        work[] -= length(lower)^2
        work[] < 0 && return nothing
        lo, hi = pop!(pending)
        _ionizing_es_residence_tighten!(box, lo, hi) || continue
        k = sum(j -> box.B[1, j] * fld(lo[j] + hi[j], 2), eachindex(lo))
        if 0 <= k < count && all(w -> _ionizing_es_residence_contains(w, k), windows)
            witness === nothing || (witness[] = Int(k))
            return true
        end
        # When every coordinate is fixed we have just tested the only
        # possible step. Otherwise bisect one nontrivial integral range.
        p = 0
        for j in eachindex(lo)
            lo[j] == hi[j] && continue
            if p == 0 || hi[p] - lo[p] > hi[j] - lo[j]
                p = j
            end
        end
        iszero(p) && continue
        cut = fld(lo[p] + hi[p], 2)
        l, h = copy(lo), copy(hi)
        h[p] = cut
        lo[p] = cut + 1
        push!(pending, (lo, hi), (l, h))
    end
    return false
end

# For small runs, advance to the next possible change of any window.
# This also bounds the search on highly heterogeneous donor populations
# for which testing combinations would cost more than visiting the run.
function _ionizing_es_residence_scan(windows, n, limit)
    # For an Int-sized period, a*k, both endpoints (below 2q), and
    # k plus a full period all fit Int128. Avoid BigInt allocation
    # at every change in a long sweep.
    if n >= 32 && all(w -> w.q <= typemax(Int), windows)
        compact = map(windows) do w
            (a = Int128(w.a), q = Int128(w.q), lo = Int128(w.lo), hi = Int128(w.hi))
        end
        return _ionizing_es_residence_sweep(compact, n, Int(limit))
    end
    return _ionizing_es_residence_sweep(windows, n, limit)
end

function _ionizing_es_residence_sweep(windows, n, limit)
    k = 0
    while k < n
        count = 0
        stop = n
        for w in windows
            phase = mod(w.a * k - w.lo, w.q)
            width = w.hi - w.lo + 1
            inside = phase < width
            count += inside
            count > limit && return true
            stop == k + 1 && continue
            edge = inside ? width : w.q
            stop = Int(min(stop, k + cld(edge - phase, w.a)))
        end
        k = stop
    end
    return false
end

# Positive windows suffice. If a subset exceeds the remaining budget,
# other windows in the same step cannot reduce its count. A group can
# contribute at most one of its disjoint intervals.
function _ionizing_es_residence_excess(windows, count, limit)
    limit < 0 && return true
    length(windows) <= limit && return false
    n = 1
    for w in windows
        n = Int(min(count, lcm(n, w.q)))
        n == count && break
    end
    n <= 512 && return _ionizing_es_residence_scan(windows, n, limit)
    _ionizing_es_residence_scan(windows, 32, limit) && return true
    groups = _ionizing_es_residence_groups(windows)
    ceiling = sum(group -> first(group).weight, groups; init = 0)
    ceiling <= limit && return false
    chosen = _IonizingESResidenceWindow[]
    # Switch algorithms if the work in dense products and bisections
    # outweighs a sweep. Limit matrix dimensions independently of the
    # number of donors. Neither choice changes the answer.
    work = Ref(max(n, 8192))
    # A group with only one interval is compulsory if the others
    # cannot exceed the budget alone. The two narrowest compulsory
    # intervals can rule out an overlap even in a large population.
    # If they do meet, check that step against all the other donors.
    if length(groups) > 2
        pair = _IonizingESResidenceWindow[]
        narrower(a, b) = (a.hi - a.lo + 1) * b.q < (b.hi - b.lo + 1) * a.q
        for group in groups
            length(group) == 1 || continue
            w = only(group)
            ceiling - w.weight <= limit || continue
            if length(pair) < 2
                push!(pair, w)
            elseif narrower(w, pair[2])
                pair[2] = w
            else
                continue
            end
            if length(pair) == 2 && narrower(pair[2], pair[1])
                pair[1], pair[2] = pair[2], pair[1]
            end
        end
        if length(pair) == 2
            hit = Ref(0)
            overlap = _ionizing_es_residence_overlap(pair, n, work, hit)
            overlap === false && return false
            if overlap === true
                sum(w -> _ionizing_es_residence_contains(w, hit[]), windows) > limit && return true
            end
        end
    end
    function search(start, room, remaining)
        for i = start:length(groups)
            remaining <= room && break
            group = groups[i]
            remaining -= first(group).weight
            for w in group
                remaining + w.weight <= room && break
                push!(chosen, w)
                length(chosen) >= 64 && return nothing
                if w.weight > room
                    overlap = _ionizing_es_residence_overlap(chosen, n, work)
                    overlap === false || return overlap
                else
                    branch = search(i + 1, room - w.weight, remaining)
                    branch === false || return branch
                end
                pop!(chosen)
            end
        end
        return false
    end
    result = search(1, Int(limit), ceiling)
    return result === nothing ? _ionizing_es_residence_scan(windows, n, limit) : result
end
