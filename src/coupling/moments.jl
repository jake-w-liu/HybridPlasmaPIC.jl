# Moments.jl — density/momentum/current/pressure moments (from deposit.jl)

@inline function _deposit_weighted_product!(
    out::Array{T,D},
    ps::ParticleSet{D,T},
    weight::AbstractVector{T},
    left::AbstractVector{T},
    right::AbstractVector{T},
    g::FourierGrid{D,T},
    shape::ShapeFunction,
) where {D,T}
    np = nparticles(ps)
    length(weight) == np ||
        throw(DimensionMismatch("weight length $(length(weight)) must equal particle count $np"))
    length(left) == np ||
        throw(DimensionMismatch("left length $(length(left)) must equal particle count $np"))
    length(right) == np ||
        throw(DimensionMismatch("right length $(length(right)) must equal particle count $np"))
    size(out) == g.n ||
        throw(DimensionMismatch("out size $(size(out)) does not match grid size $(g.n)"))
    fill!(out, zero(T))
    n = g.n
    stamp = CartesianIndices(ntuple(_ -> width(shape), D))
    @inbounds for (p, wi) in enumerate(eachindex(weight))
        st = ntuple(d -> _stencil1d(shape, _particle_cell_position(ps, g, d, p)), D)
        val = weight[wi] * left[wi] * right[wi]
        for c in stamp
            o = Tuple(c)
            w = val
            for d = 1:D
                w *= st[d][2][o[d]]
            end
            idx = ntuple(d -> _wrapped_cell(st[d][1] + o[d] - 1, n[d]), D)
            out[idx...] += w
        end
    end
    return out
end

# Accumulate one weighted covariance component with the parallel/merge form of
# Welford's recurrence. Using W*a/(W+a) * Δx*Δy avoids raw vᵢvⱼ moments and
# their catastrophic Inf-Inf cancellation for a hot numerical offset with a
# representable thermal spread. The exponent-scaled coefficient and fallback
# product also preserve contributions whose direct intermediates would
# underflow or overflow.
@inline function _deposit_weighted_covariance!(
    out::Array{T,D},
    mean_left::Array{T,D},
    mean_right::Array{T,D},
    weight_sum::Array{T,D},
    ps::ParticleSet{D,T},
    left::AbstractVector{T},
    right::AbstractVector{T},
    g::FourierGrid{D,T},
    shape::ShapeFunction,
    same_component::Bool,
) where {D,T}
    fill!(out, zero(T))
    fill!(mean_left, zero(T))
    same_component || fill!(mean_right, zero(T))
    fill!(weight_sum, zero(T))
    n = g.n
    stamp = CartesianIndices(ntuple(_ -> width(shape), D))
    @inbounds for p in eachindex(ps.weight)
        st = ntuple(d -> _stencil1d(shape, _particle_cell_position(ps, g, d, p)), D)
        for c in stamp
            o = Tuple(c)
            cell_weight = ps.weight[p]
            for d = 1:D
                cell_weight *= st[d][2][o[d]]
            end
            iszero(cell_weight) && continue
            idx = ntuple(d -> _wrapped_cell(st[d][1] + o[d] - 1, n[d]), D)
            old_weight = weight_sum[idx...]
            if iszero(old_weight)
                mean_left[idx...] = left[p]
                same_component || (mean_right[idx...] = right[p])
                weight_sum[idx...] = cell_weight
                continue
            end
            new_weight = old_weight + cell_weight
            (isfinite(new_weight) && new_weight > zero(T)) || throw(
                ArgumentError("pressure_tensor!: deposited particle weight exceeds numeric range"),
            )
            left_delta = left[p] - mean_left[idx...]
            right_delta = same_component ? left_delta : right[p] - mean_right[idx...]
            coefficient = _finite_muldiv(old_weight, cell_weight, new_weight)
            direct_contribution = zero(T)
            use_direct = isfinite(left_delta) && isfinite(right_delta) && coefficient > zero(T)
            if use_direct
                # Attach the small coefficient to the larger deviation first:
                # this retains the exact ordinary-range recurrence while
                # reducing both underflow and overflow risk.
                if abs(left_delta) >= abs(right_delta)
                    first_term = coefficient * left_delta
                    direct_contribution = first_term * right_delta
                    use_direct &= !iszero(first_term) || iszero(left_delta)
                else
                    first_term = coefficient * right_delta
                    direct_contribution = first_term * left_delta
                    use_direct &= !iszero(first_term) || iszero(right_delta)
                end
                use_direct &= isfinite(direct_contribution)
            end
            if use_direct
                out[idx...] += direct_contribution
            else
                out[idx...] += _weighted_covariance_contribution(
                    old_weight,
                    cell_weight,
                    new_weight,
                    left[p],
                    mean_left[idx...],
                    right[p],
                    same_component ? mean_left[idx...] : mean_right[idx...],
                )
            end
            mean_left[idx...] = _convex_weighted_mean(
                mean_left[idx...],
                left[p],
                old_weight,
                cell_weight,
                new_weight,
            )
            if !same_component
                mean_right[idx...] = _convex_weighted_mean(
                    mean_right[idx...],
                    right[p],
                    old_weight,
                    cell_weight,
                    new_weight,
                )
            end
            weight_sum[idx...] = new_weight
        end
    end
    return out
end

@inline function _centered_frexp(value::T, center::T) where {T}
    delta = value - center
    if isfinite(delta)
        return frexp(delta)
    end
    # Opposite near-range values can have an infinite direct difference even
    # though a sufficiently small weight makes the covariance representable.
    scale = max(abs(value), abs(center))
    isfinite(scale) || return T(NaN), 0
    iszero(scale) && return zero(T), 0
    normalized_delta = value / scale - center / scale
    df, de = frexp(normalized_delta)
    sf, se = frexp(scale)
    mf, me = frexp(df * sf)
    return mf, de + se + me
end

@inline function _weighted_covariance_contribution(
    old_weight::T,
    cell_weight::T,
    new_weight::T,
    left::T,
    left_center::T,
    right::T,
    right_center::T,
) where {T}
    lf, le = _centered_frexp(left, left_center)
    rf, re = _centered_frexp(right, right_center)
    (iszero(lf) || iszero(rf)) && return zero(T)
    of, oe = frexp(old_weight)
    wf, we = frexp(cell_weight)
    nf, ne = frexp(new_weight)
    return ldexp((of * wf * lf * rf) / nf, oe + we + le + re - ne)
end

@inline function _pressure_floor_adjustment(
    mass::T,
    left_momentum::T,
    right_momentum::T,
    density::T,
    density_floor::T,
) where {T}
    gap = density_floor - density
    (iszero(mass) || iszero(left_momentum) || iszero(right_momentum) || iszero(gap)) &&
        return zero(T)
    mf, me = frexp(mass)
    lf, le = frexp(left_momentum)
    rf, re = frexp(right_momentum)
    gf, ge = frexp(gap)
    df, de = frexp(density)
    ff, fe = frexp(density_floor)
    value, adjustment = frexp((mf * lf * rf * gf) / (df * ff))
    return ldexp(value, me + le + re + ge - de - fe + adjustment)
end

function _pressure_requires_extended_precision(ps::ParticleSet)
    accumulation_limit = floatmax(eltype(ps.weight)) / max(nparticles(ps), 1)
    @inbounds for p in eachindex(ps.weight)
        w = ps.weight[p]
        for c = 1:3
            v = ps.v[c][p]
            moment = w * v
            (!isfinite(moment) || (iszero(moment) && !iszero(w) && !iszero(v))) && return true
        end
        for (i, j) in _PT_PAIRS
            vi = ps.v[i][p]
            vj = ps.v[j][p]
            second = w * vi * vj
            (
                !isfinite(second) ||
                (iszero(second) && !iszero(w) && !iszero(vi) && !iszero(vj)) ||
                abs(second) > accumulation_limit
            ) && return true
        end
    end
    return false
end

@inline function _pressure_extended_precision(::Type{T}) where {T<:AbstractFloat}
    exponent_span = exponent(floatmax(T)) - exponent(nextfloat(zero(T)))
    # A deposited covariance term contains up to three finite T factors. Four
    # exponent spans plus significand/headroom bits make their sums and the
    # subsequent mean correction exact for every possible particle count.
    return 4exponent_span + 4precision(T) + 128
end

@inline _pressure_extended_precision(::Type{BigFloat}) = max(precision(BigFloat), 8728)

function _deposit_pressure_extended!(P, nbuf, mom, ps, g, shape, density_floor)
    T = eltype(ps.weight)
    precision_bits = _pressure_extended_precision(T)
    setprecision(BigFloat, precision_bits) do
        weight_sum = zeros(BigFloat, g.n)
        momentum_sum = ntuple(_ -> zeros(BigFloat, g.n), 3)
        second_sum = ntuple(_ -> zeros(BigFloat, g.n), 6)
        n = g.n
        D = ndims(weight_sum)
        stamp = CartesianIndices(ntuple(_ -> width(shape), D))
        @inbounds for p in eachindex(ps.weight)
            st = ntuple(d -> _stencil1d(shape, _particle_cell_position(ps, g, d, p)), D)
            velocity = ntuple(component -> BigFloat(ps.v[component][p]), 3)
            for c in stamp
                o = Tuple(c)
                cell_weight = ps.weight[p]
                for d = 1:D
                    cell_weight *= st[d][2][o[d]]
                end
                iszero(cell_weight) && continue
                idx = ntuple(d -> _wrapped_cell(st[d][1] + o[d] - 1, n[d]), D)
                weight = BigFloat(cell_weight)
                weight_sum[idx...] += weight
                for component = 1:3
                    momentum_sum[component][idx...] += weight * velocity[component]
                end
                for (component, (i, j)) in enumerate(_PT_PAIRS)
                    second_sum[component][idx...] += weight * velocity[i] * velocity[j]
                end
            end
        end

        cell_volume = prod(BigFloat(dx) for dx in g.dx)
        mass = BigFloat(ps.m)
        floor_big = BigFloat(density_floor)
        for I in eachindex(weight_sum)
            density_big = weight_sum[I] / cell_volume
            nbuf[I] = T(density_big)
            for component = 1:3
                mom[component][I] = T(momentum_sum[component][I] / cell_volume)
            end
            denominator = max(density_big, floor_big)
            for (component, (i, j)) in enumerate(_PT_PAIRS)
                left_momentum = momentum_sum[i][I] / cell_volume
                right_momentum = momentum_sum[j][I] / cell_volume
                pressure =
                    mass * (
                        second_sum[component][I] / cell_volume -
                        left_momentum * right_momentum / denominator
                    )
                P[component][I] = T(pressure)
            end
        end
    end
    return P
end

# Every public moment operation validates all writable buffers before its first
# deposit. Collection callers also check scratch against later populations.
function _validate_moment_grids(grids, g)
    for (i, grid) in enumerate(grids)
        size(grid) == g.n || throw(
            DimensionMismatch(
                "moment buffer $i size $(size(grid)) does not match grid size $(g.n)",
            ),
        )
        for j = 1:(i-1)
            _particle_arrays_mightalias(grid, grids[j]) &&
                throw(ArgumentError("moment grid output and scratch buffers must not alias"))
        end
    end
    return nothing
end

function _validate_moment_work(work, grids, count, ::Type{T}) where {T}
    work === nothing && return nothing
    work isa AbstractVector{T} || throw(ArgumentError("moment work must be an AbstractVector{$T}"))
    length(work) == count ||
        throw(DimensionMismatch("work length $(length(work)) must equal particle count $count"))
    _check_particle_vector_axes(:work, work, count)
    for grid in grids
        _particle_arrays_mightalias(work, grid) &&
            throw(ArgumentError("moment work must not alias grid output or scratch buffers"))
    end
    return nothing
end

function _validate_moment_particle_storage(grids, ps, works)
    for grid in grids
        _mightalias_particle_storage(grid, ps) &&
            throw(ArgumentError("moment grid buffers must not alias particle storage"))
    end
    if works !== nothing
        for work in works
            work === nothing && continue
            _mightalias_particle_storage(work, ps) &&
                throw(ArgumentError("moment work must not alias particle storage"))
        end
    end
    return nothing
end

function _validate_moment_particles(ps::ParticleSet)
    count = nparticles(ps)
    for a in (ps.x..., ps.v..., ps.weight)
        length(a) == count ||
            throw(DimensionMismatch("moment particle arrays must have length $count"))
        _check_particle_vector_axes(:moment_particle, a, count)
    end
    _validate_particle_positions(ps)
    return nothing
end

function _validate_moment_storage(grids, ps::ParticleSet{D,T}, g, work) where {D,T}
    _validate_moment_grids(grids, g)
    _validate_moment_work(work, grids, nparticles(ps), T)
    _validate_moment_particle_storage(grids, ps, (work,))
    _validate_moment_particles(ps)
    return nothing
end

function _validate_moment_storage(
    grids,
    species::AbstractVector{<:ParticleSet{D,T}},
    g,
    works,
) where {D,T}
    _validate_moment_grids(grids, g)
    if works !== nothing
        works isa Union{Tuple,AbstractVector} ||
            throw(ArgumentError("moment works must be a tuple or vector"))
        works isa AbstractVector && Base.require_one_based_indexing(works)
        length(works) == length(species) || throw(
            DimensionMismatch(
                "works length $(length(works)) must equal species count $(length(species))",
            ),
        )
        for (ps, work) in zip(species, works)
            _validate_moment_work(work, grids, nparticles(ps), T)
        end
    end
    for ps in species
        _validate_moment_particle_storage(grids, ps, works)
        _validate_moment_particles(ps)
    end
    return nothing
end

# Track every volume product, including an intermediate subnormal that later
# returns to the normal range. Keep prod(g.dx) for the ordinary rounding order.
function _moment_volume(g)
    finite = true
    lost = false
    running = one(eltype(g.dx))
    for dx in g.dx
        finite &= isfinite(dx) && dx > zero(dx)
        product = running * dx
        lost |= _deposition_product_lost(running, dx, product)
        running = product
    end
    volume = prod(g.dx)
    lost |= _deposition_range_lost(volume) || iszero(volume)
    return (; volume, finite, lost)
end

function _foreach_exact_moment_contribution(visit, ps, factors, g, shape)
    return _foreach_exact_particle_contribution(
        ps,
        factors,
        g,
        shape,
        Val(:periodic),
    ) do idx, value, p
        visit(idx, value)
    end
end

function _foreach_exact_particle_contribution(
    visit,
    ps,
    factors,
    g,
    shape,
    boundary,
    marker_data = identity,
)
    Q = Rational{BigInt}
    D = length(g.n)
    stamp = CartesianIndices(ntuple(_ -> width(shape), D))
    for p = 1:nparticles(ps)
        st = ntuple(d -> _stencil1d(shape, _particle_cell_position(ps, g, d, p)), D)
        weights = map(axis -> map(_exact_rational, axis[2]), st)
        value = one(Q)
        for values in factors
            value *= _exact_rational(values[firstindex(values)+p-1])
        end
        data = marker_data(p)
        for c in stamp
            o = Tuple(c)
            weight = value
            for d = 1:D
                weight *= weights[d][o[d]]
            end
            idx = _stencil_node_index(st, g.n, o, boundary)
            visit(idx, weight, data)
        end
    end
    return nothing
end

# The mixed, sheared and annular models all deposit signed charge and three
# Cartesian momentum components with the same represented shape weights.
# `wanted(node)` can limit the work to the grid points that need exact sums.
function _deposit_exact_charged_moments!(sums, ps, g, shape, boundary, wanted = Returns(true))
    charge = _dyadic_parts(ps.q)
    _add_dyadic_deposit!(sums, ps, g, shape, boundary, wanted) do p
        weight = _dyadic_parts(ps.weight[p])
        current = ntuple(c -> _dyadic_product(charge, weight, _dyadic_parts(ps.v[c][p])), Val(3))
        return (_dyadic_product(charge, weight), current...)
    end
    return nothing
end

# Visit every grid point of every marker with its exact terms `amplitudes(p) * S_g(x_p)`.
# Built-in shapes return stored binary weights, so each term is an integer and a power
# of two. The integers are scratch values: the next point overwrites them, and the
# visitor may do so too. It also receives the number of the marker.
function _foreach_dyadic_deposit(
    visit,
    amplitudes,
    ps::ParticleSet{D,T},
    g,
    shape::Union{NGP,CIC,TSC,PCS},
    boundary,
    wanted = Returns(true),
) where {D,T<:_IEEEFloat}
    iszero(nparticles(ps)) && return nothing
    stamp = CartesianIndices(ntuple(_ -> width(shape), Val(D)))
    scratch = map(_ -> BigInt(), amplitudes(1))
    # GMP's signed long can be narrower than a stored significand.
    # The multiplier is overwritten at each product, separately from
    # the live component terms that the visitor may mutate.
    multiplier = BigInt()
    for p = 1:nparticles(ps)
        stencil = ntuple(d -> _stencil1d(shape, _particle_cell_position(ps, g, d, p)), Val(D))
        weights = map(axis -> map(_dyadic_parts, axis[2]), stencil)
        values = amplitudes(p)
        for c in stamp
            o = Tuple(c)
            factors = ntuple(d -> weights[d][o[d]], Val(D))
            any(factor -> iszero(factor[1]), factors) && continue
            node = _stencil_node_index(stencil, g.n, o, boundary)
            wanted(node) || continue
            terms = map(values, scratch) do (integer, power), term
                _mul_int64!(term, integer, factors[1][1], multiplier)
                for d = 2:D
                    _mul_int64!(term, term, factors[d][1], multiplier)
                end
                return term, power + sum(last, factors)
            end
            visit(node, terms, p)
        end
    end
    return nothing
end

# Add `Σ_p amplitudes(p)[k] * S_g(x_p)` to each exact `sums[k]`.
function _add_dyadic_deposit!(
    amplitudes,
    sums::NTuple{K,Array{Rational{BigInt},D}},
    ps::ParticleSet{D},
    g,
    shape,
    boundary,
    wanted = Returns(true),
) where {K,D}
    totals = ntuple(_ -> [_DyadicSum() for _ in first(sums)], Val(K))
    _foreach_dyadic_deposit(amplitudes, ps, g, shape, boundary, wanted) do index, terms, _
        for k = 1:K
            _dyadic_add!(totals[k][index...], terms[k]...)
        end
    end
    for k = 1:K, I in eachindex(sums[k])
        iszero(totals[k][I].integer) || (sums[k][I] += _exact_rational(totals[k][I]))
    end
    return sums
end

# Double-double sums of K moments at one grid point. Each exact sum is near
# `head + tail`. The sum of term magnitudes and the number of additions bound
# every neglected rounding by 2(count + 8)² * 2^-106 * size.
struct _MomentRow{K}
    head::NTuple{K,Float64}
    tail::NTuple{K,Float64}
    size::NTuple{K,Float64}
    count::Float64
end
function _MomentRow(::Val{K}) where {K}
    z = ntuple(_ -> 0.0, Val(K))
    return _MomentRow{K}(z, z, z, 0.0)
end

@inline function _moment_row_add(a::_MomentRow{K}, b::_MomentRow{K}) where {K}
    sums = map(_eft_two_sum, a.head, b.head)
    tail = map((x, y, sum) -> x + (sum[2] + y), a.tail, b.tail, sums)
    return _MomentRow{K}(map(first, sums), tail, map(+, a.size, b.size), a.count + b.count)
end

@inline _moment_factor_in_range(x, low, high) = iszero(x) || low <= abs(x) <= high

# Visit every grid point of every marker with one row of terms: the signed charge
# for component 0 and a signed momentum for components 1 to 3. Returns false, and
# may stop early, unless every factor and product stays clear of the range ends.
function _foreach_certified_deposit(
    visit,
    ps::ParticleSet{D,T},
    components::NTuple{K,Int},
    g,
    shape::Union{NGP,CIC,TSC,PCS},
    boundary,
) where {D,K,T<:Union{Float32,Float64}}
    _boris_accuracy_mode() || return false
    stamp = CartesianIndices(ntuple(_ -> width(shape), Val(D)))
    charge = Float64(ps.q)
    _moment_factor_in_range(charge, 0x1p-150, 0x1p150) || return false
    for p = 1:nparticles(ps)
        weight = Float64(ps.weight[p])
        factors = map(c -> iszero(c) ? 1.0 : Float64(ps.v[c][p]), components)
        _moment_factor_in_range(weight, 0x1p-150, 0x1p150) &&
            all(x -> _moment_factor_in_range(x, 0x1p-200, 0x1p150), factors) || return false
        signed = _eft_two_product(charge, weight)
        amplitudes = map(x -> _dd_mul(signed, x), factors)
        stencil = ntuple(d -> _stencil1d(shape, _particle_cell_position(ps, g, d, p)), Val(D))
        for c in stamp
            o = Tuple(c)
            weights = ntuple(d -> Float64(stencil[d][2][o[d]]), Val(D))
            any(iszero, weights) && continue
            # One binding: the closure below would box a reassigned one, and every
            # access would then dispatch and allocate.
            product = foldl(_dd_mul, Base.tail(weights); init = (weights[1], 0.0))
            abs(product[1]) >= 0x1p-200 || return false
            terms = map(a -> _dd_mul(a, product), amplitudes)
            row = _MomentRow{K}(map(first, terms), map(last, terms), map(abs ∘ first, terms), 1.0)
            visit(_stencil_node_index(stencil, g.n, o, boundary), row)
        end
    end
    return true
end
# Other precisions and shapes use the exact sums.
_foreach_certified_deposit(visit, ps, components, g, shape, boundary) = false

# An exact cell volume as a double-double, or zero outside the certified range.
function _certified_volume(volume::Rational{BigInt})
    0x1p-200 <= volume <= 0x1p200 || return (0.0, 0.0)
    head = _from_exact(Float64, volume)
    return head, _from_exact(Float64, volume - _exact_rational(head))
end

# `background + sum / volume`, with whether it is certainly rounded once from the
# exact value. The division adds less than the bound's margin even for one term.
@inline function _certified_moment(::Type{T}, row, k, volume, background = 0.0) where {T}
    size = row.size[k]
    iszero(size) && return T(background) + zero(T), true
    quotient = _dd_div(_eft_two_sum(row.head[k], row.tail[k]), volume)
    total, low = _eft_two_sum(background, quotient[1])
    value, rest = _eft_two_sum(total, low + quotient[2])
    magnitude = abs(background) + size / volume[1]
    bound = 4 * (row.count + 8)^2 * 0x1p-106 * magnitude
    return _certain_rounding(T, value, value + (rest - bound), value + (rest + bound))
end

# Round the charge density and three momentum densities once from their exact sums.
# `volumes[volume_index(I)]` is the exact cell volume. Only grid points without a
# certified double-double result take integer sums, which `round_exact(k, x)` rounds.
function _charged_moments!(
    round_exact,
    volume_index,
    out::NTuple{4,AbstractArray{T,D}},
    sums,
    species,
    g,
    shape,
    boundary,
    volumes,
) where {T,D}
    rows = fill(_MomentRow(Val(4)), size(first(out)))
    doubles = map(_certified_volume, volumes)
    certified =
        all(volume -> !iszero(volume[1]), doubles) && all(species) do ps
            _foreach_certified_deposit(ps, (0, 1, 2, 3), g, shape, boundary) do node, row
                rows[node...] = _moment_row_add(rows[node...], row)
            end
        end
    pending = trues(size(rows))
    if certified
        for I in CartesianIndices(rows)
            volume = doubles[volume_index(I)]
            results = ntuple(k -> _certified_moment(T, rows[I], k, volume), Val(4))
            pending[I] = !all(last, results)
            pending[I] || foreach((a, result) -> a[I] = first(result), out, results)
        end
        any(pending) || return nothing
    end
    foreach(a -> fill!(a, zero(Rational{BigInt})), sums)
    for ps in species
        _deposit_exact_charged_moments!(sums, ps, g, shape, boundary, node -> pending[node...])
    end
    for I in CartesianIndices(rows)
        pending[I] || continue
        volume = volumes[volume_index(I)]
        for k = 1:4
            out[k][I] = round_exact(k, sums[k][I] / volume)
        end
    end
    return nothing
end

_dyadic_storage(values) = eltype(values) <: _IEEEFloat

# Add the exact, unnormalized `Σ_p Π factors[p] * S_g(x_p)` to `sums`.
function _add_exact_deposit!(sums, ps, factors, g, shape)
    if shape isa Union{NGP,CIC,TSC,PCS} && all(_dyadic_storage, (ps.weight, ps.x..., factors...))
        _add_dyadic_deposit!((sums,), ps, g, shape, Val(:periodic)) do p
            parts = map(values -> _dyadic_parts(_moment_factor_value(values, p)), factors)
            return (_dyadic_product(parts...),)
        end
    else
        # Custom shapes and other number types can hold values that are not binary.
        _foreach_exact_moment_contribution(ps, factors, g, shape) do idx, weight
            sums[idx...] += weight
        end
    end
    return sums
end

# Exact arithmetic uses the stored represented factors and coefficients, not
# rounded products or a materialized volume. Stencils have the same deterministic
# contract as the shared deposit/gather pair. This bounded replay happens only
# after eligible finite-input range loss and reuses the package's rounding owner.
function _exact_moment(ps, factors, g, shape, coefficient)
    Q = Rational{BigInt}
    sums = _add_exact_deposit!(fill(zero(Q), g.n), ps, factors, g, shape)
    scale = _exact_rational(coefficient) / prod(_exact_rational(dx) for dx in g.dx)
    for I in eachindex(sums)
        sums[I] *= scale
    end
    return sums
end

# Preserve the two existing ordinary evaluation orders: public moments divide
# the raw sum then multiply by charge; EMPIC multiplies by charge/volume. Both
# use the same complete expression if an intermediate loses range.
@inline function _moment_candidate(
    raw,
    coefficient,
    volume,
    ::Val{:postscale},
    ops::_ScalarOps = _DefaultScalarOps(),
)
    density = _scalar_div(ops, raw, volume)
    value = _scalar_mul(ops, density, coefficient)
    lost =
        _deposition_range_lost(density) ||
        (iszero(density) && !iszero(raw)) ||
        _deposition_product_lost(density, coefficient, value)
    return value, lost
end

@inline function _moment_candidate(
    raw,
    coefficient,
    volume,
    ::Val{:prescale},
    ops::_ScalarOps = _DefaultScalarOps(),
)
    scale = _scalar_div(ops, coefficient, volume)
    value = _scalar_mul(ops, scale, raw)
    lost =
        _deposition_range_lost(scale) ||
        (iszero(scale) && !iszero(coefficient)) ||
        _deposition_product_lost(scale, raw, value)
    return value, lost
end

function _finish_moment!(
    out::Array{T},
    raw,
    ps,
    factors,
    g,
    shape,
    coefficient,
    state,
    order = Val(:postscale),
    accumulate::Bool = false,
) where {T}
    volume = _moment_volume(g)
    eligible = state.eligible && volume.finite && _deposition_exact_operand(coefficient)
    lost = state.lost || volume.lost
    # Do not overwrite a raw or existing accumulator before deciding whether
    # the complete finite expression needs replay.
    for value in raw
        candidate, candidate_lost = _moment_candidate(value, coefficient, volume.volume, order)
        lost |= candidate_lost
    end
    if eligible && lost
        exact = _exact_moment(ps, factors, g, shape, coefficient)
        for I in eachindex(out)
            value = _from_exact(T, exact[I])
            out[I] = accumulate ? out[I] + value : value
        end
    else
        for I in eachindex(out)
            value, _ = _moment_candidate(raw[I], coefficient, volume.volume, order)
            out[I] = accumulate ? out[I] + value : value
        end
    end
    return (; eligible, lost)
end

function _density_with_range!(
    nout::Array{T,D},
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    shape::ShapeFunction,
    visits = nothing,
) where {D,T}
    _validate_deposition_inputs(nout, ps, ps.weight, g)
    factors = (ps.weight,)
    state =
        _deposit_scalar_kernel!(nout, ps, factors, g, shape, Val(true), 1:nparticles(ps), visits)
    return _finish_moment!(nout, nout, ps, factors, g, shape, one(T), state)
end

function density!(
    nout::Array{T,D},
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    shape::ShapeFunction,
) where {D,T}
    _density_with_range!(nout, ps, g, shape)
    return nout
end

# A mirrored pair with identical represented positions and weights
# deposits exactly zero. It needs no recovery even on a full cold mesh.
function _mirrored_charges(species, background)
    iszero(background) && length(species) == 2 || return false
    a, b = species
    return a.q == -b.q && a.x == b.x && a.weight == b.weight
end

# Test the stencil address before expanding any dyadic products. One
# scratch integer serves every selected marker and periodic image.
function _add_cancelled_moment!(pending, bases, ps::ParticleSet{D}, g, shape, component) where {D}
    q, eq = _dyadic_parts(ps.q)
    iszero(q) && return nothing
    term, scratch = BigInt(), BigInt()
    stamp = CartesianIndices(ntuple(_ -> width(shape), Val(D)))
    @inbounds for p = 1:nparticles(ps)
        stencil = ntuple(d -> _stencil1d(shape, _particle_cell_position(ps, g, d, p)), Val(D))
        if bases !== nothing
            base = ntuple(d -> _wrapped_cell(stencil[d][1], g.n[d]), Val(D))
            bases[base...] || continue
        end
        for c in stamp
            o = Tuple(c)
            node = _stencil_node_index(stencil, g.n, o, Val(:periodic))
            isassigned(pending, node...) || continue
            w, ew = _dyadic_parts(ps.weight[p])
            power = eq + ew
            _mul_int64!(term, _set_int64!(term, q), w, scratch)
            if !iszero(component)
                velocity, ev = _dyadic_parts(ps.v[component][p])
                _mul_int64!(term, term, velocity, scratch)
                power += ev
            end
            for d = 1:D
                factor, e = _dyadic_parts(stencil[d][2][o[d]])
                _mul_int64!(term, term, factor, scratch)
                power += e
            end
            _dyadic_add!(pending[node...], term, power)
        end
    end
    return nothing
end

# Revisit only nodes where opposite populations lost at least half the
# significand. Sum signed marker terms before dividing by the volume and
# before adding the background. The density scratch remains untouched.
function _recover_signed_rows!(
    rho::Array{T},
    pending,
    species,
    g,
    shape,
    sign,
    background,
    component = 0,
) where {T}
    # In two and three dimensions mark the periodic stencil origins
    # that can reach a selected node. Other particles need one lookup.
    bases = if ndims(rho) > 1
        active = fill(false, g.n)
        stamp = CartesianIndices(map(_ -> width(shape), g.n))
        for node in CartesianIndices(pending)
            isassigned(pending, node) || continue
            for offset in stamp
                base = map(_wrapped_cell, Tuple(node - offset), g.n)
                active[base...] = true
            end
        end
        active
    end
    for ps in species
        _add_cancelled_moment!(pending, bases, ps, g, shape, component)
    end
    scale = _exact_rational(sign) / prod(_exact_rational, g.dx)
    offset = _exact_rational(background)
    for i in eachindex(pending)
        isassigned(pending, i) || continue
        rho[i] = _from_exact(T, offset + scale * _exact_rational(pending[i]))
    end
    return nothing
end

# Sequential deposition can lose many small terms after one large term. Even
# an exactly cancelling sum can then exceed the half-significand screen.
# Count contributions only if enough could hit one node, including repeated
# images on a short periodic axis. With just two charges the usual comparison
# uses one side, so allow a factor of three for their combined magnitude.
function _signed_sum_visits(g::FourierGrid{D,T}, shape, species) where {D,T}
    images = prod(cells -> cld(width(shape), cells), g.n)
    limit = images * sum(nparticles, species; init = 0) + length(species) + 16
    C = T <: Union{Float16,Float32} ? Int32 : Int64
    return limit * eps(T) < sqrt(eps(T)) / 3 ? nothing : zeros(C, g.n)
end

# For k operations and u = eps/2, the usual k*u/(1-k*u) error in the
# signed and unsigned sums gives k*u/(1-2k*u) times the computed magnitude.
# This is bounded by k*eps for k*eps <= 1/2. The extra operations cover
# velocity, stencil, charge and volume factors in up to three dimensions.
@inline function _signed_sum_unresolved(value::T, magnitude, additions) where {T}
    iszero(magnitude) && return false
    fraction = (additions + 16) * eps(T)
    return fraction >= T(0.5) || abs(value) <= fraction * magnitude
end

# Sum arbitrary species charge before rounding a range-sensitive total. The ES
# electron-equivalent source uses sign=-1; EM uses sign=+1. Ordinary arithmetic
# retains the established per-species deposition and accumulation order.
function _charge_density_sum!(
    rho::Array{T,D},
    density::Array{T,D},
    species,
    g::FourierGrid{D,T},
    shape;
    sign::T = one(T),
    background::T = zero(T),
    cancellation::Bool = true,
) where {D,T}
    fill!(rho, background)
    check = cancellation && T <: _IEEEFloat && shape isa Union{NGP,CIC,TSC,PCS}
    visits = check ? _signed_sum_visits(g, shape, species) : nothing
    # Several moderate cancellations can erase a small term without any
    # single addition losing half a significand. With three or more terms
    # keep the absolute sum at each node. It bounds every previous partial
    # charge. A single pair needs only the existing partial-charge test.
    magnitude = if check && length(species) + !iszero(background) > 2
        fill(abs(background), size(rho))
    end
    pending = nothing
    eligible, lost = isfinite(sign) && isfinite(background), false
    for ps in species
        state = _density_with_range!(density, ps, g, shape, visits)
        eligible &= state.eligible && isfinite(ps.q)
        lost |= state.lost
        charge = sign * ps.q
        @inbounds for I in eachindex(rho)
            contribution = charge * density[I]
            value = rho[I] + contribution
            scale = abs(rho[I])
            if magnitude !== nothing
                magnitude[I] += abs(contribution)
                scale = magnitude[I]
            end
            if check &&
               !iszero(scale) &&
               (
                   abs(value) <= sqrt(eps(T)) * scale || (
                       visits !== nothing && _signed_sum_unresolved(
                           value,
                           magnitude === nothing ? scale + abs(contribution) : scale,
                           visits[I] + length(species),
                       )
                   )
               )
                if pending === nothing
                    check = !_mirrored_charges(species, background)
                    check && (pending = Array{_DyadicSum}(undef, size(rho)))
                end
                if pending !== nothing && !isassigned(pending, I)
                    pending[I] = _DyadicSum()
                end
            end
            lost |=
                _deposition_product_lost(charge, density[I], contribution) ||
                _deposition_range_lost(value)
            rho[I] = value
        end
    end
    # The scalar electromagnetic API also accepts signed marker
    # weights. Those can cancel within just one population.
    signed = check && species isa Tuple && any(ps -> any(<(zero(T)), ps.weight), species)
    if eligible && (lost || signed)
        exact = fill(_exact_rational(background), size(rho))
        for ps in species
            iszero(ps.q) && continue
            contribution = _exact_moment(ps, (ps.weight,), g, shape, sign * ps.q)
            for I in eachindex(exact)
                exact[I] += contribution[I]
            end
        end
        for I in eachindex(rho)
            rho[I] = _from_exact(T, exact[I])
        end
    elseif eligible && pending !== nothing
        _recover_signed_rows!(rho, pending, species, g, shape, sign, background)
    end
    return (; eligible, lost)
end

# The scratch `work` argument is validation-only: the kernel deposits the
# product factors (weight, v_c) directly and the exact replay reads particle
# operands, so the buffer is never filled or read here.
function _deposit_vector_moment!(out, ps::ParticleSet{D,T}, g, shape, coefficient, work) where {D,T}
    factorss = ((ps.weight, ps.v[1]), (ps.weight, ps.v[2]), (ps.weight, ps.v[3]))
    outs = (out[1]::Array{T,D}, out[2]::Array{T,D}, out[3]::Array{T,D})
    masks = _deposit_moments_kernel!(outs, ps, factorss, g, shape, Val(true))
    _finish_moment!(out[1], out[1], ps, factorss[1], g, shape, coefficient, _moment_state(masks, 1))
    _finish_moment!(out[2], out[2], ps, factorss[2], g, shape, coefficient, _moment_state(masks, 2))
    _finish_moment!(out[3], out[3], ps, factorss[3], g, shape, coefficient, _moment_state(masks, 3))
    return out
end

# Shared stencil pass for the density + momentum pair: number density uses
# factors (weight,), momentum components (weight, v_c). Each output's arithmetic
# order matches its separate kernel pass, so results are bitwise identical.
function _deposit_density_momentum_moments!(
    nout::Array{T,D},
    uout::NTuple{3,<:Array{T,D}},
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    shape::ShapeFunction,
    work = nothing,
) where {D,T}
    _validate_moment_storage((nout, uout...), ps, g, work)
    factorss = ((ps.weight,), (ps.weight, ps.v[1]), (ps.weight, ps.v[2]), (ps.weight, ps.v[3]))
    outs = (nout, uout[1]::Array{T,D}, uout[2]::Array{T,D}, uout[3]::Array{T,D})
    masks = _deposit_moments_kernel!(outs, ps, factorss, g, shape, Val(true))
    _finish_moment!(nout, nout, ps, factorss[1], g, shape, one(T), _moment_state(masks, 1))
    _finish_moment!(uout[1], uout[1], ps, factorss[2], g, shape, one(T), _moment_state(masks, 2))
    _finish_moment!(uout[2], uout[2], ps, factorss[3], g, shape, one(T), _moment_state(masks, 3))
    _finish_moment!(uout[3], uout[3], ps, factorss[4], g, shape, one(T), _moment_state(masks, 4))
    return nout
end

"""
Momentum density (n u)_c = (Σ_p w_p v_{c,p} S_g(x_p)) / ΔV for c = 1,2,3.
Output components must have independent storage. Optional one-based particle
scratch `work` must not overlap the outputs or any particle component.
"""
function momentum!(
    mom::NTuple{3,<:Array{T,D}},
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    shape::ShapeFunction;
    work::Union{Nothing,AbstractVector{T}} = nothing,
) where {D,T}
    _validate_moment_storage(mom, ps, g, work)
    return _deposit_vector_moment!(mom, ps, g, shape, one(T), work)
end

"Ion current density J_c = q · (Σ_p w_p v_{c,p} S_g(x_p))/ΔV."
function current!(
    J::NTuple{3,<:Array{T,D}},
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    shape::ShapeFunction;
    work::Union{Nothing,AbstractVector{T}} = nothing,
) where {D,T}
    _validate_moment_storage(J, ps, g, work)
    return _deposit_vector_moment!(J, ps, g, shape, ps.q, work)
end

# (i,j) index pairs of the 6 independent symmetric-tensor components, in order
# (xx, yy, zz, xy, xz, yz).
const _PT_PAIRS = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))

"""
    pressure_tensor!(P, ps, g, shape; nfloor=1e-6, work=..., nbuf=..., mom=...)

Deposit the ion pressure tensor `P_ij = m·Σ_p w_p (v_i−U_i)(v_j−U_j) S / ΔV`
(`U` the local bulk velocity), as 6 components in the order (xx,yy,zz,xy,xz,yz).
Computed as the centered second moment: second-moment density − ρ U_i U_j.
Outputs and supplied scratch must have independent storage and must not overlap
particle components. All buffers are checked before deposition.
"""
function pressure_tensor!(
    P::NTuple{6,<:Array{T,D}},
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    shape::ShapeFunction;
    nfloor = 1e-6,
    work::Union{Nothing,AbstractVector{T}} = nothing,
    nbuf::Union{Nothing,Array{T,D}} = nothing,
    mom::Union{Nothing,NTuple{3,<:Array{T,D}}} = nothing,
) where {D,T}
    nf = _require_finite_positive_real("nfloor", nfloor, T)
    nbuf === nothing && (nbuf = similar(P[1]))
    mom === nothing && (mom = ntuple(_ -> similar(P[1]), 3))
    _validate_moment_storage((P..., nbuf, mom...), ps, g, work)

    ΔV = prod(g.dx)
    mq = ps.m
    stable_weights = all(w -> isfinite(w) && w >= zero(T), ps.weight)
    if stable_weights && _pressure_requires_extended_precision(ps)
        _deposit_pressure_extended!(P, nbuf, mom, ps, g, shape, nf)
    elseif stable_weights
        # The six independent online accumulations reuse `mom[1:2]` and
        # `nbuf` as scratch. Recompute the documented density/momentum outputs
        # once afterward; total stencil passes remain the same as the former
        # raw-second-moment implementation.
        for (idx, (i, j)) in enumerate(_PT_PAIRS)
            _deposit_weighted_covariance!(
                P[idx],
                mom[1],
                mom[2],
                nbuf,
                ps,
                ps.v[i],
                ps.v[j],
                g,
                shape,
                i == j,
            )
        end
        density!(nbuf, ps, g, shape)
        momentum!(mom, ps, g, shape; work)
        for (idx, (i, j)) in enumerate(_PT_PAIRS)
            Pij = P[idx]
            mi = mom[i]
            mj = mom[j]
            @inbounds for I in eachindex(Pij)
                pressure = _finite_muldiv(mq, Pij[I], ΔV)
                nv = nbuf[I]
                if zero(T) < nv < nf
                    # Preserve the existing density-floor definition:
                    # Sᵢⱼ - mᵢmⱼ/nfloor = covariance +
                    # mᵢmⱼ(1/n - 1/nfloor).
                    pressure += _pressure_floor_adjustment(mq, mi[I], mj[I], nv, nf)
                end
                Pij[I] = pressure
            end
        end
    else
        # Preserve legacy arithmetic for non-physical signed/non-finite weights;
        # the stable recurrence requires a non-negative measure.
        density!(nbuf, ps, g, shape)
        momentum!(mom, ps, g, shape; work)
        for (idx, (i, j)) in enumerate(_PT_PAIRS)
            vi = ps.v[i]
            vj = ps.v[j]
            if work === nothing
                _deposit_weighted_product!(P[idx], ps, ps.weight, vi, vj, g, shape)
            else
                @inbounds @. work = ps.weight * vi * vj
                deposit_scalar!(P[idx], ps, work, g, shape)
            end
            Pij = P[idx]
            mi = mom[i]
            mj = mom[j]
            @inbounds for I in eachindex(Pij)
                nv = max(nbuf[I], nf)
                Pij[I] = mq * (Pij[I] / ΔV - mi[I] * mj[I] / nv)
            end
        end
    end
    return P
end

"""
    temperature_components(P, n; nfloor=1e-6)

Per-cell directional temperatures `(T_x, T_y, T_z) = (P_xx, P_yy, P_zz)/n` from a
pressure tensor produced by [`pressure_tensor!`](@ref).
"""
function temperature_components(P::NTuple{6,<:Array{T,D}}, n::Array{T,D}; nfloor = 1e-6) where {T,D}
    nf = T(nfloor)
    isfinite(nf) && nf > zero(T) || throw(ArgumentError("nfloor must be finite and positive"))
    return ntuple(c -> P[c] ./ max.(n, nf), 3)
end
