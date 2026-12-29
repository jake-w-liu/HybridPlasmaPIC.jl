# Reconstruct represented increments on the host only at checkpoint boundaries.
# A second CUDA deposit could choose a different order of atomic additions.
@inline function _cye_charge_add(a, b)
    v = a + b
    return v, _ch_supported(v) && (!_ch_zero(v) || a == -b)
end

@inline function _cye_charge_product(a, b)
    v = a * b
    return v, _ch_supported(v) && !_CH._deposition_product_lost(a, b, v)
end

@noinline _cye_unresolved_charge() =
    throw(ArgumentError("CUDA Yee EM checkpoint charge replay has an unresolved deposit"))

@inline function _cye_charge_stencil(shape, s, n, density)
    # TSC uses the nearest even center. CIC and PCS share the floor chart.
    if shape isa _CH.TSC
        center = round(Int, s)
        f = s - center
        _ch_supported(f) && center <= n || _cye_unresolved_charge()
        return center - 1, _CH._tsc_weights(f, 0)
    end
    cell = floor(Int, s)
    weights = _CH._cic_weights(s, cell)
    f = weights[2]
    _ch_supported(f) && cell <= n && 0 <= f < 1 || _cye_unresolved_charge()
    shape isa _CH.CIC && return cell, weights
    # The PCS kernel skips its checked cubic products for an empty marker.
    _ch_zero(density) && return cell - 1, (0.0, 0.0, 0.0, 0.0)
    nodal, _, valid = _dyee_pcs_weights(f, _cye_charge_add, _cye_charge_product)
    valid || _cye_unresolved_charge()
    return cell - 1, nodal
end

@inline function _cye_charge_term!(total, scratch, value)
    integer, power = _CH._dyadic_parts(value)
    _CH._dyadic_add!(total, _CH._set_int64!(scratch, integer), power)
    return nothing
end

# Each population is launched separately. Within one population each node
# receives k same-sign increments in an unknown order, including repeated
# visits on short rings. Thus abs(total) is their sum of absolute magnitudes.
function _cye_charge_bounds(a, b, k, total)
    delta = _CH._exact_rational(total)
    if k == 2 && iszero(a) && iszero(b)
        # Either order performs the same one rounded addition.
        v = _CH._from_exact(Float64, delta)
        return v, v
    end
    # Standard summation bound. At most four slots per admitted particle
    # imply k < 2^33. Both endpoint maps are increasing.
    gamma = BigInt(k) // ((Int64(1) << 53) - k)
    left, right = _CH._exact_rational(a), _CH._exact_rational(b)
    lo = left + delta - gamma * (abs(left) + abs(delta))
    hi = right + delta + gamma * (abs(right) + abs(delta))
    # Nearest conversion is monotone and fixes every representable result.
    return _CH._from_exact(Float64, lo), _CH._from_exact(Float64, hi)
end

# Most nodes have a narrow range of binary exponents. Keep their exact
# dyadic sums inline. Wider sums promote to the original GMP accumulator
# without replaying the marker list. The sentinel cannot be an IEEE power.
struct _CYENodeCharge
    integer::Int128
    power::Int
end
const _CYE_WIDE_CHARGE = _CYENodeCharge(0, typemin(Int))

@inline function _cye_align_charge(s::_CYENodeCharge, x::Float64)
    value, power = _CH._dyadic_parts(x)
    iszero(value) && return (s.integer, Int128(0), s.power)
    low = min(power, s.power)
    left, right = s.power - low, power - low
    # Two 73-bit magnitudes add to less than 2^74. The final bound
    # multiplies by at most 2^53, so signed Int128 suffices.
    left + 128 - leading_zeros(_CH._exact_int128_magnitude(s.integer)) <= 73 &&
        right + 64 - leading_zeros(abs(value)) <= 73 || return nothing
    return (s.integer << left, Int128(value) << right, low)
end

@inline function _cye_charge_accumulate!(totals, i, s, scratch, value)
    if s !== _CYE_WIDE_CHARGE
        aligned = _cye_align_charge(s, value)
        if aligned !== nothing
            a, b, e = aligned
            return _CYENodeCharge(a + b, e)
        end
        totals[i] = _CH._DyadicSum(BigInt(s.integer), s.power)
    end
    _cye_charge_term!(totals[i], scratch, value)
    return _CYE_WIDE_CHARGE
end

# Use the same exact rational bound as the general path. Both signed
# endpoint numerators are bounded by (|x| + |delta|) * 2^53.
function _cye_node_bounds(a, b, k, s, totals, i)
    if s !== _CYE_WIDE_CHARGE
        if k == 2 && iszero(a) && iszero(b)
            v = _CH._from_exact(Float64, s.integer, s.power)
            return v, v
        end
        if 128 - leading_zeros(_CH._exact_int128_magnitude(s.integer)) <= 73
            left = _cye_align_charge(s, a)
            right = _cye_align_charge(s, b)
            if left !== nothing && right !== nothing
                d = (Int64(1) << 53) - k
                v, x, e = left
                w, y, f = right
                lo = (v + x) * d - (abs(v) + abs(x)) * k
                hi = (w + y) * d + (abs(w) + abs(y)) * k
                return _CH._from_exact(Float64, lo, UInt64(d), e),
                _CH._from_exact(Float64, hi, UInt64(d), f)
            end
        end
        return _cye_charge_bounds(a, b, k, _CH._DyadicSum(BigInt(s.integer), s.power))
    end
    return _cye_charge_bounds(a, b, k, totals[i])
end

function _cye_charge_mismatch(s, st, positions, rho)
    n, L, dx = only(st.g.n), only(st.g.L), only(st.g.dx)
    # Both policies sum binary64 increments. A Float32 field rounds once
    # after all populations, so narrow the enclosing interval only then.
    T = typeof(st.dt)
    lo = fill(Float64(st.configuration.background_charge), n)
    hi = copy(lo)
    counts, touched = zeros(Int, n), Int[]
    first_term = Vector{Float64}(undef, n)
    words = Vector{_CYENodeCharge}(undef, n)
    totals = Vector{_CH._DyadicSum}(undef, n)
    scratch = BigInt(0)
    for (j, ps) in enumerate(s.species)
        _ch_zero(ps.q) && continue
        x = positions === nothing ? only(ps.x) : positions[j]
        for p in eachindex(x)
            amplitude, ok = _cye_charge_product(Float64(ps.q), Float64(ps.weight[p]))
            density = amplitude / Float64(dx)
            ok && _ch_supported(density) && (_ch_zero(amplitude) || !_ch_zero(density)) ||
                _cye_unresolved_charge()
            u = _CH._periodic_cell_position(Float64(x[p]), Float64(L), Float64(dx))
            0 <= u < n + 1 && (!_ch_zero(u) || _ch_zero(x[p])) || _cye_unresolved_charge()
            base, weights = _cye_charge_stencil(st.shape, u, n, density)
            for r in eachindex(weights)
                value, valid = _cye_charge_product(density, weights[r])
                valid || _cye_unresolved_charge()
                _ch_zero(value) && continue
                i = _CH._wrapped_cell(base + (r - 1), n)
                counts[i] += 1
                if counts[i] == 1
                    push!(touched, i)
                    first_term[i] = value
                else
                    if counts[i] == 2
                        words[i] = _CYENodeCharge(_CH._dyadic_parts(first_term[i])...)
                    end
                    words[i] = _cye_charge_accumulate!(totals, i, words[i], scratch, value)
                end
            end
        end
        for i in touched
            a, b = if counts[i] == 1
                lo[i] + first_term[i], hi[i] + first_term[i]
            else
                _cye_node_bounds(lo[i], hi[i], counts[i], words[i], totals, i)
            end
            # Overflow of a running atomic sum is permanent. Retain only
            # finite candidates, even if the unsigned total exceeds range.
            a <= floatmax(Float64) && b >= -floatmax(Float64) || _cye_unresolved_charge()
            lo[i], hi[i] = max(a, -floatmax(Float64)), min(b, floatmax(Float64))
            counts[i] = 0
        end
        empty!(touched)
    end
    for i in eachindex(rho)
        # A nonzero wide value rounded down to zero is rejected on the
        # device. A saved zero therefore requires an actual zero in range.
        if T === Float32 && iszero(rho[i])
            lo[i] <= 0 <= hi[i] || return i
        else
            T(lo[i]) <= rho[i] <= T(hi[i]) || return i
        end
    end
    return 0
end

function _cye_validate_saved_charge(s, st)
    i = _cye_charge_mismatch(s, st, nothing, s.fields.rho)
    iszero(i) || throw(ArgumentError("CUDA Yee EM closing charge replay disagrees at node $i"))
    # At step zero the two states already have to agree. Historical batch
    # schemas do not store opening positions after a completed step.
    if !iszero(s.step) && hasproperty(s, :previous_position)
        i = _cye_charge_mismatch(s, st, s.previous_position, s.previous.rho)
        iszero(i) || throw(ArgumentError("CUDA Yee EM opening charge replay disagrees at node $i"))
    end
    return nothing
end
