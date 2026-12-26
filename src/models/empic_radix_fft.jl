# A coupled policy owns its arithmetic from the seed solve through replay.
# Use the existing FourierGrid interface so gradients, projections, diagnostics
# and both trial stages all execute the same in-place transforms.
struct _EMPICRadixTable{D,T}
    n::NTuple{D,Int}
    roots::NTuple{D,Vector{Complex{T}}}
    digest::String
    function _EMPICRadixTable(n::NTuple{D,Int}, ::Type{T}) where {D,T}
        all(ispow2, n) ||
            throw(ArgumentError("fixed radix-2 coupled transforms require power-of-two axes"))
        roots = map(count -> _ec_radix_roots(T, count), n)
        return new{D,T}(n, roots, _ec_radix_digest(roots))
    end
end
struct _EMPICRadixPlan{D,T}
    table::_EMPICRadixTable{D,T}
    inverse::Bool
end

_ec_fixed_radix(control) = get(control, :spectral_plan, nothing) === :fixed_radix2_v1
_ec_radix_grid(g) = g.plan isa _EMPICRadixPlan || g.iplan isa _EMPICRadixPlan
_ec_plan_arrays(g) = g.plan isa _EMPICRadixPlan ? g.plan.table.roots : ()

function _ec_radix_roots(::Type{T}, n) where {T}
    bits = 2precision(T) + 64
    unit = big(1) << bits
    return map(_em_integer_roots(n, bits)) do z
        complex(_from_exact(T, real(z) // unit), _from_exact(T, imag(z) // unit))
    end
end

function _ec_radix_digest(roots)
    bytes = collect(codeunits("fixed_radix2_v1"))
    for row in roots
        append!(bytes, reinterpret(UInt8, row))
    end
    return bytes2hex(SHA.sha256(bytes))
end

function _ec_radix_signature(g::FourierGrid{D,T}) where {D,T}
    f, b = g.plan, g.iplan
    f isa _EMPICRadixPlan{D,T} &&
        b isa _EMPICRadixPlan{D,T} &&
        !f.inverse &&
        b.inverse &&
        f.table === b.table &&
        f.table.n == g.n == map(length, f.table.roots) &&
        f.table.digest == _ec_radix_digest(f.table.roots) ||
        throw(ArgumentError("coupled fixed radix-2 plan or roots changed"))
    return f.table.digest
end

function _ec_collection_grid(g, schedule)
    schedule isa _EMPICCoupledSchedule &&
        _ec_fixed_radix(schedule.control) &&
        return _ec_fixed_grid(g)
    _ec_radix_grid(g) &&
        throw(ArgumentError("a fixed radix-2 grid requires its coupled plan policy"))
    return g
end

function _ec_fixed_grid(g::FourierGrid{D,T}) where {D,T}
    _ec_mode(T)
    _ec_spectral_signature(g)
    # The detached checkpoint context can reuse the destination's checked plan.
    _ec_radix_grid(g) && return g
    table = _EMPICRadixTable(g.n, T)
    P = _EMPICRadixPlan{D,T}
    forward, inverse = P(table, false), P(table, true)
    scratch = ntuple(_ -> zeros(Complex{T}, g.n), Val(4))
    return FourierGrid{D,T,P,P}(
        g.n,
        g.L,
        g.dx,
        map(copy, g.midx),
        map(copy, g.kfull),
        map(copy, g.ik),
        map(copy, g.kvec),
        forward,
        inverse,
        scratch...,
    )
end

# Transform one axis in column-major order. The j-th butterfly uses the
# same products and sums on every line. Do not contract the two products
# into a fused multiply-add or reorder the axes.
function _ec_radix_axis!(data, roots, stride)
    n = length(roots)
    n == 1 && return data
    shift = 8sizeof(Int) - trailing_zeros(n)
    block = n * stride
    @inbounds for start = 1:block:length(data), offset = 0:(stride-1)
        base = start + offset
        for j = 0:(n-1)
            k = bitreverse(j) >>> shift
            if j < k
                left, right = base + j * stride, base + k * stride
                data[left], data[right] = data[right], data[left]
            end
        end
        width = 1
        while width < n
            step = 2width
            frequency = n ÷ step
            for group = 0:step:(n-1), j = 0:(width-1)
                left = base + (group + j) * stride
                right = left + width * stride
                a, b = data[left], data[right]
                c, s = reim(roots[1+j*frequency])
                x, y = reim(b)
                product = complex(c * x - s * y, c * y + s * x)
                data[left], data[right] = a + product, a - product
            end
            width = step
        end
    end
    return data
end

function Base.:*(p::_EMPICRadixPlan{D,T}, data::Array{Complex{T},D}) where {D,T}
    (; n, roots) = p.table
    size(data) == n == map(length, roots) && all(ispow2, n) ||
        throw(DimensionMismatch("fixed radix-2 plan, roots and array sizes must agree"))
    any(row -> Base.mightalias(row, data), roots) &&
        throw(ArgumentError("fixed radix-2 transform input aliases the plan"))
    p.inverse && conj!(data)
    stride = 1
    for axis = 1:D
        _ec_radix_axis!(data, roots[axis], stride)
        stride *= n[axis]
    end
    if p.inverse
        scale = T(length(data))
        @inbounds for i in eachindex(data)
            data[i] = conj(data[i]) / scale
        end
    end
    return data
end
