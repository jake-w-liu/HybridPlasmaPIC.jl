struct _PyeeUniformBackground
    density_numerator::String
    density_denominator::String
    node_charge::Rational{BigInt}
    total_charge::Rational{BigInt}
end

struct _PyeeNodalBackground{T}
    density_bits::String
    total_charge::Rational{BigInt}
end

_pyee_background(g::YeeGrid, ::Nothing) = nothing

function _pyee_background(
    g::YeeGrid,
    density::Union{Integer,Rational,Float16,Float32,Float64,BigFloat},
)
    isfinite(density) || throw(ArgumentError("compatible Yee background density must be finite"))
    _particle_stored_zero(density) && return nothing
    Q = _exact_rational
    value = deepcopy(Q(density))
    return _PyeeUniformBackground(
        string(numerator(value)),
        string(denominator(value)),
        value * prod(Q, g.dx),
        value * prod(_pyee_period(g)),
    )
end

_pyee_background_word(::Type{Float32}) = UInt32
_pyee_background_word(::Type{Float64}) = UInt64

function _pyee_background(g::YeeGrid{D,T}, density::Array{T,D}) where {D,T}
    size(density) == _pyee_charge_shape(g) ||
        throw(ArgumentError("compatible Yee nodal background must match the grid size"))
    # Encode the same samples used for the exact integral. The string owns
    # their original IEEE bits in little-endian order.
    packed = IOBuffer()
    U, Q = _pyee_background_word(T), _exact_rational
    density_sum = zero(Rational{BigInt})
    active = false
    for i in eachindex(density)
        value = density[i]
        isfinite(value) || throw(ArgumentError("compatible Yee nodal background must be finite"))
        if !_particle_stored_zero(value)
            density_sum += Q(value) * _pyee_background_fraction(g, i)
            active = true
        end
        write(packed, Base.htol(reinterpret(U, value)))
    end
    active || return nothing
    total = prod(Q, g.dx) * density_sum
    return _PyeeNodalBackground{T}(String(take!(packed)), total)
end

function _pyee_background(g, density)
    throw(
        ArgumentError(
            "compatible Yee background must be a finite scalar or a nodal array at grid precision",
        ),
    )
end

_pyee_background_total(::Nothing) = zero(Rational{BigInt})
_pyee_background_total(background::Union{_PyeeUniformBackground,_PyeeNodalBackground}) =
    background.total_charge

_pyee_background_configuration(background::_PyeeUniformBackground) = (
    background = :fixed_uniform_density_v1,
    background_numerator = background.density_numerator,
    background_denominator = background.density_denominator,
)

_pyee_background_configuration(background::_PyeeNodalBackground) = (
    background = :fixed_nodal_dual_cell_density_v1,
    background_density_bits = background.density_bits,
)

_pyee_add_background!(out, ::Nothing, g) = nothing
_pyee_background_fraction(g, i) = _pyee_pec(g) && (i == 1 || i == g.n[1] + 1) ? 1 // 2 : 1

function _pyee_add_background!(out, background::_PyeeUniformBackground, g)
    charge = _number_maker(eltype(out))(background.node_charge)
    for i in eachindex(out)
        out[i] += charge * _pyee_background_fraction(g, i)
    end
    return nothing
end

@inline function _pyee_nodal_background_value(background::_PyeeNodalBackground{T}, i) where {T}
    U = _pyee_background_word(T)
    first_byte = (i - 1) * sizeof(T) + 1
    bits = zero(U)
    for offset = 0:(sizeof(T)-1)
        bits |= U(codeunit(background.density_bits, first_byte + offset)) << (8offset)
    end
    return reinterpret(T, bits)
end

function _pyee_add_background!(out, background::_PyeeNodalBackground, g)
    Q = _number_maker(eltype(out))
    volume = prod(Q, g.dx)
    for i in eachindex(out)
        density = _pyee_nodal_background_value(background, i)
        _particle_stored_zero(density) ||
            (out[i] += volume * Q(density) * _pyee_background_fraction(g, i))
    end
    return nothing
end

function _pyee_charge!(out, species, st::ImplicitYeeEMPICStepper, w = st.work)
    tensor = w.tensor
    if st.g isa NonuniformYeeGrid
        _pyee_nonuniform_charge!(out, species, w)
    elseif _pyee_pec(st.g) && !_pyee_is_exact(w)
        positions = Iterators.flatten(ps.x[1] for ps in species)
        _pyee_cavity_orbit_charge!(out, species, positions, _pyee_cavity_geometry(w, st))
    elseif _pyee_pec(st.g)
        fill!(out, zero(_PyeeRational))
        _yee_charge_kernel!(out, species, nothing, nothing, st.g, Val(true), Val(:charge), st.shape)
    elseif tensor === nothing
        _pyee_charge!(out, species, st.g, st.shape)
    else
        _pyee_tensor_charge!(out, species, st.g, tensor)
    end
    _pyee_add_background!(out, st._background, st.g)
    return out
end
