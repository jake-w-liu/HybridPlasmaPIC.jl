# Flux-density/covector transforms share one represented metric at each node.
function _shear_flux_to_physical!(out, beta, mesh)
    for I in CartesianIndices(out[1])
        s = mesh._s[I[2]]
        out[1][I] = _shear_linear(beta[1][I], s, beta[2][I])
        out[2][I] = beta[2][I]
        out[3][I] = beta[3][I]
    end
    return out
end
function _shear_covariant!(out, field, mesh)
    for I in CartesianIndices(out[1])
        out[1][I] = field[1][I]
        out[2][I] = _shear_linear(field[2][I], mesh._s[I[2]], field[1][I])
        out[3][I] = field[3][I]
    end
    return out
end

struct ShearedHybridFieldReport{T}
    divergence::T
    tolerance::T
    source_norm::T
    range_resolved::Bool
end

# Exact largest |k . z| over all modes and the largest bound sum(|k| * max(|re|, |im|)).
# An outward bound on both values skips each mode that cannot raise either maximum.
function _sheared_divergence_maxima(hats, kvec)
    Q = _exact_rational
    native = _boris_accuracy_mode()
    residual = reference = zero(Rational{BigInt})
    reached = reached_reference = -1.0
    for I in CartesianIndices(hats[1])
        k = ntuple(c -> Float64(kvec[c][I[c]]), 3)
        z = ntuple(c -> ComplexF64(hats[c][I]), 3)
        if native
            largest, size = _sheared_mode_bounds(k, z)
            iszero(size) && continue
            largest < reached && size < reached_reference && continue
        end
        re = im = bound = zero(Rational{BigInt})
        for c = 1:3
            kc, x, y = Q(k[c]), Q(real(z[c])), Q(imag(z[c]))
            re += kc * x
            im += kc * y
            bound += abs(kc) * max(abs(x), abs(y))
        end
        defect = max(abs(re), abs(im))
        if defect > residual
            residual = defect
            reached = prevfloat(_from_exact(Float64, defect))
        end
        if bound > reference
            reference = bound
            reached_reference = prevfloat(_from_exact(Float64, bound))
        end
    end
    return residual, reference
end

# Upper bounds on both exact values of one mode. The second is zero only if every
# product is exactly zero. Three double-double additions lose less than 2^-96 of it.
@inline function _sheared_mode_bounds(k, z)
    size = 0.0
    for c = 1:3
        part = max(abs(real(z[c])), abs(imag(z[c])))
        size = _eft_add_upper(size, _eft_mul_upper(abs(k[c]), part))
    end
    head = 0.0
    for part in (real, imag)
        total = (0.0, 0.0)
        for c = 1:3
            total = _dd_add(total, _eft_two_product(k[c], part(z[c])))
        end
        head = max(head, abs(total[1]))
    end
    return (head + 0x1p-96 * size) * (1 + 0x1p-50) + 0x1p-900, size
end

function _sheared_modal_receipt(st, beta::NTuple{3,Array{T,3}}) where {T}
    g, hats = st.g, st.work.hats
    magnitude = maximum(a -> maximum(abs, a), beta)
    safe = SpectralOperators._fft_safe_magnitude(T, length(beta[1]), one(T))
    scale = SpectralOperators._fft_input_scale(magnitude, safe)
    for c = 1:3
        SpectralOperators._copy_fft_input!(hats[c], beta[c], scale)
        g.plan * hats[c]
    end
    Q = _exact_rational
    residual, reference = _sheared_divergence_maxima(hats, g.kvec)
    factor = Q(scale) / length(beta[1])
    residual *= factor
    reference *= factor
    tolerance = Q(st.div_atol) + Q(st.div_rtol) * reference
    residual <= tolerance ||
        throw(ArgumentError("sheared magnetic flux failed its fresh divergence gate"))
    values = map(x -> _from_exact(T, x), (residual, tolerance, reference))
    return ShearedHybridFieldReport{T}(values..., all(isfinite, values))
end

function _sheared_divergence_receipt(st, beta)
    # Each derivative annihilates its own line constant. A direct FFT of
    # that constant can give a nonzero residual equal to its entire scale.
    # Reuse the inactive Laplacian arrays after Ohm's law. The physical
    # field and every nonzero longitudinal mode stay intact.
    reduced = ntuple(Val(3)) do d
        _implicit_em_divergence_lines!(st.work.lapJ[d], beta[d], Val(d))
    end
    return _sheared_modal_receipt(st, reduced)
end

function _sh_pressure_gate(pe, Te)
    # The block refresh tolerance cannot license an unphysical low-density cell.
    admitted = iszero(Te) ? all(iszero, pe) : all(x -> isfinite(x) && x > 0, pe)
    admitted || throw(
        ArgumentError(
            "sheared isothermal pressure must materialize without losing positive pressure",
        ),
    )
    return nothing
end

# Both curls live on the same three-dimensional logical mesh. Keep that
# contract visible at the dispatch to the dimension-specific Maxwell kernels.
function _sheared_curl!(
    out::NTuple{3,Array{T,3}},
    field::NTuple{3,Array{T,3}},
    g::FourierGrid{3,T},
    scratch::NTuple{3,Array{T,3}},
    legacy::Bool,
) where {T}
    return legacy ? curl!(out, field, g) : _implicit_em_curl!(out, field, g, scratch)
end

function _sheared_complete_fields!(
    st,
    beta::NTuple{3,Array{T,3}},
    stored_E,
    legacy::Bool = false,
) where {T}
    f, w, g = st.work.fields, st.work, st.g
    _shear_flux_to_physical!(f.B, beta, st.mesh)
    _shear_covariant!(w.Bcov, f.B, st.mesh)
    # A covector component depending only on its own coordinate has
    # zero curl. Even a uniform Cartesian field can have such a component
    # in the shear basis. Shift it before the FFT of each transverse plane.
    _sheared_curl!(w.curl, w.Bcov, g, w.lapJ, legacy)
    all(a -> all(isfinite, a), w.curl) ||
        throw(ArgumentError("sheared logical current is not finite"))
    _shear_flux_to_physical!(f.J, w.curl, st.mesh)
    pe = f.pe::Array{T,3}
    electron_pressure!(pe, f.n, st.closure)
    _sh_pressure_gate(pe, st.closure.Te)
    pressure = legacy ? pe : _implicit_em_transverse_input!(w.lapJ[1], pe)
    gradient!(w.gradient, pressure, g)
    all(a -> all(isfinite, a), w.gradient) ||
        throw(ArgumentError("sheared pressure gradient is not finite"))
    for I in CartesianIndices(f.pe)
        f.gradp[1][I] = w.gradient[1][I]
        f.gradp[2][I] = _shear_linear(w.gradient[2][I], -st.mesh._s[I[2]], w.gradient[1][I])
        f.gradp[3][I] = w.gradient[3][I]
    end
    foreach(a -> fill!(a, zero(T)), w.lapJ)
    risk = _ohm_field_rows!(f.E, f.ui, f.B, f.J, w.lapJ, f.gradp, f.ninv, zero(T), zero(T))
    all(a -> all(isfinite, a), f.E) || throw(ArgumentError("sheared electric field is not finite"))
    risk &&
        !_ohm_field_resolved(f.E, stored_E) &&
        throw(ArgumentError("sheared Ohm field underflows as a whole"))
    # Current has already materialized into f.J, so reuse curl for the admitted
    # Faraday rate, including at init/endpoint/restore preparation.
    _sheared_faraday!(w.curl, st, legacy)
    return legacy ? _sheared_modal_receipt(st, beta) : _sheared_divergence_receipt(st, beta)
end

function _sheared_faraday!(out, st, legacy)
    _shear_covariant!(st.work.Ecov, st.work.fields.E, st.mesh)
    _sheared_curl!(out, st.work.Ecov, st.g, st.work.lapJ, legacy)
    _faraday_negate!(out)
    all(a -> all(isfinite, a), out) ||
        throw(ArgumentError("sheared magnetic rate is not representable"))
    return nothing
end
