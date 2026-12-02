struct _FaceConductionReceipt
    storage_energy::_HeatFluxQ
    entropy_lower::_HeatFluxQ
    entropy_upper::_HeatFluxQ
    cap_fraction_squared::_HeatFluxQ
    maps::Int
    finite_entropy_maps::Int
    negative_entropy_maps::Int
    unresolved_entropy_maps::Int
    cold_to_positive_maps::Int
    warmed_cells::Int
end

function _FaceConductionReceipt()
    z = zero(_HeatFluxQ)
    return _FaceConductionReceipt(z, z, z, z, 0, 0, 0, 0, 0, 0)
end

function _add_face_conduction(a::_FaceConductionReceipt, b::_FaceConductionReceipt)
    return _FaceConductionReceipt(
        a.storage_energy + b.storage_energy,
        a.entropy_lower + b.entropy_lower,
        a.entropy_upper + b.entropy_upper,
        max(a.cap_fraction_squared, b.cap_fraction_squared),
        Base.checked_add(a.maps, b.maps),
        Base.checked_add(a.finite_entropy_maps, b.finite_entropy_maps),
        Base.checked_add(a.negative_entropy_maps, b.negative_entropy_maps),
        Base.checked_add(a.unresolved_entropy_maps, b.unresolved_entropy_maps),
        Base.checked_add(a.cold_to_positive_maps, b.cold_to_positive_maps),
        Base.checked_add(a.warmed_cells, b.warmed_cells),
    )
end

struct _FaceConductionHistory
    step::Int
    last::_FaceConductionReceipt
    cumulative::_FaceConductionReceipt
end

struct _FaceConductionWorkspace
    temperature::Vector{_HeatFluxQ}
    flux::Vector{_HeatFluxQ}
    first::Vector{_HeatFluxQ}
    candidate::Vector{_HeatFluxQ}
    history::Base.RefValue{Union{Nothing,_FaceConductionHistory}}
    saved_history::Base.RefValue{Union{Nothing,_FaceConductionHistory}}
end

function _conduction_storage(g::FourierGrid{D}, ::FaceFluxLimitedConductingElectrons) where {D}
    D == 1 || throw(ArgumentError("face flux-limited conduction requires a periodic 1D grid"))
    return _FaceConductionWorkspace(
        zeros(_HeatFluxQ, g.n), zeros(_HeatFluxQ, g.n),
        zeros(_HeatFluxQ, g.n), zeros(_HeatFluxQ, g.n),
        Ref{Union{Nothing,_FaceConductionHistory}}(nothing),
        Ref{Union{Nothing,_FaceConductionHistory}}(nothing),
    )
end

_conduction_arrays(w::_FaceConductionWorkspace) =
    (w.temperature, w.flux, w.first, w.candidate)

_save_face_conduction_history!(work) = nothing
function _save_face_conduction_history!(w::_FaceConductionWorkspace)
    w.saved_history[] = w.history[]
    return nothing
end

_restore_face_conduction_history!(work) = nothing
function _restore_face_conduction_history!(w::_FaceConductionWorkspace)
    w.history[] = w.saved_history[]
    return nothing
end

_face_conduction_history(st) = st.pressure_work.conduction.history[]
_face_conduction_active(c::FaceFluxLimitedConductingElectrons) = !iszero(c.κ)

_face_conduction_gamma_minus_one(c, ::Type{T}) where {T} = _exact_rational(T(c.γ)) - 1

function _face_conduction_decay(c, nmin, g::FourierGrid{1,T}) where {T}
    # A full B/p subcycle contains two conductive maps of width h/2.
    # Each forward Euler row has at most two unsaturated face weights.
    return _face_conduction_gamma_minus_one(c, T) * _exact_rational(c.κ) /
           (_exact_rational(nmin) * _exact_rational(only(g.dx))^2)
end

_face_exact(x::_HeatFluxQ) = x
_face_exact(x) = _exact_rational(x)

function _prepare_face_flux!(
    work::_FaceConductionWorkspace, pressure, density, dx, κ, cap_coefficient, ::Type{T},
) where {T}
    temperature, flux = work.temperature, work.flux
    for i in eachindex(pressure, density)
        temperature[i] = _face_exact(pressure[i]) / _exact_rational(density[i])
    end
    peak = zero(_HeatFluxQ)
    for i in eachindex(flux)
        right = i == length(flux) ? 1 : i + 1
        delta = temperature[i] - temperature[right]
        if iszero(delta)
            flux[i] = zero(_HeatFluxQ)
            continue
        end
        hot = delta > 0 ? i : right
        ph = _face_exact(pressure[hot])
        cap_squared = cap_coefficient * ph^2 * temperature[hot]
        cap = _scaled_positive_rational_root(T, cap_squared, RoundDown)
        classical = κ * delta / dx
        face = classical * cap / (cap + abs(classical))
        flux[i] = face
        fraction = face^2 / cap_squared
        fraction < 1 || error("face-conduction flux exceeded its hot-donor cap")
        peak = max(peak, fraction)
    end
    return peak
end

function _face_euler!(
    out, input, density, work, dx, κ, cap_coefficient, scale, ::Type{T},
) where {T}
    peak = _prepare_face_flux!(work, input, density, dx, κ, cap_coefficient, T)
    flux = work.flux
    left_flux = last(flux)
    for i in eachindex(out, input)
        q = flux[i]
        out[i] = _face_exact(input[i]) + scale * (left_flux - q)
        left_flux = q
    end
    return peak
end

const _FACE_LOG_TWO = _isothermal_fixed_logarithm_ratio(UInt64(1), UInt64(3))

function _represented_face_entropy(before, after, density)
    lower = upper = zero(_HeatFluxQ)
    for i in eachindex(before, after, density)
        before[i] == after[i] && continue
        old_lo, old_hi, old_scale = _isothermal_fixed_logarithm_bounds(before[i], _FACE_LOG_TWO)
        new_lo, new_hi, new_scale = _isothermal_fixed_logarithm_bounds(after[i], _FACE_LOG_TWO)
        # Fixed logarithm enclosures have one common binary scale. Keep integer
        # differences before weighting by the exact frozen density.
        old_scale == new_scale || error("face-conduction logarithm scales differ")
        n = _exact_rational(density[i])
        lower += n * _exact_binary_scale(BigInt(new_lo) - old_hi, new_scale)
        upper += n * _exact_binary_scale(BigInt(new_hi) - old_lo, new_scale)
    end
    return lower, upper
end

# Advance one actual half map with frozen midpoint density. Both SSPRK2 Euler
# rows operate on exact local fractions; only the final pressure is stored.
function _face_conduction_half!(st, h, c::FaceFluxLimitedConductingElectrons, g::FourierGrid{1,T}) where {T}
    pe, n, work = st.fields.pe, st.fn, st.pressure_work.conduction
    dx = _exact_rational(only(g.dx))
    gamma_minus_one = _face_conduction_gamma_minus_one(c, T)
    κ = _exact_rational(c.κ)
    cap_coefficient = _exact_rational(c.α)^2 / _exact_rational(c.electron_mass)
    scale = _exact_rational(h) * gamma_minus_one / (2dx)
    peak_first = _face_euler!(work.first, pe, n, work, dx, κ, cap_coefficient, scale, T)
    peak_second = _face_euler!(work.candidate, work.first, n, work, dx, κ, cap_coefficient, scale, T)

    candidate = st.pressure_work.ptmp
    energy = zero(_HeatFluxQ)
    had_cold = has_cold = false
    warmed = 0
    for i in eachindex(pe, candidate)
        old = _exact_rational(pe[i])
        ideal = (old + work.candidate[i]) / 2
        ideal >= 0 || error("face conduction produced a negative exact pressure")
        value = ideal == old ? pe[i] : _from_exact(T, ideal)
        isfinite(value) && value >= zero(T) ||
            throw(ArgumentError("face-conduction pressure exceeds the storage range"))
        old > 0 && iszero(value) &&
            error("face conduction lost a previously positive stored pressure")
        had_cold |= iszero(old)
        has_cold |= iszero(value)
        warmed += iszero(old) && !iszero(value)
        candidate[i] = value
        energy += _exact_rational(value) - old
    end
    thermal_weight = dx / gamma_minus_one
    finite_entropy = !had_cold && !has_cold
    lo, hi = finite_entropy ? _represented_face_entropy(pe, candidate, n) :
             (zero(_HeatFluxQ), zero(_HeatFluxQ))
    receipt = _FaceConductionReceipt(
        thermal_weight * energy, thermal_weight * lo, thermal_weight * hi,
        max(peak_first, peak_second), 1, Int(finite_entropy),
        Int(finite_entropy && hi < 0), Int(finite_entropy && lo < 0 <= hi),
        Int(had_cold && !has_cold), warmed,
    )
    copyto!(pe, candidate)
    return receipt
end

function _validate_face_receipt(receipt, active)
    receipt isa _FaceConductionReceipt || throw(ArgumentError("invalid face-conduction receipt"))
    all(isfinite, (
        receipt.storage_energy, receipt.entropy_lower, receipt.entropy_upper,
        receipt.cap_fraction_squared,
    )) && receipt.entropy_lower <= receipt.entropy_upper &&
        0 <= receipt.cap_fraction_squared < 1 ||
        throw(ArgumentError("invalid face-conduction energy, entropy or cap receipt"))
    0 <= receipt.finite_entropy_maps <= receipt.maps &&
        0 <= receipt.cold_to_positive_maps <= receipt.maps - receipt.finite_entropy_maps &&
        0 <= receipt.negative_entropy_maps <= receipt.finite_entropy_maps &&
        0 <= receipt.unresolved_entropy_maps <= receipt.finite_entropy_maps - receipt.negative_entropy_maps &&
        receipt.warmed_cells >= receipt.cold_to_positive_maps ||
        throw(ArgumentError("invalid face-conduction map or warming counts"))
    iseven(receipt.maps) || throw(ArgumentError("face conduction must record two maps per subcycle"))
    if !active || iszero(receipt.maps)
        receipt.maps == 0 && receipt.warmed_cells == 0 &&
            iszero(receipt.storage_energy) && iszero(receipt.cap_fraction_squared) ||
            throw(ArgumentError("empty face-conduction history carries nonzero work"))
    end
    if iszero(receipt.finite_entropy_maps)
        iszero(receipt.entropy_lower) && iszero(receipt.entropy_upper) ||
            throw(ArgumentError("face-conduction history lacks a finite entropy domain"))
    end
    return nothing
end

function _validate_face_history(history, step, closure)
    history isa _FaceConductionHistory && history.step == step ||
        throw(ArgumentError("face-conduction history must match the accepted step"))
    active = _face_conduction_active(closure)
    _validate_face_receipt(history.last, active)
    _validate_face_receipt(history.cumulative, active)
    if iszero(step)
        iszero(history.last.maps) && iszero(history.cumulative.maps) ||
            throw(ArgumentError("unstepped face conduction has no thermal maps"))
    elseif active
        2 <= history.last.maps <= history.cumulative.maps &&
            history.cumulative.maps ÷ 2 >= step &&
            history.last.cap_fraction_squared <= history.cumulative.cap_fraction_squared &&
            history.last.warmed_cells <= history.cumulative.warmed_cells &&
            history.last.finite_entropy_maps <= history.cumulative.finite_entropy_maps &&
            history.last.negative_entropy_maps <= history.cumulative.negative_entropy_maps &&
            history.last.unresolved_entropy_maps <= history.cumulative.unresolved_entropy_maps &&
            history.last.cold_to_positive_maps <= history.cumulative.cold_to_positive_maps ||
            throw(ArgumentError("inconsistent face-conduction cumulative history"))
        if step == 1
            all(f -> getfield(history.last, f) == getfield(history.cumulative, f),
                fieldnames(_FaceConductionReceipt)) ||
                throw(ArgumentError("first face-conduction receipt must equal its cumulative history"))
        end
    end
    return nothing
end

function _face_conduction_diagnostics(receipt)
    return (
        storage_energy = receipt.storage_energy,
        finite_entropy_bounds = (receipt.entropy_lower, receipt.entropy_upper),
        max_cap_fraction_squared = receipt.cap_fraction_squared,
        maps = receipt.maps,
        finite_entropy_maps = receipt.finite_entropy_maps,
        negative_entropy_maps = receipt.negative_entropy_maps,
        unresolved_entropy_maps = receipt.unresolved_entropy_maps,
        cold_to_positive_maps = receipt.cold_to_positive_maps,
        remaining_cold_maps = receipt.maps - receipt.finite_entropy_maps - receipt.cold_to_positive_maps,
        warmed_cells = receipt.warmed_cells,
    )
end
