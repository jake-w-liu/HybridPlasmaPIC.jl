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

struct _JointFaceConductionScratch{D}
    samples::NTuple{2,NTuple{D,Array{_HeatFluxQ,D}}}
    outgoing::NTuple{D,Array{_HeatFluxQ,D}}
    limiter::Array{_HeatFluxQ,D}
end

struct _FaceConductionWorkspace{D,J}
    joint::J
    temperature::Array{_HeatFluxQ,D}
    first::Array{_HeatFluxQ,D}
    candidate::Array{_HeatFluxQ,D}
    history::Base.RefValue{Union{Nothing,_FaceConductionHistory}}
    saved_history::Base.RefValue{Union{Nothing,_FaceConductionHistory}}
end

function _conduction_storage(g::FourierGrid{D}, closure::_FaceFluxTransportClosure) where {D}
    D in (1, 2, 3) ||
        throw(ArgumentError("face flux-limited conduction requires a periodic 1D, 2D or 3D grid"))
    blank() = zeros(_HeatFluxQ, g.n)
    joint = if closure isa JointFaceFluxLimitedConductingElectrons
        directions() = ntuple(_ -> blank(), Val(D))
        _JointFaceConductionScratch((directions(), directions()), directions(), blank())
    else
        nothing
    end
    return _FaceConductionWorkspace(
        joint,
        zeros(_HeatFluxQ, g.n),
        zeros(_HeatFluxQ, g.n),
        zeros(_HeatFluxQ, g.n),
        Ref{Union{Nothing,_FaceConductionHistory}}(nothing),
        Ref{Union{Nothing,_FaceConductionHistory}}(nothing),
    )
end

_joint_face_arrays(::Nothing) = ()
_joint_face_arrays(w::_JointFaceConductionScratch) =
    (w.samples[1]..., w.samples[2]..., w.outgoing..., w.limiter)

_conduction_arrays(w::_FaceConductionWorkspace) =
    (w.temperature, w.first, w.candidate, _joint_face_arrays(w.joint)...)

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
_face_conduction_active(c::JointFaceFluxLimitedConductingElectrons) = !iszero(c.κ_parallel)

_face_conduction_gamma_minus_one(c, ::Type{T}) where {T} = _exact_rational(T(c.γ)) - 1

function _face_conduction_decay(c, nmin, g::FourierGrid{D,T}) where {D,T}
    # A full B/p subcycle contains two conductive maps of width h/2.
    # In each direction there are at most two unsaturated face weights.
    metric = sum(dx -> inv(_exact_rational(dx)^2), g.dx)
    return _face_conduction_gamma_minus_one(c, T) * _exact_rational(c.κ) * metric /
           _exact_rational(nmin)
end

_face_exact(x::_HeatFluxQ) = x
_face_exact(x) = _exact_rational(x)
# A quotient has its own divisor in every cell or face, and exact sums of quotients therefore grow
# with each term. Temperatures, fluxes and limits keep 128 bits and are exact from there on, so
# that both cells of a face take the same transfer. Rounding toward zero keeps every bound.
_face_short(x::_HeatFluxQ) = _round_significant(x, 128; down = true)

function _face_euler!(
    out,
    input,
    density,
    work::_FaceConductionWorkspace{D},
    spacing,
    κ,
    cap_coefficient,
    scale,
    ::Type{T},
) where {D,T}
    temperature = work.temperature
    for i in eachindex(out, input, density)
        pressure = _face_exact(input[i])
        temperature[i] = _face_short(pressure / _exact_rational(density[i]))
        out[i] = pressure
    end

    # Each positively oriented face appears once. On a two-cell axis the
    # interior and periodic faces have the same endpoints but are distinct.
    peak = zero(_HeatFluxQ)
    cells = CartesianIndices(out)
    for axis = 1:D
        count = size(out, axis)
        count == 1 && continue
        dx = spacing[axis]
        mobility = κ / dx
        row_scale = scale / dx
        neighbor = CartesianIndex(ntuple(d -> Int(d == axis), Val(D)))
        seam = CartesianIndex(ntuple(d -> d == axis ? count - 1 : 0, Val(D)))
        for i in cells
            j = i[axis] == count ? i - seam : i + neighbor
            delta = temperature[i] - temperature[j]
            iszero(delta) && continue
            hot = delta > 0 ? i : j
            ph = _face_exact(input[hot])
            cap_squared = cap_coefficient * ph^2 * temperature[hot]
            cap = _scaled_positive_rational_root(T, cap_squared, RoundDown)
            classical = mobility * delta
            share = classical / (cap + abs(classical))
            flux = _face_short(share * cap)
            # A maximum does not grow with the number of faces, so its ratio stays exact. The
            # transferred flux is this one rounded down.
            fraction = share^2 * (cap^2 / cap_squared)
            fraction < 1 || error("face-conduction flux exceeded its hot-donor cap")
            peak = max(peak, fraction)
            # Both cells use the same exact transfer before final pressure storage.
            transfer = row_scale * flux
            out[i] -= transfer
            out[j] += transfer
        end
    end
    return peak
end

function _face_conduction_euler!(
    out,
    input,
    density,
    work,
    spacing,
    c::FaceFluxLimitedConductingElectrons,
    B,
    cap_coefficient,
    scale,
    ::Type{T},
) where {T}
    return _face_euler!(
        out,
        input,
        density,
        work,
        spacing,
        _exact_rational(c.κ),
        cap_coefficient,
        scale,
        T,
    )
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
function _face_conduction_half!(
    st,
    h,
    c::_FaceFluxTransportClosure,
    g::FourierGrid{D,T},
) where {D,T}
    pe, n, work = st.fields.pe, st.fn, st.pressure_work.conduction
    spacing = map(_exact_rational, g.dx)
    gamma_minus_one = _face_conduction_gamma_minus_one(c, T)
    cap_coefficient = _exact_rational(c.α)^2 / _exact_rational(c.electron_mass)
    scale = _exact_rational(h) * gamma_minus_one / 2
    B = st.fields.B
    peak_first =
        _face_conduction_euler!(work.first, pe, n, work, spacing, c, B, cap_coefficient, scale, T)
    peak_second = _face_conduction_euler!(
        work.candidate,
        work.first,
        n,
        work,
        spacing,
        c,
        B,
        cap_coefficient,
        scale,
        T,
    )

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
        old > 0 &&
            iszero(value) &&
            error("face conduction lost a previously positive stored pressure")
        had_cold |= iszero(old)
        has_cold |= iszero(value)
        warmed += iszero(old) && !iszero(value)
        candidate[i] = value
        energy += _exact_rational(value) - old
    end
    thermal_weight = prod(spacing) / gamma_minus_one
    finite_entropy = !had_cold && !has_cold
    lo, hi =
        finite_entropy ? _represented_face_entropy(pe, candidate, n) :
        (zero(_HeatFluxQ), zero(_HeatFluxQ))
    receipt = _FaceConductionReceipt(
        thermal_weight * energy,
        thermal_weight * lo,
        thermal_weight * hi,
        max(peak_first, peak_second),
        1,
        Int(finite_entropy),
        Int(finite_entropy && hi < 0),
        Int(finite_entropy && lo < 0 <= hi),
        Int(had_cold && !has_cold),
        warmed,
    )
    copyto!(pe, candidate)
    return receipt
end

function _validate_face_receipt(receipt, active)
    receipt isa _FaceConductionReceipt || throw(ArgumentError("invalid face-conduction receipt"))
    all(
            isfinite,
            (
                receipt.storage_energy,
                receipt.entropy_lower,
                receipt.entropy_upper,
                receipt.cap_fraction_squared,
            ),
        ) &&
        receipt.entropy_lower <= receipt.entropy_upper &&
        0 <= receipt.cap_fraction_squared < 1 ||
        throw(ArgumentError("invalid face-conduction energy, entropy or cap receipt"))
    0 <= receipt.finite_entropy_maps <= receipt.maps &&
        0 <= receipt.cold_to_positive_maps <= receipt.maps - receipt.finite_entropy_maps &&
        0 <= receipt.negative_entropy_maps <= receipt.finite_entropy_maps &&
        0 <=
        receipt.unresolved_entropy_maps <=
        receipt.finite_entropy_maps - receipt.negative_entropy_maps &&
        receipt.warmed_cells >= receipt.cold_to_positive_maps &&
        (receipt.finite_entropy_maps < receipt.maps || iszero(receipt.warmed_cells)) ||
        throw(ArgumentError("invalid face-conduction map or warming counts"))
    iseven(receipt.maps) ||
        throw(ArgumentError("face conduction must record two maps per subcycle"))
    if !active || iszero(receipt.maps)
        receipt.maps == 0 &&
            receipt.warmed_cells == 0 &&
            iszero(receipt.storage_energy) &&
            iszero(receipt.cap_fraction_squared) ||
            throw(ArgumentError("empty face-conduction history carries nonzero work"))
    end
    if iszero(receipt.finite_entropy_maps)
        iszero(receipt.entropy_lower) && iszero(receipt.entropy_upper) ||
            throw(ArgumentError("face-conduction history lacks a finite entropy domain"))
    else
        # Negative maps have upper < 0, unresolved maps have lower < 0 <= upper,
        # and every other finite map has lower >= 0.
        negative = receipt.negative_entropy_maps
        uncertain = negative + receipt.unresolved_entropy_maps
        (negative > 0 || receipt.entropy_upper >= 0) &&
            (negative < receipt.finite_entropy_maps || receipt.entropy_upper < 0) &&
            (uncertain > 0 || receipt.entropy_lower >= 0) &&
            (uncertain < receipt.finite_entropy_maps || receipt.entropy_lower < 0) ||
            throw(ArgumentError("face-conduction entropy bounds disagree with the map counts"))
    end
    return nothing
end

function _validate_face_history(history, step, closure)
    history isa _FaceConductionHistory && history.step == step >= 0 ||
        throw(ArgumentError("face-conduction history must match the accepted step"))
    active = _face_conduction_active(closure)
    _validate_face_receipt(history.last, active)
    _validate_face_receipt(history.cumulative, active)
    if iszero(step)
        iszero(history.last.maps) && iszero(history.cumulative.maps) ||
            throw(ArgumentError("unstepped face conduction has no thermal maps"))
    elseif active
        last, total = history.last, history.cumulative
        prior_maps = total.maps - last.maps
        last.maps >= 2 &&
            prior_maps ÷ 2 >= step - 1 &&
            last.cap_fraction_squared <= total.cap_fraction_squared ||
            throw(ArgumentError("inconsistent face-conduction cumulative history"))
        if step == 1
            all(
                f -> getfield(history.last, f) == getfield(history.cumulative, f),
                fieldnames(_FaceConductionReceipt),
            ) || throw(
                ArgumentError("first face-conduction receipt must equal its cumulative history"),
            )
        else
            # Each earlier step also had at least one pair of maps. The remaining
            # counts and entropy bounds must describe just those earlier maps.
            # The cap is a maximum, so only its cumulative upper bound is known.
            prior = _FaceConductionReceipt(
                total.storage_energy - last.storage_energy,
                total.entropy_lower - last.entropy_lower,
                total.entropy_upper - last.entropy_upper,
                total.cap_fraction_squared,
                prior_maps,
                total.finite_entropy_maps - last.finite_entropy_maps,
                total.negative_entropy_maps - last.negative_entropy_maps,
                total.unresolved_entropy_maps - last.unresolved_entropy_maps,
                total.cold_to_positive_maps - last.cold_to_positive_maps,
                total.warmed_cells - last.warmed_cells,
            )
            _validate_face_receipt(prior, active)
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
        remaining_cold_maps = receipt.maps - receipt.finite_entropy_maps -
                              receipt.cold_to_positive_maps,
        warmed_cells = receipt.warmed_cells,
    )
end
