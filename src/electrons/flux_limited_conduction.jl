const _HeatFluxQ = Rational{BigInt}

# The gradient rows are overwritten with fluxes after all their components at
# a cell have been read. The transformed row and summed source stay separate.
struct _FluxLimitedConductionWorkspace{D}
    odd::NTuple{D,Array{_HeatFluxQ,D}}
    nyquist::NTuple{D,Array{_HeatFluxQ,D}}
    channel::Array{_HeatFluxQ,D}
    heat::Array{_HeatFluxQ,D}
    cap_remaining::Array{_HeatFluxQ,D}
end

function _conduction_storage(g::FourierGrid{D}, ::_FluxLimitedTransportClosure) where {D}
    return _FluxLimitedConductionWorkspace{D}(
        ntuple(_ -> zeros(_HeatFluxQ, g.n), D),
        ntuple(_ -> zeros(_HeatFluxQ, g.n), D),
        zeros(_HeatFluxQ, g.n),
        zeros(_HeatFluxQ, g.n),
        zeros(_HeatFluxQ, g.n),
    )
end

_conduction_arrays(w::_FluxLimitedConductionWorkspace) =
    (w.odd..., w.nyquist..., w.channel, w.heat, w.cap_remaining)

_flux_limited_active(c::FluxLimitedConductingElectrons) = !_particle_stored_zero(c.κ)
_flux_limited_active(c::_FieldAlignedFluxLimitedClosure) =
    !_particle_stored_zero(c.κ_parallel) || !_particle_stored_zero(c.κ_perpendicular)

function _validate_field_aligned_direction(c::_FieldAlignedFluxLimitedClosure, B, ::Type)
    c.κ_parallel == c.κ_perpendicular && return nothing
    return _field_aligned_direction!(B)
end

_validate_flux_pressure(pe, ::ElectronClosure) = nothing
function _validate_flux_pressure(pe, closure::_FluxLimitedTransportClosure)
    _flux_limited_active(closure) || return nothing
    any(_particle_stored_zero, pe) &&
        !all(_particle_stored_zero, pe) &&
        throw(
            ArgumentError(
                "active flux-limited conduction requires positive pressure or a wholly cold state",
            ),
        )
    return nothing
end

_validate_conduction_exchange_mass(::ElectronClosure, mass) = nothing
function _validate_conduction_exchange_mass(closure::_FluxLimitedTransportClosure, mass)
    _exact_rational(closure.electron_mass) == _exact_rational(mass) || throw(
        ArgumentError("flux limiting and electron-ion exchange require the same electron mass"),
    )
    return nothing
end

_flux_spitzer(c::FluxLimitedConductingElectrons) = c.conductivity === :spitzer
_flux_spitzer(::FieldAlignedFluxLimitedConductingElectrons) = false
_flux_spitzer(::FieldAlignedSpitzerConductingElectrons) = true

_flux_reference_conductivity(c::FluxLimitedConductingElectrons) = _exact_rational(c.κ)
_flux_reference_conductivity(c::_FieldAlignedFluxLimitedClosure) =
    max(_exact_rational(c.κ_parallel), _exact_rational(c.κ_perpendicular))

function _flux_conductivity_factor(c::_FluxLimitedTransportClosure, κ::_HeatFluxQ)
    squared = κ^2
    return _flux_spitzer(c) ? squared / _exact_rational(c.reference_temperature)^5 : squared
end

function _flux_conductivity_upper(
    c::_FluxLimitedTransportClosure,
    θmax::_HeatFluxQ,
    ::Type{T},
) where {T}
    κ = _flux_reference_conductivity(c)
    _flux_spitzer(c) || return κ
    κ2 = _flux_conductivity_factor(c, κ) * θmax^5
    return iszero(κ2) ? κ2 : _scaled_positive_rational_root(T, κ2, RoundUp)
end

# c2 is the saturation cap squared. Enclose the mobility, using rational
# scales for both roots. Neither a classical flux nor the cap itself has to
# fit the grid's floating-point exponent range.
function _flux_mobility(
    ::Type{T},
    κ::_HeatFluxQ,
    κ2::_HeatFluxQ,
    g2::_HeatFluxQ,
    c2::_HeatFluxQ,
    spitzer::Bool,
    u::_HeatFluxQ,
) where {T}
    k_lo = spitzer ? _scaled_positive_rational_root(T, κ2, RoundDown) : κ
    k_hi = spitzer ? _scaled_positive_rational_root(T, κ2, RoundUp) : κ
    ratio2 = κ2 * g2 / c2
    ratio_lo = _scaled_positive_rational_root(T, ratio2, RoundDown)
    ratio_hi = _scaled_positive_rational_root(T, ratio2, RoundUp)
    lo, hi = k_lo / (1 + ratio_hi), k_hi / (1 + ratio_lo)
    0 < lo <= hi && hi - lo <= 16u * lo ||
        throw(ArgumentError("electron heat mobility accuracy is unresolved at grid precision"))
    lo^2 * g2 <= c2 || throw(ArgumentError("electron heat flux exceeds its local vector cap"))
    return lo
end

_flux_cap_square(cap_coefficient, pressure, θ) = cap_coefficient * _exact_rational(pressure)^2 * θ

function _prepare_isotropic_limited_flux!(
    w::_FluxLimitedConductionWorkspace{D},
    quotient,
    pe,
    κ,
    κ_factor,
    cap_coefficient,
    spitzer,
    u,
    ::Type{T},
    budget,
) where {D,T}
    zeroQ = zero(_HeatFluxQ)
    dissipation = entropy_target = constitutive_fraction = zeroQ
    for I in eachindex(quotient)
        θ = quotient[I]
        g2 = sum(d -> w.odd[d][I]^2 + w.nyquist[d][I]^2, 1:D)
        c2 = _flux_cap_square(cap_coefficient, pe[I], θ)
        w.cap_remaining[I] = c2
        # The gradient rows already contain the exact zero flux in this case.
        iszero(g2) && continue
        κ2 = spitzer ? κ_factor * θ^5 : κ_factor
        a = _flux_mobility(T, κ, κ2, g2, c2, spitzer, u)
        if budget
            dissipation += a * g2
            entropy_target += a * g2 / θ^2
            constitutive_fraction = max(constitutive_fraction, a^2 * g2 / c2)
        end
        for d = 1:D
            w.odd[d][I] *= -a
            w.nyquist[d][I] *= -a
        end
    end
    return dissipation, entropy_target, constitutive_fraction
end

function _prepare_limited_flux!(
    w,
    quotient,
    pe,
    closure::FluxLimitedConductingElectrons,
    B,
    cap_coefficient,
    u,
    T,
    budget,
)
    κ = _exact_rational(closure.κ)
    κ_factor = _flux_conductivity_factor(closure, κ)
    return _prepare_isotropic_limited_flux!(
        w,
        quotient,
        pe,
        κ,
        κ_factor,
        cap_coefficient,
        _flux_spitzer(closure),
        u,
        T,
        budget,
    )
end

function _prepare_limited_flux!(
    w::_FluxLimitedConductionWorkspace{D},
    quotient,
    pe,
    closure::_FieldAlignedFluxLimitedClosure,
    B,
    cap_coefficient,
    u,
    ::Type{T},
    budget,
) where {D,T}
    Q = _HeatFluxQ
    perpendicular = _exact_rational(closure.κ_perpendicular)
    difference = _exact_rational(closure.κ_parallel) - perpendicular
    spitzer = _flux_spitzer(closure)
    if iszero(difference)
        κ_factor = _flux_conductivity_factor(closure, perpendicular)
        return _prepare_isotropic_limited_flux!(
            w,
            quotient,
            pe,
            perpendicular,
            κ_factor,
            cap_coefficient,
            spitzer,
            u,
            T,
            budget,
        )
    end
    zeroQ, oneQ = zero(Q), one(Q)
    scale_coefficient = _flux_conductivity_factor(closure, oneQ)
    dissipation = entropy_target = constitutive_fraction = zeroQ
    for I in eachindex(quotient)
        θ = quotient[I]
        c2 = _flux_cap_square(cap_coefficient, pe[I], θ)
        direction = map(a -> _exact_rational(a[I]), B)
        norm2 = sum(abs2, direction)
        projection = difference * sum(d -> direction[d] * w.odd[d][I], 1:D) / norm2
        # The physical odd flux has three components even in a reduced grid.
        classical = ntuple(3) do d
            resolved = d <= D ? perpendicular * w.odd[d][I] : zeroQ
            resolved + projection * direction[d]
        end
        diagonal = ntuple(D) do d
            _field_aligned_diagonal(direction[d], norm2, perpendicular, difference) * w.nyquist[d][I]
        end
        flux2 = sum(abs2, classical) + sum(abs2, diagonal)
        # Factor the positive temperature scale out of the reference tensor.
        # One mobility bounds all physical and completion channels together.
        factor = if iszero(flux2)
            zeroQ
        else
            scale_square = spitzer ? scale_coefficient * θ^5 : oneQ
            _flux_mobility(T, oneQ, scale_square, flux2, c2, spitzer, u)
        end
        factor2 = factor^2
        transverse2 = sum(d -> classical[d]^2, (D+1):3; init = zeroQ)
        w.cap_remaining[I] = c2 - factor2 * transverse2
        if budget
            quadratic =
                factor * sum(d -> w.odd[d][I] * classical[d] + w.nyquist[d][I] * diagonal[d], 1:D)
            dissipation += quadratic
            entropy_target += quadratic / θ^2
            constitutive_fraction = max(constitutive_fraction, factor2 * flux2 / c2)
        end
        for d = 1:D
            w.odd[d][I] = -factor * classical[d]
            w.nyquist[d][I] = -factor * diagonal[d]
        end
    end
    return dissipation, entropy_target, constitutive_fraction
end

# Returns the same computed source used by both stage and diagnostic callers.
# Extra integrations and reciprocal channels are evaluated only for diagnostics.
function _flux_limited_conduction!(
    exact,
    quotient,
    coefficient,
    closure::_FluxLimitedTransportClosure,
    pe,
    B,
    w::_FluxLimitedConductionWorkspace{D},
    g::FourierGrid{D,T};
    budget::Bool = false,
) where {D,T}
    _require_conduction_quotient(quotient, g)
    Q = _HeatFluxQ
    zeroQ = zero(Q)
    fill!(w.heat, zeroQ)
    θ0 = first(quotient)
    active = _flux_limited_active(closure)
    constant = all(==(θ0), quotient)
    _validate_field_aligned_direction(closure, B, T)
    if !active || constant
        return (
            dissipation = zeroQ,
            entropy_bracket = zeroQ,
            entropy_target = zeroQ,
            entropy_adjoint_target = zeroQ,
            max_constitutive_cap_fraction_squared = zeroQ,
            max_prepared_cap_fraction_squared = zeroQ,
            entropy_domain = !active ? :inactive : iszero(θ0) ? :cold : :positive,
        )
    end
    all(>(0), quotient) ||
        throw(ArgumentError("active nonuniform electron conduction requires positive temperature"))
    SpectralOperators._laplacian_gain(g.kfull)
    for d = 1:D
        _field_aligned_channel!(w.odd[d], quotient, d, false, g)
        _field_aligned_channel!(w.nyquist[d], quotient, d, true, g)
    end
    cap_coefficient = _exact_rational(closure.α)^2 / _exact_rational(closure.electron_mass)
    u = BigInt(1) // (BigInt(1) << precision(T))
    dissipation, entropy_target, constitutive_fraction =
        _prepare_limited_flux!(w, quotient, pe, closure, B, cap_coefficient, u, T, budget)
    for d = 1:D
        _accumulate_flux_channel!(w, w.odd[d], d, false, g)
        iseven(g.n[d]) && _accumulate_flux_channel!(w, w.nyquist[d], d, true, g)
    end
    entropy = sum(I -> w.heat[I] / quotient[I], eachindex(quotient))
    entropy >= 0 || throw(ArgumentError("projected electron conductive source decreases entropy"))
    for I in eachindex(exact, w.heat)
        exact[I] += coefficient * w.heat[I]
    end
    prepared_fraction = entropy_adjoint_target = zeroQ
    if budget
        prepared_fraction = maximum(eachindex(quotient)) do I
            c2 = _flux_cap_square(cap_coefficient, pe[I], quotient[I])
            (c2 - w.cap_remaining[I]) / c2
        end
        reciprocal = inv.(quotient)
        for d = 1:D
            _field_aligned_channel!(w.channel, reciprocal, d, false, g)
            entropy_adjoint_target += sum(I -> w.channel[I] * w.odd[d][I], eachindex(quotient))
            if iseven(g.n[d])
                _field_aligned_channel!(w.channel, reciprocal, d, true, g)
                entropy_adjoint_target +=
                    sum(I -> w.channel[I] * w.nyquist[d][I], eachindex(quotient))
            end
        end
    end
    return (
        dissipation = dissipation,
        entropy_bracket = entropy,
        entropy_target = entropy_target,
        entropy_adjoint_target = entropy_adjoint_target,
        max_constitutive_cap_fraction_squared = constitutive_fraction,
        max_prepared_cap_fraction_squared = prepared_fraction,
        entropy_domain = :positive,
    )
end

function _accumulate_flux_channel!(w, flux, d, nyquist, g)
    _field_aligned_channel!(w.channel, flux, d, nyquist, g; cap_remaining = w.cap_remaining)
    sign = nyquist ? 1 : -1
    for I in eachindex(w.heat, w.channel)
        w.heat[I] += sign * w.channel[I]
    end
    return nothing
end

function _add_transport_conduction!(
    exact,
    quotient,
    coefficient,
    κ,
    pe,
    g,
    closure::_FluxLimitedTransportClosure,
    B,
    work,
)
    _flux_limited_conduction!(exact, quotient, coefficient, closure, pe, B, work, g)
    return nothing
end
