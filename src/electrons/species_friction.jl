# Friction between the electrons and several ion species.
#
# The electrons, with the mean velocity u_e, pull on the species s with the force density
#
#     F_s = -κ q_s² n_s (u_s - u_e),
#
# because the Coulomb cross section grows with the square of the ion charge. The opposite forces
# act on the electrons. Their sum over all species is the resistive field times the charge density
# n = Σ q_s n_s of the ions, so with Γ = Σ q_s n_s u_s and u_e = (Γ - J)/n it is
#
#     E_R = (κ/n) Σ q_s² n_s (u_s - u_e) = η (J + G),     κ = η n² / P,     P = Σ q_s² n_s,
#     G = (n/P) Σ q_s² n_s u_s - Γ.
#
# This κ makes η the resistivity of ions that move together. G vanishes for equal charges. An ion
# of the species s feels the friction q_s R_s with
#
#     R_s = (n q_s/P) η (J + n u_s - Γ),     Σ q_s n_s R_s = n E_R,
#
# so it is pushed by E - R_s, and the total momentum does not change in any cell. The electrons
# gain the heat
#
#     Σ q_s² n_s κ |u_s - u_e|² = η (|J|² + 2 J·G + S),     S = Σ q_s² n_s |n u_s - Γ|² / P.
#
# The hyperresistive field -ηH ∇²J is no Coulomb friction. It is a part of R_s that is the same for
# all species. Then its work on the electrons is -ηH J·∇²J, whose integral is never negative.
# A single species has G = S = 0 and R = ηJ - ηH ∇²J. With a constant η it needs none of the arrays
# below.
#
# Coulomb collisions have κ = η₁ n/T_e^{3/2}, so η = η₁ Z/T_e^{3/2} with Z = P/n differs from cell to
# cell. The constant η of such a model is zero, and all friction is found here, also for a single
# species. Then `field` and `heat` contain G and S, and `resistivity` contains η.
mutable struct _SpeciesFriction{D,T}
    ratio::Vector{T}                          # q_s in units of the largest charge
    top::T                                    # the largest charge
    drag::T                                   # max(q_s²/m_s) / min(q_s)
    lightness::T                              # max(q_s/m_s)
    density::Vector{Array{T,D}}               # q_s n_s of the last deposited moments
    flux::Vector{NTuple{3,Array{T,D}}}        # q_s n_s u_s
    current::NTuple{3,Array{T,D}}             # Γ
    share::Array{T,D}                         # n q/P for the largest charge q
    field::NTuple{3,Array{T,D}}               # η G
    heat::Array{T,D}                          # η S
    # Components requiring deposit-by-deposit differences in the carried
    # force (low three bits), or zero drift in all components (bit 3).
    drift_mask::Array{UInt8,D}
    # For Coulomb collisions the RK stages supply η later. Keep the few
    # cells whose unscaled S cannot be stored normally until then.
    deferred_heat::Vector{Tuple{Int,Rational{BigInt}}}
    resistivity::Array{T,D}                   # η of Coulomb collisions, empty for a constant η
    recoil::Vector{NTuple{3,Array{T,D}}}      # R_s that belongs to the carried E
    saved::Vector{NTuple{3,Array{T,D}}}
    saved_resistivity::Array{T,D}
    # In constant-resistivity transport, ηG belongs to the carried E when a
    # species joins. Older checkpoints retained only the existing recoils.
    carries_field::Bool
    saved_field::Union{Nothing,NTuple{3,Array{T,D}}}
    viscosity::Union{Nothing,_ElectronViscosity{D,T}}
end

function _SpeciesFriction{D,T}(
    n::NTuple{D,Int};
    field = ntuple(_ -> zeros(T, n), 3),
    recoil = NTuple{3,Array{T,D}}[],
    coulomb = false,
    viscous = false,
) where {D,T}
    vector() = ntuple(_ -> zeros(T, n), 3)
    count = length(recoil)
    return _SpeciesFriction{D,T}(
        T[],
        one(T),
        zero(T),
        zero(T),
        [zeros(T, n) for _ = 1:count],
        [vector() for _ = 1:count],
        vector(),
        zeros(T, n),
        field,
        zeros(T, n),
        zeros(UInt8, n),
        Tuple{Int,Rational{BigInt}}[],
        zeros(T, coulomb ? n : ntuple(_ -> 0, D)),
        recoil,
        NTuple{3,Array{T,D}}[],
        zeros(T, coulomb ? n : ntuple(_ -> 0, D)),
        false,
        nothing,
        viscous ? _ElectronViscosity{D,T}(n) : nothing,
    )
end

function _friction_species_scales(species)
    top = maximum(ps -> ps.q, species)
    drag = maximum(ps -> ps.q / ps.m * ps.q, species) / minimum(ps -> ps.q, species)
    lightness = maximum(ps -> ps.q / ps.m, species)
    return (; top, drag, lightness)
end

function _set_friction_species!(
    w::_SpeciesFriction{D,T},
    species,
    scales = _friction_species_scales(species),
) where {D,T}
    w.top, w.drag, w.lightness = scales.top, scales.drag, scales.lightness
    w.ratio = T[ps.q / w.top for ps in species]
    return nothing
end

# A trial can change the species count or their charge and mass. Keep the
# accepted rates and vectors intact until publication. Only the outer vectors
# resize. The ordinary pressure transaction protects the shared grid values.
function _friction_layout(w::_SpeciesFriction{D,T}) where {D,T}
    return _SpeciesFriction{D,T}(
        w.ratio,
        w.top,
        w.drag,
        w.lightness,
        copy(w.density),
        copy(w.flux),
        w.current,
        w.share,
        w.field,
        w.heat,
        w.drift_mask,
        w.deferred_heat,
        w.resistivity,
        copy(w.recoil),
        copy(w.saved),
        w.saved_resistivity,
        w.carries_field,
        w.saved_field,
        w.viscosity,
    )
end

# Storage for the friction of these populations. A species that joins starts with the friction of
# ions that move with the others, because its velocity at the time of the carried E is unknown.
function _prepare_friction!(st, ps; replace = false)
    st.friction = _prepared_friction(st, st.friction, ps; replace)
    return nothing
end
_carries_friction_field(model) = _transports_electrons(model.closure) && !iszero(model.η)
# Whether this many species need friction of their own.
_rubs(model::HybridModel, ::Type{T}, count) where {T} = count > 1 && _has_resistive_field(model, T)
_rubs(model::CoulombHybridModel, ::Type{T}, count) where {T} = count > 0
function _prepared_friction(st, friction, ps::ParticleSet{D,T}; replace = false) where {D,T}
    _rubs(st.model, T, 1) || return nothing
    # The moments of a single population count particles, and those of a collection count charges.
    isone(ps.q) || throw(
        ArgumentError("Coulomb resistivity needs a collection for ions with a charge other than 1"),
    )
    return _prepared_friction(st, friction, [ps]; replace)
end
function _prepared_friction(
    st,
    friction,
    species::AbstractVector{<:ParticleSet{D,T}};
    replace = false,
) where {D,T}
    count = length(species)
    _rubs(st.model, T, count) || return nothing
    coulomb = st.model isa CoulombHybridModel
    viscous = !iszero(_viscosity(st.model))
    scales = _friction_species_scales(species)
    if friction === nothing
        w = _SpeciesFriction{D,T}(st.g.n; coulomb, viscous)
        # A preceding single population has G = 0.
        w.carries_field = _carries_friction_field(st.model)
    else
        if length(friction.recoil) == length(friction.ratio) == count &&
           viscous == (friction.viscosity !== nothing) &&
           friction.top == scales.top &&
           friction.drag == scales.drag &&
           friction.lightness == scales.lightness &&
           all(p -> p[1].q / scales.top == p[2], zip(species, friction.ratio))
            return friction
        end
        w = _friction_layout(friction)
    end
    # A restore replaces the model, even in an initialized destination.
    # The stress and heat scratch must follow the new viscosity.
    if viscous != (w.viscosity !== nothing)
        w.viscosity = viscous ? _ElectronViscosity{D,T}(st.g.n) : nothing
    end
    _set_friction_species!(w, species, scales)
    if count > length(w.recoil)
        if coulomb && !isempty(w.recoil)
            foreach(copyto!, st.Escr, first(w.recoil))
        else
            _resistive_field!(st.Escr, st, st.model.closure)
            if !replace && friction !== nothing && _carries_friction_field(st.model)
                friction.carries_field || throw(
                    ArgumentError(
                        "this older transport checkpoint lacks the friction field for new ions; " *
                        "step the saved populations once or call init! before adding species",
                    ),
                )
                foreach((a, b) -> a .-= b, st.Escr, friction.field)
            end
        end
        for _ = (length(w.recoil)+1):count
            push!(w.density, zeros(T, st.g.n))
            push!(w.flux, ntuple(_ -> zeros(T, st.g.n), 3))
            push!(w.recoil, map(copy, st.Escr))
            push!(w.saved, map(copy, st.Escr))
        end
    end
    for a in (w.density, w.flux, w.recoil, w.saved)
        resize!(a, count)
    end
    return w
end

# ηJ - ηH ∇²J of the carried Ohm's law. Transport closures keep the field without it.
function _resistive_field!(out, st, ::ElectronClosure)
    f, T = st.fields, eltype(st.fields.n)
    η, ηH = T(st.model.η), T(st.model.ηH)
    for c = 1:3
        if iszero(ηH)
            @. out[c] = η * f.J[c]
        else
            @. out[c] = η * f.J[c] - ηH * f.lapJ[c]
        end
    end
    return out
end
function _resistive_field!(out, st, ::_ScalarTransportClosure)
    for c = 1:3
        @. out[c] = st.fields.E[c] - st.pressure_work.Eforce[c]
    end
    return out
end

# `charge` turns the density into the density of charge.
_keep_species_moments!(::Nothing, s, density, flux, charge) = nothing
function _keep_species_moments!(w::_SpeciesFriction, s, density, flux, charge)
    w.density[s] .= charge .* density
    foreach((a, b) -> a .= charge .* b, w.flux[s], flux)
    return nothing
end

# The same sums over several deposits, such as the substeps of an implicit step.
_zero_species_moments!(::Nothing) = nothing
function _zero_species_moments!(w::_SpeciesFriction{D,T}) where {D,T}
    foreach(a -> fill!(a, zero(T)), w.density)
    foreach(flux -> foreach(a -> fill!(a, zero(T)), flux), w.flux)
    return nothing
end
_add_species_moments!(::Nothing, s, density, flux, charge) = nothing
function _add_species_moments!(w::_SpeciesFriction, s, density, flux, charge)
    w.density[s] .+= charge .* density
    foreach((a, b) -> a .+= charge .* b, w.flux[s], flux)
    return nothing
end

@inline _vector_at(field::NTuple{3}, I) = (field[1][I], field[2][I], field[3][I])

# n u_s - Γ, with f = density * u_s. A shared velocity gives n*f == density*Γ
# even when f/density cannot be stored. Dividing before subtraction can turn
# this exact zero into a force and heat, both multiplied by the resistivity.
@inline function _species_slip(n, flux, density::T, Γ) where {T}
    density > 0 || return (zero(T), zero(T), zero(T))
    n == density && return flux .- Γ
    # Test all three ordinary components together so the independent
    # divisions can run together. Preserve the rounding of resolved drifts.
    velocity = flux ./ density
    slip = n .* velocity .- Γ
    ordinary = map(flux, velocity, slip, Γ) do f, u, x, g
        iszero(f) | ((abs(x) > 2eps(T) * abs(g)) & isfinite(x) & (abs(u) >= floatmin(T)))
    end
    all(ordinary) && return slip
    return map(flux, Γ, slip, ordinary) do f, g, x, keep
        keep ? x : _cancelled_species_slip(n, f, density, g, x)
    end
end

@inline function _cancelled_species_slip(n, f, density::T, g, slip) where {T}
    if T === Float32
        # Both products of two Float32 numbers are exact in Float64.
        return T((Float64(n) * f - Float64(density) * g) / density)
    end
    # Form n*f - density*g with the rounding error of the second product.
    # At comparable scales its low bits can lie two significands below it.
    p = density * g
    det = fma(n, f, -p) + fma(-density, g, p)
    if isfinite(det) && max(abs(p), abs(det)) > floatmin(T) / eps(T)^2
        return det / density
    end
    return _species_slip_range(n, f, density, g, slip)
end

@noinline function _species_slip_range(n, f, density::T, g, slip) where {T}
    Q = _exact_rational
    all(isfinite, (n, f, density, g)) || return slip
    return _from_exact(T, Q(n) * Q(f) / Q(density) - Q(g))
end

# A lone charged population has n q_s/P = 1. An empty species can change
# the charge scale, so the product of the rounded factors can miss one.
@inline function _species_part(w, I, n, density, ratio)
    part = ratio * w.share[I]
    if !isone(part) && density[I] == n && n > 0
        for other in w.density
            other === density || iszero(other[I]) || return part
        end
        return one(part)
    end
    return part
end

# The η by which `field` and `heat` are multiplied when the moments are mixed.
_mixed_resistivity(model::HybridModel) = model.η
_mixed_resistivity(model::CoulombHybridModel) = 1.0

# η G and η S of the moments that were deposited last.
_mix_friction!(::Nothing, η) = nothing
function _mix_friction!(w::_SpeciesFriction{D,T}, resistivity) where {D,T}
    η = T(resistivity)
    isempty(w.deferred_heat) || empty!(w.deferred_heat)
    tolerance = (length(w.ratio) + 2) * eps(T)
    @inbounds for I in eachindex(w.share)
        n = P = zero(T)
        Γ = Π = (zero(T), zero(T), zero(T))
        for (ratio, density, flux) in zip(w.ratio, w.density, w.flux)
            moved = _vector_at(flux, I)
            n += density[I]
            P += ratio * density[I]
            Γ = Γ .+ moved
            Π = Π .+ ratio .* moved
        end
        share = P > 0 ? n / P : zero(T)
        spread = zero(T)
        replay = false
        largest = (zero(T), zero(T), zero(T))
        for (ratio, density, flux) in zip(w.ratio, w.density, w.flux)
            slip = _species_slip(n, _vector_at(flux, I), density[I], Γ)
            largest = max.(largest, abs.(slip))
            weight = ratio * density[I]
            square = sum(abs2, slip)
            term = weight * square
            spread += term
            if weight < floatmin(T) || square < floatmin(T) || term < floatmin(T)
                replay |= density[I] > 0 && !all(iszero, slip)
            end
        end
        w.share[I] = share
        for c = 1:3
            w.current[c][I] = Γ[c]
            # G is a weighted mean of the same slips.
            w.field[c][I] = iszero(largest[c]) ? zero(T) : η * (share * Π[c] - Γ[c])
        end
        close = (largest .> zero(T)) .& (largest .<= tolerance .* abs.(Γ))
        if any(close)
            mask = UInt8(close[1]) | (UInt8(close[2]) << 1) | (UInt8(close[3]) << 2)
            spread, replay = _close_friction!(w, I, n, P, Γ, η, mask)
        else
            w.drift_mask[I] = ifelse(all(iszero, largest), 0x08, 0x00)
        end
        mean = P > 0 ? spread / P : zero(T)
        heat = η * mean
        if replay || !isfinite(heat) || (spread > 0 && mean < floatmin(T))
            heat = _complete_friction_heat(w, I, n, Γ, η, heat)
        end
        w.heat[I] = heat
    end
    return nothing
end

# Even exact cross products against n and Γ can give a spurious drift if
# either sum has rounded. For a nearly co-moving component evaluate
# Σ_j (d_j f_s - d_s f_j)/d_s from the deposits. This also recovers a real
# one-spacing difference lost from Γ. Apply this same rule to heat and force.
@noinline function _close_slip(w, I, n::T, Γ, density, flux, mask) where {T}
    d = density[I]
    d > 0 || return (zero(T), zero(T), zero(T))
    moved = _vector_at(flux, I)
    native = _species_slip(n, moved, d, Γ)
    return ntuple(3) do c
        iszero(mask & (0x01 << (c - 1))) && return native[c]
        total = zero(T)
        for (other, other_flux) in zip(w.density, w.flux)
            other === density && continue
            other[I] > 0 || continue
            f, g = moved[c], other_flux[c][I]
            total += d == other[I] ? f - g : _cancelled_species_slip(other[I], f, d, g, native[c])
        end
        return total
    end
end

@inline function _mixed_slip(w, I, n::T, Γ, density, flux) where {T}
    mask = w.drift_mask[I]
    mask == 0x08 && return (zero(T), zero(T), zero(T))
    iszero(mask) && return _species_slip(n, _vector_at(flux, I), density[I], Γ)
    return _close_slip(w, I, n, Γ, density, flux, mask)
end

@noinline function _close_friction!(w, I, n, P, Γ, η::T, mask) where {T}
    spread = zero(T)
    replay = false
    common = true
    mean = (zero(T), zero(T), zero(T))
    # Subtract a common charge from the weights in G. Its contribution
    # vanishes because the charge-weighted sum of the slips is zero.
    least = one(T)
    for (ratio, density) in zip(w.ratio, w.density)
        density[I] > 0 && (least = min(least, ratio))
    end
    for (ratio, density, flux) in zip(w.ratio, w.density, w.flux)
        d = density[I]
        d > 0 || continue
        slip = _close_slip(w, I, n, Γ, density, flux, mask)
        common &= all(iszero, slip)
        weight = ratio * d
        fraction = P > 0 ? (ratio - least) * d / P : zero(T)
        mean = mean .+ fraction .* slip
        square = sum(abs2, slip)
        term = weight * square
        spread += term
        if weight < floatmin(T) || square < floatmin(T) || term < floatmin(T)
            replay |= !all(iszero, slip)
        end
    end
    for c = 1:3
        iszero(mask & (0x01 << (c - 1))) || (w.field[c][I] = η * mean[c])
    end
    w.drift_mask[I] = common ? 0x08 : mask
    return spread, replay
end

# The square, its weighted sum and the mean may each lie outside the
# grid's range even when η S is normal. Keep the same represented slips
# as the ion recoil, and round the complete positive sum just once.
@noinline function _complete_friction_heat(w, I, n, Γ, η::T, native) where {T}
    Q = _exact_rational
    isfinite(η) || return native
    P = spread = zero(Rational{BigInt})
    for (ratio, density, flux) in zip(w.ratio, w.density, w.flux)
        slip = _mixed_slip(w, I, n, Γ, density, flux)
        isfinite(ratio) && isfinite(density[I]) && all(isfinite, slip) || return native
        weight = Q(ratio) * Q(density[I])
        P += weight
        spread += weight * sum(x -> Q(x)^2, slip)
    end
    P > 0 || return native
    value = Q(η) * spread / P
    heat = _from_exact(T, value)
    if !isempty(w.resistivity) && !iszero(value) && !(floatmin(T) <= heat < T(Inf))
        push!(w.deferred_heat, (I, value))
        return zero(T)
    end
    return heat
end

# η of Coulomb collisions for the mixed moments, the charge density n and the electron pressure p.
# Call this before the functions below whenever one of them has changed.
_find_resistivity!(st, n, p) = _find_resistivity!(st.friction, st.model, n, p)
_find_resistivity!(friction, model, n, p) = nothing
function _find_resistivity!(w::_SpeciesFriction{D,T}, model::CoulombHybridModel, n, p) where {D,T}
    c, coefficient, floor = model.closure, T(model.resistivity), T(model.nfloor)
    if _particle_stored_zero(coefficient)
        # A reinitialization can turn off the resistivity while retaining viscosity.
        fill!(w.resistivity, zero(T))
        return nothing
    end
    unit = coefficient * w.top
    @inbounds for I in eachindex(w.resistivity)
        Te =
            _transports_electrons(c) ? p[I] / n[I] : _closure_temperature_probe(c, max(n[I], floor))
        # A cell without ions counts as one with the largest charge.
        share = w.share[I]
        Z = share > 0 ? unit / share : unit
        power = Te > 0 ? Te * sqrt(Te) : zero(T)
        η = Z / power
        ordinary =
            (floatmin(T) < unit < floatmax(T)) &
            (floatmin(T) < Z < floatmax(T)) &
            (floatmin(T) < power < floatmax(T)) &
            (floatmin(T) < η < floatmax(T) / 2)
        # Keep the normal loop vectorizable. Revisit only flagged cells.
        w.resistivity[I] = ifelse(ordinary, η, T(NaN))
    end
    all(isfinite, w.resistivity) && return nothing
    previous = 0
    for I in eachindex(w.resistivity)
        isfinite(w.resistivity[I]) && continue
        # Reuse the last expensive power and square root only for identical
        # stored inputs, including the pressure in a transport stage.
        if previous != 0 &&
           w.share[I] === w.share[previous] &&
           n[I] === n[previous] &&
           (!_transports_electrons(c) || p[I] === p[previous])
            w.resistivity[I] = w.resistivity[previous]
            continue
        end
        w.resistivity[I] =
            _coulomb_resistivity_from_factors(coefficient, w.top, w.share[I], c, n[I], p[I], floor)
        previous = I
    end
    return nothing
end

# Neither η₁ times the largest charge nor T_e^(3/2) has to fit on the grid.
# Form η² from the original factors and round only its square root.
@noinline function _coulomb_resistivity_from_factors(
    coefficient::T,
    top,
    share,
    c,
    n,
    p,
    floor,
) where {T}
    Q = _exact_rational
    # Use the actual pressure and density of a transport stage, even if
    # their quotient is itself outside the normal range.
    energy = _transports_electrons(c) ? p : _closure_temperature(c, max(n, floor))
    density = _transports_electrons(c) ? n : one(T)
    isfinite(energy) &&
        _stored_positive(energy) &&
        isfinite(density) &&
        _stored_positive(density) || throw(
        ArgumentError("Coulomb resistivity requires a positive electron temperature in each cell"),
    )
    temperature = Q(energy) / Q(density)
    weighted = Q(coefficient) * Q(top)
    share > 0 && (weighted /= Q(share))
    η = _sqrt_from_exact(T, weighted^2 / temperature^3)
    isfinite(η) || throw(ArgumentError("Coulomb resistivity exceeds the grid range"))
    return η
end

# The field that the friction adds to a law whose resistivity is the constant one of the model.
_add_friction_field!(E, J, ::Nothing) = nothing
function _add_friction_field!(E, J, w::_SpeciesFriction)
    for c = 1:3
        if isempty(w.resistivity)
            E[c] .+= w.field[c]
        else
            E[c] .+= w.resistivity .* (J[c] .+ w.field[c])
        end
    end
    return nothing
end

# The rate of the electron pressure that belongs to η (2 J·G + S). The heat η|J|² of a constant η has
# its own term.
_add_friction_heating!(rate, J, γ, ::Nothing) = nothing
function _add_friction_heating!(rate, J, γ, w::_SpeciesFriction)
    G, η = w.field, w.resistivity
    if isempty(η)
        @. rate += (γ - 1) * (2 * (J[1] * G[1] + J[2] * G[2] + J[3] * G[3]) + w.heat)
    else
        corrected = isempty(w.deferred_heat) ? nothing : _deferred_friction_rates(rate, J, γ, w)
        @. rate +=
            (γ - 1) *
            η *
            (
                J[1] * (J[1] + 2 * G[1]) +
                J[2] * (J[2] + 2 * G[2]) +
                J[3] * (J[3] + 2 * G[3]) +
                w.heat
            )
        if corrected !== nothing
            for (I, value) in corrected
                rate[I] = value
            end
        end
    end
    _add_viscous_heating!(rate, γ, w.viscosity)
    return nothing
end

@noinline function _deferred_friction_rates(rate, J, γ, w)
    Q = _exact_rational
    return map(w.deferred_heat) do (I, S)
        j = map(Q, _vector_at(J, I))
        g = map(Q, _vector_at(w.field, I))
        heat = S + sum(c -> j[c] * (j[c] + 2g[c]), 1:3)
        value = Q(rate[I]) + Q(γ - 1) * Q(w.resistivity[I]) * heat
        return I, _from_exact(eltype(rate), value)
    end
end

# R_s of the field that follows from the current J and the last deposited moments with the charge
# density n. `common` is ηJ - ηH ∇²J with the constant η.
_carry_friction!(::Nothing, common, J, n, η) = nothing
function _carry_friction!(w::_SpeciesFriction{D,T}, common, J, n, resistivity) where {D,T}
    constant = isempty(w.resistivity)
    η = T(resistivity)
    for (ratio, density, flux, recoil) in zip(w.ratio, w.density, w.flux, w.recoil)
        @inbounds for I in eachindex(w.share)
            part = _species_part(w, I, n[I], density, ratio)
            slip = _mixed_slip(w, I, n[I], _vector_at(w.current, I), density, flux)
            constant || (η = w.resistivity[I])
            weight = constant ? part - 1 : part
            for c = 1:3
                recoil[c][I] = common[c][I] + η * (weight * J[c][I] + part * slip[c])
            end
        end
    end
    return nothing
end

# The friction slows the species s down at the rate η n² q_s²/(P m_s), and P is at least the
# smallest charge times n. A step with a predictor of the velocity multiplies a slip by
# 1 - x + x²/2 with x = rate dt, so it must stay below 2/rate. Return a bound for all rates.
_friction_rate(::Nothing, n, η) = false
_friction_rate(w::_SpeciesFriction{D,T}, n, η) where {D,T} =
    length(w.ratio) > 1 ? T(η) * maximum(n; init = zero(T)) * w.drag : zero(T)

# The largest resistivity of the carried fields.
_largest_resistivity(st) = _largest_resistivity(st, st.model)
_largest_resistivity(st, model::HybridModel) = model.η
function _largest_resistivity(st, ::CoulombHybridModel)
    st.friction === nothing &&
        throw(ArgumentError("the Coulomb resistivity is known after the start of the stepper"))
    return maximum(st.friction.resistivity)
end

# The field that pushes the species s. `common` pushes all species when there is no such friction.
_population_field(st, common, s) = _population_field(st, st.friction, common, s)
_population_field(st, ::Nothing, common, s) = common
function _population_field(st, w::_SpeciesFriction, common, s)
    for c = 1:3
        @. st.Escr[c] = st.fields.E[c] - w.recoil[s][c]
    end
    return st.Escr
end

_friction_moment_arrays(w::_SpeciesFriction) = (
    w.density...,
    Iterators.flatten(w.flux)...,
    w.current...,
    w.share,
    w.field...,
    w.heat,
    w.drift_mask,
)
_friction_arrays(::Nothing) = ()
_friction_arrays(w::_SpeciesFriction) =
    (_friction_moment_arrays(w)..., Iterators.flatten(w.recoil)...)

function _save_friction_field(saved, w)
    w.carries_field || return nothing
    saved === nothing && return map(copy, w.field)
    foreach(copyto!, saved, w.field)
    return saved
end
function _restore_friction_field!(w, saved)
    w.carries_field = saved !== nothing
    saved === nothing || foreach(copyto!, w.field, saved)
    return nothing
end

_save_friction!(::Nothing) = nothing
function _save_friction!(w::_SpeciesFriction)
    w.saved_field = _save_friction_field(w.saved_field, w)
    _copy_friction!(w.saved, w.saved_resistivity, w.recoil, w.resistivity)
end
_restore_friction!(::Nothing) = nothing
function _restore_friction!(w::_SpeciesFriction)
    _restore_friction_field!(w, w.saved_field)
    _copy_friction!(w.recoil, w.resistivity, w.saved, w.saved_resistivity)
end
function _copy_friction!(recoil, resistivity, other_recoil, other_resistivity)
    foreach((a, b) -> foreach(copyto!, a, b), recoil, other_recoil)
    copyto!(resistivity, other_resistivity)
    return nothing
end
