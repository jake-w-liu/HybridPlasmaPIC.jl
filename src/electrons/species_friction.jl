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
# A single species has G = S = 0 and R = ηJ - ηH ∇²J, and it needs none of the arrays below.
mutable struct _SpeciesFriction{D,T}
    ratio::Vector{T}                          # q_s in units of the largest charge
    drag::T                                   # max(q_s²/m_s) / min(q_s)
    density::Vector{Array{T,D}}               # q_s n_s of the last deposited moments
    flux::Vector{NTuple{3,Array{T,D}}}        # q_s n_s u_s
    current::NTuple{3,Array{T,D}}             # Γ
    share::Array{T,D}                         # n q/P for the largest charge q
    field::NTuple{3,Array{T,D}}               # η G
    heat::Array{T,D}                          # η S
    recoil::Vector{NTuple{3,Array{T,D}}}      # R_s that belongs to the carried E
    saved::Vector{NTuple{3,Array{T,D}}}
end

function _SpeciesFriction{D,T}(
    n::NTuple{D,Int};
    field = ntuple(_ -> zeros(T, n), 3),
    recoil = NTuple{3,Array{T,D}}[],
) where {D,T}
    vector() = ntuple(_ -> zeros(T, n), 3)
    count = length(recoil)
    return _SpeciesFriction{D,T}(
        T[],
        zero(T),
        [zeros(T, n) for _ = 1:count],
        [vector() for _ = 1:count],
        vector(),
        zeros(T, n),
        field,
        zeros(T, n),
        recoil,
        NTuple{3,Array{T,D}}[],
    )
end

function _set_friction_species!(w::_SpeciesFriction{D,T}, species) where {D,T}
    top = maximum(ps -> ps.q, species)
    w.ratio = T[ps.q / top for ps in species]
    w.drag = maximum(ps -> ps.q / ps.m * ps.q, species) / minimum(ps -> ps.q, species)
    return nothing
end

# Storage for the friction of these populations. A species that joins starts with the friction of
# ions that move with the others, because its velocity at the time of the carried E is unknown.
function _prepare_friction!(st, ps)
    st.friction = _prepared_friction(st, st.friction, ps)
    return nothing
end
_prepared_friction(st, friction, ::ParticleSet) = nothing
function _prepared_friction(st, friction, species::AbstractVector{<:ParticleSet{D,T}}) where {D,T}
    length(species) > 1 && _has_resistive_field(st.model, T) || return nothing
    w = friction === nothing ? _SpeciesFriction{D,T}(st.g.n) : friction
    _set_friction_species!(w, species)
    count = length(species)
    if count > length(w.recoil)
        _resistive_field!(st.Escr, st, st.model.closure)
        if friction !== nothing && _transports_electrons(st.model.closure)
            foreach((a, b) -> a .-= b, st.Escr, friction.field)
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

# n u_s - Γ, and zero without ions of the species.
@inline function _species_slip(n, flux, density::T, Γ) where {T}
    density > 0 || return (zero(T), zero(T), zero(T))
    return map((f, g) -> n * (f / density) - g, flux, Γ)
end

# η G and η S of the moments that were deposited last.
_mix_friction!(::Nothing, η) = nothing
function _mix_friction!(w::_SpeciesFriction{D,T}, resistivity) where {D,T}
    η = T(resistivity)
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
        for (ratio, density, flux) in zip(w.ratio, w.density, w.flux)
            slip = _species_slip(n, _vector_at(flux, I), density[I], Γ)
            spread += ratio * density[I] * sum(abs2, slip)
        end
        w.share[I] = share
        for c = 1:3
            w.current[c][I] = Γ[c]
            w.field[c][I] = η * (share * Π[c] - Γ[c])
        end
        w.heat[I] = P > 0 ? η * (spread / P) : zero(T)
    end
    return nothing
end

_add_friction_field!(E, ::Nothing) = nothing
function _add_friction_field!(E, w::_SpeciesFriction)
    for c = 1:3
        E[c] .+= w.field[c]
    end
    return nothing
end

# The rate of the electron pressure that belongs to η (2 J·G + S). The heat η|J|² has its own term.
_add_friction_heating!(rate, J, γ, ::Nothing) = nothing
function _add_friction_heating!(rate, J, γ, w::_SpeciesFriction)
    G = w.field
    @. rate += (γ - 1) * (2 * (J[1] * G[1] + J[2] * G[2] + J[3] * G[3]) + w.heat)
    return nothing
end

# R_s of the field that follows from the current J and the last deposited moments with the charge
# density n. `common` is ηJ - ηH ∇²J.
_carry_friction!(::Nothing, common, J, n, η) = nothing
function _carry_friction!(w::_SpeciesFriction{D,T}, common, J, n, resistivity) where {D,T}
    η = T(resistivity)
    for (ratio, density, flux, recoil) in zip(w.ratio, w.density, w.flux, w.recoil)
        @inbounds for I in eachindex(w.share)
            part = ratio * w.share[I]
            slip = _species_slip(n[I], _vector_at(flux, I), density[I], _vector_at(w.current, I))
            for c = 1:3
                recoil[c][I] = common[c][I] + η * ((part - 1) * J[c][I] + part * slip[c])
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
    T(η) * maximum(n; init = zero(T)) * w.drag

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
)
_friction_arrays(::Nothing) = ()
_friction_arrays(w::_SpeciesFriction) =
    (_friction_moment_arrays(w)..., Iterators.flatten(w.recoil)...)

_save_friction!(::Nothing) = nothing
function _save_friction!(w::_SpeciesFriction)
    foreach((a, b) -> foreach(copyto!, a, b), w.saved, w.recoil)
    return nothing
end
_restore_friction!(::Nothing) = nothing
function _restore_friction!(w::_SpeciesFriction)
    foreach((a, b) -> foreach(copyto!, a, b), w.recoil, w.saved)
    return nothing
end
