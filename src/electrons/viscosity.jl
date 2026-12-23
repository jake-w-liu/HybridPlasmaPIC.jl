# Viscosity of the electrons with the constant coefficient μ. The stress
#
#     τ = μ (∇u_e + (∇u_e)ᵀ - 2/3 (∇·u_e) I),     u_e = u_i - J/n,
#
# adds the field ∇·τ/n to Ohm's law. The electrons pass this force on to the ions, as they do with
# the pressure, so it belongs to the field that pushes the ions, and the total momentum changes by
# a divergence. The heat τ:∇u_e = Σ_ij τ_ij²/(2μ) is never negative. All derivatives are first
# derivatives of the grid, so the sum of u_e·(∇·τ) + τ:∇u_e over all cells vanishes.
# At uniform density and ion velocity the field is -(μ/n²) ∇²J.
struct _ElectronViscosity{D,T}
    slopes::NTuple{D,Array{T,D}}  # the gradient of one component of the velocity
    stress::NTuple{6,Array{T,D}}  # xx, xy, xz, yy, yz, zz
    work::Array{T,D}
    heat::Array{T,D}              # of the last field
end
_ElectronViscosity{D,T}(n::NTuple{D,Int}) where {D,T} = _ElectronViscosity{D,T}(
    ntuple(_ -> zeros(T, n), D),
    ntuple(_ -> zeros(T, n), 6),
    zeros(T, n),
    zeros(T, n),
)

# The place of the component ij in the stress.
@inline _stress_place(i, j) = i > j ? _stress_place(j, i) : (i - 1) * (6 - i) ÷ 2 + j

_viscosity(::HybridModel) = 0.0
_viscosity(model::CoulombHybridModel) = model.viscosity

# Add the field of the viscosity for the velocity `ui` of the ions, the current and 1/n.
function _add_viscous_field!(E, w::_ElectronViscosity{D,T}, viscosity, ui, J, ninv, g) where {D,T}
    μ = T(viscosity)
    foreach(a -> fill!(a, zero(T)), w.stress)
    for c = 1:3
        @. w.work = ui[c] - J[c] * ninv
        gradient!(w.slopes, w.work, g)
        for d = 1:D
            if c == d
                for j = 1:3
                    part = μ * T(j == d ? 4 // 3 : -2 // 3)
                    w.stress[_stress_place(j, j)] .+= part .* w.slopes[d]
                end
            else
                w.stress[_stress_place(d, c)] .+= μ .* w.slopes[d]
            end
        end
    end
    xx, xy, xz, yy, yz, zz = w.stress
    @. w.heat = (xx^2 + yy^2 + zz^2 + 2 * (xy^2 + xz^2 + yz^2)) / (2 * μ)
    for (c, row) in enumerate(((xx, xy, xz), (xy, yy, yz), (xz, yz, zz)))
        divergence!(w.work, row, g)
        @. E[c] += w.work * ninv
    end
    return nothing
end

# The part of the friction owner that belongs to the viscosity.
_add_viscosity!(E, ::Nothing, model, ui, J, ninv, g) = nothing
_add_viscosity!(E, friction, model, ui, J, ninv, g) =
    _add_viscosity!(E, friction.viscosity, friction, model, ui, J, ninv, g)
_add_viscosity!(E, ::Nothing, friction, model, ui, J, ninv, g) = nothing
_add_viscosity!(E, w::_ElectronViscosity, friction, model, ui, J, ninv, g) =
    _add_viscous_field!(E, w, _viscosity(model), ui, J, ninv, g)

_add_viscous_heating!(rate, γ, ::Nothing) = nothing
function _add_viscous_heating!(rate, γ, w::_ElectronViscosity)
    @. rate += (γ - 1) * w.heat
    return nothing
end

# With the lowest density, 4μ/(3n²) bounds the hyperresistivity to which the viscosity corresponds.
_viscous_hyperresistivity(st) = _viscous_hyperresistivity(st, _viscosity(st.model))
function _viscous_hyperresistivity(st, viscosity)
    iszero(viscosity) && return 0.0
    lowest = max(Float64(minimum(st.fields.n)), st.model.nfloor)
    return 4 * viscosity / (3 * lowest^2)
end

# The field of the viscosity slows a species down at the rate (4/3) μ k² q_s/(m_s n) at most.
function _viscous_rate(st)
    viscosity = _viscosity(st.model)
    iszero(viscosity) && return 0.0
    lowest = max(Float64(minimum(st.fields.n)), st.model.nfloor)
    square = sum(k -> maximum(abs2, k), st.g.kvec)
    return 4 / 3 * viscosity * square * st.friction.lightness / lowest
end
