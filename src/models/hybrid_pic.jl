# HybridPIC.jl — HybridModel + hybrid moment computation (from hybrid.jl)

"""
    HybridModel(closure; η=0.0, ηH=0.0, nfloor=1e-6, de2=0.0)

Hybrid model parameters: electron `closure`, resistivity `η` and hyperresistivity
`ηH` (both off by default; Ohm's law adds `+η J − ηH ∇²J`), a density floor used in
the 1/n divisions of Ohm's law, and the **electron inertial length squared** `de2 = d_e²`
(finite electron mass). With `de2 > 0` the generalized Ohm's law keeps the leading
electron-inertia term `(d_e²/n) ∂_t J`, which — for the transverse field on a uniform
background — is the spectral multiplier `E ← E/(1 + d_e² k²)`: it caps the whistler
frequency at `ω_pe` scales and enables collisionless reconnection at the `d_e` scale.
`de2 = 0` recovers the massless (ideal) hybrid exactly.

The resistive field is the friction of the electrons on the ions. Its recoil cancels it
in the ion force, so the ions are pushed by `E − ηJ + ηH ∇²J` while `E` drives Faraday's law.
With several ion species the electrons pull on each species with the force density
`−κ q_s² n_s (u_s − u_e)`, where `κ = η n²/Σ q_s² n_s`. See `docs/EVOLVING_ELECTRONS.md`.

[`EvolvingElectrons`](@ref) requires `η = ηH = de2 = 0`; its independent
pressure is initialized in `HybridStepper.fields.pe` or
`ImplicitHybridStepper.fields.pe` before calling `init!`; the former uses coupled
B/pressure RK4 with half-time ions, the latter a synchronous joint implicit solve.
[`TransportElectrons`](@ref), [`ConductingElectrons`](@ref),
[`FieldAlignedConductingElectrons`](@ref), [`FluxLimitedConductingElectrons`](@ref),
[`FieldAlignedFluxLimitedConductingElectrons`](@ref) and
[`FieldAlignedSpitzerConductingElectrons`](@ref) accept constant
`η ≥ 0` and `ηH ≥ 0` with `de2 = 0`;
nonzero coefficients must stay finite and nonzero at grid precision.
Field-aligned scalar heat transport uses the actual stage B and requires a
nonzero direction when the two reference conductivities differ.
[`FaceFluxLimitedConductingElectrons`](@ref) uses the same resistive transport
and a separate Cartesian face conduction split on periodic 1D–3D grids.
"""
struct HybridModel{C<:ElectronClosure}
    closure::C
    η::Float64
    ηH::Float64
    nfloor::Float64
    de2::Float64        # electron inertial length squared d_e²; 0 ⇒ massless electrons
end
function HybridModel(closure::ElectronClosure; η = 0.0, ηH = 0.0, nfloor = 1e-6, de2 = 0.0)
    ηT = _require_finite_nonnegative_real("η", η, Float64)
    ηHT = _require_finite_nonnegative_real("ηH", ηH, Float64)
    nfloorT = _require_finite_positive_real("nfloor", nfloor, Float64)
    de2T = _require_finite_nonnegative_real("de2", de2, Float64)
    model = HybridModel(closure, ηT, ηHT, nfloorT, de2T)
    _validate_evolving_model(model, Float64)
    return model
end

"""
    CoulombHybridModel(closure; resistivity, viscosity=0.0, ηH=0.0, nfloor=1e-6, de2=0.0)

[`HybridModel`](@ref) with the resistivity of Coulomb collisions,

```math
η = η_1 Z / T_e^{3/2},  Z = Σ_s q_s^2 n_s / Σ_s q_s n_s,
```

in each cell. `resistivity` is `η₁`, the value for ions of charge one at the electron temperature
one. The Coulomb logarithm in it is constant. The temperature is `p_e/n` of a closure that evolves
the pressure, which must stay positive, and that of the law `p_e(n)` otherwise.

The electrons pull on the ion species `s` with the force density `−κ q_s² n_s (u_s − u_e)`, where
`κ = η₁ n/T_e^{3/2}`. All other equations are those of `HybridModel`.

`viscosity` is the constant viscosity `μ` of the electrons. It adds the field `∇·τ/n` with the
stress `τ = μ(∇u_e + (∇u_e)ᵀ − ⅔(∇·u_e)I)`, which also pushes the ions, and heats electrons that
evolve their pressure. For a uniform density this is the hyperresistivity `ηH = μ/n²`, but `ηH`
itself does not push the ions. One of `resistivity` and `viscosity` can be zero. The closure is
[`IsothermalElectrons`](@ref) or [`PolytropicElectrons`](@ref) with a positive temperature, or one
that heats the electrons, such as [`TransportElectrons`](@ref). [`HybridStepper`](@ref) and
[`CAMCLStepper`](@ref) accept this model, also in their collisional, antenna and MPI forms.
See `docs/EVOLVING_ELECTRONS.md`.
"""
struct CoulombHybridModel{C<:ElectronClosure}
    closure::C
    η::Float64          # the constant part of the resistivity, always zero
    ηH::Float64
    nfloor::Float64
    de2::Float64
    resistivity::Float64
    viscosity::Float64
end
function CoulombHybridModel(
    closure::ElectronClosure;
    resistivity,
    viscosity = 0.0,
    ηH = 0.0,
    nfloor = 1e-6,
    de2 = 0.0,
)
    model = CoulombHybridModel(
        closure,
        0.0,
        _require_finite_nonnegative_real("ηH", ηH, Float64),
        _require_finite_positive_real("nfloor", nfloor, Float64),
        _require_finite_nonnegative_real("de2", de2, Float64),
        _require_finite_nonnegative_real("resistivity", resistivity, Float64),
        _require_finite_nonnegative_real("viscosity", viscosity, Float64),
    )
    _validate_evolving_model(model, Float64)
    return model
end

const _HybridModels = Union{HybridModel,CoulombHybridModel}

# The electron temperature of a law p_e(n). The probe marks cells that
# need the complete power with NaN, so the ordinary pass can stay inlined.
_closure_temperature_probe(c::IsothermalElectrons, n::T) where {T} = T(c.Te)
_closure_temperature_probe(c::PolytropicElectrons, n::T) where {T} =
    T(c.pe0) / T(c.n0) * (n / T(c.n0))^(T(c.γ) - one(T))

@inline function _closure_temperature_probe(
    c::PolytropicElectrons{C},
    n::T,
) where {C<:Union{Float32,Float64},T<:Union{Float32,Float64}}
    p0, n0, γ = T(c.pe0), T(c.n0), T(c.γ)
    reference, ratio = p0 / n0, n / n0
    # A normal temperature can hide a subnormal reference or power. A large
    # exponent can also amplify rounding of n/n₀, as in the pressure law.
    if p0 > floatmin(T) &&
       n0 > floatmin(T) &&
       reference > floatmin(T) &&
       γ <= inv(4sqrt(eps(T))) &&
       floatmin(T) < ratio < floatmax(T)
        power = γ == 2 ? ratio : ratio^(γ - one(T))
        temperature = reference * power
        power > floatmin(T) && floatmin(T) < temperature < floatmax(T) / 2 && return temperature
    end
    return T(NaN)
end

_closure_temperature(c, n) = _closure_temperature_probe(c, n)
function _closure_temperature(
    c::PolytropicElectrons{C},
    n::T,
) where {C<:Union{Float32,Float64},T<:Union{Float32,Float64}}
    temperature = _closure_temperature_probe(c, n)
    isfinite(temperature) && return temperature
    isfinite(n) && _stored_positive(n) || return T(NaN)
    all(isfinite, (c.pe0, c.n0, c.γ)) && _stored_positive(c.n0) || return T(NaN)
    # Form p₀ (n/n₀)^γ / n without first rounding either p₀/n₀ or p(n).
    Q = _exact_rational
    density = Q(n)
    return _polytropic_complete_power(T, density / Q(c.n0), Q(c.γ), Q(c.pe0) / density)
end

# Positional construction and deserialization bypass the keyword guards.
# Check the coefficients before using them in the grid arithmetic, including
# on the first push after replacing a model or restoring a checkpoint.
function _validate_algebraic_coefficients(model::_HybridModels, ::Type{T}) where {T}
    for (name, value) in (("η", model.η), ("ηH", model.ηH), ("de2", model.de2))
        stored = _require_finite_nonnegative_real(name, value, T)
        _stored_nonnegative(value) || throw(ArgumentError("$name must be finite and non-negative"))
        _particle_stored_zero(stored) == _particle_stored_zero(value) ||
            throw(ArgumentError("$name underflows to zero at grid precision"))
    end
    return _require_finite_positive_real("nfloor", model.nfloor, T)
end

function _validate_evolving_model(model::CoulombHybridModel, ::Type{T}) where {T}
    c = model.closure
    iszero(model.η) || throw(ArgumentError("a Coulomb model has no constant resistivity"))
    for (name, value) in (("resistivity", model.resistivity), ("viscosity", model.viscosity))
        iszero(_require_finite_nonnegative_real(name, value, T)) == iszero(value) ||
            throw(ArgumentError("$name vanishes at grid precision"))
    end
    iszero(model.resistivity) &&
        iszero(model.viscosity) &&
        throw(ArgumentError("a Coulomb model needs a positive resistivity or viscosity"))
    if _transports_electrons(c)
        _validate_hybrid_model(model, T)
    elseif c isa Union{IsothermalElectrons,PolytropicElectrons}
        floor = _validate_algebraic_coefficients(model, T)
        _require_finite_positive_real("electron temperature", _closure_temperature(c, floor), T)
    else
        throw(
            ArgumentError(
                "Coulomb resistivity needs isothermal, polytropic or scalar transport electrons",
            ),
        )
    end
    return nothing
end

_validate_evolving_model(model::HybridModel, ::Type{T}) where {T} =
    model.closure isa EvolvingCGLElectrons ? _validate_gyrotropic_model(model, T) :
    _validate_hybrid_model(model, T)
function _validate_hybrid_model(model::_HybridModels, ::Type{T}) where {T}
    if _evolves_pressure(model.closure)
        γ = _require_finite_real("γ", model.closure.γ, T)
        γ > one(T) ||
            throw(ArgumentError("evolving electron γ must be greater than one at grid precision"))
        if _transports_electrons(model.closure)
            _validate_transport_resistivity(model, T)
            _electron_conductivity(model.closure, T)
        else
            (iszero(model.η) && iszero(model.ηH) && iszero(model.de2)) ||
                throw(ArgumentError("EvolvingElectrons requires η = ηH = de2 = 0"))
        end
        _require_finite_positive_real("nfloor", model.nfloor, T)
    else
        _validate_algebraic_coefficients(model, T)
    end
    return nothing
end

function _validate_gyrotropic_model(model::HybridModel, ::Type{T}) where {T}
    T <: Union{Float32,Float64} ||
        throw(ArgumentError("evolving gyrotropic electrons require a Float32/64 grid"))
    _boris_accuracy_mode() || throw(
        ArgumentError(
            "evolving gyrotropic electrons require nearest rounding and gradual underflow",
        ),
    )
    all(iszero, (model.η, model.ηH, model.de2)) ||
        throw(ArgumentError("evolving gyrotropic electrons require eta = etaH = de2 = 0"))
    _require_finite_positive_real("nfloor", model.nfloor, T)
    _require_finite_positive_real("minimum_B", model.closure.minimum_B, T)
    return nothing
end

# Constant dissipative transport. A nonzero coefficient must survive conversion:
# overflow or disappearance to zero would silently change the model.
function _validate_transport_resistivity(model::_HybridModels, ::Type{T}) where {T}
    iszero(model.de2) || throw(ArgumentError("scalar electron transport requires de2 = 0"))
    η = _require_finite_nonnegative_real("η", model.η, T)
    (iszero(model.η) || !iszero(η)) ||
        throw(ArgumentError("scalar electron transport η underflows to zero at grid precision"))
    ηH = _require_finite_nonnegative_real("ηH", model.ηH, T)
    (iszero(model.ηH) || !iszero(ηH)) ||
        throw(ArgumentError("scalar electron transport ηH underflows to zero at grid precision"))
    return η
end

# Transport requires the actual deposited density, never its floor: a floor
# would hide a missing population and break the paired force/heat balance.
function _validate_transport_density(n, nfloor::T, context) where {T}
    for value in n
        isfinite(value) && value >= nfloor || throw(
            ArgumentError(
                "scalar electron transport $context density must be finite and at least nfloor = $nfloor",
            ),
        )
    end
    return nothing
end


"""
    compute_moments!(f, ps, g, shape, nfloor; work=...)

Deposit number density into `f.n` and ion bulk velocity into `f.ui`
(= momentum density / max(n, nfloor)). Outputs and optional one-based scratch
must not overlap each other or particle storage; all are checked before writing.
"""
function compute_moments!(
    f::HybridFields{D,T},
    ps::ParticleSet{D,T},
    g::FourierGrid{D,T},
    shape::ShapeFunction,
    nfloor;
    work::Union{Nothing,AbstractVector{T}} = nothing,
) where {D,T}
    nf = _require_finite_positive_real("nfloor", nfloor, T)
    _deposit_density_momentum_moments!(f.n, f.ui, ps, g, shape, work)
    _normalize_ion_moments!(f.n, f.ui, nf)
    return f
end

@inline function _charge_moment_parts(acc, q, number_moment, ops::_ScalarOps = _DefaultScalarOps())
    increment = _scalar_mul(ops, q, number_moment)
    value = _scalar_add(ops, acc, increment)
    return (value = value, increment = increment)
end
@inline _ion_moment_value(moment, inverse, ops::_ScalarOps = _DefaultScalarOps()) =
    _scalar_mul(ops, moment, inverse)
@inline _hybrid_density_inverse(nv, ::Type{T}, ops::_ScalarOps = _DefaultScalarOps()) where {T} =
    _scalar_div(ops, one(T), nv)

function _normalize_ion_moments!(n::Array{T}, u, nfloor::T) where {T}
    @inbounds for I in eachindex(n)
        inv = _hybrid_density_inverse(max(n[I], nfloor), T)
        u[1][I] = _ion_moment_value(u[1][I], inv)
        u[2][I] = _ion_moment_value(u[2][I], inv)
        u[3][I] = _ion_moment_value(u[3][I], inv)
    end
    return n
end

function _zero_ion_moments!(n::Array{T}, u) where {T}
    fill!(n, zero(T))
    foreach(a -> fill!(a, zero(T)), u)
    return n
end

# Accumulate raw charge moments; normalize only after every species contributes.
function _accumulate_charge_moments!(n, u, ps, g, shape, ntmp, mtmp, work)
    _deposit_density_momentum_moments!(ntmp, mtmp, ps, g, shape, work)
    @. n = getproperty(_charge_moment_parts(n, ps.q, ntmp), :value)
    for c = 1:3
        @. u[c] = getproperty(_charge_moment_parts(u[c], ps.q, mtmp[c]), :value)
    end
    return n
end

# ---------------------------------------------------------------- Ohm's law


"""
    compute_moments_multi!(f, species, g, shape, nfloor)

Quasineutral moments from several ion species (each a `ParticleSet` with its own
charge `q`): `f.n` ← e·n_e = Σ_s q_s n_s, and the charge-weighted ion bulk
velocity `f.ui` ← (Σ_s q_s n_s u_s)/(Σ_s q_s n_s). Reduces to the single-species
result for one proton population (q=1). Grid outputs and scratch must be
independent and must not overlap any population. Each optional `works` entry
is a one-based particle vector; entries may share scratch reused sequentially,
but must not overlap particle or grid storage. Every population is checked
before any output or scratch is changed.
"""
function compute_moments_multi!(
    f::HybridFields{D,T},
    species::AbstractVector{<:ParticleSet{D,T}},
    g::FourierGrid{D,T},
    shape::ShapeFunction,
    nfloor,
    ;
    ntmp::Array{T,D} = similar(f.n),
    mtmp::NTuple{3,<:Array{T,D}} = ntuple(_ -> similar(f.n), 3),
    works = nothing,
) where {D,T}
    nf = _require_finite_positive_real("nfloor", nfloor, T)
    _validate_moment_storage((f.n, f.ui..., ntmp, mtmp...), species, g, works)
    _zero_ion_moments!(f.n, f.ui)
    for (is, s) in enumerate(species)
        work = works === nothing ? nothing : works[is]
        _accumulate_charge_moments!(f.n, f.ui, s, g, shape, ntmp, mtmp, work)
    end
    _normalize_ion_moments!(f.n, f.ui, nf)
    return f
end

# ---------------------------------------------------------------- electron energy
