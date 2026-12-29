# Periodic electrostatic PIC with a shared spectral Poisson field. Scalar states
# retain the normalized electron/background API; dimension-parametric collection
# states support arbitrary kinetic charges and masses with a common leapfrog phase.

const _PeriodicESShape = Union{NGP,CIC,TSC,PCS}

function _espic_require_shape(shape)
    shape isa _PeriodicESShape ||
        throw(ArgumentError("periodic electrostatic PIC requires NGP, CIC, TSC or PCS"))
    return nothing
end

"""
    Electrostatic1D(g, Nparticles; n0=1.0, shape=CIC())

State for a 1D electrostatic PIC on periodic grid `g`: electric field, electron
number density, a per-particle gather buffer, and the immobile-ion background
density `n0` (charge `ρ = n0 − n_e`).
"""
struct Electrostatic1D{T,G,S<:_PeriodicESShape}
    g::G
    shape::S
    n0::T
    E::Vector{T}
    ne::Vector{T}
    Ep::Vector{T}
    primed::Base.RefValue{Bool}        # false until the one-time leapfrog velocity priming
    last_dt::Base.RefValue{T}          # preceding drift interval sets the velocity half level
end

function Electrostatic1D(
    g::FourierGrid{1,T},
    Nparticles::Integer;
    n0 = 1.0,
    shape = CIC(),
) where {T}
    _espic_require_shape(shape)
    n = g.n[1]
    Np = _particle_length(Nparticles)
    n0T = _require_finite_nonnegative_real("n0", n0, T)
    Electrostatic1D{T,typeof(g),typeof(shape)}(
        g,
        shape,
        n0T,
        zeros(T, n),
        zeros(T, n),
        zeros(T, Np),
        Ref(false),
        Ref(zero(T)),
    )
end

include("electrostatic_coordinates.jl")

# Collection work owns proposed particles and fields. Public particles/fields are
# published only after the complete collection step succeeds; scratch may change.
const _ElectrostaticHostParticle{D,T} =
    ParticleSet{D,T,Vector{T},Vector{T},Vector{T},Vector{UInt64},Vector{UInt32}}
struct _ElectrostaticCollectionWork{D,T,P<:ParticleSet{D,T},C<:Union{Nothing,_ESPICCoordinates{D}}}
    neutrality::Symbol
    charge_rtol::T
    owners::Vector{P}
    staged::Vector{_ElectrostaticHostParticle{D,T}}
    E::NTuple{3,Array{T,D}}
    ne::Array{T,D}
    density::Array{T,D}
    initialized::Base.RefValue{Bool}
    coordinates::C
end

"""
    ElectrostaticPIC(g, Nparticles; n0=1.0, shape=CIC())

Dimension-parametric electrostatic PIC on a periodic `FourierGrid{D}`. The state
stores a 3-component electric field tuple over the `D`-dimensional mesh, electron
number density, per-particle gather buffers, and an immobile ion background
density `n0` (charge `ρ = n0 - n_e`). Components `D+1:3` of `E` are zero.
"""
struct ElectrostaticPIC{
    D,
    T,
    G,
    W<:Union{Nothing,_ElectrostaticCollectionWork{D,T}},
    S<:_PeriodicESShape,
}
    g::G
    shape::S
    n0::T
    E::NTuple{3,Array{T,D}}
    ne::Array{T,D}
    Ep::NTuple{3,Vector{T}}
    primed::Base.RefValue{Bool}        # false until the one-time leapfrog velocity priming
    last_dt::Base.RefValue{T}          # preceding drift interval sets the velocity half level
    collection::W
end

function ElectrostaticPIC(
    g::FourierGrid{D,T},
    Nparticles::Integer;
    n0 = 1.0,
    shape = CIC(),
) where {D,T}
    _espic_require_shape(shape)
    1 <= D <= 3 || throw(ArgumentError("ElectrostaticPIC supports D = 1, 2, or 3"))
    Np = _particle_length(Nparticles)
    n0T = _require_finite_nonnegative_real("n0", n0, T)
    return ElectrostaticPIC{D,T,typeof(g),Nothing,typeof(shape)}(
        g,
        shape,
        n0T,
        ntuple(_ -> zeros(T, g.n), 3),
        zeros(T, g.n),
        ntuple(_ -> zeros(T, Np), 3),
        Ref(false),
        Ref(zero(T)),
        nothing,
    )
end

function _resize_espic_particle_workspaces!(es::Electrostatic1D, N::Integer)
    length(es.Ep) == N || resize!(es.Ep, N)
    return es
end

function _resize_espic_particle_workspaces!(es::ElectrostaticPIC, N::Integer)
    for c = 1:3
        length(es.Ep[c]) == N || resize!(es.Ep[c], N)
    end
    return es
end

"Solve −∂²φ = ρ/ε0, E = −∂φ, spectrally: Ê_m = −i ρ̂_m/(ε0 k_m), Ê_0 = 0."
function poisson_E!(es::Electrostatic1D)
    return _em_1d_poisson!(es.E, es.ne, es.g; negate = true)
end

# Longitudinal Fourier modes share exact-zero classification and one cold
# complete-expression projection. FFT input/output range remains owned by the
# caller: this path starts with the represented finite Fourier coefficients.
@inline function _spectral_wavevector(g::FourierGrid{D,T}, I::CartesianIndex{D}) where {D,T}
    return ntuple(d -> @inbounds(g.kvec[d][I[d]]), Val(D))
end

# A subnormal intermediate can lose bits that a later large factor restores.
# Keep the original operation order when every intermediate retains its range.
@inline _spectral_product_lost_range(a::T, b::T, p::T) where {T} =
    !isfinite(p) || (!iszero(a) && !iszero(b) && abs(p) < floatmin(T))
@inline _spectral_quotient_lost_range(a::T, b::T, p::T) where {T} =
    !isfinite(p) || (!iszero(a) && abs(p) < floatmin(T))
@inline _spectral_mode_is_null(k) = all(iszero, k)
function _spectral_norm2(k::NTuple{D,T}) where {D,T}
    total = zero(T)
    lost = false
    for kd in k
        square = kd^2
        lost |= _spectral_product_lost_range(kd, kd, square)
        total += square
    end
    return total, lost || !isfinite(total)
end
_spectral_exact_complex(z::Complex) = complex(_exact_rational(real(z)), _exact_rational(imag(z)))
function _spectral_exact_projected_coefficients(
    a::NTuple{D,Complex{Rational{BigInt}}},
    k::NTuple{D,Rational{BigInt}},
    source::Complex{Rational{BigInt}},
    divisor::Rational{BigInt},
) where {D}
    k2 = sum(x -> x * x, k)
    defect = source / divisor - im * sum(k[d] * a[d] for d = 1:D)
    return map((ad, kd) -> ad - im * kd * defect / k2, a, k)
end

function _spectral_exact_projection(
    a::NTuple{D,Complex{T}},
    k::NTuple{D,T},
    source::Complex{T},
    divisor::T,
) where {D,T}
    # The homogeneous zero mode needs no exact allocations, even at extreme k.
    iszero(source) && all(iszero, a) && return a
    kr = map(_exact_rational, k)
    ar = map(_spectral_exact_complex, a)
    # Source/divisor and the original components remain unrounded until the
    # complete longitudinal correction is formed. In particular, dt is not
    # consumed by an overflowing/underflowing target before reaching here.
    projected = _spectral_exact_projected_coefficients(
        ar,
        kr,
        _spectral_exact_complex(source),
        _exact_rational(divisor),
    )
    return map(projected) do result
        complex(_from_exact(T, real(result)), _from_exact(T, imag(result)))
    end
end
# Preserve callers' existing nonfinite-input behavior; the exact path accepts
# only finite represented operands and a nonzero divisor.
@inline _spectral_projection_eligible(a, k, source, divisor) =
    all(isfinite, a) &&
    all(isfinite, k) &&
    isfinite(source) &&
    isfinite(divisor) &&
    !iszero(divisor)

@inline function _spectral_longitudinal_current(source::Complex{T}, k::T, dt::T) where {T}
    # Legacy continuity uses -source/(dt*ik) on a nonzero derivative mode.
    # Keep its ordinary two-quotient order, retaining original operands when
    # either intermediate loses range before the completed modal coefficient.
    scaled = source / dt
    result = -scaled / Complex{T}(0, k)
    # Each source component follows its scalar quotient through the pure
    # imaginary divisor. A nonzero component must remain normal at both stages.
    real_normal = (abs(real(scaled)) >= floatmin(T)) & (abs(imag(result)) >= floatmin(T))
    imaginary_normal = (abs(imag(scaled)) >= floatmin(T)) & (abs(real(result)) >= floatmin(T))
    safe =
        isfinite(scaled) &
        isfinite(result) &
        (iszero(real(source)) | real_normal) &
        (iszero(imag(source)) | imaginary_normal)
    zero_mode = (zero(Complex{T}),)
    cold = !safe && _spectral_projection_eligible(zero_mode, (k,), -source, dt)
    return cold ? only(_spectral_exact_projection(zero_mode, (k,), -source, dt)) : result
end

# A nearly longitudinal input can be orders of magnitude larger than
# its entire projected value. Screen each real quadrature separately.
# A large, unchanged transverse component on a zero-k axis cannot bound
# cancellation on the active axes.
@inline function _spectral_cancelled(a, result, k, part)
    T = eltype(k)
    before = after = zero(T)
    for d in eachindex(k)
        if !iszero(k[d])
            before = max(before, abs(part(a[d])))
            after = max(after, abs(part(result[d])))
        end
    end
    return !iszero(before) && after <= sqrt(eps(T)) * before
end

# Subtract a multiple of k before projecting a nearly longitudinal
# homogeneous quadrature. With the largest |k| as pivot, the reduced
# vector is at most 1 + sqrt(D) times the norm of the transverse part.
# Evaluate k[p]*a[d] - k[d]*a[p] with a compensated determinant. When
# either product could lose low bits, request the exact original law.
@inline function _spectral_minor(x::T, pivot, y, kd) where {T}
    iszero(kd) && return x
    r = pivot * x
    s = kd * y
    floor = ldexp(floatmin(T), 2precision(T))
    if !isfinite(r) ||
       !isfinite(s) ||
       (!iszero(x) && abs(r) < floor) ||
       (!iszero(y) && abs(s) < floor)
        return T(NaN)
    end
    delta = fma(-kd, y, s) + fma(pivot, x, -s)
    u = delta / pivot
    return _spectral_quotient_lost_range(delta, pivot, u) ? T(NaN) : u
end

@noinline function _spectral_transverse(
    a::NTuple{D,Complex{T}},
    k,
    source,
    divisor,
    re,
    imq,
) where {D,T}
    # Nonzero forcing in a cancelling quadrature is small on the seed
    # scale. Retain it and the unrounded original field in one exact solve.
    if (re && !iszero(imag(source))) || (imq && !iszero(real(source)))
        return _spectral_exact_projection(a, k, source, divisor)
    end
    j = argmax(abs.(k))
    u = ntuple(Val(D)) do d
        x = re ? _spectral_minor(real(a[d]), k[j], real(a[j]), k[d]) : real(a[d])
        y = imq ? _spectral_minor(imag(a[d]), k[j], imag(a[j]), k[d]) : imag(a[d])
        complex(x, y)
    end
    all(isfinite, u) || return _spectral_exact_projection(a, k, source, divisor)
    iszero(source) && all(iszero, u) && return u
    return _spectral_project_mode(u, k, source, divisor, Val(false))
end

@inline function _spectral_axial(source::Complex{T}, k::T, divisor::T) where {T}
    u, v = imag(source) / divisor, -real(source) / divisor
    x, y = u / k, v / k
    if _spectral_quotient_lost_range(imag(source), divisor, u) ||
       _spectral_quotient_lost_range(real(source), divisor, v) ||
       _spectral_quotient_lost_range(u, k, x) ||
       _spectral_quotient_lost_range(v, k, y)
        return only(_spectral_exact_projection((zero(source),), (k,), source, divisor))
    end
    return complex(x, y)
end

function _spectral_project_mode(
    a::NTuple{D,Complex{T}},
    k::NTuple{D,T},
    source::Complex{T},
    divisor::T,
    ::Val{stable} = Val(true),
) where {D,T,stable}
    _spectral_mode_is_null(k) && return a
    if stable && count(!iszero, k) == 1 && _spectral_projection_eligible(a, k, source, divisor)
        # The constraint fixes this coefficient independently of the
        # seed. Retain the original source and divisor for range repair.
        return ntuple(Val(D)) do d
            iszero(k[d]) ? a[d] : _spectral_axial(source, k[d], divisor)
        end
    end
    k2, lost = _spectral_norm2(k)
    divergence = zero(Complex{T})
    for d = 1:D
        term = Complex{T}(0, k[d]) * a[d]
        lost |=
            _spectral_product_lost_range(k[d], imag(a[d]), real(term)) ||
            _spectral_product_lost_range(k[d], real(a[d]), imag(term))
        divergence += term
        lost |= !isfinite(divergence)
    end
    target = source / divisor
    lost |=
        _spectral_quotient_lost_range(real(source), divisor, real(target)) ||
        _spectral_quotient_lost_range(imag(source), divisor, imag(target))
    defect = target - divergence
    lost |= !isfinite(defect)
    coefficients = map(kd -> (-im * kd / k2), k)
    for d = 1:D
        lost |= _spectral_quotient_lost_range(k[d], k2, imag(coefficients[d]))
    end
    corrections = map(coefficient -> coefficient * defect, coefficients)
    for d = 1:D
        lost |=
            _spectral_product_lost_range(
                imag(coefficients[d]),
                imag(defect),
                real(corrections[d]),
            ) ||
            _spectral_product_lost_range(imag(coefficients[d]), real(defect), imag(corrections[d]))
    end
    result = map(+, a, corrections)
    lost |= !all(isfinite, result)
    if stable && D > 1 && !lost
        re = _spectral_cancelled(a, result, k, real)
        imq = _spectral_cancelled(a, result, k, imag)
        if (re || imq) && _spectral_projection_eligible(a, k, source, divisor)
            return _spectral_transverse(a, k, source, divisor, re, imq)
        end
    end
    cold = lost && _spectral_projection_eligible(a, k, source, divisor)
    return cold ? _spectral_exact_projection(a, k, source, divisor) : result
end
function _spectral_poisson_mode(k::NTuple{D,T}, source::Complex{T}) where {D,T}
    zeros_mode = map(_ -> zero(Complex{T}), k)
    _spectral_mode_is_null(k) && return zeros_mode
    k2, lost = _spectral_norm2(k)
    numerator = map(kd -> (-im * kd * source), k)
    result = map(value -> value / k2, numerator)
    for d = 1:D
        lost |=
            _spectral_product_lost_range(k[d], imag(source), real(numerator[d])) ||
            _spectral_product_lost_range(k[d], real(source), imag(numerator[d]))
        lost |=
            _spectral_quotient_lost_range(real(numerator[d]), k2, real(result[d])) ||
            _spectral_quotient_lost_range(imag(numerator[d]), k2, imag(result[d]))
    end
    cold = lost && _spectral_projection_eligible(zeros_mode, k, source, one(T))
    return cold ? _spectral_exact_projection(zeros_mode, k, source, one(T)) : result
end

"""
    poisson_E!(es::ElectrostaticPIC)

Solve `-∇²φ = ρ`, `E = -∇φ` spectrally in 1D, 2D, or 3D.
For a collection state, refresh the charge from its initialized populations,
validate the configured physical neutrality policy, and publish the staged field
without changing the leapfrog phase. `ne` is derived from those populations.
Scalar electron states instead solve from the caller-supplied `n0-ne` array.
"""
function poisson_E!(es::ElectrostaticPIC)
    if es.collection === nothing
        return _espic_poisson_E!(es.E, es.ne, es.g)
    end
    work = _espic_collection(es)
    work.initialized[] || throw(
        ArgumentError(
            "initialize the electrostatic species collection before refreshing its field",
        ),
    )
    _espic_validate_species(es, work.owners)
    _espic_collection_fields!(es, work.owners)
    _espic_refresh_coordinates!(work.coordinates, work.owners)
    _espic_publish_fields!(es, work)
    return es.E
end

# The charge up to a uniform part, which the field does not contain. If all densities lie within
# a factor of two, the one next to zero is subtracted. Every difference is then exact, and the
# rounding errors of the transform are relative to the variation instead of the mean.
function _em_poisson_background_input!(work, density::AbstractArray{T}, bounds) where {T}
    lower, upper = extrema(density)
    reference = if zero(T) < lower && upper / 2 <= lower
        lower
    elseif upper < zero(T) && upper <= lower / 2
        upper
    else
        zero(T)
    end
    sensitive = false
    @inbounds for I in eachindex(work, density)
        charge = reference - density[I]
        work[I] = charge
        sensitive |= _em_density_transform_lost_range(charge, bounds)
    end
    return sensitive
end

function _espic_range_poisson!(E, ne, g::FourierGrid{D,T}) where {D,T}
    recovered = _em_range_poisson(ne, g, nothing; negate = true)
    recovered === nothing && return false
    for d = 1:D
        copyto!(E[d], recovered[d])
    end
    for d = (D+1):3
        fill!(E[d], zero(T))
    end
    return true
end

function _espic_poisson_E!(E, ne, g::FourierGrid{D,T}) where {D,T}
    cb = g.cbuf
    bounds = _em_density_transform_bounds(T, length(cb))
    forward_sensitive = _em_poisson_background_input!(cb, ne, bounds)
    forward_sensitive && _espic_range_poisson!(E, ne, g) && return E
    g.plan * cb
    buffers = (g.tbuf, g.abuf, g.sbuf)
    inverse_sensitive = false
    @inbounds for I in CartesianIndices(cb)
        k = _spectral_wavevector(g, I)
        if !_spectral_mode_is_null(k)
            inverse_sensitive |= _em_transform_sensitive(cb[I], bounds)
        end
        values = _spectral_poisson_mode(k, cb[I])
        for d = 1:D
            buffers[d][I] = values[d]
            inverse_sensitive |=
                _em_transform_sensitive(values[d], bounds) ||
                (!iszero(k[d]) && _em_longitudinal_zero_lost(cb[I], values[d]))
        end
    end
    !forward_sensitive && inverse_sensitive && _espic_range_poisson!(E, ne, g) && return E
    for d = 1:D
        g.iplan * buffers[d]
        for I in CartesianIndices(cb)
            E[d][I] = real(buffers[d][I])
        end
    end
    for d = (D+1):3
        fill!(E[d], zero(T))
    end
    return E
end

@inline function _require_espic_electrons(e::ParticleSet{D,T}) where {D,T}
    e.q == -one(T) ||
        throw(ArgumentError("electrostatic PIC requires electron ParticleSet with q = -1"))
    e.m == one(T) ||
        throw(ArgumentError("electrostatic PIC requires electron ParticleSet with m = 1"))
    return nothing
end

"Deposit electron density and solve the field (call once after loading)."
function init_espic!(es::Electrostatic1D{T}, e::ParticleSet{1,T}) where {T}
    _require_espic_electrons(e)
    density!(es.ne, e, es.g, es.shape)
    poisson_E!(es)
    es.primed[] = false                 # re-arm the one-time priming for the next step
    es.last_dt[] = zero(T)
    return es
end

function init_espic!(es::ElectrostaticPIC{D,T}, e::ParticleSet{D,T}) where {D,T}
    _espic_require_scalar(es)
    _require_espic_electrons(e)
    density!(es.ne, e, es.g, es.shape)
    poisson_E!(es)
    es.primed[] = false                 # re-arm the one-time priming for the next step
    es.last_dt[] = zero(T)
    return es
end

"""
    step_espic!(es, electrons, dt)

Advance one leapfrog step: gather E → Boris kick (B=0) → drift → periodic wrap →
deposit density → solve Poisson. When `dt` changes, the velocity kick spans
`(last_dt + dt)/2` between the preceding and next half levels; positions advance
by `dt`. A zero timestep leaves both the state and its time staggering unchanged.
A nonzero `dt` below `2*floatmin(T)` throws an `ArgumentError` before any state
changes. Priming, kicks and drifts follow the normwise range contract of
[`boris_kick`](@ref); a primed velocity that exceeds `T` throws an `ArgumentError`.
"""
function step_espic!(es::Electrostatic1D{T}, e::ParticleSet{1,T}, dt::Real) where {T}
    _require_espic_electrons(e)
    dtT = _require_resolved_dt(
        "step_espic!",
        _validated_nonnegative_dt(T, dt; name = "step_espic!"),
        dt,
    )
    iszero(dtT) && return es            # dt=0 no-op: do not consume the one-time priming
    _resize_espic_particle_workspaces!(es, nparticles(e))
    g = es.g
    gather_scalar!(es.Ep, es.E, e, g, es.shape)
    _espic_push!(e, (es.Ep,), g, dtT, es.primed[], es.last_dt[])
    es.primed[] = true
    density!(es.ne, e, g, es.shape)
    poisson_E!(es)
    es.last_dt[] = dtT
    return es
end

function step_espic!(es::ElectrostaticPIC{D,T}, e::ParticleSet{D,T}, dt::Real) where {D,T}
    _espic_require_scalar(es)
    _require_espic_electrons(e)
    dtT = _require_resolved_dt(
        "step_espic!",
        _validated_nonnegative_dt(T, dt; name = "step_espic!"),
        dt,
    )
    iszero(dtT) && return es            # dt=0 no-op: do not consume the one-time priming
    _resize_espic_particle_workspaces!(es, nparticles(e))
    g = es.g
    gather_vector!(es.Ep, es.E, e, g, es.shape)
    _espic_push!(e, es.Ep, g, dtT, es.primed[], es.last_dt[])
    es.primed[] = true
    density!(es.ne, e, g, es.shape)
    poisson_E!(es)
    es.last_dt[] = dtT
    return es
end

"Electrostatic field energy ∫ ½ E² dx, retaining finite complete-expression range."
field_energy(es::Electrostatic1D) = _espic_field_energy((es.E,), es.g.dx)
field_energy(es::ElectrostaticPIC) = _espic_field_energy(es.E, es.g.dx)

function _espic_field_energy(E, dx::NTuple{D,T}) where {D,T}
    if T === Float32
        value = _field_energy_float32(E, (), 1.0, dx)
        value === nothing || return value
    end
    # Retain the scalar/dimension-parametric historical summation order. The
    # shared field-energy finisher repairs only lost range for Float64.
    s = sum(sum(abs2, component) for component in E)
    minimum_e2 = T(Inf)
    for component in E, value in component
        iszero(value) || (minimum_e2 = min(minimum_e2, value^2))
    end
    return _em_field_energy_finish(E, (), one(T), dx, s, minimum_e2, T(Inf))
end

# Embed the longitudinal compatibility buffer in the physical three-vector.
# Separate tuple arities make every accessed field component explicit.
@inline _espic_particle_field(Ep::Tuple{V}, p, ::Type{T}) where {V,T} = (Ep[1][p], zero(T), zero(T))
@inline _espic_particle_field(Ep::NTuple{3}, p, ::Type{T}) where {T} =
    (Ep[1][p], Ep[2][p], Ep[3][p])

# The scalar electron and arbitrary-population paths share exactly this kick,
# priming and drift. The 1D compatibility state carries only longitudinal E.
# Priming, kick and drift keep their native order for ordinary inputs and follow
# the normwise range contract of kinematics_range.jl; a primed velocity that
# exceeds T throws an ArgumentError.
function _espic_push!(ps::ParticleSet{D,T}, Ep::NTuple{C}, g, dt::T, primed, last_dt) where {D,T,C}
    factor = _validated_boris_factor(ps)
    qm = _boris_native_factor(factor)
    kick_dt = primed ? last_dt / 2 + dt / 2 : dt
    indices = eachindex(ps.weight)
    if !primed
        h = dt / 2
        hq = h * qm
        if _es_prime_batch_certificate(ps.v, Ep, h, factor, hq, C, indices)
            _espic_prime!(ps, Ep, h, factor, hq, Val(false))
        else
            _espic_prime!(ps, Ep, h, factor, hq, Val(true))
        end
    end
    z = zero(T)
    hk = qm * kick_dt / 2
    velocities = ntuple(c -> c <= C ? ps.v[c] : z, Val(3))
    scales = _boris_batch_scales(velocities, _espic_kick_fields(Ep, z), (z, z, z), hk, indices)
    kick, vbound = _boris_batch_admission(ps, hk, factor, kick_dt, scales...)
    if kick && _coordinate_batch_certified(ps, _coordinate_batch_max(ps.x, T), dt, vbound)
        _espic_kick_drift!(ps, Ep, factor, dt, kick_dt, Val(false))
    else
        _espic_kick_drift!(ps, Ep, factor, dt, kick_dt, Val(true))
    end
    _require_finite_particle_velocities(ps, "electrostatic stepping")
    # The boundary owner validates all proposed positions before wrapping any.
    apply_periodic!(ps, ntuple(_ -> zero(T), D), g.L)
    return ps
end

# Field components of the kick as a three-vector of arrays (absent longitudinal-
# compatibility components are zero, as in the kick loop).
@inline _espic_kick_fields(Ep::Tuple{V}, z) where {V} = (Ep[1], z, z)
@inline _espic_kick_fields(Ep::NTuple{3}, z) = Ep

function _espic_prime!(
    ps::ParticleSet{D,T},
    Ep::NTuple{C},
    h,
    factor,
    hq,
    ::Val{guard},
) where {D,T,C,guard}
    @inbounds for c = 1:C, p in eachindex(ps.weight)
        ps.v[c][p] =
            guard ? _es_prime_component(ps.v[c][p], Ep[c][p], h, factor, hq) :
            ps.v[c][p] - hq * Ep[c][p]
    end
    return ps
end

function _espic_kick_drift!(
    ps::ParticleSet{D,T},
    Ep::NTuple{C},
    factor,
    dt,
    kick_dt,
    guard::Val,
) where {D,T,C}
    @inbounds for p in eachindex(ps.weight)
        # Boris with B=0 retains the established two-half-kick rounding order.
        v = ntuple(c -> c <= C ? ps.v[c][p] : zero(T), 3)
        E = _espic_particle_field(Ep, p, T)
        moved = _kick_eval(guard, v..., E..., zero(T), zero(T), zero(T), factor, kick_dt)
        for c = 1:C
            ps.v[c][p] = moved[c]
        end
        for d = 1:D
            ps.x[d][p] = _coordinate_eval(guard, ps.x[d][p], ps.v[d][p], dt)
        end
    end
    return ps
end

_espic_require_scalar(es::ElectrostaticPIC) =
    es.collection === nothing ? nothing :
    throw(ArgumentError("collection ElectrostaticPIC requires the ordered species vector"))

"""
    ElectrostaticPIC(g, species::AbstractVector; background_charge=0,
                     neutrality=:require, charge_rtol=64eps(T), shape=CIC(),
                     particle_coordinates=nothing)

Periodic CPU electrostatic PIC for ordered `ParticleSet{D,T}` populations, with
finite arbitrary charges, positive masses and independent writable strided storage.
The CPU mover retains original charge and mass when their derived quotient
overflows or underflows; deposited charge, fields and particle outputs must
still satisfy their documented range checks.
Use the same periodic `NGP()`, `CIC()`, `TSC()` or `PCS()` shape for charge
and force on every population. The default is `CIC()`.
`T` is Float32 or Float64. All populations share one electric field and one
leapfrog time level; call `init_espic!(es, species)` before stepping.

For Float32 collections, `particle_coordinates=:compensated` carries the Float64
rounding remainder of each accepted drift into the next one. Positions, gather,
deposition and fields remain Float32. The default preserves the original drift.
Initialization clears this history. After editing particles, call `poisson_E!`.
An added particle or a row with changed ID or position starts with zero remainder.
Keep particle slots stable when IDs and positions can coincide. Compensation
requires nearest rounding and gradual underflow.

`background_charge` is a fixed uniform charge density (`ε0=1`). `:require`
rejects total physical charge larger than `charge_rtol` times the sum of absolute
particle/background charges. The default tolerance covers floating-point
summation/deposition roundoff. `:neutralize` explicitly adds a uniform background
that cancels the mean source; `electrostatic_diagnostics` reports that charge.
Neither policy alters particle weights. The integer-count electron constructor
retains its historical neutralizing-background behavior.

`ne` stores electron-equivalent charge density `-sum(q_s*n_s)`, so `n0-ne` is
the total physical source. The collection and order are bound by initialization;
call `init_espic!` to replace/reorder populations. Initialization resets the phase
without converting velocities: supply physical full-time velocities when calling
it. Replacement populations must fit the constructor collection element type;
construct a new state when changing its storage types.
Particle growth requires new velocities at the
existing half level. There is no subcycling or independent species timestep.

Deposited charge and fields must fit T. Physical charge totals and neutrality
checks retain the exact represented weights, charges and box lengths.
Input failures leave physical fields, particles and phase unchanged. Collection
updates are staged, including arithmetic failures; scratch/FFT work may change.
Concurrent calls require independent solver states, populations and grids.
All particle leaves must support ordinary writes and expose aliases. Known
read-only `Base.Experimental.Const` and atomic-only storage reject, including
standard wrapper ancestry. OS protection changes and arbitrary custom setter
failures are outside the staged-publication guarantee.
"""
function ElectrostaticPIC(
    g::FourierGrid{D,T},
    species::AbstractVector;
    background_charge = zero(T),
    neutrality::Symbol = :require,
    charge_rtol = 64eps(T),
    shape = CIC(),
    particle_coordinates = nothing,
) where {D,T}
    _espic_require_shape(shape)
    1 <= D <= 3 || throw(ArgumentError("ElectrostaticPIC supports D = 1, 2, or 3"))
    neutrality in (:require, :neutralize) ||
        throw(ArgumentError("neutrality must be :require or :neutralize"))
    background = _require_finite_real("background_charge", background_charge, T)
    rtol = _require_finite_nonnegative_real("charge_rtol", charge_rtol, T)
    _espic_validate_collection_type(species, g)
    P = eltype(species)
    coordinates = _espic_coordinates(Val(D), T, particle_coordinates)
    work = _ElectrostaticCollectionWork{D,T,P,typeof(coordinates)}(
        neutrality,
        rtol,
        P[],
        _ElectrostaticHostParticle{D,T}[],
        ntuple(_ -> zeros(T, g.n), 3),
        zeros(T, g.n),
        zeros(T, g.n),
        Ref(false),
        coordinates,
    )
    es = ElectrostaticPIC{D,T,typeof(g),typeof(work),typeof(shape)}(
        g,
        shape,
        background,
        ntuple(_ -> zeros(T, g.n), 3),
        zeros(T, g.n),
        ntuple(_ -> T[], 3),
        Ref(false),
        Ref(zero(T)),
        work,
    )
    _espic_validate_species(es, species)
    return es
end

function _espic_collection(es::ElectrostaticPIC)
    work = es.collection
    work === nothing &&
        throw(ArgumentError("species vectors require ElectrostaticPIC(g, species; ...)"))
    return work
end

# Exact stored charge is needed to distinguish genuinely neutral states from
# products that merely round to the same value. The shared dyadic sum uses a
# bounded integer accumulator when the exponent spread permits it.
function _pic_collection_charges(g, background_density, species)
    particle = zero(Rational{BigInt})
    absolute = zero(Rational{BigInt})
    for ps in species
        term = _exact_rational(ps.q) * _exact_float_sum(ps.weight)
        particle += term
        absolute += abs(term) # Validated particle weights are nonnegative.
    end
    background = _exact_rational(background_density) * prod(_exact_rational, g.L)
    return (; particle, background, net = particle + background, scale = absolute + abs(background))
end

_espic_charges(es::ElectrostaticPIC, species) = _pic_collection_charges(es.g, es.n0, species)

function _espic_check_neutrality(work, charges)
    work.neutrality === :require &&
        abs(charges.net) > _exact_rational(work.charge_rtol) * charges.scale &&
        throw(
            ArgumentError(
                "periodic Poisson requires neutral total charge; supply background_charge or neutrality=:neutralize",
            ),
        )
    return nothing
end

function _espic_validate_collection_type(species, g::FourierGrid{D,T}) where {D,T}
    species isa AbstractVector{<:ParticleSet{D,T}} || throw(
        ArgumentError("species must be a typed vector matching the grid dimension and precision"),
    )
    axes(species, 1) == Base.OneTo(length(species)) ||
        throw(ArgumentError("species vector must use one-based axes"))
    return nothing
end

function _espic_validate_storage(es::ElectrostaticPIC{D,T}, species) where {D,T}
    _espic_validate_collection_type(species, es.g)
    g, work = es.g, _espic_collection(es)
    fields = (es.E..., es.ne, work.E..., work.ne, work.density)
    for a in fields
        _require_grid_array(:electrostatic_field, a, g)
    end
    buffers = (
        fields...,
        es.Ep...,
        g.cbuf,
        g.tbuf,
        g.abuf,
        g.sbuf,
        g.midx...,
        g.kfull...,
        g.kvec...,
        g.ik...,
    )
    _espic_validate_coordinates(work.coordinates, species, work.staged, buffers)
    # A trial resizes and writes these rows before the field solve or a composed
    # source can reject it. Check even empty arrays before the first resize.
    for (i, ps) in enumerate(work.staged)
        _particle_components_mightalias(ps) &&
            throw(ArgumentError("electrostatic candidate components must not alias"))
        for j = 1:(i-1)
            _particle_sets_mightalias(ps, work.staged[j]) &&
                throw(ArgumentError("electrostatic candidates must have independent storage"))
        end
        for a in buffers
            _mightalias_particle_storage(a, ps) &&
                throw(ArgumentError("electrostatic candidates must not alias solver storage"))
        end
    end
    for (i, ps) in enumerate(species)
        _check_particle_storage_axes(ps)
        _require_particle_ordinary_stores(ps, "electrostatic collection")
        all(
            a -> a isa StridedVector && _particle_batch_injective(a),
            (ps.x..., ps.v..., ps.weight, ps.id, ps.tag),
        ) || throw(
            ArgumentError(
                "electrostatic collections require injective CPU strided particle storage",
            ),
        )
        _particle_components_mightalias(ps) &&
            throw(ArgumentError("electrostatic particle components must not alias"))
        for j = 1:(i-1)
            _particle_sets_mightalias(ps, species[j]) &&
                throw(ArgumentError("electrostatic populations must have independent storage"))
        end
        for a in buffers
            _mightalias_particle_storage(a, ps) &&
                throw(ArgumentError("electrostatic particles must not alias solver storage"))
        end
        for stage in work.staged
            _particle_sets_mightalias(ps, stage) &&
                throw(ArgumentError("electrostatic particles must not alias staged particles"))
        end
    end
    return nothing
end

function _espic_validate_species(es::ElectrostaticPIC{D,T}, species) where {D,T}
    _espic_validate_storage(es, species)
    for ps in species
        _validated_boris_factor(ps)
        _validate_particle_positions(ps)
        _require_finite_particle_velocities(ps, "electrostatic stepping")
        all(w -> isfinite(w) && _stored_nonnegative(w), ps.weight) ||
            throw(ArgumentError("electrostatic weights must be finite and nonnegative"))
    end
    charges = _espic_charges(es, species)
    _espic_check_neutrality(_espic_collection(es), charges)
    return charges
end

function _pic_prepare_species_stages!(
    staged::Vector{_ElectrostaticHostParticle{D,T}},
    species,
) where {D,T}
    while length(staged) < length(species)
        push!(staged, ParticleSet{D,T}(0))
    end
    resize!(staged, length(species))
    for (stage, ps) in zip(staged, species)
        for (out, input) in zip(
            (stage.x..., stage.v..., stage.weight, stage.id, stage.tag),
            (ps.x..., ps.v..., ps.weight, ps.id, ps.tag),
        )
            resize!(out, length(input))
            copyto!(out, input)
        end
        stage.q, stage.m = ps.q, ps.m
    end
    return staged
end

function _espic_prepare_stages!(es::ElectrostaticPIC, species)
    work = _espic_collection(es)
    _pic_prepare_species_stages!(work.staged, species)
    return work
end

function _espic_collection_fields!(es, species)
    work = _espic_collection(es)
    _charge_density_sum!(work.ne, work.density, species, es.g, es.shape; sign = -one(eltype(es.ne)))
    all(isfinite, work.ne) ||
        throw(ArgumentError("electrostatic deposited charge exceeds numeric range"))
    _espic_poisson_E!(work.E, work.ne, es.g)
    all(a -> all(isfinite, a), work.E) ||
        throw(ArgumentError("electrostatic field exceeds numeric range"))
    return work
end

function _espic_publish_fields!(es, work)
    copyto!(es.ne, work.ne)
    foreach(copyto!, es.E, work.E)
    return es
end

function _espic_validate_owner_types(work, species)
    all(ps -> ps isa eltype(work.owners), species) || throw(
        ArgumentError(
            "electrostatic population storage type changed; construct a state for the new storage",
        ),
    )
    return nothing
end

function init_espic!(es::ElectrostaticPIC{D,T}, species::AbstractVector) where {D,T}
    _espic_validate_owner_types(_espic_collection(es), species)
    _espic_validate_species(es, species)
    work = _espic_collection_fields!(es, species)
    return _espic_publish_initialized!(es, work, species)
end

function _espic_publish_initialized!(es::ElectrostaticPIC{D,T}, work, species) where {D,T}
    _espic_publish_fields!(es, work)
    empty!(work.owners)
    append!(work.owners, species)
    if work.coordinates !== nothing
        empty!(work.coordinates.accepted)
        empty!(work.coordinates.proposed)
    end
    work.initialized[] = true
    es.primed[] = false
    es.last_dt[] = zero(T)
    return es
end

function _espic_collection_advance_candidate!(es, species, work, dtT)
    _espic_prepare_stages!(es, species)
    for (i, ps) in enumerate(work.staged)
        _resize_espic_particle_workspaces!(es, nparticles(ps))
        gather_vector!(es.Ep, es.E, ps, es.g, es.shape)
        _espic_push!(ps, es.Ep, es.g, dtT, es.primed[], es.last_dt[])
        # Keep the usual velocity and unwrapped range checks. Only replace
        # the staged position, using the still unmodified public origin.
        if work.coordinates !== nothing
            _espic_stage_coordinates!(work.coordinates, i, species[i], ps, dtT, es.g.L)
        end
    end
    _espic_collection_fields!(es, work.staged)
    return work
end

function _espic_collection_publish!(es, species, work, dtT; primed::Bool = true)
    for (ps, stage) in zip(species, work.staged)
        foreach(copyto!, ps.x, stage.x)
        foreach(copyto!, ps.v, stage.v)
    end
    _espic_publish_fields!(es, work)
    history = work.coordinates
    if history !== nothing
        history.accepted, history.proposed = history.proposed, history.accepted
    end
    es.primed[] = primed
    es.last_dt[] = dtT
    return es
end

function step_espic!(es::ElectrostaticPIC{D,T}, species::AbstractVector, dt::Real) where {D,T}
    dtT = _require_resolved_dt(
        "step_espic!",
        _validated_nonnegative_dt(T, dt; name = "step_espic!"),
        dt,
    )
    _espic_validate_species(es, species)
    work = _espic_collection(es)
    work.initialized[] ||
        throw(ArgumentError("initialize the electrostatic species collection before stepping"))
    _espic_require_bound_species(work, species)
    all(a -> all(isfinite, a), es.E) || throw(ArgumentError("electrostatic field must be finite"))
    iszero(dtT) && return es
    _espic_collection_advance_candidate!(es, species, work, dtT)
    return _espic_collection_publish!(es, species, work, dtT)
end

"""
    electrostatic_diagnostics(es::ElectrostaticPIC, species)

Particle/background charge, explicitly neutralizing charge, deposited charge,
particle momentum, kinetic energy, shared field energy (once), and total energy.
Particle/background charge totals are exact Rational{BigInt} sums of the stored
inputs; deposited charge also retains the complete represented grid integral.
`velocity_time_offset` is `-last_dt/2` after stepping: energies use stored
half-time velocities and full-time E, without silently centering velocities.
The integrator converges in energy; this is not an exact discrete energy law.
"""
function electrostatic_diagnostics(es::ElectrostaticPIC{D,T}, species::AbstractVector) where {D,T}
    charges = _espic_validate_species(es, species)
    work = _espic_collection(es)
    work.initialized[] ||
        throw(ArgumentError("initialize the electrostatic species collection before diagnostics"))
    _espic_require_bound_species(work, species)
    kinetic = kinetic_energy(species)
    field = field_energy(es)
    neutralizing = work.neutrality === :neutralize ? -charges.net : zero(charges.net)
    return (
        particle_charge = charges.particle,
        background_charge = charges.background,
        neutralizing_charge = neutralizing,
        net_charge = charges.net + neutralizing,
        deposited_charge = (_exact_rational(es.n0) * length(es.ne) - _exact_float_sum(es.ne)) *
                           prod(_exact_rational, es.g.dx),
        momentum = total_momentum(species),
        kinetic = kinetic,
        field = field,
        total = kinetic + field,
        velocity_time_offset = es.primed[] ? -es.last_dt[] / 2 : zero(T),
    )
end

function _espic_require_bound_species(work, species)
    length(work.owners) == length(species) &&
        all(a === b for (a, b) in zip(work.owners, species)) ||
        throw(ArgumentError("electrostatic population membership/order changed; call init_espic!"))
    return nothing
end
