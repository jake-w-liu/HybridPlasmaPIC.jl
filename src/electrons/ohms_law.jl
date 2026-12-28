# OhmsLaw.jl — generalized Ohm's law + Faraday + div control (from hybrid.jl)

"""
    ohms_law!(f, model, g)

Fill `f.E` from generalized Ohm's law using `f.n`, `f.ui`, `f.B`. Also updates
`f.J = ∇×B`, `f.gradp`, `f.ninv`, and the density-floor counter. Algebraic
closures recompute `f.pe`; [`EvolvingElectrons`](@ref) validates and reads its
stored pressure without changing it. Stored pressure must have independent
storage, and scalar CGL scratch must retain its empty layout.
[`TransportElectrons`](@ref) returns `E_force + ηJ − ηH∇²J`; it rejects
a density below `nfloor` before writing any output. Active hyperresistivity
requires its unscaled current Laplacian and final electric field to be finite;
nonfinite published values raise `ArgumentError`. A later error can leave partial
work in raw `ohms_law!` outputs. The coupled `init!` and `step!` owners restore
their public state on rejection.
"""
ohms_law!(f::HybridFields{D,T}, model::HybridModel, g::FourierGrid{D,T}) where {D,T} =
    _friction_ohms_law!(f, model, g, nothing)

# The same law with the friction of several ion species, or `nothing`.
function _friction_ohms_law!(
    f::HybridFields{D,T},
    model::_HybridModels,
    g::FourierGrid{D,T},
    friction,
) where {D,T}
    _validate_evolving_model(model, T)
    _evolves_pressure(model.closure) && _validate_hybrid_electron_storage(f, g, model.closure)
    # Direct calls keep only the full field, so the ion force is formed in place.
    if _transports_electrons(model.closure)
        _transport_ohms_law!(f, f.E, model, g)
        _add_friction_field!(f.E, f.J, friction)
        return f.E
    end
    if is_anisotropic(model.closure)
        # gyrotropic (CGL) path: pressure force is the tensor divergence ∇·P_e(n,B),
        # applied on all three E components. The `is_anisotropic` test is resolved at
        # compile time from the closure type, so scalar closures take the branch below
        # with zero overhead and byte-identical behavior.
        if model.closure isa EvolvingCGLElectrons
            _validate_transport_density(f.n, T(model.nfloor), "gyrotropic carried")
            foreach(a -> _validate_pressure_finite(a, "gyrotropic carried ion velocity"), f.ui)
        end
        _ohm_ninv!(f.ninv, f.n, T(model.nfloor), f.floor_count)
        _anisotropic_pressure_force!(f, f.n, f.B, model.closure, g)
        _ohm_Efield_aniso!(
            f.E,
            f.ui,
            f.B,
            f.J,
            f.lapJ,
            f.pforce,
            f.ninv,
            T(model.η),
            T(model.ηH),
            g,
        )
    else
        _ohm_E!(
            f.E,
            f.n,
            f.ui,
            f.B,
            f.J,
            f.lapJ,
            f.pe,
            f.gradp,
            f.ninv,
            model.closure,
            T(model.η),
            T(model.ηH),
            T(model.nfloor),
            f.floor_count,
            g,
        )
    end
    if model.closure isa EvolvingCGLElectrons
        foreach(a -> _validate_pressure_finite(a, "gyrotropic electric field"), f.E)
        foreach(a -> _validate_pressure_finite(a, "gyrotropic current"), f.J)
        _validate_pressure_finite(f.ninv, "gyrotropic reciprocal density")
    end
    _find_resistivity!(friction, model, f.n, f.pe)
    _add_friction_field!(f.E, f.J, friction)
    _add_viscosity!(f.E, friction, model, f.ui, f.J, f.ninv, g)
    _apply_electron_inertia!(f.E, T(model.de2), g)      # E_⊥ ← E_⊥/(1+d_e²k²) if de2>0
    return f.E
end

# FROZEN-moment part of Ohm's law (depends only on n, NOT B): electron pressure,
# its gradient, and 1/n with the density floor. During a B-subcycle n is frozen,
# so this is computed ONCE per step (via _ohm_prep!) and reused across every
# subcycle RHS evaluation instead of being recomputed each time — the gradient!
# (D inverse FFTs) was the dominant redundant cost. Writes pe, gradp, ninv, fc.
function _ohm_prep!(
    pe::Array{T,D},
    gradp::NTuple{D,<:Array{T,D}},
    ninv::Array{T,D},
    n::Array{T,D},
    closure::ElectronClosure,
    nfloor::T,
    fc::Base.RefValue{Int},
    g::FourierGrid{D,T},
) where {D,T}
    size(n) == g.n || throw(DimensionMismatch("n size $(size(n)) does not match grid size $(g.n)"))
    size(pe) == g.n ||
        throw(DimensionMismatch("pe size $(size(pe)) does not match grid size $(g.n)"))
    size(ninv) == g.n ||
        throw(DimensionMismatch("ninv size $(size(ninv)) does not match grid size $(g.n)"))
    for d = 1:D
        size(gradp[d]) == g.n || throw(
            DimensionMismatch("gradp[$d] size $(size(gradp[d])) does not match grid size $(g.n)"),
        )
    end
    if _evolves_pressure(closure)
        _validate_evolving_pressure(pe, g)
    else
        electron_pressure!(pe, n, closure)
    end
    gradient!(gradp, pe, g)                              # ∇p_e (D spatial comps)
    cnt = 0
    @inbounds for I in eachindex(n)
        nv = n[I]
        if nv < nfloor
            cnt += 1
            nv = nfloor
        end
        ninv[I] = _hybrid_density_inverse(nv, T)
    end
    fc[] = cnt
    return ninv
end

# B-DEPENDENT part of Ohm's law: E from an explicit (trial) B, using the
# pre-computed `gradp` and `ninv` from _ohm_prep!. Recomputes J = ∇×B (and ∇²J if
# ηH≠0) each call — these genuinely depend on B. Writes E, J, lapJ and
# reports finite-original-operand product-range events for bounded Faraday routing.
function _ohm_Efield!(
    E::NTuple{3,<:Array{T,D}},
    ui::NTuple{3,<:Array{T,D}},
    B::NTuple{3,<:Array{T,D}},
    J::NTuple{3,<:Array{T,D}},
    lapJ::NTuple{3,<:Array{T,D}},
    gradp::NTuple{D,<:Array{T,D}},
    ninv::Array{T,D},
    η::T,
    ηH::T,
    g::FourierGrid{D,T},
) where {D,T}
    size(ninv) == g.n ||
        throw(DimensionMismatch("ninv size $(size(ninv)) does not match grid size $(g.n)"))
    for c = 1:3
        size(E[c]) == g.n ||
            throw(DimensionMismatch("E[$c] size $(size(E[c])) does not match grid size $(g.n)"))
        size(ui[c]) == g.n ||
            throw(DimensionMismatch("ui[$c] size $(size(ui[c])) does not match grid size $(g.n)"))
        size(lapJ[c]) == g.n || throw(
            DimensionMismatch("lapJ[$c] size $(size(lapJ[c])) does not match grid size $(g.n)"),
        )
    end
    for d = 1:D
        size(gradp[d]) == g.n || throw(
            DimensionMismatch("gradp[$d] size $(size(gradp[d])) does not match grid size $(g.n)"),
        )
    end
    curl!(J, B, g)                                       # J = ∇×B
    if ηH != 0                                           # hyperresistivity ∇²J
        for c = 1:3
            laplacian!(lapJ[c], J[c], g)
        end
    end
    return _ohm_field_rows!(E, ui, B, J, lapJ, gradp, ninv, η, ηH)
end

# Pointwise Ohm owner shared by serial and actual-pencil orchestration.
# The default gradient is Dp and uses 1/n. A specific enthalpy gradient already
# has electric field units, so it needs scale one even in a completed row.
function _ohm_field_rows!(
    E::NTuple{3,<:Array{T,D}},
    ui::NTuple{3,<:Array{T,D}},
    B::NTuple{3,<:Array{T,D}},
    J::NTuple{3,<:Array{T,D}},
    lapJ::NTuple{3,<:Array{T,D}},
    gradp::NTuple{D,<:Array{T,D}},
    ninv::Array{T,D},
    η::T,
    ηH::T,
    pressure_scale::Union{Nothing,T} = nothing,
) where {D,T}
    Bx, By, Bz = B
    ux, uy, uz = ui
    Jx, Jy, Jz = J
    Ex, Ey, Ez = E
    gp = gradp
    LJx, LJy, LJz = lapJ
    source_risk = false
    @inbounds for I in eachindex(ninv)
        bx = Bx[I]
        by = By[I]
        bz = Bz[I]
        vx = ux[I]
        vy = uy[I]
        vz = uz[I]
        jx = Jx[I]
        jy = Jy[I]
        jz = Jz[I]
        inv = ninv[I]
        scale = pressure_scale === nothing ? inv : pressure_scale
        # Complete each signed represented-factor expression on a range event.
        # Spatial pressure is absent, rather than a zero subtraction, off-axis.
        e1, risk1 = _ohm_scalar_field_value(
            vy,
            vz,
            by,
            bz,
            jy,
            jz,
            inv,
            η,
            jx,
            ηH,
            LJx[I],
            gp[1][I],
            Val(true),
            scale,
        )
        e2, risk2 = _ohm_scalar_field_value(
            vz,
            vx,
            bz,
            bx,
            jz,
            jx,
            inv,
            η,
            jy,
            ηH,
            LJy[I],
            D >= 2 ? gp[2][I] : nothing,
            Val(true),
            scale,
        )
        e3, risk3 = _ohm_scalar_field_value(
            vx,
            vy,
            bx,
            by,
            jx,
            jy,
            inv,
            η,
            jz,
            ηH,
            LJz[I],
            D >= 3 ? gp[3][I] : nothing,
            Val(true),
            scale,
        )
        Ex[I] = e1
        Ey[I] = e2
        Ez[I] = e3
        source_risk |= risk1 | risk2 | risk3
    end
    return source_risk
end

# A component whose products leave the normal range is recomputed exactly and rounded once,
# so its error is at most half the subnormal spacing, eps*floatmin/2. Once the largest
# component is normal, that is below eps/2 of the field maximum, the bound of every rounded
# node, and the field can be differentiated. A field that underflows as a whole has no such
# bound.
function _ohm_field_resolved(E::NTuple{3,Array{T,D}}) where {T,D}
    return maximum(a -> maximum(abs, a), E) >= floatmin(T)
end

# Restore publishes the saved block, even when the refresh differs by one
# rounding unit. Both must meet the range required by the source products.
_ohm_field_resolved(fresh, stored) =
    _ohm_field_resolved(fresh) && (stored === nothing || _ohm_field_resolved(stored))

# A true zero factor is harmless. A subnormal product requests completion even
# when it is nonzero: later Hall scaling or signed cancellation can rescue it.
@inline function _ohm_product_needs_completion(a, b, product)
    (iszero(a) || iszero(b)) && return false
    return !isfinite(product) || abs(product) < floatmin(typeof(product))
end

@inline function _ohm_scalar_native(
    v1,
    v2,
    b1,
    b2,
    j1,
    j2,
    ninv,
    η,
    current,
    ηH,
    lap,
    pressure,
    ops::_ScalarOps = _DefaultScalarOps(),
    pressure_scale = ninv,
)
    m1, m2 = _scalar_mul(ops, v1, b2), _scalar_mul(ops, v2, b1)
    h1, h2 = _scalar_mul(ops, j1, b2), _scalar_mul(ops, j2, b1)
    cross = _scalar_sub(ops, h1, h2)
    hall, ohmic, hyper =
        _scalar_mul(ops, cross, ninv), _scalar_mul(ops, η, current), _scalar_mul(ops, ηH, lap)
    value = _scalar_sub(
        ops,
        _scalar_add(ops, _scalar_add(ops, -_scalar_sub(ops, m1, m2), hall), ohmic),
        hyper,
    )
    pressure_term = pressure === nothing ? zero(value) : _scalar_mul(ops, pressure, pressure_scale)
    pressure === nothing || (value = _scalar_sub(ops, value, pressure_term))
    cold =
        !isfinite(value) ||
        _ohm_product_needs_completion(v1, b2, m1) ||
        _ohm_product_needs_completion(v2, b1, m2) ||
        _ohm_product_needs_completion(j1, b2, h1) ||
        _ohm_product_needs_completion(j2, b1, h2) ||
        _ohm_product_needs_completion(cross, ninv, hall) ||
        _ohm_product_needs_completion(η, current, ohmic) ||
        _ohm_product_needs_completion(ηH, lap, hyper) ||
        (
            pressure !== nothing &&
            _ohm_product_needs_completion(pressure, pressure_scale, pressure_term)
        )
    return (value = value, needs_completion = cold)
end

@inline function _ohm_scalar_field_value(
    v1,
    v2,
    b1,
    b2,
    j1,
    j2,
    ninv,
    η,
    current,
    ηH,
    lap,
    pressure,
    ::Val{report} = Val(false),
    pressure_scale = ninv,
) where {report}
    native = _ohm_scalar_native(
        v1,
        v2,
        b1,
        b2,
        j1,
        j2,
        ninv,
        η,
        current,
        ηH,
        lap,
        pressure,
        _DefaultScalarOps(),
        pressure_scale,
    )
    value, cold = native.value, native.needs_completion
    if !cold
        return report ? (value, false) : value
    end
    # Only finite original operands select source-aware Faraday. Raw nonfinite
    # inputs retain their native propagation and existing caller error policy.
    risk =
        report &&
        all(isfinite, (v1, v2, b1, b2, j1, j2, ninv, η, current, ηH, lap)) &&
        (pressure === nothing || isfinite(pressure))
    completed = _ohm_scalar_field_value_cold(
        value,
        v1,
        v2,
        b1,
        b2,
        j1,
        j2,
        ninv,
        η,
        current,
        ηH,
        lap,
        pressure,
        pressure_scale,
    )
    return report ? (completed, risk) : completed
end

@noinline function _ohm_scalar_field_value_cold(
    native,
    v1,
    v2,
    b1,
    b2,
    j1,
    j2,
    ninv,
    η,
    current,
    ηH,
    lap,
    pressure,
    pressure_scale,
)
    operands = (v1, v2, b1, b2, j1, j2, ninv, η, current, ηH, lap)
    # Raw nonfinite inputs keep native propagation; model owners retain their
    # existing validation and transaction policy.
    all(isfinite, operands) && (pressure === nothing || isfinite(pressure)) || return native
    exact = _ohm_scalar_field_exact(
        v1,
        v2,
        b1,
        b2,
        j1,
        j2,
        ninv,
        η,
        current,
        ηH,
        lap,
        pressure,
        pressure_scale,
    )
    return _from_exact(typeof(native), exact)
end

# One unrounded constitutive expression serves scalar publication and the
# original-product Faraday path. J/gradp and rounded ninv remain represented inputs.
function _ohm_scalar_field_exact(
    v1,
    v2,
    b1,
    b2,
    j1,
    j2,
    ninv,
    η,
    current,
    ηH,
    lap,
    pressure,
    pressure_scale = ninv,
)
    qv1, qv2, qb1, qb2, qj1, qj2, qi, qη, qj, qηH, qlap =
        map(_exact_rational, (v1, v2, b1, b2, j1, j2, ninv, η, current, ηH, lap))
    exact = -(qv1 * qb2 - qv2 * qb1) + (qj1 * qb2 - qj2 * qb1) * qi + qη * qj - qηH * qlap
    pressure === nothing || (exact -= _exact_rational(pressure) * _exact_rational(pressure_scale))
    return exact
end

# Full Ohm's law (prep + field) in one call — used for the carried E (init! and
# end-of-step), which recomputes everything from the full-step density n.
function _ohm_E!(
    E::NTuple{3,<:Array{T,D}},
    n::Array{T,D},
    ui::NTuple{3,<:Array{T,D}},
    B::NTuple{3,<:Array{T,D}},
    J::NTuple{3,<:Array{T,D}},
    lapJ::NTuple{3,<:Array{T,D}},
    pe::Array{T,D},
    gradp::NTuple{D,<:Array{T,D}},
    ninv::Array{T,D},
    closure::ElectronClosure,
    η::T,
    ηH::T,
    nfloor::T,
    fc::Base.RefValue{Int},
    g::FourierGrid{D,T},
) where {D,T}
    _ohm_prep!(pe, gradp, ninv, n, closure, nfloor, fc, g)
    _ohm_Efield!(E, ui, B, J, lapJ, gradp, ninv, η, ηH, g)
    return E
end

# Full transport field E = E_force + ηJ from the ion force produced by the
# ideal kernel. The force is never recovered by subtracting rounded fields, and
# η = 0 publishes the ideal field bitwise. `E` may be `Eforce` (in place).
function _add_ohmic_field!(E, Eforce, J, η::T) where {T}
    for c = 1:3
        Ec, Fc, Jc = E[c], Eforce[c], J[c]
        if iszero(η)
            Ec === Fc || copyto!(Ec, Fc)
        else
            @inbounds for I in eachindex(Ec, Fc, Jc)
                Ec[I] = _ohmic_field_value(Fc[I], η, Jc[I])
            end
        end
    end
    return E
end

# Whether E of this model contains a resistive part in the precision T.
_has_resistive_field(model, ::Type{T}) where {T} = !(iszero(T(model.η)) && iszero(T(model.ηH)))

# F = E − (ηJ − ηH∇²J). The current and its Laplacian must belong to the Ohm's law of E. With
# electron inertia, E is the filtered field and its response to the current stays in F.
function _remove_resistive_field!(F, E, J, lapJ, model)
    T = eltype(E[1])
    η, ηH = T(model.η), T(model.ηH)
    for c = 1:3
        Fc, Ec, Jc, Lc = F[c], E[c], J[c], lapJ[c]
        if iszero(ηH)
            @. Fc = Ec - η * Jc
        else
            @. Fc = Ec - (η * Jc - ηH * Lc)
        end
    end
    return F
end

@inline function _ohmic_field_value(initial, η, current)
    product = η * current
    value = initial + product
    isfinite(value) && !_ohm_product_needs_completion(η, current, product) && return value
    return _ohmic_field_value_cold(value, initial, η, current)
end

@noinline function _ohmic_field_value_cold(native, initial, η, current)
    all(isfinite, (initial, η, current)) || return native
    exact = _exact_rational(initial) + _exact_rational(η) * _exact_rational(current)
    return _from_exact(typeof(native), exact)
end

@inline function _ordinary_transport_field_value(initial, η, current, ηH, lap)
    ohmic = iszero(η) ? initial : initial + η * current
    return ohmic - ηH * lap
end

@noinline function _complete_transport_field_value(initial, η, current, ηH, physical_lap)
    _validate_pressure_finite((initial, η, current, ηH), "transport field operands")
    exact =
        _exact_rational(initial) + _exact_rational(η) * _exact_rational(current) -
        _exact_rational(ηH) * physical_lap
    value = _from_exact(typeof(initial), exact)
    _validate_pressure_finite((value,), "transport hyperresistive electric field")
    return value
end

@inline function _transport_upmul(a::Float64, b::Float64)
    (iszero(a) || iszero(b)) && return 0.0
    return nextfloat(a * b)
end

@inline function _transport_upadd(a::Float64, b::Float64)
    iszero(a) && return b
    iszero(b) && return a
    return nextfloat(a + b)
end

@inline function _transport_product_needs_completion(a::T, b::T) where {T}
    return _ohm_product_needs_completion(a, b, a * b)
end

function _ordinary_transport_component!(E, ideal, J, lap, η::T, ηH::T, data) where {T}
    SpectralOperators._store_fft_output!(lap, data.values, data.input_scale)
    _validate_pressure_finite(lap, "transport current Laplacian")
    factor = nothing
    cold = false
    ideal_max, current_max, lap_max = 0.0, 0.0, zero(T)
    for I in eachindex(E, ideal, J, lap, data.values)
        initial, current, physical = ideal[I], J[I], lap[I]
        ideal_max = max(ideal_max, abs(Float64(initial)))
        current_max = max(current_max, abs(Float64(current)))
        lap_max = max(lap_max, abs(physical))
        value = _ordinary_transport_field_value(initial, η, current, ηH, physical)
        needs_completion =
            !isfinite(value) ||
            (!iszero(value) && abs(value) < floatmin(T)) ||
            _transport_product_needs_completion(η, current) ||
            _transport_product_needs_completion(ηH, physical)
        if needs_completion
            factor === nothing && (factor = _exact_binary_scale(data.input_scale, data.exponent))
            exact_lap = _exact_rational(real(data.values[I])) * factor
            value = _complete_transport_field_value(initial, η, current, ηH, exact_lap)
            cold = true
        end
        E[I] = value
    end
    # One successor encloses rounding of the restored physical Laplacian. An
    # infinite bound requests cold stage completion; it is never published.
    lap_upper = iszero(lap_max) ? 0.0 : Float64(nextfloat(lap_max))
    source_scale = _transport_upadd(
        _transport_upadd(ideal_max, _transport_upmul(Float64(η), current_max)),
        _transport_upmul(Float64(ηH), lap_upper),
    )
    return (; cold, source_scale)
end

@noinline function _scaled_transport_component!(E, ideal, J, lap, η, ηH, data)
    factor = _exact_binary_scale(data.input_scale, data.exponent)
    T = eltype(E)
    for I in eachindex(E, ideal, J, lap, data.values)
        physical = _exact_rational(real(data.values[I])) * factor
        value = _from_exact(T, physical)
        _validate_pressure_finite((value,), "transport current Laplacian")
        lap[I] = value
        E[I] = _complete_transport_field_value(ideal[I], η, J[I], ηH, physical)
    end
    return (; cold = true, source_scale = Inf)
end

# This one owner receives the ideal value before either resistive term is
# rounded. The ordinary branch retains the old eta=0 copy and finite order.
function _add_complete_transport_field!(E, ideal, J, lapJ, η::T, ηH::T, g) where {T}
    for c = 1:3
        _validate_pressure_finite(ideal[c], "transport ideal electric field")
        _validate_pressure_finite(J[c], "transport current")
    end
    cold, source_scale = false, 0.0
    for c = 1:3
        data = SpectralOperators.laplacian_scaled_data!(g, J[c])
        receipt =
            data.ordinary ?
            _ordinary_transport_component!(E[c], ideal[c], J[c], lapJ[c], η, ηH, data) :
            _scaled_transport_component!(E[c], ideal[c], J[c], lapJ[c], η, ηH, data)
        cold |= receipt.cold
        source_scale = _transport_upadd(source_scale, receipt.source_scale)
    end
    return (; cold, source_scale)
end

# Carried transport Ohm law: the ion force `Eforce` uses the ideal arithmetic
# and order of the canonical kernel; `f.E` receives the full field. The actual
# density is checked before any output is written.
function _transport_ohms_law!(
    f::HybridFields{D,T},
    Eforce::NTuple{3,<:Array{T,D}},
    model::_HybridModels,
    g::FourierGrid{D,T},
) where {D,T}
    nfloor = T(model.nfloor)
    _validate_transport_density(f.n, nfloor, "Ohm-law")
    _ohm_E!(
        Eforce,
        f.n,
        f.ui,
        f.B,
        f.J,
        f.lapJ,
        f.pe,
        f.gradp,
        f.ninv,
        model.closure,
        zero(T),
        zero(T),
        nfloor,
        f.floor_count,
        g,
    )
    η, ηH = T(model.η), T(model.ηH)
    iszero(ηH) && return _add_ohmic_field!(f.E, Eforce, f.J, η)
    _add_complete_transport_field!(f.E, Eforce, f.J, f.lapJ, η, ηH, g)
    return f.E
end

# ---------------------------------------------------------------- anisotropic (CGL) pressure

function _validate_anisotropic_pressure_force(
    Fp::NTuple{3,<:Array{T,D}},
    n::Array{T,D},
    B::NTuple{3,<:Array{T,D}},
    g::FourierGrid{D,T},
    bfloor::Real,
) where {D,T}
    bf = _require_finite_positive_real("bfloor", bfloor, T)
    size(n) == g.n || throw(DimensionMismatch("n size $(size(n)) does not match grid size $(g.n)"))
    for c = 1:3
        size(B[c]) == g.n ||
            throw(DimensionMismatch("B[$c] size $(size(B[c])) does not match grid size $(g.n)"))
        size(Fp[c]) == g.n ||
            throw(DimensionMismatch("Fp[$c] size $(size(Fp[c])) does not match grid size $(g.n)"))
    end
    return bf
end

@inline function _cgl_fft_input_scale(magnitude::T, gain::T, n::Int) where {T}
    isfinite(gain) && gain >= zero(T) ||
        throw(ArgumentError("CGL spectral multiplier bound must be finite and nonnegative"))
    iszero(magnitude) && return one(T)
    safe_magnitude = (floatmax(T) / T(8) / T(n)) / max(one(T), gain)
    magnitude <= safe_magnitude && return one(T)
    ratio = magnitude / safe_magnitude
    isfinite(ratio) || return floatmax(T)
    return ratio < floatmax(T) ? nextfloat(ratio) : floatmax(T)
end

@inline function _require_cgl_rescalable(field, scale)
    isone(scale) && return nothing
    @inbounds for value in field
        !iszero(value) &&
            iszero(value / scale) &&
            throw(
                ArgumentError("CGL pressure dynamic range is too wide for lossless FFT rescaling"),
            )
    end
    return nothing
end

function _cgl_gradient!(gradient, field::Array{T,D}, g::FourierGrid{D,T}) where {T,D}
    magnitude = maximum(abs, field; init = zero(T))
    isfinite(magnitude) || throw(ArgumentError("CGL perpendicular pressure must be finite"))
    gain = maximum(d -> maximum(abs, g.kvec[d]), 1:D)
    input_scale = _cgl_fft_input_scale(magnitude, gain, length(field))
    _require_cgl_rescalable(field, input_scale)
    if isone(input_scale)
        gradient!(gradient, field, g)
    else
        field ./= input_scale
        try
            gradient!(gradient, field, g)
            for d = 1:D
                gradient[d] .*= input_scale
            end
        finally
            field .*= input_scale
        end
    end
    return gradient
end

function _cgl_divergence!(out, vector, g::FourierGrid{D,T}) where {D,T}
    magnitude = zero(T)
    gain = zero(T)
    for d = 1:D
        magnitude = max(magnitude, maximum(abs, vector[d]; init = zero(T)))
        gain += maximum(abs, g.kvec[d])
    end
    isfinite(magnitude) || throw(ArgumentError("CGL field-aligned stress must be finite"))
    input_scale = _cgl_fft_input_scale(magnitude, gain, length(out))
    for d = 1:D
        _require_cgl_rescalable(vector[d], input_scale)
    end
    if isone(input_scale)
        divergence!(out, vector, g)
    else
        for d = 1:D
            vector[d] ./= input_scale
        end
        try
            divergence!(out, vector, g)
            out .*= input_scale
        finally
            for d = 1:D
                vector[d] .*= input_scale
            end
        end
    end
    return out
end

# If one spatial component dominates everywhere, resolve its diagonal
# from p_parallel and the two small transverse projections. This avoids
# subtracting derivatives of order p_perp to recover a small axial force.
# The identity needs a unit direction, so retain the original expansion
# whenever the magnitude floor is active.
@inline function _cgl_dominant_axis(x, y, z, D)
    abs(x) / 2 > max(abs(y), abs(z)) && return 1
    D >= 2 && abs(y) / 2 > max(abs(x), abs(z)) && return 2
    D >= 3 && abs(z) / 2 > max(abs(x), abs(y)) && return 3
    return 0
end

function _anisotropic_pressure_force_core!(
    Fp,
    n,
    B,
    closure,
    g,
    bvec,
    pperp,
    dp,
    gp,
    Vwork,
    divi,
    bf,
)
    D = ndims(n)
    Tfield = eltype(n)
    Bx, By, Bz = B
    bx, by, bz = bvec
    axis = _cgl_dominant_axis(first(Bx), first(By), first(Bz), D)
    axial = true
    parallel = first(Vwork)
    @inbounds for I in eachindex(n)
        magnitude = hypot(Bx[I], By[I], Bz[I])
        bm = max(magnitude, bf)
        isfinite(bm) || throw(ArgumentError("CGL magnetic-field magnitude must be finite"))
        bx[I] = Bx[I] / bm
        by[I] = By[I] / bm
        bz[I] = Bz[I] / bm
        pp = Tfield(cgl_pperp(closure, n[I], bm))  # p_⊥ = C_⊥ n|B|
        ppar = Tfield(cgl_ppar(closure, n[I], bm)) # p_∥ = C_∥ n³/|B|²
        (isfinite(pp) && isfinite(ppar)) ||
            throw(ArgumentError("CGL pressure exceeds numeric range"))
        pperp[I] = pp
        dp[I] = ppar - pp                          # Δp = p_∥ − p_⊥
        if axis != 0
            if magnitude < bf || _cgl_dominant_axis(Bx[I], By[I], Bz[I], D) != axis
                axis = 0
            else
                parallel[I] = ppar
                axial &= iszero(B[mod1(axis + 1, 3)][I]) && iszero(B[mod1(axis + 2, 3)][I])
            end
        end
    end
    if axis == 0
        _cgl_gradient!(gp, pperp, g)
    else
        for d = 1:D
            deriv!(gp[d], d == axis ? parallel : pperp, g, d)
        end
        if axial
            for d = 1:3
                d <= D ? copyto!(Fp[d], gp[d]) : fill!(Fp[d], zero(Tfield))
            end
            return Fp
        end
    end
    @inbounds for i = 1:3
        bi = bvec[i]
        for j = 1:D                                # V^(i)_j = Δp b_j b_i
            Vj = Vwork[j]
            bj = bvec[j]
            if i == j == axis
                a, b = bvec[mod1(i + 1, 3)], bvec[mod1(i + 2, 3)]
                for I in eachindex(n)
                    Vj[I] = -(dp[I] * a[I] * a[I] + dp[I] * b[I] * b[I])
                end
            else
                for I in eachindex(n)
                    Vj[I] = dp[I] * bj[I] * bi[I]
                end
            end
        end
        _cgl_divergence!(divi, Vwork, g)            # Σ_j ∂_j( Δp b_j b_i )
        Fi = Fp[i]
        if i <= D
            gpi = gp[i]
            for I in eachindex(n)
                Fi[I] = gpi[I] + divi[I]
            end
        else
            for I in eachindex(n)
                Fi[I] = divi[I]
            end
        end
    end
    return Fp
end

"""
    anisotropic_pressure_force!(Fp, n, B, closure::CGLElectrons, g; bfloor=1e-12) -> Fp

Compute the electron pressure-tensor divergence `∇·P_e` (a 3-vector, into the 3-tuple
`Fp`) for the gyrotropic CGL closure, `P_e = p_⊥ I + (p_∥ − p_⊥) bb`, `b = B/|B|`:

    [∇·P_e]_i = ∂_i p_⊥  +  Σ_{j=1}^{D} ∂_j( (p_∥−p_⊥) b_j b_i ),   i = 1,2,3

with `p_⊥ = C_⊥ n|B|`, `p_∥ = C_∥ n³/|B|²`. The first term is `∇p_⊥` (spatial
components only); the second is the divergence of the field-aligned stress, done with
`divergence!` over the `D` grid directions. In the isotropic limit `p_∥ = p_⊥` (`Δp=0`)
this reduces to `∇p_⊥`, i.e. the scalar `∇p_e`. `|B|` is floored by `bfloor` to protect
`b`. When one spatial component of B exceeds twice each other component in
magnitude everywhere and the floor is inactive, its diagonal uses
`p_∥ − (p_∥ − p_⊥) ∑_{j ≠ i} b_j²`. Differentiating the two contributions
separately preserves a weak parallel force in a strong perpendicular pressure.

Direct calls allocate their scratch. Solver calls reuse `HybridFields` workspaces so
repeated CGL Ohm and magnetic-subcycle evaluations do not allocate full grids.
"""
function anisotropic_pressure_force!(
    Fp::NTuple{3,<:Array{T,D}},
    n::Array{T,D},
    B::NTuple{3,<:Array{T,D}},
    closure::CGLElectrons,          # closure precision is independent of the field T (like the
    g::FourierGrid{D,T};            # scalar closures): the C⊥/C∥ constants promote into the loop
    bfloor::Real = 1e-12,
) where {D,T}
    bf = _validate_anisotropic_pressure_force(Fp, n, B, g, bfloor)
    bvec = ntuple(_ -> similar(n), 3)
    pperp = similar(n)
    dp = similar(n)
    gp = ntuple(_ -> similar(n), D)
    Vwork = ntuple(_ -> similar(n), D)
    divi = similar(n)
    return _anisotropic_pressure_force_core!(
        Fp,
        n,
        B,
        closure,
        g,
        bvec,
        pperp,
        dp,
        gp,
        Vwork,
        divi,
        bf,
    )
end

function _anisotropic_pressure_force!(
    f::HybridFields{D,T},
    n::Array{T,D},
    B::NTuple{3,<:Array{T,D}},
    closure::CGLElectrons,
    g::FourierGrid{D,T};
    bfloor::Real = 1e-12,
) where {D,T}
    bf = _validate_anisotropic_pressure_force(f.pforce, n, B, g, bfloor)
    size(f.cgl_dp) == g.n || throw(
        DimensionMismatch(
            "CGL pressure workspace size $(size(f.cgl_dp)) does not match grid size $(g.n)",
        ),
    )
    Vwork = ntuple(d -> f.lapJ[d], D)
    return _anisotropic_pressure_force_core!(
        f.pforce,
        n,
        B,
        closure,
        g,
        f.J,
        f.pe,
        f.cgl_dp,
        f.gradp,
        Vwork,
        f.pe,
        bf,
    )
end

_validate_hybrid_electron_storage(f, g, ::ElectronClosure) =
    _validate_evolving_pressure_storage(f, g)
_validate_hybrid_electron_storage(f, g, ::EvolvingCGLElectrons) =
    _validate_gyrotropic_field_storage(f, g)

# 1/n with the density floor — the closure-independent part of the Ohm prep, used by the
# anisotropic path (scalar closures keep computing this inside `_ohm_prep!`, untouched).
function _ohm_ninv!(ninv::Array{T,D}, n::Array{T,D}, nfloor::T, fc::Base.RefValue{Int}) where {T,D}
    cnt = 0
    @inbounds for I in eachindex(n)
        nv = n[I]
        if nv < nfloor
            cnt += 1
            nv = nfloor
        end
        ninv[I] = _hybrid_density_inverse(nv, T)
    end
    fc[] = cnt
    return ninv
end

# B-dependent E for a gyrotropic closure: identical to `_ohm_Efield!` except the electron
# pressure force is the precomputed (frozen) 3-vector `∇·P_e` (`pforce`) applied to ALL
# three components, rather than the scalar `∇p_e` on the spatial components only.
function _ohm_Efield_aniso!(
    E::NTuple{3,<:Array{T,D}},
    ui::NTuple{3,<:Array{T,D}},
    B::NTuple{3,<:Array{T,D}},
    J::NTuple{3,<:Array{T,D}},
    lapJ::NTuple{3,<:Array{T,D}},
    pforce::NTuple{3,<:Array{T,D}},
    ninv::Array{T,D},
    η::T,
    ηH::T,
    g::FourierGrid{D,T},
) where {D,T}
    size(ninv) == g.n ||
        throw(DimensionMismatch("ninv size $(size(ninv)) does not match grid size $(g.n)"))
    for c = 1:3
        size(E[c]) == g.n ||
            throw(DimensionMismatch("E[$c] size $(size(E[c])) does not match grid size $(g.n)"))
        size(ui[c]) == g.n ||
            throw(DimensionMismatch("ui[$c] size $(size(ui[c])) does not match grid size $(g.n)"))
        size(pforce[c]) == g.n || throw(
            DimensionMismatch("pforce[$c] size $(size(pforce[c])) does not match grid size $(g.n)"),
        )
        size(lapJ[c]) == g.n || throw(
            DimensionMismatch("lapJ[$c] size $(size(lapJ[c])) does not match grid size $(g.n)"),
        )
    end
    curl!(J, B, g)
    if ηH != 0
        for c = 1:3
            laplacian!(lapJ[c], J[c], g)
        end
    end
    Bx, By, Bz = B
    ux, uy, uz = ui
    Jx, Jy, Jz = J
    Ex, Ey, Ez = E
    Fx, Fy, Fz = pforce
    LJx, LJy, LJz = lapJ
    @inbounds for I in eachindex(ninv)
        bx = Bx[I]
        by = By[I]
        bz = Bz[I]
        vx = ux[I]
        vy = uy[I]
        vz = uz[I]
        jx = Jx[I]
        jy = Jy[I]
        jz = Jz[I]
        inv = ninv[I]
        # Same signed point expression, with tensor pressure on every component.
        Ex[I] = _ohm_scalar_field_value(vy, vz, by, bz, jy, jz, inv, η, jx, ηH, LJx[I], Fx[I])
        Ey[I] = _ohm_scalar_field_value(vz, vx, bz, bx, jz, jx, inv, η, jy, ηH, LJy[I], Fy[I])
        Ez[I] = _ohm_scalar_field_value(vx, vy, bx, by, jx, jy, inv, η, jz, ηH, LJz[I], Fz[I])
    end
    return E
end

# ---------------------------------------------------------------- electron inertia

@inline function _square_over_one_plus_square(q::T) where {T}
    if q <= one(T)
        q2 = q * q
        return q2 / (one(T) + q2)
    end
    iq = inv(q)
    return one(T) / (one(T) + iq * iq)
end

# Apply electron inertia to the E field — a no-op (byte-identical) when de2==0, the
# massless-electron default. The finite-electron-mass term of the generalized Ohm's law is
# the leading-order `(d_e²/n) ∂_t J` with J = ∇×B, which is divergence-free; substituting
# Faraday's law gives the implicit solve  (1 + d_e²∇×∇×) E = E₀ , i.e. per Fourier mode
#
#     Ê_⊥ ← Ê_⊥ / (1 + d_e²k²),   Ê_∥ unchanged,       P_⊥ = I − k̂k̂ᵀ
#
# equivalently  Ê ← Ê − (d_e²k²/(1+d_e²k²))·(Ê − k̂(k̂·Ê)). Only the k-transverse projection
# is filtered (regularizing the whistler / reconnection at the electron inertial scale); the
# longitudinal (electrostatic, e.g. −∇p_e/n) part passes exactly. Uses the Nyquist-zeroed
# first-derivative wavenumbers `kvec` (the discrete curl's, as in project_divfree!), so DC
# and pure-Nyquist modes — where the discrete ∇×∇× vanishes identically — pass unfiltered.
function _apply_electron_inertia!(
    E::NTuple{3,<:Array{T,D}},
    de2::T,
    g::FourierGrid{D,T},
) where {T,D}
    if de2 != zero(T)
        for c = 1:2, d = (c+1):3
            Base.mightalias(E[c], E[d]) && throw(
                ArgumentError("_apply_electron_inertia! components must not alias each other"),
            )
        end
        Ex = g.cbuf
        Ey = g.tbuf
        Ez = g.abuf
        Ex .= E[1]
        Ey .= E[2]
        Ez .= E[3]
        g.plan * Ex
        g.plan * Ey
        g.plan * Ez
        kx = g.kvec[1]
        ky = D >= 2 ? g.kvec[2] : kx
        kz = D >= 3 ? g.kvec[3] : kx
        @inbounds for I in CartesianIndices(Ex)
            wx = kx[I[1]]
            wy = D >= 2 ? ky[I[2]] : zero(T)
            wz = D >= 3 ? kz[I[3]] : zero(T)
            scale = max(abs(wx), abs(wy), abs(wz))
            if scale > 0
                nx = wx / scale
                ny = wy / scale
                nz = wz / scale
                n2 = nx * nx + ny * ny + nz * nz
                q = sqrt(de2) * scale * sqrt(n2)
                fac = _square_over_one_plus_square(q)
                lng = (nx * Ex[I] + ny * Ey[I] + nz * Ez[I]) / n2
                Ex[I] -= fac * (Ex[I] - nx * lng)
                Ey[I] -= fac * (Ey[I] - ny * lng)
                Ez[I] -= fac * (Ez[I] - nz * lng)
            end
        end
        g.iplan * Ex
        g.iplan * Ey
        g.iplan * Ez
        E[1] .= real.(Ex)
        E[2] .= real.(Ey)
        E[3] .= real.(Ez)
    end
    return E
end

# ---------------------------------------------------------------- Faraday + divergence

"""
    faraday_rhs!(dB, E, g)

Compute ∂B/∂t = −∇×E into `dB`.
"""
function faraday_rhs!(
    dB::NTuple{3,<:Array{T,D}},
    E::NTuple{3,<:Array{T,D}},
    g::FourierGrid{D,T},
) where {D,T}
    curl!(dB, E, g)
    return _faraday_negate!(dB)
end

function _faraday_negate!(dB::NTuple{3,<:Array{T,D}}) where {D,T}
    for c = 1:3
        dB[c] .*= -one(T)
    end
    return dB
end

# Bounded source capture for scalar de2=etaH=0 Hybrid stages. Preserve the
# collocation products, represented J/gradp and stored ninv, not a product rule
# or division by original density. Capture precedes pressure/heating scratch reuse.
function _ohm_ohmic_source_risk(J, η)
    iszero(η) && return false
    isfinite(η) || return false
    for component in J, current in component
        isfinite(current) && _ohm_product_needs_completion(η, current, η * current) && return true
    end
    return false
end

@noinline function _ohm_original_source(
    ui,
    B,
    J,
    gradp,
    ninv,
    η::T,
    g::FourierGrid{D,T},
) where {D,T}
    for a in (ui..., B..., J..., gradp..., ninv)
        _validate_pressure_finite(a, "original-product Ohm source")
    end
    _validate_pressure_finite((η,), "original-product Ohm coefficient")
    Q = Rational{BigInt}
    source = ntuple(_ -> Array{Complex{Q},D}(undef, g.n), Val(3))
    z = zero(T)
    @inbounds for I in eachindex(ninv)
        for (c, a, b) in ((1, 2, 3), (2, 3, 1), (3, 1, 2))
            value = _ohm_scalar_field_exact(
                ui[a][I],
                ui[b][I],
                B[a][I],
                B[b][I],
                J[a][I],
                J[b][I],
                ninv[I],
                η,
                J[c][I],
                z,
                z,
                c <= D ? gradp[c][I] : nothing,
            )
            source[c][I] = complex(value)
        end
    end
    return source
end

# A centered odd derivative annihilates a constant, and on an even axis also
# its alternating Nyquist profile. Test exact line profiles before any FFT.
function _ohm_source_axis_is_null(source::Array{C,D}, axis, g) where {C,D}
    g.n[axis] <= 2 && return true
    @inbounds for I in CartesianIndices(source)
        anchor = iseven(g.n[axis]) && iseven(I[axis]) ? 2 : 1
        reference = CartesianIndex(ntuple(d -> d == axis ? anchor : I[d], Val(D)))
        source[I] == source[reference] || return false
    end
    return true
end

# Range completion through the existing finite signed-digit FFT owner. Each
# FFT still rounds: this does not certify general-grid near-null accuracy.
# Only callers with a finite product-range event and nearest/gradual mode enter.
@noinline function _ohm_original_faraday_rhs!(
    out,
    source,
    physical_E,
    g::FourierGrid{D,T},
) where {D,T}
    for c = 1:3
        size(out[c]) == g.n || throw(DimensionMismatch("Faraday output must match the grid"))
        _validate_pressure_finite(physical_E[c], "original-product electric field")
        for k = 1:(c-1)
            Base.mightalias(out[c], out[k]) &&
                throw(ArgumentError("curl! output components must not alias each other"))
        end
        for a in physical_E
            Base.mightalias(out[c], a) &&
                throw(ArgumentError("curl! output components must not alias input components"))
        end
    end
    Q = Rational{BigInt}
    hats = ntuple(3) do c
        field = source[c]
        # Global DC is an exact null of every curl channel. Removing it also
        # keeps a large independent constant out of a tiny varying FFT band.
        dc = first(field)
        for I in eachindex(field)
            field[I] -= dc
        end
        active = any(axis -> axis != c && !_ohm_source_axis_is_null(field, axis, g), 1:D)
        return active ? _em_dyadic_transform(field, g) : nothing
    end
    nonzero, represented = false, false
    for (c, plus, plus_axis, minus, minus_axis) in _TRANSPORT_FARADAY_CHANNELS
        rate_hat = fill(zero(Complex{Q}), g.n)
        for (component, axis, sign) in ((plus, plus_axis, -1), (minus, minus_axis, 1))
            axis > D && continue
            hat = hats[component]
            hat === nothing && continue
            _ohm_source_axis_is_null(source[component], axis, g) && continue
            for I in CartesianIndices(rate_hat)
                rate_hat[I] += sign * _spectral_exact_complex(g.ik[axis][I[axis]]) * hat[I]
            end
        end
        spatial = _em_dyadic_transform(rate_hat, g, true)
        component_nonzero, component_represented =
            _publish_complete_rate!(out[c], map(real, spatial), "original-product magnetic rate")
        nonzero |= component_nonzero
        represented |= component_represented
    end
    nonzero &&
        !represented &&
        throw(ArgumentError("original-product magnetic rate rounds entirely to zero in $T"))
    return out
end

# Complete the linear constitutive/operator expression before separately rounded
# E publication: -curl(Eideal)-eta*curl(J)+etaH*curl(LJ). The ideal base comes
# from the unchanged Ohm owner; no resistive subtraction reconstructs its force.
const _TRANSPORT_FARADAY_CHANNELS = ((1, 3, 2, 2, 3), (2, 1, 3, 3, 1), (3, 2, 1, 1, 2))

function _transport_axis_varies(input::Array{T,D}, axis) where {T,D}
    @inbounds for I in CartesianIndices(input)
        reference = CartesianIndex(ntuple(d -> d == axis ? 1 : I[d], Val(D)))
        input[I] != input[reference] && return true
    end
    return false
end

# Inspect each source in its actual curl axes before the full-field mutation
# overwrites the ideal buffer. Constants and centered-null axes are inactive;
# other variation is conservative and never itself a nonzero-rate certificate.
function _transport_faraday_sources_active(ideal, J, η, ηH, g::FourierGrid{D}) where {D}
    for (_, plus, plus_axis, minus, minus_axis) in _TRANSPORT_FARADAY_CHANNELS
        for (component, axis) in ((plus, plus_axis), (minus, minus_axis))
            (axis > D || g.n[axis] <= 2) && continue
            _transport_axis_varies(ideal[component], axis) && return true
            if !iszero(η) || !iszero(ηH)
                _transport_axis_varies(J[component], axis) && return true
            end
        end
    end
    return false
end

@noinline function _complete_transport_faraday_rhs!(
    out::NTuple{3,<:Array{T,D}},
    ideal,
    J,
    η::T,
    ηH::T,
    g::FourierGrid{D,T},
) where {D,T}
    exact = zeros(Rational{BigInt}, g.n)
    nonzero, represented = false, false
    for (c, plus, plus_axis, minus, minus_axis) in _TRANSPORT_FARADAY_CHANNELS
        fill!(exact, zero(Rational{BigInt}))
        for (component, axis, sign) in ((plus, plus_axis, -one(T)), (minus, minus_axis, one(T)))
            axis > D && continue
            data = SpectralOperators.deriv_scaled_data!(g, ideal[component], axis)
            _add_exact_faraday_channel!(exact, data, _exact_rational(sign))
            if !iszero(η)
                data = SpectralOperators.deriv_scaled_data!(g, J[component], axis)
                _add_exact_faraday_channel!(exact, data, _exact_rational(sign) * _exact_rational(η))
            end
            if !iszero(ηH)
                data = SpectralOperators.deriv_laplacian_scaled_data!(g, J[component], axis)
                _add_exact_faraday_channel!(
                    exact,
                    data,
                    -_exact_rational(sign) * _exact_rational(ηH),
                )
            end
        end
        component_nonzero, component_represented =
            _publish_complete_rate!(out[c], exact, "complete transport magnetic rate")
        nonzero |= component_nonzero
        represented |= component_represented
    end
    nonzero &&
        !represented &&
        throw(ArgumentError("complete transport magnetic rate rounds entirely to zero in $T"))
    return nothing
end

function _add_exact_faraday_channel!(exact, data, coefficient)
    factor = coefficient * _exact_binary_scale(data.input_scale, data.exponent)
    for I in eachindex(exact, data.values)
        exact[I] += factor * _exact_rational(real(data.values[I]))
    end
    return nothing
end

"Discrete ∇·B into `out`; returns its L2 norm."
function magnetic_divergence!(
    out::Array{T,D},
    f::HybridFields{D,T},
    g::FourierGrid{D,T},
) where {D,T}
    divergence!(out, f.B, g)
    s = zero(T)
    @inbounds for x in out
        s += x * x
    end
    return sqrt(s)
end

"Project B onto its divergence-free part in place (preserving the k=0 mean field)."
project_b!(f::HybridFields{D,T}, g::FourierGrid{D,T}) where {D,T} = project_divfree!(f.B, g)

# ---------------------------------------------------------------- electron velocity

"""
    electron_velocity!(ue, ui, J, n; nfloor=1e-6)

Electron bulk velocity `u_e = u_i − J/n` (§6.4), with `J = ∇×B` the normalized
current and `n` the quasineutral density. `ue`, `ui`, `J` are 3-tuples of grid
arrays; `n` a grid array. The density floor protects the `1/n` division. `ue` may
alias `ui`. Returns `ue`.
"""
function electron_velocity!(
    ue::NTuple{3,<:Array{T,D}},
    ui::NTuple{3,<:Array{T,D}},
    J::NTuple{3,<:Array{T,D}},
    n::Array{T,D};
    nfloor = 1e-6,
) where {D,T}
    nf = _require_finite_positive_real("nfloor", nfloor, T)
    sz = size(n)
    # Validate EVERY component size before the @inbounds loop: a shorter ui[c]/J[c]
    # would otherwise be read out of bounds (silent UB) when iterating ue[c].
    for c = 1:3
        size(ue[c]) == sz ||
            throw(DimensionMismatch("ue[$c] size $(size(ue[c])) does not match n size $sz"))
        size(ui[c]) == sz ||
            throw(DimensionMismatch("ui[$c] size $(size(ui[c])) does not match n size $sz"))
        size(J[c]) == sz ||
            throw(DimensionMismatch("J[$c] size $(size(J[c])) does not match n size $sz"))
    end
    @inbounds for c = 1:3
        uec, uic, Jc = ue[c], ui[c], J[c]
        for I in eachindex(uec)
            uec[I] = uic[I] - Jc[I] / max(n[I], nf)
        end
    end
    return ue
end

"""
    electron_velocity!(ue, f::HybridFields, g; nfloor=1e-6)

Compute `J = ∇×B` into `f.J`, then the electron velocity `u_e = u_i − J/n` into
`ue` from the field state `f`. Returns `ue`.
"""
function electron_velocity!(
    ue::NTuple{3,<:Array{T,D}},
    f::HybridFields{D,T},
    g::FourierGrid{D,T};
    nfloor = 1e-6,
) where {D,T}
    curl!(f.J, f.B, g)
    return electron_velocity!(ue, f.ui, f.J, f.n; nfloor)
end

# ---------------------------------------------------------------- multi-species
