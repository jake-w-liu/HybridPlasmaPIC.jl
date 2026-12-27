# Axial induction uses the existing SBP derivative in Faraday and in
# the interior electric equation. The two tangential ideal traces are data.
const _OPEN_HALL_INERTIA_POLICY = :axial_sbp_ideal_electric_trace_current_inertia_v1
const _OPEN_HALL_OHMIC_POLICY = :axial_interior_ohmic_ideal_trace_isothermal_sink_v1
const _OPEN_HALL_MIXED_OHMIC_POLICY = :mixed_interior_ohmic_ideal_trace_external_sink_v1
const _OPEN_HALL_LEGACY_FRICTION_POLICY = :charge_square_species_drag_v1
const _OPEN_HALL_ROUNDED_FRICTION_POLICY = :charge_square_species_drag_v2
const _OPEN_HALL_FRICTION_POLICY = :charge_square_species_drag_v3
const _OpenHallInertiaWork =
    @NamedTuple{outward::NTuple{2,_OpenHallQ}, equation_residual::_OpenHallQ}
const _OpenHallInertiaWitness{D,T} = @NamedTuple{
    opening_magnetic::NTuple{3,Array{T,D}},
    opening_density::Array{T,D},
    opening_velocity::NTuple{3,Array{T,D}},
    work::_OpenHallInertiaWork,
}

# A resistive step transfers heat to the external reservoir.
# Keep the earlier inertia-only payload and its exact NamedTuple keys intact.
const _OpenHallOhmicWork =
    @NamedTuple{outward::NTuple{2,_OpenHallQ}, equation_residual::_OpenHallQ, joule::_OpenHallQ}
const _OpenHallOhmicWitness{D,T} = @NamedTuple{
    opening_magnetic::NTuple{3,Array{T,D}},
    opening_density::Array{T,D},
    opening_velocity::NTuple{3,Array{T,D}},
    work::_OpenHallOhmicWork,
    cumulative_joule::_OpenHallQ,
}
# With several ion species, `joule` is the heat of the whole friction and `ion` the work of the
# friction and of its field on the ions. The magnetic field loses the sum of both. The witness
# keeps the fields ηG and ηS of the opening moments, see src/electrons/species_friction.jl.
const _OpenHallFrictionWork = @NamedTuple{
    outward::NTuple{2,_OpenHallQ},
    equation_residual::_OpenHallQ,
    joule::_OpenHallQ,
    ion::_OpenHallQ,
}
const _OpenHallFrictionWitness{D,T} = @NamedTuple{
    opening_magnetic::NTuple{3,Array{T,D}},
    opening_density::Array{T,D},
    opening_velocity::NTuple{3,Array{T,D}},
    opening_friction::NTuple{4,Array{T,D}},
    work::_OpenHallFrictionWork,
    cumulative_joule::_OpenHallQ,
    cumulative_ion::_OpenHallQ,
}
const _OpenHallAxialWork = Union{_OpenHallInertiaWork,_OpenHallOhmicWork,_OpenHallFrictionWork}
const _OpenHallAxialRecord{D,T} = Union{
    Nothing,
    _OpenHallInertiaWitness{D,T},
    _OpenHallOhmicWitness{D,T},
    _OpenHallFrictionWitness{D,T},
}

# The friction of several ion species in the accepted state and at the end of a step. Both share
# the arrays `recoil` for the fields that push each species. `stage` has ηG and ηS for the flow
# of the magnetic field.
mutable struct _OpenHallFriction{D,T}
    accepted::_SpeciesFriction{D,T}
    trial::_SpeciesFriction{D,T}
    stage::NTuple{4,Array{T,D}}
end

struct _OpenHallCurrentInertia{D,T,M}
    coefficient::T
    resistivity::T
    diffusion_bound::_OpenHallQ
    projected::Bool
    ideal_model::M
    pivots::Vector{_DoubleFloat64}
    lower::Vector{_DoubleFloat64}
    left_trace::Vector{_DoubleFloat64}
    right_trace::Vector{_DoubleFloat64}
    rhs::Vector{_DoubleFloat64}
    ideal::NTuple{3,Array{T,D}}
    current::NTuple{3,Array{T,D}}
    rate_current::NTuple{3,Array{T,D}}
    witness::Base.RefValue{_OpenHallAxialRecord{D,T}}
    friction::Union{Nothing,_OpenHallFriction{D,T}}
end

_open_hall_rubs(model, count) = count > 1 && !_particle_stored_zero(model.η)
function _open_hall_make_friction(op::MixedShockOperators{D,T}, species) where {D,T}
    push = [ntuple(_ -> zeros(T, op.n), 3) for _ in species]
    accepted, trial = ntuple(_ -> _SpeciesFriction{D,T}(op.n; recoil = push), 2)
    foreach(w -> _set_friction_species!(w, species), (accepted, trial))
    return _OpenHallFriction{D,T}(accepted, trial, (accepted.field..., accepted.heat))
end

function _open_hall_inertia_coefficient(model, ::Type{T}) where {T}
    _particle_stored_zero(model.de2) && return zero(T)
    model.closure isa IsothermalElectrons{T} || throw(
        ArgumentError("open Hall current inertia requires grid-precision isothermal electrons"),
    )
    return _require_finite_positive_real("open Hall de2", model.de2, T)
end

function _open_hall_resistivity(model, ::Type{T}) where {T}
    _particle_stored_zero(model.η) && return zero(T)
    _mixed_density_law(model.closure, T) || throw(
        ArgumentError(
            "open Hall Ohmic induction requires grid-precision isothermal or polytropic electrons",
        ),
    )
    return _require_finite_positive_real("open Hall resistivity", model.η, T)
end

# For the homogeneous tangential trace, the interior block of DᵀHD/H
# has absolute row sums at most 1/dx². Each adjacent centred row contributes
# at most 1/2, and a one-sided face also contributes 1/2 after eliminating
# its fixed trace. Use a conservative bound, including the three-node grid.
# Applying (I + de2 K)⁻¹ to K maps λ to λ/(1 + de2 λ), monotonically.
function _open_hall_diffusion_bound(dx, de2, eta)
    Q = _exact_rational
    return Q(eta) / (Q(dx)^2 + Q(de2))
end

# Only the old isothermal row without a normal field uses the two tangential equations.
_open_hall_mixed_ohmic(op, model, normal) =
    !iszero(normal) || !all(isone, Base.tail(op.n)) || model.closure isa PolytropicElectrons
_open_hall_projected_ohmic(w) = w isa _OpenHallCurrentInertia && w.projected
_open_hall_axial(w) = w isa _OpenHallCurrentInertia && !w.projected

# With zero resistive field at the faces, SBP makes the diffusion operator -η C' P C in
# the volume norm, C = curl and P retaining the interior. The squared norm of each curl row
# is bounded by twice the sum of the two squared derivatives. The interior centered derivative
# has norm at most 1/dx, and a periodic derivative has the largest represented |k| as its norm.
# Orthogonal projection onto the magnetic constraint space cannot increase this bound.
function _open_hall_mixed_diffusion_bound(op, eta)
    Q = _exact_rational
    periodic = sum(axis -> Q(maximum(abs, axis.ky))^2, op.transverse)
    return 2 * Q(eta) * (inv(Q(op.dx[1])^2) + periodic)
end

function _open_hall_make_inertia(
    op::MixedShockOperators{D,T},
    model,
    species = (),
    normal = zero(T),
) where {D,T}
    coefficient = _open_hall_inertia_coefficient(model, T)
    resistivity = _open_hall_resistivity(model, T)
    iszero(coefficient) && iszero(resistivity) && return nothing
    projected = _open_hall_mixed_ohmic(op, model, normal)
    if !iszero(coefficient)
        all(isone, Base.tail(op.n)) ||
            throw(ArgumentError("open Hall axial induction needs singleton transverse axes"))
        iszero(normal) ||
            throw(ArgumentError("open Hall axial induction does not support a normal field"))
    end
    # The mixed Ohmic law is local. It needs none of the axial matrix factors.
    count = projected ? 0 : op.n[1]
    pivots, lower, left_trace, right_trace, rhs = ntuple(_ -> fill((0.0, 0.0), count), Val(5))
    fill!(pivots, (1.0, 0.0))
    dx = (Float64(op.dx[1]), 0.0)
    scale = _dd_div(_dd_div((Float64(coefficient), 0.0), dx), dx)

    # Each SBP derivative row has two nonzero coefficients with opposite
    # signs. Its weighted outer product contributes to H + de2 Dᵀ H D. All rows are divided by
    # the interior weight dx. A face has half of it and a difference over one cell instead of two.
    for i = 1:count
        lo, hi = max(1, i - 1), min(count, i + 1)
        weight = scale .* (hi - lo == 1 ? 1 / 2 : 1 / 4)
        pivots[lo] = _dd_add(pivots[lo], weight)
        pivots[hi] = _dd_add(pivots[hi], weight)
        if lo == 1
            hi < count && (left_trace[hi] = _dd_add(left_trace[hi], weight))
        elseif hi == count
            right_trace[lo] = _dd_add(right_trace[lo], weight)
        else
            lower[lo] = _dd_sub(lower[lo], weight)
        end
    end
    # All unknown-to-unknown links span two nodes. Eliminate the two
    # tridiagonal parity chains in one ordered LDLᵀ factorization.
    for i = 2:(count-3)
        entry = lower[i]
        lower[i] = _dd_div(entry, pivots[i])
        pivots[i+2] = _dd_sub(pivots[i+2], _dd_mul(lower[i], entry))
    end
    all(i -> 0 < pivots[i][1] < Inf, 2:(count-1)) ||
        throw(ArgumentError("open Hall current inertia requires positive finite interior pivots"))

    A() = zeros(T, op.n)
    ideal = HybridModel(model.closure; nfloor = model.nfloor)
    witness = Ref{_OpenHallAxialRecord{D,T}}(nothing)
    bound =
        projected ? _open_hall_mixed_diffusion_bound(op, resistivity) :
        _open_hall_diffusion_bound(op.dx[1], coefficient, resistivity)
    return _OpenHallCurrentInertia(
        coefficient,
        resistivity,
        bound,
        projected,
        ideal,
        pivots,
        lower,
        left_trace,
        right_trace,
        rhs,
        (A(), A(), A()),
        (A(), A(), A()),
        (A(), A(), A()),
        witness,
        _open_hall_rubs(model, length(species)) ? _open_hall_make_friction(op, species) : nothing,
    )
end

_open_hall_inertia(st) = st.work.inertia
_open_hall_ideal_model(st) =
    _open_hall_inertia(st) === nothing ? st.model : _open_hall_inertia(st).ideal_model
_open_hall_friction(st) =
    _open_hall_inertia(st) === nothing ? nothing : _open_hall_inertia(st).friction
_open_hall_friction_arrays(::Nothing) = ()
_open_hall_friction_arrays(friction::_OpenHallFriction) =
    (_friction_arrays(friction.accepted)..., _friction_moment_arrays(friction.trial)...)

# Completing the square in η|J|² + 2J·ηG + ηS gives the floor |ηG|²/η for ηS.
# Return the exact floor only for a violation. Resolve overlapping intervals exactly.
function _open_hall_friction_deficit(eta, field, heat)
    all(iszero, field) && return heat >= 0 ? nothing : zero(_OpenHallQ)
    square = sum(x -> _enclosed_square(_enclose(x)), field)
    (_enclose(eta) * _enclose(heat)).lower >= square.upper && return nothing
    Q = _exact_rational
    least = sum(x -> Q(x)^2, field) / Q(eta)
    return Q(heat) >= least ? nothing : least
end

# The friction of the state that `species` completes. Both faces keep the ideal electric field, so
# they have no friction.
function _open_hall_friction_moments!(st::OpenHallHybrid{D,T}, species) where {D,T}
    friction = _open_hall_friction(st)
    friction === nothing && return nothing
    w, nx = friction.trial, st.op.n[1]
    for (s, ps) in enumerate(species)
        _charged_moments!(
            (k, value) -> _from_exact(T, value),
            I -> _open_hall_end_node(I[1], nx) ? 1 : 2,
            (w.density[s], w.flux[s]...),
            st.work.moment,
            (ps,),
            st.op,
            st.shape,
            Val(:fold_x),
            _open_hall_cell_volumes(st.op),
        )
    end
    eta = _open_hall_inertia(st).resistivity
    _mix_friction!(w, eta)
    all(a -> all(isfinite, a), (w.field..., w.heat)) ||
        throw(ArgumentError("open Hall friction of the ion species exceeds the grid range"))
    for I in CartesianIndices(w.heat)
        if _open_hall_end_node(I[1], nx)
            foreach(a -> a[I] = zero(T), (w.field..., w.heat))
            continue
        end
        least = _open_hall_friction_deficit(eta, _vector_at(w.field, I), w.heat[I])
        if least !== nothing
            w.heat[I] = nextfloat(_from_exact(T, least))
            isfinite(w.heat[I]) ||
                throw(ArgumentError("open Hall friction heat exceeds the grid range"))
        end
    end
    return nothing
end

function _open_hall_stage_friction!(st)
    friction = _open_hall_friction(st)
    friction === nothing && return nothing
    friction.stage = (friction.accepted.field..., friction.accepted.heat)
    return nothing
end

# The end of a step becomes the accepted state.
function _open_hall_accept_friction!(st)
    friction = _open_hall_friction(st)
    friction === nothing && return nothing
    friction.accepted, friction.trial = friction.trial, friction.accepted
    return _open_hall_stage_friction!(st)
end

# The friction slows the species s down at the rate η n² q_s²/(P m_s). The velocity of a species
# relative to the others is multiplied by 1 - rate*h in a step, so rate*h may not exceed two.
function _open_hall_require_friction_step(st, h)
    friction = _open_hall_friction(st)
    friction === nothing && return nothing
    w, Q = friction.accepted, _exact_rational
    drag = maximum(k -> Q(w.ratio[k]) * Q(st.owners[k].q) / Q(st.owners[k].m), eachindex(w.ratio))
    crowd = maximum(I -> Q(st.fields.n[I]) * Q(w.share[I]), eachindex(w.share))
    rate = Q(_open_hall_inertia(st).resistivity) * crowd * drag
    Q(h) * rate <= 2 || throw(
        ArgumentError(
            "open Hall dt $h exceeds the friction limit $(Float64(2 / rate)) of its ion species",
        ),
    )
    return nothing
end

# The fields that push the species s.
function _open_hall_push_fields(st, s)
    friction = _open_hall_friction(st)
    friction === nothing && return st.work.force
    return (; E = friction.accepted.recoil[s], st.work.force.B)
end

_open_hall_inertia_arrays(::Nothing) = ()
_open_hall_inertia_arrays(inertia::_OpenHallCurrentInertia) = (
    inertia.pivots,
    inertia.lower,
    inertia.left_trace,
    inertia.right_trace,
    inertia.rhs,
    inertia.ideal...,
    inertia.current...,
    inertia.rate_current...,
    _open_hall_friction_arrays(inertia.friction)...,
)
_open_hall_inertia_storage(::Nothing, op) = nothing
function _open_hall_inertia_storage(inertia::_OpenHallCurrentInertia, op)
    for a in (inertia.pivots, inertia.lower, inertia.left_trace, inertia.right_trace, inertia.rhs)
        length(a) == (inertia.projected ? 0 : op.n[1]) || throw(
            DimensionMismatch("open Hall inertia factors or work differ from the axial geometry"),
        )
    end
    friction = _open_hall_friction_arrays(inertia.friction)
    for a in (inertia.ideal..., inertia.current..., inertia.rate_current..., friction...)
        if a isa Array{UInt8}
            size(a) == op.n || throw(DimensionMismatch("open Hall drift mask has the wrong shape"))
        else
            _mixed_array(a, op, "open Hall inertia work")
        end
    end
    return nothing
end

_open_hall_inertia_witness(st) =
    _open_hall_inertia(st) === nothing ? nothing : _open_hall_inertia(st).witness[]
_open_hall_inertia_witness_arrays(::Nothing) = ()
_open_hall_inertia_witness_arrays(witness) = (
    witness.opening_magnetic...,
    witness.opening_density,
    witness.opening_velocity...,
    get(witness, :opening_friction, ())...,
)

_open_hall_joule(::Nothing) = zero(_OpenHallQ)
_open_hall_joule(witness) = get(witness.work, :joule, zero(_OpenHallQ))
_open_hall_total_joule(::Nothing) = zero(_OpenHallQ)
_open_hall_total_joule(witness) = get(witness, :cumulative_joule, zero(_OpenHallQ))
_open_hall_ion_friction(::Nothing) = zero(_OpenHallQ)
_open_hall_ion_friction(work) = get(work, :ion, zero(_OpenHallQ))
_open_hall_total_ion_friction(::Nothing) = zero(_OpenHallQ)
_open_hall_total_ion_friction(witness) = get(witness, :cumulative_ion, zero(_OpenHallQ))

_open_hall_interior(op) =
    CartesianIndices(ntuple(d -> d == 1 ? (2:(op.n[1]-1)) : (1:op.n[d]), length(op.n)))

# E = E₀ + ηG + ηJ at each interior node. A push already holds R_s - ηJ. Subtract it from
# E₀ + ηG directly, so cancellation of a large common ηJ cannot discard the ion force.
function _open_hall_mixed_ohmic!(electric, inertia, op, current, pushes, drag)
    eta = Float64(inertia.resistivity)
    for c = 1:3
        values = electric[c]
        copyto!(inertia.ideal[c], values)
        for I in _open_hall_interior(op)
            extra = drag === nothing ? 0.0 : Float64(drag[c][I])
            force = _eft_two_sum(Float64(values[I]), extra)
            field = _dd_add(force, _eft_two_product(eta, Float64(current[c][I])))
            values[I] = _open_hall_round(eltype(values), field, "electric field")
            isempty(pushes) || _open_hall_push!(pushes, c, I, force)
        end
    end
    # All species see the unmodified ideal electric trace on both faces.
    for push in pushes, c = 1:3, side = 1:2, I in CartesianIndices(Base.tail(op.n))
        K = _mixed_face_node(op, side, I)
        push[c][K] = electric[c][K]
    end
    return nothing
end

# Turn the ideal field into the whole field. `sat` is the magnetic penalty of both faces, whose
# current also moves the electrons. `drag` is the field ηG of the friction between species.
# Each entry of `pushes` has the extra friction of its ions beyond ηJ, and this function replaces
# it inside the domain by the field that pushes them. Pairs of numbers hold the fields until each
# result is rounded to the grid, so a large ηJ cannot erase a small ion force by cancellation.
function _open_hall_inertia_filter!(
    electric,
    inertia::_OpenHallCurrentInertia,
    op,
    current,
    sat,
    pushes = (),
    drag = nothing,
)
    if inertia.projected
        return _open_hall_mixed_ohmic!(electric, inertia, op, current, pushes, drag)
    end
    count = op.n[1]
    rhs = inertia.rhs
    eta = Float64(inertia.resistivity)
    ohmic(c, i) = _eft_two_product(eta, Float64(current[c][i]))
    for c = 2:3
        values = electric[c]
        copyto!(inertia.ideal[c], values)
        # Faces are fixed to their ideal values. Only the free electric rows
        # have a resistive source. No normal current exists on the axial grid.
        for i = 2:(count-1)
            rhs[i] = _dd_add(ohmic(c, i), Float64(values[i]))
            drag === nothing || (rhs[i] = _dd_add(rhs[i], Float64(drag[c][i])))
        end
        iszero(inertia.coefficient) ||
            _open_hall_inertia_solve!(rhs, inertia, op, values, c == 2 ? (sat[3], -1) : (sat[2], 1))
        for i = 2:(count-1)
            values[i] = _open_hall_round(eltype(values), rhs[i], "electric field")
            isempty(pushes) || _open_hall_push!(pushes, c, i, _dd_sub(rhs[i], ohmic(c, i)))
        end
    end
    drag === nothing && return nothing
    # The axial grid has no current along x, but species with different velocities rub there.
    for i = 2:(count-1)
        field = _eft_two_sum(Float64(electric[1][i]), Float64(drag[1][i]))
        electric[1][i] = _open_hall_round(eltype(electric[1]), field, "electric field")
        _open_hall_push!(pushes, 1, i, field)
    end
    return nothing
end

# Solve (I - de2 D²)E = rhs inside, with E given by `values` at both faces. The current of the
# penalty adds de2*curl(sat), which reaches only the rows beside the faces. `source` holds the
# component of the penalty in this curl, and `sign` the sign of its derivative. Fields so large
# that their product with de2/dx² exceeds the Float64 range end as an error of the caller.
function _open_hall_inertia_solve!(rhs, inertia, op, values, (source, sign))
    (; pivots, lower, left_trace, right_trace) = inertia
    count = op.n[1]
    coefficient = (sign * Float64(inertia.coefficient), 0.0)
    weight = _dd_div(coefficient, (2 * Float64(op.dx[1]), 0.0))
    rhs[2] = _dd_sub(rhs[2], _dd_mul(weight, Float64(source[1])))
    rhs[count-1] = _dd_add(rhs[count-1], _dd_mul(weight, Float64(source[count])))
    left, right = Float64(values[1]), Float64(values[count])
    for i = 2:(count-1)
        traces = _dd_add(_dd_mul(left_trace[i], left), _dd_mul(right_trace[i], right))
        rhs[i] = _dd_add(rhs[i], traces)
    end
    for i = 2:(count-3)
        rhs[i+2] = _dd_sub(rhs[i+2], _dd_mul(lower[i], rhs[i]))
    end
    for i = 2:(count-1)
        rhs[i] = _dd_div(rhs[i], pivots[i])
    end
    for i = (count-3):-1:2
        rhs[i] = _dd_sub(rhs[i], _dd_mul(lower[i], rhs[i+2]))
    end
    return nothing
end

@inline function _open_hall_round(::Type{T}, pair::_DoubleFloat64, name) where {T}
    value = T(first(pair)) + zero(T) # A zero gets the positive sign.
    isfinite(value) || throw(ArgumentError("open Hall axial $name exceeds grid range"))
    return value
end

function _open_hall_push!(pushes, c, i, field)
    for push in pushes
        kick = _dd_add(field, -Float64(push[c][i]))
        push[c][i] = _open_hall_round(eltype(push[c]), kick, "ion force")
    end
    return nothing
end

function _open_hall_weighted_field_energy(st, B)
    sums = st.work.projection.exact_sums
    magnetic = _open_hall_magnetic(B, st.op, sums[1], sums[2])
    return _open_hall_inertia(st) === nothing ? magnetic :
           magnetic + _open_hall_current_energy(st, B)
end

function _open_hall_current_energy(st, B)
    inertia = _open_hall_inertia(st)
    (inertia === nothing || iszero(inertia.coefficient)) && return zero(_OpenHallQ)
    _mixed_curl!(inertia.current, B, st.op)
    sums = st.work.projection.exact_sums
    return _exact_rational(inertia.coefficient) *
           _open_hall_magnetic(inertia.current, st.op, sums[1], sums[2])
end

function _open_hall_require_inertial_projection(st, output, input)
    _open_hall_axial(_open_hall_inertia(st)) || return nothing
    all(iszero, output[1]) && all(d -> output[d] == input[d], 2:3) || throw(
        _OpenHallRetry(:inertial_projection, "axial projection must preserve the Faraday rows"),
    )
    return nothing
end

# Set `rate` to -curl(E) and `total` to its sum with the penalty of the faces, and check that the
# electric field follows from the current of the whole rate. Both rates may share their storage.
function _open_hall_inertia_response!(st, inertia, electric, rate, total, drag = nothing)
    op = st.op
    _mixed_curl!(rate, electric, op)
    _faraday_negate!(rate)
    _open_hall_add_sat!(total, rate, st.work.sat)
    iszero(inertia.coefficient) || _mixed_curl!(inertia.rate_current, total, op)
    c = st.controls.projection
    residual = zero(_OpenHallQ)
    inside = _open_hall_interior(op)
    for d = (inertia.projected ? 1 : 2):3
        # The five numbers of each equation: E = ideal + ηJ + drag + de2*∂J/∂t.
        inertial = !iszero(inertia.coefficient)
        row(i) = (
            electric[d][i],
            inertia.ideal[d][i],
            st.work.hall.J[d][i],
            drag === nothing ? zero(eltype(electric[d])) : drag[d][i],
            inertial ? inertia.rate_current[d][i] : zero(eltype(electric[d])),
        )
        defect = _open_hall_ohm_defect(row, inside, inertia)
        # The fields alone nearly always give a sufficient scale.
        scale = _exact_rational(maximum(i -> max(abs(row(i)[1]), abs(row(i)[2])), inside))
        if defect > c.atol + c.rtol * scale
            scale = max(scale, _open_hall_ohm_scale(row, inside, inertia))
            allowance = c.atol + c.rtol * scale
            defect <= allowance ||
                throw(_OpenHallRetry(:inertial_ohm_equation, (; axis = d, defect, allowance)))
        end
        residual = max(residual, defect)
    end

    return residual
end

# The largest defect of the electric equation, exactly. Pairs of numbers bracket each defect, and
# only the nodes that can have the largest one are evaluated with rational numbers.
function _open_hall_ohm_defect(row, inside, inertia)
    Q = _exact_rational
    coefficient, resistivity = inertia.coefficient, inertia.resistivity
    # The defect and a bound of its error. The operations lose less than 2^-96 of the sizes, the
    # result drops its low part, and a product below the normal range loses less than floatmin.
    function bracket(i)
        field, ideal, current, drag, rate = map(Float64, row(i))
        ohmic = _eft_two_product(Float64(resistivity), current)
        inertial = _eft_two_product(Float64(coefficient), rate)
        rest = _dd_add(_eft_two_sum(field, -ideal), -drag)
        defect = abs(first(_dd_sub(_dd_sub(rest, ohmic), inertial)))
        size = abs(field) + abs(ideal) + abs(drag) + abs(ohmic[1]) + abs(inertial[1])
        return defect, 0x1p-96 * size + 0x1p-52 * defect + floatmin(Float64)
    end
    least = -Inf
    for i in inside
        defect, error = bracket(i)
        isfinite(defect + error) && (least = max(least, defect - error))
    end
    largest = zero(_OpenHallQ)
    for i in inside
        defect, error = bracket(i)
        # A component that is zero everywhere has no defect at any node.
        (defect + error < least || all(iszero, row(i))) && continue
        field, ideal, current, drag, rate = map(Q, row(i))
        exact = field - ideal - drag - Q(resistivity) * current - Q(coefficient) * rate
        largest = max(largest, abs(exact))
    end
    return largest
end

function _open_hall_ohm_scale(row, inside, inertia)
    Q = _exact_rational
    return maximum(inside) do i
        _, _, current, drag, rate = map(Q, row(i))
        max(abs(Q(inertia.resistivity) * current + drag), abs(Q(inertia.coefficient) * rate))
    end
end

_open_hall_complete_inertia!(st, electric, B, ::Nothing, ion_force) = nothing
function _open_hall_complete_inertia!(st, electric, B, inertia::_OpenHallCurrentInertia, ion_force)
    hall, friction, sat = st.work.hall, inertia.friction, st.work.sat
    _open_hall_sat!(st, B)
    # The ions are pushed with the moments of the accepted state. Other fields belong to its end.
    moments = friction === nothing ? nothing : ion_force ? friction.accepted : friction.trial
    drag = moments === nothing ? nothing : moments.field
    pushes = if !ion_force || iszero(inertia.resistivity)
        ()
    elseif moments === nothing
        foreach(a -> fill!(a, zero(eltype(a))), hall.rate)
        (hall.rate,)
    else
        # The filter subtracts ηJ itself, so the common part is zero here.
        common = inertia.current
        foreach(a -> fill!(a, zero(eltype(a))), common)
        _carry_friction!(moments, common, hall.J, st.fields.n, inertia.resistivity)
        moments.recoil
    end
    _open_hall_inertia_filter!(electric, inertia, st.op, hall.J, sat, pushes, drag)
    try
        rate = inertia.current
        _open_hall_inertia_response!(st, inertia, electric, rate, rate, drag)
    catch err
        err isa _OpenHallRetry || rethrow()
        throw(
            ArgumentError(
                "completed open Hall axial electric field failed its represented interior equation",
            ),
        )
    end
    isempty(pushes) && return nothing
    if inertia.projected
        moments === nothing && foreach(copyto!, electric, hall.rate)
        return nothing
    end
    last_node = st.op.n[1]
    if moments === nothing
        for d = 2:3
            copyto!(electric[d], 2, hall.rate[d], 2, last_node - 2)
        end
    else
        # The ideal field of the faces pushes all species.
        for push in pushes, c = 1:3, i in (1, last_node)
            push[c][i] = electric[c][i]
        end
    end
    return nothing
end

# The rates without the penalty in `combined` and with it in `raw`, and their power without it.
function _open_hall_inertial_raw_rate!(st, inertia, B, n, ui)
    w, op = st.work, st.op
    hall = w.hall
    inertia.projected ||
        all(iszero, B[1]) ||
        throw(_OpenHallRetry(:inertial_longitudinal_field, "axial induction requires stored Bx=0"))
    underflows = _mixed_hall_electric!(B, n, ui, inertia.ideal_model, op, hall; out = w.combined)
    underflows &&
        throw(ArgumentError("open Hall axial induction: the Ohm field underflows as a whole"))
    sums = w.projection.exact_sums
    current_work = _open_hall_power(hall.J, hall.E, op, sums[1], sums[2])
    drag = inertia.friction === nothing ? nothing : inertia.friction.stage
    _open_hall_sat!(st, B)
    _open_hall_inertia_filter!(hall.E, inertia, op, hall.J, w.sat, (), drag)
    residual = _open_hall_inertia_response!(st, inertia, hall.E, w.combined, w.raw, drag)
    Q = _exact_rational
    de2 = Q(inertia.coefficient)
    budget = _mixed_magnetic_budget(B, hall.E, hall.J, w.combined, op, hall.exact_sums, hall.faces)
    current_power =
        iszero(de2) ? zero(de2) :
        de2 * _open_hall_power(hall.J, inertia.rate_current, op, sums[1], sums[2])
    area = prod(Q, Base.tail(op.dx))
    outward = ntuple(Val(2)) do side
        iszero(de2) && return zero(de2)
        i = side == 1 ? 1 : op.n[1]
        # The ideal electric trace is imposed at both faces. The remaining
        # current-energy rate on those fixed rows is a boundary reaction.
        -de2 *
        area *
        Q(op.sbp.H[i]) *
        sum(d -> Q(hall.J[d][i]) * Q(inertia.rate_current[d][i]), 2:3)
    end
    work = (outward = outward, equation_residual = residual)
    if !iszero(inertia.resistivity)
        square = _reset_product_sum!(sums[1]::_ExactProductSum)
        components = (inertia.projected ? 1 : 2):3
        for d in components, i in _open_hall_interior(op)
            _add_product!(square, hall.J[d][i], hall.J[d][i])
        end
        joule = Q(inertia.resistivity) * area * Q(op.dx[1]) * Q(square)
        current_work += joule
        if drag === nothing
            work = merge(work, (; joule))
        else
            volume = area * Q(op.dx[1])
            crossed = volume * sum(d -> _exact_array_dot(hall.J[d], drag[d]), components)
            ion = -crossed - volume * _exact_float_sum(drag[4])
            current_work += crossed
            work = merge(work, (; joule = joule + crossed - ion, ion))
        end
    end
    power = budget.magnetic_power + current_power
    poynting = budget.outward_poynting + sum(outward)
    return (
        magnetic_power = power,
        current_work = current_work,
        outward_poynting = poynting,
        identity_residual = power + current_work + poynting,
        inertia = work,
    )
end

function _open_hall_inertia_zero_work(st)
    z = zero(_OpenHallQ)
    work = (outward = (z, z), equation_residual = z)
    iszero(_open_hall_inertia(st).resistivity) && return work
    work = merge(work, (joule = z,))
    return _open_hall_friction(st) === nothing ? work : merge(work, (ion = z,))
end

_open_hall_inertia_add(::Nothing, ::Nothing) = nothing
function _open_hall_inertia_add(
    ::Union{Nothing,_OpenHallAxialWork},
    ::Union{Nothing,_OpenHallAxialWork},
)
    throw(ArgumentError("open Hall inertia stages must share the same work policy"))
end
_open_hall_inertia_add(a::_OpenHallInertiaWork, b::_OpenHallInertiaWork) = (
    outward = map(+, a.outward, b.outward),
    equation_residual = max(a.equation_residual, b.equation_residual),
)

_open_hall_inertia_add(a::_OpenHallOhmicWork, b::_OpenHallOhmicWork) = (
    outward = map(+, a.outward, b.outward),
    equation_residual = max(a.equation_residual, b.equation_residual),
    joule = a.joule + b.joule,
)

_open_hall_inertia_add(a::_OpenHallFrictionWork, b::_OpenHallFrictionWork) = (
    outward = map(+, a.outward, b.outward),
    equation_residual = max(a.equation_residual, b.equation_residual),
    joule = a.joule + b.joule,
    ion = a.ion + b.ion,
)

function _open_hall_inertia_quadrature(powers, coefficients)
    stages = map(power -> power.inertia, powers)
    all(stage -> typeof(stage) === typeof(first(stages)), stages) ||
        throw(ArgumentError("open Hall inertia quadrature requires matching stage work"))
    first(stages) === nothing && return nothing
    work = (
        outward = ntuple(side -> sum(i -> coefficients[i] * stages[i].outward[side], 1:4), Val(2)),
        equation_residual = maximum(stage -> stage.equation_residual, stages),
    )
    haskey(first(stages), :joule) || return work
    joule = sum(1:4) do i
        stage = stages[i]
        stage isa Union{_OpenHallOhmicWork,_OpenHallFrictionWork} ||
            throw(ArgumentError("missing open Hall Ohmic stage work"))
        coefficients[i] * stage.joule
    end
    work = merge(work, (; joule))
    first(stages) isa _OpenHallFrictionWork || return work
    ion = sum(i -> coefficients[i] * _open_hall_ion_friction(stages[i]), 1:4)
    return merge(work, (; ion))
end

function _open_hall_validate_inertia_witness(st::OpenHallHybrid{D,T}, witness, step) where {D,T}
    if _open_hall_inertia(st) === nothing || iszero(step)
        witness === nothing || throw(
            ArgumentError("open Hall requires an accepted inertial step for an inertia witness"),
        )
        return nothing
    end
    if iszero(_open_hall_inertia(st).resistivity)
        witness isa _OpenHallInertiaWitness{D,T} || throw(
            ArgumentError("advanced open Hall current inertia requires its latest opening witness"),
        )
    else
        expected =
            _open_hall_friction(st) === nothing ? _OpenHallOhmicWitness{D,T} :
            _OpenHallFrictionWitness{D,T}
        witness isa expected || throw(
            ArgumentError("advanced open Hall resistivity requires its latest opening witness"),
        )
        _open_hall_finite_scalars((witness.work.joule, witness.cumulative_joule))
        0 <= witness.work.joule <= witness.cumulative_joule &&
            (step > 1 || witness.cumulative_joule == witness.work.joule) ||
            throw(ArgumentError("open Hall Ohmic history has inconsistent reservoir heat"))
        if witness isa _OpenHallFrictionWitness
            _open_hall_finite_scalars((witness.work.ion, witness.cumulative_ion))
            step > 1 ||
                witness.cumulative_ion == witness.work.ion ||
                throw(ArgumentError("open Hall friction history has inconsistent ion work"))
        end
    end
    arrays = _open_hall_inertia_witness_arrays(witness)
    for a in arrays
        _mixed_array(a, st.op, "open Hall opening inertia data"; finite = true)
    end
    _mixed_noalias(
        (arrays..., st.fields.B..., st.fields.n, st.fields.ui...),
        "open Hall inertia witness",
    )
    floor = _open_hall_physics(st.model, T)
    axial = _open_hall_axial(_open_hall_inertia(st))
    valid = !axial || all(iszero, witness.opening_magnetic[1])
    valid && all(>=(floor), witness.opening_density) || throw(
        ArgumentError(
            "open Hall opening inertia density or longitudinal field is outside its domain",
        ),
    )
    if witness isa _OpenHallFrictionWitness
        η = _open_hall_inertia(st).resistivity
        Gx, Gy, Gz, heat = witness.opening_friction
        for I in CartesianIndices(heat)
            field = (Gx[I], Gy[I], Gz[I])
            if _open_hall_end_node(I[1], st.op.n[1])
                all(iszero, field) && iszero(heat[I]) ||
                    throw(ArgumentError("open Hall opening friction must vanish at both faces"))
            elseif _open_hall_friction_deficit(η, field, heat[I]) !== nothing
                throw(ArgumentError("open Hall opening friction permits negative heating"))
            end
        end
    end
    _open_hall_finite_scalars((witness.work.outward..., witness.work.equation_residual))
    witness.work.equation_residual >= 0 ||
        throw(ArgumentError("open Hall inertia witness has an invalid equation residual"))
    return nothing
end

function _open_hall_replay_inertia(st, witness, closing, h, report)
    witness === nothing && return nothing
    w = st.work
    _open_hall_direct_state(st, witness.opening_magnetic)
    for c = 1:3
        copyto!(w.base[c], witness.opening_magnetic[c])
    end
    delta, half = _open_hall_pair_duration(h, report.level)
    _exact_rational(delta) * _open_hall_inertia(st).diffusion_bound <= 2 ||
        throw(ArgumentError("open Hall stored segment violates the axial resistive bound"))
    ledger, inertia = _OpenHallFieldLedger(), _open_hall_inertia_zero_work(st)
    error = tolerance = zero(_OpenHallQ)
    n, ui = witness.opening_density, witness.opening_velocity
    none = (nothing, nothing, nothing, nothing)
    advance!(out, input, duration; opening = nothing) =
        _open_hall_rk4!(st, out, input, duration, n, ui, none...; opening)
    metrics = (
        w.rhs_evaluations,
        w.field_projections,
        w.rate_projections,
        w.worst_constraint,
        w.worst_equation,
        w.worst_work,
    )
    w.rhs_evaluations = w.field_projections = w.rate_projections = 0
    w.worst_constraint = w.worst_equation = w.worst_work = zero(_OpenHallQ)
    witness isa _OpenHallFrictionWitness &&
        (_open_hall_friction(st).stage = witness.opening_friction)
    try
        for _ = 1:report.segments
            coarse = advance!(w.coarse, w.base, delta)
            first = advance!(w.half, w.base, half; coarse.opening)
            fine = advance!(w.fine, w.half, half)
            difference, limit = _open_hall_field_gate(st, w.base, w.coarse, w.fine)
            difference <= limit || throw(
                ArgumentError(
                    "open Hall inertia replay failed its accepted field discrepancy gate",
                ),
            )
            difference >= error && ((error, tolerance) = (difference, limit))
            ledger = _open_hall_field_add(ledger, _open_hall_field_add(first.field, fine.field))
            inertia =
                _open_hall_inertia_add(inertia, _open_hall_inertia_add(first.inertia, fine.inertia))
            for c = 1:3
                copyto!(w.base[c], w.fine[c])
            end
        end
    catch err
        err isa _OpenHallRetry || rethrow()
        throw(ArgumentError("open Hall inertia replay rejected a saved stage"))
    finally
        _open_hall_stage_friction!(st)
        w.rhs_evaluations,
        w.field_projections,
        w.rate_projections,
        w.worst_constraint,
        w.worst_equation,
        w.worst_work = metrics
    end
    # A separate binding, so the closure does not box the ledger the loop reassigns.
    total = ledger
    same_field = all(fieldnames(typeof(total))) do name
        getfield(total, name) == getfield(report.field, name)
    end
    isequal(w.base, closing.B) &&
        (error, tolerance) == (report.error, report.tolerance) &&
        same_field &&
        inertia == witness.work ||
        throw(ArgumentError("open Hall inertia endpoint or work differs from accepted replay"))
    return nothing
end
