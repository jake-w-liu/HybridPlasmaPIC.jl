# Axial induction uses the existing SBP derivative in Faraday and in
# the interior electric equation. The two tangential ideal traces are data.
const _OPEN_HALL_INERTIA_POLICY = :axial_sbp_ideal_electric_trace_current_inertia_v1
const _OPEN_HALL_OHMIC_POLICY = :axial_interior_ohmic_ideal_trace_isothermal_sink_v1
const _OPEN_HALL_FRICTION_POLICY = :charge_square_species_drag_v1
const _OpenHallInertiaWork =
    @NamedTuple{outward::NTuple{2,_OpenHallQ}, equation_residual::_OpenHallQ}
const _OpenHallInertiaWitness{D,T} = @NamedTuple{
    opening_magnetic::NTuple{3,Array{T,D}},
    opening_density::Array{T,D},
    opening_velocity::NTuple{3,Array{T,D}},
    work::_OpenHallInertiaWork,
}

# A resistive step adds heat to the prescribed temperature reservoir.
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
    ideal_model::M
    pivots::Vector{_OpenHallQ}
    lower::Vector{_OpenHallQ}
    left_trace::Vector{_OpenHallQ}
    right_trace::Vector{_OpenHallQ}
    rhs::Vector{_OpenHallQ}
    ideal_tangent::NTuple{2,Array{T,D}}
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
    model.closure isa IsothermalElectrons{T} || throw(
        ArgumentError("open Hall Ohmic induction requires grid-precision isothermal electrons"),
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

function _open_hall_make_inertia(op::MixedShockOperators{D,T}, model, species = ()) where {D,T}
    coefficient = _open_hall_inertia_coefficient(model, T)
    resistivity = _open_hall_resistivity(model, T)
    iszero(coefficient) && iszero(resistivity) && return nothing
    all(isone, Base.tail(op.n)) ||
        throw(ArgumentError("open Hall axial induction needs singleton transverse axes"))
    Q = _exact_rational
    count = op.n[1]
    pivots = map(Q, op.sbp.H)
    lower, left_trace, right_trace, rhs = ntuple(_ -> zeros(_OpenHallQ, count), Val(4))
    scale = Q(coefficient) / Q(op.dx[1])^2

    # Each SBP derivative row has two nonzero coefficients with opposite
    # signs. Its weighted outer product contributes to H + de2 Dᵀ H D.
    for i = 1:count
        lo, hi = max(1, i - 1), min(count, i + 1)
        width = hi - lo
        weight = Q(op.sbp.H[i]) * scale / width^2
        pivots[lo] += weight
        pivots[hi] += weight
        if lo == 1
            hi < count && (left_trace[hi] += weight)
        elseif hi == count
            right_trace[lo] += weight
        else
            lower[lo] -= weight
        end
    end
    # All unknown-to-unknown links span two nodes. Eliminate the two
    # tridiagonal parity chains in one ordered LDLᵀ factorization.
    for i = 2:(count-3)
        pivots[i] > 0 ||
            throw(ArgumentError("open Hall current inertia requires positive interior pivots"))
        entry = lower[i]
        lower[i] = entry / pivots[i]
        pivots[i+2] -= lower[i] * entry
    end
    all(i -> pivots[i] > 0, 2:(count-1)) ||
        throw(ArgumentError("open Hall current inertia requires positive interior pivots"))

    A() = zeros(T, op.n)
    ideal = HybridModel(model.closure; nfloor = model.nfloor)
    witness = Ref{_OpenHallAxialRecord{D,T}}(nothing)
    bound = _open_hall_diffusion_bound(op.dx[1], coefficient, resistivity)
    return _OpenHallCurrentInertia(
        coefficient,
        resistivity,
        bound,
        ideal,
        pivots,
        lower,
        left_trace,
        right_trace,
        rhs,
        (A(), A()),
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

# The friction of the state that `species` completes. Both faces keep the ideal electric field, so
# they have no friction.
function _open_hall_friction_moments!(st::OpenHallHybrid{D,T}, species) where {D,T}
    friction = _open_hall_friction(st)
    friction === nothing && return nothing
    w, nx, Q = friction.trial, st.op.n[1], _exact_rational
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
        # The heat η|J|² + 2J·ηG + ηS is positive for ηS >= |ηG|²/η. Rounding must not change this.
        least = sum(a -> Q(a[I])^2, w.field) / Q(eta)
        Q(w.heat[I]) >= least || (w.heat[I] = nextfloat(_from_exact(T, least)))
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
    inertia.ideal_tangent...,
    inertia.current...,
    inertia.rate_current...,
    _open_hall_friction_arrays(inertia.friction)...,
)
_open_hall_inertia_storage(::Nothing, op) = nothing
function _open_hall_inertia_storage(inertia::_OpenHallCurrentInertia, op)
    for a in (inertia.pivots, inertia.lower, inertia.left_trace, inertia.right_trace, inertia.rhs)
        length(a) == op.n[1] || throw(
            DimensionMismatch("open Hall inertia factors or work differ from the axial geometry"),
        )
    end
    friction = _open_hall_friction_arrays(inertia.friction)
    for a in (inertia.ideal_tangent..., inertia.current..., inertia.rate_current..., friction...)
        _mixed_array(a, op, "open Hall inertia work")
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

# Turn the ideal field into the whole field. `sat` is the magnetic penalty of both faces, whose
# current also moves the electrons. `drag` is the field ηG of the friction between species.
# Each entry of `pushes` has the extra friction of its ions beyond ηJ, and this function replaces
# it inside the domain by the field that pushes them.
function _open_hall_inertia_filter!(
    electric,
    inertia::_OpenHallCurrentInertia,
    op,
    current,
    sat,
    pushes = (),
    drag = nothing,
)
    Q = _exact_rational
    count = op.n[1]
    rhs = inertia.rhs
    eta = Q(inertia.resistivity)
    inertial = !iszero(inertia.coefficient)
    for c = 2:3
        values = electric[c]
        copyto!(inertia.ideal_tangent[c-1], values)
        # Faces are fixed to their ideal values. Only the free electric rows
        # have a resistive source. No normal current exists on the axial grid.
        for i = 2:(count-1)
            ideal = Q(values[i])
            rhs[i] = iszero(eta) ? ideal : ideal + eta * Q(current[c][i])
            drag === nothing || (rhs[i] += Q(drag[c][i]))
        end
        if inertial
            # The part de2*curl(sat) of de2*∂J/∂t. It reaches only the rows beside the faces.
            source, sign = c == 2 ? (sat[3], -1) : (sat[2], 1)
            weight = sign * Q(inertia.coefficient) / (2 * Q(op.dx[1]))
            rhs[2] -= weight * Q(source[1])
            rhs[count-1] += weight * Q(source[count])
            left, right = Q(values[1]), Q(values[count])
            for i = 2:(count-1)
                rhs[i] =
                    Q(op.sbp.H[i]) * rhs[i] +
                    inertia.left_trace[i] * left +
                    inertia.right_trace[i] * right
            end
            for i = 2:(count-3)
                rhs[i+2] -= inertia.lower[i] * rhs[i]
            end
            for i = 2:(count-1)
                rhs[i] /= inertia.pivots[i]
            end
            for i = (count-3):-1:2
                rhs[i] -= inertia.lower[i] * rhs[i+2]
            end
        end
        for i = 2:(count-1)
            value = _from_exact(eltype(values), rhs[i])
            isfinite(value) ||
                throw(ArgumentError("open Hall axial electric field exceeds grid range"))
            values[i] = value
            isempty(pushes) && continue
            # Subtract friction before rounding, so a large ηJ cannot
            # erase a small ion force by cancellation in storage precision.
            _open_hall_push!(pushes, c, i, rhs[i] - eta * Q(current[c][i]))
        end
    end
    drag === nothing && return nothing
    # The axial grid has no current along x, but species with different velocities rub there.
    for i = 2:(count-1)
        field = Q(electric[1][i]) + Q(drag[1][i])
        electric[1][i] = _from_exact(eltype(electric[1]), field)
        isfinite(electric[1][i]) ||
            throw(ArgumentError("open Hall axial electric field exceeds grid range"))
        _open_hall_push!(pushes, 1, i, field)
    end
    return nothing
end

function _open_hall_push!(pushes, c, i, field)
    for push in pushes
        extra = push[c][i]
        kick = isfinite(extra) ? _from_exact(typeof(extra), field - _exact_rational(extra)) : extra
        isfinite(kick) || throw(ArgumentError("open Hall axial ion force exceeds grid range"))
        push[c][i] = kick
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
    _open_hall_inertia(st) === nothing && return nothing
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
    Q = _exact_rational
    de2, eta = Q(inertia.coefficient), Q(inertia.resistivity)
    iszero(de2) || _mixed_curl!(inertia.rate_current, total, op)
    c = st.controls.projection
    residual = zero(_OpenHallQ)
    for d = 2:3
        defect = scale = zero(_OpenHallQ)
        for i = 2:(op.n[1]-1)
            field = Q(electric[d][i])
            ideal = Q(inertia.ideal_tangent[d-1][i])
            response = iszero(de2) ? zero(de2) : de2 * Q(inertia.rate_current[d][i])
            resistive = iszero(eta) ? zero(eta) : eta * Q(st.work.hall.J[d][i])
            drag === nothing || (resistive += Q(drag[d][i]))
            defect = max(defect, abs(field - ideal - resistive - response))
            scale = max(scale, abs(field), abs(ideal), abs(resistive), abs(response))
        end
        allowance = c.atol + c.rtol * scale
        defect <= allowance ||
            throw(_OpenHallRetry(:inertial_ohm_equation, (; axis = d, defect, allowance)))
        residual = max(residual, defect)
    end

    return residual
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
    budget = _mixed_magnetic_budget(B, hall.E, hall.J, w.combined, op, hall.exact_sums)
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
        joule =
            Q(inertia.resistivity) *
            area *
            Q(op.dx[1]) *
            sum(Q(hall.J[d][i])^2 for d = 2:3 for i = 2:(op.n[1]-1))
        current_work += joule
        if drag === nothing
            work = merge(work, (; joule))
        else
            volume = area * Q(op.dx[1])
            crossed = volume * sum(d -> _exact_array_dot(hall.J[d], drag[d]), 2:3)
            ion = -crossed - volume * _exact_float_sum(drag[4])
            current_work += crossed
            work = merge(work, (; joule = joule + crossed - ion, ion))
        end
    end
    power = budget.magnetic_power + current_power
    poynting = budget.outward_poynting + sum(outward)
    return (
        magnetic_power = power,
        current_power = current_power,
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
    all(>=(floor), witness.opening_density) && all(iszero, witness.opening_magnetic[1]) || throw(
        ArgumentError(
            "open Hall opening inertia density or longitudinal field is outside its domain",
        ),
    )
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
