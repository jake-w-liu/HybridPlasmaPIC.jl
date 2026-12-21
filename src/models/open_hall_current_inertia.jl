# Axial induction uses the existing SBP derivative in Faraday and in
# the interior electric equation. The two tangential ideal traces are data.
const _OPEN_HALL_INERTIA_POLICY = :axial_sbp_ideal_electric_trace_current_inertia_v1
const _OPEN_HALL_OHMIC_POLICY = :axial_interior_ohmic_ideal_trace_isothermal_sink_v1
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
const _OpenHallAxialRecord{D,T} =
    Union{Nothing,_OpenHallInertiaWitness{D,T},_OpenHallOhmicWitness{D,T}}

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

function _open_hall_make_inertia(op::MixedShockOperators{D,T}, model, speeds) where {D,T}
    coefficient = _open_hall_inertia_coefficient(model, T)
    resistivity = _open_hall_resistivity(model, T)
    iszero(coefficient) && iszero(resistivity) && return nothing
    all(isone, Base.tail(op.n)) && all(iszero, speeds) || throw(
        ArgumentError(
            "open Hall axial induction needs singleton transverse axes and zero magnetic SAT",
        ),
    )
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
    )
end

_open_hall_inertia(st) = st.work.inertia
_open_hall_ideal_model(st) =
    _open_hall_inertia(st) === nothing ? st.model : _open_hall_inertia(st).ideal_model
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
)
_open_hall_inertia_storage(::Nothing, op) = nothing
function _open_hall_inertia_storage(inertia::_OpenHallCurrentInertia, op)
    for a in (inertia.pivots, inertia.lower, inertia.left_trace, inertia.right_trace, inertia.rhs)
        length(a) == op.n[1] || throw(
            DimensionMismatch("open Hall inertia factors or work differ from the axial geometry"),
        )
    end
    for a in (inertia.ideal_tangent..., inertia.current..., inertia.rate_current...)
        _mixed_array(a, op, "open Hall inertia work")
    end
    return nothing
end

_open_hall_inertia_witness(st) =
    _open_hall_inertia(st) === nothing ? nothing : _open_hall_inertia(st).witness[]
_open_hall_inertia_witness_arrays(::Nothing) = ()
_open_hall_inertia_witness_arrays(witness::Union{_OpenHallInertiaWitness,_OpenHallOhmicWitness}) =
    (witness.opening_magnetic..., witness.opening_density, witness.opening_velocity...)

_open_hall_joule(::Nothing) = zero(_OpenHallQ)
_open_hall_joule(witness) = get(witness.work, :joule, zero(_OpenHallQ))
_open_hall_total_joule(::Nothing) = zero(_OpenHallQ)
_open_hall_total_joule(witness) = get(witness, :cumulative_joule, zero(_OpenHallQ))

function _open_hall_inertia_filter!(
    electric,
    inertia::_OpenHallCurrentInertia,
    op,
    current,
    force = nothing,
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
        end
        if inertial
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
            if force !== nothing
                # Subtract friction before rounding, so a large ηJ cannot
                # erase a small ion force by cancellation in storage precision.
                kick = _from_exact(eltype(values), rhs[i] - eta * Q(current[c][i]))
                isfinite(kick) ||
                    throw(ArgumentError("open Hall axial ion force exceeds grid range"))
                force[c][i] = kick
            end
        end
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

function _open_hall_inertia_response!(st, inertia, electric, rate)
    op = st.op
    _mixed_curl!(rate, electric, op)
    _faraday_negate!(rate)
    Q = _exact_rational
    de2, eta = Q(inertia.coefficient), Q(inertia.resistivity)
    iszero(de2) || _mixed_curl!(inertia.rate_current, rate, op)
    c = st.controls.projection
    residual = zero(_OpenHallQ)
    for d = 2:3
        defect = scale = zero(_OpenHallQ)
        for i = 2:(op.n[1]-1)
            field = Q(electric[d][i])
            ideal = Q(inertia.ideal_tangent[d-1][i])
            response = iszero(de2) ? zero(de2) : de2 * Q(inertia.rate_current[d][i])
            resistive = iszero(eta) ? zero(eta) : eta * Q(st.work.hall.J[d][i])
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

_open_hall_complete_inertia!(st, electric, ::Nothing, ion_force) = nothing
function _open_hall_complete_inertia!(st, electric, inertia::_OpenHallCurrentInertia, ion_force)
    hall = st.work.hall
    force = ion_force && !iszero(inertia.resistivity) ? hall.rate : nothing
    _open_hall_inertia_filter!(electric, inertia, st.op, hall.J, force)
    try
        _open_hall_inertia_response!(st, inertia, electric, inertia.current)
    catch err
        err isa _OpenHallRetry || rethrow()
        throw(
            ArgumentError(
                "completed open Hall axial electric field failed its represented interior equation",
            ),
        )
    end
    if force !== nothing
        interior = 2:(st.op.n[1]-1)
        for d = 2:3
            copyto!(electric[d], 2, force[d], 2, length(interior))
        end
    end
    return nothing
end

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
    _open_hall_inertia_filter!(hall.E, inertia, op, hall.J)
    residual = _open_hall_inertia_response!(st, inertia, hall.E, w.combined)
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
        work = merge(work, (; joule))
        current_work += joule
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
    return iszero(_open_hall_inertia(st).resistivity) ? work : merge(work, (joule = z,))
end

_open_hall_inertia_add(::Nothing, ::Nothing) = nothing
function _open_hall_inertia_add(
    ::Union{Nothing,_OpenHallInertiaWork,_OpenHallOhmicWork},
    ::Union{Nothing,_OpenHallInertiaWork,_OpenHallOhmicWork},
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
        stage isa _OpenHallOhmicWork ||
            throw(ArgumentError("missing open Hall Ohmic stage work"))
        coefficients[i] * stage.joule
    end
    return merge(work, (; joule))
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
        witness isa _OpenHallOhmicWitness{D,T} || throw(
            ArgumentError("advanced open Hall resistivity requires its latest opening witness"),
        )
        _open_hall_finite_scalars((witness.work.joule, witness.cumulative_joule))
        0 <= witness.work.joule <= witness.cumulative_joule &&
            (step > 1 || witness.cumulative_joule == witness.work.joule) ||
            throw(ArgumentError("open Hall Ohmic history has inconsistent reservoir heat"))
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
