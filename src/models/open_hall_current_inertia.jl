# Axial current inertia uses the existing SBP derivative in Faraday and in
# the interior electric equation. The two tangential ideal traces are data.
const _OPEN_HALL_INERTIA_POLICY = :axial_sbp_ideal_electric_trace_current_inertia_v1
const _OpenHallInertiaWork = @NamedTuple{
    outward::NTuple{2,_OpenHallQ},
    equation_residual::_OpenHallQ,
}
const _OpenHallInertiaWitness{D,T} = @NamedTuple{
    opening_magnetic::NTuple{3,Array{T,D}},
    opening_density::Array{T,D},
    opening_velocity::NTuple{3,Array{T,D}},
    work::_OpenHallInertiaWork,
}

struct _OpenHallCurrentInertia{D,T,M}
    coefficient::T
    ideal_model::M
    pivots::Vector{_OpenHallQ}
    lower::Vector{_OpenHallQ}
    left_trace::Vector{_OpenHallQ}
    right_trace::Vector{_OpenHallQ}
    rhs::Vector{_OpenHallQ}
    ideal_tangent::NTuple{2,Array{T,D}}
    current::NTuple{3,Array{T,D}}
    rate_current::NTuple{3,Array{T,D}}
    witness::Base.RefValue{Union{Nothing,_OpenHallInertiaWitness{D,T}}}
end

function _open_hall_inertia_coefficient(model, ::Type{T}) where {T}
    _particle_stored_zero(model.de2) && return zero(T)
    model.closure isa IsothermalElectrons{T} ||
        throw(ArgumentError("open Hall current inertia requires grid-precision isothermal electrons"))
    return _require_finite_positive_real("open Hall de2", model.de2, T)
end

function _open_hall_make_inertia(op::MixedShockOperators{D,T}, model, speeds) where {D,T}
    coefficient = _open_hall_inertia_coefficient(model, T)
    iszero(coefficient) && return nothing
    all(isone, Base.tail(op.n)) && all(iszero, speeds) ||
        throw(
            ArgumentError("open Hall current inertia needs singleton transverse axes and zero magnetic SAT"),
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
    witness = Ref{Union{Nothing,_OpenHallInertiaWitness{D,T}}}(nothing)
    return _OpenHallCurrentInertia(
        coefficient, ideal, pivots, lower, left_trace, right_trace, rhs,
        (A(), A()), (A(), A(), A()), (A(), A(), A()), witness,
    )
end

_open_hall_inertia(st) = st.work.inertia
_open_hall_ideal_model(st) =
    _open_hall_inertia(st) === nothing ? st.model : _open_hall_inertia(st).ideal_model
_open_hall_inertia_arrays(::Nothing) = ()
_open_hall_inertia_arrays(inertia::_OpenHallCurrentInertia) = (
    inertia.pivots, inertia.lower, inertia.left_trace, inertia.right_trace, inertia.rhs,
    inertia.ideal_tangent..., inertia.current..., inertia.rate_current...,
)
_open_hall_inertia_storage(::Nothing, op) = nothing
function _open_hall_inertia_storage(inertia::_OpenHallCurrentInertia, op)
    for a in (inertia.pivots, inertia.lower, inertia.left_trace, inertia.right_trace, inertia.rhs)
        length(a) == op.n[1] ||
            throw(DimensionMismatch("open Hall inertia factors or work differ from the axial geometry"))
    end
    for a in (inertia.ideal_tangent..., inertia.current..., inertia.rate_current...)
        _mixed_array(a, op, "open Hall inertia work")
    end
    return nothing
end

_open_hall_inertia_witness(st) =
    _open_hall_inertia(st) === nothing ? nothing : _open_hall_inertia(st).witness[]
_open_hall_inertia_witness_arrays(::Nothing) = ()
_open_hall_inertia_witness_arrays(witness::_OpenHallInertiaWitness) =
    (witness.opening_magnetic..., witness.opening_density, witness.opening_velocity...)

function _open_hall_inertia_filter!(electric, inertia::_OpenHallCurrentInertia, op)
    Q = _exact_rational
    count = op.n[1]
    rhs = inertia.rhs
    for c = 2:3
        values = electric[c]
        copyto!(inertia.ideal_tangent[c-1], values)
        left, right = Q(values[1]), Q(values[count])
        for i = 2:(count-1)
            rhs[i] = Q(op.sbp.H[i]) * Q(values[i]) +
                     inertia.left_trace[i] * left + inertia.right_trace[i] * right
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
        for i = 2:(count-1)
            value = _from_exact(eltype(values), rhs[i])
            isfinite(value) || throw(ArgumentError("open Hall inertial electric field exceeds grid range"))
            values[i] = value
        end
    end
    return nothing
end

function _open_hall_weighted_field_energy(st, B)
    magnetic = _open_hall_magnetic(B, st.op)
    return _open_hall_inertia(st) === nothing ? magnetic : magnetic + _open_hall_current_energy(st, B)
end

function _open_hall_current_energy(st, B)
    inertia = _open_hall_inertia(st)
    inertia === nothing && return zero(_OpenHallQ)
    _mixed_curl!(inertia.current, B, st.op)
    return _exact_rational(inertia.coefficient) * _open_hall_magnetic(inertia.current, st.op)
end

function _open_hall_require_inertial_projection(st, output, input)
    _open_hall_inertia(st) === nothing && return nothing
    all(iszero, output[1]) && all(d -> output[d] == input[d], 2:3) ||
        throw(_OpenHallRetry(:inertial_projection, "axial projection must preserve the Faraday rows"))
    return nothing
end

function _open_hall_inertia_response!(st, inertia, electric, rate)
    op = st.op
    _mixed_curl!(rate, electric, op)
    _faraday_negate!(rate)
    _mixed_curl!(inertia.rate_current, rate, op)
    Q = _exact_rational
    de2 = Q(inertia.coefficient)
    c = st.controls.projection
    residual = zero(_OpenHallQ)
    for d = 2:3
        defect = scale = zero(_OpenHallQ)
        for i = 2:(op.n[1]-1)
            field = Q(electric[d][i])
            ideal = Q(inertia.ideal_tangent[d-1][i])
            response = de2 * Q(inertia.rate_current[d][i])
            defect = max(defect, abs(field - ideal - response))
            scale = max(scale, abs(field), abs(ideal), abs(response))
        end
        allowance = c.atol + c.rtol * scale
        defect <= allowance ||
            throw(_OpenHallRetry(:inertial_ohm_equation, (; axis = d, defect, allowance)))
        residual = max(residual, defect)
    end

    return residual
end

_open_hall_complete_inertia!(st, electric, ::Nothing) = nothing
function _open_hall_complete_inertia!(st, electric, inertia::_OpenHallCurrentInertia)
    _open_hall_inertia_filter!(electric, inertia, st.op)
    try
        _open_hall_inertia_response!(st, inertia, electric, inertia.current)
    catch err
        err isa _OpenHallRetry || rethrow()
        throw(
            ArgumentError("completed open Hall inertial electric field failed its represented interior equation"),
        )
    end
    return nothing
end

function _open_hall_inertial_raw_rate!(st, inertia, B, n, ui)
    w, op = st.work, st.op
    hall = w.hall
    all(iszero, B[1]) ||
        throw(_OpenHallRetry(:inertial_longitudinal_field, "axial current inertia requires stored Bx=0"))
    risk = _mixed_hall_electric!(B, n, ui, inertia.ideal_model, op, hall; out = w.combined)
    risk && throw(ArgumentError("open Hall inertial induction requires a materializable ideal source"))
    ideal_current = _open_hall_power(hall.J, hall.E, op)
    _open_hall_inertia_filter!(hall.E, inertia, op)
    residual = _open_hall_inertia_response!(st, inertia, hall.E, w.combined)
    Q = _exact_rational
    de2 = Q(inertia.coefficient)
    budget = _mixed_magnetic_budget(B, hall.E, hall.J, w.combined, op)
    current_power = de2 * _open_hall_power(hall.J, inertia.rate_current, op)
    area = prod(Q, Base.tail(op.dx))
    outward = ntuple(Val(2)) do side
        i = side == 1 ? 1 : op.n[1]
        # The ideal electric trace is imposed at both faces. The remaining
        # current-energy rate on those fixed rows is a boundary reaction.
        -de2 * area * Q(op.sbp.H[i]) *
        sum(d -> Q(hall.J[d][i]) * Q(inertia.rate_current[d][i]), 2:3)
    end
    power = budget.magnetic_power + current_power
    poynting = budget.outward_poynting + sum(outward)
    return (
        magnetic_power = power,
        current_work = ideal_current,
        outward_poynting = poynting,
        identity_residual = power + ideal_current + poynting,
        inertia = (outward = outward, equation_residual = residual),
    )
end

function _open_hall_inertia_zero_work()
    z = zero(_OpenHallQ)
    return (outward = (z, z), equation_residual = z)
end

_open_hall_inertia_add(::Nothing, ::Nothing) = nothing
_open_hall_inertia_add(a::_OpenHallInertiaWork, b::_OpenHallInertiaWork) = (
    outward = map(+, a.outward, b.outward),
    equation_residual = max(a.equation_residual, b.equation_residual),
)

function _open_hall_inertia_quadrature(powers, coefficients)
    stages = map(power -> power.inertia, powers)
    first(stages) === nothing && return nothing
    return (
        outward = ntuple(
            side -> sum(i -> coefficients[i] * stages[i].outward[side], 1:4), Val(2),
        ),
        equation_residual = maximum(stage -> stage.equation_residual, stages),
    )
end

function _open_hall_validate_inertia_witness(st::OpenHallHybrid{D,T}, witness, step) where {D,T}
    if _open_hall_inertia(st) === nothing || iszero(step)
        witness === nothing ||
            throw(ArgumentError("open Hall requires an accepted inertial step for an inertia witness"))
        return nothing
    end
    witness isa _OpenHallInertiaWitness{D,T} ||
        throw(ArgumentError("advanced open Hall current inertia requires its latest opening witness"))
    arrays = _open_hall_inertia_witness_arrays(witness)
    for a in arrays
        _mixed_array(a, st.op, "open Hall opening inertia data"; finite = true)
    end
    _mixed_noalias((arrays..., st.fields.B..., st.fields.n, st.fields.ui...), "open Hall inertia witness")
    floor = _open_hall_physics(st.model, T)
    all(>=(floor), witness.opening_density) && all(iszero, witness.opening_magnetic[1]) ||
        throw(ArgumentError("open Hall opening inertia density or longitudinal field is outside its domain"))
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
    ledger, inertia = _OpenHallFieldLedger(), _open_hall_inertia_zero_work()
    error = tolerance = zero(_OpenHallQ)
    n, ui = witness.opening_density, witness.opening_velocity
    metrics = (
        w.rhs_evaluations, w.field_projections, w.rate_projections,
        w.worst_constraint, w.worst_equation, w.worst_work,
    )
    w.rhs_evaluations = w.field_projections = w.rate_projections = 0
    w.worst_constraint = w.worst_equation = w.worst_work = zero(_OpenHallQ)
    try
        for _ = 1:report.segments
            _open_hall_rk4!(st, w.coarse, w.base, delta, n, ui, nothing, nothing, nothing, nothing)
            first = _open_hall_rk4!(st, w.half, w.base, half, n, ui, nothing, nothing, nothing, nothing)
            fine = _open_hall_rk4!(st, w.fine, w.half, half, n, ui, nothing, nothing, nothing, nothing)
            difference, limit = _open_hall_field_gate(st, w.base, w.coarse, w.fine)
            difference <= limit ||
                throw(ArgumentError("open Hall inertia replay failed its accepted field discrepancy gate"))
            difference >= error && ((error, tolerance) = (difference, limit))
            ledger = _open_hall_field_add(ledger, _open_hall_field_add(first.field, fine.field))
            inertia = _open_hall_inertia_add(inertia, _open_hall_inertia_add(first.inertia, fine.inertia))
            for c = 1:3
                copyto!(w.base[c], w.fine[c])
            end
        end
    catch err
        err isa _OpenHallRetry || rethrow()
        throw(ArgumentError("open Hall inertia replay rejected a saved stage"))
    finally
        w.rhs_evaluations, w.field_projections, w.rate_projections,
        w.worst_constraint, w.worst_equation, w.worst_work = metrics
    end
    same_field = all(fieldnames(typeof(ledger))) do name
        getfield(ledger, name) == getfield(report.field, name)
    end
    isequal(w.base, closing.B) && (error, tolerance) == (report.error, report.tolerance) &&
        same_field && inertia == witness.work ||
        throw(ArgumentError("open Hall inertia endpoint or work differs from accepted replay"))
    return nothing
end
