import LinearAlgebra

const _MIXED_PENCIL_PROJECTION = "Distributed mixed Hall projection"

# Krylov's AbstractVector path uses the private local shape for elementwise
# kernels and the global scalar product and norm for its recurrence.
struct _MixedPencilRows{T} <: AbstractVector{T}
    data::Vector{T}
    comm::MPI.Comm
end
Base.IndexStyle(::Type{<:_MixedPencilRows}) = IndexLinear()
Base.size(v::_MixedPencilRows) = size(v.data)
Base.similar(v::_MixedPencilRows) = _MixedPencilRows(similar(v.data), v.comm)
@inline Base.getindex(v::_MixedPencilRows, i::Int) = v.data[i]
@inline function Base.setindex!(v::_MixedPencilRows, x, i::Int)
    v.data[i] = x
    return v
end

function _mixed_pencil_rows_dot(x::_MixedPencilRows, y::_MixedPencilRows)
    return _pencil_exact_scalar_sum(
        x.comm,
        _MIXED_PENCIL_PROJECTION,
        "local Krylov inner product",
        "global Krylov inner product",
    ) do
        x.comm === y.comm || throw(ArgumentError("distributed Krylov vector communicators differ"))
        HybridPlasmaPIC._exact_float_dot(x.data, y.data)
    end
end

function LinearAlgebra.dot(x::_MixedPencilRows{T}, y::_MixedPencilRows{T}) where {T}
    value = HybridPlasmaPIC._from_exact(T, _mixed_pencil_rows_dot(x, y))
    isfinite(value) || throw(ArgumentError("distributed mixed Krylov dot exceeds grid range"))
    return value
end

function LinearAlgebra.norm(x::_MixedPencilRows{T}) where {T}
    value = HybridPlasmaPIC._sqrt_from_exact(T, _mixed_pencil_rows_dot(x, x))
    isfinite(value) || throw(ArgumentError("distributed mixed Krylov norm exceeds grid range"))
    return value
end

struct DistributedMixedHallProjectionWorkspace{O,R,V,S,T}
    op::O
    rows::Vector{Int}
    full_rhs::Vector{T}
    rhs::V
    image::V
    solver::S
    volume::R
    face::R
    divergence::R
    current::R
    masked::NTuple{3,R}
    adjoint::NTuple{3,R}
    correction::NTuple{3,R}
    candidate::NTuple{3,R}
end

function _record_mixed_pencil_row!(rows, position, row, check)
    if check
        position <= length(rows) && rows[position] == row ||
            throw(ArgumentError("distributed mixed projection retained rows changed"))
    else
        push!(rows, row)
    end
    return nothing
end

function _mixed_pencil_projection_rows!(rows, op, check)
    ranges = PencilArrays.range_local(PencilArrays.pencil(op.physical), PencilArrays.LogicalOrder())
    coords = CartesianIndices(Base.tail(ranges))
    classes = HybridPlasmaPIC._mixed_constraint_layout(op.n).classes
    nx, faces = op.n[1], length(coords)
    cells = nx * faces
    position = 0
    for (column, I) in enumerate(coords), ix = 1:nx
        HybridPlasmaPIC._mixed_retain_constraint_row(ix, I, classes, false) || continue
        position += 1
        _record_mixed_pencil_row!(rows, position, ix + (column - 1) * nx, check)
    end
    for side = 1:2, (column, I) in enumerate(coords)
        HybridPlasmaPIC._mixed_retain_constraint_row(1, I, classes, true) || continue
        position += 1
        _record_mixed_pencil_row!(rows, position, cells + column + (side - 1) * faces, check)
    end
    position == length(rows) && position > 0 ||
        throw(ArgumentError("invalid distributed mixed projection rank row count"))
    return cells + 2 * faces
end

"""
    distributed_mixed_hall_projection_workspace(op)

Collectively allocate rank-owned scratch for cold MINRES-QLP and the mixed
perpendicular field/rate projection. Each rank keeps its transverse tile and
the independent multiplier rows owned by that tile. Scratch is single-caller.
"""
function HybridPlasmaPIC.distributed_mixed_hall_projection_workspace(
    op::DistributedMixedShockOperators{D,T},
) where {D,T}
    work = HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_PROJECTION,
        "workspace allocation",
    ) do
        _mixed_pencil_storage(op)
        rows = Int[]
        full = _mixed_pencil_projection_rows!(rows, op, false)
        rhs = _MixedPencilRows(zeros(T, length(rows)), op.comm)
        empty = _MixedPencilRows(T[], op.comm)
        krylov = HybridPlasmaPIC.Krylov
        solver = krylov.MinresQlpWorkspace(krylov.KrylovConstructor(rhs; vm_empty = empty))
        A() = HybridPlasmaPIC.distributed_field(op)
        V() = ntuple(_ -> A(), 3)
        DistributedMixedHallProjectionWorkspace(
            op,
            rows,
            zeros(T, full),
            rhs,
            similar(rhs),
            solver,
            A(),
            A(),
            A(),
            A(),
            V(),
            V(),
            V(),
            V(),
        )
    end
    retained = MPI.Allreduce(length(work.rows), MPI.SUM, op.comm)
    retained == HybridPlasmaPIC._mixed_constraint_layout(op.n).rows || throw(
        ArgumentError("distributed mixed projection does not cover the global independent rows"),
    )
    return work
end

_mixed_pencil_projection_fields(w) = (
    w.volume,
    w.face,
    w.divergence,
    w.current,
    w.masked...,
    w.adjoint...,
    w.correction...,
    w.candidate...,
)

function _mixed_pencil_projection_storage(op, w)
    w isa DistributedMixedHallProjectionWorkspace && w.op === op ||
        throw(ArgumentError("distributed mixed projection workspace must belong to this operator"))
    full = _mixed_pencil_projection_rows!(w.rows, op, true)
    length(w.full_rhs) == full ||
        throw(DimensionMismatch("distributed mixed full row storage changed"))
    s, n = w.solver, length(w.rows)
    s.m == n && s.n == n && !s.warm_start || throw(
        ArgumentError("distributed mixed projection requires a cold solver on the owned rows"),
    )
    active = (w.rhs, w.image, HybridPlasmaPIC._mixed_solver_full(s)...)
    idle = HybridPlasmaPIC._mixed_solver_empty(s)
    for v in active
        length(v) == n && v.comm === op.comm ||
            throw(ArgumentError("distributed mixed active Krylov storage changed"))
    end
    for v in idle
        isempty(v) && v.comm === op.comm ||
            throw(ArgumentError("distributed mixed inactive Krylov storage changed"))
    end
    stats = HybridPlasmaPIC._mixed_solver_stats(s)
    all(isempty, stats) ||
        throw(ArgumentError("distributed mixed projection requires empty solver history"))
    return (w.rows, w.full_rhs, map(v -> v.data, (active..., idle...))..., stats...)
end

function _mixed_pencil_projection_preflight(out, inputs, op, w)
    _require_mixed_components(out, 3, "projection output")
    for v in inputs
        _require_mixed_components(v, 3, "projection input")
    end
    operands = length(inputs) == 1 ? inputs[1] : (inputs[1]..., inputs[2]...)
    storage = _mixed_pencil_projection_storage(op, w)
    _mixed_pencil_preflight(
        op,
        out,
        operands;
        extra = _mixed_pencil_projection_fields(w),
        private_storage = storage,
    )
    return nothing
end

function _mixed_pencil_observe!(v, op, w)
    _mixed_pencil_divergence!(w.divergence, v, op)
    _mixed_pencil_curl_component!(w.current, v, op, HybridPlasmaPIC._MIXED_CURL_CHANNELS[1])
    return nothing
end

@inline function _mixed_pencil_constraint_value(row, op, w, cells, faces)
    if row <= cells
        return op.dx[1] * parent(w.divergence)[row]
    end
    ix = HybridPlasmaPIC._mixed_constraint_face_index(row - cells, op.n[1], faces)
    return op.dx[1] * parent(w.current)[ix]
end

function _mixed_pencil_constraints!(dst, v, op, w; full = false)
    _mixed_pencil_observe!(v, op, w)
    HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_PROJECTION,
        "materialize constraint rows",
    ) do
        cells = length(w.divergence)
        faces = cells ÷ op.n[1]
        for (i, row) in enumerate(w.rows)
            dst.data[i] = _mixed_pencil_constraint_value(row, op, w, cells, faces)
        end
        HybridPlasmaPIC._mixed_finite(dst.data, "distributed mixed retained constraints")
        if full
            for row in eachindex(w.full_rhs)
                w.full_rhs[row] = _mixed_pencil_constraint_value(row, op, w, cells, faces)
            end
            HybridPlasmaPIC._mixed_finite(w.full_rhs, "distributed mixed full constraints")
        end
    end
    return dst
end

function _mixed_pencil_adjoint!(rows, op::DistributedMixedShockOperators{D,T}, w) where {D,T}
    HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_PROJECTION,
        "validate and scatter multipliers",
    ) do
        HybridPlasmaPIC._mixed_finite(rows.data, "distributed mixed multipliers")
        volume, face = parent(w.volume), parent(w.face)
        fill!(volume, zero(T))
        fill!(face, zero(T))
        cells = length(volume)
        faces = cells ÷ op.n[1]
        for (i, row) in enumerate(w.rows)
            if row <= cells
                volume[row] = rows.data[i]
            else
                ix = HybridPlasmaPIC._mixed_constraint_face_index(row - cells, op.n[1], faces)
                face[ix] = rows.data[i]
            end
        end
    end
    adjoint = w.adjoint
    for c = 1:3
        _mixed_pencil_transpose!(adjoint[c], w.volume, op, c)
    end
    _mixed_pencil_transpose!(op.temp, w.face, op, 3)
    parent(adjoint[2]) .-= parent(op.temp)
    _mixed_pencil_transpose!(op.temp, w.face, op, 2)
    parent(adjoint[3]) .+= parent(op.temp)
    HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_PROJECTION,
        "complete scaled adjoint",
    ) do
        owned = map(parent, adjoint)
        for a in owned
            a .*= op.dx[1]
            HybridPlasmaPIC._mixed_finite(a, "distributed mixed constraint transpose")
        end
        HybridPlasmaPIC._mixed_mask_qinverse!(owned, op)
        foreach(
            a -> HybridPlasmaPIC._mixed_finite(a, "distributed mixed inverse-norm transpose"),
            owned,
        )
    end
    return adjoint
end

struct _MixedPencilNormal{T,O,W}
    op::O
    work::W
end
Base.size(A::_MixedPencilNormal) = (length(A.work.rows), length(A.work.rows))
Base.size(A::_MixedPencilNormal, d::Integer) = d <= 2 ? size(A)[d] : 1
Base.eltype(::_MixedPencilNormal{T}) where {T} = T

function mul!(out::_MixedPencilRows, A::_MixedPencilNormal, input::_MixedPencilRows)
    correction = _mixed_pencil_adjoint!(input, A.op, A.work)
    return _mixed_pencil_constraints!(out, correction, A.op, A.work)
end

function _mixed_pencil_projection_equations(op, w, controls)
    zero_sum = ntuple(_ -> zero(Rational{BigInt}), 4)
    maxima = _pencil_exact_sum(
        op.comm,
        _MIXED_PENCIL_PROJECTION,
        "fresh multiplier equation",
        "global multiplier equation",
        zero_sum,
        (a, b) -> map(max, a, b),
    ) do
        exact = HybridPlasmaPIC._exact_rational
        residual, magnitude, full_residual, full_magnitude = zero_sum
        cells = length(w.divergence)
        faces = cells ÷ op.n[1]
        next = 1
        for row in eachindex(w.full_rhs)
            retained = next <= length(w.rows) && row == w.rows[next]
            value =
                retained ? w.image.data[next] :
                _mixed_pencil_constraint_value(row, op, w, cells, faces)
            isfinite(value) || throw(
                ArgumentError("distributed mixed scaled full constraint image must be finite"),
            )
            source = exact(w.full_rhs[row])
            defect = abs(source - exact(value))
            full_residual = max(full_residual, defect)
            full_magnitude = max(full_magnitude, abs(source))
            if retained
                residual = max(residual, defect)
                magnitude = max(magnitude, abs(source))
                next += 1
            end
        end
        residual, magnitude, full_residual, full_magnitude
    end
    return (
        HybridPlasmaPIC._mixed_equation_gate(maxima[1], maxima[2], controls),
        HybridPlasmaPIC._mixed_equation_gate(maxima[3], maxima[4], controls),
    )
end

function _mixed_pencil_direct_constraints(
    v,
    op::DistributedMixedShockOperators{D,T},
    w,
    relative,
    absolute,
    source,
) where {D,T}
    _mixed_pencil_observe!(v, op, w)
    current, normal = parent(w.current), parent(v[1])
    max_current, normal_nonzero = zero(T), zero(T)
    for ix in (1, op.n[1]), I in CartesianIndices(Base.tail(axes(current)))
        K = CartesianIndex((ix, Tuple(I)...))
        max_current = max(max_current, abs(current[K]))
        HybridPlasmaPIC._particle_stored_zero(normal[K]) || (normal_nonzero = one(T))
    end
    observed = MPI.Allreduce(
        T[maximum(abs, parent(w.divergence)), max_current, normal_nonzero],
        MPI.MAX,
        op.comm,
    )
    exact = HybridPlasmaPIC._exact_rational
    dx = exact(op.dx[1])
    transverse = sum(a -> sum(k -> abs(exact(imag(k))), a), op.ik)
    scales = HybridPlasmaPIC._mixed_source_scales(dx, transverse)
    return HybridPlasmaPIC._mixed_direct_constraint_report(
        iszero(observed[3]),
        exact(observed[1]),
        exact(observed[2]),
        dx,
        scales,
        relative,
        absolute,
        exact(source),
    )
end

_mixed_pencil_vector_max(v) = HybridPlasmaPIC._mixed_vector_maxabs(map(parent, v))

# The equation gate and solver statistics are global reductions, so every rank
# takes the same retry branch (see HybridPlasmaPIC._mixed_gate_retry).
function _mixed_pencil_project_candidate!(
    input,
    op::DistributedMixedShockOperators{D,T},
    w,
    controls,
) where {D,T}
    exact_to = HybridPlasmaPIC._from_exact
    attempt =
        (krylov_rtol, krylov_atol) ->
            _mixed_pencil_project_attempt!(input, op, w, controls, krylov_rtol, krylov_atol)
    solve = attempt(exact_to(T, controls.rtol), exact_to(T, controls.atol))
    return HybridPlasmaPIC._mixed_gate_retry(solve, attempt, T)
end

function _mixed_pencil_project_attempt!(
    input,
    op::DistributedMixedShockOperators{D,T},
    w,
    controls,
    krylov_rtol::T,
    krylov_atol::T,
) where {D,T}
    fields, masked = map(parent, input), map(parent, w.masked)
    HybridPlasmaPIC._mixed_mask!(masked, fields, op)
    _mixed_pencil_constraints!(w.rhs, w.masked, op, w; full = true)
    A = _MixedPencilNormal{T,typeof(op),typeof(w)}(op, w)
    # Equal global reductions and an explicit common bound determine every
    # iterative branch. In particular, local dimension and elapsed wall time
    # never supply the default stopping policy for this collective solve.
    HybridPlasmaPIC.Krylov.minres_qlp!(
        w.solver,
        A,
        w.rhs;
        M = LinearAlgebra.I,
        λ = zero(T),
        linesearch = false,
        history = false,
        Artol = zero(T),
        rtol = krylov_rtol,
        atol = krylov_atol,
        itmax = controls.maxiter,
        timemax = Inf,
    )
    adjoint = _mixed_pencil_adjoint!(w.solver.x, op, w)
    HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_PROJECTION,
        "assemble represented candidate",
    ) do
        candidate, correction, beta =
            map(parent, w.candidate), map(parent, w.correction), map(parent, adjoint)
        for c = 1:3, I in CartesianIndices(fields[c])
            face = c == 1 && (I[1] == 1 || I[1] == op.n[1])
            correction[c][I] = face ? fields[c][I] : beta[c][I]
            candidate[c][I] = masked[c][I] - beta[c][I]
        end
        for a in (candidate..., correction...)
            HybridPlasmaPIC._mixed_finite(a, "distributed mixed projected candidate")
        end
    end
    # Fresh G Q^-1 Rn G^T image and a separate re-evaluation on the stored
    # candidate (with all original physical divergence/current rows).
    _mixed_pencil_constraints!(w.image, adjoint, op, w)
    equation, full_equation = _mixed_pencil_projection_equations(op, w, controls)
    source = MPI.Allreduce(
        max(_mixed_pencil_vector_max(w.masked), _mixed_pencil_vector_max(adjoint)),
        MPI.MAX,
        op.comm,
    )
    constraints =
        _mixed_pencil_direct_constraints(w.candidate, op, w, controls.rtol, controls.atol, source)
    stats = w.solver.stats
    return (
        equation = equation,
        full_equation = full_equation,
        constraints = constraints,
        iterations = stats.niter,
        solver_solved = stats.solved,
        solver_status = stats.status,
    )
end

function _mixed_pencil_projection_controls(
    out,
    inputs,
    op::DistributedMixedShockOperators{D,T},
    w,
    tolerances,
) where {D,T}
    controls, _ = _agree_configuration(op.comm, _MIXED_PENCIL_PROJECTION) do
        _mixed_pencil_projection_preflight(out, inputs, op, w)
        HybridPlasmaPIC._mixed_projection_controls(T, tolerances...), length(inputs)
    end
    return controls
end

function HybridPlasmaPIC.project_mixed_field!(
    out,
    B,
    op::DistributedMixedShockOperators{D,T},
    w;
    rtol = 100eps(T),
    atol = zero(T),
    work_rtol = 100eps(T),
    work_atol = zero(T),
    maxiter = 200,
) where {D,T}
    controls = _mixed_pencil_projection_controls(
        out,
        (B,),
        op,
        w,
        (rtol, atol, work_rtol, work_atol, rtol, atol, maxiter),
    )
    solve = _mixed_pencil_project_candidate!(B, op, w, controls)
    zeroq = zero(Rational{BigInt})
    before, after, correction, dot, defect = _pencil_exact_sum(
        op.comm,
        _MIXED_PENCIL_PROJECTION,
        "owned field projection work",
        "global field projection work",
        (zeroq, zeroq, zeroq, zeroq, zeroq),
        (a, b) -> (a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4], max(a[5], b[5])),
    ) do
        old, new, removed = map(parent, B), map(parent, w.candidate), map(parent, w.correction)
        dotq = HybridPlasmaPIC._mixed_qdot
        (
            dotq(old, old, op),
            dotq(new, new, op),
            dotq(removed, removed, op),
            dotq(new, removed, op),
            HybridPlasmaPIC._mixed_subtraction_defect(old, new, removed),
        )
    end
    orthogonal = HybridPlasmaPIC._mixed_work_gate(
        dot,
        after,
        correction,
        controls.work_rtol,
        controls.work_atol,
    )
    energy = after / 2 <= before / 2 + controls.work_atol + controls.work_rtol * before / 2
    report = (
        solve = merge(solve, (; subtraction_defect = defect)),
        orthogonality_work = dot,
        energy_before = before / 2,
        energy_after = after / 2,
        correction_energy = correction / 2,
        energy_identity_defect = (before - after - correction) / 2,
        work_passed = orthogonal,
        energy_passed = energy,
    )
    solve.solver_solved &&
        solve.equation.passed &&
        solve.constraints.passed &&
        orthogonal &&
        energy || throw(
        HybridPlasmaPIC.MixedHallProjectionError(
            "distributed field equation/constraint/work/energy gate",
            report,
        ),
    )
    result = merge(report, (; correction = w.correction))
    _mixed_pencil_publish!(out, w.candidate, 3)
    return result
end

function HybridPlasmaPIC.project_mixed_rate!(
    out,
    rate,
    B,
    op::DistributedMixedShockOperators{D,T},
    w;
    rtol = 100eps(T),
    atol = zero(T),
    state_rtol = 100eps(T),
    state_atol = zero(T),
    work_rtol = 100eps(T),
    work_atol = zero(T),
    maxiter = 200,
) where {D,T}
    controls = _mixed_pencil_projection_controls(
        out,
        (rate, B),
        op,
        w,
        (rtol, atol, work_rtol, work_atol, state_rtol, state_atol, maxiter),
    )
    source = MPI.Allreduce(_mixed_pencil_vector_max(B), MPI.MAX, op.comm)
    state =
        _mixed_pencil_direct_constraints(B, op, w, controls.state_rtol, controls.state_atol, source)
    state.passed || throw(
        HybridPlasmaPIC.MixedHallProjectionError(
            "distributed input B state constraint gate",
            state,
        ),
    )
    solve = _mixed_pencil_project_candidate!(rate, op, w, controls)
    zeroq = zero(Rational{BigInt})
    power, state_norm, correction_norm, defect = _pencil_exact_sum(
        op.comm,
        _MIXED_PENCIL_PROJECTION,
        "owned rate projection work",
        "global rate projection work",
        (zeroq, zeroq, zeroq, zeroq),
        (a, b) -> (a[1] + b[1], a[2] + b[2], a[3] + b[3], max(a[4], b[4])),
    ) do
        magnetic, new, old, removed = map(parent, B),
        map(parent, w.candidate),
        map(parent, rate),
        map(parent, w.correction)
        change, norm = HybridPlasmaPIC._mixed_actual_difference(magnetic, new, old, op)
        (
            change,
            HybridPlasmaPIC._mixed_qdot(magnetic, magnetic, op),
            norm,
            HybridPlasmaPIC._mixed_subtraction_defect(old, new, removed),
        )
    end
    power_ok = HybridPlasmaPIC._mixed_work_gate(
        power,
        state_norm,
        correction_norm,
        controls.work_rtol,
        controls.work_atol,
    )
    report = (
        solve = merge(solve, (; subtraction_defect = defect)),
        state = state,
        power_change = power,
        state_norm_squared = state_norm,
        actual_correction_norm_squared = correction_norm,
        work_passed = power_ok,
    )
    solve.solver_solved && solve.equation.passed && solve.constraints.passed && power_ok || throw(
        HybridPlasmaPIC.MixedHallProjectionError(
            "distributed rate equation/constraint/power gate",
            report,
        ),
    )
    result = merge(report, (; correction = w.correction))
    _mixed_pencil_publish!(out, w.candidate, 3)
    return result
end
