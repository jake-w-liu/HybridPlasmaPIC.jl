# Specific constrained mixed-field projection; not a shock time integrator.

"A mixed Hall projection failed a true residual, constraint or work gate before publication."
struct MixedHallProjectionError{R} <: Exception
    reason::String
    report::R
end

function Base.showerror(io::IO, err::MixedHallProjectionError)
    print(io, "mixed Hall projection rejected: ", err.reason, "; ", err.report)
end

"""
    MixedHallProjectionWorkspace(op)

Private O(cells + constraint rows) field, face and cold MINRES-QLP storage.
No multiplier, history or workspace is physical checkpoint state. One caller;
public projection outputs must be independent of all operator/workspace roles.
"""
struct MixedHallProjectionWorkspace{D,T,S}
    n::NTuple{D,Int}
    L::NTuple{D,T}
    solver::S
    constraint_rows::Vector{Int}
    full_rhs::Vector{T}
    rhs::Vector{T}
    image::Vector{T}
    volume::Array{T,D}
    face::Array{T,D}
    divergence::Array{T,D}
    current::Array{T,D}
    masked::NTuple{3,Array{T,D}}
    beta1::NTuple{3,Array{T,D}}
    beta::NTuple{3,Array{T,D}}
    candidate::NTuple{3,Array{T,D}}
    adjoint::NTuple{3,Array{T,D}}
end

# A transverse odd-derivative joint null consists of the constants on each
# product of transverse parity classes. An odd axis contributes one class
# (DC); an even axis contributes two (DC and Nyquist).
_mixed_constraint_layout(op::MixedShockOperators) = _mixed_constraint_layout(op.n)

function _mixed_constraint_layout(n::Tuple)
    tail = Base.tail(n)
    cells = _mixed_count(n)
    faces = _mixed_count(tail)
    classes = map(n -> iseven(n) ? 2 : 1, tail)
    full = Base.Checked.checked_add(cells, Base.Checked.checked_mul(2, faces))
    return (
        cells = cells,
        faces = faces,
        classes = classes,
        full = full,
        rows = full - 4 * prod(classes),
    )
end

@inline function _mixed_retain_constraint_row(ix, transverse, classes, face)
    representative = all(d -> transverse[d] <= classes[d], eachindex(classes))
    return !(representative && (face || ix <= 2))
end

# In each transverse null class, the two Qx-weighted divergence sums over odd
# and even x nodes vanish once normal faces are masked. Each face also has a
# zero sum of its normal-current rows in that class. Delete one representative
# of each disjoint dependency. Every active transverse mode has independent
# divergence and face-current rows, driven by its parallel and perpendicular
# tangential components, respectively. The retained system has full row rank.
function _mixed_constraint_basis!(indices::Vector{Int}, op::MixedShockOperators, check::Bool)
    layout = _mixed_constraint_layout(op)
    length(indices) == layout.rows ||
        throw(DimensionMismatch("mixed projection constraint basis size changed"))
    transverse = CartesianIndices(Base.tail(op.n))
    nx, cells, faces = op.n[1], layout.cells, layout.faces
    used = 0
    for row = 1:layout.full
        column = row <= cells ? (row - 1) ÷ nx + 1 : mod1(row - cells, faces)
        I = transverse[column]
        _mixed_retain_constraint_row(mod1(row, nx), I, layout.classes, row > cells) || continue
        used += 1
        if check
            indices[used] == row ||
                throw(ArgumentError("mixed projection constraint basis changed"))
        else
            indices[used] = row
        end
    end
    return indices
end

@inline function _mixed_constraint_face_index(row, nx, faces)
    if row <= faces
        return (row - 1) * nx + 1
    end
    return (row - faces) * nx
end

function MixedHallProjectionWorkspace(op::MixedShockOperators{D,T}) where {D,T}
    _mixed_storage(op)
    layout = _mixed_constraint_layout(op)
    rows = layout.rows
    indices = _mixed_constraint_basis!(Vector{Int}(undef, rows), op, false)
    A() = zeros(T, op.n)
    V() = (A(), A(), A())
    solver = Krylov.MinresQlpWorkspace(rows, rows, Vector{T})
    return MixedHallProjectionWorkspace(
        op.n,
        op.L,
        solver,
        indices,
        zeros(T, layout.full)::Vector{T},
        zeros(T, rows)::Vector{T},
        zeros(T, rows)::Vector{T},
        A(),
        A(),
        A(),
        A(),
        V(),
        V(),
        V(),
        V(),
        V(),
    )
end

_mixed_projection_fields(w) = (
    w.volume,
    w.face,
    w.divergence,
    w.current,
    w.masked...,
    w.beta1...,
    w.beta...,
    w.candidate...,
    w.adjoint...,
)
_mixed_solver_full(s) = (s.wₖ₋₁, s.wₖ, s.M⁻¹vₖ₋₁, s.M⁻¹vₖ, s.x, s.p)
_mixed_solver_empty(s) = (s.Δx, s.vₖ, s.npc_dir)
_mixed_solver_stats(s) = (s.stats.residuals, s.stats.Aresiduals, s.stats.qvals, s.stats.Acond)
_mixed_projection_arrays(w) = (
    _mixed_projection_fields(w)...,
    w.constraint_rows,
    w.full_rhs,
    w.rhs,
    w.image,
    _mixed_solver_full(w.solver)...,
    _mixed_solver_empty(w.solver)...,
    _mixed_solver_stats(w.solver)...,
)

function _mixed_projection_storage(
    w::MixedHallProjectionWorkspace{D,T},
    op::MixedShockOperators,
) where {D,T}
    w.n == op.n && w.L == op.L ||
        throw(ArgumentError("mixed projection workspace geometry changed"))
    layout = _mixed_constraint_layout(op)
    rows = layout.rows
    length(w.full_rhs) == layout.full ||
        throw(DimensionMismatch("mixed projection full constraint observation shape changed"))
    _mixed_constraint_basis!(w.constraint_rows, op, true)
    s = w.solver
    s isa Krylov.MinresQlpWorkspace{T,T,Vector{T}} ||
        throw(ArgumentError("mixed projection requires the concrete CPU MINRES-QLP workspace"))
    s.m == rows && s.n == rows || throw(DimensionMismatch("mixed projection solver shape changed"))
    !s.warm_start || throw(ArgumentError("mixed projection requires a cold solver workspace"))
    for a in (w.rhs, w.image, _mixed_solver_full(s)...)
        length(a) == rows && axes(a, 1) == Base.OneTo(rows) ||
            throw(DimensionMismatch("mixed projection solver vector shape changed"))
    end
    for a in (_mixed_solver_empty(s)..., _mixed_solver_stats(s)...)
        isempty(a) || throw(
            ArgumentError("mixed projection optional/history solver buffers must remain empty"),
        )
    end
    for a in _mixed_projection_fields(w)
        _mixed_array(a, op, "mixed projection private field")
    end
    return nothing
end

function _mixed_projection_preflight(out, inputs, op, w)
    _mixed_projection_storage(w, op)
    _mixed_preflight(op, out, inputs; extra = _mixed_projection_arrays(w))
    return nothing
end

function _mixed_projection_controls(
    ::Type{T},
    rtol,
    atol,
    work_rtol,
    work_atol,
    state_rtol,
    state_atol,
    maxiter,
) where {T}
    function pair(name, relative, absolute)
        relative_value = _require_finite_nonnegative_real(name * "_rtol", relative, T)
        absolute_value = _require_finite_nonnegative_real(name * "_atol", absolute, T)
        relative_value < one(T) ||
            throw(ArgumentError("$name relative tolerance must be below one"))
        relative_value > zero(T) ||
            absolute_value > zero(T) ||
            throw(ArgumentError("$name needs a positive tolerance"))
        return (_exact_rational(relative_value), _exact_rational(absolute_value))
    end
    r, a = pair("projection", rtol, atol)
    wr, wa = pair("projection work", work_rtol, work_atol)
    sr, sa = pair("projection state", state_rtol, state_atol)
    return (
        rtol = r,
        atol = a,
        work_rtol = wr,
        work_atol = wa,
        state_rtol = sr,
        state_atol = sa,
        maxiter = _require_positive_intlike("maxiter", maxiter),
    )
end

function _mixed_mask!(out::NTuple{3,Array{T,D}}, input, op) where {T,D}
    for c = 1:3, I in CartesianIndices(out[c])
        normal_face = c == 1 && (I[1] == 1 || I[1] == op.n[1])
        out[c][I] = normal_face ? zero(T) : input[c][I]
    end
    return out
end

function _mixed_mask_qinverse!(vector::NTuple{3,Array{T,D}}, op) where {T,D}
    for c = 1:3, I in CartesianIndices(vector[c])
        face = I[1] == 1 || I[1] == op.n[1]
        vector[c][I] = c == 1 && face ? zero(T) : face ? T(2) * vector[c][I] : vector[c][I]
    end
    foreach(a -> _mixed_finite(a, "mixed projected adjoint"), vector)
    return vector
end

function _mixed_normal_current!(out, vector, op)
    _mixed_derivative!(out, vector[3], op, 2)
    _mixed_derivative!(op.temp, vector[2], op, 3)
    out .-= op.temp
    _mixed_finite(out, "mixed normal current")
    return out
end

# G = (dx*div, dx*left/right Jx); select only independent multiplier rows.
@inline function _mixed_constraint_value(row, op, w, layout)
    if row <= layout.cells
        return op.dx[1] * w.divergence[row]
    end
    face = _mixed_constraint_face_index(row - layout.cells, op.n[1], layout.faces)
    return op.dx[1] * w.current[face]
end

function _mixed_constraints!(rows, vector, op::MixedShockOperators{D,T}, w) where {D,T}
    _mixed_divergence!(w.divergence, vector, op)
    _mixed_normal_current!(w.current, vector, op)
    layout = _mixed_constraint_layout(op)
    for i in eachindex(w.constraint_rows)
        rows[i] = _mixed_constraint_value(w.constraint_rows[i], op, w, layout)
    end
    _mixed_finite(rows, "mixed scaled constraints")
    return rows
end

# Scatter the retained rows into the full inventory before applying G^T.
function _mixed_constraint_transpose!(out, rows, op::MixedShockOperators{D,T}, w) where {D,T}
    layout = _mixed_constraint_layout(op)
    fill!(w.volume, zero(T))
    fill!(w.face, zero(T))
    for i in eachindex(w.constraint_rows)
        row = w.constraint_rows[i]
        if row <= layout.cells
            w.volume[row] = rows[i]
        else
            face = _mixed_constraint_face_index(row - layout.cells, op.n[1], layout.faces)
            w.face[face] = rows[i]
        end
    end
    for c = 1:3
        _mixed_transpose!(out[c], w.volume, op, c)
    end
    _mixed_transpose!(op.temp, w.face, op, 3)
    out[2] .-= op.temp
    _mixed_transpose!(op.temp, w.face, op, 2)
    out[3] .+= op.temp
    for a in out
        a .*= op.dx[1]
        _mixed_finite(a, "mixed constraint transpose")
    end
    return out
end

struct _MixedHallNormal{T,O,W}
    op::O
    work::W
end
Base.size(A::_MixedHallNormal) = (length(A.work.rhs), length(A.work.rhs))
Base.size(A::_MixedHallNormal, d::Integer) = d <= 2 ? size(A)[d] : 1
Base.eltype(::_MixedHallNormal{T}) where {T} = T

function LinearAlgebra.mul!(out::Vector{T}, A::_MixedHallNormal{T}, input::Vector{T}) where {T}
    _mixed_finite(input, "mixed multiplier matvec input")
    _mixed_constraint_transpose!(A.work.adjoint, input, A.op, A.work)
    _mixed_mask_qinverse!(A.work.adjoint, A.op)
    _mixed_constraints!(out, A.work.adjoint, A.op, A.work)
    return out
end

function _mixed_source_scales(op)
    dx = _exact_rational(op.dx[1])
    transverse = zero(Rational{BigInt})
    for work in op.transverse, k in work.ky
        transverse += abs(_exact_rational(k))
    end
    return _mixed_source_scales(dx, transverse)
end

_mixed_source_scales(dx, transverse) =
    (divergence = dx * (2 / dx + transverse), current = dx * transverse)

_mixed_maxabs(a) = maximum(abs, a)
_mixed_vector_maxabs(vector) = maximum(_mixed_maxabs, vector)

function _mixed_direct_constraints(vector, op, w, relative, absolute, source)
    _mixed_divergence!(w.divergence, vector, op)
    _mixed_normal_current!(w.current, vector, op)
    div = _exact_rational(_mixed_maxabs(w.divergence))
    current = zero(Rational{BigInt})
    normal_zero = true
    for side in (1, op.n[1]), I in CartesianIndices(Base.tail(op.n))
        K = CartesianIndex((side, Tuple(I)...))
        current = max(current, abs(_exact_rational(w.current[K])))
        normal_zero &= _particle_stored_zero(vector[1][K])
    end
    return _mixed_direct_constraint_report(
        normal_zero,
        div,
        current,
        _exact_rational(op.dx[1]),
        _mixed_source_scales(op),
        relative,
        absolute,
        source,
    )
end

function _mixed_direct_constraint_report(
    normal_zero,
    div,
    current,
    dx,
    scales,
    relative,
    absolute,
    source,
)
    div_tolerance = absolute + relative * scales.divergence * source
    current_tolerance = absolute + relative * scales.current * source
    return (
        normal_zero = normal_zero,
        divergence = div,
        normal_current = current,
        scaled_divergence = dx * div,
        scaled_normal_current = dx * current,
        divergence_tolerance = div_tolerance,
        normal_current_tolerance = current_tolerance,
        passed = normal_zero && dx * div <= div_tolerance && dx * current <= current_tolerance,
    )
end

# Compare the original uncompressed native rows and the actual multiplier
# equation in one pass. Only the retained rows determine solver acceptance.
function _mixed_projection_residual(w, op, layout, controls)
    residual = magnitude = zero(Rational{BigInt})
    full_residual = full_magnitude = zero(Rational{BigInt})
    next = 1
    for row in eachindex(w.full_rhs)
        retained = next <= length(w.constraint_rows) && row == w.constraint_rows[next]
        value = retained ? w.image[next] : _mixed_constraint_value(row, op, w, layout)
        isfinite(value) || throw(ArgumentError("mixed scaled constraint image must be finite"))
        b = _exact_rational(w.full_rhs[row])
        defect = abs(b - _exact_rational(value))
        full_residual = max(full_residual, defect)
        full_magnitude = max(full_magnitude, abs(b))
        if retained
            residual = max(residual, defect)
            magnitude = max(magnitude, abs(b))
            next += 1
        end
    end
    return (
        _mixed_equation_gate(residual, magnitude, controls),
        _mixed_equation_gate(full_residual, full_magnitude, controls),
    )
end

function _mixed_equation_gate(residual, magnitude, controls)
    tolerance = controls.atol + controls.rtol * magnitude
    return (; residual, tolerance, passed = residual <= tolerance)
end

function _mixed_work_gate(value, norm1, norm2, relative, absolute)
    magnitude = abs(value)
    return magnitude <= absolute || (magnitude - absolute)^2 <= relative^2 * norm1 * norm2
end

function _mixed_actual_difference(B, candidate, input, op)
    dot, norm = zero(Rational{BigInt}), zero(Rational{BigInt})
    for c = 1:3, I in CartesianIndices(input[c])
        q = I[1] == 1 || I[1] == op.n[1] ? BigInt(1) // BigInt(2) : one(Rational{BigInt})
        difference = _exact_rational(candidate[c][I]) - _exact_rational(input[c][I])
        dot += q * _exact_rational(B[c][I]) * difference
        norm += q * difference^2
    end
    return dot, norm
end

function _mixed_subtraction_defect(input, candidate, beta)
    defect = zero(Rational{BigInt})
    for c = 1:3, i in eachindex(input[c])
        defect = max(
            defect,
            abs(
                _exact_rational(input[c][i]) - _exact_rational(beta[c][i]) -
                _exact_rational(candidate[c][i]),
            ),
        )
    end
    return defect
end

const _MixedHallProjectionControls = @NamedTuple{
    rtol::Rational{BigInt},
    atol::Rational{BigInt},
    work_rtol::Rational{BigInt},
    work_atol::Rational{BigInt},
    state_rtol::Rational{BigInt},
    state_atol::Rational{BigInt},
    maxiter::Int,
}

# Largest `T` value not above the exact nonnegative bound `q`.
function _mixed_krylov_bound(::Type{T}, q::Rational{BigInt}) where {T}
    value = _from_exact(T, q)
    return _exact_rational(value) > q ? prevfloat(value) : value
end

# MINRES-QLP stops on its 2-norm residual relative to the 2-norm source, while
# the exact equation gate bounds the largest row residual by the largest row
# source. The first stop therefore does not imply the gate. When the solver
# reports success but the gate fails, solve once more from a cold start with
# the gate tolerance itself as the absolute 2-norm target; the 2-norm dominates
# every row, so this target implies the gate up to the solver's residual
# recurrence. Accepted first solves are unchanged, and every exact gate is
# still re-evaluated on the returned candidate.
function _mixed_gate_retry(solve, attempt, ::Type{T}) where {T}
    solve.solver_solved && !solve.equation.passed || return solve
    return attempt(zero(T), _mixed_krylov_bound(T, solve.equation.tolerance))
end

function _mixed_project_candidate!(
    input::NTuple{3,Array{T,D}},
    op::MixedShockOperators{D,T},
    w::MixedHallProjectionWorkspace{D,T},
    controls::_MixedHallProjectionControls,
) where {D,T}
    attempt =
        (krylov_rtol, krylov_atol) ->
            _mixed_project_attempt!(input, op, w, controls, krylov_rtol, krylov_atol)
    solve = attempt(_from_exact(T, controls.rtol), _from_exact(T, controls.atol))
    return _mixed_gate_retry(solve, attempt, T)
end

function _mixed_project_attempt!(
    input::NTuple{3,Array{T,D}},
    op::MixedShockOperators{D,T},
    w::MixedHallProjectionWorkspace{D,T},
    controls::_MixedHallProjectionControls,
    krylov_rtol::T,
    krylov_atol::T,
) where {D,T}
    _mixed_mask!(w.masked, input, op)
    _mixed_constraints!(w.rhs, w.masked, op, w)
    layout = _mixed_constraint_layout(op)
    for i in eachindex(w.full_rhs)
        w.full_rhs[i] = _mixed_constraint_value(i, op, w, layout)
    end
    _mixed_finite(w.full_rhs, "mixed full scaled constraint source")
    operator = _MixedHallNormal{T,typeof(op),typeof(w)}(op, w)
    # No x0, preconditioner, shift, linesearch or history. The validated cold
    # workspace keeps the six-vector path; solver status is never sufficient.
    solver = w.solver::Krylov.MinresQlpWorkspace{T,T,Vector{T}}
    Krylov.minres_qlp!(
        solver,
        operator,
        w.rhs;
        M = I,
        λ = zero(T),
        linesearch = false,
        history = false,
        Artol = zero(T),
        rtol = krylov_rtol,
        atol = krylov_atol,
        itmax = controls.maxiter,
    )
    _mixed_finite(w.solver.x, "mixed solved multiplier")
    _mixed_constraint_transpose!(w.beta1, w.solver.x, op, w)
    _mixed_mask_qinverse!(w.beta1, op)
    for c = 1:3, I in CartesianIndices(input[c])
        normal_face = c == 1 && (I[1] == 1 || I[1] == op.n[1])
        w.beta[c][I] = normal_face ? input[c][I] : w.beta1[c][I]
        w.candidate[c][I] = w.masked[c][I] - w.beta1[c][I]
    end
    foreach(a -> _mixed_finite(a, "mixed projected candidate"), (w.beta..., w.candidate...))
    # beta1 is the fresh transpose image of the returned multiplier. The
    # forward application here completes the same matvec without repeating
    # the unchanged transpose, and leaves the full native rows available.
    _mixed_constraints!(w.image, w.beta1, op, w)
    equation, full_equation = _mixed_projection_residual(w, op, layout, controls)
    source = _exact_rational(max(_mixed_vector_maxabs(w.masked), _mixed_vector_maxabs(w.beta1)))
    constraints =
        _mixed_direct_constraints(w.candidate, op, w, controls.rtol, controls.atol, source)
    return (
        equation = equation,
        full_equation = full_equation,
        constraints = constraints,
        iterations = w.solver.stats.niter,
        solver_solved = w.solver.stats.solved,
        solver_status = w.solver.stats.status,
        subtraction_defect = _mixed_subtraction_defect(input, w.candidate, w.beta),
    )
end

"""
    project_mixed_field!(out, B, op, work; rtol=100eps(T), atol=0,
        work_rtol=100eps(T), work_atol=0, maxiter=200)

Project onto mixed divergence-free fields with both face Bx and Jx zero. Uses
normal-face DOF elimination and an independent constraint row basis for the
Q-orthogonal multiplier solve. Algebraically dependent DC/Nyquist rows are
excluded from that equation. Its true residual, fresh direct checks of all
physical constraints, orthogonality and energy must pass before output copies.
The redundant full native equation residual is reported separately. Returns
exact normalized-Q residual/work/energy ledgers and a borrowed private correction.
This is a restrictive perpendicular boundary space, not a Hall shock solver.
"""
function project_mixed_field!(
    out::NTuple{3,Array{T,D}},
    B::NTuple{3,Array{T,D}},
    op::MixedShockOperators{D,T},
    work::MixedHallProjectionWorkspace{D,T};
    rtol = 100eps(T),
    atol = zero(T),
    work_rtol = 100eps(T),
    work_atol = zero(T),
    maxiter = 200,
) where {D,T}
    _mixed_projection_preflight(out, B, op, work)
    controls = _mixed_projection_controls(T, rtol, atol, work_rtol, work_atol, rtol, atol, maxiter)
    solve = _mixed_project_candidate!(B, op, work, controls)
    before = _mixed_qdot(B, B, op)
    after = _mixed_qdot(work.candidate, work.candidate, op)
    correction = _mixed_qdot(work.beta, work.beta, op)
    dot = _mixed_qdot(work.candidate, work.beta, op)
    orthogonal = _mixed_work_gate(dot, after, correction, controls.work_rtol, controls.work_atol)
    energy = after / 2 <= before / 2 + controls.work_atol + controls.work_rtol * before / 2
    report = (
        solve = solve,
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
        energy ||
        throw(MixedHallProjectionError("field equation/constraint/work/energy gate", report))
    published_report = merge(report, (correction = work.beta,))
    for c = 1:3
        copyto!(out[c], work.candidate[c])
    end
    return published_report
end

"""
    project_mixed_rate!(out, rate, B, op, work; rtol=100eps(T), atol=0,
        state_rtol=100eps(T), state_atol=0, work_rtol=100eps(T), work_atol=0,
        maxiter=200)

Project a magnetic rate into the same perpendicular constraint space. B must
already have stored-zero normal faces and pass its separate direct constraints.
Gate the actual represented change in dot_Q(B,rate); exact power preservation
only follows for B truly in the algebraic space and an exact projection. All
reported finite-rounding/state/solve defects remain explicit.
"""
function project_mixed_rate!(
    out::NTuple{3,Array{T,D}},
    rate::NTuple{3,Array{T,D}},
    B::NTuple{3,Array{T,D}},
    op::MixedShockOperators{D,T},
    work::MixedHallProjectionWorkspace{D,T};
    rtol = 100eps(T),
    atol = zero(T),
    state_rtol = 100eps(T),
    state_atol = zero(T),
    work_rtol = 100eps(T),
    work_atol = zero(T),
    maxiter = 200,
) where {D,T}
    _mixed_projection_preflight(out, (rate..., B...), op, work)
    controls = _mixed_projection_controls(
        T,
        rtol,
        atol,
        work_rtol,
        work_atol,
        state_rtol,
        state_atol,
        maxiter,
    )
    source = _exact_rational(_mixed_vector_maxabs(B))
    state = _mixed_direct_constraints(B, op, work, controls.state_rtol, controls.state_atol, source)
    state.passed || throw(MixedHallProjectionError("input B state constraint gate", state))
    solve = _mixed_project_candidate!(rate, op, work, controls)
    power, actual_correction_norm = _mixed_actual_difference(B, work.candidate, rate, op)
    state_norm = _mixed_qdot(B, B, op)
    power_ok = _mixed_work_gate(
        power,
        state_norm,
        actual_correction_norm,
        controls.work_rtol,
        controls.work_atol,
    )
    report = (
        solve = solve,
        state = state,
        power_change = power,
        state_norm_squared = state_norm,
        actual_correction_norm_squared = actual_correction_norm,
        work_passed = power_ok,
    )
    solve.solver_solved && solve.equation.passed && solve.constraints.passed && power_ok ||
        throw(MixedHallProjectionError("rate equation/constraint/power gate", report))
    published_report = merge(report, (correction = work.beta,))
    for c = 1:3
        copyto!(out[c], work.candidate[c])
    end
    return published_report
end
