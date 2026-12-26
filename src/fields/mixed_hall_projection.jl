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

Private O(cells) fields, transforms and line scratch of the direct projection solver.
No part of it is physical checkpoint state. One caller; public projection outputs must be
independent of all operator and workspace roles.
"""
struct MixedHallProjectionWorkspace{D,T,M,F,B}
    n::NTuple{D,Int}
    L::NTuple{D,T}
    full_rhs::Vector{T}
    volume::Array{T,D}
    face::Array{T,D}
    divergence::Array{T,D}
    current::Array{T,D}
    masked::NTuple{3,Array{T,D}}
    beta1::NTuple{3,Array{T,D}}
    beta::NTuple{3,Array{T,D}}
    candidate::NTuple{3,Array{T,D}}
    spectra::NTuple{3,Array{Complex{T},D}}
    sums::Matrix{T}
    exact_sums::NTuple{5,_ExactProductSum}
    wavenumbers::NTuple{M,Vector{T}}
    scratch::_MixedModeScratch{T}
    forward::F
    backward::B
    free_current::NTuple{2,Bool}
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
    return (cells = cells, faces = faces, classes = classes, full = full)
end

# In each transverse null class, the two Qx-weighted divergence sums over odd
# and even x nodes vanish once normal faces are masked. Each face also has a
# zero sum of its normal-current rows in that class. Delete one representative
# of each disjoint dependency. Every active transverse mode has independent
# divergence and face-current rows, driven by its parallel and perpendicular
# tangential components, respectively. The retained system has full row rank.
@inline function _mixed_retain_constraint_row(ix, transverse, classes, face)
    representative = all(d -> transverse[d] <= classes[d], eachindex(classes))
    return !(representative && (face || ix <= 2))
end

@inline function _mixed_constraint_face_index(row, nx, faces)
    if row <= faces
        return (row - 1) * nx + 1
    end
    return (row - faces) * nx
end

# Wavenumbers times dx[1]. The real transform keeps half of the first transverse axis.
function _mixed_projection_wavenumbers(op::MixedShockOperators{D,T}) where {D,T}
    return ntuple(Val(D - 1)) do d
        ky = op.transverse[d].ky
        T[op.dx[1] * k for k in (d == 1 ? view(ky, 1:(length(ky)÷2+1)) : ky)]
    end
end

# `free_current` marks the x faces that a normal current may cross.
function MixedHallProjectionWorkspace(
    op::MixedShockOperators{D,T};
    free_current::NTuple{2,Bool} = (false, false),
) where {D,T}
    _mixed_storage(op)
    layout = _mixed_constraint_layout(op)
    A() = zeros(T, op.n)
    V() = (A(), A(), A())
    volume, wavenumbers = A(), _mixed_projection_wavenumbers(op)
    S() = zeros(Complex{T}, op.n[1], map(length, wavenumbers)...)
    spectra = (S(), S(), S())
    flags = FFTW.ESTIMATE
    forward = plan_rfft(volume, 2:D; flags, num_threads = 1)
    backward = plan_brfft(spectra[1], op.n[2], 2:D; flags, num_threads = 1)
    return MixedHallProjectionWorkspace(
        op.n,
        op.L,
        zeros(T, layout.full),
        volume,
        A(),
        A(),
        A(),
        V(),
        V(),
        V(),
        V(),
        spectra,
        zeros(T, 8, prod(layout.classes)),
        ntuple(_ -> _ExactProductSum(), Val(5)),
        wavenumbers,
        _MixedModeScratch{T}(op.n[1]),
        forward,
        backward,
        free_current,
    )
end

_mixed_projection_fields(w) =
    (w.volume, w.face, w.divergence, w.current, w.masked..., w.beta1..., w.beta..., w.candidate...)
_mixed_projection_arrays(w) = (
    _mixed_projection_fields(w)...,
    w.full_rhs,
    w.spectra...,
    w.sums,
    w.wavenumbers...,
    _mixed_mode_arrays(w.scratch)...,
    map(sum -> sum.limbs, w.exact_sums)...,
)

function _mixed_projection_storage(
    w::MixedHallProjectionWorkspace{D,T},
    op::MixedShockOperators,
) where {D,T}
    w.n == op.n && w.L == op.L ||
        throw(ArgumentError("mixed projection workspace geometry changed"))
    layout = _mixed_constraint_layout(op)
    length(w.full_rhs) == layout.full ||
        throw(DimensionMismatch("mixed projection full constraint observation shape changed"))
    w.wavenumbers == _mixed_projection_wavenumbers(op) ||
        throw(ArgumentError("mixed projection wavenumbers changed"))
    size(w.sums) == (8, prod(layout.classes)) &&
        all(a -> length(a) == op.n[1], _mixed_mode_arrays(w.scratch)) ||
        throw(DimensionMismatch("mixed projection scratch shape changed"))
    all(sum -> length(sum.limbs) == _PRODUCT_SUM_LIMBS, w.exact_sums) ||
        throw(DimensionMismatch("mixed projection scratch shape changed"))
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
    return (rtol = r, atol = a, work_rtol = wr, work_atol = wa, state_rtol = sr, state_atol = sa)
end

function _mixed_mask!(out::NTuple{3,Array{T,D}}, input, op) where {T,D}
    for c = 1:3, I in CartesianIndices(out[c])
        normal_face = c == 1 && (I[1] == 1 || I[1] == op.n[1])
        out[c][I] = normal_face ? zero(T) : input[c][I]
    end
    return out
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

function _mixed_observe!(vector, op, w)
    _mixed_divergence!(w.divergence, vector, op)
    _mixed_normal_current!(w.current, vector, op)
    # Without a defect there, the smallest correction leaves the current of a free face alone.
    for side = 1:2
        w.free_current[side] || continue
        for I in CartesianIndices(Base.tail(op.n))
            w.current[_mixed_face_node(op, side, I)] = zero(eltype(w.current))
        end
    end
    return nothing
end

# Smallest correction in the SBP norm that removes the constraint defects in `full_rhs`.
function _mixed_correction!(
    w::MixedHallProjectionWorkspace{D,T},
    op::MixedShockOperators{D,T},
) where {D,T}
    layout = _mixed_constraint_layout(op)
    magnitude = _mixed_maxabs(w.full_rhs)
    if iszero(magnitude)
        foreach(a -> fill!(a, zero(T)), w.beta1)
        return nothing
    end
    scale = _mixed_row_scale(magnitude)
    fill!(w.face, zero(T))
    for row in eachindex(w.full_rhs)
        value = w.full_rhs[row] / scale
        if row <= layout.cells
            w.volume[row] = value
        else
            w.face[_mixed_constraint_face_index(row - layout.cells, op.n[1], layout.faces)] = value
        end
    end
    ranges = map(Base.OneTo, Base.tail(op.n))
    _mixed_null_sums!(w.sums, w.volume, w.face, ranges, layout.classes)
    _mixed_balance_rows!(w.volume, w.face, w.sums, ranges, layout.classes)
    LinearAlgebra.mul!(w.spectra[1], w.forward, w.volume)
    LinearAlgebra.mul!(w.spectra[2], w.forward, w.face)
    _mixed_solve_modes!(w.spectra..., w.wavenumbers, w.scratch)
    for c = 1:3
        LinearAlgebra.mul!(w.beta1[c], w.backward, w.spectra[c])
        @. w.beta1[c] = w.beta1[c] / layout.faces * scale
        _mixed_finite(w.beta1[c], "mixed projection correction")
    end
    for I in CartesianIndices(Base.tail(op.n)), ix in (1, op.n[1])
        w.beta1[1][ix, I] = zero(T)
    end
    return nothing
end

_mixed_source_scales(op) = _mixed_source_scales(op, _ExactProductSum())
_mixed_source_scales(op::MixedShockOperators, total::_ExactProductSum) =
    _mixed_source_scales(_exact_rational(op.dx[1]), map(work -> work.ky, op.transverse), total)

# Bounds from the spacing along x and the wavenumbers of each transverse axis.
function _mixed_source_scales(dx, wavenumbers, total::_ExactProductSum = _ExactProductSum())
    _reset_product_sum!(total)
    for axis in wavenumbers, k in axis
        _add_product!(total, abs(k), one(k))
    end
    transverse = _exact_rational(total)
    return (divergence = dx * (2 / dx + transverse), current = dx * transverse)
end

_mixed_maxabs(a) = maximum(abs, a)
_mixed_vector_maxabs(vector) = maximum(_mixed_maxabs, vector)

function _mixed_direct_constraints(vector, op, w, relative, absolute, source)
    _mixed_observe!(vector, op, w)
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
        _mixed_source_scales(op, w.exact_sums[1]),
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

# Exact largest |source - value| and |source| over the retained rows, then over all rows.
function _mixed_equation_maxima(source::AbstractVector{T}, value_at, retained_at) where {T}
    retained = full = (zero(T), zero(Rational{BigInt}))
    magnitude = full_magnitude = zero(T)
    filtered = _boris_accuracy_mode()
    for row in eachindex(source)
        value, expected = value_at(row), source[row]
        isfinite(value) || throw(ArgumentError("mixed scaled constraint image must be finite"))
        full = _note_difference(full, expected, value, filtered)
        full_magnitude = max(full_magnitude, abs(expected))
        if retained_at(row)
            retained = _note_difference(retained, expected, value, filtered)
            magnitude = max(magnitude, abs(expected))
        end
    end
    return retained[2], _exact_rational(magnitude), full[2], _exact_rational(full_magnitude)
end

# Compare the defects of the input with the observed image of the correction.
# Only the independent rows determine acceptance.
function _mixed_projection_residual(w, op, layout, controls)
    transverse = CartesianIndices(Base.tail(op.n))
    maxima = _mixed_equation_maxima(
        w.full_rhs,
        row -> _mixed_constraint_value(row, op, w, layout),
        row -> _mixed_retained_row(row, op.n[1], layout, transverse),
    )
    return (
        _mixed_equation_gate(maxima[1], maxima[2], controls),
        _mixed_equation_gate(maxima[3], maxima[4], controls),
    )
end

@inline function _mixed_retained_row(row, nx, layout, transverse)
    face = row > layout.cells
    column = face ? mod1(row - layout.cells, layout.faces) : (row - 1) ÷ nx + 1
    return _mixed_retain_constraint_row(mod1(row, nx), transverse[column], layout.classes, face)
end

function _mixed_equation_gate(residual, magnitude, controls)
    tolerance = controls.atol + controls.rtol * magnitude
    return (; residual, tolerance, passed = residual <= tolerance)
end

function _mixed_work_gate(value, norm1, norm2, relative, absolute)
    magnitude = abs(value)
    return magnitude <= absolute || (magnitude - absolute)^2 <= relative^2 * norm1 * norm2
end

# Exact B ⋅ (candidate - input) and |candidate - input|² with half weight on both x faces.
function _mixed_actual_difference(B, candidate, input, op)
    return _mixed_actual_difference(
        B,
        candidate,
        input,
        op,
        (_ExactProductSum(), _ExactProductSum()),
        (_ExactProductSum(), _ExactProductSum()),
    )
end
function _mixed_actual_difference(
    B,
    candidate,
    input,
    op,
    dot::NTuple{2,_ExactProductSum},
    norm::NTuple{2,_ExactProductSum},
)
    foreach(_reset_product_sum!, dot)
    foreach(_reset_product_sum!, norm)
    native = _boris_accuracy_mode()
    for c = 1:3, I in CartesianIndices(input[c])
        region = I[1] == 1 || I[1] == op.n[1] ? 1 : 2
        new, old, field = candidate[c][I], input[c][I], B[c][I]
        new == old && continue
        # The difference of two close numbers is exact.
        change, rest = _eft_two_sum(Float64(new), -Float64(old))
        if native && iszero(rest)
            _add_product!(dot[region], field, change)
            _add_product!(norm[region], change, change)
            continue
        end
        _add_product!(dot[region], field, new)
        _add_product!(dot[region], -field, old)
        _add_product!(norm[region], new, new)
        _add_product!(norm[region], old, old)
        _add_product!(norm[region], -new, old)
        _add_product!(norm[region], -new, old)
    end
    total(sums) = _exact_rational(sums[1]) / 2 + _exact_rational(sums[2])
    return total(dot), total(norm)
end

# Exact largest |input - beta - candidate|. Error-free sums give each defect in three
# parts. The rational is formed only if a native upper bound reaches the largest so far.
function _mixed_subtraction_defect(input, candidate, beta)
    native = _boris_accuracy_mode()
    defect, reached = zero(Rational{BigInt}), 0.0
    for c = 1:3, i in eachindex(input[c])
        old, removed, new = input[c][i], beta[c][i], candidate[c][i]
        if native
            sum, low = _eft_two_sum(Float64(old), -Float64(removed))
            high, rest = _eft_two_sum(sum, -Float64(new))
            iszero(high) && iszero(rest) && iszero(low) && continue
            upper = abs(high + (rest + low)) + 0x1p-50 * (abs(high) + abs(rest) + abs(low))
            upper < reached && continue
        end
        exact = abs(_exact_rational(old) - _exact_rational(removed) - _exact_rational(new))
        if exact > defect
            defect = exact
            reached = prevfloat(_from_exact(Float64, defect))
        end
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
}

function _mixed_project_candidate!(
    input::NTuple{3,Array{T,D}},
    op::MixedShockOperators{D,T},
    w::MixedHallProjectionWorkspace{D,T},
    controls::_MixedHallProjectionControls,
) where {D,T}
    _mixed_mask!(w.masked, input, op)
    _mixed_observe!(w.masked, op, w)
    layout = _mixed_constraint_layout(op)
    for i in eachindex(w.full_rhs)
        w.full_rhs[i] = _mixed_constraint_value(i, op, w, layout)
    end
    _mixed_finite(w.full_rhs, "mixed full scaled constraint source")
    _mixed_correction!(w, op)
    for c = 1:3, I in CartesianIndices(input[c])
        normal_face = c == 1 && (I[1] == 1 || I[1] == op.n[1])
        w.beta[c][I] = normal_face ? input[c][I] : w.beta1[c][I]
        w.candidate[c][I] = w.masked[c][I] - w.beta1[c][I]
    end
    foreach(a -> _mixed_finite(a, "mixed projected candidate"), (w.beta..., w.candidate...))
    # Observe the stored correction with the same native derivatives as its source.
    _mixed_observe!(w.beta1, op, w)
    equation, full_equation = _mixed_projection_residual(w, op, layout, controls)
    source = _exact_rational(max(_mixed_vector_maxabs(w.masked), _mixed_vector_maxabs(w.beta1)))
    constraints =
        _mixed_direct_constraints(w.candidate, op, w, controls.rtol, controls.atol, source)
    return (
        equation = equation,
        full_equation = full_equation,
        constraints = constraints,
        subtraction_defect = _mixed_subtraction_defect(input, w.candidate, w.beta),
    )
end

"""
    project_mixed_field!(out, B, op, work; rtol=100eps(T), atol=0,
        work_rtol=100eps(T), work_atol=0)

Project onto mixed divergence-free fields with both face Bx and Jx zero. A direct
solve in each transverse Fourier mode gives the Q-orthogonal correction in
O(N log N) operations. Algebraically dependent DC/Nyquist rows are
excluded from its equation. The true residual, fresh direct checks of all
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
) where {D,T}
    _mixed_projection_preflight(out, B, op, work)
    controls = _mixed_projection_controls(T, rtol, atol, work_rtol, work_atol, rtol, atol)
    solve = _mixed_project_candidate!(B, op, work, controls)
    sums = work.exact_sums
    before = _mixed_qdot(B, B, op, sums[1], sums[2])
    after = _mixed_qdot(work.candidate, work.candidate, op, sums[1], sums[2])
    correction = _mixed_qdot(work.beta, work.beta, op, sums[1], sums[2])
    dot = _mixed_qdot(work.candidate, work.beta, op, sums[1], sums[2])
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
    solve.equation.passed && solve.constraints.passed && orthogonal && energy ||
        throw(MixedHallProjectionError("field equation/constraint/work/energy gate", report))
    published_report = merge(report, (correction = work.beta,))
    for c = 1:3
        copyto!(out[c], work.candidate[c])
    end
    return published_report
end

# The actual correction is the difference between two stored rates. A componentwise subtraction
# can round away part of a tiny correction and leave a remainder that does work. Keep the solved
# correction and its equation check. The input itself is another possible representation of
# rate - c only when its exact Q-norm error is within the usual nearest-rounding bound
# u * ‖rate - c‖_Q. It must also pass every direct constraint, including exact normal faces,
# and c must independently pass the work gate. Never substitute a zero correction in the solve.
function _mixed_identity_rate!(w, op, rate, B, state_norm, controls)
    c, sums = w.beta, w.exact_sums
    qdot(a, b) = _mixed_qdot(a, b, op, sums[1], sums[2])
    error2 = qdot(c, c)
    norm2 = qdot(rate, rate) - 2 * qdot(rate, c) + error2
    u = _exact_rational(eps(eltype(op.temp))) / 2
    error2 <= u^2 * norm2 || return nothing
    _mixed_work_gate(qdot(B, c), state_norm, error2, controls.work_rtol, controls.work_atol) ||
        return nothing
    source = _exact_rational(_mixed_vector_maxabs(rate))
    constraints = _mixed_direct_constraints(rate, op, w, controls.rtol, controls.atol, source)
    constraints.passed || return nothing
    foreach(copyto!, w.candidate, rate)
    subtraction_defect = _mixed_subtraction_defect(rate, w.candidate, c)
    return (; constraints, subtraction_defect)
end

function _mixed_rate_work(B, rate, op, work, state_norm, controls)
    sums = work.exact_sums
    power, actual = _mixed_actual_difference(
        B,
        work.candidate,
        rate,
        op,
        (sums[1], sums[2]),
        (sums[3], sums[4]),
    )
    passed = _mixed_work_gate(power, state_norm, actual, controls.work_rtol, controls.work_atol)
    return (; power_change = power, actual_correction_norm_squared = actual, work_passed = passed)
end

"""
    project_mixed_rate!(out, rate, B, op, work; rtol=100eps(T), atol=0,
        state_rtol=100eps(T), state_atol=0, work_rtol=100eps(T), work_atol=0,
        normal_field=0)

Project a magnetic rate into the same perpendicular constraint space. B must
already have stored-zero normal faces and pass its separate direct constraints.
If a uniform normal field was subtracted from B, give it as `normal_field`. It
belongs to the magnitudes that the relative tolerances of B refer to.
Gate the actual represented change in dot_Q(B,rate); exact power preservation
only follows for B truly in the algebraic space and an exact projection. If the componentwise
subtraction fails that gate, an admissible input may represent the projection within one unit
roundoff in Q norm. The equation and work of the solved correction must still pass. All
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
    normal_field = zero(T),
) where {D,T}
    _mixed_projection_preflight(out, (rate..., B...), op, work)
    controls =
        _mixed_projection_controls(T, rtol, atol, work_rtol, work_atol, state_rtol, state_atol)
    uniform = _exact_rational(_require_finite_real("normal_field", normal_field, T))
    source = max(_exact_rational(_mixed_vector_maxabs(B)), abs(uniform))
    state = _mixed_direct_constraints(B, op, work, controls.state_rtol, controls.state_atol, source)
    state.passed || throw(MixedHallProjectionError("input B state constraint gate", state))
    solve = _mixed_project_candidate!(rate, op, work, controls)
    sums = work.exact_sums
    state_norm = _mixed_qdot(B, B, op, sums[1], sums[2])
    # The SBP weights of a line add up to n[1] - 1 cells.
    state_norm += uniform^2 * (op.n[1] - 1) * prod(Base.tail(op.n))
    observed = _mixed_rate_work(B, rate, op, work, state_norm, controls)
    if solve.equation.passed && solve.constraints.passed && !observed.work_passed
        rounded = _mixed_identity_rate!(work, op, rate, B, state_norm, controls)
        if rounded !== nothing
            solve = merge(solve, rounded)
            observed = _mixed_rate_work(B, rate, op, work, state_norm, controls)
        end
    end
    report = (
        solve = solve,
        state = state,
        power_change = observed.power_change,
        state_norm_squared = state_norm,
        actual_correction_norm_squared = observed.actual_correction_norm_squared,
        work_passed = observed.work_passed,
    )
    solve.equation.passed && solve.constraints.passed && observed.work_passed ||
        throw(MixedHallProjectionError("rate equation/constraint/power gate", report))
    published_report = merge(report, (correction = work.beta,))
    for c = 1:3
        copyto!(out[c], work.candidate[c])
    end
    return published_report
end
