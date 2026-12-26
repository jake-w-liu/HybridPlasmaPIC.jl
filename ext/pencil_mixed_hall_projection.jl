const _MIXED_PENCIL_PROJECTION = "Distributed mixed Hall projection"

# Complex fields on the pencils that lead from the transform output to full x lines.
# The last pencil of the route holds the three components of the mode solver.
mutable struct _MixedPencilModes{W,T,K}
    const route::W
    const wavenumbers::K
    const scratch::HybridPlasmaPIC._MixedModeScratch{T}
end

mutable struct DistributedMixedHallProjectionWorkspace{O,R,T,M}
    const op::O
    const full_rhs::Vector{T}
    const sums::Matrix{T}
    const modes::M
    const volume::R
    const face::R
    const divergence::R
    const current::R
    const masked::NTuple{3,R}
    const adjoint::NTuple{3,R}
    const correction::NTuple{3,R}
    const candidate::NTuple{3,R}
end

# Each transpose moves one process-grid dimension. The spectral pencil splits x over the
# first one, so a single transpose to the last transverse axis frees the x lines. That
# axis can be shorter than the grid dimension in 3D. Retracing the transform always works.
function _mixed_pencil_mode_route(op::DistributedMixedShockOperators{D}) where {D}
    spectral = PencilArrays.pencil(op.spectral)
    ranks = size(PencilArrays.topology(spectral))
    decompositions = if D == 2
        ((2,),)
    elseif ranks[1] <= op.n[3]
        ((3, 2),)
    else
        ((1, 3), (2, 3))
    end
    pencils = map(decompositions) do decomp_dims
        PencilArrays.Pencil(spectral; decomp_dims, permute = PencilArrays.NoPermutation())
    end
    field(pencil) = PencilArrays.PencilArray{eltype(op.spectral)}(undef, pencil)
    return (map(field, Base.front(pencils))..., ntuple(_ -> field(last(pencils)), 3))
end

function _mixed_pencil_modes(op::DistributedMixedShockOperators{D,T}) where {D,T}
    route = _mixed_pencil_mode_route(op)
    ranges = _mixed_pencil_ranges(first(last(route)))
    return _MixedPencilModes(
        route,
        _mixed_pencil_wavenumbers(op, ranges),
        HybridPlasmaPIC._MixedModeScratch{T}(op.n[1]),
    )
end

_mixed_pencil_ranges(field) =
    Base.tail(PencilArrays.range_local(PencilArrays.pencil(field), PencilArrays.LogicalOrder()))

_mixed_pencil_wavenumbers(op::DistributedMixedShockOperators{D,T}, ranges) where {D,T} =
    map((modes, range) -> T[op.dx[1] * imag(k) for k in view(modes, range)], op.ik, ranges)

_mixed_pencil_travel!(out, field, ::Tuple{}) = PencilArrays.transpose!(out, field)
_mixed_pencil_travel!(out, field, through::Tuple) =
    _mixed_pencil_travel!(out, PencilArrays.transpose!(first(through), field), Base.tail(through))

_mixed_pencil_mode_arrays(modes) = (
    map(parent, Base.front(modes.route))...,
    map(parent, last(modes.route))...,
    modes.wavenumbers...,
    HybridPlasmaPIC._mixed_mode_arrays(modes.scratch)...,
)

"""
    distributed_mixed_hall_projection_workspace(op)

Collectively allocate rank-owned scratch for the direct mixed perpendicular field and
rate projection. Each rank keeps its transverse tile and the x lines of its
transverse Fourier modes. Scratch is single-caller.
"""
function HybridPlasmaPIC.distributed_mixed_hall_projection_workspace(
    op::DistributedMixedShockOperators{D,T},
) where {D,T}
    return HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_PROJECTION,
        "workspace allocation",
    ) do
        cells = length(op.physical)
        A() = HybridPlasmaPIC.distributed_field(op)
        V() = ntuple(_ -> A(), 3)
        DistributedMixedHallProjectionWorkspace(
            op,
            zeros(T, cells + 2 * (cells ÷ op.n[1])),
            zeros(T, 8, prod(HybridPlasmaPIC._mixed_constraint_layout(op.n).classes)),
            _mixed_pencil_modes(op),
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
    return (w.full_rhs, w.sums, _mixed_pencil_mode_arrays(w.modes)...)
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

# Divergence and normal current of `v`, whose transverse components `magnitude` bounds.
function _mixed_pencil_observe!(failure, v, op, w, magnitude)
    transformed = _mixed_pencil_transverse!(
        failure,
        (w.divergence, w.current),
        (v[2], v[3]),
        op,
        _MIXED_PAIRED_CURL,
        magnitude,
    )
    return _mixed_pencil_defer(transformed) do
        _mixed_pencil_add_normal!(w.divergence, v[1], op)
        HybridPlasmaPIC._mixed_finite(parent(w.current), "distributed mixed normal current")
    end
end

@inline function _mixed_pencil_constraint_value(row, op, w, cells, faces)
    if row <= cells
        return op.dx[1] * parent(w.divergence)[row]
    end
    ix = HybridPlasmaPIC._mixed_constraint_face_index(row - cells, op.n[1], faces)
    return op.dx[1] * parent(w.current)[ix]
end

# Multiply the rows by dx[1], keep them as the source of the correction and return the
# largest one on any rank.
function _mixed_pencil_source!(op, w, magnitude)
    observed = _mixed_pencil_observe!(nothing, w.masked, op, w, magnitude)
    rows = _mixed_pencil_defer(observed) do
        cells = length(w.divergence)
        faces = cells ÷ op.n[1]
        for row in eachindex(w.full_rhs)
            w.full_rhs[row] = _mixed_pencil_constraint_value(row, op, w, cells, faces)
        end
    end
    owned = (maximum(abs, w.full_rhs),)
    context = _MIXED_PENCIL_PROJECTION
    return only(_mixed_pencil_reduce(rows, owned, op, context, "constraint rows"))
end

# Smallest correction in the SBP norm that removes the constraint defects in `full_rhs`.
# The normal faces stay zero. Every rank works with the same scale and null-class sums.
function _mixed_pencil_correction!(op, w, magnitude)
    T, adjoint = typeof(magnitude), w.adjoint
    if iszero(magnitude)
        foreach(a -> fill!(parent(a), zero(T)), adjoint)
        return adjoint
    end
    scale = HybridPlasmaPIC._mixed_row_scale(magnitude)
    volume, face = parent(w.volume), parent(w.face)
    cells = length(volume)
    faces = cells ÷ op.n[1]
    fill!(face, zero(T))
    for row in eachindex(w.full_rhs)
        value = w.full_rhs[row] / scale
        if row <= cells
            volume[row] = value
        else
            face[HybridPlasmaPIC._mixed_constraint_face_index(row - cells, op.n[1], faces)] = value
        end
    end
    ranges = _mixed_pencil_ranges(op.physical)
    classes = HybridPlasmaPIC._mixed_constraint_layout(op.n).classes
    HybridPlasmaPIC._mixed_null_sums!(w.sums, volume, face, ranges, classes)
    MPI.Allreduce!(w.sums, +, op.comm)
    HybridPlasmaPIC._mixed_balance_rows!(volume, face, w.sums, ranges, classes)

    through = Base.front(w.modes.route)
    lines = last(w.modes.route)
    for (line, source) in ((lines[1], volume), (lines[2], face))
        parent(op.physical) .= source
        mul!(op.spectral, op.plan, op.physical)
        _mixed_pencil_travel!(line, op.spectral, through)
    end
    HybridPlasmaPIC._mixed_solve_modes!(map(parent, lines)..., w.modes.wavenumbers, w.modes.scratch)
    # Fields 2 and 3 are real, so one complex transform returns both.
    paired = parent(lines[2])
    paired .+= im .* parent(lines[3])
    for (line, first_out, second_out) in
        ((lines[1], adjoint[1], nothing), (lines[2], adjoint[2], adjoint[3]))
        _mixed_pencil_travel!(op.spectral, line, reverse(through))
        ldiv!(op.physical, op.plan, op.spectral)
        _mixed_pencil_unpack!(first_out, real, op.physical, scale)
        _mixed_pencil_unpack!(second_out, imag, op.physical, scale)
    end
    normal = parent(adjoint[1])
    for I in CartesianIndices(Base.tail(axes(normal))), ix in (1, op.n[1])
        normal[ix, I] = zero(T)
    end
    return adjoint
end

# Exact largest defects and sources of the observed correction on the owned rows.
function _mixed_pencil_equation_maxima(op, w)
    cells = length(w.divergence)
    faces = cells ÷ op.n[1]
    classes = HybridPlasmaPIC._mixed_constraint_layout(op.n).classes
    transverse = CartesianIndices(_mixed_pencil_ranges(op.physical))
    owned = (; cells, faces, classes)
    return HybridPlasmaPIC._mixed_equation_maxima(
        w.full_rhs,
        row -> _mixed_pencil_constraint_value(row, op, w, cells, faces),
        row -> HybridPlasmaPIC._mixed_retained_row(row, op.n[1], owned, transverse),
    )
end

# Largest owned divergence and face current, and one if a normal face value is nonzero.
function _mixed_pencil_constraint_maxima(
    normal,
    divergence,
    current,
    op::DistributedMixedShockOperators{D,T},
) where {D,T}
    faces, stored = parent(current), parent(normal)
    face_current, nonzero = zero(T), zero(T)
    for I in CartesianIndices(Base.tail(axes(faces))), ix in (1, op.n[1])
        face_current = max(face_current, abs(faces[ix, I]))
        HybridPlasmaPIC._particle_stored_zero(stored[ix, I]) || (nonzero = one(T))
    end
    return _mixed_pencil_magnitude(divergence), face_current, nonzero
end

# Gate global constraint maxima of a field no larger than `source`.
function _mixed_pencil_constraint_report(rows, op, relative, absolute, source)
    exact = HybridPlasmaPIC._exact_rational
    dx = exact(op.dx[1])
    wavenumbers = map(axis -> Iterators.map(imag, axis), op.ik)
    return HybridPlasmaPIC._mixed_direct_constraint_report(
        iszero(rows[3]),
        exact(rows[1]),
        exact(rows[2]),
        dx,
        HybridPlasmaPIC._mixed_source_scales(dx, wavenumbers),
        relative,
        absolute,
        exact(source),
    )
end

# Observe the stored field `v` on all physical divergence and current rows.
function _mixed_pencil_state_constraints(v, op, w, relative, absolute)
    context = _MIXED_PENCIL_PROJECTION
    sizes = _mixed_pencil_reduce(nothing, map(_mixed_pencil_magnitude, v), op, context, "state")
    failure = _mixed_pencil_observe!(nothing, v, op, w, max(sizes[2], sizes[3]))
    owned = _mixed_pencil_constraint_maxima(v[1], w.divergence, w.current, op)
    rows = _mixed_pencil_reduce(failure, owned, op, context, "state constraints")
    return _mixed_pencil_constraint_report(rows, op, relative, absolute, max(sizes...))
end

# Fill the candidate and correction of `input`. Return the owned maxima of the equation
# and constraint rows, the largest source field on any rank and a deferred failure.
function _mixed_pencil_project_candidate!(
    failure,
    input,
    op::DistributedMixedShockOperators{D,T},
    w,
) where {D,T}
    context = _MIXED_PENCIL_PROJECTION
    fields, masked = map(parent, input), map(parent, w.masked)
    prepared = _mixed_pencil_defer(failure) do
        HybridPlasmaPIC._mixed_mask!(masked, fields, op)
    end
    inputs =
        _mixed_pencil_reduce(prepared, map(_mixed_pencil_magnitude, w.masked), op, context, "input")
    adjoint =
        _mixed_pencil_correction!(op, w, _mixed_pencil_source!(op, w, max(inputs[2], inputs[3])))
    assembled = _mixed_pencil_defer(nothing) do
        candidate, correction, beta =
            map(parent, w.candidate), map(parent, w.correction), map(parent, adjoint)
        for c = 1:3, I in CartesianIndices(fields[c])
            face = c == 1 && (I[1] == 1 || I[1] == op.n[1])
            correction[c][I] = face ? fields[c][I] : beta[c][I]
            candidate[c][I] = masked[c][I] - beta[c][I]
        end
        HybridPlasmaPIC._mixed_finite(correction[1], "distributed mixed projected candidate")
    end
    sizes = _mixed_pencil_reduce(
        assembled,
        map(_mixed_pencil_magnitude, (adjoint..., w.candidate...)),
        op,
        context,
        "projected candidate",
    )
    # Observe the stored correction with the same native derivatives as its source,
    # then the stored candidate on all physical divergence and current rows.
    observed = _mixed_pencil_observe!(nothing, adjoint, op, w, max(sizes[2], sizes[3]))
    unknown = ntuple(_ -> zero(Rational{BigInt}), 4)
    equations, compared = _mixed_pencil_attempt(observed, unknown) do
        _mixed_pencil_equation_maxima(op, w)
    end
    closed = _mixed_pencil_observe!(compared, w.candidate, op, w, max(sizes[5], sizes[6]))
    rows = _mixed_pencil_constraint_maxima(w.candidate[1], w.divergence, w.current, op)
    source = max(inputs..., sizes[1], sizes[2], sizes[3])
    magnitude = max(sizes[4], sizes[5], sizes[6])
    return (; equations, rows, source, magnitude), closed
end

# Exact owned sums followed by maxima, reduced together. The last seven maxima belong to
# the equation and constraint rows of a candidate.
function _mixed_pencil_projection_sum(f, failure, owned, op, ::Val{S}, ::Val{N}) where {S,N}
    Q = HybridPlasmaPIC._exact_rational
    combine(a, b) = ntuple(i -> i <= S ? a[i] + b[i] : max(a[i], b[i]), Val(N))
    return _pencil_exact_sum(
        op.comm,
        _MIXED_PENCIL_PROJECTION,
        "owned projection work and gates",
        "global projection work and gates",
        ntuple(_ -> zero(Rational{BigInt}), Val(N)),
        combine,
    ) do
        failure === nothing || throw(failure)
        (f()..., owned.equations..., map(Q, owned.rows)...)
    end
end

function _mixed_pencil_solve_report(maxima, defect, source, op, controls)
    gate = HybridPlasmaPIC._mixed_equation_gate
    return (
        equation = gate(maxima[1], maxima[2], controls),
        full_equation = gate(maxima[3], maxima[4], controls),
        constraints = _mixed_pencil_constraint_report(
            (maxima[5], maxima[6], maxima[7]),
            op,
            controls.rtol,
            controls.atol,
            source,
        ),
        subtraction_defect = defect,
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
) where {D,T}
    controls = _mixed_pencil_projection_controls(
        out,
        (B,),
        op,
        w,
        (rtol, atol, work_rtol, work_atol, rtol, atol),
    )
    return _mixed_pencil_project_field!(nothing, out, B, op, w, controls)
end

# Project an admitted field. A deferred failure of its preparation stops every rank here.
function _mixed_pencil_project_field!(failure, out, B, op, w, controls; check_state = false)
    owned, observed = _mixed_pencil_project_candidate!(failure, B, op, w)
    totals = _mixed_pencil_projection_sum(observed, owned, op, Val(4), Val(12)) do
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
    before, after, correction, dot, defect = totals
    maxima = ntuple(i -> totals[5+i], Val(7))
    solve = _mixed_pencil_solve_report(maxima, defect, owned.source, op, controls)
    orthogonal = HybridPlasmaPIC._mixed_work_gate(
        dot,
        after,
        correction,
        controls.work_rtol,
        controls.work_atol,
    )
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
    solve.equation.passed && solve.constraints.passed && orthogonal && energy || throw(
        HybridPlasmaPIC.MixedHallProjectionError(
            "distributed field equation/constraint/work/energy gate",
            report,
        ),
    )
    if check_state
        # A published endpoint is the input to the next step and to checkpoint validation.
        # Their gate uses the stored field magnitude, which can be smaller than the source.
        state = _mixed_pencil_constraint_report(
            (maxima[5], maxima[6], maxima[7]),
            op,
            controls.state_rtol,
            controls.state_atol,
            owned.magnitude,
        )
        state.passed || throw(
            HybridPlasmaPIC.MixedHallProjectionError(
                "distributed projected B state constraint gate",
                state,
            ),
        )
    end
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
) where {D,T}
    controls = _mixed_pencil_projection_controls(
        out,
        (rate, B),
        op,
        w,
        (rtol, atol, work_rtol, work_atol, state_rtol, state_atol),
    )
    state = _mixed_pencil_state_constraints(B, op, w, controls.state_rtol, controls.state_atol)
    return _mixed_pencil_project_rate!(out, rate, B, op, w, controls, state)
end

# Project an admitted rate at the field B with the given constraint report.
function _mixed_pencil_project_rate!(out, rate, B, op, w, controls, state)
    state.passed || throw(
        HybridPlasmaPIC.MixedHallProjectionError(
            "distributed input B state constraint gate",
            state,
        ),
    )
    owned, observed = _mixed_pencil_project_candidate!(nothing, rate, op, w)
    totals = _mixed_pencil_projection_sum(observed, owned, op, Val(3), Val(11)) do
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
    power, state_norm, correction_norm, defect = totals
    maxima = ntuple(i -> totals[4+i], Val(7))
    solve = _mixed_pencil_solve_report(maxima, defect, owned.source, op, controls)
    power_ok = HybridPlasmaPIC._mixed_work_gate(
        power,
        state_norm,
        correction_norm,
        controls.work_rtol,
        controls.work_atol,
    )
    report = (
        solve = solve,
        state = state,
        power_change = power,
        state_norm_squared = state_norm,
        actual_correction_norm_squared = correction_norm,
        work_passed = power_ok,
    )
    solve.equation.passed && solve.constraints.passed && power_ok || throw(
        HybridPlasmaPIC.MixedHallProjectionError(
            "distributed rate equation/constraint/power gate",
            report,
        ),
    )
    result = merge(report, (; correction = w.correction))
    _mixed_pencil_publish!(out, w.candidate, 3)
    return result
end
