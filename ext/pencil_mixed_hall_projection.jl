const _MIXED_PENCIL_PROJECTION = "Distributed mixed Hall projection"

# Complex fields on the pencils that lead from the transform output to full x lines.
# The last pencil of the route holds the three components of the mode solver.
struct _MixedPencilModes{W,T,K}
    route::W
    wavenumbers::K
    scratch::HybridPlasmaPIC._MixedModeScratch{T}
end

struct DistributedMixedHallProjectionWorkspace{O,R,T,M}
    op::O
    full_rhs::Vector{T}
    sums::Matrix{T}
    modes::M
    volume::R
    face::R
    divergence::R
    current::R
    masked::NTuple{3,R}
    adjoint::NTuple{3,R}
    correction::NTuple{3,R}
    candidate::NTuple{3,R}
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

_mixed_pencil_ranges(field) = Base.tail(
    PencilArrays.range_local(PencilArrays.pencil(field), PencilArrays.LogicalOrder()),
)

_mixed_pencil_wavenumbers(op::DistributedMixedShockOperators{D,T}, ranges) where {D,T} =
    map((modes, range) -> T[op.dx[1] * imag(k) for k in view(modes, range)], op.ik, ranges)

_mixed_pencil_travel!(out, field, ::Tuple{}) = PencilArrays.transpose!(out, field)
_mixed_pencil_travel!(out, field, through::Tuple) = _mixed_pencil_travel!(
    out,
    PencilArrays.transpose!(first(through), field),
    Base.tail(through),
)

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
        _mixed_pencil_storage(op)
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
    cells, modes = length(w.volume), w.modes
    length(w.full_rhs) == cells + 2 * (cells ÷ op.n[1]) &&
        size(w.sums, 1) == 8 &&
        all(a -> length(a) == op.n[1], HybridPlasmaPIC._mixed_mode_arrays(modes.scratch)) ||
        throw(DimensionMismatch("distributed mixed projection scratch shape changed"))
    ranges = _mixed_pencil_ranges(first(last(modes.route)))
    modes.wavenumbers == _mixed_pencil_wavenumbers(op, ranges) ||
        throw(ArgumentError("distributed mixed projection wavenumbers changed"))
    return (w.full_rhs, w.sums, _mixed_pencil_mode_arrays(modes)...)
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

# Multiply the rows by dx[1] and keep them as the source of the correction.
function _mixed_pencil_source!(op, w)
    _mixed_pencil_observe!(w.masked, op, w)
    magnitude = HybridPlasmaPIC._mpi_collective_stage(
        op.comm,
        _MIXED_PENCIL_PROJECTION,
        "materialize constraint rows",
    ) do
        cells = length(w.divergence)
        faces = cells ÷ op.n[1]
        for row in eachindex(w.full_rhs)
            w.full_rhs[row] = _mixed_pencil_constraint_value(row, op, w, cells, faces)
        end
        HybridPlasmaPIC._mixed_finite(w.full_rhs, "distributed mixed full constraints")
        maximum(abs, w.full_rhs)
    end
    return MPI.Allreduce(magnitude, MPI.MAX, op.comm)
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
    for c = 1:3
        _mixed_pencil_travel!(op.spectral, lines[c], reverse(through))
        ldiv!(op.physical, op.plan, op.spectral)
        SpectralOperators._store_fft_output!(parent(adjoint[c]), parent(op.physical), scale)
    end
    normal = parent(adjoint[1])
    for I in CartesianIndices(Base.tail(axes(normal))), ix in (1, op.n[1])
        normal[ix, I] = zero(T)
    end
    return adjoint
end

function _mixed_pencil_projection_equations(op, w, controls)
    zero_sum = ntuple(_ -> zero(Rational{BigInt}), 4)
    maxima = _pencil_exact_sum(
        op.comm,
        _MIXED_PENCIL_PROJECTION,
        "observed correction",
        "global constraint equation",
        zero_sum,
        (a, b) -> map(max, a, b),
    ) do
        exact = HybridPlasmaPIC._exact_rational
        residual, magnitude, full_residual, full_magnitude = zero_sum
        cells = length(w.divergence)
        faces = cells ÷ op.n[1]
        transverse = CartesianIndices(_mixed_pencil_ranges(op.physical))
        classes = HybridPlasmaPIC._mixed_constraint_layout(op.n).classes
        for row in eachindex(w.full_rhs)
            face = row > cells
            column = face ? mod1(row - cells, faces) : (row - 1) ÷ op.n[1] + 1
            value = _mixed_pencil_constraint_value(row, op, w, cells, faces)
            isfinite(value) || throw(
                ArgumentError("distributed mixed scaled full constraint image must be finite"),
            )
            source = exact(w.full_rhs[row])
            defect = abs(source - exact(value))
            full_residual = max(full_residual, defect)
            full_magnitude = max(full_magnitude, abs(source))
            if HybridPlasmaPIC._mixed_retain_constraint_row(
                mod1(row, op.n[1]),
                transverse[column],
                classes,
                face,
            )
                residual = max(residual, defect)
                magnitude = max(magnitude, abs(source))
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

function _mixed_pencil_project_candidate!(input, op, w, controls)
    fields, masked = map(parent, input), map(parent, w.masked)
    HybridPlasmaPIC._mixed_mask!(masked, fields, op)
    adjoint = _mixed_pencil_correction!(op, w, _mixed_pencil_source!(op, w))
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
    # Observe the stored correction with the same native derivatives as its source,
    # then the stored candidate on all physical divergence and current rows.
    _mixed_pencil_observe!(adjoint, op, w)
    equation, full_equation = _mixed_pencil_projection_equations(op, w, controls)
    source = MPI.Allreduce(
        max(_mixed_pencil_vector_max(w.masked), _mixed_pencil_vector_max(adjoint)),
        MPI.MAX,
        op.comm,
    )
    constraints =
        _mixed_pencil_direct_constraints(w.candidate, op, w, controls.rtol, controls.atol, source)
    return (equation = equation, full_equation = full_equation, constraints = constraints)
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
    solve.equation.passed && solve.constraints.passed && orthogonal && energy || throw(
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
) where {D,T}
    controls = _mixed_pencil_projection_controls(
        out,
        (rate, B),
        op,
        w,
        (rtol, atol, work_rtol, work_atol, state_rtol, state_atol),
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
