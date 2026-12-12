const _CAMClock = @NamedTuple{time::Float64, step::Int, finest_step::Int}
const _CAMWork = @NamedTuple{
    opening_energy::Float64,
    closing_energy::Float64,
    electric_energy::Float64,
    magnetic_energy::Float64,
    electric_gauss_change::Float64,
    magnetic_gauss_change::Float64,
    max_constitutive_residual::Float64,
    constitutive_iterations::Int,
}

struct _CAMFields
    electric::_CHF
    magnetic::_CHF
end

struct _CAMWorkVectors
    opening_d::_CHF
    d::_CHF
    dual::_CHF
    masked::_CHF
    rhs::_CHF
    residual::_CHF
    image::_CHF
    preconditioned::_CHF
    direction::_CHF
    charge::NTuple{2,_CHF}
    divergence::NTuple{2,_CHF}
end

mutable struct _CAMHierarchy
    const plan::_CAMPlan
    const work::_CAMWorkVectors
    fields::_CAMFields
    previous::_CAMFields
    candidate::_CAMFields
end

struct _CAMRetime
    refinements::Tuple
    clock::_CAMClock
    fast_dt::Float64
    substeps::Int
    represented_before::Float64
    represented_after::Float64
    transfer::_CH._AdaptiveMaxwellRemeshWork
end

struct _CAMRemesh
    entries::Vector{_CAMRetime}
    opening_electric::Vector{Float64}
    opening_magnetic::Vector{Float64}
end

mutable struct _ResidentCUDAAdaptiveMaxwell <: _CH.CUDAAdaptiveMaxwellStepper
    origin::NamedTuple
    const dt::Float64
    const max_substeps::Int
    const solve_rtol::Float64
    const max_iterations::Int
    active::_CAMHierarchy
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    const status::_CHStatus
    const busy::Threads.Atomic{Bool}
    clock::_CAMClock
    base_clock::_CAMClock
    initial_energy::_CAMQ
    evolution_work::_CAMQ
    mesh_work::_CAMQ
    energy::Float64
    latest::Union{Nothing,_CAMWork}
    remesh::Union{Nothing,_CAMRemesh}
end

_cam_zero_clock() = (time = 0.0, step = 0, finest_step = 0)
_cam_sizes(plan) = (length(plan.field.topology.edges), length(plan.field.topology.faces))
_cam_fields(ne, nb) = _CAMFields(_ch_float(ne), _ch_float(nb))
_cam_arrays(f::_CAMFields) = (f.electric, f.magnetic)

function _cam_workspace(plan)
    ne, nb = _cam_sizes(plan)
    return _CAMWorkVectors(
        _ch_float(ne),
        _ch_float(ne),
        _ch_float(nb),
        ntuple(_ -> _ch_float(ne), 6)...,
        _cyv_pair(length(plan.field.topology.vertices)),
        _cyv_pair(length(plan.field.topology.addresses)),
    )
end

function _cam_hierarchy(plan)
    ne, nb = _cam_sizes(plan)
    return _CAMHierarchy(plan, _cam_workspace(plan), ntuple(_ -> _cam_fields(ne, nb), 3)...)
end

function _cam_check_storage(st, active)
    plan, w = active.plan, active.work
    ne, nb = _cam_sizes(plan)
    owned = Any[]
    function admit(a, n)
        _ch_leaf(a, n, st.context, st.device)
        isempty(a) || push!(owned, a)
        return nothing
    end
    function matrix(a, n)
        length(a.col) == length(a.value) ||
            throw(ArgumentError("$_CAM_CONTEXT column and coefficient arrays differ"))
        admit(a.ptr, n + 1)
        admit(a.col, length(a.value))
        admit(a.value, length(a.col))
        return nothing
    end
    for f in (active.fields, active.previous, active.candidate)
        admit(f.electric, ne)
        admit(f.magnetic, nb)
    end
    for a in (
        w.opening_d,
        w.d,
        w.masked,
        w.rhs,
        w.residual,
        w.image,
        w.preconditioned,
        w.direction,
        plan.free_edges,
        plan.diagonal_inverse,
    )
        admit(a, ne)
    end
    foreach(a -> admit(a, nb), (w.dual, plan.free_faces))
    nq, nc = length(plan.field.topology.vertices), length(plan.field.topology.addresses)
    foreach(a -> admit(a, nq), (plan.free_vertices, w.charge...))
    foreach(a -> admit(a, nc), w.divergence)
    matrix(plan.electric, ne)
    matrix(plan.magnetic, nb)
    matrix(plan.curl, nb)
    matrix(plan.charge, nq)
    matrix(plan.divergence, nc)
    for band in plan.bands
        matrix(band.hodge, length(band.faces))
        matrix(band.adjoint, length(band.edges))
        admit(band.faces, length(band.faces))
        admit(band.edges, length(band.edges))
    end
    admit(st.status, 3)
    _ch_independent(owned)
    return nothing
end

function _cam_operation(f, st)
    Threads.atomic_cas!(st.busy, false, true) == false ||
        throw(ArgumentError("$_CAM_CONTEXT already has an active operation"))
    try
        _CH._amv_mode(Float64)
        _cam_check_storage(st, st.active)
        return _cyv_scope(f, st.context, st.stream)
    finally
        Threads.atomic_xchg!(st.busy, false)
    end
end

function _cam_check_clock(st)
    clock, base, plan = st.clock, st.base_clock, st.active.plan
    clock.step >= base.step && isequal(
        clock,
        _CH._amr_maxwell_segment_clock(base, plan.fast_dt, plan.substeps, clock.step - base.step),
    ) || throw(ArgumentError("$_CAM_CONTEXT clock is outside the completed dyadic schedule"))
    return nothing
end

function _cam_fields_valid!(st, plan, fields)
    _cam_launch!(
        st,
        _cam_validate_field!,
        length(fields.electric),
        fields.electric,
        plan.free_edges,
    )
    _cam_launch!(
        st,
        _cam_validate_field!,
        length(fields.magnetic),
        fields.magnetic,
        plan.free_faces,
    )
    return nothing
end

function _cam_precondition!(st, plan, w)
    return _cam_launch!(
        st,
        _cam_diagonal!,
        length(w.residual),
        w.preconditioned,
        w.residual,
        plan.diagonal_inverse,
    )
end

function _cam_scaled_residual!(st, plan, w, e, rhs)
    _cam_matvec!(st, w.image, plan.electric, e)
    _cam_launch!(st, _cam_residual!, length(e), w.residual, rhs, w.image, plan.free_edges)
    result = maximum(abs, w.residual)
    isfinite(result) || throw(ArgumentError("$_CAM_CONTEXT constitutive residual is nonfinite"))
    return result
end

function _cam_positive_dot(a, b)
    q = LinearAlgebra.dot(a, b)
    isfinite(q) && q > 0 ||
        throw(ArgumentError("$_CAM_CONTEXT constitutive solve lost a positive contraction"))
    return q
end

function _cam_pcg!(st, plan, w, e, scale)
    n = length(e)
    _cam_launch!(st, _cam_normalize!, n, w.rhs, w.masked, scale)
    fill!(e, 0.0)
    copyto!(w.residual, w.rhs)
    iteration = 0
    while iteration < st.max_iterations
        _cam_precondition!(st, plan, w)
        copyto!(w.direction, w.preconditioned)
        rho = _cam_positive_dot(w.residual, w.preconditioned)
        while iteration < st.max_iterations
            iteration += 1
            _cam_matvec!(st, w.image, plan.electric, w.direction)
            # Constrained directions are zero; they do not contribute to
            # the contraction or the free-block residual update.
            alpha = rho / _cam_positive_dot(w.direction, w.image)
            isfinite(alpha) && alpha > 0 ||
                throw(ArgumentError("$_CAM_CONTEXT invalid PCG step length"))
            _cam_launch!(
                st,
                _cam_pcg_update!,
                n,
                e,
                w.residual,
                w.direction,
                w.image,
                plan.free_edges,
                alpha,
            )
            if maximum(abs, w.residual) <= st.solve_rtol
                # Recompute the original rows. If recurrence drift triggered
                # a false stop, restart from the fresh residual.
                if _cam_scaled_residual!(st, plan, w, e, w.rhs) <= st.solve_rtol
                    _cam_launch!(st, _cam_diagonal!, n, e, e, scale)
                    return iteration
                end
                break
            end
            _cam_precondition!(st, plan, w)
            next_rho = _cam_positive_dot(w.residual, w.preconditioned)
            beta = next_rho / rho
            isfinite(beta) || throw(ArgumentError("$_CAM_CONTEXT invalid PCG direction factor"))
            _cam_launch!(st, _cam_pcg_direction!, n, w.direction, w.preconditioned, beta)
            rho = next_rho
        end
    end
    throw(ArgumentError("$_CAM_CONTEXT constitutive solve exceeded max_iterations"))
end

function _cam_inverse!(st, plan, w, e)
    n = length(e)
    _cam_launch!(st, _cam_mask!, n, w.masked, w.d, plan.free_edges)
    scale = maximum(abs, w.masked)
    isfinite(scale) || throw(ArgumentError("$_CAM_CONTEXT displacement is nonfinite"))
    if iszero(scale)
        fill!(e, 0.0)
        return 0, 0.0
    end
    iterations = if plan.diagonal
        _cam_launch!(st, _cam_diagonal!, n, e, w.masked, plan.diagonal_inverse)
        0
    else
        _cam_pcg!(st, plan, w, e, scale)
    end
    final_residual = _cam_scaled_residual!(st, plan, w, e, w.masked) / scale
    final_residual <= st.solve_rtol || throw(
        ArgumentError(
            "$_CAM_CONTEXT stored electric cochain failed the original constitutive rows",
        ),
    )
    return iterations, final_residual
end

function _cam_kick!(st, plan, w, b, action)
    band = plan.bands[action.band]
    _cam_launch!(
        st,
        _cam_band_dual!,
        length(band.faces),
        w.dual,
        _cam_arrays(band.hodge)...,
        b,
        band.faces,
    )
    return _cam_launch!(
        st,
        _cam_kick_kernel!,
        length(band.edges),
        w.d,
        _cam_arrays(band.adjoint)...,
        w.dual,
        band.edges,
        action.factor,
    )
end

function _cam_energies(st, plan, w, f, d)
    _cam_matvec!(st, w.dual, plan.magnetic, f.magnetic)
    e = LinearAlgebra.dot(f.electric, d) / 2
    b = LinearAlgebra.dot(f.magnetic, w.dual) * plan.magnetic_energy_factor
    h = e + b
    all(v -> isfinite(v) && v >= 0, (e, b, h)) ||
        throw(ArgumentError("$_CAM_CONTEXT represented field energy is invalid"))
    return (; electric_energy = e, magnetic_energy = b, energy = h)
end

function _cam_field_energy(st, active, f)
    plan, w = active.plan, active.work
    fill!(st.status, Int64(0))
    _cam_fields_valid!(st, plan, f)
    _cam_matvec!(st, w.opening_d, plan.electric, f.electric)
    energy = _cam_energies(st, plan, w, f, w.opening_d)
    _ch_status!(st.status, st.stream, "adaptive Maxwell field energy")
    return energy
end

function _cam_constraints!(st, plan, w, opening, closing)
    _cam_matvec!(st, w.charge[1], plan.charge, w.opening_d)
    _cam_matvec!(st, w.charge[2], plan.charge, w.d)
    _cam_matvec!(st, w.divergence[1], plan.divergence, opening.magnetic)
    _cam_matvec!(st, w.divergence[2], plan.divergence, closing.magnetic)
    _cam_launch!(
        st,
        _cam_constraint_diff!,
        length(w.charge[1]),
        w.charge[1],
        w.charge[2],
        w.charge[1],
        plan.free_vertices,
    )
    _cam_launch!(
        st,
        _cam_constraint_diff!,
        length(w.divergence[1]),
        w.divergence[1],
        w.divergence[2],
        w.divergence[1],
        nothing,
    )
    electric, magnetic = maximum(abs, w.charge[1]), maximum(abs, w.divergence[1])
    dscale = max(maximum(abs, w.d), maximum(abs, w.opening_d))
    bscale = max(maximum(abs, opening.magnetic), maximum(abs, closing.magnetic))
    stages = 64 * eps(Float64) * length(plan.actions)
    Q = _CH._exact_rational
    Q(electric) <= Q(stages + st.solve_rtol) * plan.charge_width * Q(dscale) &&
        Q(magnetic) <= Q(stages) * plan.divergence_width * Q(bscale) || throw(
        ArgumentError(
            "$_CAM_CONTEXT represented Gauss change exceeds its macro admission envelope",
        ),
    )
    return electric, magnetic
end

function _cam_propose!(st, active, old, next)
    plan, w = active.plan, active.work
    fill!(st.status, Int64(0))
    _cam_fields_valid!(st, plan, old)
    _cam_matvec!(st, w.opening_d, plan.electric, old.electric)
    copyto!(w.d, w.opening_d)
    copyto!(next.magnetic, old.magnetic)
    initial = _cam_energies(st, plan, w, old, w.opening_d)
    iterations, residual = 0, 0.0
    for action in plan.actions
        if action.band == 0
            count, defect = _cam_inverse!(st, plan, w, next.electric)
            iterations, residual = Base.checked_add(iterations, count), max(residual, defect)
            _cam_launch!(
                st,
                _cam_drift_kernel!,
                length(next.magnetic),
                next.magnetic,
                _cam_arrays(plan.curl)...,
                next.electric,
                plan.free_faces,
                action.factor,
            )
        else
            _cam_kick!(st, plan, w, next.magnetic, action)
        end
    end
    count, defect = _cam_inverse!(st, plan, w, next.electric)
    _cam_fields_valid!(st, plan, next)
    _cam_matvec!(st, w.d, plan.electric, next.electric)
    final = _cam_energies(st, plan, w, next, w.d)
    electric_gauss, magnetic_gauss = _cam_constraints!(st, plan, w, old, next)
    _ch_status!(st.status, st.stream, "adaptive Maxwell candidate macro")
    return (
        opening_energy = initial.energy,
        closing_energy = final.energy,
        electric_energy = final.electric_energy,
        magnetic_energy = final.magnetic_energy,
        electric_gauss_change = electric_gauss,
        magnetic_gauss_change = magnetic_gauss,
        max_constitutive_residual = max(residual, defect),
        constitutive_iterations = Base.checked_add(iterations, count),
    )
end

"""
    cuda_adaptive_maxwell_multirate(topology; dt, c=1, permittivity=nothing,
                                    permeability=nothing, max_substeps=1024,
                                    solve_rtol=1e-12, max_iterations=256)

Construct a resident Float64 D3 CUDA adaptive vacuum Maxwell solver on one
device. Use `init!` to seed oriented edge integrals and face fluxes or start
from the zero field. A fixed dyadic macro schedule composes local magnetic
kicks with global finest-interval Faraday drifts.
"""
function _CH.cuda_adaptive_maxwell_multirate(
    topology::_CH.AdaptiveYeeTopology{Float64};
    dt::Real,
    c = 1,
    permittivity = nothing,
    permeability = nothing,
    max_substeps = 1024,
    solve_rtol::Real = 1e-12,
    max_iterations = 256,
)
    Sys.WORD_SIZE == 64 || throw(ArgumentError("$_CAM_CONTEXT requires a 64-bit host"))
    field = _CH.AdaptiveMaxwellVacuum(topology; c, permittivity, permeability)
    limit = _CH._require_positive_intlike("adaptive Maxwell max_substeps", max_substeps)
    iterations = _CH._require_positive_intlike("adaptive Maxwell max_iterations", max_iterations)
    h = _ch_positive("adaptive Maxwell macro duration", _ch_duration(dt))
    tolerance = _ch_positive(
        "adaptive Maxwell constitutive tolerance",
        _cye_signed(solve_rtol, "solve_rtol"),
    )
    tolerance < 1 || throw(ArgumentError("$_CAM_CONTEXT solve_rtol must be less than one"))
    CUDA.functional() || throw(ArgumentError("$_CAM_CONTEXT requires a functional CUDA device"))
    ctx, dev, stream = CUDA.context(), CUDA.device(), CUDA.CuStream()
    return _cyv_scope(ctx, stream) do
        active = _cam_hierarchy(_cam_make_plan(field, h, limit))
        for f in (active.fields, active.previous)
            foreach(a -> fill!(a, 0.0), _cam_arrays(f))
        end
        clock, z = _cam_zero_clock(), zero(_CAMQ)
        st = _ResidentCUDAAdaptiveMaxwell(
            _CH._amr_maxwell_origin(field),
            h,
            limit,
            tolerance,
            iterations,
            active,
            ctx,
            dev,
            stream,
            _CHStatus(undef, 3),
            Threads.Atomic{Bool}(false),
            clock,
            clock,
            z,
            z,
            z,
            0.0,
            nothing,
            nothing,
        )
        _cam_check_storage(st, active)
        CUDA.synchronize(st.stream)
        return st
    end
end

function _cam_seed_vector!(st, out, input)
    if input isa _CHF
        _ch_leaf(input, length(out), st.context, st.device)
        _ch_alias(input, out) &&
            throw(ArgumentError("$_CAM_CONTEXT seed aliases candidate workspace"))
        copyto!(out, input)
    elseif input isa Vector{Float64}
        _ch_host_vector(input, Float64, length(out))
        copyto!(out, input)
    else
        throw(
            ArgumentError("$_CAM_CONTEXT seeds must be ordinary Float64 host or resident vectors"),
        )
    end
    return nothing
end

function _CH.init!(st::_ResidentCUDAAdaptiveMaxwell, e::AbstractVector, b::AbstractVector)
    return _cam_operation(st) do
        active = st.active
        origin = _CH._amr_maxwell_origin(active.plan.field)
        candidate = _cam_fields(_cam_sizes(active.plan)...)
        _cam_seed_vector!(st, candidate.electric, e)
        _cam_seed_vector!(st, candidate.magnetic, b)
        energy = _cam_field_energy(st, active, candidate).energy
        previous = _cam_fields(_cam_sizes(active.plan)...)
        foreach(copyto!, _cam_arrays(previous), _cam_arrays(candidate))
        CUDA.synchronize(st.stream)
        active.candidate, active.fields, active.previous = active.fields, candidate, previous
        st.clock = st.base_clock = _cam_zero_clock()
        st.initial_energy = _CH._exact_rational(energy)
        st.evolution_work = st.mesh_work = zero(_CAMQ)
        st.energy, st.latest = energy, nothing
        st.origin, st.remesh = origin, nothing
        return st
    end
end

function _CH.step_maxwell!(st::_ResidentCUDAAdaptiveMaxwell, dt::Real = st.dt)
    return _cam_operation(st) do
        _cam_check_clock(st)
        h = _ch_duration(dt, st.dt)
        iszero(h) && return st
        active = st.active
        next =
            _CH._amr_maxwell_segment_clock(st.clock, active.plan.fast_dt, active.plan.substeps, 1)
        work = _cam_propose!(st, active, active.fields, active.candidate)
        isequal(work.opening_energy, st.energy) || throw(
            ArgumentError("$_CAM_CONTEXT opening field energy differs from the accepted ledger"),
        )
        Q = _CH._exact_rational
        evolution = st.evolution_work + Q(work.closing_energy) - Q(work.opening_energy)
        active.fields, active.previous, active.candidate =
            active.candidate, active.fields, active.previous
        st.clock, st.energy, st.latest, st.evolution_work =
            next, work.closing_energy, work, evolution
        return st
    end
end

_CH.step!(st::_ResidentCUDAAdaptiveMaxwell; dt::Real = st.dt) = _CH.step_maxwell!(st, dt)
_CH.step!(st::_ResidentCUDAAdaptiveMaxwell, dt::Real) = _CH.step_maxwell!(st, dt)
_CH.maxwell_cfl(st::_ResidentCUDAAdaptiveMaxwell) = st.active.plan.field._cfl
_CH.cuda_adaptive_maxwell_multirate(topology::_CH.AdaptiveYeeTopology; kwargs...) =
    throw(ArgumentError("$_CAM_CONTEXT requires a Float64 adaptive Yee topology"))

function _cam_origin_mesh(origin)
    return _CH.CartesianAMRHierarchy(
        origin.nbase,
        origin.lengths,
        origin.refinements;
        periodic = origin.periodic_axes,
    )
end

function _cam_upload_fields!(st, f, electric, magnetic)
    _cam_seed_vector!(st, f.electric, electric)
    _cam_seed_vector!(st, f.magnetic, magnetic)
    return nothing
end

_cam_download(f) = (electric = Array(f.electric), magnetic = Array(f.magnetic))

function _cam_mesh_transition(st, source, old_mesh, mesh, opening)
    origin = st.origin
    # The host field holds geometry and exact material rows. Its CPU
    # cochains are scratch used only at explicit remesh boundaries.
    copyto!(source.electric, opening.electric)
    copyto!(source.magnetic, opening.magnetic)
    return _CH._amr_maxwell_regrid_candidate(
        source,
        origin,
        _cam_origin_mesh(origin),
        old_mesh,
        mesh,
        st.dt,
        st.max_substeps,
    )
end

function _cam_check_regrid_domain(origin, mesh)
    mesh.nbase == origin.nbase &&
        isequal(mesh.L, origin.lengths) &&
        mesh.periodic_axes == origin.periodic_axes &&
        !any(mesh.neumann_axes) ||
        throw(ArgumentError("$_CAM_CONTEXT remesh must preserve the base domain and boundaries"))
    _CH._camr_validate(mesh)
    return nothing
end

function _CH.regrid!(st::_ResidentCUDAAdaptiveMaxwell, mesh::_CH.CartesianAMRHierarchy{3,Float64})
    return _cam_operation(st) do
        _cam_check_clock(st)
        _cam_check_regrid_domain(st.origin, mesh)
        active, history = st.active, st.remesh
        source = active.plan.field
        isequal(mesh.addresses, source.topology.addresses) && return st
        opening = _cam_download(active.fields)
        old_mesh = _CH._ayt_topology_mesh(source.topology)
        old_energy = _cam_field_energy(st, active, active.fields).energy
        isequal(old_energy, st.energy) ||
            throw(ArgumentError("$_CAM_CONTEXT remesh opening energy differs from the ledger"))
        transferred = _cam_mesh_transition(st, source, old_mesh, mesh, opening)
        plan = _cam_make_plan(transferred.field, st.dt, st.max_substeps)
        _CH._amr_maxwell_segment_clock(st.clock, plan.fast_dt, plan.substeps, 1)
        destination = _cam_hierarchy(plan)
        _cam_check_storage(st, destination)
        _cam_upload_fields!(
            st,
            destination.fields,
            transferred.field.electric,
            transferred.field.magnetic,
        )
        foreach(copyto!, _cam_arrays(destination.previous), _cam_arrays(destination.fields))
        new_energy = _cam_field_energy(st, destination, destination.fields).energy
        entry = _CAMRetime(
            mesh.refinements,
            st.clock,
            plan.fast_dt,
            plan.substeps,
            old_energy,
            new_energy,
            transferred.work,
        )
        entries = history === nothing ? [entry] : [history.entries; entry]
        remesh = _CAMRemesh(entries, opening.electric, opening.magnetic)
        Q = _CH._exact_rational
        mesh_work = st.mesh_work + Q(new_energy) - Q(old_energy)
        CUDA.synchronize(st.stream)
        st.active, st.remesh, st.base_clock = destination, remesh, st.clock
        st.mesh_work, st.energy, st.latest = mesh_work, new_energy, nothing
        return st
    end
end

function _CH.adaptive_maxwell_diagnostics(st::_ResidentCUDAAdaptiveMaxwell; cochains::Bool = false)
    return _cam_operation(st) do
        _cam_check_clock(st)
        active, history = st.active, st.remesh
        plan, w = active.plan, active.work
        energy = _cam_field_energy(st, active, active.fields)
        isequal(energy.energy, st.energy) ||
            throw(ArgumentError("$_CAM_CONTEXT diagnostic energy differs from the ledger"))
        intervals = map(plan.depth) do (level, substeps)
            (; level, substeps, dt = st.dt / substeps)
        end
        report = merge(
            st.clock,
            energy,
            (;
                level_intervals = intervals,
                initial_energy = st.initial_energy,
                evolution_work = st.evolution_work,
                mesh_work = st.mesh_work,
                regrid_count = history === nothing ? 0 : length(history.entries),
                last_regrid = history === nothing ? nothing : deepcopy(last(history.entries)),
                last_work = st.latest,
            ),
        )
        cochains || return report
        _cam_matvec!(st, w.charge[1], plan.charge, w.opening_d)
        _cam_matvec!(st, w.divergence[1], plan.divergence, active.fields.magnetic)
        _ch_status!(st.status, st.stream, "adaptive Maxwell diagnostics")
        q, divb = Array(w.charge[1]), Array(w.divergence[1])
        free = plan.field._hodge.free_vertices
        fields = _cam_download(active.fields)
        Q = _CH._exact_rational
        electric_periods, magnetic_periods =
            _CH._amv_periods(plan.field, map(Q, Array(w.opening_d)), map(Q, fields.magnetic))
        return merge(
            report,
            fields,
            (;
                electric_nodes = findall(free),
                electric_gauss = q[free],
                wall_nodes = findall(!, free),
                wall_charge = q[.!free],
                magnetic_gauss = divb,
                electric_closed_pairings = electric_periods,
                magnetic_seam_fluxes = magnetic_periods,
            ),
        )
    end
end
