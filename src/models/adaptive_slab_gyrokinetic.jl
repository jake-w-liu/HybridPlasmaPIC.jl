include("adaptive_slab_gyrokinetic_field.jl")

const _AGKWork = @NamedTuple{
    opening_energy::_AGKQ,
    closing_energy::_AGKQ,
    delta_kinetic::_AGKQ,
    delta_field::_AGKQ,
    stage_parallel_work::_AGKQ,
    midpoint_source_work::_AGKQ,
    kinetic_defect::_AGKQ,
    trajectory_defect::_AGKQ,
    field_residual_work::_AGKQ,
    total_defect::_AGKQ,
    field_iterations::NTuple{5,Int},
}

const _AGKTransfer = @NamedTuple{
    opening_field_energy::_AGKQ,
    interpolated_field_energy::_AGKQ,
    closing_field_energy::_AGKQ,
    interpolation_work::_AGKQ,
    resolve_work::_AGKQ,
    mesh_work::_AGKQ,
}

const _AGKSelection = @NamedTuple{
    refine_threshold::_AGKQ,
    coarsen_threshold::_AGKQ,
    max_level::Int,
    buffer::Int,
    max_leaves::Int,
    refine_tags::Int,
    coarsened::Int,
    balance_refined::Int,
}

struct _AGKRemeshEntry{T}
    refinements::Tuple
    time::T
    step::Int
    work::_AGKTransfer
    selection::Union{Nothing,_AGKSelection}
end

struct _AGKRemesh{T}
    entries::Vector{_AGKRemeshEntry{T}}
    opening::Vector{_SlabGyroStage{T}}
end

_agk_field_arrays(f) =
    (f.phi, f.raw, f.source, f.residual, f.leaf_charge, f.leaf_absolute_charge, f.leaf_samples)

# Field queries and mesh selection use derived arrays that are absent from
# the scalar energy ledger. Keep a copy of the accepted vectors only. Reuse
# their storage until a mesh change or restore replaces the hierarchy.
function _agk_accept_field(field, previous = nothing)
    arrays = _agk_field_arrays(field)
    if previous === nothing
        stored = map(copy, arrays)
    else
        stored = _agk_field_arrays(previous)
        map(length, stored) == map(length, arrays) ||
            throw(ArgumentError("adaptive gyrokinetic accepted field layout changed"))
        foreach(copyto!, stored, arrays)
    end
    return _AGKField(stored..., field.report, field.energy)
end

"""
    AdaptiveSlabGyrokineticPIC(mesh, populations; B0, permittivity, dt,
                              nring=16, rtol=sqrt(eps(T)), atol=0, maxiter=0)

Collisionless full-f electrostatic kinetic gyrocentres on a three-dimensional
periodic Cartesian AMR hierarchy. A uniform guide admits physical finite Larmor
rings whose charge and force use the same constrained Q1 potential basis.
The signed population inventory must be exactly neutral. The fixed-step RK4
owner solves the instantaneous electrostatic field at each stage and endpoint.
Use `regrid!` or `adapt!` at a completed particle/field boundary.
"""
mutable struct AdaptiveSlabGyrokineticPIC{T,C} <: AbstractIntegrator
    const configuration::C
    const owners::Vector{GyrocentreSet{T}}
    const fixed::Vector{_AGKSpecies{T}}
    const bindings::Vector{Tuple}
    const quadrature::Vector{NTuple{2,_AGKQ}}
    const trial::Vector{_SlabGyroStage{T}}
    const rates::NTuple{4,Vector{_SlabGyroStage{T}}}
    const busy::Threads.Atomic{Bool}
    origin::Tuple
    plan::_AGKPlan{T}
    phase::Vector{_SlabGyroStage{T}}
    previous::Vector{_SlabGyroStage{T}}
    candidate::Vector{_SlabGyroStage{T}}
    field::_AGKField{T}
    _accepted_field::_AGKField{T}
    kinetic::_AGKKinetic
    time::T
    step::Int
    initial_energy::_AGKQ
    evolution_work::_AGKQ
    mesh_work::_AGKQ
    latest::Union{Nothing,_AGKWork}
    remesh::Union{Nothing,_AGKRemesh{T}}

    function AdaptiveSlabGyrokineticPIC(
        configuration::C,
        owners::Vector{GyrocentreSet{T}},
        fixed::Vector{_AGKSpecies{T}},
        bindings::Vector{Tuple},
        quadrature::Vector{NTuple{2,_AGKQ}},
        trial::Vector{_SlabGyroStage{T}},
        rates::NTuple{4,Vector{_SlabGyroStage{T}}},
        busy::Threads.Atomic{Bool},
        origin::Tuple,
        plan::_AGKPlan{T},
        phase::Vector{_SlabGyroStage{T}},
        previous::Vector{_SlabGyroStage{T}},
        candidate::Vector{_SlabGyroStage{T}},
        field::_AGKField{T},
        kinetic::_AGKKinetic,
        time::T,
        step::Int,
        initial_energy::_AGKQ,
        evolution_work::_AGKQ,
        mesh_work::_AGKQ,
        latest::Union{Nothing,_AGKWork},
        remesh::Union{Nothing,_AGKRemesh{T}},
    ) where {T,C}
        return new{T,C}(
            configuration,
            owners,
            fixed,
            bindings,
            quadrature,
            trial,
            rates,
            busy,
            origin,
            plan,
            phase,
            previous,
            candidate,
            field,
            _agk_accept_field(field),
            kinetic,
            time,
            step,
            initial_energy,
            evolution_work,
            mesh_work,
            latest,
            remesh,
        )
    end
end

function _agk_mesh(mesh, nbase, lengths)
    mesh.nbase == nbase &&
        isequal(mesh.L, lengths) &&
        all(mesh.periodic_axes) &&
        !any(mesh.neumann_axes) || throw(
        ArgumentError("adaptive gyrokinetics requires the same fully periodic Cartesian domain"),
    )
    _camr_validate(mesh)
    return mesh
end

function _agk_populations(populations, ::Type{T}) where {T}
    Base.require_one_based_indexing(populations)
    !isempty(populations) && all(p -> p isa GyrocentreSet{T}, populations) || throw(
        ArgumentError(
            "adaptive gyrokinetics requires ordered gyrocentre populations of the mesh precision",
        ),
    )
    foreach(_sg_population, populations)
    return GyrocentreSet{T}[p for p in populations]
end

_agk_stage(::Type{T}, counts) where {T} = [_SlabGyroStage(T, n) for n in counts]
_agk_same_phase(a, b) =
    length(a) == length(b) &&
    all(pair -> isequal(pair[1].X, pair[2].X) && isequal(pair[1].vpar, pair[2].vpar), zip(a, b))

function _agk_copy_phase(::Type{T}, phase) where {T}
    return _SlabGyroStage{T}[_SlabGyroStage(map(copy, p.X), copy(p.vpar)) for p in phase]
end

function _agk_independent(arrays)
    for i in eachindex(arrays), j = 1:(i-1)
        _particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("adaptive gyrokinetic storage arrays overlap"))
    end
    return nothing
end

function _agk_bind(st, populations)
    _boris_accuracy_mode() || throw(
        ArgumentError("adaptive gyrokinetics requires nearest rounding and gradual underflow"),
    )
    axes(populations) == axes(st.owners) == axes(st.fixed) == axes(st.bindings) &&
        length(populations) == length(st.configuration.counts) ||
        throw(ArgumentError("adaptive gyrokinetic population order or count differs"))
    arrays = Any[_agk_field_arrays(st.field)..., _agk_field_arrays(st._accepted_field)...]
    for (i, p) in enumerate(populations)
        p === st.owners[i] ||
            throw(ArgumentError("adaptive gyrokinetic population identity differs"))
        _sg_population(p)
        fixed = st.fixed[i]
        nparticles(p) == st.configuration.counts[i] &&
            all(x -> x[1] === x[2], zip(_sg_arrays(p), st.bindings[i])) &&
            isequal((p.q, p.m), (fixed.charge, fixed.mass)) &&
            isequal(p.mu, fixed.mu) &&
            isequal(p.weight, fixed.weight) &&
            isequal(p.id, fixed.id) &&
            isequal(p.tag, fixed.tag) ||
            throw(ArgumentError("adaptive gyrokinetic fixed marker data or array binding changed"))
        append!(arrays, _sg_arrays(p))
        append!(arrays, (fixed.mu, fixed.weight, fixed.id, fixed.tag))
    end
    # Save and restore both replay into the candidate. No RK stage can
    # reuse any accepted phase, including the last remesh opening.
    stages = (st.phase, st.previous, st.candidate, st.trial, st.rates...)
    for stage in stages
        length(stage) == length(populations) && all(
            k -> all(a -> length(a) == st.configuration.counts[k], _sg_arrays(stage[k])),
            eachindex(stage),
        ) || throw(ArgumentError("adaptive gyrokinetic stage has a different marker layout"))
        for row in stage
            append!(arrays, _sg_arrays(row))
        end
    end
    if st.remesh !== nothing
        for row in st.remesh.opening
            append!(arrays, _sg_arrays(row))
        end
    end
    _particle_arrays_overlap(arrays) &&
        throw(ArgumentError("adaptive gyrokinetic storage arrays overlap"))
    return nothing
end

function _agk_evolution_history(step, latest, evolution_work)
    if iszero(step)
        iszero(evolution_work) ||
            throw(ArgumentError("adaptive gyrokinetic initial state cannot carry evolution work"))
    elseif step == 1 && latest !== nothing
        # All regrids up to this opening belong to the mesh ledger.
        evolution_work == latest.total_defect ||
            throw(ArgumentError("adaptive gyrokinetic first step differs from its evolution work"))
    end
    return nothing
end

function _agk_ready(st, populations)
    _agk_bind(st, populations)
    _agk_same_phase(st.phase, populations) ||
        throw(ArgumentError("adaptive gyrokinetic marker motion changed without init!"))
    field, accepted = st.field, st._accepted_field
    isequal(_agk_field_arrays(field), _agk_field_arrays(accepted)) &&
        isequal(field.report, accepted.report) &&
        isequal(field.energy, accepted.energy) || throw(
        ArgumentError("adaptive gyrokinetic opening receipt does not match the accepted field"),
    )
    st.step >= 0 && isequal(st.time, _fixed_step_replayed_time(st.configuration.dt, st.step)) ||
        throw(ArgumentError("adaptive gyrokinetic clock is outside the completed macro phase"))
    _agk_energy(st.field, st.kinetic) == st.initial_energy + st.evolution_work + st.mesh_work ||
        throw(ArgumentError("adaptive gyrokinetic field and kinetic energy ledger differs"))
    segment = if st.remesh === nothing
        iszero(st.mesh_work) ||
            throw(ArgumentError("adaptive gyrokinetic model lacks its remesh history"))
        0
    else
        isempty(st.remesh.entries) &&
            throw(ArgumentError("adaptive gyrokinetic remesh history is empty"))
        last(st.remesh.entries).step
    end
    0 <= segment <= st.step && (st.latest === nothing) == (st.step == segment) ||
        throw(ArgumentError("adaptive gyrokinetic latest work differs from its mesh segment"))
    _agk_evolution_history(st.step, st.latest, st.evolution_work)
    return nothing
end

function _agk_operation(f, st)
    Threads.atomic_cas!(st.busy, false, true) == false ||
        throw(ArgumentError("adaptive gyrokinetics already has an active operation"))
    try
        return f()
    finally
        Threads.atomic_xchg!(st.busy, false)
    end
end

function _agk_field_record(f)
    names = fieldnames(typeof(f.report))
    report = NamedTuple{names}(map(name -> getproperty(f.report, name), names))
    return (; phi = f.phi, source = f.source, report, energy = f.energy)
end

function _agk_step_work(mesh, opening, closing, k0, k1, powers, dt, field_iterations)
    h = _exact_rational(dt)
    stage_parallel_work = h * (powers[1] + 2 * powers[2] + 2 * powers[3] + powers[4]) / 6
    midpoint = [(opening.raw[v] + closing.raw[v]) / 2 for v in mesh.masters]
    midpoint_source_work = _agk_dot(midpoint, closing.source - opening.source)
    field_residual_work = _agk_dot(midpoint, closing.residual - opening.residual)
    delta_field = closing.energy.field - opening.energy.field
    delta_kinetic = _agk_kinetic_total(k1) - _agk_kinetic_total(k0)
    kinetic_defect = delta_kinetic - stage_parallel_work
    trajectory_defect = stage_parallel_work + midpoint_source_work
    total_defect = delta_kinetic + delta_field
    delta_field == midpoint_source_work + field_residual_work &&
        total_defect == kinetic_defect + trajectory_defect + field_residual_work &&
        k0.perpendicular == k1.perpendicular ||
        throw(ArgumentError("adaptive gyrokinetic work identities do not close"))
    return (;
        opening_energy = _agk_energy(opening, k0),
        closing_energy = _agk_energy(closing, k1),
        delta_kinetic,
        delta_field,
        stage_parallel_work,
        midpoint_source_work,
        kinetic_defect,
        trajectory_defect,
        field_residual_work,
        total_defect,
        field_iterations,
    )
end

function _agk_middle_stage!(rates, st, plan, phase)
    cfg = st.configuration
    deposited = _agk_source(st, plan, phase; retain_samples = true)
    phi, report = _acq_solve(plan.operator, deposited.source, cfg.rtol, cfg.atol, cfg.maxiter)
    raw = _acq_raw_potential(plan.operator, phi)
    power = _agk_rhs!(rates, st, plan, phase, raw, deposited.sample_sets)
    return power, report.iterations
end

function _agk_propose!(st, plan, opening, result; accepted = nothing)
    dt, trial, rates = st.configuration.dt, st.trial, st.rates
    f0, samples = _agk_field(st, plan, opening; retain_samples = true)
    k0 = _agk_kinetic(st, opening)
    if accepted !== nothing
        isequal(_agk_field_record(f0), _agk_field_record(accepted)) && isequal(k0, st.kinetic) ||
            throw(
                ArgumentError(
                    "adaptive gyrokinetic opening receipt does not match the bound phase",
                ),
            )
    end
    p1 = _agk_rhs!(rates[1], st, plan, opening, f0.raw, samples)
    half = _RK4Affine(dt, 2)
    _sg_affine!(trial, opening, (rates[1],), half)
    p2, i2 = _agk_middle_stage!(rates[2], st, plan, trial)
    _sg_affine!(trial, opening, (rates[2],), half)
    p3, i3 = _agk_middle_stage!(rates[3], st, plan, trial)
    _sg_affine!(trial, opening, (rates[3],), _RK4Affine(dt, 1))
    p4, i4 = _agk_middle_stage!(rates[4], st, plan, trial)
    _sg_affine!(result, opening, rates, _RK4Affine(dt, 6))
    _sg_wrap!(result, plan.mesh)
    f1, _ = _agk_field(st, plan, result)
    k1 = _agk_kinetic(st, result)
    iterations = (f0.report.iterations, i2, i3, i4, f1.report.iterations)
    work = _agk_step_work(plan.mesh, f0, f1, k0, k1, (p1, p2, p3, p4), dt, iterations)
    return f1, k1, work
end

function AdaptiveSlabGyrokineticPIC(
    input::CartesianAMRHierarchy{3,T},
    populations::AbstractVector;
    B0::Real,
    permittivity::Real,
    dt::Real,
    nring = 16,
    rtol::Real = sqrt(eps(T)),
    atol::Real = zero(T),
    maxiter::Integer = 0,
) where {T}
    _boris_accuracy_mode() || throw(
        ArgumentError("adaptive gyrokinetics requires nearest rounding and gradual underflow"),
    )
    mesh = deepcopy(_agk_mesh(input, input.nbase, input.L))
    owners = _agk_populations(populations, T)
    _agk_independent([a for p in owners for a in _sg_arrays(p)])
    B = _require_finite_positive_real("adaptive gyrokinetic B0", B0, T)
    epsilon = _require_finite_positive_real("adaptive gyrokinetic permittivity", permittivity, T)
    h = _require_finite_positive_real("adaptive gyrokinetic dt", dt, T)
    rt = _require_finite_nonnegative_real("adaptive gyrokinetic rtol", rtol, T)
    at = _require_finite_nonnegative_real("adaptive gyrokinetic atol", atol, T)
    0 <= rt < 1 && (rt > 0 || at > 0) || throw(
        ArgumentError("adaptive gyrokinetics requires rtol < 1 and a positive field tolerance"),
    )
    0 <= maxiter <= typemax(Int) ||
        throw(ArgumentError("adaptive gyrokinetic maxiter must be a nonnegative Int-sized count"))
    n = _require_positive_intlike("adaptive gyrokinetic nring", nring)
    n >= 3 && Float64(n) == n || throw(
        ArgumentError("adaptive gyrokinetic ring count needs at least three represented phases"),
    )
    fixed = [_agk_static(p, B) for p in owners]
    charge = sum(p -> sum(p.weighted_charge), fixed)
    absolute_charge = sum(p -> sum(abs, p.weighted_charge), fixed)
    mass = sum(p -> sum(p.weighted_mass), fixed)
    iszero(charge) && mass > 0 && absolute_charge > 0 || throw(
        ArgumentError(
            "adaptive gyrokinetics requires exactly neutral signed populations of positive total mass",
        ),
    )
    Q = _exact_rational
    volume = prod(Q, mesh.L)
    inventory = (; charge, absolute_charge, mass)
    counts = Tuple(nparticles(p) for p in owners)
    cfg = (;
        nbase = mesh.nbase,
        L = mesh.L,
        dt = h,
        B0 = B,
        nring = n,
        rtol = rt,
        atol = at,
        maxiter = Int(maxiter),
        inventory,
        volume,
        counts,
        permittivity = Q(epsilon),
        chi = mass / (volume * Q(B)^2),
        policy = :periodic_uniform_guide_q1_kinetic_rk4,
    )
    plan = _agk_plan(mesh, cfg)
    quadrature = _agk_quadrature(T, n)
    phase = _agk_copy_phase(T, owners)
    _sg_wrap!(phase, mesh)
    seed_context = (; configuration = cfg, fixed, quadrature)
    field, _ = _agk_field(seed_context, plan, phase)
    kinetic = _agk_kinetic(seed_context, phase)
    st = AdaptiveSlabGyrokineticPIC(
        cfg,
        owners,
        fixed,
        Tuple[_sg_arrays(p) for p in owners],
        quadrature,
        _agk_stage(T, counts),
        ntuple(_ -> _agk_stage(T, counts), 4),
        Threads.Atomic{Bool}(false),
        mesh.refinements,
        plan,
        phase,
        _agk_copy_phase(T, phase),
        _agk_stage(T, counts),
        field,
        kinetic,
        zero(T),
        0,
        _agk_energy(field, kinetic),
        zero(_AGKQ),
        zero(_AGKQ),
        nothing,
        nothing,
    )
    _sg_copy!(st.owners, phase)
    return st
end

function init!(st::AdaptiveSlabGyrokineticPIC{T}, populations::AbstractVector = st.owners) where {T}
    return _agk_operation(st) do
        _agk_bind(st, populations)
        phase = st.candidate
        _sg_copy!(phase, populations)
        _sg_wrap!(phase, st.plan.mesh)
        field, _ = _agk_field(st, st.plan, phase)
        kinetic = _agk_kinetic(st, phase)
        previous = _agk_copy_phase(T, phase)
        initial_energy = _agk_energy(field, kinetic)
        accepted = _agk_accept_field(field, st._accepted_field)
        _sg_copy!(st.owners, phase)
        st.phase, st.previous, st.candidate = phase, previous, st.phase
        st.field, st._accepted_field, st.kinetic = field, accepted, kinetic
        st.time, st.step, st.initial_energy = zero(T), 0, initial_energy
        st.evolution_work = st.mesh_work = zero(_AGKQ)
        st.origin, st.latest, st.remesh = st.plan.mesh.refinements, nothing, nothing
        return st
    end
end

function step!(
    st::AdaptiveSlabGyrokineticPIC{T},
    populations::AbstractVector,
    dt::Real = st.configuration.dt,
) where {T}
    return _agk_operation(st) do
        _agk_ready(st, populations)
        h = _require_finite_nonnegative_real("adaptive gyrokinetic dt", dt, T)
        _stored_nonnegative(dt) && (_particle_stored_zero(dt) || !_particle_stored_zero(h)) ||
            throw(
                ArgumentError("adaptive gyrokinetic dt must remain nonnegative and representable"),
            )
        iszero(h) && return st
        isequal(h, st.configuration.dt) ||
            throw(ArgumentError("adaptive gyrokinetics requires its configured fixed interval"))
        time, step = _validated_step_clock(st.time, st.step, h)
        field, kinetic, work =
            _agk_propose!(st, st.plan, st.phase, st.candidate; accepted = st.field)
        evolution_work = st.evolution_work + work.total_defect
        accepted = _agk_accept_field(field, st._accepted_field)
        _sg_copy!(st.owners, st.candidate)
        st.phase, st.previous, st.candidate = st.candidate, st.phase, st.previous
        st.field, st._accepted_field, st.kinetic, st.latest = field, accepted, kinetic, work
        st.time, st.step, st.evolution_work = time, step, evolution_work
        return st
    end
end

step!(st::AdaptiveSlabGyrokineticPIC, dt::Real) = step!(st, st.owners, dt)
step!(st::AdaptiveSlabGyrokineticPIC; dt::Real = st.configuration.dt) = step!(st, st.owners, dt)

"""Evaluate the accepted Q1 electric field in its canonical periodic owning leaf."""
function composite_electric_field(st::AdaptiveSlabGyrokineticPIC{T}, x::NTuple{3,T}) where {T}
    return _agk_operation(st) do
        _agk_ready(st, st.owners)
        all(isfinite, x) ||
            throw(ArgumentError("adaptive gyrokinetic field query requires finite coordinates"))
        plan = st.plan
        point = map(mod, map(_exact_rational, x), plan.lengths)
        return _acq_field(plan.mesh, st.field.raw, _camr_locate(plan.mesh, point), point)
    end
end

function slab_gyrokinetic_diagnostics(st::AdaptiveSlabGyrokineticPIC, populations = st.owners)
    return _agk_operation(st) do
        _agk_ready(st, populations)
        mesh, field, remesh = st.plan.mesh, st.field, st.remesh
        return (;
            time = st.time,
            step = st.step,
            mesh = deepcopy(mesh),
            phi = copy(field.phi),
            nodal_charge = copy(field.source),
            gauss_residual = copy(field.residual),
            solve_report = field.report,
            leaf_charge = copy(field.leaf_charge),
            leaf_absolute_charge = copy(field.leaf_absolute_charge),
            leaf_ring_samples = copy(field.leaf_samples),
            inventory = st.configuration.inventory,
            kinetic = st.kinetic,
            field_energy = field.energy,
            energy = _agk_energy(field, st.kinetic),
            initial_energy = st.initial_energy,
            evolution_work = st.evolution_work,
            mesh_work = st.mesh_work,
            last_work = st.latest,
            regrid_count = remesh === nothing ? 0 : length(remesh.entries),
            last_regrid = remesh === nothing ? nothing : deepcopy(last(remesh.entries)),
        )
    end
end

include("adaptive_slab_gyrokinetic_regrid.jl")
