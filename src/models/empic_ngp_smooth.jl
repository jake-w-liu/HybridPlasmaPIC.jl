# Fixed-chart trial operators for the planar NGP policy. The controller's
# field map, embedded norm and work calculation own both shape families.
struct _EMPIC1DNGPChart{T<:Union{Float32,Float64},P<:NamedTuple}
    plan::_EMPIC1DNGPLocalization{T,P}
    charge::Vector{T}

    function _EMPIC1DNGPChart(
        plan::_EMPIC1DNGPLocalization{T,P},
        charge::Vector{T},
    ) where {T<:Union{Float32,Float64},P<:NamedTuple}
        return new{T,P}(plan, charge)
    end
end

function _empic1d_ngp_stage(stage, ::_EMPIC1DNGPChart{T}) where {T}
    stage isa EMPIC1D{T} ||
        throw(ArgumentError("one-sided NGP chart requires a matching planar field stage"))
    return stage::EMPIC1D{T}
end

function _empic1d_ngp_trial_context(stage, chart::_EMPIC1DNGPChart, mobile, h, radiation)
    stage = _empic1d_ngp_stage(stage, chart)
    stage.shape isa NGP &&
        !stage.relativistic &&
        radiation === nothing &&
        isequal(h, chart.plan.duration) &&
        mobile == chart.plan.phase.mobile &&
        length(chart.charge) == length(stage.rho_n) &&
        isequal(chart.plan.phase.geometry, (n = stage.g.n, L = stage.g.L, dx = stage.g.dx)) ||
        throw(ArgumentError("one-sided NGP trial differs from its localized chart"))
    return nothing
end

_ec_trial_source!(rho, stage, species, target, meter, ::Nothing) =
    _ec_source!(rho, stage, species, target, meter)
function _ec_trial_source!(rho, stage, species, target, meter, chart::_EMPIC1DNGPChart)
    _empic1d_ngp_stage(stage, chart)
    return copyto!(rho, chart.charge)
end

_ec_trial_current!(stage, species, mobile, meter, ::Nothing) =
    _ec_current!(stage, species, mobile, meter)

function _ec_trial_current!(stage, species, mobile, meter, chart::_EMPIC1DNGPChart{T}) where {T}
    stage = _empic1d_ngp_stage(stage, chart)
    Q = _exact_rational
    _ec_charge!(meter, :deposits, Base.checked_mul(2, _ec_count_particles(species, mobile)))
    owners = chart.plan.phase.owners_before
    transverse = fill(zero(_EMPIC1DNGPQ), only(stage.g.n))
    longitudinal = zero(_EMPIC1DNGPQ)
    for (s, ps) in enumerate(species)
        mobile[s] || continue
        nodes = owners[s]
        q = Q(ps.q)
        for p in eachindex(nodes)
            charge = q * Q(ps.weight[p])
            transverse[nodes[p]] += charge * Q(ps.v[2][p])
            longitudinal += charge * Q(ps.v[1][p])
        end
    end
    dx, L = Q(only(stage.g.dx)), Q(only(stage.g.L))
    Jy = map(j -> _from_exact(T, j / dx), transverse)
    dc = _from_exact(T, longitudinal / L)
    all(isfinite, Jy) && isfinite(dc) || _ec_reject(:nonfinite_current, :ngp_raw)
    return (current = (Jy,), dc = dc)
end

_ec_trial_current_projection!(stage, raw, h, meter, which, ::Nothing) =
    _ec_correct!(stage, raw, h, meter, which)

function _ec_trial_current_projection!(stage, raw, h, meter, which, chart::_EMPIC1DNGPChart)
    stage = _empic1d_ngp_stage(stage, chart)
    copyto!(stage.Jy, only(raw.current))
    _zero_nyquist_mode!(stage.Jy)
    fill!(stage.Jx, raw.dc)
    all(isfinite, stage.Jy) && isfinite(raw.dc) || _ec_reject(:nonfinite_current, which)
    return nothing
end

_ec_trial_continuity(stage, h, meter, ::Nothing) = _ec_continuity(stage, h, meter)

function _ec_trial_continuity(stage, h, meter, chart::_EMPIC1DNGPChart{T}) where {T}
    stage = _empic1d_ngp_stage(stage, chart)
    mean_current = first(stage.Jx)
    isequal(stage.rho_n, chart.charge) &&
        isequal(stage.rho_np1, chart.charge) &&
        all(j -> isequal(j, mean_current), stage.Jx) ||
        throw(ArgumentError("one-sided NGP smooth continuity requires fixed charge and mean Jx"))
    z = zero(_EMPIC1DNGPQ)
    _empic_continuity_observe!(meter, z, z)
    return (
        relative = zero(T),
        absolute = z,
        scale = z,
        longitudinal_dc = _exact_rational(mean_current),
    )
end

function _empic1d_ngp_gather!(
    stage::EMPIC1D{T},
    ps::_ElectrostaticHostParticle{1,T},
    nodes::Vector{Int},
) where {T}
    length(nodes) == nparticles(ps) ||
        throw(DimensionMismatch("one-sided NGP force owner rows differ"))
    _ensure_electron_buffers!(stage, length(nodes))
    for p in eachindex(nodes)
        i = nodes[p]
        stage.Exp[p], stage.Eyp[p], stage.Bzp[p] = stage.Ex[i], stage.Ey[i], stage.Bz[i]
    end
    return nothing
end

function _empic1d_ngp_stencil(ps::ParticleSet{1,T}, g, nodes) where {T}
    return [
        ((
            coordinate = _particle_cell_position(ps, g, 1, p),
            base = nodes[p] - 1,
            weights = (one(T),),
        ),) for p in eachindex(nodes)
    ]
end

_ec_trial_stencils(stage, species, ::Nothing) =
    [_ec_stencil_receipt(ps, stage.g, stage.shape) for ps in species]
function _ec_trial_stencils(stage, species, chart::_EMPIC1DNGPChart)
    stage = _empic1d_ngp_stage(stage, chart)
    return map(species, chart.plan.phase.owners_before) do ps, nodes
        _empic1d_ngp_stencil(ps, stage.g, nodes)
    end
end

function _ec_trial_particle_branch!(
    destination,
    origin,
    euler,
    forces0,
    forces1,
    stage,
    mobile,
    h,
    which,
    ::Nothing,
)
    return _ec_particle_branch!(
        destination,
        origin,
        euler,
        forces0,
        forces1,
        stage,
        mobile,
        h,
        which,
    )
end

function _ec_trial_particle_branch!(
    destination,
    origin,
    euler,
    forces0,
    forces1,
    stage,
    mobile,
    h,
    which,
    chart::_EMPIC1DNGPChart{T},
) where {T}
    stage = _empic1d_ngp_stage(stage, chart)
    phase = chart.plan.phase
    H = _exact_rational(h)
    rows = Union{Nothing,NamedTuple}[]
    for (s, (before, after)) in enumerate(zip(origin, destination))
        if !mobile[s]
            push!(rows, nothing)
            continue
        end
        force0 = forces0[s]
        force0 === nothing && throw(ArgumentError("one-sided NGP origin lacks its force sample"))
        force1 = forces1 === nothing ? nothing : forces1[s]
        if euler !== nothing && force1 === nothing
            throw(ArgumentError("one-sided NGP Heun phase lacks its Euler force sample"))
        end
        positions = force1 === nothing ? phase.positions[s].euler : phase.positions[s].heun
        for p in eachindex(before.weight)
            increment0 = force0.increments[p]
            increment1 = force1 === nothing ? nothing : force1.increments[p]
            if force1 === nothing
                increment0.coefficient[1] == H * phase.dense[s][p].acceleration ||
                    throw(ArgumentError("one-sided NGP force and localized trajectory differ"))
            end
            velocity = _em_lorentz_pair_output(
                ntuple(c -> before.v[c][p], 3),
                increment0,
                increment1,
                Val(false),
            )
            all(isfinite, velocity) || _ec_reject(:nonfinite_velocity, which, s, p)
            for c = 1:3
                after.v[c][p] = velocity[c]
            end
            after.x[1][p] = positions[p].wrapped
        end
        push!(
            rows,
            (
                ideal = (map(p -> p.ideal, positions),),
                lifted = (map(p -> p.lifted, positions),),
                winding = (map(p -> p.winding, positions),),
                defect = (map(p -> p.defect, positions),),
                wrapped = (map(p -> p.wrapped, positions),),
                pin = (map(p -> p.pin, positions),),
                stencil = _empic1d_ngp_stencil(after, stage.g, phase.owners_before[s]),
            ),
        )
    end
    return rows
end

function _empic1d_ngp_charge_visits!(meter::_EMPICCoupledMeter, species, crossings::Int = 0)
    transfers = Base.checked_mul(2, crossings)
    return _ec_charge!(meter, :deposits, Base.checked_add(_ec_count_particles(species), transfers))
end

function _empic1d_ngp_composed_work(stage, species, trial, jump)
    smooth = if trial === nothing
        K, U = _ec_energy(stage, species)
        z = zero(_EMPIC1DNGPQ)
        (
            work_used = z,
            work_raw = nothing,
            work_raw_transverse = z,
            particle_work = z,
            field_before = U,
            field_after = U,
            kinetic_before = K,
            kinetic_after = K,
            field_defect = z,
            particle_defect = z,
            coupling_defect = z,
            total_defect = z,
        )
    else
        trial.work
    end
    jump === nothing && return smooth
    impulse = jump.work
    work = merge(
        smooth,
        (
            work_used = smooth.work_used + impulse.used,
            field_after = smooth.field_after + impulse.field_change,
            field_defect = smooth.field_defect + impulse.field_defect,
            coupling_defect = smooth.coupling_defect - impulse.used,
            total_defect = smooth.total_defect + impulse.field_change,
        ),
    )
    work.total_defect == work.field_defect + work.particle_defect + work.coupling_defect &&
        work.total_defect ==
        work.field_after - work.field_before + work.kinetic_after - work.kinetic_before ||
        error("one-sided NGP composed work does not close")
    return work
end

"""
    empic1d_ngp_trial(g, species, owners, fields, horizon, error_control; kwargs...)

Build a detached full-time planar NGP candidate through the first localized
event or the supplied horizon. Supply collocated `fields = (Ex, Ey, Bz)` as
a named tuple in grid precision, with incoming electric Gauss satisfied for
the one-sided owner inventory. Use the existing closed Euler–Heun proposal
with `domain=:ngp_planar_one_sided_v1`.

Both smooth force and current evaluations use the incoming nodes, including
an Euler predictor beyond a cut. Charge stays fixed and the consumed
longitudinal current is the physical spatial mean. The existing Maxwell,
embedded-error and work owners complete and admit the Heun candidate.
A localized group applies its longitudinal impulse afterward. The return
contains the smooth, jump and combined work, a report of actual operation
costs, and a fully detached `phase` with particles, fields and outgoing
owners for another trial. No caller state is advanced.
"""
function empic1d_ngp_trial(
    g::FourierGrid{1,T},
    species::AbstractVector{<:ParticleSet{1,T}},
    owners::Union{Nothing,AbstractVector{<:AbstractVector{Int}}},
    fields::NamedTuple{(:Ex, :Ey, :Bz)},
    horizon::Real,
    error_control;
    mobile::AbstractVector{Bool} = trues(length(species)),
    c::Real = T(5),
    time::Real = zero(T),
    background_charge::Real = zero(T),
    neutralize::Bool = false,
    charge_atol::Real = zero(T),
    field_atol::Real = zero(T),
    jump_rtol::Real = 64eps(T),
    max_evaluations::Int = 100_000,
    max_crossings::Int = 1024,
) where {T<:Union{Float32,Float64}}
    configuration = _empic1d_ngp_configuration(
        T,
        error_control,
        c,
        background_charge,
        neutralize,
        charge_atol,
        field_atol,
        jump_rtol,
    )
    h = _validated_nonnegative_dt(T, horizon; name = "one-sided NGP smooth horizon")
    h <= configuration.control.h_max && (iszero(horizon) || !iszero(h)) ||
        throw(ArgumentError("one-sided NGP smooth horizon exceeds its represented bounds"))
    _require_original_dt("one-sided NGP smooth horizon", h, horizon)
    before = _empic1d_ngp_public_time(T, time)
    Q = _exact_rational
    meter = _ec_meter(configuration.control)
    budget = _EMPIC1DNGPLocalizationBudget(max_evaluations, max_crossings)
    result = try
        _empic1d_ngp_attempt(
            g,
            species,
            owners,
            fields,
            h,
            Q(h),
            before,
            Q(before),
            zero(_EMPIC1DNGPQ),
            mobile,
            configuration,
            meter,
            budget,
        )
    catch failure
        failure isa _EMPIC1DNGPTravelReject || rethrow()
        throw(ArgumentError(sprint(showerror, failure)))
    end
    _empic1d_ngp_reserve_trial!(meter, result)
    return merge(result, (costs = _ec_costs(meter),))
end

function _empic1d_ngp_configuration(
    ::Type{T},
    error_control,
    c,
    background,
    neutralize,
    charge_atol,
    field_atol,
    jump_rtol,
) where {T}
    _ec_mode(T)
    return (
        control = _ec_control(error_control, T, :ngp_planar_one_sided_v1),
        c = _require_finite_positive_real("one-sided NGP light speed", c, T),
        background = _require_finite_real("one-sided NGP background", background, T),
        neutralize = neutralize,
        charge_atol = charge_atol,
        field_atol = field_atol,
        jump_rtol = jump_rtol,
    )
end

function _empic1d_ngp_public_time(::Type{T}, value) where {T}
    represented = _require_finite_nonnegative_real("one-sided NGP time", value, T)
    isfinite(value) && _stored_nonnegative(value) && (iszero(value) || !iszero(represented)) ||
        throw(ArgumentError("one-sided NGP time must remain represented"))
    return represented
end

function _empic1d_ngp_input_fields(g::FourierGrid{1,T}, fields) where {T}
    n = only(g.n)
    all(a -> a isa AbstractVector{T} && axes(a, 1) == Base.OneTo(n), fields) &&
        all(a -> all(isfinite, a), fields) ||
        throw(ArgumentError("one-sided NGP fields must be finite planar grid vectors"))
    return NamedTuple{(:Ex, :Ey, :Bz)}(map(a -> copyto!(Vector{T}(undef, n), a), values(fields)))
end

function _empic1d_ngp_input_species(g::FourierGrid{1,T}, species) where {T}
    _espic_validate_collection_type(species, g)
    foreach(_check_particle_storage_axes, species)
    return _ec_copy_species(species, Val(1), T)
end

function _empic1d_ngp_attempt(
    g::FourierGrid{1,T},
    species::AbstractVector{<:ParticleSet{1,T}},
    owners,
    fields::NamedTuple{(:Ex, :Ey, :Bz)},
    h::T,
    source_gap::_EMPIC1DNGPQ,
    before::T,
    source_before::_EMPIC1DNGPQ,
    elapsed_before::_EMPIC1DNGPQ,
    mobile,
    configuration,
    meter::_EMPICCoupledMeter,
    budget::_EMPIC1DNGPLocalizationBudget;
    attempted::Union{Nothing,Ref{T}} = nothing,
    expected_charge::Union{Nothing,AbstractVector{T}} = nothing,
    hold::Bool = false,
) where {T<:Union{Float32,Float64}}
    incoming = _empic1d_ngp_input_fields(g, fields)
    source = _empic1d_ngp_input_species(g, species)
    control, background = configuration.control, configuration.background
    _empic1d_ngp_charge_visits!(meter, source)
    plan = if hold
        iszero(h) && iszero(source_gap) ||
            throw(ArgumentError("one-sided NGP hold requires a zero horizon"))
        nothing
    else
        _empic1d_ngp_localize(
            g,
            source,
            owners,
            incoming.Ex,
            incoming.Bz,
            h,
            budget;
            mobile,
            h_min = control.h_min,
            position_atol = control.atol.x,
            position_rtol = control.rtol.x,
            clock_atol = control.atol.clock,
            clock_rtol = control.rtol.clock,
            source_gap,
        )
    end
    ideal, nodes, mask = if plan === nothing
        axes(mobile, 1) == Base.OneTo(length(source)) ||
            throw(DimensionMismatch("one-sided NGP hold mobility rows differ"))
        for (s, ps) in enumerate(source)
            _empic1d_ngp_validate_velocities(ps, mobile[s])
            _validated_charge_mass(ps)
        end
        inventory = _empic1d_ngp_inventory(source, owners, g, background)
        inventory.charge, inventory.nodes, BitVector(mobile)
    else
        (
            map(q -> q + _exact_rational(background), plan.phase.ideal_charge_before),
            plan.phase.owners_before,
            plan.phase.mobile,
        )
    end
    target = configuration.neutralize ? zero(_EMPIC1DNGPQ) : sum(ideal)
    rho = _empic1d_ngp_materialize(T, ideal, target)
    expected_charge === nothing ||
        isequal(rho, expected_charge) ||
        throw(ArgumentError("one-sided NGP step changed the carried owner charge"))
    stage = _new_empic1d_state(
        g,
        0,
        background,
        configuration.c,
        NGP(),
        false,
        false,
        one(T),
        1,
        nothing,
    )
    foreach(copyto!, (stage.Ex, stage.Ey, stage.Bz), values(incoming))
    copyto!(stage.rho_n, rho)
    copyto!(stage.rho_np1, rho)
    origin = _ec_copy_fields(_empic_event_fields(stage))
    initial_constraint = _ec_constraint(stage, meter)
    initial_norm = _ec_observed_constraint_norm(initial_constraint, origin, stage, stage, control)
    initial_defect = max(initial_norm.electric, initial_norm.magnetic)
    initial_defect <= 1 || _ec_reject(:field_constraint, :origin, 0, 0, initial_defect)

    dt = plan === nothing ? zero(T) : plan.duration
    attempted === nothing || (attempted[] = dt)
    elapsed = _exact_rational(dt)
    delta = _empic1d_ngp_accepted_gap(plan, elapsed, source_gap)
    after_time = before
    trial = nothing
    accepted = source
    if !iszero(dt)
        plan === nothing && throw(ArgumentError("one-sided NGP smooth trial requires localization"))
        chart = _EMPIC1DNGPChart(plan, rho)
        after_time, _ = _validated_step_clock(before, 0, dt)
        after_time > before ||
            throw(ArgumentError("one-sided NGP smooth step cannot advance the represented clock"))
        accepted, trial = _ec_pair!(
            stage,
            source,
            origin,
            mask,
            target,
            dt,
            delta,
            before,
            after_time,
            source_before,
            elapsed_before,
            control,
            meter;
            ngp = chart,
        )
    end
    jump = if plan === nothing || isempty(plan.crossings)
        nothing
    else
        update = _empic1d_ngp_localized_jump(
            g,
            stage.Ex,
            accepted,
            plan,
            background,
            configuration.neutralize,
            configuration.charge_atol,
            configuration.field_atol,
            configuration.jump_rtol,
            meter,
        )
        isequal(update.charge_before, stage.rho_np1) || throw(
            ArgumentError("one-sided NGP impulse incoming charge differs from the smooth phase"),
        )
        update
    end
    final_Ex = jump === nothing ? stage.Ex : jump.electric_after
    final_charge = jump === nothing ? stage.rho_np1 : jump.charge_after
    final_owners = jump === nothing ? nodes : jump.owners_after
    phase = (
        species = accepted,
        fields = (Ex = copy(final_Ex), Ey = copy(stage.Ey), Bz = copy(stage.Bz)),
        charge = copy(final_charge),
        owners = map(copy, final_owners),
        time = after_time,
        source_time = source_before + delta,
        elapsed = elapsed_before + elapsed,
    )
    work = _empic1d_ngp_composed_work(stage, accepted, trial, jump)
    result = (
        plan = plan,
        control = control,
        origin_constraint = initial_constraint,
        smooth = trial,
        jump = jump,
        phase = phase,
        work = work,
    )
    return result
end

_empic1d_ngp_accepted_gap(::Nothing, elapsed, source_gap) = zero(elapsed)
function _empic1d_ngp_accepted_gap(plan::_EMPIC1DNGPLocalization, elapsed, source_gap)
    if isempty(plan.crossings) || first(plan.phase.roots).exact == source_gap
        return source_gap
    end
    return elapsed
end

function _empic1d_ngp_reserve_trial!(meter, result)
    plan = result.plan
    retained = plan === nothing ? result : (result, plan.crossings, plan.phase)
    return _ec_charge!(meter, :report_cells, _ec_report_cells(retained))
end
