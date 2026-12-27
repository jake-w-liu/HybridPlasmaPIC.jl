function _ayhym_regrid_report(report::_AYHYMRegridReport)
    data = (;
        report.time,
        report.step,
        report.before_refinements,
        report.after_refinements,
        report.magnetic_energy_before,
        report.magnetic_energy_after,
        report.mesh_work,
    )
    return report.electron_pressure === nothing ? data : (; data..., report.electron_pressure)
end

function _ayhym_require_regrid_domain(before, after)
    before.nbase == after.nbase &&
        isequal(before.L, after.L) &&
        before.periodic_axes == after.periodic_axes &&
        before.neumann_axes == after.neumann_axes ||
        throw(ArgumentError("adaptive Yee hybrid regrid must preserve domain and base"))
    return nothing
end

_ayhym_transfer_density(value::_CompositeQ, before, after) = value

function _ayhym_transfer_density(values::Vector{_CompositeQ}, before, after)
    first_value = first(values)
    all(==(first_value), values) && return fill(first_value, length(after.addresses))
    matches =
        [_camr_query(before, after.lower[i], after.upper[i]) for i in eachindex(after.addresses)]
    any(isempty, matches) &&
        throw(ArgumentError("adaptive Yee hybrid regrid leaf has no overlapping source leaf"))
    return _ams_transfer_profile(values, matches)
end

function _ayhym_transfer_density(policy::AdaptiveYeePathIonDensity, before, after)
    background = _ayhym_transfer_density(policy.background, before, after)
    return AdaptiveYeePathIonDensity(background, policy.species)
end

_ayhym_transfer_heat(::Nothing, before, after) = nothing

function _ayhym_transfer_leaf_integral(source, before, after)
    z = zero(_CompositeQ)
    density = map(/, source, before.volumes)
    energy = Vector{_CompositeQ}(undef, length(after.addresses))
    for i in eachindex(energy)
        lo, hi = after.lower[i], after.upper[i]
        value = volume = z
        for j in _camr_query(before, lo, hi)
            widths = ntuple(3) do d
                min(hi[d], before.upper[j][d]) - max(lo[d], before.lower[j][d])
            end
            all(>(z), widths) ||
                throw(ArgumentError("adaptive Yee heat cell overlap must be positive"))
            overlap = prod(widths)
            value += density[j] * overlap
            volume += overlap
        end
        volume == after.volumes[i] ||
            throw(ArgumentError("adaptive Yee heat remesh does not cover the destination cell"))
        energy[i] = value
    end
    sum(energy; init = z) == sum(source; init = z) ||
        throw(ArgumentError("adaptive Yee remesh did not conserve the leaf integral"))
    return energy
end

function _ayhym_transfer_heat(heat::_AYHYMElectronHeat, before, after)
    return _ayhym_stationary_heat(_ayhym_transfer_leaf_integral(heat.energy, before, after))
end

function _ayhym_transfer_entropy(context::_AdaptiveYeeHybridContext{T}, after) where {T}
    before, phase = context.coupling, context.phase
    ledger = phase.electron_adiabatic
    accepted = _ayhym_accepted_entropy(phase)
    specific = map(/, accepted, ledger.number_after)
    policy = context.density
    policy isa AdaptiveYeePathIonDensity ||
        throw(ArgumentError("adaptive Yee entropy transfer requires path ion density"))
    background = _ayhy_prepare_density(context.operator, policy).values
    z = zero(_CompositeQ)
    # Decompose S=N*a using the same positive nodal basis as the fixed
    # background and the point-marker deposits that constitute N.
    leaf_tracer = map(before.tetrahedra, background) do fan, density
        integral = z
        for tet in fan
            weight = tet.volume / 4
            for row in tet.nodal
                integral += weight * _ayt_incidence_sum(row, specific)
            end
        end
        return density * integral
    end
    leaf_transfer = _ayhym_transfer_leaf_integral(leaf_tracer, before.mesh, after.mesh)
    tracer_density = _AdaptiveYeePathBackground(map(/, leaf_transfer, after.mesh.volumes))
    _, tracer = _ayhy_electron_nodal_geometry(after, tracer_density)
    marker_total = z
    for ion in phase.ions
        charge = _exact_rational(ion.charge)
        iszero(charge) && continue
        point = map(_exact_rational, ion.position)
        tet, weight = _ayc_point_tetrahedron(before, point)
        sampled = sum(i -> weight[i] * _ayt_incidence_sum(tet.nodal[i], specific), 1:4)
        carried = charge * sampled
        _ayc_nodal_charge!(tracer, after, point, carried)
        marker_total += carried
    end
    sum(leaf_tracer; init = z) + marker_total == sum(accepted; init = z) == sum(tracer; init = z) ||
        throw(ArgumentError("adaptive Yee remesh did not preserve the electron tracer"))
    uniform_specific = allequal(specific) ? first(specific) : nothing
    # The sampled quotients S/N would otherwise lengthen the tracer at each remesh.
    uniform_specific === nothing &&
        _shorten_conservatively!(tracer, trues(length(tracer)), 2 * precision(T))
    all(>(z), tracer) ||
        throw(ArgumentError("adaptive Yee remesh left a nonpositive nodal electron tracer"))
    return (; tracer, uniform_specific)
end

function _ayhym_check_entropy_regrid(remapped, solved)
    uniform = remapped.uniform_specific
    uniform === nothing && return nothing
    ledger = solved.electron_adiabatic
    all(
        i -> ledger.entropy_after[i] == uniform * ledger.number_after[i],
        eachindex(ledger.entropy_after),
    ) || throw(ArgumentError("adaptive Yee remesh changed a uniform specific electron tracer"))
    return nothing
end

function _ayhym_prepare_regrid(
    context::_AdaptiveYeeHybridContext{T},
    mesh::CartesianAMRHierarchy{3,T},
    controls,
    origin,
    dt,
) where {T}
    before = context.coupling
    _ayhym_require_regrid_domain(before.mesh, mesh)
    before.mesh.refinements != mesh.refinements ||
        throw(ArgumentError("adaptive Yee hybrid transfer requires a different mesh"))
    after = AdaptiveYeeCoupling(mesh; legacy_numbering = before.topology.legacy_numbering)
    _ayhy_local_ion_schedule(after, dt, get(controls, :ion_substeps, nothing))
    diffusion = _ayhym_rebuild_heat_diffusion(after.mesh, dt, context.diffusion)
    external_heat = _ayhym_rebuild_heat_power(after.mesh, dt, context.external_heat)
    conduction = _ayhym_rebuild_adiabatic_conduction(after, dt, context.adiabatic_conduction)
    resistivity = context.operator._resistivity
    if resistivity isa Vector{_CompositeQ}
        resistivity = _ayhym_transfer_density(resistivity, before.mesh, after.mesh)
    end
    operator = AdaptiveYeeHallInduction{T}(after; resistivity)
    density = _ayhym_transfer_density(context.density, before.mesh, after.mesh)
    coefficient = _ayhy_pressure_setting(context.pressure)
    pressure = _ayhym_build_pressure(operator, after, density, coefficient)
    _ayhym_regrid_check_pressure_background(context.pressure, pressure)
    old = context.phase
    magnetic = map(only, _ayc_transfer_face_cochains(before, after, (old.magnetic,)))
    _ayc_verify_divergence_transfer(before, after, old.magnetic, magnetic)
    _amv_magnetic_periods(before.topology, old.magnetic) ==
    _amv_magnetic_periods(after.topology, magnetic) ||
        throw(ArgumentError("adaptive Yee hybrid regrid changed a magnetic seam flux"))

    # At this boundary there is no new physical trajectory or applied E.
    # Use the canonical zero solve to redeposit the stored ions and admit
    # the density policy on the new mesh.
    adiabatic = old.electron_adiabatic
    remapped = adiabatic === nothing ? nothing : _ayhym_transfer_entropy(context, after)
    pressure_input = remapped === nothing ? pressure : remapped.tracer
    solved = _ayhym_solve(
        operator,
        after,
        density,
        controls,
        magnetic,
        old.ions,
        zero(T);
        pressure = pressure_input,
    )
    remapped === nothing || _ayhym_check_entropy_regrid(remapped, solved)
    isequal(solved.ions, old.ions) &&
        sum(solved.current.charge_after) == sum(old.current.charge_after) ||
        throw(ArgumentError("adaptive Yee hybrid regrid changed the physical ion inventory"))
    heat = _ayhym_transfer_heat(old.electron_heat, before.mesh, after.mesh)
    adiabatic_heat = _ayhym_adiabatic_heating(solved, after, external_heat, nothing)
    conductive = _ayhym_conduct_adiabatic(solved, adiabatic_heat, conduction, false)
    phase = _ayhym_phase(
        old.time,
        old.step,
        solved,
        nothing,
        heat,
        _ayhym_stationary_diffusion(diffusion),
        adiabatic_heat,
        conductive,
    )
    energy_before = _ayh_square(context.operator._hodge.magnetic, old.magnetic) / 2
    energy_after = _ayh_square(operator._hodge.magnetic, phase.magnetic) / 2
    pressure_report = _ayhym_pressure_remesh(old, phase)
    report = _AYHYMRegridReport(
        old.time,
        old.step,
        before.mesh.refinements,
        after.mesh.refinements,
        energy_before,
        energy_after,
        energy_after - energy_before,
        pressure_report,
    )
    previous = context.remesh
    if previous === nothing
        meshes = Vector{Tuple}(undef, 1)
        meshes[1] = after.mesh.refinements
        mesh_work = report.mesh_work
    else
        energy_before == previous.last.magnetic_energy_after ||
            throw(ArgumentError("adaptive Yee hybrid pending mesh energy differs"))
        meshes = copy(previous.meshes)
        push!(meshes, after.mesh.refinements)
        mesh_work = previous.mesh_work + report.mesh_work
    end
    pressure_mesh_work = _ayhym_pressure_mesh_work(pressure_report, previous, origin)
    remesh = _AYHYMPendingRegrid(origin, meshes, report, mesh_work, pressure_mesh_work)
    return _AdaptiveYeeHybridContext(
        operator,
        after,
        density,
        phase,
        remesh,
        diffusion,
        external_heat,
        pressure,
        conduction,
    )
end

_ayhym_regrid_check_pressure_background(::Nothing, ::Nothing) = nothing
function _ayhym_regrid_check_pressure_background(
    before::_AdaptiveYeeBarotropicPressure,
    after::_AdaptiveYeeBarotropicPressure,
)
    before.coefficient == after.coefficient &&
        sum(before.background_charge) == sum(after.background_charge) || throw(
        ArgumentError(
            "adaptive Yee pressure regrid changed its coefficient or total background charge",
        ),
    )
    return nothing
end

_ayhym_pressure_receipt(phase::_AdaptiveYeeHybridPhase) =
    phase.electron_adiabatic === nothing ? phase.electron_pressure : phase.electron_adiabatic

function _ayhym_pressure_energy(phase::_AdaptiveYeeHybridPhase)
    conduction = phase.electron_adiabatic_conduction
    conduction === nothing || return conduction.energy_after
    heat = phase.electron_adiabatic_heat
    return heat === nothing ? _ayhym_pressure_receipt(phase).energy_after : heat.energy_after
end

function _ayhym_pressure_remesh(old, new)
    before, after = _ayhym_pressure_receipt(old), _ayhym_pressure_receipt(new)
    before === nothing && after === nothing && return nothing
    typeof(before) === typeof(after) ||
        throw(ArgumentError("adaptive Yee remesh pressure mode changed across its boundary"))
    after.energy_before == after.energy_after &&
        iszero(after.energy_change) &&
        iszero(after.ion_work) &&
        iszero(_ayhy_pressure_magnetic_work(after)) &&
        iszero(after.coupled_energy_change) ||
        throw(ArgumentError("adaptive Yee pressure remesh advanced the physical work ledger"))
    heat = new.electron_adiabatic_heat
    heat === nothing ||
        (all(iszero, heat.leaf_heat) && heat.energy_before == heat.energy_after) ||
        throw(ArgumentError("adaptive Yee pressure remesh deposited physical heater work"))
    conduction = new.electron_adiabatic_conduction
    conduction === nothing ||
        (
            all(iszero, conduction.nodal_heat) &&
            conduction.energy_before == conduction.energy_after
        ) ||
        throw(ArgumentError("adaptive Yee pressure remesh advanced conductive heat"))
    energy_before, energy_after = _ayhym_pressure_energy(old), _ayhym_pressure_energy(new)
    return (; energy_before, energy_after, mesh_work = energy_after - energy_before)
end

_ayhym_pressure_mesh_work(::Nothing, previous, origin) = nothing
function _ayhym_pressure_mesh_work(pressure::_AYHYMPressureMeshWork, previous, origin)
    work = pressure.mesh_work
    if previous !== nothing
        last, accumulated = previous.last.electron_pressure, previous.pressure_mesh_work
        last !== nothing &&
            accumulated !== nothing &&
            last.energy_after == pressure.energy_before || throw(
            ArgumentError("adaptive Yee remesh pressure energy disagrees with its preceding hop"),
        )
        work += accumulated
    end
    ledger =
        haskey(origin.phase, :electron_adiabatic) ? origin.phase.electron_adiabatic :
        origin.phase.electron_pressure
    heat = get(origin.phase, :electron_adiabatic_heat, nothing)
    conduction = get(origin.phase, :electron_adiabatic_conduction, nothing)
    origin_energy = if conduction !== nothing
        conduction.energy_after
    else
        heat === nothing ? ledger.energy_after : heat.energy_after
    end
    work == pressure.energy_after - origin_energy || throw(
        ArgumentError("adaptive Yee pressure mesh work does not telescope to its physical origin"),
    )
    return work
end

"""
    regrid!(model::AdaptiveYeeHybridPIC, mesh::CartesianAMRHierarchy)

Transfer the accepted magnetic cochain and redeposit the stored ions onto
a new hierarchy with the same fully periodic base and domain. The transfer
preserves exact integrated magnetic divergence and periodic seam flux.
The clock does not advance. The new phase uses stationary paths, zero
applied electric field and signed mesh-work receipts for magnetic flux
and any active electron pressure.
"""
function regrid!(model::AdaptiveYeeHybridPIC{T}, mesh::CartesianAMRHierarchy{3,T}) where {T}
    _ayhym_acquire(model)
    try
        _amv_mode(T)
        context = model._state[]
        old_mesh = context.coupling.mesh
        _ayhym_require_regrid_domain(old_mesh, mesh)
        if old_mesh.refinements == mesh.refinements
            _camr_validate(mesh)
            return model
        end
        origin =
            context.remesh === nothing ?
            deepcopy(_ayhym_fixed_checkpoint(context, model.dt, model._controls)) :
            context.remesh.origin
        candidate = _ayhym_prepare_regrid(context, mesh, model._controls, origin, model.dt)
        model._state[] = candidate
        return model
    finally
        _ayhym_release(model)
    end
end
