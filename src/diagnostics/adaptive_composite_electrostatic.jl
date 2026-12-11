# Physical-gradient fluxes are observed separately from weak nodal reactions.
function _ace_flux(state::_AdaptiveCompositePhysical{D}, raw) where {D}
    mesh = state.mesh
    epsilon = state.operator.permittivity
    exterior = _CompositeQ[]
    jumps = _CompositeQ[]
    displacement_outward = epsilon === nothing ? nothing : _CompositeQ[]
    displacement_jumps = epsilon === nothing ? nothing : _CompositeQ[]
    boundary_faces, interior_faces = Int[], Int[]
    for (index, face) in enumerate(mesh.faces)
        axis = face.axis
        mesh.periodic_axes[axis] && (iszero(face.left) || iszero(face.right)) && continue
        x = ntuple(d -> (face.lower[d] + face.upper[d]) / 2, D)
        if iszero(face.left)
            E = _acq_field(mesh, raw, face.right, x)
            integral = -face.area * E[axis]
            push!(exterior, integral)
            epsilon === nothing || push!(
                displacement_outward::Vector{_CompositeQ},
                -face.area * _acq_normal_displacement(epsilon[face.right], E, axis),
            )
            push!(boundary_faces, index)
        elseif iszero(face.right)
            E = _acq_field(mesh, raw, face.left, x)
            integral = face.area * E[axis]
            push!(exterior, integral)
            epsilon === nothing || push!(
                displacement_outward::Vector{_CompositeQ},
                face.area * _acq_normal_displacement(epsilon[face.left], E, axis),
            )
            push!(boundary_faces, index)
        else
            left, right = _acq_field(mesh, raw, face.left, x), _acq_field(mesh, raw, face.right, x)
            push!(jumps, face.area * (left[axis] - right[axis]))
            if epsilon !== nothing
                dl = _acq_normal_displacement(epsilon[face.left], left, axis)
                dr = _acq_normal_displacement(epsilon[face.right], right, axis)
                push!(displacement_jumps::Vector{_CompositeQ}, face.area * (dl - dr))
            end
            push!(interior_faces, index)
        end
    end
    return (
        boundary_faces = boundary_faces,
        interior_faces = interior_faces,
        outward = exterior,
        normal_jumps = jumps,
        total_outward = sum(exterior; init = zero(_CompositeQ)),
        displacement_outward = displacement_outward,
        displacement_jumps = displacement_jumps,
    )
end
function _ace_seam_fluxes(mesh::CartesianAMRHierarchy{D}, raw, epsilon) where {D}
    jumps = _CompositeQ[]
    displacement_jumps = epsilon === nothing ? nothing : _CompositeQ[]
    isempty(mesh.seams) && return (electric = jumps, displacement = displacement_jumps)
    lengths = map(_exact_rational, mesh.L)
    for seam in mesh.seams
        axis = seam.axis
        x = ntuple(d -> (seam.lower[d] + seam.upper[d]) / 2, D)
        y = ntuple(d -> x[d] - seam.shift[d] * lengths[d], D)
        left, right = _acq_field(mesh, raw, seam.left, x), _acq_field(mesh, raw, seam.right, y)
        push!(jumps, seam.area * (left[axis] - right[axis]))
        if epsilon !== nothing
            dl = _acq_normal_displacement(epsilon[seam.left], left, axis)
            dr = _acq_normal_displacement(epsilon[seam.right], right, axis)
            push!(displacement_jumps::Vector{_CompositeQ}, seam.area * (dl - dr))
        end
    end
    return (electric = jumps, displacement = displacement_jumps)
end
function _ace_dielectric_flux(mesh, epsilon, flux, seams, net_wall, prescribed_flux)
    outward = flux.displacement_outward::Vector{_CompositeQ}
    neumann = findall(i -> mesh.neumann_axes[mesh.faces[i].axis], flux.boundary_faces)
    return (
        relative_permittivity = epsilon,
        outward_boundary_displacement_flux = outward,
        interior_normal_displacement_jumps = flux.displacement_jumps,
        seam_normal_displacement_jumps = seams.displacement,
        neumann_outward_displacement_flux = outward[neumann],
        displacement_flux_reaction_defect = sum(outward; init = zero(_CompositeQ)) + net_wall -
                                            prescribed_flux,
    )
end
"Actual Q1 gradient plus any prescribed uniform harmonic field, wrapping periodic coordinates and taking one-sided nonperiodic traces."
function composite_electric_field(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    x::NTuple{D,T},
) where {D,T}
    _ace_acquire(st)
    try
        _ace_ready(st, st._owners)
        all(isfinite, x) ||
            throw(ArgumentError("composite field query requires finite coordinates"))
        exact = ntuple(D) do d
            coordinate = _exact_rational(x[d])
            st.mesh.periodic_axes[d] || return coordinate
            period = _exact_rational(st.mesh.L[d])
            return _periodic_coordinate(coordinate, zero(_CompositeQ), period, period)
        end
        k = _camr_locate(st.mesh, exact; trace = true)
        raw = _acq_raw_potential(st._state.operator, st._state.phi)
        field = _acq_field(st.mesh, raw, k, exact)
        return _ace_harmonic_active(st) ? map(+, field, _ace_harmonic_vector(st)) : field
    finally
        _ace_release(st)
    end
end
"""
    patch_electric_field(st::AdaptiveCompositeElectrostaticPIC, patch; ghost_layers=nothing)

Return detached volume means of the total patch field, including covered
cells. With integer `ghost_layers`, return `(interior, ghosts)` where each
ghost row has its `cell` geometry and `field` volume mean, or `field=nothing`
outside a physical face. Periodic ghost values are taken from their physical
images. Particle forces use the full Q1 gradient.
"""
function patch_electric_field(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    patch::Integer;
    ghost_layers::Union{Nothing,Integer} = nothing,
) where {D,T}
    _ace_acquire(st)
    try
        _ace_ready(st, st._owners)
        1 <= patch <= length(st.mesh.patches) ||
            throw(ArgumentError("composite field patch index is invalid"))
        p = st.mesh.patches[Int(patch)]
        n = Int(patch) == 1 ? st.mesh.nbase : ntuple(_ -> 2, D)
        result = ntuple(_ -> Array{T,D}(undef, n), 3)
        denominators = _aca_denominators(st.mesh.nbase, p.level)
        raw = _acq_raw_potential(st._state.operator, st._state.phi)
        harmonic = _ace_harmonic_vector(st)
        for (slot, a) in enumerate(p.cells)
            lo, hi = _camr_bounds(a, st.mesh.L, denominators)
            mean = _acq_box_field(st.mesh, raw, lo, hi)
            for c = 1:3
                result[c][slot] = _from_exact(T, mean[c] + harmonic[c])
                isfinite(result[c][slot]) ||
                    throw(ArgumentError("composite patch mean is nonfinite"))
            end
        end
        ghost_layers === nothing && return result
        lengths = map(_exact_rational, st.mesh.L)
        ghosts = map(_camr_patch_ghosts(st.mesh, patch, ghost_layers)) do cell
            isempty(cell.sources) && return (; cell, field = nothing)
            shift = map(*, cell.periodic_shift, lengths)
            lo, hi = map(-, cell.lower, shift), map(-, cell.upper, shift)
            mean = _acq_box_field(st.mesh, raw, lo, hi, (first(s) for s in cell.sources))
            field = map(value -> _from_exact(T, value), map(+, mean, harmonic))
            all(isfinite, field) || throw(ArgumentError("composite ghost mean is nonfinite"))
            return (; cell, field)
        end
        return (; interior = result, ghosts)
    finally
        _ace_release(st)
    end
end
"Detached adaptive composite charge, physical-gradient/weak-Gauss, energy and full history diagnostics."
function composite_electrostatic_diagnostics(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    species::AbstractVector,
) where {D,T}
    _ace_acquire(st)
    try
        source = _ace_ready(st, species)
        return _ace_diagnostics_ready(st, source)
    finally
        _ace_release(st)
    end
end
# Keyed on the source inventory so each branch reads only the fields that its
# boundary model actually defines.
function _ace_diagnostics_ready(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    source::_GaugedCompositeSource,
) where {D,T}
    return _ace_gauged_diagnostics_locked(st, source)
end
function _ace_diagnostics_ready(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    source::_AdaptiveCompositeSource,
) where {D,T}
    state = st._state
    state === nothing && throw(ArgumentError("call init! before adaptive composite diagnostics"))
    reaction, residual = _ace_residual(state, source)
    inventory = _ace_inventory(state, source)
    prescribed_flux = get(inventory, :prescribed_neumann_flux, zero(_CompositeQ))
    raw = _acq_raw_potential(state.operator, state.phi)
    flux = _ace_flux(state, raw)
    boundary = st.mesh.boundary
    net_wall_charge = _CompositeQ[reaction[i] + source.tail[i] for i in boundary]
    phase = _ace_phase(st)
    history =
        state.step_report === nothing ? _ace_retained_history(phase, st._history) :
        _ace_physical_history(st, state)
    K, U = _kinetic_energy_rational(state.species), _acq_energy(state.operator, state.phi)
    electrode_work = _ace_electrode_cumulative(phase, state)
    diagnostics = merge(
        _ace_phase(st; include_transition = false),
        (
            mesh = st.mesh,
            phi = st.phi,
            E_mean = _acq_means(state.operator, st.mesh, state.phi),
            nodal_source = source.total,
            inside_nodal_charge = source.inside,
            tail_nodal_charge = source.tail,
            background_nodal_charge = source.background,
            inventory = inventory,
            stratum_axes = Tuple(_acc_strata(Val(length(st.mesh.L)))),
            weak_gauss_residual = residual,
            free_conductor_charge = reaction[boundary],
            net_wall_charge = net_wall_charge,
            boundary_faces = flux.boundary_faces,
            interior_faces = flux.interior_faces,
            outward_boundary_flux = flux.outward,
            interior_normal_flux_jumps = flux.normal_jumps,
            physical_flux_reaction_defect = flux.total_outward + inventory.net_wall -
                                            prescribed_flux,
            kinetic_energy = K,
            field_energy = U,
            total_energy = K + U,
            accounting_defect = _ace_without_boundary_exchange(
                K + U - st.initial_energy - electrode_work - st.physical_defect - st.mesh_work,
                phase,
            ),
            solve_report = state.solve_report,
            last_step_report = state.step_report,
            last_physical_step = history,
            epoch_steps = st.step - st.epoch_start_step,
        ),
    )
    electrode = state.operator.electrode
    last_work =
        history === nothing ? state.last_electrode_work :
        get(history.state, :last_electrode_work, zero(_CompositeQ))
    if electrode !== nothing
        profile =
            st.electrode_corners === nothing ? (gradient = st.electrode_gradient,) :
            (corner_voltages = st.electrode_corners,)
        ledger = if _ace_dielectric_electrode(st)
            (
                dirichlet_lift_field_energy = electrode.field_energy,
                weighted_reaction_pairing = -state.electrode_voltage_energy,
                last_work = last_work,
                cumulative_work = electrode_work,
                regrid_reaction_change = phase.electrode_regrid_offset,
                dirichlet_lift_nodal_reaction = electrode.reaction[st.mesh.boundary],
            )
        else
            (
                vacuum_field_energy = electrode.field_energy,
                voltage_energy = state.electrode_voltage_energy,
                last_work = last_work,
                cumulative_work = electrode_work,
                vacuum_nodal_reaction = electrode.reaction[st.mesh.boundary],
            )
        end
        if state.operator.permittivity === nothing && haskey(phase, :electrode_regrid_offset)
            ledger = merge(ledger, (regrid_reaction_change = phase.electrode_regrid_offset,))
        end
        diagnostics = merge(diagnostics, (electrode = merge(profile, ledger),))
    elseif _ace_corner_series(st._boundary_series)
        ledger = (
            corner_voltages = nothing,
            voltage_energy = state.electrode_voltage_energy,
            last_work = last_work,
            cumulative_work = electrode_work,
            regrid_reaction_change = phase.electrode_regrid_offset,
        )
        diagnostics = merge(diagnostics, (electrode = ledger,))
    end
    epsilon = state.operator.permittivity
    seams = _ace_seam_fluxes(st.mesh, raw, epsilon)
    if any(st.mesh.periodic_axes)
        diagnostics = merge(
            diagnostics,
            (
                boundary = :mixed,
                periodic_axes = state.mesh.periodic_axes,
                seam_faces = collect(eachindex(state.mesh.seams)),
                seam_normal_flux_jumps = seams.electric,
                transport = state.transport,
            ),
        )
    end
    if any(st.mesh.neumann_axes)
        diagnostics = merge(diagnostics, _ace_neumann_traces(st, flux))
    end
    if epsilon !== nothing
        dielectric =
            _ace_dielectric_flux(st.mesh, epsilon, flux, seams, inventory.net_wall, prescribed_flux)
        diagnostics = merge(
            diagnostics,
            (;
                dielectric,
                physical_flux_reaction_defect = dielectric.displacement_flux_reaction_defect,
            ),
        )
    end
    return deepcopy(merge(diagnostics, _ace_boundary_transition_observation(st)))
end

function _ace_boundary_transition_observation(st)
    material = st._material_transition
    if material !== nothing
        state = st._state
        state === nothing && throw(
            ArgumentError("adaptive composite material transition requires a completed state"),
        )
        return (
            material_transition = (;
                time = material.before.global_time,
                step = material.before.global_step,
                material.before_permittivity,
                after_permittivity = state.operator.permittivity,
                material.report...,
            ),
        )
    end
    voltage = st._electrode_transition
    if voltage !== nothing
        return (
            electrode_transition = (;
                time = voltage.before.global_time,
                step = voltage.before.global_step,
                voltage.before_corners,
                after_corners = st.electrode_corners,
                voltage.report...,
            ),
        )
    end
    series = st._boundary_series
    if series !== nothing
        latest, regrid = series.latest, series.regrid
        if _ace_profile_series(series)
            regrid_profile =
                regrid === nothing ? nothing :
                (
                    transition_count = regrid.transition_count,
                    flux = regrid.flux,
                    corners = regrid.corners,
                    material = regrid.material,
                )
            profile = (;
                time = latest.time,
                step = latest.step,
                latest.before_flux,
                latest.after_flux,
                latest.before_corners,
                latest.after_corners,
                latest.before_material,
                latest.after_material,
                latest.report...,
                count = series.count,
                cumulative = _ace_series_totals(series),
                last_regrid_profile = regrid_profile,
            )
            if _ace_vacuum_series(series)
                marker = _ace_vacuum_transition_marker(series)
                profile = merge(profile, (first_vacuum_transition = marker,))
            end
            if _ace_corner_series(series)
                marker = _ace_corner_transition_marker(series)
                profile = merge(profile, (first_corner_transition = marker,))
            end
            return (profile_transition = profile,)
        end
        if _ace_material_series(series)
            last_regrid =
                regrid === nothing ? nothing :
                (transition_count = regrid.transition_count, material = regrid.material)
            return (
                material_transition = (;
                    time = latest.time,
                    step = latest.step,
                    latest.before_material,
                    latest.after_material,
                    latest.report...,
                    count = series.count,
                    cumulative = _ace_series_totals(series),
                    last_regrid_material = last_regrid,
                ),
            )
        end
        if _ace_composed_series(series)
            regrid_profile = if regrid === nothing
                nothing
            else
                (
                    transition_count = regrid.transition_count,
                    flux = regrid.flux,
                    corners = regrid.corners,
                )
            end
            return (
                boundary_transition = (;
                    time = latest.time,
                    step = latest.step,
                    latest.before_flux,
                    latest.after_flux,
                    latest.before_corners,
                    latest.after_corners,
                    latest.report...,
                    count = series.count,
                    cumulative = _ace_series_totals(series),
                    last_regrid_profile = regrid_profile,
                ),
            )
        end
        return (
            neumann_transition = (;
                time = latest.time,
                step = latest.step,
                latest.before_flux,
                latest.after_flux,
                latest.report...,
                count = series.count,
                cumulative = _ace_series_totals(series),
                last_regrid_profile = regrid === nothing ? nothing :
                                      (
                    transition_count = regrid.transition_count,
                    flux = regrid.flux,
                ),
            ),
        )
    end
    transition = st._neumann_transition
    transition === nothing && return (;)
    return (
        neumann_transition = (;
            time = transition.before.global_time,
            step = transition.before.global_step,
            before_flux = transition.before_flux,
            after_flux = st.neumann_flux,
            transition.report...,
        ),
    )
end

function _ace_neumann_traces(st, flux)
    mesh = st.mesh
    indices = findall(i -> mesh.neumann_axes[mesh.faces[i].axis], flux.boundary_faces)
    traces = (
        boundary = _camr_has_gauge(mesh) && !any(mesh.periodic_axes) ? :neumann : :mixed,
        periodic_axes = mesh.periodic_axes,
        neumann_axes = mesh.neumann_axes,
        neumann_boundary_faces = flux.boundary_faces[indices],
        neumann_outward_flux = flux.outward[indices],
    )
    profile = st.neumann_flux
    profile === nothing && return traces
    lengths = map(_exact_rational, mesh.L)
    prescribed = map(traces.neumann_boundary_faces) do index
        face = mesh.faces[index]
        side = iszero(face.left) ? 1 : 2
        values = _acq_neumann_face_values(profile[face.axis][side], face, lengths)
        return face.area * _acq_neumann_mean(values)
    end
    total = sum(prescribed)
    total == _acq_neumann_total(st._state.operator) || throw(
        ArgumentError("adaptive composite Neumann face integrals differ from the master load"),
    )
    displacement = flux.displacement_outward === nothing ? flux.outward : flux.displacement_outward
    return merge(
        traces,
        (
            neumann = (
                outward_density = profile,
                prescribed_face_flux = prescribed,
                represented_face_flux = displacement[indices],
                master_load = st._state.operator.neumann_load,
                total_prescribed_flux = total,
            ),
        ),
    )
end

function _ace_gauged_diagnostics_locked(st::AdaptiveCompositeElectrostaticPIC{D}, source) where {D}
    state, mesh = st._state, st.mesh
    residual, _ = _acq_residual(state.operator, state.phi, source.total)
    raw = _acq_raw_potential(state.operator, state.phi)
    interior = _ace_flux(state, raw)
    epsilon = state.operator.permittivity
    seams = _ace_seam_fluxes(mesh, raw, epsilon)
    phase = _ace_phase(st)
    history =
        state.step_report === nothing ? _ace_retained_history(phase, st._history) :
        _ace_physical_history(st, state)
    K, U = _kinetic_energy_rational(state.species), _acq_energy(state.operator, state.phi)
    mean_field =
        _acq_box_field(mesh, raw, ntuple(_ -> zero(_CompositeQ), D), map(_exact_rational, mesh.L))
    all(d -> !mesh.periodic_axes[d] || iszero(mean_field[d]), 1:D) ||
        throw(ArgumentError("periodic gradient has a nonzero original mean on a wrapped axis"))
    mean_receipt =
        mesh.periodic ? (harmonic_mean_field = mean_field,) :
        (volume_mean_electric_field = mean_field,)
    harmonic_work = get(phase, :harmonic_work, zero(_CompositeQ))
    diagnostics = merge(
        _ace_phase(st; include_transition = false),
        (;
            boundary = :periodic,
            mesh = mesh,
            phi = st.phi,
            E_mean = _acq_means(state.operator, mesh, state.phi),
            nodal_source = source.total,
            particle_nodal_charge = source.particle,
            background_nodal_charge = source.background,
            background_density = state.background_density,
            inventory = _ace_inventory(state, source),
            full_gauss_residual = residual,
            gauge_master = mesh.gauge,
            gauge_residual = residual[mesh.gauge],
            mean_receipt...,
            interior_faces = interior.interior_faces,
            interior_normal_flux_jumps = interior.normal_jumps,
            seam_faces = collect(eachindex(mesh.seams)),
            seam_normal_flux_jumps = seams.electric,
            kinetic_energy = K,
            field_energy = U,
            total_energy = K + U,
            accounting_defect = _ace_without_boundary_exchange(
                K + U - st.initial_energy - harmonic_work - st.physical_defect - st.mesh_work,
                phase,
            ),
            solve_report = state.solve_report,
            last_step_report = state.step_report,
            transport = state.transport,
            last_physical_step = history,
            epoch_steps = st.step - st.epoch_start_step,
        ),
    )
    if _ace_harmonic_active(st)
        harmonic = _ace_harmonic_observation(st, state, history, mean_field)
        diagnostics = merge(diagnostics, (; harmonic))
    end
    if any(mesh.neumann_axes)
        diagnostics = merge(diagnostics, _ace_neumann_traces(st, interior))
    end
    if epsilon !== nothing
        dielectric = _ace_dielectric_flux(
            mesh,
            epsilon,
            interior,
            seams,
            zero(_CompositeQ),
            _acq_neumann_total(state.operator),
        )
        diagnostics = merge(diagnostics, (; dielectric))
    end
    return deepcopy(merge(diagnostics, _ace_boundary_transition_observation(st)))
end

# The field energy U stays the self-field energy. The uniform part adds
# |E_h|^2 V/2, and its cross term V E_h . mean(-grad phi) vanishes
# because E_h lives on wrapped axes, whose mean self-field is checked to be 0.
function _ace_harmonic_observation(
    st::AdaptiveCompositeElectrostaticPIC{D},
    state,
    history,
    mean_field,
) where {D}
    source_time = _ace_harmonic_source_time(st)
    field = _ace_harmonic_at(st.harmonic_field, source_time)
    volume = prod(_exact_rational, st.mesh.L)
    cross = volume * sum(d -> field[d] * mean_field[d], 1:D; init = zero(_CompositeQ))
    iszero(cross) ||
        throw(ArgumentError("prescribed harmonic field has a nonzero self-field cross energy"))
    last_work = if state.step_report !== nothing
        _ace_harmonic_path_work(st, state.species, state.transport, state.step_report)
    elseif history !== nothing
        payload = history.state
        _ace_harmonic_path_work(
            st,
            payload.species,
            get(payload, :transport, nothing),
            payload.last_step_report,
        )
    else
        zero(_CompositeQ)
    end
    profile = st.harmonic_field isa _ACEHarmonicProfile
    diagnostic = (
        field = profile ? field : st.harmonic_field,
        field_energy = volume * sum(abs2, field) / 2,
        cross_energy = cross,
        last_work = last_work,
        cumulative_work = st._harmonic_work,
    )
    return profile ? (; diagnostic..., source_time) : diagnostic
end
