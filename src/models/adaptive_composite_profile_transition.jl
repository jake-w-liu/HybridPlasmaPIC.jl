const _AceVacuumTransitionMarker = @NamedTuple{count::Int, vacuum_after::Bool}
const _AceCornerTransitionMarker = @NamedTuple{count::Int, fallback_after::Bool}

_ace_crosses_corner_fallback(before, after) = (before === nothing) != (after === nothing)
_ace_corner_fallback_supported(st) =
    !_camr_has_gauge(st.mesh) && !isempty(st.mesh.boundary) && all(iszero, st.electrode_gradient)

function _ace_corner_transition_marker(series)
    marker = series.first_corner_transition
    marker isa _AceCornerTransitionMarker &&
        series.count isa Int &&
        1 <= marker.count <= series.count ||
        throw(ArgumentError("adaptive composite first corner transition differs from its epoch"))
    return marker
end

function _ace_corner_profile_phase(marker, corners, count)
    if count <= marker.count
        expected_fallback = count == marker.count ? marker.fallback_after : !marker.fallback_after
        (corners === nothing) == expected_fallback || throw(
            ArgumentError("adaptive composite corner witness differs from the first crossing"),
        )
    end
    return nothing
end

function _ace_vacuum_transition_marker(series)
    marker = series.first_vacuum_transition
    marker isa _AceVacuumTransitionMarker &&
        series.count isa Int &&
        1 <= marker.count <= series.count ||
        throw(ArgumentError("adaptive composite first vacuum transition differs from its epoch"))
    return marker
end

function _ace_vacuum_material_phase(marker, material, count)
    if count <= marker.count
        expected_vacuum = count == marker.count ? marker.vacuum_after : !marker.vacuum_after
        (material === nothing) == expected_vacuum || throw(
            ArgumentError("adaptive composite vacuum witness differs from the first crossing"),
        )
    end
    return nothing
end

function _ace_profile_history(st, old, count)
    history = if _ace_has_material_history(st)
        _ace_material_history(st, old, count)
    else
        _ace_series_history(st, old, count; composed = true)
    end
    history === nothing && return nothing
    witness = merge(
        history,
        (
            material = get(
                history,
                :material,
                get(st._configuration, :dielectric_regions, nothing),
            ),
            electrode_corners = get(history, :electrode_corners, st.electrode_corners),
        ),
    )
    values = map(k -> getproperty(witness, k), _ACE_PROFILE_HISTORY_FIELDS)
    return deepcopy(NamedTuple{_ACE_PROFILE_HISTORY_FIELDS}(values))
end

function _ace_profile_admission(st)
    existing = st._boundary_series
    legacy =
        st._material_transition === nothing ? _ace_legacy_boundary(st) : st._material_transition
    count = existing === nothing ? Int(legacy !== nothing) : existing.count
    folded =
        existing === nothing ? (legacy === nothing ? (;) : legacy.report) :
        _ace_series_totals(existing)
    values = map(k -> get(folded, k, zero(_CompositeQ)), _ACE_PROFILE_FOLD)
    prefix = NamedTuple{_ACE_PROFILE_FOLD}(values)
    regrid = existing === nothing ? st._regrid_witness : existing.regrid
    if !iszero(st.regrid_count)
        regrid isa NamedTuple && regrid.before !== nothing || throw(
            ArgumentError(
                "adaptive composite profile history requires the original remesh field evidence",
            ),
        )
        witness = merge(
            regrid,
            (
                material = get(
                    regrid,
                    :material,
                    get(st._configuration, :dielectric_regions, nothing),
                ),
                corners = get(regrid, :corners, st.electrode_corners),
            ),
        )
        regrid = deepcopy(
            NamedTuple{_ACE_PROFILE_SERIES_REGRID_FIELDS}(
                map(k -> getproperty(witness, k), _ACE_PROFILE_SERIES_REGRID_FIELDS),
            ),
        )
    end
    return count, prefix, regrid
end

function _ace_set_profile_series!(
    st::AdaptiveCompositeElectrostaticPIC{D,T},
    species,
    oldsource,
    material,
    flux,
    corners,
) where {D,T}
    previous_series = st._boundary_series
    crossing_vacuum = (st._material === nothing) != (material === nothing)
    vacuum_history = _ace_vacuum_series(previous_series)
    crossing_corners = _ace_crosses_corner_fallback(st.electrode_corners, corners)
    corner_history = _ace_corner_series(previous_series)
    if crossing_corners
        _ace_corner_fallback_supported(st) || throw(
            ArgumentError("adaptive composite corner activation requires a grounded fallback"),
        )
    end
    vacuum_history ||
        crossing_vacuum ||
        corner_history ||
        crossing_corners ||
        st._material !== nothing ||
        throw(
            ArgumentError(
                "adaptive composite coupled material history requires a dielectric exchange",
            ),
        )
    if _camr_has_gauge(st.mesh)
        _acq_neumann_total(st.mesh, flux) == _acq_neumann_total(st.mesh, st.neumann_flux) ||
            throw(ArgumentError("gauged profile change must preserve total outward displacement"))
    end
    count, prefix, regrid = _ace_profile_admission(st)
    next_count = Base.checked_add(count, 1)
    old = st._state::_AdaptiveCompositePhysical{D,T}
    operator = _ace_operator(st, st.mesh, flux; corners, material)
    private = _ace_copy(old.species, Val(D), T)
    state, source = _ace_physical(st, st.mesh, private; flux, operator)
    source.total == oldsource.total ||
        throw(ArgumentError("adaptive composite profile change altered the volume source"))

    configuration = _ace_configuration(st, flux; corners, permittivity_regions = material)
    latest = (
        time = st.time,
        step = st.step,
        last_dt = st.last_dt,
        regrid_count = st.regrid_count,
        before_flux = deepcopy(st.neumann_flux),
        after_flux = deepcopy(flux),
        before = _ace_physical_payload(old, st; step_receipt = false),
        after_phi = copy(state.phi),
        after_solve_report = deepcopy(state.solve_report),
        report = _ace_material_work(old, state, source; composed = true),
        before_material = deepcopy(get(st._configuration, :dielectric_regions, nothing)),
        after_material = deepcopy(get(configuration, :dielectric_regions, nothing)),
        before_corners = st.electrode_corners,
        after_corners = corners,
    )
    series = (; count = next_count, prefix, latest, regrid)
    if vacuum_history
        series = merge(
            series,
            (first_vacuum_transition = _ace_vacuum_transition_marker(previous_series),),
        )
    elseif crossing_vacuum
        marker = (count = next_count, vacuum_after = material === nothing)
        series = merge(series, (first_vacuum_transition = marker,))
    end
    if corner_history
        series = merge(
            series,
            (first_corner_transition = _ace_corner_transition_marker(previous_series),),
        )
    elseif crossing_corners
        marker = (count = next_count, fallback_after = corners === nothing)
        series = merge(series, (first_corner_transition = marker,))
    end
    history = _ace_profile_history(st, old, count)
    phase = _ace_phase(st; include_transition = false)
    if _ace_vacuum_series(series) || _ace_corner_series(series)
        # Keep the original voltage reference and remesh offset even when
        # the current reference has changed to the vacuum or grounded form.
        phase = _ace_with_electrode_phase(
            st,
            phase,
            st._initial_electrode_voltage_energy,
            st._electrode_regrid_offset;
            vacuum_history = _ace_vacuum_series(series),
            corner_history = _ace_corner_series(series),
        )
    end
    phase = merge(
        phase,
        (epoch_start_time = st.time, epoch_start_step = st.step, profile_series = series),
    )
    phi = copy(state.phi)
    _ace_physical_values(st, state, source; flux, corners)
    _ace_phase_check(
        st,
        state,
        history,
        phase;
        source,
        flux,
        corners,
        material_regions = get(configuration, :dielectric_regions, nothing),
    )
    _ace_prepared(st, state, species, phi, history; series)
    st._material, st.neumann_flux, st.electrode_corners, st._configuration =
        material, flux, corners, configuration
    return _ace_publish!(st, state, phi, st._owners, st._components, st._counts, history, phase)
end
