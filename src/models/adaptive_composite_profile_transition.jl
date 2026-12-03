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
            material = get(history, :material, st._configuration.dielectric_regions),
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
    regrid = existing === nothing ? nothing : existing.regrid
    if !iszero(st.regrid_count)
        regrid isa NamedTuple && regrid.before !== nothing || throw(
            ArgumentError(
                "adaptive composite profile history requires the original remesh field evidence",
            ),
        )
        witness = merge(
            regrid,
            (
                material = get(regrid, :material, st._configuration.dielectric_regions),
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
    st._material !== nothing && material !== nothing || throw(
        ArgumentError("adaptive composite coupled profiles require active dielectric material"),
    )
    (
        isequal(corners, st.electrode_corners) ||
        (corners !== nothing && st.electrode_corners !== nothing)
    ) || throw(ArgumentError("adaptive composite voltage change needs two active corner profiles"))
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
        before_material = deepcopy(st._configuration.dielectric_regions),
        after_material = deepcopy(configuration.dielectric_regions),
        before_corners = st.electrode_corners,
        after_corners = corners,
    )
    series = (; count = next_count, prefix, latest, regrid)
    history = _ace_profile_history(st, old, count)
    phase = merge(
        _ace_phase(st; include_transition = false),
        (epoch_start_time = st.time, epoch_start_step = st.step, profile_series = series),
    )
    phi = copy(state.phi)
    _ace_physical_values(st, state, source; flux)
    _ace_phase_check(
        st,
        state,
        history,
        phase;
        source,
        flux,
        corners,
        material_regions = configuration.dielectric_regions,
    )
    _ace_prepared(st, state, species, phi, history; series)
    st._material, st.neumann_flux, st.electrode_corners, st._configuration =
        material, flux, corners, configuration
    return _ace_publish!(st, state, phi, st._owners, st._components, st._counts, history, phase)
end
