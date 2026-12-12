const _ELECTRON_CELL_DRAG_CHECKPOINT_FIELDS = (
    :integrator,
    :schema_version,
    :configuration,
    :mass,
    :velocity,
    :thermal_energy,
    :species,
    :time,
    :step,
    :last,
    :total,
)

_electron_cell_base_configuration(st) = (
    n = st.grid.n,
    lengths = st.grid.L,
    dx = st.grid.dx,
    interval = st.dt,
    rates = st.relaxation_rates,
    factors = st._species_factors,
    policy = :periodic_collision_cell_ordered_symmetric_v1,
)

_electron_cell_schema(st) = iszero(st.ion_heat_fraction) ? 1 : 2

function _electron_cell_configuration(st)
    base = _electron_cell_base_configuration(st)
    iszero(st.ion_heat_fraction) && return base
    return merge(
        base,
        (
            ion_heat_fraction = st.ion_heat_fraction,
            ion_heat_policy = :rescale_or_heaviest_counterstream_v1,
        ),
    )
end

function _electron_cell_snapshot_locked(st, species)
    _electron_cell_binding(st, species)
    _electron_cell_phase(st, st.time, st.step, st._last, st._total)
    return deepcopy((
        integrator = :electron_ion_cell_drag,
        schema_version = _electron_cell_schema(st),
        configuration = _electron_cell_configuration(st),
        mass = st.mass,
        velocity = st.velocity,
        thermal_energy = st.thermal_energy,
        species = [_checkpoint_particle_state(ps) for ps in species],
        time = st.time,
        step = st.step,
        last = st._last,
        total = st._total,
    ))
end

function _checkpoint_state(st::ElectronIonCellDrag, species::AbstractVector)
    _electron_cell_acquire(st)
    try
        return _electron_cell_snapshot_locked(st, species)
    finally
        st._busy[] = false
    end
end

function _electron_cell_checkpoint_data(saved, st::ElectronIonCellDrag{D,T}) where {D,T}
    _electron_cell_mode(T)
    _validate_checkpoint_container(saved, _ELECTRON_CELL_DRAG_CHECKPOINT_FIELDS)
    keys(saved) == _ELECTRON_CELL_DRAG_CHECKPOINT_FIELDS &&
        saved.integrator === :electron_ion_cell_drag &&
        saved.schema_version === _electron_cell_schema(st) ||
        throw(ArgumentError("electron cell drag checkpoint keys or schema differ"))
    expected = _electron_cell_configuration(st)
    typeof(saved.configuration) === typeof(expected) && isequal(saved.configuration, expected) ||
        throw(ArgumentError("electron cell drag checkpoint configuration differs"))
    saved.mass isa Array{T,D} &&
        saved.velocity isa NTuple{3,Array{T,D}} &&
        saved.thermal_energy isa Array{T,D} &&
        isequal(saved.mass, st._mass_binding) ||
        throw(ArgumentError("electron cell drag saved field precision or mass differs"))
    _electron_cell_fields(st.grid, saved.mass, saved.velocity, saved.thermal_energy)
    _electron_cell_phase(st, saved.time, saved.step, saved.last, saved.total)
    isequal(saved.time, _fixed_step_replayed_time(st.dt, saved.step)) ||
        throw(ArgumentError("electron cell drag checkpoint clock differs from fixed-step replay"))
    saved.species isa Vector && length(saved.species) == length(st._species_factors) ||
        throw(ArgumentError("electron cell drag checkpoint population layout differs"))
    arrays = Any[
        saved.mass,
        saved.velocity...,
        saved.thermal_energy,
        saved.last.heating,
        saved.total.heating,
    ]
    populations = _ElectrostaticHostParticle{D,T}[]
    for (record, factors) in zip(saved.species, st._species_factors)
        ps = _checkpoint_species(record, Val(D), T)
        ps isa _ElectrostaticHostParticle{D,T} && isequal((ps.q, ps.m), factors) || throw(
            ArgumentError(
                "electron cell drag checkpoint requires ordinary ion storage and fixed q/m",
            ),
        )
        push!(populations, ps)
        append!(arrays, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
    end
    _electron_cell_independent(arrays)
    _electron_cell_species(st.grid, populations)
    return arrays
end

function _validate_checkpoint_state(saved, st::ElectronIonCellDrag)
    _electron_cell_checkpoint_data(saved, st)
    return nothing
end

function _electron_cell_restore_locked!(st, species, saved)
    _electron_cell_binding(st, species; values = false)
    arrays = _electron_cell_checkpoint_data(saved, st)
    destinations = _electron_cell_arrays(st, species)
    for incoming in arrays, destination in destinations
        _particle_arrays_mightalias(incoming, destination) &&
            throw(ArgumentError("electron cell drag incoming checkpoint aliases live storage"))
    end
    copy_state = deepcopy(saved)
    for (ps, source) in zip(species, copy_state.species)
        count = length(source.weight)
        _validate_checkpoint_destination(ps, count)
        for array in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
            length(array) == count || sizehint!(array, count)
        end
    end
    for (ps, source) in zip(species, copy_state.species)
        _restore_checkpoint_particles!(ps, source)
    end
    foreach(copyto!, st.velocity, copy_state.velocity)
    copyto!(st.thermal_energy, copy_state.thermal_energy)
    st.time, st.step = copy_state.time, copy_state.step
    st._last, st._total = copy_state.last, copy_state.total
    return st
end

function _restore_checkpoint_state!(st::ElectronIonCellDrag, species::AbstractVector, saved)
    _electron_cell_acquire(st)
    try
        return _electron_cell_restore_locked!(st, species, saved)
    finally
        st._busy[] = false
    end
end

function save_checkpoint(path::AbstractString, st::ElectronIonCellDrag, species::AbstractVector)
    _electron_cell_acquire(st)
    try
        return _save_checkpoint(path, st, _electron_cell_snapshot_locked(st, species))
    finally
        st._busy[] = false
    end
end

function load_checkpoint!(st::ElectronIonCellDrag, species::AbstractVector, path::AbstractString)
    _electron_cell_acquire(st)
    try
        return _electron_cell_restore_locked!(st, species, deserialize(path))
    finally
        st._busy[] = false
    end
end

function archive_run(
    path::AbstractString,
    st::ElectronIonCellDrag,
    species::AbstractVector;
    kwargs...,
)
    _electron_cell_acquire(st)
    try
        return _archive_run(path, st, _electron_cell_snapshot_locked(st, species); kwargs...)
    finally
        st._busy[] = false
    end
end

function load_archive!(st::ElectronIonCellDrag, species::AbstractVector, path::AbstractString)
    _electron_cell_acquire(st)
    try
        return _electron_cell_restore_locked!(st, species, load_run(path).state)
    finally
        st._busy[] = false
    end
end
