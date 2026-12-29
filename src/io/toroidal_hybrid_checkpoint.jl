const _TG_KEYS = (
    :integrator,
    :schema,
    :phase,
    :configuration,
    :state,
    :opening,
    :time,
    :step,
    :last_dt,
    :opening_time,
)

function _tg_phase(schema)
    schema == 1 && return :cartesian_ions_edge_potential_rk4
    schema == 2 && return :cartesian_ions_edge_potential_pec_rk4
    schema == 3 && return :cartesian_ions_edge_potential_volume_rk4
    return :cartesian_ions_edge_potential_meridian_rk4
end

function _tg_replay(st::ToroidalHybridPIC{T}, metrics, s) where {T}
    _validate_checkpoint_container(s, _TG_KEYS)
    keys(s) == _TG_KEYS &&
        s.integrator === :toroidal_grid_hybrid &&
        s.schema isa Int &&
        1 <= s.schema <= _TG_SCHEMA &&
        s.phase === _tg_phase(s.schema) ||
        throw(ArgumentError("toroidal hybrid checkpoint schema or phase differs"))
    typeof(s.configuration) === typeof(st.configuration) &&
        isequal(s.configuration, st.configuration) ||
        throw(ArgumentError("toroidal hybrid checkpoint grid, model or inventory differs"))
    _tg_check_clock(s, T)
    _tg_validate_state(st.mesh, st.configuration, s.state)
    if iszero(s.step)
        _tg_endpoint(st.mesh, metrics, st.configuration, s.state)
    else
        opening = s.opening
        _tg_validate_state(st.mesh, st.configuration, opening)
        _particle_arrays_overlap((
            opening.x,
            opening.v,
            opening.potential...,
            s.state.x,
            s.state.v,
            s.state.potential...,
        )) && throw(ArgumentError("toroidal hybrid checkpoint aliases the opening state"))
        replay = _tg_rk4(st.mesh, metrics, st.configuration, opening, s.last_dt, s.schema)
        isequal(replay, s.state) ||
            throw(ArgumentError("toroidal hybrid checkpoint differs from the replayed step"))
        # An old trajectory must also admit the new endpoint fields.
        s.schema < _TG_SCHEMA && _tg_endpoint(st.mesh, metrics, st.configuration, s.state)
    end
    return nothing
end

function _tg_record(st, metrics)
    # A save before the next accepted step retains the previous step's
    # replay law. New diagnostics and steps use the current field and particle maps.
    schema = st._opening_schema
    record = (;
        integrator = :toroidal_grid_hybrid,
        schema,
        phase = _tg_phase(schema),
        st.configuration,
        st.state,
        st.opening,
        st.time,
        st.step,
        st.last_dt,
        st.opening_time,
    )
    _tg_replay(st, metrics, record)
    return deepcopy(record)
end

function _validate_checkpoint_state(s, st::ToroidalHybridPIC)
    return _tg_operation(st) do metrics
        _tg_replay(st, metrics, s)
    end
end

function _tg_restore!(st, s)
    return _tg_operation(st) do metrics
        _tg_replay(st, metrics, s)
        _tg_publish!(
            st,
            deepcopy(s.state),
            deepcopy(s.opening),
            s.opening_time,
            s.time,
            s.step,
            s.last_dt,
            iszero(s.step) ? _TG_SCHEMA : s.schema,
        )
    end
end

function save_checkpoint(path::AbstractString, st::ToroidalHybridPIC)
    return _tg_operation(st) do metrics
        _atomic_serialize(path, _tg_record(st, metrics))
    end
end

load_checkpoint!(st::ToroidalHybridPIC, path::AbstractString) = _tg_restore!(st, deserialize(path))

function archive_run(
    path::AbstractString,
    st::ToroidalHybridPIC;
    rng_seed::Integer = 0,
    normalization::AbstractString = "cold Hall hybrid in coherent electromagnetic units",
    filter_desc::AbstractString = "",
    boundary_desc::AbstractString = "stationary PEC, contained Cartesian ion paths",
    diagnostic_desc::AbstractString = "",
    rank_layout::AbstractString = "",
)
    return _tg_operation(st) do metrics
        record = _tg_record(st, metrics)
        meta = capture_metadata(;
            rng_seed,
            normalization,
            filter_desc,
            boundary_desc,
            diagnostic_desc,
            rank_layout,
        )
        save_run(path, record, meta)
    end
end

load_archive!(st::ToroidalHybridPIC, path::AbstractString) = _tg_restore!(st, load_run(path).state)
