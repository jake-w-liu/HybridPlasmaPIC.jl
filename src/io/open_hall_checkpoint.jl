# Complete synchronous open-Hall state. Plans, projection work and trial history
# remain private; no saved physical field or source is reconstructed on restore.
const _OPEN_HALL_CHECKPOINT_FIELDS = (
    :integrator,
    :schema,
    :configuration,
    :phase,
    :initialized,
    :species,
    :fields,
    :floor_count,
    :time,
    :step,
    :last_dt,
    :source,
    :rng,
    :rng_algorithm,
    :runtime,
    :last_report,
)

function _open_hall_base_checkpoint_schema(st)
    st.thermal === nothing && return 1
    conduction = _open_hall_conduction(st)
    bath = _open_hall_electron_bath(st)
    _open_hall_has_finite_bath(bath) && return 21
    _open_hall_limited_conduction(conduction) && return 19
    _open_hall_has_relaxing_bath(bath) && return 17
    _open_hall_has_affine_heat(bath) && return 15
    _open_hall_aligned_conduction(conduction) && return 7
    _open_hall_directional_conduction(conduction) && return 6
    bath === nothing || return _open_hall_has_prescribed_heat(bath) ? 5 : 4
    return conduction === nothing ? 2 : 3
end

function _open_hall_checkpoint_schema(st)
    schema = _open_hall_base_checkpoint_schema(st)
    # TSC uses the corresponding thermal layouts under distinct policy IDs.
    shape_schema = st.shape isa TSC ? schema + (schema >= 15 ? 1 : 7) : schema
    # The existing wall, bath and donor policies occupy the low eleven bits.
    st.shape isa PCS && (shape_schema += 2048)
    _particle_stored_zero(st.model.de2) || (shape_schema += 8192)
    _particle_stored_zero(st.model.η) || (shape_schema += 32768)
    _open_hall_friction(st) === nothing || (shape_schema += 65536)
    st.ion_boundary === nothing || (shape_schema += 128)
    _open_hall_faces(st) === nothing || (shape_schema += 131072)
    _open_hall_projected_ohmic(_open_hall_inertia(st)) && (shape_schema += 262144)
    st.work.hall.pressure_force === :enthalpy_gradient && (shape_schema += 524288)
    st.ion_boundary isa _OpenHallPartialIonBoundary && (shape_schema += 4096)
    st.ion_boundary isa _OpenHallSheathIonBoundary && (shape_schema += 16384)
    _open_hall_donor_saturation(_open_hall_conduction(st)) === nothing || (shape_schema += 256)
    if _open_hall_multidim_donor(st) !== nothing
        tensor = _open_hall_conduction(st) isa _OpenHallMultidimTensorConduction
        return shape_schema + (tensor ? 1536 : 512)
    end
    _open_hall_planar_donor(st) === nothing || return shape_schema + 64
    return _open_hall_thermostat(st) === nothing ? shape_schema : shape_schema + 32
end

function _open_hall_checkpoint_fields(st)
    schema = _open_hall_base_checkpoint_schema(st)
    if schema == 1
        return _open_hall_inertia(st) === nothing ? _OPEN_HALL_CHECKPOINT_FIELDS :
               (_OPEN_HALL_CHECKPOINT_FIELDS..., :inertia_witness)
    end
    fields =
        schema == 2 ? (_OPEN_HALL_CHECKPOINT_FIELDS..., :thermal_history) :
        (_OPEN_HALL_CHECKPOINT_FIELDS..., :thermal_history, :conduction_history)
    _open_hall_electron_bath(st) === nothing || (fields = (fields..., :bath_history))
    _open_hall_thermostat(st) === nothing || (fields = (fields..., :thermostat_history))
    witness = _open_hall_checkpoint_donor_key(st)
    return witness === nothing ? fields : (fields..., witness)
end

function _open_hall_checkpoint_donor_key(st)
    _open_hall_multidim_donor(st) === nothing || return :multidim_pressure_witness
    _open_hall_planar_donor(st) === nothing || return :planar_pressure_witness
    return nothing
end

function _open_hall_saved_donor_witness(st, s)
    key = _open_hall_checkpoint_donor_key(st)
    return key === nothing ? nothing : getproperty(s, key)
end

function _open_hall_checkpoint_keys(s, required)
    _validate_checkpoint_container(s, required)
    length(keys(s)) == length(required) ||
        throw(ArgumentError("open Hall checkpoint contains unsupported fields"))
    return nothing
end

_open_hall_checkpoint_source_arrays(source) = (
    source.alpha,
    source.next_index,
    source.initial_next_index,
    source.initial_totals,
    source.births,
    source.exits,
    source.last_births,
    source.last_exits,
    _open_hall_ion_wall_arrays(get(source, :ion_wall, nothing))...,
)

function _open_hall_checkpoint_rng_metadata(st, s)
    # Register incoming state and both destination streams before checking only
    # opaque stock metadata. Registering the whole RNG as metadata against its
    # own recurrence buffers would reject every valid MersenneTwister.
    if s.rng === st.rng || s.rng === st.rng_candidate
        throw(ArgumentError("open Hall checkpoint RNG must be detached from destination streams"))
    end
    _validate_checkpoint_configuration_registered(
        _collisional_rng_metadata(s.rng),
    ) do remember, backing, owned
        _open_hall_register_owned!(remember, backing, owned, st)
        thermal = get(s, :thermal_history, nothing)
        conduction = get(s, :conduction_history, nothing)
        bath = get(s, :bath_history, nothing)
        thermostat = get(s, :thermostat_history, nothing)
        planar_witness = _open_hall_saved_donor_witness(st, s)
        for value in (
            s.species,
            s.fields,
            s.source,
            s.last_report,
            thermal,
            conduction,
            bath,
            thermostat,
            planar_witness,
            get(s, :inertia_witness, nothing),
            _collisional_rng_buffers(s.rng),
        )
            _visit_checkpoint_objects(remember, value; backing)
        end
    end
    return nothing
end

# Resistive and inertial checkpoints already carry the opening moments and B
# for field replay. They also determine both ends of the electron enthalpy
# estimate. Reverse the ion kick and boundary exchange to recover the kinetic
# contribution without reconstructing any trajectories.
function _open_hall_checkpoint_energy(st, fields, kinetic, report, witness)
    logs = witness === nothing ? nothing : empty(st.work.electron_energy.logs)
    after = _open_hall_energy_parts(st, fields, kinetic)
    _open_hall_parts_energy(st, after, logs) == report.energy_after ||
        throw(ArgumentError("open Hall checkpoint endpoint energy differs from its report"))
    witness === nothing && return nothing

    prior = kinetic - report.kick_energy - report.event_energy
    prior >= 0 || throw(ArgumentError("open Hall opening kinetic energy cannot be negative"))
    B, n, ui = witness.opening_magnetic, witness.opening_density, witness.opening_velocity
    hall = st.work.hall
    _mixed_hall_electric!(B, n, ui, _open_hall_ideal_model(st), st.op, hall)
    opening = (; B, n, ui, hall.pe, hall.J, hall.ninv)
    _open_hall_grid_charge(st, opening) == report.grid_charge_before ||
        throw(ArgumentError("open Hall opening grid charge differs from its report"))
    before = _open_hall_energy_parts(st, opening, prior)
    _open_hall_parts_energy(st, before, logs) == report.energy_before &&
        _open_hall_parts_energy_change(st, before, after, logs) == report.energy_change ||
        throw(ArgumentError("open Hall opening energy or change differs from its report"))
    enthalpy = _open_hall_enthalpy_interval(st, opening, fields, report.dt, logs)
    enthalpy == report.electron_enthalpy ||
        throw(ArgumentError("open Hall boundary enthalpy differs from its report"))
    return nothing
end

# The v1 endpoint used the rounded difference of two bulk fluxes. V2
# suppressed it when all slips against the rounded totals vanished.
# Replay the writer's field and keep the corrected moments for commit.
function _open_hall_legacy_fields!(st, fields, policy)
    inertia = _open_hall_inertia(st)
    w = inertia.friction.trial
    corrected = map(copy, w.field)
    try
        for I in _open_hall_interior(st.op)
            n = zero(eltype(w.share))
            for density in w.density
                n += density[I]
            end
            Γ = _vector_at(w.current, I)
            moved = (zero(n), zero(n), zero(n))
            v2 = policy === _OPEN_HALL_ROUNDED_FRICTION_POLICY
            common = (v2, v2, v2)
            for (ratio, density, flux) in zip(w.ratio, w.density, w.flux)
                f = _vector_at(flux, I)
                moved = moved .+ ratio .* f
                if v2
                    common = common .& iszero.(_species_slip(n, f, density[I], Γ))
                end
            end
            for c = 1:3
                drag = inertia.resistivity * (w.share[I] * moved[c] - Γ[c])
                w.field[c][I] = common[c] ? zero(n) : drag
            end
        end
        _open_hall_complete_fields!(st, fields)
    finally
        foreach(copyto!, w.field, corrected)
    end
    return nothing
end

# Totals alone allow equal counterstreaming beams to exchange their face
# labels. A nonzero-weight ion crosses with a strictly signed normal speed.
# A single ion or a wholly cold source has zero velocity variance.
function _open_hall_checkpoint_stream(event, side, source)
    iszero(event.mass) && return nothing
    inward = side == 1 ? 1 : -1
    direction = source === nothing ? -inward : inward
    direction * event.momentum[1] > 0 ||
        throw(ArgumentError("open Hall checkpoint ion momentum has the wrong face direction"))
    cold = false
    if source !== nothing
        velocity = (inward * source.drift, source.tangent_drift...)
        spreads = (source.spread, source.tangent_spread...)
        for j = 1:3
            if iszero(spreads[j])
                event.momentum[j] == event.mass * _exact_rational(velocity[j]) ||
                    throw(ArgumentError("open Hall checkpoint cold source momentum differs"))
            end
        end
        cold = all(iszero, spreads)
    end
    if cold || isone(event.count)
        sum(abs2, event.momentum) == 2 * event.mass * event.kinetic ||
            throw(ArgumentError("open Hall checkpoint single-speed exchange has excess energy"))
    end
    return nothing
end

# The previous and latest intervals must each be possible. Their sum
# inherits these linear face constraints. A partial removal changes the
# retained mass and charge but only a whole-record exit changes the count.
function _open_hall_checkpoint_inventory(st, source, retained)
    history = get(source, :ion_wall, nothing)
    wall = history === nothing ? nothing : history.cumulative
    for s in eachindex(retained)
        rows = (2s-1):(2s)
        for side = 1:2
            i = rows[side]
            born, gone = source.last_births[i], source.last_exits[i]
            earlier = _open_hall_exchange_add(source.births[i], born, -1)
            escaped = _open_hall_exchange_add(source.exits[i], gone, -1)
            record = st.sources[s][side]
            _open_hall_checkpoint_stream(born, side, record)
            _open_hall_checkpoint_stream(earlier, side, record)
            _open_hall_checkpoint_stream(gone, side, nothing)
            _open_hall_checkpoint_stream(escaped, side, nothing)
        end
        supplied = source.initial_totals[s]
        exits = _OpenHallExchange()
        for i in rows
            supplied = _open_hall_exchange_add(supplied, source.births[i])
            exits = _open_hall_exchange_add(exits, source.exits[i])
        end
        loss = _open_hall_wall_loss(exits, wall, rows)
        now = retained[s]
        supplied.count == now.count + loss.count &&
            supplied.mass == now.mass + loss.mass &&
            supplied.charge == now.charge + loss.charge ||
            throw(ArgumentError("open Hall checkpoint species inventory does not balance"))
    end
    return nothing
end

function _open_hall_checkpoint_data(s, st::OpenHallHybrid{D,T}) where {D,T}
    # Existing values/phase/counts/RNG metadata are replaceable; fixed ordinary
    # storage, object identities, policy and stock copy destinations are not.
    _open_hall_binding(st, st.owners; values = false, counts = false)
    _open_hall_checkpoint_keys(s, _open_hall_checkpoint_fields(st))
    s.integrator === :open_hall_hybrid &&
        s.schema === _open_hall_checkpoint_schema(st) &&
        s.phase === :synchronous_integer &&
        s.initialized === true ||
        throw(ArgumentError("unsupported open Hall checkpoint family, schema or phase"))
    configuration = _open_hall_bound_configuration(st)
    policy =
        s.configuration isa NamedTuple ? get(s.configuration, :friction_policy, nothing) : nothing
    legacy =
        st.work.hall.pressure_force === :pressure_gradient &&
        _open_hall_friction(st) !== nothing &&
        (
            policy === _OPEN_HALL_LEGACY_FRICTION_POLICY ||
            policy === _OPEN_HALL_ROUNDED_FRICTION_POLICY
        )
    if legacy
        configuration = merge(configuration, (friction_policy = policy,))
    end
    typeof(s.configuration) === typeof(configuration) && isequal(s.configuration, configuration) ||
        throw(ArgumentError("open Hall checkpoint fixed configuration must match the destination"))
    runtime = _collisional_runtime()
    typeof(s.runtime) === typeof(runtime) && isequal(s.runtime, runtime) ||
        throw(ArgumentError("open Hall checkpoint requires the same Julia runtime and platform"))
    s.rng_algorithm === typeof(st.rng) && typeof(s.rng) === typeof(st.rng) ||
        throw(ArgumentError("open Hall checkpoint stock RNG algorithm must match the destination"))
    _validate_collisional_rng(s.rng)
    bath_history = get(s, :bath_history, nothing)
    _open_hall_validate_bath_history(_open_hall_electron_bath(st), bath_history, s.step)
    thermostat = _open_hall_thermostat(st)
    thermostat_history = get(s, :thermostat_history, nothing)
    _open_hall_validate_thermostat_history(thermostat, thermostat_history, s.step)
    planar_witness = _open_hall_saved_donor_witness(st, s)
    _open_hall_validate_donor_witness(st, planar_witness, s.step)
    inertia_witness = get(s, :inertia_witness, nothing)
    _open_hall_validate_inertia_witness(st, inertia_witness, s.step)
    outward_heat =
        _open_hall_external_heat_outward(
            _open_hall_bath_last(bath_history),
            _open_hall_thermostat_last(thermostat_history),
        ) + _open_hall_joule(inertia_witness)
    _open_hall_phase_values(
        st,
        s.initialized,
        s.time,
        s.step,
        s.last_dt,
        s.last_report,
        outward_heat,
    )
    conduction = _open_hall_conduction(st)
    conduction_history = get(s, :conduction_history, nothing)
    if conduction !== nothing
        _open_hall_validate_conduction_history(conduction, conduction_history, s.step, st.op)
    elseif conduction_history !== nothing
        throw(
            ArgumentError(
                "open Hall checkpoint without interior conduction carries diffusion history",
            ),
        )
    end
    s.floor_count isa Int && s.floor_count == 0 ||
        throw(ArgumentError("open Hall checkpoint requires an inactive density floor"))

    s.species isa Vector && length(s.species) == length(st.owners) ||
        throw(ArgumentError("open Hall checkpoint requires its ordered population count"))
    populations = _ElectrostaticHostParticle{D,T}[]
    for (index, record) in enumerate(s.species)
        _open_hall_checkpoint_keys(record, _CHECKPOINT_PARTICLE_FIELDS)
        ps = _checkpoint_species(record, Val(D), T)
        ps isa _ElectrostaticHostParticle{D,T} &&
            isequal((ps.q, ps.m), st._species_scalars[index]) || throw(
            ArgumentError(
                "open Hall checkpoint requires ordinary Vectors and fixed original charges/masses",
            ),
        )
        push!(populations, ps)
    end
    _open_hall_particles(st, populations)
    retained = map(populations) do ps
        _open_hall_particle_totals((ps,), st.work.projection.exact_sums)
    end
    totals = foldl(_open_hall_exchange_add, retained)
    _open_hall_source_values(
        st,
        s.source,
        populations,
        s.step;
        report = s.last_report,
        current = totals,
    )
    _open_hall_checkpoint_inventory(st, s.source, retained)
    _open_hall_validate_prescribed_heat(
        st,
        _open_hall_electron_bath(st),
        bath_history,
        s.last_dt,
        s.source.source_elapsed,
        s.last_report,
    )

    references = _hybrid_field_state(st.fields)
    _open_hall_checkpoint_keys(s.fields, keys(references))
    _validate_checkpoint_fields(s.fields, references)
    field_arrays =
        Tuple(a for value in values(s.fields) for a in (value isa Tuple ? value : (value,)))
    all(a -> a isa Array{T,D} && all(isfinite, a), field_arrays) ||
        throw(ArgumentError("open Hall checkpoint fields must be finite ordinary matching Arrays"))
    profiles = if thermostat === nothing
        ()
    else
        closure = s.configuration.electron_pressure
        Tuple(a for a in (closure.thermostat_rate, closure.thermostat_temperature) if a isa Array)
    end
    incoming = (
        s.species,
        profiles...,
        _open_hall_planar_arrays(planar_witness)...,
        _open_hall_inertia_witness_arrays(inertia_witness)...,
        _open_hall_planar_heat_arrays(conduction_history)...,
        field_arrays...,
        _open_hall_particle_arrays(populations)...,
        _open_hall_checkpoint_source_arrays(s.source)...,
        _collisional_rng_buffers(s.rng)...,
    )
    destination = _open_hall_owned_arrays(st)
    for i in eachindex(incoming)
        for j = 1:(i-1)
            _particle_arrays_mightalias(incoming[i], incoming[j]) && throw(
                ArgumentError(
                    "open Hall checkpoint physical/source/RNG arrays must be independent",
                ),
            )
        end
        for a in destination
            _particle_arrays_mightalias(incoming[i], a) && throw(
                ArgumentError(
                    "open Hall checkpoint must be detached from destination public/private storage",
                ),
            )
        end
    end
    _open_hall_checkpoint_rng_metadata(st, s)
    # These are concrete scalar configuration/report/source records. Their Q
    # values have canonical finite-scalar validation; legitimate repeated BigInt
    # values are not arbitrary mutable configuration requiring identity recovery.
    fields = HybridFields{D,T}(st.op.n)
    _restore_checkpoint_fields!(_hybrid_field_state(fields), s.fields)
    fields.floor_count[] = s.floor_count
    _open_hall_fields(st, fields)
    if st.thermal !== nothing
        _open_hall_validate_thermal_history(
            st,
            s.thermal_history,
            fields.pe,
            s.step,
            s.last_report,
            s.source.cumulative,
            bath_history,
            thermostat_history,
        )
        if _open_hall_multidim_donor(st) === nothing
            _open_hall_replay_planar_pressure(
                st,
                planar_witness,
                fields.pe,
                s.last_dt,
                s.last_report,
                s.thermal_history,
                conduction_history,
                bath_history,
            )
        else
            _open_hall_replay_multidim_pressure(
                st,
                planar_witness,
                fields,
                s.last_dt,
                s.last_report,
                s.thermal_history,
                conduction_history,
                bath_history,
            )
        end
    end
    if _open_hall_inertia(st) !== nothing
        _open_hall_replay_inertia(st, inertia_witness, fields, s.last_dt, s.last_report)
    end
    _open_hall_direct_state(st, fields.B)
    # init! and step! both publish synchronous moments after the last ion drift. Global particle
    # totals cannot detect an in-domain move to a different cell. Repeat the deposit, including
    # any species friction, on the detached field copy before accepting dependent quantities.
    _open_hall_moments!(st, fields, populations)
    for name in (:n, :ui)
        isequal(getproperty(fields, name), getproperty(s.fields, name)) ||
            throw(ArgumentError("open Hall checkpoint $name differs from deposited particles"))
    end
    if legacy
        _open_hall_legacy_fields!(st, fields, policy)
    else
        _open_hall_complete_fields!(st, fields)
    end
    for name in (:E, :J, :gradp, :ninv, :pe, :lapJ)
        isequal(getproperty(fields, name), getproperty(s.fields, name)) || throw(
            ArgumentError("open Hall checkpoint $name differs from completed pressure and fields"),
        )
    end
    if s.step > 0
        _open_hall_grid_charge(st, fields) == s.last_report.grid_charge_after ||
            throw(ArgumentError("open Hall checkpoint deposited charge differs from its report"))
        _open_hall_checkpoint_energy(st, fields, totals.kinetic, s.last_report, inertia_witness)
    end
    if legacy
        # Only the derived endpoint E can change. The accepted step,
        # including the original opening friction and heat, is history.
        _open_hall_complete_fields!(st, fields)
        _open_hall_fields(st, fields)
    end
    return populations, fields
end

function _validate_checkpoint_state(s, st::OpenHallHybrid)
    _open_hall_checkpoint_data(s, st)
    return nothing
end

function _checkpoint_state(st::OpenHallHybrid, species::AbstractVector)
    _open_hall_boundary(st, species)
    state = (
        integrator = :open_hall_hybrid,
        schema = _open_hall_checkpoint_schema(st),
        configuration = _open_hall_bound_configuration(st),
        phase = :synchronous_integer,
        initialized = true,
        species = [_checkpoint_particle_state(ps) for ps in species],
        fields = _hybrid_field_state(st.fields),
        floor_count = st.fields.floor_count[],
        time = st.time[],
        step = st.step[],
        last_dt = st.last_dt[],
        source = _open_hall_source_state(st),
        rng = st.rng,
        rng_algorithm = typeof(st.rng),
        runtime = _collisional_runtime(),
        last_report = st.last_report,
    )
    if st.thermal !== nothing
        state = merge(state, (thermal_history = st.thermal.history[],))
    end
    conduction = _open_hall_conduction(st)
    bath = _open_hall_electron_bath(st)
    if conduction !== nothing || bath !== nothing
        history = conduction === nothing ? nothing : conduction.history[]
        state = merge(state, (conduction_history = history,))
    end
    if bath !== nothing
        state = merge(state, (bath_history = bath.history[],))
    end
    thermostat = _open_hall_thermostat(st)
    if thermostat !== nothing
        state = merge(state, (thermostat_history = thermostat.history[],))
    end
    witness = _open_hall_checkpoint_donor_key(st)
    if witness !== nothing
        state = merge(state, NamedTuple{(witness,)}((_open_hall_donor_witness(st),)))
    end
    if _open_hall_inertia(st) !== nothing
        state = merge(state, (inertia_witness = _open_hall_inertia_witness(st),))
    end
    # Live metadata links were checked by the boundary owner before detachment.
    # One whole-graph copy preserves actual physical/source/stream values.
    saved = deepcopy(state)
    _validate_checkpoint_state(saved, st)
    return saved
end

function _restore_checkpoint_state!(st::OpenHallHybrid, species::AbstractVector, s)
    _open_hall_binding(st, species; values = false, counts = false)
    # Validate original links before deepcopy can hide a retained live reference.
    _open_hall_checkpoint_data(s, st)
    saved = deepcopy(s)
    populations, fields = _open_hall_checkpoint_data(saved, st)
    prepared, counts = _open_hall_replacements(st, populations)
    _open_hall_reserve!(st, populations)
    # All validation, direct constraints, allocation and stock-copy admission
    # precede the canonical commit's first public particle/field/source store.
    return _open_hall_commit!(
        st,
        prepared,
        counts,
        fields,
        saved.source,
        saved.rng,
        saved.initialized,
        saved.time,
        saved.step,
        saved.last_dt,
        saved.last_report,
        st.thermal === nothing ? nothing : saved.thermal_history,
        _open_hall_conduction(st) === nothing ? nothing : saved.conduction_history,
        get(saved, :bath_history, nothing),
        get(saved, :thermostat_history, nothing),
        _open_hall_saved_donor_witness(st, saved),
        get(saved, :inertia_witness, nothing),
    )
end

"""
    save_checkpoint(path, st::OpenHallHybrid, species)

Atomically save `:open_hall_hybrid` fields, ordered particles, synchronous phase,
source/ID/energy histories, fixed policy, detached last report and full stock
RNG. Isothermal states use schema 1 and nonconducting evolving pressure uses
schema 2. Conducting pressure uses schema 3 with its fixed conductivity,
insulated conductive boundary policy and exact history. Schema 4 adds the fixed
Robin heat configuration and its separate accepted face history. Schema 5
also supports prescribed face heat with elapsed-time receipts. Schema 6 binds the
diagonal conductivity tuple and either boundary heat policy. Schema 7 binds
the capped field-aligned conductivity configuration and the same stage
receipts. TSC uses schemas 8–14 with the matching thermal layouts and
fixed folded TSC deposit and gather policies. Affine prescribed heat flux
uses schemas 15/16. A relaxing Robin temperature uses schemas 17/18.
Flux-limited field-aligned conduction uses schemas 19/20 unless a finite
capacity Robin face selects schemas 21/22. CIC is first in each pair.
PCS adds 2048 to the matching CIC layout and binds its folded stencil.
Axial current inertia adds 8192 to its isothermal layout and binds the
electric trace policy and latest accepted field-step witness.
Ohmic induction adds 32768 and binds the interior heat and reservoir total.
Mixed Ohmic induction adds another 262144 and replays the projected field ledger.
The optional enthalpy gradient adds 524288 and binds its pressure force policy.
The friction of several ion species adds 65536 and binds its opening field and
its work on the ions.
An active ion sheath adds 16384 to the corresponding specular-face layout
and binds the potential, material law and exact collection/turning work.
Save initialized, completed boundaries. `archive_run` uses the checksummed
run container.
"""
function save_checkpoint(path::AbstractString, st::OpenHallHybrid, species::AbstractVector)
    _acquire_open_hall!(st)
    try
        return _save_checkpoint(path, st, _checkpoint_state(st, species))
    finally
        st.busy = false
    end
end

"""
    load_checkpoint!(st::OpenHallHybrid, species, path)

Validate incoming physical/source/RNG state against the recorded policy.
Current checkpoints restore verbatim. A v1 or v2 species-drag checkpoint must
match its original electric field exactly before the loader updates that
derived field to v3. The accepted step and its work remain unchanged.
Old destination values, clock/report and particle counts are replaceable.
"""
function load_checkpoint!(st::OpenHallHybrid, species::AbstractVector, path::AbstractString)
    _acquire_open_hall!(st)
    try
        return _restore_checkpoint_state!(st, species, deserialize(path))
    finally
        st.busy = false
    end
end

"""
    archive_run(path, st::OpenHallHybrid, species; rng_seed, kwargs...)

Save the same complete state through the checksummed run archive. `rng_seed` is
caller provenance; continuation uses the saved full stream, not a reseeded RNG.
"""
function archive_run(
    path::AbstractString,
    st::OpenHallHybrid,
    species::AbstractVector;
    boundary_desc::AbstractString = "open Hall x reservoirs; periodic transverse",
    kwargs...,
)
    _acquire_open_hall!(st)
    try
        return _archive_run(path, st, _checkpoint_state(st, species); boundary_desc, kwargs...)
    finally
        st.busy = false
    end
end

"""
    load_archive!(st::OpenHallHybrid, species, path)

Verify the existing run-container schema and byte checksum, then use the same
strict prepared restore as `load_checkpoint!`. To inspect metadata without
restoring, use `load_archive(path)`.
"""
function load_archive!(st::OpenHallHybrid, species::AbstractVector, path::AbstractString)
    _acquire_open_hall!(st)
    try
        loaded = load_run(path)
        return _restore_checkpoint_state!(st, species, loaded.state)
    finally
        st.busy = false
    end
end
