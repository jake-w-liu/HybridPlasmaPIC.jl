import Serialization

const _MES_PAYLOAD_KEYS = (
    :integrator,
    :schema,
    :configuration,
    :phase,
    :initialized,
    :time,
    :step,
    :last_dt,
    :species,
    :fields,
    :previous,
    :previous_vx,
    :last_impulse,
    :runtime,
)
const _MES_PARTICLE_KEYS = (:x, :v, :weight, :id, :tag, :q, :m)

_mes_schema(::_MES.CIC) = 1
_mes_schema(::_MES.TSC) = 2
_mes_schema(st::_ResidentMetalES) =
    _mes_bath_config(st.configuration) === nothing ? _mes_schema(st.shape) :
    _mes_schema(st.shape) + 2

function _mes_host_keys(s, expected)
    s isa NamedTuple && keys(s) == expected ||
        throw(ArgumentError("Metal electrostatic checkpoint record inventory differs"))
    return nothing
end

function _mes_host_vector(a, ::Type{T}, n) where {T}
    a isa Vector{T} && length(a) == n || throw(
        ArgumentError("Metal electrostatic checkpoint requires ordinary matching CPU vectors"),
    )
    return nothing
end

function _mes_host_physical(arrays, n; owner = "Metal electrostatic checkpoint")
    for a in arrays
        _mes_host_vector(a, Float32, n)
        all(_mes_supported, a) || throw(ArgumentError("$owner physical data exceed native range"))
    end
    return nothing
end

function _mes_host_state(s, st)
    bath_config = _mes_bath_config(st.configuration)
    keys = bath_config === nothing ? _MES_PAYLOAD_KEYS : (_MES_PAYLOAD_KEYS..., :velocity_bath)
    _mes_host_keys(s, keys)
    s.integrator === :metal_electrostatic_d1 &&
        s.schema === _mes_schema(st) &&
        s.phase === :synchronized_integer ||
        throw(ArgumentError("unsupported Metal electrostatic checkpoint family, schema or phase"))
    cfg = st.configuration
    typeof(s.configuration) === typeof(cfg) && isequal(s.configuration, cfg) ||
        throw(ArgumentError("Metal electrostatic checkpoint fixed configuration differs"))
    _mes_phase(s.initialized, s.time, s.step, s.last_dt, cfg.dt)
    isequal(s.time, _MES._fixed_step_replayed_time(cfg.dt, s.step)) || throw(
        ArgumentError("Metal electrostatic checkpoint time differs from its fixed step history"),
    )
    _mes_host_keys(s.runtime, (:julia, :metal, :device))
    all(x -> x isa String && !isempty(x), values(s.runtime)) ||
        throw(ArgumentError("Metal electrostatic checkpoint requires runtime provenance strings"))
    s.species isa Vector &&
        s.previous_vx isa Vector &&
        length(s.species) == length(s.previous_vx) == length(st.species) ||
        throw(ArgumentError("Metal electrostatic checkpoint population order differs"))
    bath = bath_config === nothing ? nothing : s.velocity_bath
    if bath_config !== nothing
        _mes_host_keys(bath, (:phase, :populations))
        _mes_validate_bath_phase(bath_config, bath.phase, s.step)
        bath.populations isa Vector && length(bath.populations) == length(s.species) ||
            throw(ArgumentError("Metal electrostatic bath checkpoint population order differs"))
    end

    _mes_host_keys(s.fields, (:rho, :Ex))
    _mes_host_keys(s.previous, (:rho, :Ex))
    fields = (s.fields.rho, s.fields.Ex, s.previous.rho, s.previous.Ex, s.last_impulse)
    _mes_host_physical(fields, only(cfg.n))
    arrays = AbstractArray[fields...]
    for (i, ps) in enumerate(s.species)
        _mes_host_keys(ps, _MES_PARTICLE_KEYS)
        ps.q isa Float32 && ps.m isa Float32 && isequal((ps.q, ps.m), cfg.species[i]) ||
            throw(ArgumentError("Metal electrostatic checkpoint original particle factors differ"))
        ps.x isa Tuple{Vector{Float32}} &&
            ps.v isa NTuple{3,Vector{Float32}} &&
            ps.weight isa Vector{Float32} || throw(
            ArgumentError("Metal electrostatic checkpoint requires ordinary CPU particle storage"),
        )
        n = length(ps.weight)
        0 <= n <= _MES_PARTICLE_LIMIT || throw(
            ArgumentError("Metal electrostatic checkpoint particle count exceeds its index range"),
        )
        old = s.previous_vx[i]
        physical = (ps.x..., ps.v..., ps.weight, old)
        _mes_host_physical(physical, n)
        _mes_host_vector(ps.id, UInt64, n)
        _mes_host_vector(ps.tag, UInt32, n)
        all(x -> 0 <= x < only(cfg.L), only(ps.x)) && all(>=(0), ps.weight) ||
            throw(ArgumentError("Metal electrostatic checkpoint positions or weights are invalid"))
        if iszero(s.step)
            isequal(ps.v[1], old) || throw(
                ArgumentError("unstepped Metal electrostatic history differs from loaded velocity"),
            )
        end
        append!(arrays, (physical..., ps.id, ps.tag))
        if bath !== nothing
            pop = bath.populations[i]
            (pop !== nothing) == _mes_bath_active(bath_config, i) || throw(
                ArgumentError("Metal electrostatic bath checkpoint active population differs"),
            )
            if pop !== nothing
                _mes_host_keys(pop, (:pre_vx, :previous_transverse))
                pop.previous_transverse isa NTuple{2,Vector{Float32}} || throw(
                    ArgumentError("Metal electrostatic bath previous velocity layout differs"),
                )
                extra = (pop.pre_vx, pop.previous_transverse...)
                _mes_host_physical(extra, n)
                if iszero(s.step)
                    isequal(extra, ps.v) || throw(
                        ArgumentError("unstepped Metal bath velocities differ from loaded state"),
                    )
                end
                append!(arrays, extra)
            end
        end
    end
    if iszero(s.step)
        isequal(s.fields, s.previous) && all(iszero, s.last_impulse) || throw(
            ArgumentError(
                "unstepped Metal electrostatic history must have identical fields and zero impulse",
            ),
        )
    end
    for i in eachindex(arrays), j = 1:(i-1)
        _MES._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("Metal electrostatic checkpoint arrays must be independent"))
    end
    return nothing
end

_MES._validate_checkpoint_state(s, st::_ResidentMetalES) = _mes_host_state(s, st)

_mes_snapshot_fields(f) = (rho = Array(f.rho), Ex = Array(f.Ex))
_mes_snapshot_particle(ps) = (
    x = map(Array, ps.x),
    v = map(Array, ps.v),
    weight = Array(ps.weight),
    id = Array(ps.id),
    tag = Array(ps.tag),
    q = ps.q,
    m = ps.m,
)

function _mes_snapshot_bath(bath)
    populations = map(bath.populations) do pop
        pop === nothing && return nothing
        return (
            pre_vx = Array(pop.pre_vx),
            previous_transverse = map(Array, pop.previous_transverse),
        )
    end
    return (phase = bath.phase, populations = populations)
end

function _mes_snapshot_locked(st, species)
    Metal.device() == st.device || throw(ArgumentError("Metal electrostatic task device differs"))
    return _mes_batch() do
        _mes_boundary!(st, species)
        _mes_ready!(st, "snapshot boundary")
        version = Base.pkgversion(Metal)
        version isa VersionNumber ||
            throw(ArgumentError("Metal electrostatic runtime provenance is unavailable"))
        s = (
            integrator = :metal_electrostatic_d1,
            schema = _mes_schema(st),
            configuration = st.configuration,
            phase = :synchronized_integer,
            initialized = st.initialized,
            time = st.time,
            step = st.step,
            last_dt = st.last_dt,
            species = [_mes_snapshot_particle(ps) for ps in species],
            fields = _mes_snapshot_fields(st.fields),
            previous = _mes_snapshot_fields(st.previous),
            previous_vx = map(Array, st.previous_vx),
            last_impulse = Array(st.last_impulse),
            runtime = (
                julia = string(VERSION),
                metal = string(version),
                device = string(st.device),
            ),
        )
        st.bath === nothing || (s = merge(s, (; velocity_bath = _mes_snapshot_bath(st.bath))))
        _mes_host_state(s, st)
        s
    end
end

"""
    metal_electrostatic_host_snapshot(st, species=st.species)

Explicitly transfer the synchronized Metal phase and accepted prior fields,
longitudinal velocities and current impulse to detached CPU arrays.
The programmed velocity bath also carries its prior transverse state and
the longitudinal velocity immediately before the bath.
"""
function _MES.metal_electrostatic_host_snapshot(
    st::_ResidentMetalES,
    species::AbstractVector = st.species,
)
    _mes_acquire(st)
    try
        return _mes_snapshot_locked(st, species)
    finally
        _mes_release(st)
    end
end

"""
    metal_electrostatic_host_diagnostics(st, species=st.species)

Report exact stored energy, charge continuity, zero-mean electrostatic
Ampère consistency, and separate physical and gauge-projected source work
from one explicit host snapshot.
"""
function _MES.metal_electrostatic_host_diagnostics(
    st::_ResidentMetalES,
    species::AbstractVector = st.species,
)
    s = _MES.metal_electrostatic_host_snapshot(st, species)
    Q = _MES._exact_rational
    f, old, I = s.fields, s.previous, s.last_impulse
    n, dx = only(s.configuration.n), Q(only(s.configuration.dx))
    rho_mean = _MES._exact_float_sum(f.rho) / n
    previous_rho_mean = _MES._exact_float_sum(old.rho) / n
    impulse_mean = _MES._exact_float_sum(I) / n
    gauss = continuity = ampere = raw_work = projected_work = zero(Rational{BigInt})
    for i in eachindex(I)
        j = _mes_previous(i, n)
        new_E, old_E = Q(f.Ex[i]), Q(old.Ex[i])
        impulse, rho = Q(I[i]), Q(f.rho[i])
        gauss = max(gauss, abs((new_E - Q(f.Ex[j])) / dx - rho + rho_mean))
        continuity = max(continuity, abs(rho - Q(old.rho[i]) + (impulse - Q(I[j])) / dx))
        ampere = max(ampere, abs(new_E - old_E + impulse - impulse_mean))
        average = (old_E + new_E) / 2
        raw_work += impulse * average
        projected_work += (impulse - impulse_mean) * average
    end
    raw_work *= dx
    projected_work *= dx
    electric = dx * _MES._field_square_sum_exact((f.Ex,)) / 2
    delta_electric = electric - dx * _MES._field_square_sum_exact((old.Ex,)) / 2
    populations = _MES.ParticleSet{1,Float32}[
        _MES.ParticleSet{1,Float32}(r.x, r.v, r.weight, r.id, r.tag, r.q, r.m) for r in s.species
    ]
    kinetic = _MES._kinetic_energy_rational(populations)
    delta_kinetic = bath_work = zero(Rational{BigInt})
    bath_momentum = (bath_work, bath_work, bath_work)
    bath = get(s, :velocity_bath, nothing)
    for (index, (ps, previous)) in enumerate(zip(s.species, s.previous_vx))
        saved = bath === nothing ? nothing : bath.populations[index]
        if saved === nothing
            increment = sum(eachindex(previous); init = zero(Rational{BigInt})) do i
                Q(ps.weight[i]) * (Q(ps.v[1][i])^2 - Q(previous[i])^2)
            end
            delta_kinetic += Q(ps.m) * increment / 2
        else
            opening = (previous, saved.previous_transverse...)
            staged = (saved.pre_vx, saved.previous_transverse...)
            mass = Q(ps.m)
            for i in eachindex(previous)
                weighted_mass = mass * Q(ps.weight[i])
                for d = 1:3
                    after = Q(ps.v[d][i])
                    before = Q(staged[d][i])
                    delta_kinetic += weighted_mass * (after^2 - Q(opening[d][i])^2) / 2
                    bath_work += weighted_mass * (after^2 - before^2) / 2
                    p = bath_momentum[d] + weighted_mass * (after - before)
                    bath_momentum = Base.setindex(bath_momentum, p, d)
                end
            end
        end
    end
    result = (
        time = s.time,
        step = s.step,
        phase = s.phase,
        kinetic_energy = kinetic,
        electric_energy = electric,
        total_energy = kinetic + electric,
        raw_grid_charge = dx * n * rho_mean,
        projected_mean_charge = rho_mean,
        electric_mean = _MES._exact_float_sum(f.Ex) / n,
        last_raw_charge_change = dx * n * (rho_mean - previous_rho_mean),
        last_projected_mean_impulse = impulse_mean,
        projected_gauss_error = gauss,
        last_charge_continuity_error = continuity,
        last_projected_ampere_error = ampere,
        last_raw_source_work = raw_work,
        last_projected_source_work = projected_work,
        last_electric_change = delta_electric,
        last_kinetic_change = delta_kinetic,
        last_field_work_residual = delta_electric + projected_work,
        last_particle_work_residual = delta_kinetic - raw_work,
        last_total_energy_change = delta_electric + delta_kinetic,
    )
    bath === nothing && return result
    transfer = (last_exact_work = bath_work, last_exact_momentum = bath_momentum)
    return merge(
        result,
        (
            last_particle_work_residual = delta_kinetic - raw_work - bath_work,
            velocity_bath = merge(bath.phase, transfer),
        ),
    )
end

_mes_upload(a::Vector{T}) where {T} = Metal.MtlArray{T,1,Metal.PrivateStorage}(a)
_mes_upload_fields(f) = _MetalESFields(_mes_upload(f.rho), _mes_upload(f.Ex))

function _mes_upload_bath(st, counts, saved)
    saved === nothing && return nothing
    bath = _mes_new_bath(_mes_bath_config(st.configuration), counts, saved.phase)
    for (pop, history) in zip(bath.populations, saved.populations)
        pop === nothing && continue
        copyto!(pop.pre_vx, history.pre_vx)
        foreach(copyto!, pop.previous_transverse, history.previous_transverse)
    end
    return bath
end

function _mes_replay_bath!(st, bath, particles, step)
    (bath === nothing || iszero(step)) && return nothing
    counter_step = _MES._counter_cell_word("Metal electrostatic bath step", step, 1)
    pre_vx =
        [pop === nothing ? ps.v[1] : pop.pre_vx for (pop, ps) in zip(bath.populations, particles)]
    work, momentum = _mes_bath_kernels!(st, bath, particles, counter_step, pre_vx, true)
    isequal(work, bath.phase.last_work) && isequal(momentum, bath.phase.last_momentum) ||
        throw(ArgumentError("Metal electrostatic bath checkpoint transfer differs on replay"))
    return nothing
end

function _mes_restore!(st, species, saved)
    _mes_storage(st, species; bound = false)
    # Both entry points decode a private payload. Check its original alias
    # graph before uploading to independent device arrays.
    _mes_host_state(saved, st)
    prepared = _mes_batch() do
        particles = _MESParticle[
            _MES.ParticleSet{1,Float32}(
                map(_mes_upload, r.x),
                map(_mes_upload, r.v),
                _mes_upload(r.weight),
                _mes_upload(r.id),
                _mes_upload(r.tag),
                r.q,
                r.m,
            ) for r in saved.species
        ]
        counts = Int[length(ps.weight) for ps in particles]
        motion = map(_mes_motion, counts)
        previous_vx = map(_mes_upload, saved.previous_vx)
        bath = _mes_upload_bath(st, counts, get(saved, :velocity_bath, nothing))
        fields, previous = _mes_upload_fields(saved.fields), _mes_upload_fields(saved.previous)
        last_impulse = _mes_upload(saved.last_impulse)
        arrays = Any[
            _mes_owned(st)...,
            _mes_arrays(fields)...,
            _mes_arrays(previous)...,
            last_impulse,
        ]
        for (ps, vx, w) in zip(particles, previous_vx, motion)
            append!(arrays, _mes_binding(ps))
            push!(arrays, vx)
            append!(arrays, _mes_arrays(w))
        end
        _mes_independent(_mes_bath_arrays!(arrays, bath))
        fill!(st.flag, UInt32(0))
        _mes_validate_particles(st, particles)
        n = only(st.configuration.n)
        _mes_launch!(
            st,
            _mes_validate_fields!,
            n,
            (_mes_arrays(fields)..., _mes_arrays(previous)..., last_impulse),
        )
        for vx in previous_vx
            _mes_launch!(st, _mes_validate_fields!, length(vx), (vx,))
        end
        # Stored charge already owns the original atomic summation. Reuse the
        # device Gauss owner on that charge without redepositing particles.
        for phase in (fields, previous)
            replay = st.candidate.Ex
            _mes_field_from_charge!(st, replay, phase.rho)
            _mes_launch!(st, _mes_check_field_phase!, n, phase.Ex, replay)
        end
        _mes_ready!(st, "restored state")
        _mes_replay_bath!(st, bath, particles, saved.step)
        binding = [_mes_binding(ps) for ps in particles]
        (;
            fields,
            previous,
            candidate = st.fields,
            previous_vx,
            motion,
            bath,
            last_impulse,
            counts,
            binding,
            time = saved.time,
            step = saved.step,
            last_dt = saved.last_dt,
        )
    end
    return _mes_commit!(st, prepared)
end

function _MES.save_checkpoint(
    path::AbstractString,
    st::_ResidentMetalES,
    species::AbstractVector = st.species,
)
    _mes_acquire(st)
    try
        return _MES._save_checkpoint(path, st, _mes_snapshot_locked(st, species))
    finally
        _mes_release(st)
    end
end

_MES.load_checkpoint!(st::_ResidentMetalES, path::AbstractString) =
    _MES.load_checkpoint!(st, st.species, path)

function _MES.load_checkpoint!(st::_ResidentMetalES, species::AbstractVector, path::AbstractString)
    _mes_acquire(st)
    try
        return _mes_restore!(st, species, Serialization.deserialize(path))
    finally
        _mes_release(st)
    end
end

function _MES.archive_run(
    path::AbstractString,
    st::_ResidentMetalES,
    species::AbstractVector = st.species;
    kwargs...,
)
    _mes_acquire(st)
    try
        return _MES._archive_run(path, st, _mes_snapshot_locked(st, species); kwargs...)
    finally
        _mes_release(st)
    end
end

_MES.load_archive!(st::_ResidentMetalES, path::AbstractString) =
    _MES.load_archive!(st, st.species, path)

function _MES.load_archive!(st::_ResidentMetalES, species::AbstractVector, path::AbstractString)
    _mes_acquire(st)
    try
        return _mes_restore!(st, species, _MES.load_run(path).state)
    finally
        _mes_release(st)
    end
end
