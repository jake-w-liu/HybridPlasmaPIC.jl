const _AOH_SNAPSHOT_KEYS = (
    :integrator,
    :schema,
    :configuration,
    :time,
    :step,
    :fields,
    :species,
    :opening,
    :opening_ions,
    :last,
    :cumulative,
)
const _AOH_RESERVOIR_SNAPSHOT_KEYS = (_AOH_SNAPSHOT_KEYS..., :injection)

function _aoh_checkpoint_layout(config)
    injects = _aoh_reservoirs(config) !== nothing
    absorbs = _aoh_has_outflow(config)
    keys = injects ? _AOH_RESERVOIR_SNAPSHOT_KEYS : _AOH_SNAPSHOT_KEYS
    guide_offset = _aoh_guide(config) === nothing ? 0 : 4
    return (
        1 + Int(injects) + 2 * Int(absorbs) + guide_offset,
        absorbs ? (keys..., :outflow) : keys,
    )
end

function _aoh_host_fields(f)
    return (
        n = Array(f.n),
        ui = map(Array, f.ui),
        B = map(Array, f.B),
        E = map(Array, f.E),
        J = map(Array, f.J),
        pe = Array(f.pe),
        gradp = map(Array, f.gradp),
        ninv = Array(f.ninv),
    )
end

function _aoh_host_opening(st, i, ps)
    orbit = st.opening_ions[i]
    values = (x = Array(orbit.x), v = map(Array, orbit.v))
    st.flux === nothing && return values
    meta = _aoh_open_metadata(st.flux.metadata[i], ps)
    return merge(values, (weight = Array(meta.weight), id = Array(meta.id), tag = Array(meta.tag)))
end

function _aoh_snapshot_locked(st, species)
    return _aoh_scope(st) do
        _aoh_admit(st, species)
        _aoh_field_values(st, st.fields)
        reservoirs = _aoh_reservoirs(st.config)
        schema, _ = _aoh_checkpoint_layout(st.config)
        snapshot = (
            integrator = :cuda_axial_open_hall,
            schema = schema,
            configuration = reservoirs === nothing ? st.config : deepcopy(st.config),
            time = st.time,
            step = st.step,
            fields = _aoh_host_fields(st.fields),
            species = [
                (
                    x = map(Array, ps.x),
                    v = map(Array, ps.v),
                    weight = Array(ps.weight),
                    id = Array(ps.id),
                    tag = Array(ps.tag),
                    q = ps.q,
                    m = ps.m,
                ) for ps in species
            ],
            opening = st.step == 0 ? nothing : _aoh_host_fields(st.opening),
            opening_ions = st.step == 0 ? nothing :
                           [_aoh_host_opening(st, i, ps) for (i, ps) in enumerate(species)],
            last = deepcopy(st.last),
            cumulative = deepcopy(st.cumulative),
        )
        injected =
            reservoirs === nothing ? snapshot :
            merge(snapshot, (injection = _aoh_reservoir_ledger(st.config, st.step),))
        return st.flux === nothing ? injected :
               merge(injected, (outflow = deepcopy(st.flux.ledger),))
    end
end

function _CH.cuda_axial_open_hall_host_snapshot(st::_ResidentCUDAAxialOpenHall)
    _aoh_acquire(st)
    try
        return _aoh_snapshot_locked(st, st.species)
    finally
        _aoh_release(st)
    end
end

function _CH.cuda_axial_open_hall_host_diagnostics(st::_ResidentCUDAAxialOpenHall)
    _aoh_acquire(st)
    try
        st.initialized ||
            throw(ArgumentError("initialize CUDA axial Open Hall before reading diagnostics"))
        _aoh_boundary_clock(st)
        injection =
            _aoh_reservoirs(st.config) === nothing ? nothing :
            _aoh_reservoir_ledger(st.config, st.step)
        counts, _ = _aoh_owned_counts(st, st.flux)
        result = (
            time = st.time,
            step = st.step,
            counts = Tuple(counts),
            last = deepcopy(st.last),
            cumulative = deepcopy(st.cumulative),
            injection = injection,
        )
        return st.flux === nothing ? result : merge(result, (outflow = deepcopy(st.flux.ledger),))
    finally
        _aoh_release(st)
    end
end

function _aoh_validate_host_fields(f, config)
    _ch_keys(f, _CH_FIELD_KEYS)
    for name in (:B, :E, :J, :ui)
        getproperty(f, name) isa NTuple{3,Vector{Float64}} ||
            throw(ArgumentError("CUDA axial Open Hall checkpoint vector roles need host triples"))
    end
    f.gradp isa Tuple{Vector{Float64}} || throw(
        ArgumentError("CUDA axial Open Hall checkpoint pressure gradient needs one axial array"),
    )
    arrays = (f.n, f.ui..., f.B..., f.E..., f.J..., f.pe, f.gradp..., f.ninv)
    for a in arrays
        _ch_host_vector(a, Float64, config.n)
    end
    _ch_host_supported(arrays)
    all(>=(config.nfloor), f.n) &&
        all(>=(0.0), f.pe) &&
        all(>(0.0), f.ninv) &&
        all(==(_aoh_guide_bx(config)), f.B[1]) &&
        all(iszero, f.J[1]) ||
        throw(ArgumentError("CUDA axial Open Hall checkpoint field domain differs"))
    return arrays
end

function _aoh_validate_work(report, config)
    guide = _aoh_guide(config)
    expected = guide === nothing ? _AOHBaseReport : _AOHGuideReport
    report isa expected || throw(ArgumentError("CUDA axial Open Hall work layout differs"))
    f, ions = report.field, report.ions
    _CH._open_hall_finite_scalars(ntuple(i -> getfield(f, i), fieldcount(_AOHFieldWork)))
    _CH._open_hall_finite_scalars(values(ions))
    hall_boundary = if guide === nothing
        zero(_AOHQ)
    else
        h = f.hall
        _CH._open_hall_finite_scalars(values(h))
        h.sbp_defect == h.raw_power + h.boundary_work + h.current_work + sum(h.poynting) &&
            all(i -> !all(iszero, guide.traces[i]) || iszero(h.poynting[i]), 1:2) ||
            throw(ArgumentError("CUDA axial guide Hall checkpoint work identities differ"))
        h.boundary_work
    end
    f.sbp_defect == f.raw_power + hall_boundary + f.current_work + sum(f.poynting) &&
        f.magnetic_change ==
        f.raw_power + hall_boundary + f.sat_work + f.assembly_work + f.time_defect &&
        ions.wall_impulse[1] <= 0 <= ions.wall_impulse[2] ||
        throw(ArgumentError("CUDA axial Open Hall checkpoint work identities differ"))
    return nothing
end

# Deposit the same rounded CIC products as the device. Atomic ordering may
# change the sum. Reconstruct charge and momentum from n and ui, allowing
# one rounded density division and one rounded velocity division. The host
# sum and its absolute majorant each incur at most k additional roundings.
_aoh_term(::Type{Float64}, x) = x
_aoh_term(::Type{_AOHQ}, x) = _CH._exact_rational(x)

function _aoh_check_deposition(f, rows, opening, c, ::Type{T} = Float64) where {T}
    totals = zeros(T, 4, c.n)
    absolute = zeros(T, 4, c.n)
    terms = zeros(Int, c.n)
    for (s, row) in enumerate(rows)
        x, v = opening === nothing ? (row.x[1], row.v) : (opening[s].x, opening[s].v)
        # An opening orbit occupies the unchanged prefix of the endpoint
        # rows. Reservoir markers enter only after that step's flight.
        for p in eachindex(x)
            iszero(row.weight[p]) && continue
            r = x[p] == c.L ? Float64(c.n - 1) : x[p] / c.dx
            !_ch_zero(r) ||
                _ch_zero(x[p]) ||
                throw(ArgumentError("CUDA axial checkpoint lost a CIC coordinate"))
            base = floor(Int, r)
            0 <= base < c.n || throw(ArgumentError("CUDA axial checkpoint CIC cell outside grid"))
            fraction = r - base
            q = row.q * row.weight[p]
            local_values = (q, q * v[1][p], q * v[2][p], q * v[3][p])
            all(_ch_supported, local_values) &&
                q > 0 &&
                all(d -> iszero(v[d][p]) || !iszero(local_values[d+1]), 1:3) ||
                throw(ArgumentError("CUDA axial checkpoint moment product outside native range"))
            for (offset, shape) in enumerate((1.0 - fraction, fraction))
                iszero(shape) && continue
                i = min(c.n, base + offset)
                terms[i] += 1
                for j = 1:4
                    rounded = local_values[j] * shape
                    _ch_supported(rounded) && (iszero(local_values[j]) || !iszero(rounded)) ||
                        throw(
                            ArgumentError("CUDA axial checkpoint CIC product outside native range"),
                        )
                    value = _aoh_term(T, rounded)
                    totals[j, i] += value
                    absolute[j, i] += abs(value)
                end
            end
        end
    end
    if T === Float64 && !all(isfinite, absolute)
        # Large counter-streaming momenta can cancel on device even when
        # their absolute sum is outside Float64. Preserve such checkpoints.
        return _aoh_check_deposition(f, rows, opening, c, _AOHQ)
    end
    Q = _CH._exact_rational
    u = Q(eps(Float64)) / 2
    for i = 1:c.n
        k = terms[i]
        k > 0 && (2k + 2) * u < 1 ||
            throw(ArgumentError("CUDA axial checkpoint lacks a resolved node inventory"))
        device = (k + 2) * u / (1 - (k + 2) * u)
        host = T === Float64 ? k * u / (1 - k * u) : zero(u)
        bound = (device + host) / (1 - host)
        charge = Q(f.n[i]) * Q(_aoh_volume(i, c.n, c.dx))
        for j = 1:4
            stored = j == 1 ? charge : charge * Q(f.ui[j-1][i])
            exact = T === Float64 ? Q(totals[j, i]) : totals[j, i]
            magnitude = T === Float64 ? Q(absolute[j, i]) : absolute[j, i]
            abs(stored - exact) <= bound * magnitude ||
                throw(ArgumentError("CUDA axial checkpoint particle moments differ at node $i"))
        end
    end
    return nothing
end

function _aoh_validate_host_state(s, st)
    reservoirs = _aoh_reservoirs(st.config)
    absorbs = _aoh_has_outflow(st.config)
    schema, keys = _aoh_checkpoint_layout(st.config)
    _ch_keys(s, keys)
    s.integrator === :cuda_axial_open_hall &&
        s.schema === schema &&
        typeof(s.configuration) === typeof(st.config) &&
        isequal(s.configuration, st.config) || throw(
        ArgumentError("CUDA axial Open Hall checkpoint family or fixed configuration differs"),
    )
    s.step isa Int &&
        s.step >= 0 &&
        s.time isa Float64 &&
        isequal(s.time, _CH._fixed_step_replayed_time(st.config.dt, s.step)) ||
        throw(ArgumentError("CUDA axial Open Hall checkpoint clock does not replay"))
    live_counts, opening_counts = if absorbs
        _aoh_saved_flux_counts(s, st.config)
    else
        _aoh_population_counts(st.config, s.step), _aoh_population_counts(st.config, max(0, s.step - 1))
    end
    if reservoirs !== nothing
        expected = _aoh_reservoir_ledger(st.config, s.step)
        typeof(s.injection) === typeof(expected) && isequal(s.injection, expected) || throw(
            ArgumentError(
                "CUDA axial reservoir checkpoint inventory or work differs from its ordinal clock",
            ),
        )
        s.step == 0 || _aoh_birth_plan(st.config, s.step)
    end
    _aoh_validate_work(s.cumulative, st.config)
    arrays = AbstractArray[_aoh_validate_host_fields(s.fields, st.config)...]
    if s.step == 0
        s.opening === nothing &&
            s.opening_ions === nothing &&
            s.last === nothing &&
            s.cumulative == _aoh_zero_report(st.config) ||
            throw(ArgumentError("unstepped CUDA axial Open Hall checkpoint carries work"))
    else
        append!(arrays, _aoh_validate_host_fields(s.opening, st.config))
        s.opening_ions isa Vector && length(s.opening_ions) == length(st.species) ||
            throw(ArgumentError("CUDA axial Open Hall checkpoint lacks its opening populations"))
        for (k, orbit) in enumerate(s.opening_ions)
            _ch_keys(orbit, absorbs ? (:x, :v, :weight, :id, :tag) : (:x, :v))
            orbit.v isa NTuple{3,Vector{Float64}} ||
                throw(ArgumentError("CUDA axial Open Hall opening velocity layout differs"))
            for a in (orbit.x, orbit.v...)
                _ch_host_vector(a, Float64, opening_counts[k])
                push!(arrays, a)
            end
            _ch_host_supported((orbit.x, orbit.v...))
            all(x -> 0 <= x <= st.config.L, orbit.x) ||
                throw(ArgumentError("CUDA axial Open Hall opening position outside the domain"))
            if absorbs
                _ch_host_vector(orbit.weight, Float64, opening_counts[k])
                _ch_host_vector(orbit.id, UInt64, opening_counts[k])
                _ch_host_vector(orbit.tag, UInt32, opening_counts[k])
                _ch_host_supported((orbit.weight,))
                all(>=(0.0), orbit.weight) ||
                    throw(ArgumentError("CUDA axial outflow opening weight is negative"))
                append!(arrays, (orbit.weight, orbit.id, orbit.tag))
            end
        end
        _aoh_validate_work(s.last, st.config)
        if s.step == 1
            s.cumulative == s.last || throw(
                ArgumentError("CUDA axial Open Hall first receipt differs from cumulative work"),
            )
        end
        cumulative, latest = s.cumulative.ions.wall_impulse, s.last.ions.wall_impulse
        cumulative[1] <= latest[1] <= 0 <= latest[2] <= cumulative[2] ||
            throw(ArgumentError("CUDA axial Open Hall cumulative wall impulse is inconsistent"))
    end
    s.species isa Vector && length(s.species) == length(st.species) ||
        throw(ArgumentError("CUDA axial Open Hall checkpoint population layout differs"))
    positive_weight = false
    for (i, row) in enumerate(s.species)
        _ch_keys(row, _CH_PARTICLE_KEYS)
        row.q isa Float64 && row.m isa Float64 && isequal((row.q, row.m), st.config.scalars[i]) ||
            throw(ArgumentError("CUDA axial Open Hall checkpoint species factors differ"))
        count = live_counts[i]
        row.x isa Tuple{Vector{Float64}} && row.v isa NTuple{3,Vector{Float64}} ||
            throw(ArgumentError("CUDA axial Open Hall checkpoint needs D1/3V host populations"))
        physical = (row.x..., row.v..., row.weight)
        for a in physical
            _ch_host_vector(a, Float64, count)
        end
        _ch_host_vector(row.id, UInt64, count)
        _ch_host_vector(row.tag, UInt32, count)
        _ch_host_supported(physical)
        all(x -> 0 <= x <= st.config.L, row.x[1]) && all(>=(0.0), row.weight) ||
            throw(ArgumentError("CUDA axial Open Hall checkpoint particle domain differs"))
        positive_weight |= any(>(0.0), row.weight)
        append!(arrays, (physical..., row.id, row.tag))
    end
    positive_weight ||
        throw(ArgumentError("CUDA axial Open Hall checkpoint requires positive ion inventory"))
    _CH._mixed_noalias(arrays, "CUDA axial Open Hall checkpoint")
    if absorbs
        _aoh_validate_outflow_host(s, st.config)
    elseif reservoirs !== nothing
        _aoh_check_reservoir_provenance(st.config, s.species, s.step)
    end
    _CH._boris_accuracy_mode() || throw(
        ArgumentError("CUDA axial moment replay requires nearest rounding and gradual underflow"),
    )
    _aoh_check_deposition(s.fields, s.species, nothing, st.config)
    if s.step > 0
        rows, orbits =
            absorbs ? (_aoh_outflow_opening_rows(s, st.config), nothing) :
            (s.species, s.opening_ions)
        _aoh_check_deposition(s.opening, rows, orbits, st.config)
    end
    return nothing
end

_aoh_upload(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)

function _aoh_upload_fields(f)
    return _CUDAHybridFields(
        _aoh_upload(f.n),
        map(_aoh_upload, f.ui),
        map(_aoh_upload, f.B),
        map(_aoh_upload, f.E),
        map(_aoh_upload, f.J),
        _aoh_upload(f.pe),
        map(_aoh_upload, f.gradp),
        _aoh_upload(f.ninv),
        nothing,
        nothing,
    )
end

_aoh_completed_fields(f) = (f.E..., f.J..., f.pe, f.gradp..., f.ninv)
function _aoh_validate_completed!(st, saved)
    scratch = st.candidate
    foreach(copyto!, scratch.B, saved.B)
    _aoh_complete_fields!(st, scratch, saved)
    _ch_launch!(
        st,
        "checkpoint Ohm replay",
        _aoh_equal_fields!,
        st.config.n,
        _aoh_completed_fields(scratch),
        _aoh_completed_fields(saved),
    )
    return nothing
end

function _aoh_upload_particles(rows)
    return _CHParticle[
        _CH.ParticleSet{1,Float64}(
            map(_aoh_upload, row.x),
            map(_aoh_upload, row.v),
            _aoh_upload(row.weight),
            _aoh_upload(row.id),
            _aoh_upload(row.tag),
            row.q,
            row.m,
        ) for row in rows
    ]
end

function _aoh_compare_particles!(st, replay, particles)
    for (expected, ps) in zip(replay, particles)
        count = length(ps.weight)
        length(expected.weight) == count ||
            throw(ArgumentError("CUDA axial checkpoint replay population count differs"))
        _ch_launch!(
            st,
            "checkpoint axial ion replay",
            _aoh_equal_fields!,
            count,
            (expected.x[1], expected.v...),
            (ps.x[1], ps.v...),
        )
        if expected.id !== ps.id
            _ch_launch!(
                st,
                "checkpoint axial ion metadata",
                _aoh_equal_birth_metadata!,
                count,
                expected.weight,
                expected.id,
                expected.tag,
                ps.weight,
                ps.id,
                ps.tag,
            )
        end
    end
    return nothing
end

function _aoh_replay_ions!(st, saved, opening, particles, motion)
    orbits =
        [_AOHOrbit(_aoh_upload(orbit.x), map(_aoh_upload, orbit.v)) for orbit in saved.opening_ions]
    workspace = map(motion, orbits) do out, orbit
        n = length(orbit.x)
        return length(out.x) == n ? out : _aoh_motion(n)
    end
    # The magnetic replay leaves the accepted B in the candidate.
    # The actual kick uses this B and frozen opening ion moments.
    _aoh_complete_fields!(st, st.candidate, opening)
    ions = _aoh_advance_ions!(st, particles, st.candidate.E, st.candidate.B, orbits, workspace)
    isequal(ions, saved.last.ions) ||
        throw(ArgumentError("CUDA axial Open Hall ion force or wall work differs from replay"))
    plan = _aoh_birth_plan(st.config, saved.step)
    replay, _ = _aoh_candidate_populations(st, particles, workspace, plan)
    _aoh_compare_particles!(st, replay, particles)
    return orbits
end

function _CH._restore_checkpoint_state!(
    st::_ResidentCUDAAxialOpenHall,
    species::AbstractVector,
    input,
)
    _aoh_validate_host_state(input, st)
    s = deepcopy(input)
    prepared = _aoh_scope(st) do
        _aoh_admit(st, species; ready = false)
        fields = _aoh_upload_fields(s.fields)
        opening = s.opening === nothing ? st.opening : _aoh_upload_fields(s.opening)
        _aoh_field_values(st, fields)
        _aoh_validate_completed!(st, fields)
        if s.step > 0
            _aoh_field_values(st, opening)
            _aoh_validate_completed!(st, opening)
            replay = _aoh_advance_field!(st, st.candidate.B, opening)
            _ch_launch!(
                st,
                "checkpoint field endpoint replay",
                _aoh_equal_fields!,
                st.config.n,
                st.candidate.B,
                fields.B,
            )
            isequal(replay, s.last.field) || throw(
                ArgumentError("CUDA axial Open Hall checkpoint stage work differs from replay"),
            )
        end
        particles = _aoh_upload_particles(s.species)
        motion = map(st.motion, particles) do old, ps
            n = length(ps.weight)
            return length(old.x) == n ? old : _aoh_motion(n)
        end
        opening_ions, flux = if st.flux !== nothing
            _aoh_restore_outflow!(st, s, opening, particles, motion)
        elseif s.step == 0
            orbits = map(st.opening_ions, particles) do old, ps
                n = length(ps.weight)
                return length(old.x) == n ? old : _aoh_orbit(n)
            end
            (orbits, nothing)
        else
            (_aoh_replay_ions!(st, s, opening, particles, motion), nothing)
        end
        bindings = map(_ch_binding, particles)
        CUDA.synchronize(st.stream)
        (; fields, opening, opening_ions, particles, bindings, motion, flux)
    end
    for (out, ps) in zip(st.species, prepared.particles)
        out.x, out.v = ps.x, ps.v
        out.weight, out.id, out.tag = ps.weight, ps.id, ps.tag
    end
    st.opening_ions, st.motion = prepared.opening_ions, prepared.motion
    st.flux = prepared.flux
    st.fields, st.opening, st.binding = prepared.fields, prepared.opening, prepared.bindings
    st.time, st.step, st.last, st.cumulative = s.time, s.step, s.last, s.cumulative
    st.initialized = true
    return st
end

_CH._validate_checkpoint_state(s, st::_ResidentCUDAAxialOpenHall) = _aoh_validate_host_state(s, st)
_CH._checkpoint_state(st::_ResidentCUDAAxialOpenHall, species::AbstractVector) =
    _aoh_snapshot_locked(st, species)

function _CH.save_checkpoint(
    path::AbstractString,
    st::_ResidentCUDAAxialOpenHall,
    species::AbstractVector = st.species,
)
    _aoh_acquire(st)
    try
        return _CH._save_checkpoint(path, st, _aoh_snapshot_locked(st, species))
    finally
        _aoh_release(st)
    end
end

function _CH.load_checkpoint!(
    st::_ResidentCUDAAxialOpenHall,
    species::AbstractVector,
    path::AbstractString,
)
    _aoh_acquire(st)
    try
        return _CH._restore_checkpoint_state!(st, species, Serialization.deserialize(path))
    finally
        _aoh_release(st)
    end
end
_CH.load_checkpoint!(st::_ResidentCUDAAxialOpenHall, path::AbstractString) =
    _CH.load_checkpoint!(st, st.species, path)

function _aoh_archive_boundary(config)
    if _aoh_has_outflow(config)
        faces = map(b -> b ? "absorbing" : "specular", config.ion_outflow.absorbing)
        sources = _aoh_reservoirs(config) === nothing ? "" : " and finite cold emitters"
        return "axial magnetic upwind SAT, left $(faces[1]) and right $(faces[2]) ions" * sources
    end
    return _aoh_reservoirs(config) === nothing ? "axial magnetic upwind SAT and specular ions" :
           "axial magnetic upwind SAT, specular ions and finite cold emitters"
end

function _CH.archive_run(
    path::AbstractString,
    st::_ResidentCUDAAxialOpenHall,
    species::AbstractVector = st.species;
    boundary_desc::AbstractString = _aoh_guide(st.config) === nothing ?
                                    _aoh_archive_boundary(st.config) :
                                    _aoh_archive_boundary(st.config) *
                                    " and prescribed Hall electric traces",
    kwargs...,
)
    _aoh_acquire(st)
    try
        return _CH._archive_run(
            path,
            st,
            _aoh_snapshot_locked(st, species);
            boundary_desc,
            kwargs...,
        )
    finally
        _aoh_release(st)
    end
end

function _CH.load_archive!(
    st::_ResidentCUDAAxialOpenHall,
    species::AbstractVector,
    path::AbstractString,
)
    _aoh_acquire(st)
    try
        return _CH._restore_checkpoint_state!(st, species, _CH.load_run(path).state)
    finally
        _aoh_release(st)
    end
end
_CH.load_archive!(st::_ResidentCUDAAxialOpenHall, path::AbstractString) =
    _CH.load_archive!(st, st.species, path)
