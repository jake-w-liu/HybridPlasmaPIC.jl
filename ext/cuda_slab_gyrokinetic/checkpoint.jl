const _CGK_PAYLOAD = (
    :integrator,
    :schema,
    :configuration,
    :time,
    :step,
    :species,
    :previous,
    :fields,
    :report,
    :moments,
    :initial_energy,
    :evolution_work,
    :last_work,
    :runtime,
)
const _CGK_SPECIES = (:X, :vpar, :mu, :weight, :id, :tag, :q, :m)
const _CGK_RUNTIME_KEYS = (:julia, :cuda, :cufft, :device_name, :device_capability)

function _cgk_runtime(st)
    return (;
        julia = string(VERSION),
        cuda = string(Base.pkgversion(CUDA)),
        cufft = string(Base.pkgversion(CUDA.cuFFT)),
        device_name = CUDA.name(st.device),
        device_capability = string(CUDA.capability(st.device)),
    )
end

function _cgk_host_vector!(arrays, a, type, n)
    _ch_host_vector(a, type, n)
    type === Float64 && _ch_host_supported((a,))
    push!(arrays, a)
    return nothing
end

function _cgk_host_phase!(arrays, X, vpar, n, L)
    X isa NTuple{3,Vector{Float64}} ||
        throw(ArgumentError("$_CGK_CONTEXT checkpoint requires three host gyrocentre coordinates"))
    foreach(a -> _cgk_host_vector!(arrays, a, Float64, n), (X..., vpar))
    for d = 1:3
        all(x -> 0 <= x < L[d], X[d]) || throw(
            ArgumentError("$_CGK_CONTEXT checkpoint gyrocentre is outside the periodic chart"),
        )
    end
    return nothing
end

function _cgk_host_validate(saved, st)
    cfg = st.configuration
    _ch_keys(saved, _CGK_PAYLOAD)
    saved.integrator === :resident_cuda_slab_gyrokinetic_pic &&
        saved.schema === 1 &&
        isequal(saved.configuration, cfg) ||
        throw(ArgumentError("$_CGK_CONTEXT checkpoint family, grid or fixed policy differs"))
    saved.step isa Int &&
        saved.step >= 0 &&
        saved.time isa Float64 &&
        isequal(saved.time, _CH._fixed_step_replayed_time(cfg.dt, saved.step)) || throw(
        ArgumentError("$_CGK_CONTEXT checkpoint clock differs from the completed macro state"),
    )
    _ch_keys(saved.runtime, _CGK_RUNTIME_KEYS)
    all(x -> x isa String && !isempty(x), values(saved.runtime)) ||
        throw(ArgumentError("$_CGK_CONTEXT runtime provenance must be strings"))
    saved.report isa _CGKReport &&
        saved.moments isa _CGKMoments &&
        all(isfinite, values(saved.moments)) &&
        all(x -> x isa _CGKQ, (saved.initial_energy, saved.evolution_work, saved.last_work)) &&
        saved.initial_energy >= 0 &&
        _cgk_energy(saved.moments) == saved.initial_energy + saved.evolution_work ||
        throw(ArgumentError("$_CGK_CONTEXT checkpoint kinetic/field ledger differs"))
    if iszero(saved.step)
        iszero(saved.last_work) && iszero(saved.evolution_work) ||
            throw(ArgumentError("$_CGK_CONTEXT initial checkpoint cannot contain evolution work"))
    end
    saved.species isa Vector &&
        saved.previous isa Vector &&
        length(saved.species) == length(saved.previous) == length(cfg.counts) ||
        throw(ArgumentError("$_CGK_CONTEXT checkpoint populations differ"))
    _ch_keys(saved.fields, (:rho, :phi))
    arrays = AbstractArray[]
    foreach(a -> _cgk_host_vector!(arrays, a, Float64, cfg.grid.size), saved.fields)
    for (p, old, n, (q, m, _), num) in
        zip(saved.species, saved.previous, cfg.counts, cfg.factors, cfg.inventory.number)
        _ch_keys(p, _CGK_SPECIES)
        _ch_keys(old, (:X, :vpar))
        p.q isa Float64 && p.m isa Float64 && isequal((p.q, p.m), (q, m)) ||
            throw(ArgumentError("$_CGK_CONTEXT checkpoint species factors differ"))
        _cgk_host_phase!(arrays, p.X, p.vpar, n, cfg.grid.L)
        _cgk_host_phase!(arrays, old.X, old.vpar, n, cfg.grid.L)
        _cgk_host_vector!(arrays, p.id, UInt64, n)
        _cgk_host_vector!(arrays, p.tag, UInt32, n)
        foreach(a -> _cgk_host_vector!(arrays, a, Float64, n), (p.mu, p.weight))
        all(>=(0), p.mu) && all(>=(0), p.weight) && _CH._exact_float_sum(p.weight) == num ||
            throw(ArgumentError("$_CGK_CONTEXT checkpoint fixed full-f inventory differs"))
    end
    for i in eachindex(arrays), j = 1:(i-1)
        _CH._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("$_CGK_CONTEXT checkpoint arrays must be detached"))
    end
    return nothing
end

_CH._validate_checkpoint_state(saved, st::_ResidentCUDASlabGyrokinetic) =
    _cgk_host_validate(saved, st)

function _cgk_compare_vectors!(st, label, actual, expected)
    for (a, b) in zip(actual, expected)
        _ch_launch!(st, label, _cye_replay_fields!, length(a), (a,), (b,))
    end
    return nothing
end

_cgk_compare_fields!(st, actual, expected) =
    _cgk_compare_vectors!(st, "gyrokinetic synchronized endpoint fields", actual, expected)

function _cgk_replay!(
    st,
    current,
    previous,
    fields,
    step,
    report,
    moments,
    starting_energy,
    last_work,
)
    if iszero(step)
        for (endpoint, opening) in zip(current, previous)
            _cgk_compare_vectors!(st, "gyrokinetic initial phase", endpoint, opening)
        end
        field_report, field_energy = _cgk_field!(st, st.next_fields, current)
        measured = _cgk_moments(st, current, field_energy)
    else
        field_report, measured, opening = _cgk_propose!(st, previous, st.candidate, st.next_fields)
        for (endpoint, replay) in zip(current, st.candidate)
            _cgk_compare_vectors!(st, "gyrokinetic replayed RK4 endpoint", endpoint, replay)
        end
        prior_energy = _cgk_energy(opening)
        _cgk_energy(measured) - prior_energy == last_work &&
            (step != 1 || starting_energy == prior_energy) ||
            throw(ArgumentError("$_CGK_CONTEXT accepted work did not replay"))
    end
    _cgk_compare_fields!(st, fields, st.next_fields)
    isequal(report, field_report) && isequal(moments, measured) ||
        throw(ArgumentError("$_CGK_CONTEXT endpoint field or kinetic diagnostics did not replay"))
    return nothing
end

_cgk_host_motion(u) = (X = (Array(u[1]), Array(u[2]), Array(u[3])), vpar = Array(u[4]))

function _cgk_snapshot(st)
    _cgk_replay!(
        st,
        st.phase,
        st.previous,
        st.fields,
        st.step,
        st.report,
        st.moments,
        st.initial_energy,
        st.last_work,
    )
    species = map(st.species, st.phase, collect(st.configuration.factors)) do p, u, (q, m, _)
        return merge(
            _cgk_host_motion(u),
            (
                mu = Array(p.mu),
                weight = Array(p.weight),
                id = Array(p.id),
                tag = Array(p.tag),
                q = q,
                m = m,
            ),
        )
    end
    return (;
        integrator = :resident_cuda_slab_gyrokinetic_pic,
        schema = 1,
        configuration = deepcopy(st.configuration),
        time = st.time,
        step = st.step,
        species,
        previous = map(_cgk_host_motion, st.previous),
        fields = (rho = Array(st.fields.rho), phi = Array(st.fields.phi)),
        report = st.report,
        moments = st.moments,
        initial_energy = st.initial_energy,
        evolution_work = st.evolution_work,
        last_work = st.last_work,
        runtime = _cgk_runtime(st),
    )
end

function _cgk_restore!(st, saved)
    _cgk_host_validate(saved, st)
    for (p, checkpoint) in zip(st.species, saved.species)
        admitted = (p.mu, p.weight, p.id, p.tag)
        input = map(
            _ch_device_vector,
            (checkpoint.mu, checkpoint.weight, checkpoint.id, checkpoint.tag),
        )
        _cgk_compare_vectors!(st, "gyrokinetic restored fixed marker metadata", admitted, input)
    end
    current = _CGKPhase[map(_ch_device_vector, (p.X..., p.vpar)) for p in saved.species]
    previous = _CGKPhase[map(_ch_device_vector, (p.X..., p.vpar)) for p in saved.previous]
    fields = (rho = _ch_device_vector(saved.fields.rho), phi = _ch_device_vector(saved.fields.phi))
    _cgk_replay!(
        st,
        current,
        previous,
        fields,
        saved.step,
        saved.report,
        saved.moments,
        saved.initial_energy,
        saved.last_work,
    )
    CUDA.synchronize(st.stream)
    st.phase, st.previous, st.fields = current, previous, fields
    st.time, st.step, st.report, st.moments = saved.time, saved.step, saved.report, saved.moments
    st.initial_energy, st.evolution_work, st.last_work =
        saved.initial_energy, saved.evolution_work, saved.last_work
    return st
end

_CH.cuda_slab_gyrokinetic_snapshot(st::_ResidentCUDASlabGyrokinetic) =
    _cgk_operation(() -> _cgk_snapshot(st), st)

function _CH.save_checkpoint(path::AbstractString, st::_ResidentCUDASlabGyrokinetic)
    return _cgk_operation(st) do
        _CH._save_checkpoint(path, st, _cgk_snapshot(st))
    end
end

function _CH.load_checkpoint!(st::_ResidentCUDASlabGyrokinetic, path::AbstractString)
    return _cgk_operation(st) do
        _cgk_restore!(st, Serialization.deserialize(path))
    end
end

function _CH.archive_run(path::AbstractString, st::_ResidentCUDASlabGyrokinetic; kwargs...)
    return _cgk_operation(st) do
        _CH._archive_run(path, st, _cgk_snapshot(st); kwargs...)
    end
end

function _CH.load_archive!(st::_ResidentCUDASlabGyrokinetic, path::AbstractString)
    return _cgk_operation(st) do
        _cgk_restore!(st, _CH.load_run(path).state)
    end
end
