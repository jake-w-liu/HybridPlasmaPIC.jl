const _CESR_PAYLOAD = (
    :integrator,
    :schema,
    :configuration,
    :poisson_multiplier,
    :phase,
    :time,
    :step,
    :species,
    :proper,
    :previous,
    :fields,
    :receipt,
    :initial_energy,
    :evolution_work,
    :runtime,
)

function _cesr_host_array!(arrays, a, type, n)
    _ch_host_vector(a, type, n)
    type === Float64 && _ch_host_supported((a,))
    push!(arrays, a)
    return nothing
end

function _cesr_host_phase!(arrays, x, v, u, n, L)
    v isa NTuple{3,Vector{Float64}} && u isa NTuple{3,Vector{Float64}} || throw(
        ArgumentError(
            "$_CESR_CONTEXT checkpoint requires three physical and proper velocity vectors",
        ),
    )
    for a in (x, v..., u...)
        _cesr_host_array!(arrays, a, Float64, n)
    end
    all(a -> 0 <= a < L, x) ||
        throw(ArgumentError("$_CESR_CONTEXT checkpoint position is outside the periodic chart"))
    return nothing
end

function _cesr_host_validate(saved, st)
    cfg = st.configuration
    _ch_keys(saved, _CESR_PAYLOAD)
    saved.integrator === :cuda_relativistic_electrostatic_d1 &&
        saved.schema === 1 &&
        saved.phase === :synchronized_proper_integer &&
        isequal(saved.configuration, cfg) || throw(
        ArgumentError("$_CESR_CONTEXT checkpoint family, grid or fixed motion policy differs"),
    )
    saved.step isa Int &&
        saved.step >= 0 &&
        saved.time isa Float64 &&
        isequal(saved.time, _CH._fixed_step_replayed_time(cfg.dt, saved.step)) ||
        throw(ArgumentError("$_CESR_CONTEXT checkpoint clock differs from its completed phase"))
    _ch_keys(saved.runtime, _CH_RUNTIME_KEYS)
    all(x -> x isa String && !isempty(x), values(saved.runtime)) ||
        throw(ArgumentError("$_CESR_CONTEXT checkpoint runtime provenance must contain strings"))
    n, L = only(cfg.n), only(cfg.L)
    _ch_host_vector(saved.poisson_multiplier, ComplexF64, n)
    isequal(saved.poisson_multiplier, last(_ces_metadata(cfg.n, cfg.L))) ||
        throw(ArgumentError("$_CESR_CONTEXT checkpoint Fourier operator differs"))
    saved.receipt isa _CESRReceipt &&
        all(
            isfinite,
            (
                saved.receipt.kinetic_energy,
                saved.receipt.electric_energy,
                saved.receipt.kick_work,
                saved.receipt.momentum...,
            ),
        ) &&
        min(saved.receipt.kinetic_energy, saved.receipt.electric_energy) >= 0 &&
        saved.initial_energy isa _CESR_Q &&
        saved.initial_energy >= 0 &&
        saved.evolution_work isa _CESR_Q &&
        saved.initial_energy + saved.evolution_work == _cesr_energy(saved.receipt) ||
        throw(ArgumentError("$_CESR_CONTEXT checkpoint represented energy ledger differs"))
    if iszero(saved.step)
        iszero(saved.evolution_work) ||
            throw(ArgumentError("$_CESR_CONTEXT initial checkpoint cannot carry evolution work"))
    end
    saved.species isa Vector &&
        saved.previous isa Vector &&
        saved.proper isa Vector &&
        length(saved.species) ==
        length(saved.previous) ==
        length(saved.proper) ==
        length(cfg.counts) ||
        throw(ArgumentError("$_CESR_CONTEXT checkpoint population layout differs"))
    arrays = AbstractArray[]
    _ch_keys(saved.fields, (:rho, :Ex))
    _cesr_host_array!(arrays, saved.fields.rho, Float64, n)
    _cesr_host_array!(arrays, saved.fields.Ex, Float64, n)
    for (p, old, proper, k, (q, m)) in
        zip(saved.species, saved.previous, saved.proper, cfg.counts, cfg.species)
        _ch_keys(p, _CH_PARTICLE_KEYS)
        _ch_keys(old, (:x, :v, :u))
        isequal((p.q, p.m), (q, m)) &&
            p.q isa Float64 &&
            p.m isa Float64 &&
            p.x isa Tuple{Vector{Float64}} ||
            throw(ArgumentError("$_CESR_CONTEXT checkpoint species factors or spatial axes differ"))
        _cesr_host_phase!(arrays, only(p.x), p.v, proper, k, L)
        _cesr_host_phase!(arrays, old.x, old.v, old.u, k, L)
        _cesr_host_array!(arrays, p.weight, Float64, k)
        _cesr_host_array!(arrays, p.id, UInt64, k)
        _cesr_host_array!(arrays, p.tag, UInt32, k)
        all(>=(0.0), p.weight) ||
            throw(ArgumentError("$_CESR_CONTEXT checkpoint weight is negative"))
    end
    for i in eachindex(arrays), j = 1:(i-1)
        _CH._particle_arrays_mightalias(arrays[i], arrays[j]) &&
            throw(ArgumentError("$_CESR_CONTEXT checkpoint arrays must be detached"))
    end
    return nothing
end

_CH._validate_checkpoint_state(saved, st::_ResidentCUDARelativisticES) =
    _cesr_host_validate(saved, st)

function _cesr_compare_vectors!(st, label, actual, expected)
    for (x, y) in zip(actual, expected)
        _ch_launch!(st, label, _cye_replay_fields!, length(x), (x,), (y,))
    end
    return nothing
end

function _cesr_replay!(st, species, latest, previous, fields, receipt, step, initial)
    _cesr_boundary(st, species, latest)
    _cesr_boundary(st, species, previous)
    old_fields = _ces_fields(only(st.g.n))
    _cesr_solve!(st, old_fields, previous, species)
    fill!(st.metric_bins, Int64(0))
    for (p, row) in zip(species, previous)
        _ch_launch!(
            st,
            "relativistic replay opening kinetic energy",
            _cesr_opening_metrics!,
            length(row.x),
            st.metric_bins,
            row.u,
            p.weight,
            p.m,
            st.configuration.c,
        )
    end
    opening = _cesr_metrics!(st, old_fields)
    if iszero(step)
        for (end_row, old_row) in zip(latest, previous)
            _cesr_compare_vectors!(
                st,
                "relativistic seed replay",
                _cesr_phase_arrays(end_row),
                _cesr_phase_arrays(old_row),
            )
        end
        _cesr_compare_vectors!(
            st,
            "relativistic seed fields",
            _ces_arrays(fields),
            _ces_arrays(old_fields),
        )
        isequal(receipt, opening) && initial == _cesr_energy(opening) ||
            throw(ArgumentError("$_CESR_CONTEXT initial energy or mass-shell state did not replay"))
        return nothing
    end
    if step == 1
        initial == _cesr_energy(opening) ||
            throw(ArgumentError("$_CESR_CONTEXT first step opening energy differs"))
    end
    reproduced = _cesr_propose!(
        st,
        species,
        previous,
        old_fields,
        st.candidate,
        st.candidate_fields,
        opening,
    )
    for (end_row, replay) in zip(latest, st.candidate)
        _cesr_compare_vectors!(
            st,
            "relativistic replayed endpoint",
            _cesr_phase_arrays(end_row),
            _cesr_phase_arrays(replay),
        )
    end
    _cesr_compare_vectors!(
        st,
        "relativistic replayed electric field",
        _ces_arrays(fields),
        _ces_arrays(st.candidate_fields),
    )
    isequal(receipt, reproduced) && Base.tail(receipt.momentum) == Base.tail(opening.momentum) ||
        throw(
            ArgumentError(
                "$_CESR_CONTEXT latest kick work or perpendicular proper momentum did not replay",
            ),
        )
    return nothing
end

_cesr_host_motion(u) = (x = Array(u.x), v = map(Array, u.v), u = map(Array, u.u))

function _cesr_snapshot(st, species)
    multiplier = _ces_check_multiplier(st)
    _cesr_replay!(
        st,
        species,
        st.phase,
        st.previous,
        st.fields,
        st.receipt,
        st.step,
        st.initial_energy,
    )
    return (;
        integrator = :cuda_relativistic_electrostatic_d1,
        schema = 1,
        configuration = st.configuration,
        poisson_multiplier = multiplier,
        phase = :synchronized_proper_integer,
        time = st.time,
        step = st.step,
        species = map(_ch_host_particle, st.species),
        proper = [map(Array, row.u) for row in st.phase],
        previous = map(_cesr_host_motion, st.previous),
        fields = (rho = Array(st.fields.rho), Ex = Array(st.fields.Ex)),
        receipt = st.receipt,
        initial_energy = st.initial_energy,
        evolution_work = st.evolution_work,
        runtime = _ch_runtime(st),
    )
end

function _cesr_prepare_restore!(st, saved)
    _cesr_host_validate(saved, st)
    _ces_check_multiplier(st)
    loaded = _ch_restore_particles(saved.species)
    current = [
        _CESRPhase(only(p.x), p.v, map(_ch_device_vector, u)) for
        (p, u) in zip(loaded, saved.proper)
    ]
    prev = [
        _CESRPhase(
            _ch_device_vector(p.x),
            map(_ch_device_vector, p.v),
            map(_ch_device_vector, p.u),
        ) for p in saved.previous
    ]
    fields = _CUDAESFields(_ch_device_vector(saved.fields.rho), _ch_device_vector(saved.fields.Ex))
    _cesr_replay!(
        st,
        loaded,
        current,
        prev,
        fields,
        saved.receipt,
        saved.step,
        saved.initial_energy,
    )
    binding = _cesr_binding(loaded, current)
    CUDA.synchronize(st.stream)
    return () -> begin
        for (p, src) in zip(st.species, loaded)
            p.weight, p.id, p.tag = src.weight, src.id, src.tag
        end
        _cesr_publish_particles!(st, current, binding)
        st.phase, st.previous, st.fields = current, prev, fields
        st.initialized, st.time, st.step = true, saved.time, saved.step
        st.receipt = saved.receipt
        st.initial_energy, st.evolution_work = saved.initial_energy, saved.evolution_work
        return st
    end
end

function _CH.cuda_electrostatic_host_snapshot(
    st::_ResidentCUDARelativisticES,
    species::AbstractVector = st.species,
)
    return _cesr_operation(() -> _cesr_snapshot(st, species), st, species)
end

function _CH.cuda_electrostatic_host_diagnostics(
    st::_ResidentCUDARelativisticES,
    species::AbstractVector = st.species,
)
    return _cesr_operation(st, species) do
        _cesr_boundary(st, species)
        _cesr_charge_density!(st, st.candidate_fields.rho, st.phase, species)
        _cesr_compare_vectors!(
            st,
            "relativistic diagnostic charge",
            (st.candidate_fields.rho,),
            (st.fields.rho,),
        )
        _cesr_energy(st.receipt) == st.initial_energy + st.evolution_work ||
            throw(ArgumentError("$_CESR_CONTEXT diagnostic work ledger differs"))
        rho, Ex = Array(st.fields.rho), Array(st.fields.Ex)
        g = _CH.FourierGrid(st.g.n, st.g.L)
        n, Q = length(rho), _CH._exact_rational
        mean = _CH._exact_float_sum(rho) / n
        nyquist =
            iseven(n) ? sum(i -> isodd(i) ? Q(rho[i]) : -Q(rho[i]), eachindex(rho)) / n : nothing
        derivative = similar(Ex)
        _CH.gradient!((derivative,), Ex, g)
        all(isfinite, derivative) || throw(
            ArgumentError("$_CESR_CONTEXT stored field has an unrepresentable diagnostic gradient"),
        )
        residual = maximum(eachindex(rho)) do i
            projected = Q(rho[i]) - mean
            if nyquist !== nothing
                projected -= isodd(i) ? nyquist : -nyquist
            end
            abs(Q(derivative[i]) - projected)
        end
        return merge(
            (
                time = st.time,
                step = st.step,
                phase = :synchronized_proper_integer,
                c = st.configuration.c,
            ),
            st.receipt,
            (;
                total_energy = _cesr_energy(st.receipt),
                initial_energy = st.initial_energy,
                evolution_work = st.evolution_work,
                integrated_grid_charge = mean * n * Q(only(g.dx)),
                projected_mean_charge = mean,
                projected_nyquist_charge = nyquist,
                electric_mean = _CH._exact_float_sum(Ex) / n,
                projected_gauss_error = residual,
            ),
        )
    end
end

function _CH.save_checkpoint(
    path::AbstractString,
    st::_ResidentCUDARelativisticES,
    species::AbstractVector = st.species,
)
    return _cesr_operation(st, species) do
        _CH._save_checkpoint(path, st, _cesr_snapshot(st, species))
    end
end

_CH.load_checkpoint!(st::_ResidentCUDARelativisticES, path::AbstractString) =
    _CH.load_checkpoint!(st, st.species, path)

function _CH.load_checkpoint!(
    st::_ResidentCUDARelativisticES,
    species::AbstractVector,
    path::AbstractString,
)
    return _cesr_operation(st, species; initialized = false, publish = true) do
        _cesr_prepare_restore!(st, Serialization.deserialize(path))
    end
end

function _CH.archive_run(
    path::AbstractString,
    st::_ResidentCUDARelativisticES,
    species::AbstractVector = st.species;
    kwargs...,
)
    return _cesr_operation(st, species) do
        _CH._archive_run(path, st, _cesr_snapshot(st, species); kwargs...)
    end
end

_CH.load_archive!(st::_ResidentCUDARelativisticES, path::AbstractString) =
    _CH.load_archive!(st, st.species, path)

function _CH.load_archive!(
    st::_ResidentCUDARelativisticES,
    species::AbstractVector,
    path::AbstractString,
)
    return _cesr_operation(st, species; initialized = false, publish = true) do
        _cesr_prepare_restore!(st, _CH.load_run(path).state)
    end
end
