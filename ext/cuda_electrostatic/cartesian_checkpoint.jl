include("cartesian_proper_checkpoint.jl")

_cex_saved_growth(s) =
    haskey(s, :photo_source) ? s.photo_source.phase : get(s, :pair_source, nothing)

function _cex_host_state(s, st::_CartesianES{T}) where {T}
    c = st.configuration
    D = length(c.n)
    settings = _ces_bath(c)
    inventory = (
        :integrator,
        :schema,
        :configuration,
        :phase,
        :initialized,
        :time,
        :step,
        :species,
        :fields,
        :offsets,
        :runtime,
    )
    settings === nothing || (inventory = (inventory..., :bath_source, :bath_opening))
    _cexr(c) && (inventory = (inventory..., :proper, :previous))
    _ces_coulomb(c) === nothing || (inventory = (inventory..., :coulomb_source))
    supply, photo = _ces_pair_supply(c), _ces_photo_config(c)
    supply === nothing || (inventory = (inventory..., :pair_source))
    photo === nothing || (inventory = (inventory..., :photo_source))
    _ch_keys(s, inventory)
    configuration = _cx_ngp_configuration(st, c, _cx_saved_ngp(st, s))
    s.integrator === :cuda_electrostatic_cartesian &&
        s.schema === _cex_schema(c) &&
        typeof(s.configuration) === typeof(configuration) &&
        isequal(s.configuration, configuration) &&
        s.phase === _cex_phase(c) &&
        s.initialized === true ||
        throw(ArgumentError("CUDA electrostatic checkpoint configuration, family or phase differs"))
    _cex_clock(st, s.time, s.step)
    _ch_keys(s.runtime, _CH_RUNTIME_KEYS)
    all(v -> v isa String && !isempty(v), values(s.runtime)) ||
        throw(ArgumentError("invalid CUDA electrostatic runtime provenance"))
    arrays = _cx_host_particles(s.species, c, Val(D), T)
    _cex_signed(c) && _cex_bin_layout(s.species, c, st.shape)
    _cexr(c) && _cexr_host!(arrays, s, c, T, Val(D))
    if photo !== nothing
        _ces_photo_host_source(s, st, photo)
        push!(arrays, s.photo_source.lifetimes)
    elseif supply !== nothing
        _ces_pair_host_inventory(st, s, supply, s.pair_source)
    end
    bath_prior_weight = settings !== nothing && _cex_bath_host!(arrays, st, s, settings, T)
    _ces_coulomb(c) === nothing || _cex_coulomb_host!(arrays, s, T)
    if settings !== nothing && _ces_coulomb(c) !== nothing
        _cex_source_epochs(s.bath_source, s.coulomb_source.phase)
    end
    if T === Float32
        _cx_host_offsets!(arrays, s.offsets, s.species, c.L, s.step != 0, Val(D))
    else
        s.offsets === nothing || throw(ArgumentError("unexpected electrostatic displacement"))
    end
    f = s.fields
    _ch_keys(f, (:rho, :E))
    f.rho isa Array{T,D} &&
        f.E isa NTuple{3,Array{T,D}} &&
        size(f.rho) == c.n &&
        all(a -> size(a) == c.n, f.E) ||
        throw(ArgumentError("invalid CUDA electrostatic field storage"))
    all(d -> all(iszero, f.E[d]), D+1:3) ||
        throw(ArgumentError("nonzero inactive CUDA electric field"))
    _ch_host_supported((f.rho, f.E...))
    append!(arrays, (f.rho, f.E...))
    _CH._particle_arrays_overlap(arrays) &&
        throw(ArgumentError("CUDA electrostatic checkpoint arrays overlap"))
    return bath_prior_weight
end

function _CH._validate_checkpoint_state(s, st::_CartesianES)
    _cex_host_state(s, st)
    return nothing
end

function _cex_metadata(st)
    m = _CH.SpectralOperators._fourier_metadata(st.g.n, st.g.L)
    isequal(map(Array, st.g.k), m.kvec) ||
        throw(ArgumentError("CUDA electrostatic wave numbers changed"))
    return nothing
end

function _cex_replay!(st, rows, motion, s)
    if haskey(s, :coulomb_source)
        _ces_replay_coulomb!(st, s, rows, motion, s.coulomb_source.phase)
    end
    source = _cex_saved_growth(s)
    if haskey(s, :bath_source) && !iszero(s.step)
        b = s.bath_source
        step = _CH._counter_cell_word("CUDA electrostatic bath step", s.step, 1)
        newborn = source === nothing ? 0 : source.last_born
        total = _cex_bath_transfer!(st, rows, motion, b.epoch, step; replay = true, newborn)
        isequal(total, (b.last_work, b.last_momentum...)) ||
            throw(ArgumentError("Cartesian electrostatic bath transfer differs on replay"))
    end
    f = st.candidate
    copyto!(f.rho, s.fields.rho)
    _cex_scatter!(st, f, rows, map(ps -> ps.x, rows); replay = true, source)
    _cex_poisson_solve!(st, f)
    isequal(map(Array, f.E), s.fields.E) ||
        throw(ArgumentError("CUDA electrostatic field disagrees with saved charge"))
    if _cexr(st.configuration) && s.step > 0
        _cexr_replay!(st, rows, motion, s)
    end
    return nothing
end

function _cex_snapshot(st::_CartesianES{T}, species; checkpoint = false) where {T}
    return _ces_scope(st) do
        _cex_boundary(st, species)
        _cex_metadata(st)
        saved = (
            integrator = :cuda_electrostatic_cartesian,
            schema = _cex_schema(st.configuration),
            configuration = _cx_ngp_configuration(st, st.configuration),
            phase = _cex_phase(st.configuration),
            initialized = st.initialized,
            time = st.time,
            step = st.step,
            species = map(_ch_host_particle, st.species),
            fields = (rho = Array(st.fields.rho), E = map(Array, st.fields.E)),
            offsets = T === Float32 ? map(m -> map(Array, m.offsets.accepted), st.motion) : nothing,
            runtime = _ch_runtime(st),
        )
        if st.bath !== nothing
            opening = iszero(st.step) ? nothing : map(w -> map(Array, w.bath.before), st.motion)
            saved = merge(saved, (; bath_source = st.bath, bath_opening = opening))
        end
        if st.coulomb !== nothing
            before = map(st.motion) do w
                w.coulomb === nothing ? nothing : map(Array, w.coulomb.before)
            end
            saved = merge(saved, (; coulomb_source = (; phase = st.coulomb, before)))
        end
        if st.photo_stock !== nothing
            photo_source = (; phase = st.pair_supply, lifetimes = Array(st.photo_stock.lifetimes))
            saved = merge(saved, (; photo_source))
        elseif st.pair_supply !== nothing
            saved = merge(saved, (; pair_source = st.pair_supply))
        end
        _cexr(st.configuration) && (saved = merge(saved, _cexr_snapshot(st)))
        _cex_host_state(saved, st)
        checkpoint && _cex_replay!(st, st.species, st.motion, saved)
        return saved
    end
end

function _CH.cuda_electrostatic_host_snapshot(
    st::_CartesianES,
    species::AbstractVector = st.species,
)
    _ces_acquire(st)
    try
        return _cex_snapshot(st, species)
    finally
        _ces_release(st)
    end
end

# Tensor products of constant and even-axis checkerboard modes span
# exactly the arrays constant on each joint parity class. Subtracting
# each class mean projects out the full nullspace, including mixed modes.
function _cex_parity_means(rho::Array{T,D}) where {T,D}
    shape = map(n -> iseven(n) ? 2 : 1, size(rho))
    means = zeros(Rational{BigInt}, shape)
    group(I) = CartesianIndex(ntuple(d -> mod1(I[d], shape[d]), Val(D)))
    for I in CartesianIndices(rho)
        means[group(I)] += _CH._exact_rational(rho[I])
    end
    means ./= length(rho) ÷ length(means)
    return means, group
end

function _CH.cuda_electrostatic_host_diagnostics(
    st::_CartesianES,
    species::AbstractVector = st.species,
)
    s = _CH.cuda_electrostatic_host_snapshot(st, species)
    rho, E = s.fields.rho, s.fields.E
    g = _CH.FourierGrid(s.configuration.n, s.configuration.L)
    divergence = similar(rho)
    _CH.divergence!(divergence, E, g)
    all(isfinite, divergence) ||
        throw(ArgumentError("unrepresentable electrostatic diagnostic divergence"))
    Q = _CH._exact_rational
    means, group = _cex_parity_means(rho)
    error = maximum(CartesianIndices(rho)) do I
        abs(Q(divergence[I]) - (Q(rho[I]) - means[group(I)]))
    end
    proper = _cexr(s.configuration) ? _cexr_diagnostics(s) : nothing
    kinetic = proper === nothing ? _CH._kinetic_energy_rational(s.species) : proper.kinetic_energy
    volume = prod(Q, g.dx)
    electric = volume * _CH._field_square_sum_exact(E) / 2
    charge = _CH._exact_float_sum(rho)
    report = (
        time = s.time,
        step = s.step,
        phase = s.phase,
        kinetic_energy = kinetic,
        electric_energy = electric,
        total_energy = kinetic + electric,
        integrated_grid_charge = volume * charge,
        projected_mean_charge = charge / length(rho),
        projected_parity_means = means,
        electric_mean = map(a -> _CH._exact_float_sum(a) / length(a), E),
        projected_gauss_error = error,
    )
    if haskey(s, :coulomb_source)
        report = _ces_source_report(s, report)
        if _cex_collision_first(s.configuration) && !iszero(s.step)
            closing = map(s.species, s.bath_opening) do ps, velocities
                (; ps.m, ps.weight, v = isempty(velocities[1]) ? ps.v : velocities)
            end
            return _ces_coulomb_report(s, report, _CH._kinetic_energy_rational(closing), closing)
        end
        return _ces_coulomb_report(s, report, kinetic)
    end
    if proper !== nothing
        return merge(
            report,
            proper,
            (; total_energy_bounds = proper.kinetic_energy_bounds .+ electric),
        )
    end
    return _ces_source_report(s, report)
end

function _cex_restore!(st::_CartesianES{T,P}, species, s) where {T,P}
    prepared = _ces_scope(st) do
        _cex_storage(st, species; rebind = true)
        _cex_metadata(st)
        bath_prior_weight = _cex_host_state(s, st)
        D = length(st.g.n)
        rows = P[
            _CH.ParticleSet{D,T}(
                map(_ch_device_vector, r.x),
                map(_ch_device_vector, r.v),
                _ch_device_vector(r.weight),
                _ch_device_vector(r.id),
                _ch_device_vector(r.tag),
                r.q,
                r.m,
            ) for r in s.species
        ]
        settings = _ces_bath(st.configuration)
        motion = [
            _cex_motion(Val(D), T, length(ps.weight), st.configuration, i) for
            (i, ps) in enumerate(rows)
        ]
        if settings !== nothing && !iszero(s.step)
            for (w, before) in zip(motion, s.bath_opening)
                foreach(copyto!, w.bath.before, before)
            end
        end
        if T === Float32
            for (w, offsets) in zip(motion, s.offsets)
                foreach(copyto!, w.offsets.accepted, offsets)
            end
        end
        coulomb = if haskey(s, :coulomb_source)
            for (w, u) in zip(motion, s.coulomb_source.before)
                u === nothing || foreach(copyto!, w.coulomb.before, u)
            end
            s.coulomb_source.phase
        end
        _cexr(st.configuration) && _cexr_restore!(motion, s)
        _cex_values(st, rows, motion, s.step != 0)
        photo = get(s, :photo_source, nothing)
        stock = photo === nothing ? nothing : _ces_restore_photo_stock(st, photo, s)
        phase = _cex_saved_growth(s)
        prefix = if phase !== nothing
            before = _ces_pair_prefix(rows, phase.initial_counts)
            _cex_check_growth(st, rows, motion, phase, before, stock, s.time, s.step)
            before
        end
        _cx_ngp_scope(st, _cx_saved_ngp(st, s)) do
            _cex_replay!(st, rows, motion, s)
        end
        _cex_prepare(
            st,
            rows,
            motion,
            s.time,
            s.step,
            get(s, :bath_source, nothing),
            coulomb,
            phase,
            prefix,
            stock;
            bath_prior_weight,
        )
    end
    st.rounded_ngp = _cx_saved_ngp(st, s)
    return _cex_publish!(st, prepared)
end

function _CH.save_checkpoint(
    path::AbstractString,
    st::_CartesianES,
    species::AbstractVector = st.species,
)
    _ces_acquire(st)
    try
        return _CH._save_checkpoint(path, st, _cex_snapshot(st, species; checkpoint = true))
    finally
        _ces_release(st)
    end
end

function _CH.archive_run(
    path::AbstractString,
    st::_CartesianES,
    species::AbstractVector = st.species;
    kwargs...,
)
    _ces_acquire(st)
    try
        return _CH._archive_run(path, st, _cex_snapshot(st, species; checkpoint = true); kwargs...)
    finally
        _ces_release(st)
    end
end

_CH.load_checkpoint!(st::_CartesianES, path::AbstractString) =
    _CH.load_checkpoint!(st, st.species, path)
function _CH.load_checkpoint!(st::_CartesianES, species::AbstractVector, path::AbstractString)
    _ces_acquire(st)
    try
        return _cex_restore!(st, species, Serialization.deserialize(path))
    finally
        _ces_release(st)
    end
end

_CH.load_archive!(st::_CartesianES, path::AbstractString) = _CH.load_archive!(st, st.species, path)
function _CH.load_archive!(st::_CartesianES, species::AbstractVector, path::AbstractString)
    _ces_acquire(st)
    try
        return _cex_restore!(st, species, _CH.load_run(path).state)
    finally
        _ces_release(st)
    end
end
