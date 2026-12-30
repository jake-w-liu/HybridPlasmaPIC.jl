function _ch_runtime(st)
    modules = (CUDA, CUDA.cuFFT, _CH.SpectralOperators)
    versions = map(Base.pkgversion, modules)
    all(v -> v isa VersionNumber, versions) ||
        throw(ArgumentError("CUDA hybrid dependency version provenance is unavailable"))
    return (
        julia = string(VERSION),
        cuda = string(versions[1]),
        cufft = string(versions[2]),
        spectraloperators = string(versions[3]),
        device_name = CUDA.name(st.device),
        device_capability = string(CUDA.capability(st.device)),
    )
end

function _ch_host_particle(ps)
    return (
        x = map(Array, ps.x),
        v = map(Array, ps.v),
        weight = Array(ps.weight),
        id = Array(ps.id),
        tag = Array(ps.tag),
        q = ps.q,
        m = ps.m,
    )
end

function _ch_host_fields(f)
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

function _ch_device_metadata(st)
    expected = _CH.SpectralOperators._fourier_metadata(st.g.n, st.g.L)
    diffusivity = _ch_dissipation_grid(expected, st.model)
    isequal(st.g.metadata, expected) &&
        isequal(Array(st.g.ik), expected.ik[1]) &&
        st.g.gain == diffusivity.odd &&
        st.g.laplace_gain == diffusivity.laplace_gain &&
        st.g.decay == diffusivity.decay ||
        throw(ArgumentError("CUDA hybrid spectral metadata changed"))
    if diffusivity.hyper
        isequal(Array(st.g.full::_CHF), expected.kfull[1]) ||
            throw(ArgumentError("CUDA hybrid full Laplacian metadata changed"))
    end
    return deepcopy(expected)
end

function _ch_snapshot_locked(st, species; cyclic = false)
    return _ch_scope(st) do
        _ch_boundary(st, species; cyclic)
        direct = _ch_dissipative(st.model) && !st.legacy_recoil
        direct && _ch_replay_ideal!(st, st.fields)
        CUDA.synchronize(st.stream)
        metadata = _ch_device_metadata(st) # Explicit snapshot boundary permits full transfer.
        saved = (
            integrator = :cuda_hybrid_d1,
            schema = _ch_schema(st),
            policy = st.cgl === nothing ? _CH_POLICY : st.cgl.last_policy,
            configuration = _ch_recoil_configuration(st, _ch_fft_configuration(st), direct),
            metadata = metadata,
            initialized = st.initialized,
            primed = st.primed,
            time = st.time,
            step = st.step,
            last_dt = st.last_dt,
            interval_policy = _CH_INTERVAL_POLICY,
            velocity_phase = st.step == 0 ? :loaded_integer : :integer_fields_half_velocity,
            velocity_offset = st.step == 0 ? 0.0 : -st.last_dt / 2,
            species = [_ch_host_particle(ps) for ps in species],
            fields = _ch_host_fields(st.fields),
            floor_count = 0,
            runtime = _ch_runtime(st),
        )
        if _ch_dissipative(st.model)
            saved = merge(saved, (last_dissipation = st.last_dissipation,))
            friction = st.fields.friction
            if friction !== nothing
                (; field, parts, slips) = friction
                saved = merge(
                    saved,
                    (
                        friction = (
                            field = map(Array, field),
                            parts = map(Array, parts),
                            slips = [map(Array, slip) for slip in slips],
                        ),
                    ),
                )
            end
            direct && (saved = (; saved..., Eforce = map(Array, st.fields.Eforce)))
        elseif st.thermal !== nothing
            saved = merge(saved, (latest_thermal = _cht_host_history(st),))
        elseif st.cgl !== nothing
            saved = merge(saved, (gyrotropic = _chg_host_checkpoint(st),))
        end
        _ch_host_state(saved, st; cyclic)
        saved
    end
end

"""
    cuda_hybrid_host_snapshot(st, species=st.species)

Synchronize an initialized completed CUDA state and return detached ordinary
host particles, all sixteen physical fields, fixed metadata and actual phase.
After a positive step, live velocity lags the fields by `last_dt/2`.
This explicit full transfer does not prime, recenter or recompute saved fields.
Refetch live device leaves after mutating operations; snapshots remain detached.
"""
function _CH.cuda_hybrid_host_snapshot(
    st::_CH.CUDAHybridStepper,
    species::AbstractVector = st.species,
)
    _ch_acquire(st)
    try
        return _ch_snapshot_locked(st, species)
    finally
        _ch_release(st)
    end
end

"""
    cuda_hybrid_host_diagnostics(st, species=st.species)

Take one explicit host snapshot and use the canonical host energy, momentum and
Fourier divergence owners. Energy uses carried half-time velocity after the
first step, alongside integer fields/predictor density; phase is reported.
"""
function _CH.cuda_hybrid_host_diagnostics(
    st::_CH.CUDAHybridStepper,
    species::AbstractVector = st.species,
)
    return _ch_snapshot_diagnostics(_CH.cuda_hybrid_host_snapshot(st, species))
end

# Apply the same derivative-line subtraction before the independent
# host FFT. Preserve the magnetic arrays for energy and momentum.
function _ch_divergence_input(field::Array{T}, j) where {T}
    peak, spread = zero(T), zero(T)
    for I in CartesianIndices(field)
        v = field[I]
        ref = _ch_null_reference(field, I, Val(:divergence), j)
        peak = max(peak, abs(v))
        spread = max(spread, abs(v - ref))
    end
    threshold = _ch_projection_threshold(peak, spread)
    threshold < 0 && return field
    return map(CartesianIndices(field)) do I
        ref = _ch_null_reference(field, I, Val(:divergence), j)
        abs(ref) > threshold ? field[I] - ref : field[I]
    end
end

function _ch_snapshot_diagnostics(s)
    D, T = length(s.configuration.n), typeof(s.time)
    populations = _CH.ParticleSet{D,T}[
        _CH.ParticleSet{D,T}(r.x, r.v, r.weight, r.id, r.tag, r.q, r.m) for r in s.species
    ]
    g = _CH.FourierGrid(s.configuration.n, s.configuration.L)
    divergence = zeros(T, g.n)
    reduced = ntuple(j -> _ch_divergence_input(s.fields.B[j], j), D)
    _CH.divergence!(divergence, reduced, g)
    pressure = get(s.configuration, :pressure, nothing)
    thermal = get(s.configuration, :thermal, nothing)
    cgl = get(s.configuration, :cgl, nothing)
    live = get(s.configuration, :adiabatic, nothing)
    closure = if live !== nothing && live.policy === :isotropic_spectral
        _CH.ConductingElectrons(live.gamma; κ = live.parallel)
    elseif live !== nothing && live.policy === :field_aligned_spectral
        _CH.FieldAlignedConductingElectrons(
            live.gamma;
            κ_parallel = live.parallel,
            κ_perpendicular = live.perpendicular,
        )
    elseif live !== nothing
        _CH.EvolvingElectrons(live.gamma)
    elseif cgl !== nothing
        _CH.CGLElectrons{T}(cgl.perpendicular, cgl.parallel)
    elseif thermal !== nothing
        _CH.FieldAlignedConductingElectrons(
            thermal.gamma;
            κ_parallel = thermal.parallel,
            κ_perpendicular = thermal.perpendicular,
        )
    elseif pressure === nothing
        _CH.IsothermalElectrons(s.configuration.Te)
    else
        _CH.PolytropicElectrons(pressure.pe0, pressure.n0, pressure.gamma)
    end
    result = (
        energy = _CH.energy_budget(
            populations,
            s.fields.B,
            s.fields.n,
            closure,
            g;
            pe = thermal === nothing && live === nothing ? nothing : s.fields.pe,
        ),
        momentum = _CH.momentum_budget(populations, s.fields.B, g),
        divergence_l2 = LinearAlgebra.norm(divergence),
        divergence_max = maximum(abs, divergence),
        time = s.time,
        step = s.step,
        velocity_phase = s.velocity_phase,
        velocity_offset = s.velocity_offset,
        floor_count = s.floor_count,
    )
    if haskey(s, :last_dissipation)
        result = merge(
            result,
            (
                ohm_dissipation = (
                    eta = s.configuration.eta,
                    etaH = s.configuration.etaH,
                    last_frozen_rates = s.last_dissipation,
                ),
            ),
        )
    end
    cgl === nothing || return merge(result, _chg_host_diagnostics(s))
    thermal === nothing || return merge(result, _cht_host_energy(s))
    pressure === nothing && live === nothing && return result
    represented = prod(_CH._exact_rational, g.dx) * _CH._exact_float_sum(s.fields.pe)
    law = live === nothing ? pressure : live
    represented /= _CH._exact_rational(law.gamma) - 1
    return merge(
        result,
        (
            represented_electron_internal = _CH._from_exact(T, represented),
            represented_electron_internal_exact = represented,
        ),
    )
end
