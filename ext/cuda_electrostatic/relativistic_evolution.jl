include("relativistic_kernels.jl")

const _CESR_CONTEXT = "CUDA relativistic electrostatic PIC"
const _CESR_Q = Rational{BigInt}
const _CESRBinding = Tuple{_CHF,_CHF,_CHF,_CHF,_CHF,_CHI,_CHT}
const _CESRReceipt = @NamedTuple{
    kinetic_energy::Float64,
    electric_energy::Float64,
    momentum::NTuple{3,Float64},
    kick_work::Float64,
    last_kinetic_change::_CESR_Q,
    last_field_change::_CESR_Q,
    last_kinetic_work_defect::_CESR_Q,
}

struct _CESRPhase
    x::_CHF
    v::NTuple{3,_CHF}
    u::NTuple{3,_CHF}
end

mutable struct _ResidentCUDARelativisticES{F,C,S<:_CESShape} <: _CH.CUDAElectrostaticStepper
    const g::_CUDAESGrid
    const configuration::C
    const shape::S
    const species::Vector{_CHParticle}
    const owners::Tuple{Vararg{_CHParticle}}
    const fourier::F
    const charge_bins::_CHStatus
    const metric_bins::_CHStatus
    const metrics::_CHF
    const status::_CHStatus
    const context::CUDA.CuContext
    const device::CUDA.CuDevice
    const stream::CUDA.CuStream
    const busy::Threads.Atomic{Bool}
    binding::Vector{_CESRBinding}
    fields::_CUDAESFields
    candidate_fields::_CUDAESFields
    phase::Vector{_CESRPhase}
    previous::Vector{_CESRPhase}
    candidate::Vector{_CESRPhase}
    initialized::Bool
    time::Float64
    step::Int
    receipt::_CESRReceipt
    initial_energy::_CESR_Q
    evolution_work::_CESR_Q
end

_cesr_phase(n::Int) = _CESRPhase(_ch_float(n), _ch_vector3(n), _ch_vector3(n))
_cesr_phase_arrays(p::_CESRPhase) = (p.x, p.v..., p.u...)
_cesr_geometry(st) = (only(st.g.L), only(st.g.dx), only(st.g.n))

function _cesr_storage(st, species)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("$_CESR_CONTEXT requires nearest rounding and gradual underflow"))
    cfg, n = st.configuration, only(st.g.n)
    k = length(cfg.counts)
    axes(species, 1) == Base.OneTo(k) &&
        length(st.species) ==
        length(st.owners) ==
        length(st.binding) ==
        length(st.phase) ==
        length(st.previous) ==
        length(st.candidate) ==
        k || throw(ArgumentError("$_CESR_CONTEXT requires its ordered fixed populations"))
    arrays = Any[]
    function add(a, len)
        _ch_leaf(a, len, st.context, st.device)
        isempty(a) || push!(arrays, a)
        return nothing
    end
    for i = 1:k
        p = species[i]
        p === st.species[i] === st.owners[i] && isequal((p.q, p.m), cfg.species[i]) ||
            throw(ArgumentError("$_CESR_CONTEXT population object or original factors changed"))
        leaves = _ch_binding(p)
        all(j -> leaves[j] === st.binding[i][j], eachindex(leaves)) &&
            leaves[1] === st.phase[i].x &&
            all(d -> p.v[d] === st.phase[i].v[d], 1:3) ||
            throw(ArgumentError("$_CESR_CONTEXT population arrays were replaced"))
        for a in (
            leaves...,
            st.phase[i].u...,
            _cesr_phase_arrays(st.previous[i])...,
            _cesr_phase_arrays(st.candidate[i])...,
        )
            add(a, cfg.counts[i])
        end
    end
    for a in (
        _ces_arrays(st.fields)...,
        _ces_arrays(st.candidate_fields)...,
        st.g.ik,
        st.fourier.input,
        st.fourier.accumulator,
    )
        add(a, n)
    end
    for plan in (st.fourier.forward, st.fourier.inverse)
        plan.ctx == st.context &&
            plan.input_size == st.g.n &&
            plan.output_size == st.g.n &&
            plan.region == (1,) &&
            _cuda_fft_handle_active(plan.handle) ||
            throw(ArgumentError("$_CESR_CONTEXT FFT plan binding changed"))
    end
    add(st.charge_bins, _CYP_BINS * n)
    add(st.metric_bins, _CYP_BINS * _CESR_METRICS)
    add(st.metrics, _CESR_METRICS)
    add(st.fourier.decision, 2)
    add(st.status, 3)
    _ch_independent(arrays)
    return nothing
end

function _cesr_operation(f, st, species; initialized = true, publish = false)
    _ces_acquire(st)
    try
        _cesr_storage(st, species)
        if initialized
            st.initialized &&
                st.step >= 0 &&
                isequal(st.time, _CH._fixed_step_replayed_time(st.configuration.dt, st.step)) ||
                throw(ArgumentError("$_CESR_CONTEXT requires its initialized fixed-step phase"))
        end
        result = _cyv_scope(f, st.context, st.stream)
        # Keep the owner locked through scope restoration. Only then publish
        # the synchronized device arrays and the matching host bookkeeping.
        publish || return result
        return result === nothing ? st : result()
    finally
        _ces_release(st)
    end
end

function _cesr_configuration(g, h, background, owners, kicks, shape, c, counts)
    base = _ces_configuration(g, h, background, owners, kicks, shape)
    return merge(
        base,
        (
            motion_policy = :synchronized_proper_velocity_verlet,
            arithmetic = :bounded_device_mass_shell_v1,
            charge_sum = :signed_dyadic_device_v1,
            c = c,
            counts = Tuple(counts),
        ),
    )
end

function _cesr_boundary(st, species, phases = st.phase)
    L = only(st.g.L)
    for (p, row, n) in zip(species, phases, st.configuration.counts)
        _ch_launch!(
            st,
            "relativistic physical particle inventory",
            _ch_particle_values!,
            n,
            row.x,
            row.v,
            p.weight,
            L,
        )
        _ch_launch!(
            st,
            "relativistic physical/proper phase",
            _cesr_phase_values!,
            n,
            row.u,
            row.v,
            st.configuration.c,
        )
    end
    return nothing
end

function _cesr_charge_density!(st, rho, rows, species)
    L, dx, n = _cesr_geometry(st)
    fill!(st.charge_bins, Int64(0))
    background = st.configuration.background_charge
    if !iszero(background)
        _ch_launch!(
            st,
            "relativistic fixed background",
            _cesr_background!,
            n,
            st.charge_bins,
            background,
        )
    end
    for (phase, p) in zip(rows, species)
        iszero(p.q) && continue
        _ch_launch!(
            st,
            "relativistic CIC/TSC charge",
            _cesr_charge!,
            length(phase.x),
            st.charge_bins,
            phase.x,
            p.weight,
            p.q,
            L,
            dx,
            n,
            st.shape,
        )
    end
    return _ch_launch!(
        st,
        "relativistic represented charge",
        _cyp_bins_to_vector!,
        n,
        rho,
        st.charge_bins,
        n,
        0,
    )
end

function _cesr_solve!(st, fields, rows, species)
    _cesr_charge_density!(st, fields.rho, rows, species)
    return _ces_poisson!(st, fields.Ex, fields.rho)
end

function _cesr_metrics!(st, fields, prior = nothing)
    _ch_launch!(
        st,
        "relativistic electric energy",
        _cesr_field_metrics!,
        only(st.g.n),
        st.metric_bins,
        fields.Ex,
        only(st.g.dx),
    )
    _ch_launch!(
        st,
        "relativistic accepted work",
        _cyp_bins_to_vector!,
        _CESR_METRICS,
        st.metrics,
        st.metric_bins,
        _CESR_METRICS,
        0,
    )
    kinetic, field, kick, px, py, pz = Array(st.metrics)
    Q = _CH._exact_rational
    delta_kinetic = prior === nothing ? zero(_CESR_Q) : Q(kinetic) - Q(prior.kinetic_energy)
    delta_field = prior === nothing ? zero(_CESR_Q) : Q(field) - Q(prior.electric_energy)
    return (
        kinetic_energy = kinetic,
        electric_energy = field,
        momentum = (px, py, pz),
        kick_work = kick,
        last_kinetic_change = delta_kinetic,
        last_field_change = delta_field,
        last_kinetic_work_defect = delta_kinetic - Q(kick),
    )
end

_cesr_energy(r) = _CH._exact_rational(r.kinetic_energy) + _CH._exact_rational(r.electric_energy)

function _cesr_seed_phase!(st, out, species)
    c = st.configuration.c
    _ces_particle_values(st, species)
    fill!(st.metric_bins, Int64(0))
    for (dst, p) in zip(out, species)
        copyto!(dst.x, only(p.x))
        _ch_launch!(
            st,
            "relativistic seed velocity",
            _cesr_seed!,
            length(dst.x),
            dst.u,
            dst.v,
            p.v,
            p.weight,
            p.m,
            c,
            st.metric_bins,
        )
    end
    return nothing
end

function _cesr_propose!(st, species, opening, old_fields, result, fields, prior)
    cfg = st.configuration
    grid = _cesr_geometry(st)
    geometry = (grid..., cfg.dt)
    fill!(st.metric_bins, Int64(0))
    for (p, initial, final, kick) in zip(species, opening, result, cfg.half_kick)
        _ch_launch!(
            st,
            "relativistic first kick and periodic drift",
            _cesr_drift!,
            length(initial.x),
            final.x,
            final.u,
            initial.x,
            initial.u,
            p.weight,
            old_fields.Ex,
            st.shape,
            geometry,
            kick,
            p.m,
            cfg.c,
            st.metric_bins,
        )
    end
    _cesr_solve!(st, fields, result, species)
    for (p, final, kick) in zip(species, result, cfg.half_kick)
        _ch_launch!(
            st,
            "relativistic second proper momentum kick",
            _cesr_finish!,
            length(final.x),
            final.v,
            final.u,
            final.x,
            p.weight,
            fields.Ex,
            st.shape,
            grid,
            kick,
            p.m,
            cfg.c,
            st.metric_bins,
        )
    end
    return _cesr_metrics!(st, fields, prior)
end

function _cesr_copy_phase!(to, from)
    for (a, b) in zip(to, from)
        foreach(copyto!, _cesr_phase_arrays(a), _cesr_phase_arrays(b))
    end
    return nothing
end

function _cesr_publish_particles!(st, phase, binding)
    for (p, u) in zip(st.species, phase)
        p.x, p.v = (u.x,), u.v
    end
    st.binding = binding
    return nothing
end

_cesr_binding(species, phase) =
    _CESRBinding[(u.x, u.v..., p.weight, p.id, p.tag) for (p, u) in zip(species, phase)]

function _cesr_construct(n, L, owners, h, background, shape, c)
    c = _ch_positive("relativistic electrostatic c", _ces_signed(c, "relativistic c"))
    count = Int(only(n))
    count * _CYP_BINS <= _CH_INDEX_LIMIT ||
        throw(ArgumentError("$_CESR_CONTEXT grid exceeds the signed charge workspace range"))
    counts = Int[length(p.weight) for p in owners]
    sum(BigInt, counts) <= _CH_INDEX_LIMIT ||
        throw(ArgumentError("$_CESR_CONTEXT inventory exceeds the device accumulator range"))
    kicks = [_ces_kick_factor(p.q, p.m, h) for p in owners]
    dx, multiplier = _ces_metadata(n, L)
    _ch_positive("relativistic electrostatic dx", only(dx))
    CUDA.functional() && CUDA.cuFFT.functional() ||
        throw(ArgumentError("$_CESR_CONTEXT requires a functional CUDA device and cuFFT"))
    ctx, dev = CUDA.context(only(first(owners).x)), CUDA.device(only(first(owners).x))
    CUDA.context()
    CUDA.stream()
    return CUDA.context!(ctx) do
        stream = CUDA.CuStream()
        _cyv_scope(ctx, stream) do
            g = _CUDAESGrid(
                n,
                L,
                dx,
                _ch_device_vector(multiplier),
                maximum(abs ∘ imag, multiplier),
            )
            cfg = _cesr_configuration(g, h, background, owners, kicks, shape, c, counts)
            phase =
                [_CESRPhase(only(p.x), p.v, _ch_vector3(len)) for (p, len) in zip(owners, counts)]
            fields, next = _ces_fields(count), _ces_fields(count)
            z = zero(_CESR_Q)
            receipt = _CESRReceipt((0.0, 0.0, (0.0, 0.0, 0.0), 0.0, z, z, z))
            st = _ResidentCUDARelativisticES(
                g,
                cfg,
                shape,
                owners,
                Tuple(owners),
                _ces_fourier(count),
                _CHStatus(undef, count * _CYP_BINS),
                _CHStatus(undef, _CESR_METRICS * _CYP_BINS),
                _ch_float(_CESR_METRICS),
                _CHStatus(undef, 3),
                ctx,
                dev,
                stream,
                Threads.Atomic{Bool}(false),
                map(_ch_binding, owners),
                fields,
                next,
                phase,
                map(_cesr_phase, counts),
                map(_cesr_phase, counts),
                false,
                0.0,
                0,
                receipt,
                z,
                z,
            )
            _cesr_storage(st, owners)
            _cesr_seed_phase!(st, st.candidate, owners)
            return st
        end
    end
end

function _CH.init!(st::_ResidentCUDARelativisticES, species::AbstractVector = st.species)
    return _cesr_operation(st, species; initialized = false, publish = true) do
        _cesr_seed_phase!(st, st.candidate, species)
        _cesr_solve!(st, st.candidate_fields, st.candidate, species)
        receipt = _cesr_metrics!(st, st.candidate_fields)
        previous = map(_cesr_phase, collect(st.configuration.counts))
        _cesr_copy_phase!(previous, st.candidate)
        binding = _cesr_binding(species, st.candidate)
        initial, work = _cesr_energy(receipt), zero(_CESR_Q)
        CUDA.synchronize(st.stream)
        return () -> begin
            _cesr_publish_particles!(st, st.candidate, binding)
            st.phase, st.previous, st.candidate = st.candidate, previous, st.phase
            st.fields, st.candidate_fields = st.candidate_fields, st.fields
            st.time, st.step, st.initialized = 0.0, 0, true
            st.receipt, st.initial_energy, st.evolution_work = receipt, initial, work
            return st
        end
    end
end

function _CH.step!(
    st::_ResidentCUDARelativisticES,
    species::AbstractVector = st.species;
    dt::Real = st.configuration.dt,
)
    return _cesr_operation(st, species; publish = true) do
        h = _ch_duration(dt, st.configuration.dt)
        _cesr_boundary(st, species)
        _cesr_charge_density!(st, st.candidate_fields.rho, st.phase, species)
        _cesr_compare_vectors!(
            st,
            "relativistic opening charge",
            (st.candidate_fields.rho,),
            (st.fields.rho,),
        )
        _ch_launch!(
            st,
            "relativistic opening electric field",
            _ch_vector_values!,
            only(st.g.n),
            (st.fields.Ex,),
        )
        iszero(h) && return nothing
        time, step = _CH._validated_step_clock(st.time, st.step, h)
        old = st.receipt
        _cesr_energy(old) == st.initial_energy + st.evolution_work ||
            throw(ArgumentError("$_CESR_CONTEXT opening work ledger differs"))
        receipt =
            _cesr_propose!(st, species, st.phase, st.fields, st.candidate, st.candidate_fields, old)
        Base.tail(receipt.momentum) == Base.tail(old.momentum) ||
            throw(ArgumentError("$_CESR_CONTEXT transverse proper momentum changed"))
        binding = _cesr_binding(species, st.candidate)
        work = st.evolution_work + receipt.last_kinetic_change + receipt.last_field_change
        CUDA.synchronize(st.stream)
        return () -> begin
            _cesr_publish_particles!(st, st.candidate, binding)
            st.phase, st.previous, st.candidate = st.candidate, st.phase, st.previous
            st.fields, st.candidate_fields = st.candidate_fields, st.fields
            st.receipt, st.evolution_work, st.time, st.step = receipt, work, time, step
            return st
        end
    end
end

_CH.init!(st::_ResidentCUDARelativisticES, p::_CHParticle) = _CH.init!(st, _CHParticle[p])
_CH.step!(st::_ResidentCUDARelativisticES, dt::Real) = _CH.step!(st; dt)
_CH.step!(st::_ResidentCUDARelativisticES, species::AbstractVector, dt::Real) =
    _CH.step!(st, species; dt)
_CH.step!(st::_ResidentCUDARelativisticES, p::_CHParticle; dt::Real = st.configuration.dt) =
    _CH.step!(st, _CHParticle[p]; dt)
_CH.step!(st::_ResidentCUDARelativisticES, p::_CHParticle, dt::Real) = _CH.step!(st, p; dt)
