function _ch_populations(species)
    species isa AbstractVector &&
        !isempty(species) &&
        axes(species, 1) == Base.OneTo(length(species)) ||
        throw(ArgumentError("CUDA hybrid requires a nonempty ordered population vector"))
    all(ps -> ps isa _CHParticle, species) ||
        throw(ArgumentError("CUDA hybrid requires ordinary Float64 D1 DeviceMemory particles"))
    return _CHParticle[ps for ps in species]
end

function _CH.cuda_hybrid_stepper(n::Tuple, L::Tuple, model, species; kwargs...)
    throw(
        ArgumentError(
            "CUDA hybrid requires a supported electron closure and matching DeviceMemory particles",
        ),
    )
end

function _CH.cuda_hybrid_stepper(
    n::Tuple,
    L::Tuple,
    model::_CHModel,
    species::AbstractVector;
    kwargs...,
)
    return _ch_stepper(n, L, model, species, false; kwargs...)
end

function _ch_stepper(
    n::Tuple,
    L::Tuple,
    model::_CHModel,
    species,
    cyclic::Bool;
    dt::Real,
    NB::Integer = 1,
    shape = _CH.CIC(),
    B = nothing,
    pe = nothing,
    heat_operator = nothing,
    species_drag = nothing,
    polytropic_power = nothing,
    particle_coordinates = nothing,
)
    if particle_coordinates !== nothing ||
       polytropic_power !== nothing ||
       heat_operator === :paired_faces ||
       length(n) != 1 ||
       shape isa Union{_CH.NGP,_CH.PCS} ||
       (!isempty(L) && first(L) isa Float32)
        return _cx_stepper(
            n,
            L,
            model,
            species;
            dt,
            NB,
            shape,
            B,
            pe,
            heat_operator,
            species_drag,
            polytropic_power,
            particle_coordinates,
        )
    end
    Sys.WORD_SIZE == 64 || throw(ArgumentError("CUDA hybrid requires a 64-bit Julia host"))
    length(n) == length(L) == 1 && n[1] isa Integer && L[1] isa Float64 ||
        throw(ArgumentError("CUDA hybrid requires one integer grid count and Float64 length"))
    2 <= n[1] <= _CH_INDEX_LIMIT ||
        throw(ArgumentError("CUDA hybrid grid exceeds its D1 index domain"))
    _ch_positive("L", L[1])
    _ch_model(model)
    species_drag === nothing ||
        (species_drag === :charge_weighted && _ch_friction_count(model, length(species)) > 0) ||
        throw(ArgumentError("species_drag requires a resistive ion mixture"))
    thermal = _cht_live(model.closure)
    heat_operator === nothing ||
        (thermal && heat_operator in (:spectral, :faces)) ||
        throw(ArgumentError("heat_operator requires a conducting closure and :spectral or :faces"))
    spectral = thermal && heat_operator !== :faces
    pe === nothing ||
        thermal ||
        throw(ArgumentError("CUDA hybrid pressure seeds require live field-aligned electrons"))
    shape isa Union{_CH.CIC,_CH.TSC} || throw(ArgumentError("CUDA hybrid requires CIC or TSC"))
    h, nb = cyclic ? _cc_default_step(dt, NB) : _ch_fixed_step(dt, NB)
    _CH._boris_accuracy_mode() ||
        throw(ArgumentError("CUDA hybrid requires host nearest rounding and gradual underflow"))
    metadata = _CH.SpectralOperators._fourier_metadata((Int(n[1]),), L)
    _ch_positive("dx", metadata.dx[1])
    dissipative_grid = _ch_dissipation_grid(metadata, model)
    _ch_dissipative(model) && _ch_dissipation_interval(dissipative_grid.decay, h, nb)
    CUDA.functional() && CUDA.cuFFT.functional() ||
        throw(ArgumentError("CUDA hybrid requires a functional CUDA device and cuFFT"))
    owners = _ch_populations(species)
    scalars = Tuple{Float64,Float64}[]
    factors = _CH._BorisSpeciesFactors{Float64}[]
    for ps in owners
        _ch_positive("q", ps.q)
        _ch_positive("m", ps.m)
        qm = _ch_positive("q/m", ps.q / ps.m)
        push!(scalars, (ps.q, ps.m))
        push!(factors, _CH._BorisSpeciesFactors(ps.q, ps.m, qm))
    end
    ctx, dev = CUDA.context(owners[1].x[1]), CUDA.device(owners[1].x[1])
    counts = Int[length(ps.weight) for ps in owners]
    for (ps, k) in zip(owners, counts)
        0 <= k <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("CUDA hybrid particle count exceeds its index domain"))
        foreach(a -> _ch_leaf(a, k, ctx, dev), _ch_particle_leaves(ps))
    end
    _ch_independent(Any[a for ps in owners for a in _ch_particle_leaves(ps)])
    CUDA.context()
    CUDA.stream()
    return CUDA.context!(ctx) do
        stream = CUDA.CuStream()
        _ch_scope(ctx, stream) do
            count = Int(n[1])
            ik = CUDA.CuArray{ComplexF64,1,CUDA.DeviceMemory}(metadata.ik[1])
            full =
                dissipative_grid.hyper ?
                CUDA.CuArray{Float64,1,CUDA.DeviceMemory}(metadata.kfull[1]) : nothing
            g = _CUDAHybridGrid(
                (count,),
                L,
                metadata.dx,
                metadata,
                ik,
                dissipative_grid.odd,
                full,
                dissipative_grid.laplace_gain,
                dissipative_grid.decay,
            )
            rubbing = _ch_friction_count(model, length(owners))
            iszero(rubbing) || _ch_charge_ratios(scalars)
            fields = _ch_fields(count, rubbing, _ch_dissipative(model))
            candidate = _ch_fields(count, rubbing, _ch_dissipative(model))
            for f in (fields, candidate),
                a in (_ch_field_arrays(f)..., _ch_friction_storage(f.friction)...)

                fill!(a, 0.0)
            end
            motion = _CUDAHybridMotion[_ch_motion(k) for k in counts]
            binding = [_ch_binding(ps) for ps in owners]
            state = _ResidentCUDAHybrid(
                g,
                model,
                shape,
                h,
                nb,
                cyclic,
                _ch_configuration(g, model, h, nb, scalars, shape, spectral),
                owners,
                Tuple(owners),
                scalars,
                factors,
                counts,
                binding,
                fields,
                candidate,
                motion,
                _ch_work(count, dissipative_grid.hyper, rubbing),
                thermal ? _cht_storage(count, spectral) : nothing,
                _chg_active(model.closure) ? _chg_storage(count) : nothing,
                _ch_fourier(count, 3),
                CUDA.CuArray{Int64,1,CUDA.DeviceMemory}(undef, 3),
                ctx,
                dev,
                stream,
                false,
                false,
                false,
                0.0,
                0,
                0.0,
                nothing,
                Threads.Atomic{Bool}(false),
            )
            _ch_storage(state, owners)
            _ch_values(state, owners)
            if B !== nothing
                B isa NTuple{3,_CHF} || throw(
                    ArgumentError("CUDA hybrid B seed requires three ordinary device vectors"),
                )
                foreach(a -> _ch_leaf(a, count, ctx, dev), B)
                _ch_independent(Any[_ch_owned(state)..., B...])
                foreach(copyto!, fields.B, B)
            end
            if pe !== nothing
                pe isa _CHF || throw(
                    ArgumentError("CUDA hybrid pressure seed requires an ordinary device vector"),
                )
                _ch_leaf(pe, count, ctx, dev)
                _ch_independent(Any[_ch_owned(state)..., something(B, ())..., pe])
                _ch_launch!(state, "seed electron pressure", _cht_pressure_values!, count, pe)
                copyto!(fields.pe, pe)
            end
            _ch_launch!(state, "seed B", _ch_vector_values!, count, fields.B)
            minimum(fields.B[1]) == maximum(fields.B[1]) ||
                throw(ArgumentError("CUDA hybrid seed Bx must be constant"))
            CUDA.synchronize(stream)
            state
        end
    end
end

_CH.cuda_hybrid_stepper(n::Tuple, L::Tuple, model::_CHModel, ps::_CHParticle; kwargs...) =
    _CH.cuda_hybrid_stepper(n, L, model, _CHParticle[ps]; kwargs...)

function _ch_gather_fields!(st, w, x, E, B)
    n = length(x)
    geometry = (st.g.L[1], st.g.dx[1], st.g.n[1], st.shape)
    _ch_launch!(st, "electric gather", _ch_gather!, n, w.Ep, E, x, geometry...)
    _ch_launch!(st, "magnetic gather", _ch_gather!, n, w.Bp, B, x, geometry...)
    return nothing
end

function _ch_scales(st, w, v, coefficient, mode)
    n = length(v[1])
    n == 0 &&
        return (zero(coefficient), zero(coefficient), zero(coefficient), oftype(coefficient, Inf))
    _ch_launch!(st, "motion scales", _ch_scales!, n, w.scales, v, w.Ep, w.Bp, coefficient, mode)
    return (maximum(w.scales[1]), maximum(w.scales[2]), maximum(w.scales[3]), minimum(w.scales[4]))
end

# Prime and predictor Euler half-kicks over h/2 of the current step interval h.
function _ch_euler_stage!(st, w, out, v, factor, mode, h)
    half = h / 2
    hq = half * factor.qm
    scales = _ch_scales(st, w, v, hq, Val(:euler))
    _CH._euler_batch_certificate(half, factor, hq, scales...) || _ch_launch!(
        st,
        "per-particle Euler certificate",
        _ch_verify_motion!,
        length(v[1]),
        v,
        w.Ep,
        w.Bp,
        factor,
        half,
        mode,
    )
    _ch_launch!(st, "Euler half-kick", _ch_euler!, length(v[1]), out, v, w.Ep, w.Bp, hq, mode)
    return nothing
end

function _ch_moments!(st, n, u, friction, positions, velocities, species, legacy = st.legacy_recoil)
    out = (n, u...)
    foreach(a -> fill!(a, 0.0), out)
    foreach(a -> fill!(a, 0.0), _ch_friction_storage(friction))
    ratios = friction === nothing ? nothing : _ch_charge_ratios(st.scalars)
    for (s, ps) in enumerate(species)
        foreach(a -> fill!(a, 0.0), st.work.raw)
        _ch_launch!(
            st,
            "population $s deposit",
            _ch_deposit!,
            length(ps.weight),
            st.work.raw,
            positions[s][1],
            velocities[s],
            ps.weight,
            st.g.L[1],
            st.g.dx[1],
            st.g.n[1],
            st.shape,
        )
        _ch_launch!(
            st,
            "population $s moment finish",
            _ch_accumulate!,
            st.g.n[1],
            out,
            st.work.raw,
            ps.q,
            st.g.dx[1],
        )
        friction === nothing && continue
        _ch_launch!(
            st,
            "population $s friction moments",
            _ch_species_moments!,
            st.g.n[1],
            friction.parts[s],
            friction.slips[s],
            friction.total,
            st.work.raw,
            ps.q,
            ratios[s],
            st.g.dx[1],
            _ch_friction_reference(st.work),
        )
    end
    current = friction === nothing ? nothing : Base.tail(st.work.raw)
    _ch_launch!(
        st,
        "density/ion velocity",
        _ch_normalize!,
        st.g.n[1],
        n,
        u,
        st.model.nfloor,
        current,
    )
    friction === nothing && return nothing
    for (s, ratio) in enumerate(ratios)
        _ch_launch!(
            st,
            "population $s friction",
            _ch_mix_friction!,
            st.g.n[1],
            friction.parts[s],
            friction.slips[s],
            friction.field,
            n,
            u,
            current,
            _ch_friction_reference(st.work),
            friction.total,
            ratio,
            legacy ? zero(ratio) : species[s].q,
            !legacy && s == length(species),
        )
    end
    return nothing
end

function _ch_pressure_prepare!(st, pe, gradp, ninv, n)
    if st.thermal !== nothing
        return _cht_pressure_prepare!(st, pe, gradp, ninv, n)
    end
    _ch_launch!(
        st,
        "pressure/reciprocal",
        _ch_pressure!,
        st.g.n[1],
        pe,
        ninv,
        n,
        _ch_pressure_law(st.model.closure),
        st.model.nfloor,
    )
    _ch_gradient!(st, gradp[1], pe)
    return nothing
end

function _ch_current_laplacian!(st, J)
    lap = st.work.lapJ
    if lap !== nothing
        full = st.g.full::_CHF
        _ch_laplacian!(st, lap[1], J[2], full)
        _ch_laplacian!(st, lap[2], J[3], full)
    end
    return lap
end

# Bind the opening ideal force to the predictor moments before the first
# species, even if that population is empty. The predictor itself just
# produced both fields together and needs no second evaluation.
function _ch_replay_ideal!(st, f)
    z = zero(st.dt)
    out = st.work.trial
    _ch_launch!(
        st,
        "ideal ion force",
        _ch_ohm!,
        length(f.n),
        st.work.E,
        f.ui,
        f.B,
        f.J,
        f.gradp,
        f.ninv,
        z,
        z,
        nothing,
        nothing,
        out,
        Val(true),
    )
    _ch_launch!(st, "ideal force replay", _cye_replay_fields!, length(f.n), out, f.Eforce)
end

function _ch_direct_ion_field!(st, f, s, eta, opening)
    opening && s == 1 && _ch_replay_ideal!(st, f)
    drag = f.friction
    drag === nothing && return f.Eforce
    out = st.work.trial
    _ch_launch!(
        st,
        "species ion force",
        _ch_species_force!,
        length(f.n),
        out,
        f.Eforce,
        (f.ui, f.B, f.J, f.gradp, f.ninv),
        eta,
        drag.field,
        drag.parts[s],
        drag.slips[s],
    )
    return out
end

# Only older trajectories subtract the resistive field from rounded E.
function _ch_ion_electric!(st, f, lap, s; opening = false)
    _ch_dissipative(st.model) || return f.E
    st.legacy_recoil || return _ch_direct_ion_field!(st, f, s, st.model.η, opening)
    out, friction = st.work.trial, f.friction
    # Without friction between species the first field serves all of them.
    s > 1 && friction === nothing && return out
    _ch_launch!(
        st,
        "ion electric field",
        _ch_remove_resistance!,
        st.g.n[1],
        out,
        f.E,
        f.J,
        st.model.η,
        st.model.ηH,
        lap,
        friction === nothing ? nothing : friction.parts[s],
        friction === nothing ? nothing : friction.slips[s],
    )
    return out
end

function _ch_constitutive!(
    st,
    E,
    J,
    B,
    u,
    gradp,
    ninv,
    friction = nothing,
    force = nothing,
    legacy = st.legacy_recoil,
)
    _ch_curl!(st, J, B)
    lap = _ch_current_laplacian!(st, J)
    _ch_launch!(
        st,
        "Ohm/source-risk",
        _ch_ohm!,
        st.g.n[1],
        E,
        u,
        B,
        J,
        gradp,
        ninv,
        st.model.η,
        st.model.ηH,
        lap,
        friction === nothing ? nothing : friction.field,
        force,
        Val(_ch_dissipative(st.model) && !legacy),
    )
    return nothing
end

function _ch_prepare_fields!(st, f, legacy = st.legacy_recoil)
    if st.cgl !== nothing
        return _chg_prepare_fields!(st, f, st.cgl.candidate)
    end
    _ch_pressure_prepare!(st, f.pe, f.gradp, f.ninv, f.n)
    _ch_constitutive!(st, f.E, f.J, f.B, f.ui, f.gradp, f.ninv, f.friction, f.Eforce, legacy)
    st.thermal === nothing || _cht_check_direction!(st, f.B)
    return nothing
end

function _ch_curl_source(w, velocity, B, config, lap)
    terms = (velocity, B, w.J, w.gradp, w.ninv, config.eta, config.etaH, lap)
    return w.friction === nothing ? terms : (terms..., w.friction.field)
end

function _ch_rhs!(st, out, B, policy = _CH_CGL_FORCE_POLICY)
    w = st.work
    if st.cgl === nothing
        _ch_constitutive!(st, w.E, w.J, B, w.frozen_ui, w.gradp, w.ninv, w.friction)
    else
        _chg_stage!(
            st,
            st.cgl.stage,
            w.pe,
            w.gradp[1],
            w.E,
            w.J,
            B,
            w.frozen_n,
            w.frozen_ui,
            w.ninv,
            policy,
        )
    end
    source =
        _ch_dissipative(st.model) && !st.legacy_recoil ?
        _ch_curl_source(w, w.frozen_ui, B, st.configuration, w.lapJ) : nothing
    _ch_curl!(st, out, w.E, source)
    _ch_launch!(st, "Faraday sign", _ch_negate!, st.g.n[1], out)
    return nothing
end

function _ch_frozen_dissipation(st, B, h)
    _ch_dissipative(st.model) || return nothing
    w = st.work
    rates = (
        axial_speed = maximum(abs, w.frozen_ui[1]),
        axial_field = maximum(abs, B[1]),
        inverse_density = maximum(w.ninv),
    )
    _ch_mixed_interval(st.g, h, st.NB, rates)
    return rates
end

function _ch_advance_B!(st, B, h, rhs! = _ch_rhs!)
    w = st.work
    hb = h / st.NB
    half, whole, finish = _CH._RK4Affine(hb, 2), _CH._RK4Affine(hb, 1), _CH._RK4Affine(hb, 6)
    for _ = 1:st.NB
        rhs!(st, w.rates[1], B)
        _ch_launch!(st, "RK4 stage2", _ch_affine!, length(B[1]), w.trial, B, (w.rates[1],), half)
        rhs!(st, w.rates[2], w.trial)
        _ch_launch!(st, "RK4 stage3", _ch_affine!, length(B[1]), w.trial, B, (w.rates[2],), half)
        rhs!(st, w.rates[3], w.trial)
        _ch_launch!(st, "RK4 stage4", _ch_affine!, length(B[1]), w.trial, B, (w.rates[3],), whole)
        rhs!(st, w.rates[4], w.trial)
        _ch_launch!(st, "RK4 finish", _ch_affine!, length(B[1]), B, B, w.rates, finish)
    end
    return nothing
end

function _ch_recycled_motion(species, motion)
    return _CUDAHybridMotion[
        _CUDAHybridMotion(ps.x, ps.v, w.xmid, w.vpred, w.Ep, w.Bp, w.scales) for
        (ps, w) in zip(species, motion)
    ]
end

function _ch_replacements(species, motion)
    return _CHParticle[
        _CH.ParticleSet{1,Float64}(w.x, w.v, ps.weight, ps.id, ps.tag, ps.q, ps.m) for
        (ps, w) in zip(species, motion)
    ]
end

function _ch_commit!(
    st,
    particles,
    fields,
    counts,
    binding,
    recycled,
    time,
    count,
    last,
    primed,
    dissipation,
    thermal_history = nothing,
    cgl_update = nothing,
)
    # Every argument/typed replacement is prepared, all device work synchronized,
    # and caller context/stream restored before this first public store.
    for s in eachindex(st.species)
        st.species[s].x = particles[s].x
        st.species[s].v = particles[s].v
        st.species[s].weight = particles[s].weight
        st.species[s].id = particles[s].id
        st.species[s].tag = particles[s].tag
    end
    old = st.fields
    st.fields = fields
    st.candidate = old
    st.motion = recycled
    st.counts = counts
    st.binding = binding
    st.time = time
    st.step = count
    st.last_dt = last
    st.last_dissipation = dissipation
    if thermal_history !== nothing
        phase, opening_time = thermal_history
        t = st.thermal::_CHThermal
        t.accepted, t.candidate = phase, t.accepted
        t.opening_time = opening_time
    end
    if cgl_update !== nothing
        cgl = st.cgl::_CHCGL
        state, opening, opening_time, policy = cgl_update
        cgl.accepted, cgl.candidate = state, cgl.accepted
        if opening !== nothing
            cgl.previous, cgl.pending = opening, cgl.previous
        end
        cgl.opening_time = opening_time
        cgl.last_policy = policy
    end
    st.primed = primed
    st.initialized = true
    return st
end

function _CH.init!(st::_ResidentCUDAHybrid, species::AbstractVector = st.species)
    _ch_acquire(st)
    try
        prepared = _ch_fourier_scope(st, false) do
            _ch_storage(st, species; counts = false, binding = false)
            _ch_values(st, species)
            _ch_launch!(st, "initial B", _ch_vector_values!, st.g.n[1], st.fields.B)
            minimum(st.fields.B[1]) == maximum(st.fields.B[1]) ||
                throw(ArgumentError("CUDA hybrid initial Bx must be constant"))
            counts = Int[length(ps.weight) for ps in species]
            motion = _CUDAHybridMotion[_ch_motion(n) for n in counts]
            _ch_independent(
                Any[_ch_owned(st)..., (a for w in motion for a in _ch_motion_arrays(w))...],
            )
            for (ps, w) in zip(species, motion)
                foreach(copyto!, w.x, ps.x)
                foreach(copyto!, w.v, ps.v)
            end
            foreach(copyto!, st.candidate.B, st.fields.B)
            st.thermal === nothing || copyto!(st.candidate.pe, st.fields.pe)
            _ch_moments!(
                st,
                st.candidate.n,
                st.candidate.ui,
                st.candidate.friction,
                [w.x for w in motion],
                [w.v for w in motion],
                species,
                false,
            )
            _ch_prepare_fields!(st, st.candidate, false)
            _ch_fields_values(st, st.candidate)
            binding =
                [(w.x[1], w.v..., ps.weight, ps.id, ps.tag) for (ps, w) in zip(species, motion)]
            replacements = _ch_replacements(species, motion)
            recycled = _ch_recycled_motion(species, motion)
            CUDA.synchronize(st.stream)
            cgl =
                st.cgl === nothing ? nothing :
                (st.cgl.candidate, nothing, 0.0, _CH_CGL_FORCE_POLICY)
            (
                replacements,
                st.candidate,
                counts,
                binding,
                recycled,
                0.0,
                0,
                0.0,
                false,
                nothing,
                nothing,
                cgl,
            )
        end
        st.legacy_recoil = false
        st.fourier.legacy[] = false
        return _ch_commit!(st, prepared...)
    finally
        _ch_release(st)
    end
end

# `dt` defaults to the constructor interval; any admitted positive interval may
# follow any earlier one. Interval admission precedes the device scope.
function _CH.step!(st::_ResidentCUDAHybrid, species::AbstractVector = st.species; dt::Real = st.dt)
    _ch_acquire(st)
    try
        h = _ch_duration(dt)
        if !_ch_zero(h)
            _ch_fixed_step(h, st.NB)
            _ch_dissipative(st.model) && _ch_dissipation_interval(st.g.decay, h, st.NB)
        end
        prepared = _ch_scope(st) do
            _ch_boundary(st, species)
            _ch_zero(h) && return nothing
            time, count = _CH._validated_step_clock(st.time, st.step, h)
            kick = _ch_kick_interval(st.primed, st.last_dt, h)
            # The endpoint kernels overwrite all other fields. Only B and
            # live pressure are initial data for the field solve.
            foreach(copyto!, st.candidate.B, st.fields.B)
            st.thermal === nothing || copyto!(st.candidate.pe, st.fields.pe)
            lap = st.legacy_recoil ? _ch_current_laplacian!(st, st.fields.J) : nothing
            for (s, ps) in enumerate(species)
                electric = _ch_ion_electric!(st, st.fields, lap, s; opening = true)
                w = st.motion[s]
                isempty(ps.weight) && continue
                _ch_gather_fields!(st, w, ps.x[1], electric, st.fields.B)
                st.primed || _ch_euler_stage!(st, w, w.v, ps.v, st.factors[s], Val(:prime), h)
                opening = st.primed ? ps.v : w.v
                hk = st.factors[s].qm * kick / 2
                scales = _ch_scales(st, w, opening, hk, Val(:boris))
                admitted, vbound =
                    _ch_boris_admission(st, w, opening, hk, st.factors[s], kick, scales)
                xmax = isempty(ps.x[1]) ? 0.0 : maximum(abs, ps.x[1])
                admitted && _CH._coordinate_batch_certified(xmax, h, vbound) || throw(
                    ArgumentError("CUDA hybrid Boris/drift needs unavailable native completion"),
                )
                _ch_launch!(
                    st,
                    "Boris/drift/wrap",
                    _ch_boris_drift!,
                    length(ps.weight),
                    w.x[1],
                    w.v,
                    w.xmid[1],
                    ps.x[1],
                    opening,
                    w.Ep,
                    w.Bp,
                    st.factors[s].qm,
                    kick,
                    h,
                    st.g.L[1],
                )
            end
            w = st.work
            _ch_moments!(
                st,
                w.frozen_n,
                w.frozen_ui,
                w.friction,
                [m.xmid for m in st.motion],
                [m.v for m in st.motion],
                species,
            )
            dissipation = thermal_history = cgl_update = nothing
            if st.cgl !== nothing
                cgl_update = _chg_advance!(st, st.candidate.B, h)
            elseif st.thermal === nothing
                _ch_pressure_prepare!(st, w.pe, w.gradp, w.ninv, w.frozen_n)
                dissipation = _ch_frozen_dissipation(st, st.candidate.B, h)
                _ch_advance_B!(st, st.candidate.B, h)
            else
                thermal_history = _cht_advance!(st, st.candidate, h)
            end
            positions = [m.x for m in st.motion]
            _ch_moments!(
                st,
                st.candidate.n,
                st.candidate.ui,
                st.candidate.friction,
                positions,
                [m.v for m in st.motion],
                species,
            )
            _ch_prepare_fields!(st, st.candidate)
            lap = st.legacy_recoil ? _ch_current_laplacian!(st, st.candidate.J) : nothing
            for (s, m) in enumerate(st.motion)
                electric = _ch_ion_electric!(st, st.candidate, lap, s)
                _ch_gather_fields!(st, m, m.x[1], electric, st.candidate.B)
                _ch_euler_stage!(st, m, m.vpred, m.v, st.factors[s], Val(:predict), h)
            end
            _ch_moments!(
                st,
                st.candidate.n,
                st.candidate.ui,
                st.candidate.friction,
                positions,
                [m.vpred for m in st.motion],
                species,
            )
            _ch_prepare_fields!(st, st.candidate)
            _ch_fields_values(st, st.candidate)
            for (ps, m) in zip(species, st.motion)
                _ch_launch!(
                    st,
                    "candidate particles",
                    _ch_particle_values!,
                    length(ps.weight),
                    m.x[1],
                    m.v,
                    ps.weight,
                    st.g.L[1],
                )
            end
            _ch_phase(true, true, time, count, h)
            binding = [
                (m.x[1], m.v..., ps.weight, ps.id, ps.tag) for (ps, m) in zip(species, st.motion)
            ]
            replacements = _ch_replacements(species, st.motion)
            recycled = _ch_recycled_motion(species, st.motion)
            CUDA.synchronize(st.stream)
            (
                replacements,
                st.candidate,
                copy(st.counts),
                binding,
                recycled,
                time,
                count,
                h,
                true,
                dissipation,
                thermal_history,
                cgl_update,
            )
        end
        prepared === nothing && return st
        return _ch_commit!(st, prepared...)
    finally
        _ch_release(st)
    end
end
