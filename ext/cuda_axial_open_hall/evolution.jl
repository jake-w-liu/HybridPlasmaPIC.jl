function _CH.cuda_axial_open_hall(
    n::Integer,
    L::Float64,
    model::_CH.HybridModel,
    species;
    dt::Real,
    subcycles::Integer = 1,
    targets = ((0.0, 0.0), (0.0, 0.0)),
    B = nothing,
    sources = nothing,
    max_births = nothing,
    max_particles = nothing,
    ion_boundary = (:specular, :specular),
    guide_field = 0.0,
    hall_electric_faces = ((0.0, 0.0), (0.0, 0.0)),
)
    Sys.WORD_SIZE == 64 || throw(ArgumentError("CUDA axial Open Hall requires a 64-bit Julia host"))
    3 <= n <= _CH_INDEX_LIMIT ||
        throw(ArgumentError("CUDA axial Open Hall needs at least three axial nodes"))
    count = Int(n)
    _ch_positive("axial length", L)
    dx = _ch_positive("axial spacing", L / (count - 1))
    _ch_positive("SBP boundary half spacing", dx / 2)
    _ch_positive("SBP centered span", 2dx)
    _ch_positive("axial half length", L / 2)
    model.closure isa _CH.IsothermalElectrons{Float64} &&
        all(_ch_zero, (model.η, model.ηH, model.de2)) ||
        throw(ArgumentError("CUDA axial Open Hall requires ideal Float64 isothermal electrons"))
    _ch_positive("nfloor", model.nfloor)
    _ch_supported(model.closure.Te) && model.closure.Te >= 0 ||
        throw(ArgumentError("CUDA axial Open Hall requires a supported nonnegative Te"))
    targets isa NTuple{2,NTuple{2,Float64}} && all(_ch_supported, Iterators.flatten(targets)) ||
        throw(ArgumentError("CUDA axial Open Hall needs two finite tangential face targets"))
    h, steps = _ch_fixed_step(dt, subcycles)
    fast = _ch_positive("magnetic substep", h / steps)
    Q = _CH._exact_rational
    steps * Q(fast) == Q(h) || throw(
        ArgumentError(
            "CUDA axial Open Hall magnetic substeps must tile the macro interval exactly",
        ),
    )
    CUDA.functional() ||
        throw(ArgumentError("CUDA axial Open Hall requires a functional CUDA device"))
    owners = _ch_populations(species)
    counts = Tuple(length(ps.weight) for ps in owners)
    foreach(counts) do k
        0 <= k <= _CH_INDEX_LIMIT ||
            throw(ArgumentError("CUDA axial Open Hall population exceeds its index range"))
    end
    scalars = Tuple((ps.q, ps.m) for ps in owners)
    factors = _CH._BorisSpeciesFactors{Float64}[
        _CH._BorisSpeciesFactors(
            _ch_positive("q", q),
            _ch_positive("m", m),
            _ch_positive("q/m", q / m),
        ) for (q, m) in scalars
    ]
    context, device = CUDA.context(owners[1].x[1]), CUDA.device(owners[1].x[1])
    for (ps, k) in zip(owners, counts), a in _ch_particle_leaves(ps)
        _ch_leaf(a, k, context, device)
    end
    _ch_independent(Any[a for ps in owners for a in _ch_particle_leaves(ps)])
    base_config = (
        n = count,
        L = L,
        dx = dx,
        dt = h,
        subcycles = steps,
        fast = fast,
        targets = targets,
        nfloor = model.nfloor,
        Te = model.closure.Te,
        counts = counts,
        scalars = scalars,
        boundary = :axial_upwind_sat_specular_ions_v1,
        field = :perpendicular_sbp_cic_rk4_v1,
    )
    reservoirs = _aoh_reservoir_config(sources, counts, L, h, max_births, max_particles)
    injected = reservoirs === nothing ? base_config : merge(base_config, (; reservoirs))
    ion_outflow = _aoh_outflow_policy(ion_boundary, counts)
    particles = ion_outflow === nothing ? injected : merge(injected, (; ion_outflow))
    guide = _aoh_guide_policy(guide_field, hall_electric_faces)
    config = guide === nothing ? particles : merge(particles, (; guide))
    CUDA.context()
    CUDA.stream()
    return CUDA.context!(context) do
        stream = CUDA.CuStream()
        _ch_scope(context, stream) do
            live, candidate, opening = _ch_fields(count), _ch_fields(count), _ch_fields(count)
            fill!(live.B[1], _aoh_guide_bx(config))
            fill!(live.B[2], 0.0)
            fill!(live.B[3], 0.0)
            st = _ResidentCUDAAxialOpenHall(
                config,
                owners,
                factors,
                _aoh_work(count, guide),
                CUDA.CuArray{Int64,1,CUDA.DeviceMemory}(undef, 3),
                context,
                device,
                stream,
                Threads.Atomic{Bool}(false),
                live,
                candidate,
                opening,
                [_aoh_orbit(k) for k in counts],
                [_aoh_motion(k) for k in counts],
                map(_ch_binding, owners),
                false,
                0.0,
                0,
                nothing,
                _aoh_zero_report(config),
                _aoh_new_flux(config),
            )
            _aoh_admit(st, owners; ready = false)
            if B !== nothing
                B isa NTuple{2,_CHF} || throw(
                    ArgumentError("CUDA axial Open Hall B seed requires device By and Bz vectors"),
                )
                foreach(a -> _ch_leaf(a, count, context, device), B)
                _ch_independent(Any[_aoh_owned(st)..., B...])
                copyto!(live.B[2], B[1])
                copyto!(live.B[3], B[2])
            end
            _ch_launch!(st, "axial magnetic seed", _ch_vector_values!, count, live.B)
            st
        end
    end
end

function _aoh_moments!(st, output, positions, velocities, species)
    (; L, dx, n, nfloor) = st.config
    raw = st.work.raw
    foreach(a -> fill!(a, 0.0), raw)
    for (s, ps) in enumerate(species)
        _ch_launch!(
            st,
            "folded charge and momentum",
            _aoh_deposit!,
            length(ps.weight),
            raw,
            positions[s],
            velocities[s],
            ps.weight,
            ps.q,
            L,
            dx,
            n,
        )
    end
    _ch_launch!(
        st,
        "SBP-volume moments",
        _aoh_finish_moments!,
        n,
        output.n,
        output.ui,
        raw,
        dx,
        nfloor,
    )
    return nothing
end

function _aoh_complete_fields!(st, out, moments)
    (; n, dx, Te) = st.config
    _ch_launch!(st, "axial electron pressure", _aoh_pressure!, n, out.pe, out.ninv, moments.n, Te)
    _ch_launch!(
        st,
        "axial current and pressure derivative",
        _aoh_curl_pressure!,
        n,
        out.J,
        out.gradp,
        out.B,
        out.pe,
        dx,
    )
    guide = _aoh_guide(st.config)
    if guide === nothing
        _ch_launch!(
            st,
            "axial completed Ohm field",
            _ch_ohm!,
            n,
            out.E,
            moments.ui,
            out.B,
            out.J,
            out.gradp,
            out.ninv,
            0.0,
            0.0,
            nothing,
            nothing,
        )
    else
        g = st.work.guide::_AOHGuideWork
        _ch_launch!(
            st,
            "axial guide Hall coefficient",
            _aoh_guide_alpha!,
            n,
            g.alpha,
            out.ninv,
            guide.Bx,
        )
        _ch_launch!(
            st,
            "axial guided Ohm field",
            _aoh_guide_completed_electric!,
            n,
            out.E,
            out.B,
            out.J,
            moments.ui,
            out.gradp,
            out.ninv,
            g.alpha,
        )
    end
    return nothing
end

function _aoh_field_values(st, f)
    _ch_launch!(
        st,
        "resident axial fields",
        _ch_field_values!,
        st.config.n,
        _ch_field_arrays(f),
        f.n,
        f.pe,
        f.ninv,
        st.config.nfloor,
        true,
    )
    all(==(_aoh_guide_bx(st.config)), f.B[1]) && all(iszero, f.J[1]) ||
        throw(ArgumentError("CUDA axial Open Hall requires fixed guide B and zero axial current"))
    return nothing
end

function _aoh_reduced(array)
    isempty(array) && return zero(_AOHQ)
    value = sum(array)
    isfinite(value) ||
        throw(ArgumentError("CUDA axial Open Hall work reduction exceeds Float64 range"))
    return _CH._exact_rational(value)
end

function _aoh_magnetic_energy(st, B)
    out = st.work.receipt[1]
    _ch_launch!(st, "SBP magnetic energy", _aoh_magnetic_energy!, st.config.n, out, B, st.config.dx)
    return _aoh_reduced(out)
end

function _aoh_rate!(st, rate, B, opening)
    w, c = st.work, st.config
    _ch_launch!(st, "stage axial current", _aoh_current!, c.n, w.J, B, c.dx)
    guide = _aoh_guide(c)
    if guide === nothing
        _ch_launch!(
            st,
            "stage axial Ohm field",
            _ch_ohm!,
            c.n,
            w.E,
            opening.ui,
            B,
            w.J,
            opening.gradp,
            opening.ninv,
            0.0,
            0.0,
            nothing,
            nothing,
        )
        _ch_launch!(
            st,
            "axial Faraday/SAT and face work",
            _aoh_rate_work!,
            c.n,
            rate,
            w.receipt,
            w.E,
            B,
            w.J,
            opening.ui,
            c.targets,
            c.dx,
        )
        return map(_aoh_reduced, w.receipt)
    end
    g = w.guide::_AOHGuideWork
    ideal = (w.E[2], w.E[3])
    receipts = (w.receipt..., g.receipt...)
    _ch_launch!(
        st,
        "stage axial guide electric fields",
        _aoh_guide_stage_electric!,
        c.n,
        ideal,
        g.hall,
        B,
        w.J,
        opening.ui,
        g.alpha,
    )
    _ch_launch!(
        st,
        "axial weak Hall and advective face work",
        _aoh_guide_rate_work!,
        c.n,
        rate,
        receipts,
        ideal,
        g.hall,
        B,
        w.J,
        opening.ui,
        c.targets,
        guide.traces,
        c.dx,
    )
    return map(_aoh_reduced, receipts)
end

function _aoh_field_interval!(st, opening)
    c = st.config
    guide = _aoh_guide(c)
    Q = _CH._exact_rational
    speed = maximum(abs, opening.ui[1])
    isfinite(speed) || throw(ArgumentError("CUDA axial Open Hall frozen ion velocity is nonfinite"))
    if guide === nothing
        4 * Q(c.fast) * Q(speed) < Q(c.dx) || throw(
            ArgumentError(
                "CUDA axial Open Hall fast interval exceeds its frozen-velocity SBP bound",
            ),
        )
    else
        g = st.work.guide::_AOHGuideWork
        _ch_launch!(
            st,
            "frozen axial guide Hall coefficient",
            _aoh_guide_alpha!,
            c.n,
            g.alpha,
            opening.ninv,
            guide.Bx,
        )
        alpha = maximum(abs, g.alpha)
        dx = Q(c.dx)
        # The H norms of D and D† are at most 2/dx. The inflow
        # penalty adds at most another 2 max|u_x|/dx to advection.
        bound = 4 * (Q(speed) / dx + Q(alpha) / dx^2)
        Q(c.fast) * bound < 1 || throw(
            ArgumentError(
                "CUDA axial Open Hall fast interval exceeds its frozen advective and Hall SBP bound",
            ),
        )
    end
    return nothing
end

function _aoh_finish_field_work(change, channels, ::Nothing)
    raw, current, sat, assembly, left, right = channels
    return _AOHFieldWork((
        change,
        raw,
        current,
        (left, right),
        sat,
        assembly,
        raw + current + left + right,
        change - raw - sat - assembly,
    ))
end

function _aoh_finish_field_work(change, channels, ::NamedTuple)
    raw, current, sat, assembly, left, right, hraw, boundary, hcurrent, hleft, hright = channels
    hall = _AOHGuideHallWork((
        hraw,
        boundary,
        hcurrent,
        (hleft, hright),
        hraw + boundary + hcurrent + hleft + hright,
    ))
    return _AOHGuideFieldWork((
        change,
        raw,
        current,
        (left, right),
        sat,
        assembly,
        raw + boundary + current + left + right,
        change - raw - boundary - sat - assembly,
        hall,
    ))
end

function _aoh_advance_field!(st, B, opening)
    c, w = st.config, st.work
    guide = _aoh_guide(c)
    Q = _CH._exact_rational
    _aoh_field_interval!(st, opening)
    foreach(copyto!, B, opening.B)
    before = _aoh_magnetic_energy(st, B)
    half = _CH._RK4Affine(c.fast, 2)
    full = _CH._RK4Affine(c.fast, 1)
    final = _CH._RK4Affine(c.fast, 6)
    channels = ntuple(_ -> zero(_AOHQ), guide === nothing ? 6 : 11)
    k1, k2, k3, k4 = w.rates
    for _ = 1:c.subcycles
        a = _aoh_rate!(st, k1, B, opening)
        _ch_launch!(st, "axial RK half stage", _ch_affine!, c.n, w.trial, B, (k1,), half)
        b = _aoh_rate!(st, k2, w.trial, opening)
        _ch_launch!(st, "axial RK half stage", _ch_affine!, c.n, w.trial, B, (k2,), half)
        d = _aoh_rate!(st, k3, w.trial, opening)
        _ch_launch!(st, "axial RK full stage", _ch_affine!, c.n, w.trial, B, (k3,), full)
        e = _aoh_rate!(st, k4, w.trial, opening)
        _ch_launch!(st, "axial RK endpoint", _ch_affine!, c.n, B, B, w.rates, final)
        channels = map(
            (total, p, q, r, s) -> total + Q(c.fast) * (p + 2q + 2r + s) / 6,
            channels,
            a,
            b,
            d,
            e,
        )
    end
    change = _aoh_magnetic_energy(st, B) - before
    return _aoh_finish_field_work(change, channels, guide)
end

function _aoh_advance_ions!(
    st,
    species,
    E,
    B,
    opening = nothing,
    workspace = st.motion,
    flux = _aoh_flux_workspaces(st.flux),
)
    c = st.config
    absorbing = flux === nothing ? (false, false) : c.ion_outflow.absorbing
    totals = ntuple(_ -> zero(_AOHQ), 4)
    for (s, ps) in enumerate(species)
        motion = workspace[s]
        x, v = opening === nothing ? (ps.x[1], ps.v) : (opening[s].x, opening[s].v)
        count = length(x)
        iszero(count) && continue
        _ch_launch!(
            st,
            "folded electric gather",
            _aoh_gather!,
            count,
            motion.Ep,
            E,
            x,
            c.L,
            c.dx,
            c.n,
        )
        _ch_launch!(
            st,
            "folded magnetic gather",
            _aoh_gather!,
            count,
            motion.Bp,
            B,
            x,
            c.L,
            c.dx,
            c.n,
        )
        factor = st.factors[s]
        scales = _ch_scales(st, motion, v, factor.qm * c.dt / 2, Val(:boris))
        admitted, _ = _CH._boris_batch_admission(factor.qm * c.dt / 2, factor, c.dt, scales...)
        admitted || throw(ArgumentError("CUDA axial Boris kick exceeds its resident native range"))
        wall =
            flux === nothing ? (nothing, nothing, nothing) :
            (flux[s].side, flux[s].mask, flux[s].kick)
        _ch_launch!(
            st,
            "Boris with axial material faces",
            _aoh_boris_drift!,
            count,
            motion.x,
            motion.v,
            motion.work,
            x,
            v,
            motion.Ep,
            motion.Bp,
            ps.weight,
            ps.q,
            ps.m,
            factor.qm,
            c.dt,
            c.L,
            absorbing,
            wall...,
        )
        totals = map(+, totals, map(_aoh_reduced, motion.work))
    end
    return _AOHIonWork((totals[1], totals[2], (totals[3], totals[4])))
end

function _CH.init!(st::_ResidentCUDAAxialOpenHall, species::AbstractVector = st.species)
    _aoh_acquire(st)
    try
        !st.initialized || throw(ArgumentError("CUDA axial Open Hall initialization is one-time"))
        flux = _aoh_scope(st) do
            _aoh_admit(st, species; ready = false)
            out = st.candidate
            foreach(copyto!, out.B, st.fields.B)
            _aoh_moments!(st, out, map(ps -> ps.x[1], species), map(ps -> ps.v, species), species)
            _aoh_complete_fields!(st, out, out)
            _aoh_field_values(st, out)
            initialized = st.flux === nothing ? nothing : _aoh_flux_init!(st, st.flux, species)
            CUDA.synchronize(st.stream)
            return initialized
        end
        st.fields, st.candidate = st.candidate, st.fields
        st.flux = flux
        st.initialized = true
        return st
    finally
        _aoh_release(st)
    end
end

function _aoh_next_motion(st, endpoint)
    return map(endpoint, st.motion, st.opening_ions) do ps, work, previous
        count = length(ps.weight)
        count == length(work.x) || return _aoh_motion(count)
        orbit = count == length(previous.x) ? previous : _aoh_orbit(count)
        return _AOHMotion(orbit.x, orbit.v, work.Ep, work.Bp, work.scales, work.work)
    end
end

function _CH.step!(
    st::_ResidentCUDAAxialOpenHall,
    species::AbstractVector = st.species;
    dt::Real = st.config.dt,
)
    _aoh_acquire(st)
    try
        h = _ch_duration(dt)
        iszero(h) ||
            isequal(h, st.config.dt) ||
            throw(ArgumentError("CUDA axial Open Hall requires its fixed macro interval"))
        prepared = _aoh_scope(st) do
            _aoh_admit(st, species)
            _aoh_field_values(st, st.fields)
            iszero(h) && return nothing
            time, step = _CH._validated_step_clock(st.time, st.step, h)
            plan = _aoh_birth_plan(st.config, step)
            out = st.candidate
            field = _aoh_advance_field!(st, out.B, st.fields)
            _aoh_complete_fields!(st, out, st.fields)
            ions = _aoh_advance_ions!(st, species, out.E, out.B)
            flux = st.flux
            endpoint, retained = _aoh_candidate_populations(
                st,
                species,
                st.motion,
                plan,
                _aoh_flux_workspaces(flux),
            )
            _aoh_moments!(
                st,
                out,
                map(ps -> ps.x[1], endpoint),
                map(ps -> ps.v, endpoint),
                endpoint,
            )
            _aoh_complete_fields!(st, out, out)
            _aoh_field_values(st, out)
            opening_ions = [_AOHOrbit(ps.x[1], ps.v) for ps in species]
            recycled = _aoh_next_motion(st, endpoint)
            bindings = map(_ch_binding, endpoint)
            next_flux = if flux === nothing
                nothing
            else
                work = _aoh_flux_next_work(flux, endpoint)
                latest = _aoh_flux_receipt!(
                    st,
                    flux.work,
                    work,
                    species,
                    st.motion,
                    endpoint,
                    retained,
                    _aoh_flux_open_inventory(st, flux),
                    ions,
                    step,
                )
                _aoh_flux_next(st, flux, work, endpoint, latest)
            end
            report = (field = field, ions = ions)
            cumulative = (
                field = _aoh_add(st.cumulative.field, field),
                ions = _aoh_add(st.cumulative.ions, ions),
            )
            CUDA.synchronize(st.stream)
            return (;
                time,
                step,
                endpoint,
                opening_ions,
                recycled,
                bindings,
                report,
                cumulative,
                next_flux,
            )
        end
        prepared === nothing && return st
        for (ps, row) in zip(st.species, prepared.endpoint)
            ps.x, ps.v = row.x, row.v
            ps.weight, ps.id, ps.tag = row.weight, row.id, row.tag
        end
        st.opening, st.fields, st.candidate = st.fields, st.candidate, st.opening
        st.opening_ions = prepared.opening_ions
        st.motion, st.binding = prepared.recycled, prepared.bindings
        st.time, st.step = prepared.time, prepared.step
        st.last, st.cumulative = prepared.report, prepared.cumulative
        st.flux = prepared.next_flux
        return st
    finally
        _aoh_release(st)
    end
end

_CH.step!(st::_ResidentCUDAAxialOpenHall, dt::Real) = _CH.step!(st; dt)
_CH.step!(st::_ResidentCUDAAxialOpenHall, species::AbstractVector, dt::Real) =
    _CH.step!(st, species; dt)
