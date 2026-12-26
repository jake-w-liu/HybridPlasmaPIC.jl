# Only scalar work, momentum and constraint extrema cross the communicator.
function _implicit_divergences!(st, f, h)
    w, g = st.work, st.g
    Q = HPIC._exact_rational
    pencil = PencilArrays.pencil(g.physical)
    SpectralOperators.divergence!(PencilArrays.PencilArray(pencil, w.divergence[1]), f.E, g)
    SpectralOperators.divergence!(PencilArrays.PencilArray(pencil, w.divergence[2]), f.B, g)
    if !iszero(h)
        SpectralOperators.divergence!(PencilArrays.PencilArray(pencil, w.divergence[3]), f.J, g)
    end
    z = zero(Rational{BigInt})
    return _pencil_exact_sum(
        g.fft.comm,
        _PENCIL_IMPLICIT_CONTEXT,
        "local constraints",
        "constraint maxima",
        (z, z, z),
        (a, b) -> map(max, a, b),
    ) do
        arrays = (rho_np1 = parent(f.rho_np1),)
        HPIC._implicit_em_constraint_defects(w, arrays, parent(f.rho_n), h, !iszero(h))
    end
end

# A completed boundary must satisfy the physical constraints using the
# *current* scales and, after a step, the saved *opening* scales as well.
function _implicit_constraints!(
    st::DistributedImplicitEMPIC{T},
    f,
    charges,
    report = nothing,
) where {T}
    w, g, Q = st.work, st.g, HPIC._exact_rational
    defects = _implicit_divergences!(st, f, report === nothing ? zero(T) : report.dt)
    floor = max(one(Rational{BigInt}), charges.scale / prod(Q, g.dx))
    divE = HPIC._implicit_pic_max(st, maximum(abs, w.divergence[1]))
    magnetic = HPIC._implicit_pic_max(st, maximum(a -> maximum(abs, parent(a)), f.B))
    w.charge_scale = max(floor, Q(divE))
    w.divergence_scale = max(one(floor), Q(magnetic) / minimum(Q, g.dx))
    if report !== nothing
        charge, divergence = report.constraint_scales
        tolerance = sum(Q, st.constraint_tolerances)
        opening = HPIC._implicit_pic_max(st, maximum(abs, parent(f.rho_n)))
        charge >= floor && (charge == floor || (1 - tolerance) * charge <= Q(opening)) ||
            throw(ArgumentError("implicit EM opening charge scale differs"))
        limit = max(one(floor), Q(report.scales[3]) / minimum(Q, g.dx))
        1 <= divergence <= limit && (report.scales[3] == 1 || divergence == limit) ||
            throw(ArgumentError("implicit EM opening magnetic scale differs"))
        HPIC._implicit_em_gate(T, st.constraint_tolerances, defects, report.constraint_scales)
    end
    return HPIC._implicit_em_gate(
        T,
        st.constraint_tolerances,
        (zero(floor), defects[2], defects[3]),
        (w.charge_scale, w.divergence_scale),
    )
end

function _implicit_ready!(st, f, species, report)
    charges = _pencil_pic_charges(st, species, _PENCIL_IMPLICIT_CONTEXT)
    density = PencilArrays.PencilArray(PencilArrays.pencil(st.g.physical), st.work.density)
    _pencil_deposit_charge!(density, st, species, _PENCIL_IMPLICIT_CONTEXT)
    # The routed density is rounded once from complete sums. Repartitioning
    # changes neither the rounding rule nor a nonzero stored charge.
    # Share the charge agreement reduction. A mismatch on any rank wins.
    # A locally empty pencil can carry current from another rank, so enforce
    # the static-source identity only if no rank has mobile weight.
    local_status = if st.work.density != parent(f.rho_np1)
        -1
    elseif report !== nothing && HPIC._implicit_em_no_mobile_weight(st, species)
        1
    else
        0
    end
    status = MPI.Allreduce(local_status, min, st.g.fft.comm)
    status < 0 && throw(ArgumentError("distributed implicit EM charge differs from its particles"))
    status > 0 && HPIC._implicit_em_static_history(st, f, report)
    return _implicit_constraints!(st, f, charges, report), charges.particle
end

function _implicit_pencil_report(st::DistributedImplicitEMPIC{T}, time, step) where {T}
    w = st.work
    defects = _implicit_divergences!(st, _implicit_pencils(st.g, w.endpoint), w.h)
    constraints = try
        HPIC._implicit_em_gate(
            T,
            st.constraint_tolerances,
            defects,
            (w.charge_scale, w.divergence_scale),
        )
    catch err
        err isa HPIC._ImplicitEMTrialError || rethrow()
        throw(
            HPIC._implicit_em_failure(
                st,
                :endpoint_domain,
                CapturedException(err, catch_backtrace()),
            ),
        )
    end
    z = zero(Rational{BigInt})
    totals = _pencil_exact_sum(
        st.g.fft.comm,
        _PENCIL_IMPLICIT_CONTEXT,
        "local work",
        "work reduction",
        ntuple(_ -> z, 8),
        (a, b) -> map(+, a, b),
    ) do
        dk, du, particle, raw, current, dp = HPIC._implicit_em_work(st)
        (dk, du, particle, raw, current, dp...)
    end
    work = (totals[1:5]..., totals[6:8])
    return HPIC._implicit_em_finish_report(st, time, step, constraints, work)
end

function HPIC.implicit_em_diagnostics(
    st::DistributedImplicitEMPIC{T},
    species = st.owners,
) where {T}
    return _with_implicit_pencils(st) do
        _implicit_agreement(st, species, :diagnostics)
        (_, gauss, magnetic), particle_charge =
            _implicit_ready!(st, st.fields, st.owners, st.last_report)
        z = zero(Rational{BigInt})
        totals = _pencil_exact_sum(
            st.g.fft.comm,
            _PENCIL_IMPLICIT_CONTEXT,
            "reservoirs",
            "reservoir reduction",
            ntuple(_ -> z, 5),
            (a, b) -> map(+, a, b),
        ) do
            f = HPIC._implicit_em_local_fields(st)
            field = HPIC._field_energy_rational(f.E, f.B, HPIC._exact_rational(st.c)^2, st.g.dx)
            (HPIC._kinetic_energy_rational(st.owners), field, HPIC._momentum_rational(st.owners)...)
        end
        display(x) = HPIC._from_exact(T, x)
        result = (
            kinetic = display(totals[1]),
            field = display(totals[2]),
            total = display(totals[1] + totals[2]),
            momentum = map(display, totals[3:5]),
            particle_charge = particle_charge,
            gauss = gauss,
            magnetic_divergence = magnetic,
            velocity_time_offset = zero(T),
            magnetic_time_offset = zero(T),
            current_time_offset = st.step[] == 0 ? zero(T) : -st.last_dt[] / 2,
            last_report = deepcopy(st.last_report),
        )
        all(st.work.mobile) ? result : merge(result, (mobile = Tuple(st.work.mobile),))
    end
end
