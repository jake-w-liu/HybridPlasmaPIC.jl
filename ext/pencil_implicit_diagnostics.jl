# Only scalar work, momentum and constraint extrema cross the communicator.
function _implicit_divergences!(st, f, h, history = nothing)
    w, g = st.work, st.g
    pencil = PencilArrays.pencil(g.physical)
    # One set of global extrema for all active components. An offset
    # chosen on a single pencil could introduce a jump at the seam.
    vectors = (f.E, f.B, f.J)
    count = iszero(h) ? 2 : 3
    bounds = Vector{eltype(w.density)}(undef, 6count)
    for j = 1:count, d = 1:3
        lo, hi = extrema(parent(vectors[j][d]))
        i = 6(j - 1) + 2d
        bounds[i-1], bounds[i] = -lo, hi
    end
    MPI.Allreduce!(bounds, MPI.MAX, g.fft.comm)
    for j = 1:count
        inputs = ntuple(Val(3)) do d
            a = vectors[j][d]
            i = 6(j - 1) + 2d
            values = HPIC._implicit_em_divergence_input!(
                w.curlE[d],
                parent(a),
                -bounds[i-1],
                bounds[i],
            )
            values === parent(a) ? a : PencilArrays.PencilArray(pencil, values)
        end
        SpectralOperators.divergence!(PencilArrays.PencilArray(pencil, w.divergence[j]), inputs, g)
    end
    z = zero(Rational{BigInt})
    # Combine three maxima, five particle sums and six field sums in one collective.
    # A particle can have changed owner since the opening of this step.
    initial = history === nothing ? (z, z, z) : ntuple(_ -> z, 14)
    values = _pencil_exact_sum(
        g.fft.comm,
        _PENCIL_IMPLICIT_CONTEXT,
        "local constraints",
        "constraint maxima",
        initial,
        (a, b) -> ntuple(i -> i <= 3 ? max(a[i], b[i]) : a[i] + b[i], length(a)),
    ) do
        arrays = (rho_np1 = parent(f.rho_np1),)
        defects =
            HPIC._implicit_em_constraint_defects(w, arrays, parent(f.rho_n), h, !iszero(h))
        history === nothing && return defects
        particles = HPIC._implicit_em_particle_moments(history.species, w.mobile)
        (defects..., particles..., HPIC._implicit_em_field_moments(st, f)...)
    end
    return values
end

# A completed boundary must satisfy the physical constraints using the
# *current* scales and, after a step, the saved *opening* scales as well.
function _implicit_constraints!(
    st::DistributedImplicitEMPIC{T},
    f,
    charges,
    report = nothing,
    species = st.owners,
) where {T}
    w = st.work
    history = report === nothing ? nothing : (; species, report)
    values = _implicit_divergences!(st, f, report === nothing ? zero(T) : report.dt, history)
    defects = values[1:3]
    floor = HPIC._implicit_em_reference_scales!(st, f, charges.scale)
    if report !== nothing
        HPIC._implicit_em_check_opening_moments(report, values[4:8])
        opening = HPIC._implicit_pic_max(st, maximum(abs, parent(f.rho_n)))
        HPIC._implicit_em_history_gate(st, report, defects, floor, opening)
    end
    constraints = HPIC._implicit_em_gate(
        T,
        st.constraint_tolerances,
        (zero(floor), defects[2], defects[3]),
        (w.charge_scale, w.divergence_scale),
    )
    reservoirs = if report !== nothing
        field = HPIC._implicit_em_check_field_history(st, report, values[9:14])
        (values[5], field, values[6:8]...)
    end
    return constraints, reservoirs
end

function _implicit_ready!(st, f, species, report)
    charges = _pencil_pic_charges(st, species, _PENCIL_IMPLICIT_CONTEXT)
    density = PencilArrays.PencilArray(PencilArrays.pencil(st.g.physical), st.work.density)
    _pencil_deposit_charge!(density, st, species, _PENCIL_IMPLICIT_CONTEXT)
    # The routed density is rounded once from complete sums. Repartitioning
    # changes neither the rounding rule nor a nonzero stored charge.
    # Share the charge agreement reduction. A mismatch on any rank wins.
    # A locally empty pencil can carry current from another rank, so enforce
    # the static-source identity only if no rank has mobile charge.
    local_status = if st.work.density != parent(f.rho_np1)
        -1
    elseif report !== nothing && HPIC._implicit_em_no_mobile_charge(species, st.work.mobile)
        1
    else
        0
    end
    status = MPI.Allreduce(local_status, min, st.g.fft.comm)
    status < 0 && throw(ArgumentError("distributed implicit EM charge differs from its particles"))
    status > 0 && HPIC._implicit_em_static_history(st, f, report)
    constraints, reservoirs = _implicit_constraints!(st, f, charges, report, species)
    return constraints, charges.particle, reservoirs
end

HPIC._implicit_em_trial_defects!(st::DistributedImplicitEMPIC) =
    _implicit_divergences!(st, _implicit_pencils(st.g, st.work.endpoint), st.work.h)
function _implicit_pencil_report(st::DistributedImplicitEMPIC{T}, time, step) where {T}
    defects = HPIC._implicit_em_trial_defects!(st)
    constraints = try
        HPIC._implicit_em_endpoint_gate(st, defects)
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
        (_, gauss, magnetic), particle_charge, totals =
            _implicit_ready!(st, st.fields, st.owners, st.last_report)
        if totals === nothing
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
                field =
                    HPIC._field_energy_rational(f.E, f.B, HPIC._exact_rational(st.c)^2, st.g.dx)
                (
                    HPIC._kinetic_energy_rational(st.owners),
                    field,
                    HPIC._momentum_rational(st.owners)...,
                )
            end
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
