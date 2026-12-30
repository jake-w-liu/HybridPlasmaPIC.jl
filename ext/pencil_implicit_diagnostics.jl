# Only ranks sharing a derivative line need its extrema. Use the existing
# pencil subcommunicators and pack E, B and (for a step) J together.
# A complete local line takes the serial path with no extra storage.
function _implicit_line_bounds(w, vectors, count, pencil, axis::Val{d}) where {d}
    partition = findfirst(==(d), PencilArrays.decomposition(pencil))
    partition === nothing && return nothing
    topology = PencilArrays.topology(pencil)
    size(topology)[partition] == 1 && return nothing
    sample = parent(vectors[1][d])
    lines = HPIC._implicit_em_lines(sample, axis)
    # Physical pencils split at most two axes. Derivative probes are
    # inactive during constraint checks. Each work vector holds at least
    # six entries per local cell, enough for both extrema of E, B and J
    # even on a one-cell slice. Keep the two split axes disjoint.
    storage = partition == 1 ? w.probe : w.probe_residual
    packed = view(storage, 1:(2count*length(lines)))
    bounds = reshape(packed, 2, length(lines), count)
    for j = 1:count
        field = parent(vectors[j][d])
        for (i, I) in enumerate(lines)
            lo, hi = extrema(HPIC._implicit_em_line(field, I, axis))
            bounds[1, i, j], bounds[2, i, j] = -lo, hi
        end
    end
    comm = topology.subcomms[partition]
    # A wide, thin pencil can have more line bounds than fit one MPI count.
    if length(bounds) <= typemax(Cint)
        MPI.Allreduce!(packed, MPI.MAX, comm)
    else
        for first = 1:Int(typemax(Cint)):length(bounds)
            last = min(length(bounds), first + Int(typemax(Cint)) - 1)
            MPI.Allreduce!(view(packed, first:last), MPI.MAX, comm)
        end
    end
    return bounds
end

# Local constancy alone could hide a discontinuity at a rank seam.
# Complete every split-axis reduction before the final global vote.
function _implicit_transverse_seed(st, f)
    w = st.work.endpoint
    HPIC._implicit_pic_all(st, HPIC._implicit_em_transverse_seed(w.E, w.rho_n)) || return false
    pencil = PencilArrays.pencil(st.g.physical)
    transverse = true
    for d = 1:3
        bounds = _implicit_line_bounds(st.work, (f.E,), 1, pencil, Val(d))
        bounds === nothing && continue
        for i in axes(bounds, 2)
            transverse &= -bounds[1, i, 1] == bounds[2, i, 1]
        end
    end
    return HPIC._implicit_pic_all(st, transverse)
end

function _implicit_divergences!(st, f, h, history = nothing)
    w, g = st.work, st.g
    pencil = PencilArrays.pencil(g.physical)
    vectors = (f.E, f.B, f.J)
    count = iszero(h) ? 2 : 3
    bounds = ntuple(d -> _implicit_line_bounds(w, vectors, count, pencil, Val(d)), Val(3))
    for j = 1:count
        inputs = ntuple(Val(3)) do d
            a = vectors[j][d]
            values =
                HPIC._implicit_em_divergence_lines!(w.curlE[d], parent(a), Val(d), bounds[d], j)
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
    # No local marker is needed to carry a remote deposit. Combine the
    # directions of motion and current across pencils. A mismatch sets all bits.
    local_status = if st.work.density != parent(f.rho_np1)
        -1
    elseif report === nothing
        0
    else
        HPIC._implicit_em_source_flags(f, species, st.work.mobile, report)
    end
    status = MPI.Allreduce(local_status, MPI.BOR, st.g.fft.comm)
    status < 0 && throw(ArgumentError("distributed implicit EM charge differs from its particles"))
    report === nothing || HPIC._implicit_em_source_history(st, f, report, status)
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
            current_time_offset = st.step[] == 0 ? zero(T) : -st.last_report.dt / 2,
            last_report = deepcopy(st.last_report),
        )
        all(st.work.mobile) ? result : merge(result, (mobile = Tuple(st.work.mobile),))
    end
end
