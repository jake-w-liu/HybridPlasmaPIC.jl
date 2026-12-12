# Shared host policies for the CUDA and Metal periodic Yee PIC extensions.
function _yee_fine_duration(h::T, subcycles, numerics, owner) where {T}
    subcycles isa Integer && !(subcycles isa Bool) && 1 <= subcycles <= typemax(Int) ||
        throw(ArgumentError("$owner subcycles must be a positive Int-sized integer"))
    count = Int(subcycles)
    count == 1 && return h, count
    Q = numerics._exact_rational
    fine = numerics._from_exact(T, Q(h) / count)
    isfinite(fine) && fine >= floatmin(T) && count * Q(fine) == Q(h) ||
        throw(ArgumentError("$owner timestep must divide exactly into normal native subintervals"))
    return fine, count
end

function _yee_cycle_banks(n, subcycles, counts, fields, impulse, position_velocity)
    subcycles == 1 && return nothing
    # Each substep retains at most seven field and three impulse arrays per
    # bank. Bound their simultaneous represented array length arithmetic.
    Base.checked_mul(Base.checked_mul(n, subcycles), 2 * 10 * sizeof(Float64))
    bank() =
        (fields = [fields(n) for _ = 1:subcycles-1], impulses = [impulse(n) for _ = 1:subcycles])
    return (accepted = bank(), candidate = bank(), alternate = map(position_velocity, counts))
end

function _yee_cycle_grid_arrays(bank)
    fields = Iterators.flatten(((f.E..., f.B..., f.rho) for f in bank.fields))
    return Iterators.flatten((fields, Iterators.flatten(bank.impulses)))
end

function _yee_download_fine(bank, step, download)
    if iszero(step)
        return (fields = [], impulses = [])
    end
    return (fields = map(download, bank.fields), impulses = [map(Array, j) for j in bank.impulses])
end

function _yee_restore_cycles(cycles, s, counts, upload, upload_vector, new_alternate)
    cycles === nothing && return nothing
    accepted = cycles.accepted
    if !iszero(s.step)
        F, I = eltype(accepted.fields), eltype(accepted.impulses)
        history = s.subcycle_history
        accepted = (
            fields = F[upload(f) for f in history.fields],
            impulses = I[map(upload_vector, j) for j in history.impulses],
        )
    end
    return (
        accepted = accepted,
        candidate = cycles.candidate,
        alternate = map(new_alternate, counts),
    )
end

function _yee_validate_fine!(arrays, saved, hostfields, hostimpulses, supported, owner)
    history = saved.subcycle_history
    history isa NamedTuple &&
        keys(history) == (:fields, :impulses) &&
        history.fields isa Vector &&
        history.impulses isa Vector ||
        throw(ArgumentError("$owner checkpoint fine history has an invalid layout"))
    stages = iszero(saved.step) ? 0 : saved.configuration.subcycles
    length(history.fields) == max(0, stages - 1) && length(history.impulses) == stages ||
        throw(ArgumentError("$owner checkpoint fine history differs from its accepted phase"))
    n = only(saved.configuration.n)
    for f in history.fields
        append!(arrays, hostfields(f, n))
    end
    for j in history.impulses
        hostimpulses(j, n)
        append!(arrays, j)
    end
    iszero(stages) && return nothing
    for (d, total) in enumerate(saved.last_impulse), i in eachindex(total)
        sum_j = history.impulses[1][d][i]
        for k = 2:stages
            sum_j += history.impulses[k][d][i]
            supported(sum_j) ||
                throw(ArgumentError("$owner checkpoint macro impulse sum exceeds the native range"))
        end
        isequal(sum_j, total[i]) ||
            throw(ArgumentError("$owner checkpoint macro and fine impulses disagree"))
    end
    return nothing
end

function _yee_fine_report(s, Q, source_work)
    history = s.subcycle_history
    n, dx = only(s.configuration.n), Q(only(s.configuration.dx))
    work = continuity = ampere = rounding = zero(dx)
    opening = s.previous
    stages = length(history.impulses)
    for (k, impulse) in enumerate(history.impulses)
        closing = k == stages ? s.fields : history.fields[k]
        work += source_work(opening.E, closing.E, impulse, only(s.configuration.dx))
        for i = 1:n
            j = i == 1 ? n : i - 1
            jx = Q(impulse[1][i])
            continuity = max(
                continuity,
                abs(Q(closing.rho[i]) - Q(opening.rho[i]) + (jx - Q(impulse[1][j])) / dx),
            )
            ampere = max(ampere, abs(Q(closing.E[1][i]) - Q(opening.E[1][i]) + jx))
        end
        opening = closing
    end
    for (d, total) in enumerate(s.last_impulse), i in eachindex(total)
        exact = sum((Q(j[d][i]) for j in history.impulses); init = zero(dx))
        rounding = max(rounding, abs(Q(total[i]) - exact))
    end
    return (
        subcycles = s.configuration.subcycles,
        fine_dt = s.configuration.fine_dt,
        last_fine_steps = stages,
        last_fine_source_work = work,
        last_max_fine_continuity_error = continuity,
        last_max_fine_longitudinal_ampere_error = ampere,
        last_macro_impulse_rounding_error = rounding,
    )
end
