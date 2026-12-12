function _sg_free_checkpoint_phase(st, phase::_SlabFreePhase)
    relative = phase.relative_entropy
    length(relative) == length(st.owners) &&
        all(x -> isfinite(x) && x >= 0,
            (phase.parallel, phase.perpendicular, phase.polarization, phase.electric,
             phase.magnetic, phase.particle_free_energy, relative...)) ||
        throw(ArgumentError("gyrokinetic free-energy checkpoint phase is invalid"))
    expected = sum(
        i -> _exact_rational(st.electromagnetic.free.temperatures[i]) * relative[i],
        eachindex(relative),
    )
    expected == phase.particle_free_energy ||
        throw(ArgumentError("gyrokinetic free-energy checkpoint entropy scaling differs"))
    return nothing
end

function _sg_free_checkpoint_arrays(st::SlabGyrokineticPIC{T}, saved, populations) where {T}
    history = saved.free_energy
    history isa _SlabFreeHistory{T} ||
        throw(ArgumentError("gyrokinetic checkpoint free-energy history type differs"))
    _sg_free_checkpoint_phase(st, history.initial)
    foreach(p -> _sg_free_checkpoint_phase(st, p), history.latest)
    energy = saved.electromagnetic.energy
    _sg_free_hamiltonian(history.initial) == energy.initial &&
        _sg_free_hamiltonian(history.latest.before) == energy.before &&
        _sg_free_hamiltonian(history.latest.after) == energy.after ||
        throw(ArgumentError("gyrokinetic checkpoint free-energy Hamiltonian history differs"))
    opening = history.opening
    if iszero(saved.step)
        opening === nothing && all(==(history.initial), history.latest) ||
            throw(ArgumentError("initial gyrokinetic free-energy history contains completed work"))
        return ()
    end
    (saved.step > 1 || history.latest.before == history.initial) ||
        throw(ArgumentError("first gyrokinetic free-energy step differs from its initialized phase"))
    opening isa _SlabFreeOpening{T} &&
        length(opening.X) == length(opening.canonical) == length(opening.mu) == length(st._counts) &&
        size(opening.phi) == size(opening.apar) == st.g.n && all(isfinite, opening.phi) && all(isfinite, opening.apar) ||
        throw(ArgumentError("gyrokinetic checkpoint lacks finite opening free-energy arrays"))
    for k in eachindex(st._counts)
        n = st._counts[k]
        length(opening.canonical[k]) == length(opening.mu[k]) == n &&
            all(isfinite, opening.canonical[k]) &&
            all(x -> isfinite(x) && x >= 0, opening.mu[k]) &&
            all(d -> length(opening.X[k][d]) == n &&
                     all(x -> 0 <= x < st.g.L[d], opening.X[k][d]), 1:3) ||
            throw(ArgumentError("gyrokinetic free-energy opening phase differs from fixed geometry"))
    end
    if st.pair === nothing
        all(k -> isequal(opening.mu[k], populations[k].mu), eachindex(st._counts)) ||
            throw(ArgumentError("source-free gyrokinetic free-energy record changes fixed moments"))
    else
        pair_opening = saved.pair_opening
        isequal(opening.X, pair_opening.X) && isequal(opening.mu, pair_opening.mu) ||
            throw(ArgumentError("gyrokinetic free-energy opening and pair replay operands differ"))
    end
    return (
        opening.X, opening.canonical, opening.mu, opening.phi, opening.apar,
        opening.canonical..., opening.mu..., (a for tuple in opening.X for a in tuple)...,
    )
end

function _sg_free_checkpoint_opening!(st, saved, radii, first_moments)
    iszero(saved.step) && return nothing
    opening = saved.free_energy.opening
    w, em = st.work, st.electromagnetic
    stage = w.trial
    for k in eachindex(stage)
        foreach(copyto!, stage[k].X, opening.X[k])
        copyto!(stage[k].vpar, opening.canonical[k])
    end
    _sg_deposit!(st, stage, radii, opening.mu)
    copyto!(w.phi, opening.phi)
    source_scale = _sg_fft!(w.source, w.rho, st.g, st._gain)
    phi_scale = _sg_fft!(w.phihat, opening.phi, st.g, one(st.B0))
    _sg_field_receipt(st, source_scale, phi_scale)
    copyto!(em.trial_apar, opening.apar)
    receipt = _sg_em_receipt!(st, stage)
    electrostatic = _sg_field_energy(st, one(st.B0))
    before = _sg_free_phase(st, stage, em.mechanical, opening.mu, electrostatic, receipt.magnetic_energy)
    opened = first_moments === nothing ? before :
        _sg_free_phase(st, stage, em.mechanical, first_moments, electrostatic, receipt.magnetic_energy)
    return before, opened
end

function _sg_free_checkpoint_endpoint!(st, saved, populations, opening_budget, free_pair)
    budget = saved.free_energy.latest
    magnetic = saved.electromagnetic.ampere.magnetic_energy
    electrostatic = _sg_field_energy(st, one(st.B0))
    em = st.electromagnetic
    after = _sg_free_phase(
        st, populations, em.mechanical, map(p -> p.mu, populations), electrostatic, magnetic,
    )
    closing = free_pair === nothing ? after :
        _sg_free_phase(st, populations, em.mechanical, free_pair.moments, electrostatic, magnetic)
    before, opened = opening_budget === nothing ? (after, after) : opening_budget
    expected = (before = before, after_opening = opened, before_closing = closing, after = after)
    expected == budget ||
        throw(ArgumentError("gyrokinetic free-energy stages differ from the replayed boundary and collision phases"))
    receipt = st.pair === nothing ? nothing : saved.last_pair_collision
    half_work = free_pair === nothing ? nothing : free_pair.work
    _sg_free_check_collisions(expected, receipt, half_work)
    return nothing
end
