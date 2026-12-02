struct _YeeEMLayerLedger
    initial_energy::_YeeLayerQ
    last_face_loss::NTuple{2,_YeeLayerQ}
    total_face_loss::NTuple{2,_YeeLayerQ}
    last_work::_YeeLayerQ
    total_work::_YeeLayerQ
    last_defect::_YeeLayerQ
    total_defect::_YeeLayerQ
end

const _YeeEMDamping = NTuple{2,Vector{_YeeLayerQ}}

struct _YeeEMLayer{T}
    cells::NTuple{1,NTuple{2,Int}}
    peak_rate::NTuple{1,NTuple{2,T}}
    profile::Symbol
    before::YeeFields{1,T}
    damping::Base.RefValue{Union{Nothing,Tuple{T,_YeeEMDamping}}}
    ledger::Base.RefValue{_YeeEMLayerLedger}
end

function _ye_empty_layer_ledger(energy)
    z = zero(_YeeLayerQ)
    return _YeeEMLayerLedger(energy, (z, z), (z, z), z, z, z, z)
end

_ye_make_layer(g::YeeGrid{1}, ::Nothing) = nothing
function _ye_make_layer(g::YeeGrid{1,T}, options) where {T}
    options isa NamedTuple &&
        haskey(options, :cells) && haskey(options, :peak_rate) &&
        all(name -> name in (:cells, :peak_rate, :profile), keys(options)) ||
        throw(ArgumentError("conductive_layer requires cells and peak_rate, with optional profile"))
    profile = get(options, :profile, :quadratic)
    cells, rates = _yee_profile_config(g, options.cells, options.peak_rate, profile)
    all(iszero, only(cells)) && return nothing
    return _YeeEMLayer{T}(
        cells,
        rates,
        profile,
        YeeFields(g),
        Ref{Union{Nothing,Tuple{T,_YeeEMDamping}}}(nothing),
        Ref(_ye_empty_layer_ledger(zero(_YeeLayerQ))),
    )
end

"""
    YeeElectromagneticPIC(g; shape::YeeTriangularCloud, c=1,
                         background_charge=zero(T), left_plate_charge=zero(T),
                         conductive_layer=nothing)

Synchronized fixed-step, event-free nonrelativistic CPU Float32/64 1D3V
electromagnetic cloud
PIC on a closed PEC grid. All x/v/E/B are at integer time. Set admissible
transverse E/B before `init!`; Ex is initialized from the existing cloud Gauss
and isolated-plate convention. Bx must be stored zero; tangential E endpoints
must be stored zero. Both transverse polarizations and velocities evolve.

Each half-kick retains complete original-geometry GE/GB, original q/m and the
original resolved full-dt half through canonical Boris. Only its final velocity
components round to grid precision. A gathered component need not fit grid
precision when the completed velocity is finite. Ordinary native velocity bits
are not preserved; other stage quantities still use their existing IEEE owners.

Explicitly select a fixed physical cloud width. Nearest rounding and gradual
underflow, frozen source/provenance/storage identities, strict CFL/rest guards
and a conservative full-speed physical-energy exit tube are required. These
are not general nonlinear stability or accuracy certificates. Candidate drift
endpoints must also be strictly interior. No reflection, clipping or wrapping
is supplied. Every required candidate/diagnostic is completed before public
publication; private scratch can change on rejection.

`last_modified_energy_defect` is rounded-diagnostic DeltaK minus field source
work. `last_physical_energy_change` is the complete original-input change of
physical K+U at the two stored states. Stepping requires finite old/new rounded
kinetic diagnostics, source work and stored histories. Neither defect is forced
to zero.

An optional `conductive_layer=(cells=((left,right),), peak_rate=((left,right),),
profile=:quadratic)` applies matched electric and magnetic attenuation to
both transverse polarizations in a graded layer next to the PEC end faces.
The two damping half-steps surround the complete charged Yee map. Longitudinal
E, magnetic divergence, charge and free plates keep their existing update.
Use `:quadratic` or `:cubic` and require `dt*maximum(peak_rate[1])/4 < 1`.
The layer records actual energy removed per face, exact source work from the
charged map and the field-balance defect. Particles remain strictly interior.

This model has a distinct checkpoint schema and one clock; all arrays retain identity.
Supplied particle storage must support ordinary Julia writes and alias detection.
Read-only `Base.Experimental.Const` and atomic-only storage, including standard
wrappers, reject during preflight. The rejection guarantee excludes OS protection
changes, custom setter failures and concurrent mutation or stepping.
"""
struct YeeElectromagneticPIC{T,S<:YeeTriangularCloud,B,P,L}
    g::YeeGrid{1,T}
    shape::S
    background_charge::B
    left_plate_charge::P
    c::T
    fields::YeeFields{1,T}
    time::Base.RefValue{T}
    step::Base.RefValue{Int}
    initialized::Base.RefValue{Bool}
    last_dt::Base.RefValue{T}
    right_plate_charge::Base.RefValue{Rational{BigInt}}
    last_impulse::NTuple{3,Vector{T}}
    last_work::Base.RefValue{T}
    last_modified_energy_defect::Base.RefValue{T}
    last_physical_energy_change::Base.RefValue{T}
    _candidate::YeeFields{1,T}
    _impulse::NTuple{3,Vector{T}}
    _charge_workspace::YeeChargeWorkspace{T}
    _stage::Base.RefValue{_YeeLongitudinalStage{T}}
    _cfl::T
    _layer::L
end
function YeeElectromagneticPIC(
    g::YeeGrid{1,T};
    shape::YeeTriangularCloud,
    c = 1,
    background_charge = zero(T),
    left_plate_charge = zero(T),
    conductive_layer = nothing,
) where {T}
    g.periodic[1] && throw(ArgumentError("electromagnetic cloud PIC requires closed PEC"))
    b = _yl_source_scalar("background_charge", background_charge, T)
    sigma = _yl_source_scalar("left_plate_charge", left_plate_charge, T)
    speed = _require_finite_positive_real("c", c, T)
    fields, candidate = YeeFields(g), YeeFields(g)
    impulse() = ntuple(c -> zeros(T, length(fields.E[c])), 3)
    stage = _YeeLongitudinalStage{T}(ParticleSet{1,T}[], Tuple[], _ElectrostaticHostParticle{1,T}[])
    layer = _ye_make_layer(g, conductive_layer)
    return YeeElectromagneticPIC{T,typeof(shape),typeof(b),typeof(sigma),typeof(layer)}(
        g,
        shape,
        b,
        sigma,
        speed,
        fields,
        Ref(zero(T)),
        Ref(0),
        Ref(false),
        Ref(zero(T)),
        Ref(-_exact_rational(sigma) - _exact_rational(b) * _exact_rational(g.L[1])),
        impulse(),
        Ref(zero(T)),
        Ref(zero(T)),
        Ref(zero(T)),
        candidate,
        impulse(),
        YeeChargeWorkspace(g),
        Ref(stage),
        _yee_cfl(g, speed),
        layer,
    )
end
YeeElectromagneticPIC(g::YeeGrid; kwargs...) =
    throw(ArgumentError("electromagnetic cloud PIC requires one spatial dimension"))
maxwell_cfl(st::YeeElectromagneticPIC) = st._cfl
_yee_closed_references(st::YeeElectromagneticPIC) = (
    st.time,
    st.last_dt,
    st.last_work,
    st.last_modified_energy_defect,
    st.last_physical_energy_change,
)
_yl_validate_populations(st::YeeElectromagneticPIC, species) =
    _yee_closed_validate_populations(st, species)

function _yl_storage_arrays(
    st::YeeElectromagneticPIC{T,S,B,P,_YeeEMLayer{T}},
) where {T,S,B,P}
    arrays = invoke(_yl_storage_arrays, Tuple{Any}, st)
    before = st._layer.before
    _yee_check_shape(before.E, st.g, true)
    _yee_check_shape(before.B, st.g, false)
    append!(arrays, before.E)
    append!(arrays, before.B)
    return arrays
end

function _ye_validate_fields(st::YeeElectromagneticPIC, fields::YeeFields)
    _yee_validate_fields(fields, st.g)
    for a in (fields.E[2], fields.E[3])
        _yl_stored_zero(first(a)) && _yl_stored_zero(last(a)) ||
            throw(ArgumentError("electromagnetic PEC requires stored zero tangential E endpoints"))
    end
    all(_yl_stored_zero, fields.B[1]) ||
        throw(ArgumentError("one-dimensional divergence-free PEC requires stored zero Bx"))
    return nothing
end
function _ye_validate_phase_values(
    initialized,
    time,
    step,
    last_dt,
    work,
    modified,
    physical,
    impulse,
    g,
    cfl,
)
    _yl_validate_phase_values(initialized, time, step, last_dt, work, modified)
    physical isa typeof(time) && isfinite(physical) && (step != 0 || iszero(physical)) ||
        throw(ArgumentError("invalid physical energy-change history"))
    step == 0 ||
        last_dt < cfl ||
        throw(ArgumentError("saved fixed dt must remain below Maxwell CFL"))
    _yee_validate_impulse(impulse, g)
    for c = 2:3
        _yl_stored_zero(first(impulse[c])) && _yl_stored_zero(last(impulse[c])) ||
            throw(ArgumentError("electromagnetic current history requires zero PEC endpoints"))
    end
    step == 0 &&
        !all(a -> all(_yl_stored_zero, a), impulse) &&
        throw(ArgumentError("initial electromagnetic impulse must be zero"))
    return nothing
end
_ye_validate_phase(st::YeeElectromagneticPIC) = _ye_validate_phase_values(
    st.initialized[],
    st.time[],
    st.step[],
    st.last_dt[],
    st.last_work[],
    st.last_modified_energy_defect[],
    st.last_physical_energy_change[],
    st.last_impulse,
    st.g,
    maxwell_cfl(st),
)

function init!(st::YeeElectromagneticPIC{T}, particles) where {T}
    species = _yl_species(particles)
    _yl_validate_populations(st, species)
    _ye_validate_fields(st, st.fields)
    stage = _yl_make_stage(species, species, T)
    right = _yl_right_plate(st, species)
    _yl_initialize_fields!(st, species)
    layer = st._layer
    if layer !== nothing
        electric = (st._candidate.E[1], st.fields.E[2], st.fields.E[3])
        energy = _field_energy_rational(electric, st.fields.B, _exact_rational(st.c)^2, st.g.dx)
        ledger = _ye_empty_layer_ledger(energy)
    end
    copyto!(st.fields.E[1], st._candidate.E[1])
    for a in st.last_impulse
        fill!(a, zero(T))
    end
    st._stage[] = stage
    st.right_plate_charge[] = right
    st.time[], st.step[], st.last_dt[] = zero(T), 0, zero(T)
    st.last_work[], st.last_modified_energy_defect[], st.last_physical_energy_change[] =
        zero(T), zero(T), zero(T)
    layer === nothing || (layer.ledger[] = ledger)
    st.initialized[] = true
    return st
end

_ye_physical_energy(st, species, fields) =
    _kinetic_energy_rational(species) +
    _field_energy_rational(fields.E, fields.B, _exact_rational(st.c)^2, st.g.dx)

# Exact dyadic upper enclosure of sqrt(s), with no finite-float bound required.
function _ye_sqrt_upper(s::Rational{BigInt})
    iszero(s) && return s
    n, d = numerator(s), denominator(s)
    k = ndigits(n; base = 2) - ndigits(d; base = 2)
    (k >= 0 ? n < d << k : n << -k < d) && (k -= 1)
    power = cld(k + 1, 2)
    return power >= 0 ? (BigInt(1) << power) // BigInt(1) : BigInt(1) // (BigInt(1) << -power)
end
function _ye_admit_step(st::YeeElectromagneticPIC, species, dt, energy)
    Q = _exact_rational
    tau, delta, L = Q(dt), Q(st.g.dx[1]), Q(st.g.L[1])
    h, a = L / st.g.n[1], Q(st.shape.half_width)
    stiffness =
        sum((Q(ps.q)^2 * Q(w) / Q(ps.m) for ps in species for w in ps.weight); init = zero(tau))
    tau^2 * delta * min(inv(h), inv(a)) / h * stiffness < 4 ||
        throw(ArgumentError("dt violates longitudinal rest-mode bound"))
    tau^2 * (4 * Q(st.c)^2 / delta^2 + stiffness / delta) < 4 ||
        throw(ArgumentError("dt violates combined transverse Maxwell/plasma rest-mode bound"))
    fieldbound = max(one(h), delta / h) * _ye_sqrt_upper(2 * energy / delta)
    for ps in species
        acceleration = abs(Q(ps.q) / Q(ps.m)) * fieldbound
        for p in eachindex(ps.weight)
            x = Q(ps.x[1][p])
            speed = sum(abs(Q(ps.v[c][p])) for c = 1:3)
            tau * speed + tau^2 * acceleration / 2 < min(x, L - x) || throw(
                ArgumentError("dt fails electromagnetic full-speed physical-energy exit tube"),
            )
        end
    end
    return nothing
end
function _ye_gather(fields, x, g, shape)
    h = _exact_rational(g.L[1]) / g.n[1]
    a = _exact_rational(shape.half_width)
    twoa2 = 2a^2
    position = _exact_rational(x)
    # E1, B2 and B3 share the stationary cumulative-derivative weights.
    e1 = b2 = b3 = zero(h)
    edges = _yee_cloud_edge_span(position, position, h, a, g.n[1])
    first_edge = first(edges)
    left = _yee_cloud_P(position - first_edge * h, a, twoa2)
    for e in edges
        right = _yee_cloud_P(position - (e + 1) * h, a, twoa2)
        coefficient = (left - right) / h
        e1 += _exact_rational(fields.E[1][e+1]) * coefficient
        b2 += _exact_rational(fields.B[2][e+1]) * coefficient
        b3 += _exact_rational(fields.B[3][e+1]) * coefficient
        left = right
    end
    # E2 and E3 share the nodal second-difference weights.
    e2 = e3 = zero(h)
    nodes = _yee_cloud_node_span(position, position, h, a, g.n[1])
    first_node = first(nodes)
    previous = _yee_cloud_R(position - (first_node - 1) * h, a, twoa2)
    current = _yee_cloud_R(position - first_node * h, a, twoa2)
    for node in nodes
        following = _yee_cloud_R(position - (node + 1) * h, a, twoa2)
        coefficient = (previous - 2 * current + following) / h
        e2 += _exact_rational(fields.E[2][node+1]) * coefficient
        e3 += _exact_rational(fields.E[3][node+1]) * coefficient
        previous, current = current, following
    end
    dx = _exact_rational(g.dx[1])
    return (dx * e1, e2, e3), (zero(e1), dx * b2, dx * b3)
end

function _ye_validate_layer_ledger(st, ledger, field_energy, time, step, dt::T, work) where {T}
    layer = st._layer
    step == 0 || _yee_layer_config(st.g, dt, layer.cells, layer.peak_rate, layer.profile)
    for side = 1:2
        last, total = ledger.last_face_loss[side], ledger.total_face_loss[side]
        denominator(last) > 0 && denominator(total) > 0 && 0 <= last <= total ||
            throw(ArgumentError("transverse layer face energy must be finite and nonnegative"))
        (layer.cells[1][side] > 0 || iszero(total)) ||
            throw(ArgumentError("disabled transverse layer face cannot receive energy"))
        (step != 1 || last == total) ||
            throw(ArgumentError("first-step transverse face losses must match their totals"))
    end
    budget = (
        initialized = true,
        phase = :ready,
        ledger_step = step,
        initial_energy = ledger.initial_energy,
        last_loss = sum(ledger.last_face_loss),
        total_loss = sum(ledger.total_face_loss),
        last_work = ledger.last_work,
        total_work = ledger.total_work,
        last_defect = ledger.last_defect,
        total_defect = ledger.total_defect,
    )
    _yee_layer_validate_budget(budget, field_energy, time, step, dt, T)
    isequal(_from_exact(T, ledger.last_work), work) ||
        throw(ArgumentError("transverse layer source work does not match electromagnetic history"))
    return nothing
end

function _ye_layer_damping(st, dt)
    layer = st._layer
    cache = layer.damping[]
    cache !== nothing && isequal(cache[1], dt) && return cache[2]
    _yee_layer_config(st.g, dt, layer.cells, layer.peak_rate, layer.profile)
    damping = only(_yee_layer_axis_cache(st.g, dt, layer.cells, layer.peak_rate, layer.profile))
    for factors in damping
        map!(r -> iszero(r) ? one(r) : (1 - r) / (1 + r), factors, factors)
    end
    layer.damping[] = (dt, damping)
    return damping
end

function _ye_layer_damp!(dest, source, st::YeeElectromagneticPIC{T}, factors) where {T}
    Q = _exact_rational
    electric = Q(st.g.dx[1]) / 2
    magnetic = electric * Q(st.c)^2
    z = zero(_YeeLayerQ)
    loss = (z, z)
    for (out, input, factor, metric) in
        ((dest.E, source.E, factors[1], electric), (dest.B, source.B, factors[2], magnetic))
        # Both damping maps preserve the stored longitudinal components.
        if out !== input
            foreach(copyto!, out, input)
        end
        for i in eachindex(factor)
            isone(factor[i]) && continue
            # Lower and upper graded regions have disjoint support.
            side = i <= st._layer.cells[1][1] ? 1 : 2
            for c = 2:3
                old = input[c][i]
                _particle_stored_zero(old) && continue
                a = Q(old)
                value = _from_exact(T, a * factor[i])
                isfinite(value) || throw(ArgumentError("transverse layer damping must round finite"))
                b = Q(value)
                drop = metric * (a - b) * (a + b)
                drop >= 0 || throw(ArgumentError("transverse layer damping amplified a field sample"))
                loss = Base.setindex(loss, loss[side] + drop, side)
                out[c][i] = value
            end
        end
    end
    return loss
end

function _ye_next_layer_ledger(previous, loss, work, oldfield, newfield)
    defect = newfield - oldfield + sum(loss) + work
    return _YeeEMLayerLedger(
        previous.initial_energy,
        loss,
        map(+, previous.total_face_loss, loss),
        work,
        previous.total_work + work,
        defect,
        previous.total_defect + defect,
    )
end

function step!(st::YeeElectromagneticPIC{T}, particles, dt::Real) where {T}
    _yl_require_mode()
    species = _yl_species(particles)
    tau = _require_finite_positive_real("dt", dt, T)
    st.initialized[] || throw(ArgumentError("call init! before electromagnetic stepping"))
    _ye_validate_phase(st)
    st.step[] == 0 ||
        isequal(tau, st.last_dt[]) ||
        throw(ArgumentError("electromagnetic dt is fixed after first success"))
    tau < maxwell_cfl(st) || throw(ArgumentError("dt must be strictly below Maxwell CFL"))
    next_time, next_step = _validated_step_clock(st.time[], st.step[], tau)
    next_time > st.time[] || throw(ArgumentError("electromagnetic time must advance finitely"))
    _yl_validate_populations(st, species)
    _yl_validate_bound(st, species)
    _ye_validate_fields(st, st.fields)
    layer = st._layer
    if layer === nothing
        oldenergy = _ye_physical_energy(st, species, st.fields)
        before = st.fields
    else
        oldfield = _yee_layer_energy(st.fields, st)
        oldenergy = _kinetic_energy_rational(species) + oldfield
        previous = layer.ledger[]
        _ye_validate_layer_ledger(
            st, previous, oldfield, st.time[], st.step[], st.last_dt[], st.last_work[],
        )
        before = layer.before
    end
    _ye_admit_step(st, species, tau, oldenergy)
    if layer !== nothing
        damping = _ye_layer_damping(st, tau)
        first_loss = _ye_layer_damp!(before, st.fields, st, damping)
    end
    oldkinetic = _kinetic_energy_checked(species, T, Val(false))
    stage, g = st._stage[], st.g
    half = _exact_rational(tau) / 2
    factors = [_boris_exact_factor(_validated_boris_factor(ps)) for ps in species]
    for (ps, candidate, factor) in zip(species, stage.candidates, factors),
        p in eachindex(ps.weight)

        x = ps.x[1][p]
        E, B = _ye_gather(before, x, g, st.shape)
        u = _yee_particle_half_kick(ntuple(c -> ps.v[c][p], 3), E, B, factor, half)
        all(isfinite, u) || throw(ArgumentError("electromagnetic first kick does not round finite"))
        y = _particle_coordinate(x, u[1], tau)
        isfinite(y) && 0 < _exact_rational(y) < _exact_rational(g.L[1]) ||
            throw(ArgumentError("electromagnetic drift leaves strict interior"))
        candidate.x[1][p] = y
        for c = 1:3
            candidate.v[c][p] = u[c]
        end
    end
    old, new = [ps.x[1] for ps in species], [ps.x[1] for ps in stage.candidates]
    yee_longitudinal_impulse!(
        st._impulse[1],
        species,
        old,
        new,
        g,
        st._charge_workspace;
        shape = st.shape,
    )
    _yee_transverse_impulse!(st._impulse, species, stage.candidates, g, st.shape, tau)
    _yee_candidate_step!(st._candidate, before, g, tau, st.c, st._impulse)
    _ye_validate_fields(st, st._candidate)
    for (candidate, factor) in zip(stage.candidates, factors), p in eachindex(candidate.weight)
        E, B = _ye_gather(st._candidate, candidate.x[1][p], g, st.shape)
        v = _yee_particle_half_kick(ntuple(c -> candidate.v[c][p], 3), E, B, factor, half)
        all(isfinite, v) || throw(ArgumentError("electromagnetic final kick does not round finite"))
        for c = 1:3
            candidate.v[c][p] = v[c]
        end
    end
    newkinetic = kinetic_energy(stage.candidates)
    if layer === nothing
        work = yee_source_work(before.E, st._candidate.E, st._impulse, g)
        change = _ye_physical_energy(st, stage.candidates, st._candidate) - oldenergy
    else
        # The exact source-work bracket ends at the central map, before the
        # second damping operation changes its electric endpoint.
        exact_work = _yee_source_work_rational(before.E, st._candidate.E, st._impulse, g.dx[1])
        work = _from_exact(T, exact_work)
        last_loss = _ye_layer_damp!(st._candidate, st._candidate, st, damping)
        newfield = _yee_layer_energy(st._candidate, st)
        next_ledger = _ye_next_layer_ledger(
            previous, map(+, first_loss, last_loss), exact_work, oldfield, newfield,
        )
        _ye_validate_layer_ledger(st, next_ledger, newfield, next_time, next_step, tau, work)
        change = _kinetic_energy_rational(stage.candidates) + newfield - oldenergy
    end
    all(isfinite, (oldkinetic, newkinetic, work)) ||
        throw(ArgumentError("electromagnetic work/kinetic diagnostics must round finite"))
    defect = _from_exact(
        T,
        _exact_rational(newkinetic) - _exact_rational(oldkinetic) - _exact_rational(work),
    )
    physical = _from_exact(T, change)
    all(isfinite, (defect, physical)) ||
        throw(ArgumentError("electromagnetic energy histories must round finite"))
    # Every required candidate, diagnostic and clock is complete before publication.
    for (ps, candidate) in zip(species, stage.candidates)
        copyto!(ps.x[1], candidate.x[1])
        foreach(copyto!, ps.v, candidate.v)
    end
    foreach(copyto!, st.fields.E, st._candidate.E)
    foreach(copyto!, st.fields.B, st._candidate.B)
    foreach(copyto!, st.last_impulse, st._impulse)
    st.time[], st.step[], st.last_dt[] = next_time, next_step, tau
    st.last_work[], st.last_modified_energy_defect[], st.last_physical_energy_change[] =
        work, defect, physical
    layer === nothing || (layer.ledger[] = next_ledger)
    return st
end
