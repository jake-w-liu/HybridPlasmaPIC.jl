# Kinetic positive ions for the synchronized finite-mass electron Yee map.
const _YeeFluidIonWork = @NamedTuple{
    kinetic_change::_YeeColdElectronQ,
    lorentz_work::_YeeColdElectronQ,
    kick_storage::_YeeColdElectronQ,
    ion_current_work::_YeeColdElectronQ,
    electron_current_work::_YeeColdElectronQ,
    source_roundoff_work::_YeeColdElectronQ,
}

struct _YeeFluidIonHistory
    initial_kinetic::_YeeColdElectronQ
    last::_YeeFluidIonWork
    cumulative::_YeeFluidIonWork
end

struct _YeeFluidIons{T,S,B}
    shape::S
    binding::B
    species::Vector{_ElectrostaticHostParticle{1,T}}
    candidate::Vector{_ElectrostaticHostParticle{1,T}}
    before::Vector{_YeeColdElectronQ}
    after::Vector{_YeeColdElectronQ}
    impulse::NTuple{3,Vector{_YeeColdElectronQ}}
    history::Base.RefValue{Union{Nothing,_YeeFluidIonHistory}}
end

function _yee_fluid_ions(g::YeeGrid{1,T}, species, shape) where {T}
    if species === nothing
        shape === nothing || throw(ArgumentError("ion_shape requires mobile_ions"))
        return nothing
    end
    species isa AbstractVector && !isempty(species) ||
        throw(ArgumentError("mobile_ions requires an ordered nonempty vector of ion populations"))
    Base.require_one_based_indexing(species)
    shape isa YeeTriangularCloud ||
        throw(ArgumentError("mobile ions require an explicit YeeTriangularCloud ion_shape"))
    _pyee_geometry(g, shape)
    _validate_yee_fluid_ions(species, g)
    live = _yee_fluid_ion_copy(species, T)
    candidate = _yee_fluid_ion_copy(live, T)
    exact() = zeros(_YeeColdElectronQ, only(g.n))
    return _YeeFluidIons(
        shape,
        _yee_fluid_ion_binding(live),
        live,
        candidate,
        exact(),
        exact(),
        ntuple(_ -> exact(), 3),
        Ref{Union{Nothing,_YeeFluidIonHistory}}(nothing),
    )
end

function _validate_yee_fluid_ions(species, g::YeeGrid{1,T}) where {T}
    for ps in species
        ps isa _ElectrostaticHostParticle{1,T} || throw(
            ArgumentError("mobile ions require grid-precision ordinary Vector particle storage"),
        )
        _check_particle_storage_axes(ps)
        _validated_charge_mass(ps)
        _stored_positive(ps.q) || throw(ArgumentError("mobile ion charge must be positive"))
        _require_finite_particle_velocities(ps, "mobile Yee ions")
        all(x -> isfinite(x) && 0 <= x < only(g.L), ps.x[1]) ||
            throw(ArgumentError("mobile ion positions must lie in the half-open periodic box"))
        all(w -> isfinite(w) && _stored_nonnegative(w), ps.weight) ||
            throw(ArgumentError("mobile ion weights must be finite and nonnegative"))
    end
    return nothing
end

function _yee_fluid_ion_copy(species, ::Type{T}) where {T}
    return _pic_prepare_species_stages!(_ElectrostaticHostParticle{1,T}[], species)
end

_yee_fluid_ion_arrays(ps) = (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
_yee_fluid_ion_binding(species) =
    Tuple((q = ps.q, m = ps.m, count = nparticles(ps)) for ps in species)

_yee_fluid_ion_storage(::Nothing, arrays) = nothing
function _yee_fluid_ion_storage(ions::_YeeFluidIons, arrays)
    _yee_fluid_ion_binding(ions.species) ==
    ions.binding ==
    _yee_fluid_ion_binding(ions.candidate) ||
        throw(ArgumentError("mobile ion population counts, charges and masses are fixed"))
    grids = (ions.before, ions.after, ions.impulse...)
    n = length(first(arrays))
    all(a -> length(a) == n, grids) || throw(DimensionMismatch("mobile ion grid storage differs"))
    populations = (ions.species..., ions.candidate...)
    foreach(_check_particle_storage_axes, populations)
    leaves = Tuple(a for ps in populations for a in _yee_fluid_ion_arrays(ps))
    _yee_check_independent_arrays((arrays..., grids..., leaves...))
    return nothing
end

_yee_fluid_ion_charge!(::Nothing, g) = nothing
function _yee_fluid_ion_charge!(ions::_YeeFluidIons, g)
    _validate_yee_fluid_ions(ions.species, g)
    return _pyee_charge!(ions.before, ions.species, g, ions.shape)
end

_yee_fluid_ion_total(::Nothing) = zero(_YeeColdElectronQ)
_yee_fluid_ion_total(charge) = sum(charge; init = zero(_YeeColdElectronQ))
_yee_fluid_ion_frequency(::Nothing, dx) = zero(_YeeColdElectronQ)
function _yee_fluid_ion_frequency(species, dx)
    Q = _exact_rational
    total = sum(species; init = zero(_YeeColdElectronQ)) do ps
        Q(ps.q)^2 * sum(Q, ps.weight; init = zero(_YeeColdElectronQ)) / Q(ps.m)
    end
    return total / dx
end

_yee_fluid_initial_ion_history(::Nothing) = nothing
function _yee_fluid_initial_ion_history(ions::_YeeFluidIons)
    work = _YeeFluidIonWork(ntuple(_ -> zero(_YeeColdElectronQ), 6))
    return _YeeFluidIonHistory(_kinetic_energy_rational(ions.species), work, work)
end

function _yee_fluid_live_ion_energy(ions::_YeeFluidIons)
    history = ions.history[]
    history isa _YeeFluidIonHistory || throw(ArgumentError("initialize the mobile ion state first"))
    energy = _kinetic_energy_rational(ions.species)
    energy == history.initial_kinetic + history.cumulative.kinetic_change ||
        throw(ArgumentError("mobile ion kinetic energy differs from its accepted history"))
    return energy
end

function _yee_fluid_ion_force(fields, position, g, width, dx)
    Q = _exact_rational
    e1 = b2 = b3 = zero(_YeeColdElectronQ)
    _pyee_each_basis(position, position, g, width, Val(false)) do i, a
        weight = dx * a
        e1 += weight * Q(fields.E[1][i])
        b2 += weight * Q(fields.B[2][i])
        b3 += weight * Q(fields.B[3][i])
    end
    b1 = e2 = e3 = zero(_YeeColdElectronQ)
    _pyee_each_basis(position, position, g, width, Val(true)) do i, a
        e2 += a * Q(fields.E[2][i])
        e3 += a * Q(fields.E[3][i])
        b1 += a * Q(fields.B[1][i])
    end
    return (e1, e2, e3), (b1, b2, b3)
end

function _yee_fluid_ion_kick!(
    dest,
    ps,
    p,
    fields,
    g,
    width,
    dx,
    factor,
    dt,
    charge,
    ::Type{T},
) where {T}
    Q = _exact_rational
    x = Q(ps.x[1][p])
    v = ntuple(c -> Q(ps.v[c][p]), 3)
    e, b = _yee_fluid_ion_force(fields, x, g, width, dx)
    result = first(_boris_kick_parts(v..., e..., b..., factor, dt))
    for c = 1:3
        dest.v[c][p] =
            result[c] == v[c] ? ps.v[c][p] : _cold_represent(T, result[c], "mobile ion velocity")
    end
    # The Cayley magnetic rotation does zero work on its centered velocity.
    return charge * dt * sum(c -> e[c] * (v[c] + result[c]), 1:3) / 2
end

function _yee_fluid_ion_drift!(ions::_YeeFluidIons{T}, fields, g, h, dx) where {T}
    Q = _exact_rational
    width = Q(ions.shape.half_width)
    for a in ions.impulse
        fill!(a, zero(_YeeColdElectronQ))
    end
    work = zero(_YeeColdElectronQ)
    for (ps, candidate) in zip(ions.species, ions.candidate)
        factor = _boris_exact_factor(_validated_boris_factor(ps))
        for p in eachindex(ps.weight)
            charge = Q(ps.q) * Q(ps.weight[p])
            work += _cold_sample(
                _yee_fluid_ion_kick!(
                    candidate,
                    ps,
                    p,
                    fields,
                    g,
                    width,
                    dx,
                    factor,
                    h / 2,
                    charge,
                    T,
                ),
            )
            x = Q(ps.x[1][p])
            path = _periodic_represented_lift(x + h * Q(candidate.v[1][p]), only(g.L))
            candidate.x[1][p] = path.wrapped
            iszero(charge) && continue
            displacement = path.lifted - x
            if !iszero(displacement)
                _pyee_each_basis(x, path.lifted, g, width, Val(false)) do i, a
                    ions.impulse[1][i] += charge * displacement * a
                end
            end
            transverse = ntuple(c -> charge * h * Q(candidate.v[c+1][p]) / dx, 2)
            all(iszero, transverse) && continue
            _pyee_each_basis(x, path.lifted, g, width, Val(true)) do i, a
                ions.impulse[2][i] += transverse[1] * a
                ions.impulse[3][i] += transverse[2] * a
            end
        end
    end
    _pyee_charge!(ions.after, ions.candidate, g, ions.shape)
    ix = ions.impulse[1]
    for i in eachindex(ix)
        ions.after[i] - ions.before[i] + ix[i] - ix[_cold_previous(i, length(ix))] == 0 ||
            error("mobile ion Yee path failed exact nodal charge continuity")
    end
    return work
end

@inline function _yee_fluid_electron_impulse(s, c, i, q, h, mass)
    c == 1 && return q * s.flux[i]
    return q * h * (_exact_rational(s.half[c][i]) + _exact_rational(s.advected[c][i])) / (2mass)
end

function _yee_fluid_sum_impulses!(model::YeeColdElectronFluid{T}, ions, h, mass, q) where {T}
    stage = model._stage
    for c = 1:3, i in eachindex(stage.impulse[c])
        electron = _yee_fluid_electron_impulse(stage, c, i, q, h, mass)
        stage.impulse[c][i] =
            _cold_represent(T, electron + ions.impulse[c][i], "combined current impulse")
    end
    return nothing
end

function _yee_fluid_ion_finish!(
    model::YeeColdElectronFluid{T},
    ions,
    old_energy,
    first_work,
    total_source,
    h,
    dx,
    mass,
    q,
) where {T}
    g, stage = model.g, model._stage
    Q = _exact_rational
    width = Q(ions.shape.half_width)
    work = first_work
    for ps in ions.candidate
        factor = _boris_exact_factor(_validated_boris_factor(ps))
        for p in eachindex(ps.weight)
            charge = Q(ps.q) * Q(ps.weight[p])
            work += _cold_sample(
                _yee_fluid_ion_kick!(
                    ps,
                    ps,
                    p,
                    stage.fields,
                    g,
                    width,
                    dx,
                    factor,
                    h / 2,
                    charge,
                    T,
                ),
            )
        end
    end
    delta = _kinetic_energy_rational(ions.candidate) - old_energy
    ion_current = electron_current = zero(_YeeColdElectronQ)
    for c = 1:3, i in eachindex(stage.impulse[c])
        mean = (Q(model.fields.E[c][i]) + Q(stage.fields.E[c][i])) / 2
        ion_current += mean * ions.impulse[c][i]
        electron_current += mean * _yee_fluid_electron_impulse(stage, c, i, q, h, mass)
    end
    ion_current *= dx
    electron_current *= dx
    last = _YeeFluidIonWork((
        delta,
        work,
        delta - work,
        ion_current,
        electron_current,
        total_source - ion_current - electron_current,
    ))
    old = ions.history[]
    cumulative = _YeeFluidIonWork(map(+, Tuple(old.cumulative), Tuple(last)))
    return _YeeFluidIonHistory(old.initial_kinetic, last, cumulative)
end

_yee_fluid_publish_ions!(::Nothing, ::Nothing, particles) = nothing
function _yee_fluid_publish_ions!(ions::_YeeFluidIons, history::_YeeFluidIonHistory, particles)
    if particles !== nothing
        for (dest, source) in zip(ions.species, particles)
            foreach(copyto!, _yee_fluid_ion_arrays(dest), _yee_fluid_ion_arrays(source))
        end
        if particles !== ions.candidate
            for (dest, source) in zip(ions.candidate, particles)
                foreach(copyto!, _yee_fluid_ion_arrays(dest), _yee_fluid_ion_arrays(source))
            end
        end
    end
    ions.history[] = history
    return nothing
end

"""
    yee_fluid_ions(model::YeeColdElectronFluid)

Copy the current mobile kinetic ion populations, including all provenance.
"""
function yee_fluid_ions(model::YeeColdElectronFluid{T}) where {T}
    _cold_acquire(model)
    try
        ions = model._ions
        ions === nothing &&
            throw(ArgumentError("this electron fluid has no mobile ion populations"))
        return _yee_fluid_ion_copy(ions.species, T)
    finally
        _cold_release(model)
    end
end

function _yee_fluid_ion_diagnostics(base, ions)
    history = ions.history[]
    kinetic = _yee_fluid_live_ion_energy(ions)
    function combined(work, ion)
        return merge(
            work,
            (
                force_source_residual = work.force_source_residual + ion.lorentz_work,
                physical_total_change = work.physical_total_change + ion.kinetic_change,
            ),
        )
    end
    return merge(
        base,
        (
            ion_kinetic_energy = kinetic,
            ion_last = deepcopy(history.last),
            ion_cumulative = deepcopy(history.cumulative),
            last = combined(base.last, history.last),
            cumulative = combined(base.cumulative, history.cumulative),
        ),
    )
end
