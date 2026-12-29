struct _TSLIons{T}
    weight::Vector{T}
    id::Vector{UInt64}
    tag::Vector{UInt32}
    q::T
    m::T
end

struct _TSLMarker
    element::Int
    inverse_radius::_CompositeQ
    velocity::_TSHVector
    electric_basis::NTuple{6,_TSHVector}
end

const _TSLWork = @NamedTuple{
    ion_work::_CompositeQ,
    solve_defect::_CompositeQ,
    magnetic_time_defect::_CompositeQ,
    kinetic_time_defect::_CompositeQ,
}
const _TSLRate{T} = NTuple{5,Vector{T}}

struct _TSLPhase{T}
    motion::Vector{_TSEMotion{T}}
    magnetic::Vector{_CompositeQ}
    charge::Vector{_CompositeQ}
    relative_current::Vector{T}
    electric::Vector{T}
    rates::Vector{_TSLRate{T}}
    induction::Vector{_CompositeQ}
    charge_rate::Vector{_CompositeQ}
    magnetic_energy::_CompositeQ
    kinetic_energy::_CompositeQ
    relative_current_residual::_CompositeQ
    ohm_residual::_CompositeQ
    charge_rate_residual::_CompositeQ
    magnetic_power::_CompositeQ
    ion_power::_CompositeQ
    solve_power_defect::_CompositeQ
end

struct _TSLOpening{T}
    motion::Vector{_TSEMotion{T}}
    magnetic::Vector{_CompositeQ}
end

"""
    ToroidalSolidHybridPIC(mesh, ions; poloidal_flux, toroidal_flux,
                           permeability=1, background_charge_density=0,
                           rtol=sqrt(eps(T)), ampere_atol=0, ohm_atol=0, maxiter=0)

Solve axisymmetric ideal Hall induction coupled to live kinetic ions on the
same solid toroidal meridian. Give ordinary positive-charge ion populations
with chart positions `(R-R0,Z-Z0,toroidal_turn)` and Cartesian seed velocities.
The model owns its particle state and carries each toroidal canonical momentum.
The cold, massless electron law uses the barycentric ion charge plus an
optional immobile positive charge background. Every Hall quadrature point
must have positive charge density at every stage.
"""
mutable struct ToroidalSolidHybridPIC{T,C,S} <: AbstractIntegrator
    const mesh::ToroidalSolidGrid{T}
    const configuration::C
    const ions::Vector{_TSLIons{T}}
    const op::_TSHOperators
    const mass::_TSHMassOperator{T}
    const solver::S
    state::_TSLPhase{T}
    canonical::Vector{Vector{_CompositeQ}}
    _accepted_canonical::Vector{Vector{_CompositeQ}}
    time::T
    step::Int
    last_dt::T
    opening_time::T
    _accepted_clock::Tuple{T,Int,T,T}
    opening::Union{Nothing,_TSLOpening{T}}
    initial_energy::_CompositeQ
    initial_toroidal_flux::_CompositeQ
    prior_work::_TSLWork
    last_work::_TSLWork
    total_work::_TSLWork
    last_continuity::_CompositeQ
    const _busy::Threads.Atomic{Bool}
end

_tsl_zero_work() = _TSLWork(ntuple(_ -> zero(_CompositeQ), 4))
_tsl_add_work(a, b) = _TSLWork(map(+, Tuple(a), Tuple(b)))
_tsl_energy(state) = state.magnetic_energy + state.kinetic_energy
_tsl_work_defect(w) = w.solve_defect + w.magnetic_time_defect + w.kinetic_time_defect

# The triangle of a point and its barycentric coordinates in 128 bits. Rounding two of them down
# keeps the third nonnegative and their sum equal to one.
function _tsl_locate(mesh, point)
    index, (_, second, third) = _tsm_locate_index(mesh, point)
    b, c = map(x -> _round_significant(x, 128; down = true), (second, third))
    return index, (1 - b - c, b, c)
end

function _tsl_flux_value(mesh, magnetic, nodes, shape)
    free = mesh.free
    return sum(i -> (nodes[i] <= free ? magnetic[nodes[i]] * shape[i] : zero(_CompositeQ)), 1:3)
end

function _tsl_initial_motion(mesh::ToroidalSolidGrid{T}, ions, magnetic) where {T}
    Q = _exact_rational
    phase, invariant = _TSEMotion{T}[], Vector{_CompositeQ}[]
    for p in ions
        radial, axial = similar(p.v[1]), copy(p.v[3])
        canonical = Vector{_CompositeQ}(undef, length(radial))
        q, m = Q(p.q), Q(p.m)
        for i in eachindex(radial)
            point, turn = _tsm_chart_point(mesh, ntuple(d -> p.x[d][i], Val(3)))
            index, shape = _tsl_locate(mesh, point)
            ψ = _tsl_flux_value(mesh, magnetic, mesh._elements[index].nodes, shape)
            vx, vy = Q(p.v[1][i]), Q(p.v[2][i])
            sine, cosine = _exact_unit_circle(_tah_trig(turn)...)
            radial[i] = _tah_round(T, cosine * vx + sine * vy, "solid hybrid seed radial velocity")
            vφ = cosine * vy - sine * vx
            canonical[i] = _tsh_short(m * (Q(mesh.R0) + point[1]) * vφ + q * ψ)
        end
        push!(phase, _TSEMotion(map(copy, p.x), radial, axial))
        push!(invariant, canonical)
    end
    return phase, invariant
end

function _tsl_moments(st, magnetic, motion, canonical)
    mesh, op, Q = st.mesh, st.op, _exact_rational
    charge = zeros(_CompositeQ, length(mesh._meridian))
    rate = similar(charge)
    fill!(rate, zero(_CompositeQ))
    load = zeros(_CompositeQ, length(op.electric_mass))
    markers = Vector{Vector{_TSLMarker}}(undef, length(st.ions))
    length(motion) == length(markers) || throw(DimensionMismatch("solid hybrid motion count"))
    kinetic, total_charge = zero(_CompositeQ), zero(_CompositeQ)
    major = Q(mesh.R0)
    for (k, (p, row)) in enumerate(zip(st.ions, motion))
        q, m = Q(p.q), Q(p.m)
        geometry = Vector{_TSLMarker}(undef, length(p.weight))
        for i in eachindex(p.weight)
            point = (Q(row.x[1][i]), Q(row.x[2][i]))
            index, shape = _tsl_locate(mesh, point)
            element, cell = mesh._elements[index], op.elements[index]
            R = major + point[1]
            R > 0 || throw(ArgumentError("solid hybrid marker reaches nonpositive major radius"))
            ψ = _tsl_flux_value(mesh, magnetic, element.nodes, shape)
            toroidal = _tsh_short((canonical[k][i] - q * ψ) / (m * R))
            v = (Q(row.radial[i]), toroidal, Q(row.axial[i]))
            _tah_round(
                eltype(st.mass),
                v[2],
                "solid hybrid toroidal velocity";
                preserve_nonzero = true,
            )
            inv_r = _tsh_short(inv(R))
            basis = _tsh_electric_basis(cell.gradient, cell.orientation, shape, inv_r)
            geometry[i] = _TSLMarker(index, inv_r, v, basis)
            weight = Q(p.weight[i])
            particle_charge = q * weight
            total_charge += particle_charge
            kinetic += m * weight * sum(abs2, v) / 2
            for d = 1:3
                node, gradient = element.nodes[d], cell.gradient[d]
                charge[node] += particle_charge * shape[d]
                rate[node] += particle_charge * (gradient[1] * v[1] + gradient[2] * v[3])
            end
            slots = (cell.nodes..., cell.edges...)
            for (j, dof) in enumerate(slots)
                iszero(dof) && continue
                load[dof] += particle_charge * _tsh_dots(basis[j], v)
            end
        end
        markers[k] = geometry
    end
    sum(charge) == total_charge &&
        iszero(sum(rate)) &&
        map(-, _tsh_current_divergence(st, load)) == view(rate, 1:mesh.free) ||
        throw(ArgumentError("solid hybrid barycentric and Whitney charge rates differ"))
    return (; charge, rate, load, markers, kinetic)
end

function _tsl_rates(st, magnetic, electric, markers, ::Type{T}) where {T}
    rates = _TSLRate{T}[]
    Q = _exact_rational
    gathered_work = zero(_CompositeQ)
    for (ion, population) in zip(st.ions, markers)
        n = length(population)
        result = ntuple(_ -> Vector{T}(undef, n), 5)
        charge = Q(ion.q)
        factor = charge / Q(ion.m)
        for (i, p) in enumerate(population)
            cell = st.op.elements[p.element]
            inv_r = p.inverse_radius
            poloidal = _tsh_poloidal_basis(cell.gradient, inv_r)
            br, _, bz = _tsh_evaluate(poloidal, magnetic, cell.nodes)
            B = (br, magnetic[st.mesh.free+p.element] * cell.toroidal_normalization * inv_r, bz)
            E = _tsh_evaluate(p.electric_basis, electric, (cell.nodes..., cell.edges...))
            v = p.velocity
            gathered_work += charge * Q(ion.weight[i]) * _tsh_dots(E, v)
            lorentz = map(+, E, _tsh_cross(v, B))
            # The cylindrical basis rotates. R*v_phi is recovered from
            # conserved P_phi rather than advanced as a separate velocity.
            derivatives = (
                v[1],
                v[3],
                v[2] * inv_r / st.configuration.turn,
                factor * lorentz[1] + v[2]^2 * inv_r,
                factor * lorentz[3],
            )
            for d = 1:5
                result[d][i] = _tah_round(
                    T,
                    derivatives[d],
                    "solid hybrid characteristic rate";
                    preserve_nonzero = true,
                )
            end
        end
        push!(rates, result)
    end
    return rates, gathered_work
end

function _tsl_stage(st, magnetic, motion, canonical)
    cfg = st.configuration
    T = eltype(st.mass)
    for value in magnetic
        _tah_round(T, value, "solid hybrid magnetic cochain"; preserve_nonzero = true)
    end
    hodge = _tsh_magnetic_hodge(st, magnetic)
    ampere = _tsh_ampere(st, hodge)
    iszero(_tsh_weak_current_divergence(st, ampere)) ||
        throw(ArgumentError("solid hybrid Ampère fails the gradient-nullspace check"))
    moments = _tsl_moments(st, magnetic, motion, canonical)
    load = map(-, ampere, moments.load)
    relative = _tsh_mass_solve(st, load, cfg.ampere_atol, "relative current")
    density = map(moments.charge, st.mesh._volume) do charge, volume
        _tsh_short(cfg.background_charge_density + charge / volume)
    end
    function inverse_charge_density(k, p)
        local_charge = sum(i -> p.barycentric[i] * density[st.mesh._elements[k].nodes[i]], 1:3)
        local_charge > 0 || throw(
            ArgumentError(
                "solid hybrid requires positive charge density at every Hall quadrature point",
            ),
        )
        return _tsh_short(inv(local_charge))
    end
    hall = _tsh_hall_load(st, magnetic, relative.exact, inverse_charge_density)
    iszero(_tsh_pairing(relative.exact, hall)) ||
        throw(ArgumentError("solid hybrid Hall projection does work on the relative current"))
    e = _tsh_mass_solve(st, hall, cfg.ohm_atol, "Ohm")
    induction = _tsh_faraday(st, e.exact)
    iszero(_tsh_flux(st, induction)) ||
        throw(ArgumentError("solid hybrid Faraday rate changes the net toroidal flux"))
    rates, ion_power = _tsl_rates(st, magnetic, e.exact, moments.markers, T)
    ion_power == _tsh_pairing(moments.load, e.exact) ||
        throw(ArgumentError("solid hybrid gathered ion work differs from its Whitney load"))
    magnetic_energy = _tsh_pairing(magnetic, hodge) / 2
    magnetic_power = _tsh_pairing(hodge, induction)
    solve_power = _tsh_pairing(relative.defect, e.exact) - _tsh_pairing(relative.exact, e.defect)
    magnetic_energy >= 0 && magnetic_power + ion_power == solve_power ||
        throw(ArgumentError("solid hybrid particle and magnetic stage work do not close"))
    represented_rate = _tsh_current_divergence(st, relative.action)
    rate_defect =
        maximum(i -> abs(represented_rate[i] - moments.rate[i]), eachindex(represented_rate))
    return _TSLPhase(
        motion,
        magnetic,
        moments.charge,
        relative.values,
        e.values,
        rates,
        induction,
        moments.rate,
        magnetic_energy,
        moments.kinetic,
        relative.residual,
        e.residual,
        rate_defect,
        magnetic_power,
        ion_power,
        solve_power,
    )
end

function ToroidalSolidHybridPIC(
    mesh::ToroidalSolidGrid{T},
    ions::AbstractVector;
    poloidal_flux = nothing,
    toroidal_flux = nothing,
    permeability = 1,
    background_charge_density = 0,
    rtol = sqrt(eps(T)),
    ampere_atol = 0,
    ohm_atol = 0,
    maxiter::Integer = 0,
) where {T}
    _mixed_mode(T)
    Base.require_one_based_indexing(ions)
    !isempty(ions) || throw(ArgumentError("solid hybrid requires ordered ion populations"))
    arrays = Any[]
    for p in ions
        _tah_particle_storage(p, T)
        isfinite(p.q) &&
            p.q > 0 &&
            isfinite(p.m) &&
            p.m > 0 &&
            all(w -> isfinite(w) && w >= 0, p.weight) &&
            all(a -> all(isfinite, a), (p.x..., p.v...)) || throw(
            ArgumentError(
                "solid hybrid requires finite positive ion factors and nonnegative marker weights",
            ),
        )
        append!(arrays, _tah_particle_arrays(p))
    end
    _tah_independent(arrays)
    owned = deepcopy(mesh)
    op, Q = _tsh_operators(owned), _exact_rational
    n = length(op.electric_mass)
    psi = _tsh_seed(T, poloidal_flux, length(owned._meridian), "poloidal flux")
    all(iszero, view(psi, owned.free+1:length(psi))) ||
        throw(ArgumentError("solid hybrid poloidal flux must vanish at the conducting wall"))
    flux = _tsh_seed(T, toroidal_flux, length(op.elements), "toroidal flux")
    b = vcat(psi[1:owned.free], flux)
    relative = Q(_tah_initial_scalar("solid hybrid relative tolerance", rtol, T))
    charge_absolute =
        Q(_tah_initial_scalar("solid hybrid relative-current absolute tolerance", ampere_atol, T))
    ohm_absolute = Q(_tah_initial_scalar("solid hybrid Ohm absolute tolerance", ohm_atol, T))
    background =
        Q(_tah_initial_scalar("solid hybrid immobile charge density", background_charge_density, T))
    0 <= relative < 1 &&
        min(charge_absolute, ohm_absolute) >= 0 &&
        (relative > 0 || min(charge_absolute, ohm_absolute) > 0) &&
        background >= 0 || throw(
        ArgumentError(
            "solid hybrid requires nonnegative background and positive mass-solve tolerances",
        ),
    )
    limit =
        iszero(maxiter) ? Base.checked_mul(2, n) :
        _require_positive_intlike("solid hybrid mass-solve iterations", maxiter)
    populations =
        _TSLIons{T}[_TSLIons(copy(p.weight), copy(p.id), copy(p.tag), p.q, p.m) for p in ions]
    cfg = (
        geometry = deepcopy(_tse_geometry_record(owned)),
        populations = [
            deepcopy((weight = p.weight, id = p.id, tag = p.tag, q = p.q, m = p.m)) for
            p in populations
        ],
        permeability = Q(
            _tah_initial_scalar("solid hybrid permeability", permeability, T; positive = true),
        ),
        background_charge_density = background,
        turn = Q(T(2pi)),
        rtol = relative,
        ampere_atol = charge_absolute,
        ohm_atol = ohm_absolute,
        maxiter = limit,
        boundary = :stationary_pec_contained_ion_paths_v1,
        operator = :axisymmetric_whitney_cold_electron_live_ion_rk4_v2,
    )
    mass = _TSHMassOperator{T}(op.electric_mass, op.mass_scale)
    solver = _ConjugateGradients(T, n)
    motion, canonical = _tsl_initial_motion(owned, ions, b)
    context = (; mesh = owned, op, configuration = cfg, mass, solver, ions = populations)
    state = _tsl_stage(context, b, motion, canonical)
    work = _tsl_zero_work()
    return ToroidalSolidHybridPIC(
        owned,
        cfg,
        populations,
        op,
        mass,
        solver,
        state,
        canonical,
        deepcopy(canonical),
        zero(T),
        0,
        zero(T),
        zero(T),
        (zero(T), 0, zero(T), zero(T)),
        nothing,
        _tsl_energy(state),
        sum(flux),
        work,
        work,
        work,
        zero(_CompositeQ),
        Threads.Atomic{Bool}(false),
    )
end

ToroidalSolidHybridPIC(mesh::ToroidalSolidGrid, ions::ParticleSet; kwargs...) =
    ToroidalSolidHybridPIC(mesh, [ions]; kwargs...)

function _tsl_operation(f, st::ToroidalSolidHybridPIC{T}) where {T}
    Threads.atomic_cas!(st._busy, false, true) == false ||
        throw(ArgumentError("solid hybrid already has an active operation"))
    try
        _mixed_mode(T)
        isequal(_tse_geometry_record(st.mesh), st.configuration.geometry) ||
            throw(ArgumentError("solid hybrid mesh geometry changed after assembly"))
        # Snapshots read the live ion columns, while checkpoints carry the fixed inventory.
        inventory = st.configuration.populations
        length(st.ions) == length(inventory) ||
            throw(ArgumentError("solid hybrid ion population count changed"))
        for (p, seed) in zip(st.ions, inventory)
            isequal((; p.weight, p.id, p.tag, p.q, p.m), seed) ||
                throw(ArgumentError("solid hybrid ion inventory changed after assembly"))
        end
        return f()
    finally
        Threads.atomic_xchg!(st._busy, false)
    end
end

function _tsl_motion_affine(old::Vector{_TSEMotion{T}}, increments, combine) where {T}
    Q = _exact_rational
    output = _TSEMotion{T}[]
    for (k, row) in enumerate(old)
        values = (row.x..., row.radial, row.axial)
        result = ntuple(5) do d
            row_values = similar(values[d])
            for (i, value) in enumerate(values[d])
                numerical = Q(value) + combine(map(stage -> Q(stage[k][d][i]), increments)...)
                row_values[i] =
                    d == 3 ? _periodic_represented_lift(numerical, one(T)).wrapped :
                    _tah_round(T, numerical, "solid hybrid RK4 particle coordinate or velocity")
            end
            row_values
        end
        push!(output, _TSEMotion((result[1], result[2], result[3]), result[4], result[5]))
    end
    return output
end

function _tsl_certify_paths(st, old, next, h)
    Q = _exact_rational
    for (start, finish) in zip(old.motion, next.motion), i in eachindex(start.radial)
        a = (
            Q(start.x[1][i]) + h * Q(start.radial[i]) / 3,
            Q(start.x[2][i]) + h * Q(start.axial[i]) / 3,
        )
        b = (
            Q(finish.x[1][i]) - h * Q(finish.radial[i]) / 3,
            Q(finish.x[2][i]) - h * Q(finish.axial[i]) / 3,
        )
        _tsm_locate_index(st.mesh, a)
        _tsm_locate_index(st.mesh, b)
    end
    return nothing
end

function _tsl_rk4(st, opening, canonical, h)
    B, motion = opening.magnetic, opening.motion
    function stage(source, fraction)
        field = map((x, k) -> x + h * k / fraction, B, source.induction)
        particles = _tsl_motion_affine(motion, (source.rates,), k -> h * k / fraction)
        return _tsl_stage(st, field, particles, canonical)
    end
    half_a = stage(opening, 2)
    half_b = stage(half_a, 2)
    full = stage(half_b, 1)
    integrate(a, b, c, d) = h * (a + 2b + 2c + d) / 6
    blend(key) = integrate(
        getproperty(opening, key),
        getproperty(half_a, key),
        getproperty(half_b, key),
        getproperty(full, key),
    )
    magnetic = map(
        (x, a, b, c, d) -> x + integrate(a, b, c, d),
        B,
        opening.induction,
        half_a.induction,
        half_b.induction,
        full.induction,
    )
    final_motion = _tsl_motion_affine(
        motion,
        (opening.rates, half_a.rates, half_b.rates, full.rates),
        integrate,
    )
    state = _tsl_stage(st, magnetic, final_motion, canonical)
    _tsl_certify_paths(st, opening, state, h)
    magnetic_power = blend(:magnetic_power)
    ion_work = blend(:ion_power)
    work = _TSLWork((
        ion_work,
        blend(:solve_power_defect),
        state.magnetic_energy - opening.magnetic_energy - magnetic_power,
        state.kinetic_energy - opening.kinetic_energy - ion_work,
    ))
    integrated_charge = map(
        integrate,
        opening.charge_rate,
        half_a.charge_rate,
        half_b.charge_rate,
        full.charge_rate,
    )
    continuity = maximum(
        i -> abs(state.charge[i] - opening.charge[i] - integrated_charge[i]),
        eachindex(state.charge),
    )
    _tsh_flux(st, B) == _tsh_flux(st, magnetic) &&
        sum(state.charge) == sum(opening.charge) &&
        _tsl_energy(state) - _tsl_energy(opening) == _tsl_work_defect(work) || throw(
        ArgumentError("solid hybrid candidate violates the physical inventory or energy ledger"),
    )
    return state, work, continuity
end

# This invariant is carried unchanged, even when a changed momentum would
# reconstruct the same rounded velocity. A successful restore can replace it.
function _tsl_require_canonical(st)
    st.canonical == st._accepted_canonical ||
        throw(ArgumentError("solid hybrid canonical momentum differs from the accepted phase"))
    return nothing
end

# Each interval transfers ion_work between fields and particles.
# Its kinetic time defect is the remaining kinetic energy change.
function _tsl_kinetic_history(state, initial, work)
    0 <= state.kinetic_energy - work.ion_work - work.kinetic_time_defect <= initial ||
        throw(ArgumentError("solid hybrid work implies negative initial energy in a reservoir"))
    return nothing
end

function _tsl_boundary(st)
    _tsl_require_canonical(st)
    isequal((st.time, st.step, st.last_dt, st.opening_time), st._accepted_clock) ||
        throw(ArgumentError("solid toroidal clock changed since publication"))
    state = st.state
    _tsh_flux(st, state.magnetic) == st.initial_toroidal_flux &&
        _tsl_energy(state) - st.initial_energy == _tsl_work_defect(st.total_work) ||
        throw(ArgumentError("solid hybrid flux or energy differs from the accepted history"))
    all(w -> all(isfinite, w), (st.prior_work, st.last_work, st.total_work)) &&
        _tsl_add_work(st.prior_work, st.last_work) == st.total_work &&
        (st.step > 1 || st.prior_work == _tsl_zero_work()) &&
        (st.step > 0 || st.last_work == _tsl_zero_work()) ||
        throw(ArgumentError("solid hybrid signed work ledger differs from the accepted history"))
    _tsl_kinetic_history(state, st.initial_energy, st.total_work)
    return nothing
end

function init!(st::ToroidalSolidHybridPIC{T}) where {T}
    return _tsl_operation(st) do
        _tsl_require_canonical(st)
        state = _tsl_stage(st, copy(st.state.magnetic), deepcopy(st.state.motion), st.canonical)
        flux, work = _tsh_flux(st, state.magnetic), _tsl_zero_work()
        st.state = state
        st.time, st.step, st.last_dt, st.opening_time = zero(T), 0, zero(T), zero(T)
        st._accepted_clock = (zero(T), 0, zero(T), zero(T))
        st.opening = nothing
        st.initial_energy, st.initial_toroidal_flux = _tsl_energy(state), flux
        st.prior_work, st.last_work, st.total_work, st.last_continuity =
            work, work, work, zero(_CompositeQ)
        st
    end
end

function step!(st::ToroidalSolidHybridPIC{T}, dt::Real) where {T}
    return _tsl_operation(st) do
        _tsl_boundary(st)
        dt >= 0 || throw(ArgumentError("solid hybrid timestep must be nonnegative"))
        h = _tah_initial_scalar("solid hybrid timestep", dt, T)
        iszero(h) && return st
        time, step = _validated_step_clock(st.time, st.step, h)
        old = st.state
        state, last, continuity = _tsl_rk4(st, old, st.canonical, _exact_rational(h))
        prior = st.total_work
        total = _tsl_add_work(prior, last)
        _tsl_energy(state) - st.initial_energy == _tsl_work_defect(total) ||
            throw(ArgumentError("solid hybrid cumulative energy does not close"))
        opening = _TSLOpening(old.motion, old.magnetic)
        st.opening, st.opening_time = opening, st.time
        st.state, st.time, st.step, st.last_dt = state, time, step, h
        st._accepted_clock = (time, step, h, st.opening_time)
        st.prior_work, st.last_work, st.total_work, st.last_continuity =
            prior, last, total, continuity
        st
    end
end

function _tsl_cartesian(st::ToroidalSolidHybridPIC{T}) where {T}
    Q = _exact_rational
    populations = ParticleSet{3,T}[]
    for (k, (p, row)) in enumerate(zip(st.ions, st.state.motion))
        velocity = ntuple(_ -> Vector{T}(undef, length(p.weight)), 3)
        for i in eachindex(p.weight)
            point = (Q(row.x[1][i]), Q(row.x[2][i]))
            index, shape = _tsl_locate(st.mesh, point)
            nodes = st.mesh._elements[index].nodes
            ψ = _tsl_flux_value(st.mesh, st.state.magnetic, nodes, shape)
            ell = (st.canonical[k][i] - Q(p.q) * ψ) / Q(p.m)
            v = _tsm_cartesian_velocity(st.mesh, row, ell, i)
            for d = 1:3
                velocity[d][i] = v[d]
            end
        end
        push!(
            populations,
            ParticleSet{3,T}(
                map(copy, row.x),
                velocity,
                copy(p.weight),
                copy(p.id),
                copy(p.tag),
                p.q,
                p.m,
            ),
        )
    end
    return populations
end

"""Detached solid hybrid ion views, magnetic cochains, charge and electric fields."""
function toroidal_solid_hybrid_snapshot(st::ToroidalSolidHybridPIC)
    return _tsl_operation(st) do
        _tsl_boundary(st)
        s, n = st.state, st.mesh.free
        return (
            ions = _tsl_cartesian(st),
            canonical_momentum = deepcopy(st.canonical),
            poloidal_flux = vcat(s.magnetic[1:n], zeros(_CompositeQ, st.mesh.poloidal_cells)),
            toroidal_flux = s.magnetic[n+1:end],
            ion_charge = copy(s.charge),
            electric = copy(s.electric),
            relative_current = copy(s.relative_current),
            edges = copy(st.op.edges),
        )
    end
end

function toroidal_solid_diagnostics(st::ToroidalSolidHybridPIC)
    return _tsl_operation(st) do
        _tsl_boundary(st)
        s = st.state
        return (
            time = st.time,
            step = st.step,
            last_dt = st.last_dt,
            magnetic_energy = s.magnetic_energy,
            ion_kinetic_energy = s.kinetic_energy,
            total_ion_charge = sum(s.charge),
            canonical_toroidal_momentum = sum(
                (
                    sum(
                        i -> _exact_rational(p.weight[i]) * canonical[i],
                        eachindex(p.weight);
                        init = zero(_CompositeQ),
                    ) for (p, canonical) in zip(st.ions, st.canonical)
                );
                init = zero(_CompositeQ),
            ),
            toroidal_flux = st.initial_toroidal_flux,
            relative_current_residual = s.relative_current_residual,
            ohm_residual = s.ohm_residual,
            weak_charge_rate_residual = s.charge_rate_residual,
            last_charge_continuity_defect = st.last_continuity,
            last_work = st.last_work,
            cumulative_work = st.total_work,
        )
    end
end
