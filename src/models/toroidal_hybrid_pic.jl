# A synchronous, three-dimensional ideal Hall model on the solid ToroidalGrid.
# The edge potential carries the exact topology of all magnetic increments.
const _TG_SCHEMA = 4
const _TGState{T} =
    @NamedTuple{potential::_TGTriplet{T}, x::Vector{_TGVector{T}}, v::Vector{_TGVector{T}}}

"""
    ToroidalHybridPIC(grid, ions; toroidal_field=0, potential=nothing,
                      permeability=1, background_charge_density=0)

Kinetic ions and cold, massless electrons on a solid `ToroidalGrid`. Supply one
ordinary `ParticleSet{3,T}` with positive charge and mass. Positions and velocities
are Cartesian in the frame of `to_cartesian`. The solver takes its own copy.
`toroidal_field` is the value of the vacuum field Bφ = B₀ R₀/R on the magnetic
axis. The perturbation is the curl of oriented edge integrals of vector potential
with zero tangential trace at the conductor. All stages require positive total
charge density, including the optional fixed positive background.

`step!(model, dt)` uses explicit RK4 and rejects unresolved or wall-reaching
flights. Choose dt to resolve Hall waves and ion motion. See
`docs/TOROIDAL_GRID_HYBRID.md` for staggering, limits and diagnostics.
"""
mutable struct ToroidalHybridPIC{T,C} <: AbstractIntegrator
    const mesh::ToroidalGrid{T}
    const configuration::C
    const _fixed::C
    state::_TGState{T}
    _accepted::_TGState{T}
    opening::Union{Nothing,_TGState{T}}
    _opening_schema::Int
    time::T
    step::Int
    last_dt::T
    opening_time::T
    _accepted_clock::Tuple{T,Int,T,T}
    const _busy::Threads.Atomic{Bool}
end

function _tg_validate_state(g::ToroidalGrid{T}, config, s) where {T}
    s isa _TGState{T} &&
        length(s.x) == length(s.v) == length(config.weight) &&
        all(v -> all(isfinite, v), s.x) &&
        all(v -> all(isfinite, v), s.v) ||
        throw(ArgumentError("invalid toroidal ion phase or precision"))
    _tg_validate_edges(g, s.potential)
    _particle_arrays_overlap((s.x, s.v, s.potential...)) &&
        throw(ArgumentError("toroidal ion and field roles must be independent"))
    return nothing
end

function _tg_flux(g, metrics, config, potential)
    flux = _tg_curl(g, potential)
    # This harmonic cochain carries the toroidal vacuum field. Its dual
    # integral Hφ Φφ is constant, hence curlᵀ H Φ vanishes to roundoff.
    circulation = config.toroidal_field * g.R0 * g.dφ
    for k in eachindex(g.φ), j in eachindex(g.θ), i in eachindex(g.r)
        seed = circulation / metrics.hodge[3][i, j]
        isfinite(seed) && (iszero(config.toroidal_field) || !iszero(seed)) ||
            throw(ArgumentError("toroidal vacuum flux is outside its range"))
        flux[3][i, j, k] += seed
    end
    return flux
end

function _tg_rhs(
    g::ToroidalGrid{T},
    metrics,
    config,
    s,
    legacy = false,
    weights = _tg_weights(g),
) where {T}
    _tg_validate_state(g, config, s)
    shapes = [_tg_shape(g, x, weights) for x in s.x]
    density, ion_current = _tg_moments(g, metrics, config, shapes, s.v, weights)
    flux = _tg_flux(g, metrics, config, s.potential)
    magnetic = _tg_magnetic(g, metrics, flux)
    current = _tg_ampere(g, metrics, flux, config.permeability, legacy)
    electric = similar(magnetic)
    for cell in eachindex(density)
        rho = density[cell] + config.background_charge_density
        relative = (current[cell] .- ion_current[cell]) ./ rho
        electric[cell] = _tg_cross(relative, magnetic[cell])
        all(isfinite, magnetic[cell]) && all(isfinite, electric[cell]) ||
            throw(ArgumentError("toroidal magnetic or electric field is outside its range"))
    end
    acceleration = similar(s.v)
    for p in eachindex(shapes)
        e = _tg_gather(g, electric, shapes[p], weights)
        b = _tg_gather(g, magnetic, shapes[p], weights)
        acceleration[p] = (config.q / config.m) .* (e .+ _tg_cross(s.v[p], b))
        all(isfinite, acceleration[p]) ||
            throw(ArgumentError("toroidal ion acceleration is outside its range"))
    end
    potential = _tg_integrals(g, electric, legacy)
    for a in potential
        a .*= -1
    end
    _tg_validate_edges(g, potential)
    rate = (; potential, x = s.v, v = acceleration)
    return (; rate, flux, density, ion_current, magnetic, electric, current)
end

# Keep factors until their common scale (mass or inverse permeability)
# can be applied. A rounded square can vanish even when the energy is normal.
@noinline function _tg_exact_grid_integrals(metrics, config, fields)
    T = eltype(fields.density)
    magnetic, power = _ExactTripleSum(), _ExactTripleSum()
    charge = _ExactProductSum()
    for I in CartesianIndices(fields.density)
        i, j, k = Tuple(I)
        volume = metrics.volume[i, j]
        _add_product!(charge, fields.density[I], volume)
        for d = 1:3
            face = d == 1 ? i + 1 : i
            f = fields.flux[d][face, j, k]
            _add_product!(magnetic, f, f, metrics.hodge[d][face, j])
            _add_product!(power, fields.ion_current[I][d], fields.electric[I][d], volume)
        end
    end
    return (
        _from_exact(T, _exact_rational(magnetic) / (2 * _exact_rational(config.permeability))),
        _from_exact(T, _exact_rational(charge)),
        _from_exact(T, _exact_rational(power)),
    )
end

@noinline function _tg_exact_kinetic(config, s)
    kinetic = _ExactTripleSum()
    for p in eachindex(s.v), v in s.v[p]
        _add_product!(kinetic, v, v, config.weight[p])
    end
    return _from_exact(typeof(config.m), _exact_rational(kinetic) * _exact_rational(config.m) / 2)
end

@inline function _tg_square_weight(x, weight)
    square = x^2
    term = square * weight
    normal = _kinetic_normal_product(x, x, square) & _kinetic_normal_product(square, weight, term)
    return term, normal
end

@inline function _tg_dot_range(a, b)
    d = a .* b
    normal =
        _kinetic_normal_product(a[1], b[1], d[1]) &
        _kinetic_normal_product(a[2], b[2], d[2]) &
        _kinetic_normal_product(a[3], b[3], d[3])
    return d[1] + d[2] + d[3], normal
end

function _tg_budget(g::ToroidalGrid{T}, metrics, config, s, fields) where {T}
    fr, ft, fp = fields.flux
    hr, ht, hp = metrics.hodge
    n, m, l = gridsize(g)
    energy = charge = max_divergence = power = zero(T)
    normal = true
    for k = 1:l, j = 1:m, i = 1:n
        kp, jp = _tg_next(k, l), _tg_next(j, m)
        volume = metrics.volume[i, j]
        density = fields.density[i, j, k]
        work, ok = _tg_dot_range(fields.ion_current[i, j, k], fields.electric[i, j, k])
        dq, dp = density * volume, work * volume
        charge += dq
        power += dp
        normal &=
            ok &
            _kinetic_normal_product(density, volume, dq) &
            _kinetic_normal_product(work, volume, dp)
        # Radial face 1 has no area. Each other face occurs once.
        r, rok = _tg_square_weight(fr[i+1, j, k], hr[i+1, j])
        t, tok = _tg_square_weight(ft[i, j, k], ht[i, j])
        p, pok = _tg_square_weight(fp[i, j, k], hp[i, j])
        total = r + t + p
        value = total / config.permeability / 2
        energy += value
        normal &= rok & tok & pok & (iszero(total) | (value >= 2floatmin(T)))
        net =
            (fr[i+1, j, k] - fr[i, j, k]) +
            (ft[i, jp, k] - ft[i, j, k]) +
            (fp[i, j, kp] - fp[i, j, k])
        max_divergence = max(max_divergence, abs(net / volume))
    end
    if !normal || !all(isfinite, (energy, charge, power))
        energy, charge, power = _tg_exact_grid_integrals(metrics, config, fields)
    end
    kinetic = zero(T)
    normal = true
    for p in eachindex(s.v)
        mass = config.m * config.weight[p]
        speed2, ok = _tg_dot_range(s.v[p], s.v[p])
        value = mass * speed2 / 2
        kinetic += value
        normal &=
            ok &
            _kinetic_normal_product(config.m, config.weight[p], mass) &
            _kinetic_normal_product(mass, speed2, value)
    end
    if !normal || !isfinite(kinetic)
        kinetic = _tg_exact_kinetic(config, s)
    end
    result = (
        magnetic_energy = energy,
        ion_kinetic_energy = kinetic,
        total_ion_charge = charge,
        ion_power = power,
        max_divergence = max_divergence,
        toroidal_flux = sum(view(fp, :, :, 1)),
    )
    all(isfinite, result) || throw(ArgumentError("toroidal diagnostic is outside its range"))
    return result
end

function _tg_endpoint(g, metrics, config, s, legacy = false, weights = _tg_weights(g))
    fields = _tg_rhs(g, metrics, config, s, legacy, weights)
    return _tg_budget(g, metrics, config, s, fields)
end

function ToroidalHybridPIC(
    grid::ToroidalGrid{T},
    ions::ParticleSet;
    toroidal_field = 0,
    potential = nothing,
    permeability = 1,
    background_charge_density = 0,
) where {T}
    metrics = toroidal_metrics(grid)
    ions isa _ElectrostaticHostParticle{3,T} ||
        throw(ArgumentError("toroidal ions require ordinary 3D grid-precision host storage"))
    count = _check_particle_storage_axes(ions)
    q, m = ions.q, ions.m
    isfinite(q) &&
        q > 0 &&
        isfinite(m) &&
        m > 0 &&
        isfinite(q / m) &&
        q / m > 0 &&
        all(
            w -> iszero(w) || (isfinite(q * w) && q * w > 0 && isfinite(m * w) && m * w > 0),
            ions.weight,
        ) || throw(ArgumentError("invalid toroidal ion charge, mass or weight"))
    mu = _tah_initial_scalar("toroidal permeability", permeability, T; positive = true)
    seed = _tah_initial_scalar("toroidal vacuum amplitude", toroidal_field, T)
    background = _tah_initial_scalar("toroidal background", background_charge_density, T)
    background >= 0 || throw(ArgumentError("toroidal background must be nonnegative"))
    config = (
        grid = (grid.R0, grid.dr, gridsize(grid)),
        permeability = mu,
        background_charge_density = background,
        toroidal_field = seed,
        q = q,
        m = m,
        weight = copy(ions.weight),
        id = copy(ions.id),
        tag = copy(ions.tag),
    )
    edges = isnothing(potential) ? _tg_edges(grid) : potential
    _tg_validate_edges(grid, edges)
    state = (
        potential = map(copy, edges),
        x = [ntuple(d -> ions.x[d][p], 3) for p = 1:count],
        v = [ntuple(d -> ions.v[d][p], 3) for p = 1:count],
    )
    _tg_endpoint(grid, metrics, config, state)
    return ToroidalHybridPIC{T,typeof(config)}(
        deepcopy(grid),
        config,
        deepcopy(config),
        state,
        deepcopy(state),
        nothing,
        _TG_SCHEMA,
        zero(T),
        0,
        zero(T),
        zero(T),
        (zero(T), 0, zero(T), zero(T)),
        Threads.Atomic{Bool}(false),
    )
end

function _tg_operation(f, st::ToroidalHybridPIC{T}) where {T}
    Threads.atomic_cas!(st._busy, false, true) == false ||
        throw(ArgumentError("toroidal hybrid already has an active operation"))
    try
        g = st.mesh
        isequal((g.R0, g.dr, gridsize(g)), st._fixed.grid) &&
            isequal(st.configuration, st._fixed) &&
            isequal(st.state, st._accepted) ||
            throw(ArgumentError("toroidal mesh, population or accepted phase changed"))
        _tg_check_clock(st, T)
        isequal((st.time, st.step, st.last_dt, st.opening_time), st._accepted_clock) ||
            throw(ArgumentError("toroidal hybrid clock changed since publication"))
        return f(toroidal_metrics(g))
    finally
        Threads.atomic_xchg!(st._busy, false)
    end
end

function _tg_check_clock(s, ::Type{T}) where {T}
    s.time isa T &&
        s.opening_time isa T &&
        s.last_dt isa T &&
        s.step isa Int &&
        _resolved_step_clock_interval(s.time, s.step, s.last_dt) &&
        isfinite(s.time) &&
        isfinite(s.opening_time) || throw(ArgumentError("invalid toroidal hybrid clock"))
    _require_resolved_dt("toroidal hybrid", s.last_dt)
    if iszero(s.step)
        isnothing(s.opening) &&
            isequal(s.opening_time, zero(T)) &&
            isequal(s.time, zero(T)) &&
            isequal(s.last_dt, zero(T)) ||
            throw(ArgumentError("unadvanced toroidal hybrid has a history"))
    else
        s.opening isa _TGState{T} &&
            s.opening_time + s.last_dt == s.time &&
            s.opening_time < s.time &&
            (
                s.step == 1 ? isequal(s.opening_time, zero(T)) :
                s.opening_time >= _resolved_clock_lower_bound(T, s.step - 1)
            ) || throw(ArgumentError("toroidal hybrid opening differs from the accepted clock"))
    end
    return nothing
end

# Keep the represented order for all existing trajectories. A nonfinite
# intermediate can still have a finite scaled value, e.g. six equal speeds
# in a contained free flight. Recover each affected component independently.
@inline function _tg_advance_component(y, h, k)
    value = y + h * k
    isfinite(value) && return value
    return _rk4_affine_exact(_RK4Affine(h, 1), y, (k,), (1,))
end

@inline function _tg_advance_component(y, h, a, b, c, d)
    value = y + h * ((a + d + 2 * (b + c)) / 6)
    isfinite(value) && return value
    return _rk4_affine_exact(_RK4Affine(h, 6), y, (a, b, c, d), (1, 2, 2, 1))
end

@inline _tg_advance(y, h, k) = _tg_advance_component.(y, h, k)
@inline _tg_advance(y, h, a, b, c, d) = _tg_advance_component.(y, h, a, b, c, d)

function _tg_stage(s, h, rates...)
    potential = ntuple(3) do d
        map((v, ks...) -> _tg_advance(v, h, ks...), s.potential[d], map(k -> k.potential[d], rates)...)
    end
    x = map((v, ks...) -> _tg_advance(v, h, ks...), s.x, map(k -> k.x, rates)...)
    v = map((u, ks...) -> _tg_advance(u, h, ks...), s.v, map(k -> k.v, rates)...)
    return (; potential, x, v)
end

function _tg_rk4(g, metrics, config, old, h, schema = _TG_SCHEMA)
    legacy = schema == 1
    weights = schema < 3 ? nothing : _tg_weights(g, schema == 3)
    rhs(s) = _tg_rhs(g, metrics, config, s, legacy, weights).rate
    a = rhs(old)
    b = rhs(_tg_stage(old, h / 2, a))
    c = rhs(_tg_stage(old, h / 2, b))
    d = rhs(_tg_stage(old, h, c))
    # Distance from the magnetic axis is 1-Lipschitz in Cartesian space.
    # Require a ball containing all RK position increments to fit inside.
    for p in eachindex(old.x)
        _tg_inside(g, old.x[p], h, (a.x[p], b.x[p], c.x[p], d.x[p])) ||
            throw(ArgumentError("toroidal ion flight cannot exclude a wall contact"))
    end
    result = _tg_stage(old, h, a, b, c, d)
    _tg_endpoint(g, metrics, config, result, legacy, weights)
    return result
end

function _tg_publish!(st, state, opening, opening_time, time, step, dt, schema = _TG_SCHEMA)
    accepted = deepcopy(state)
    st.state, st._accepted, st.opening = state, accepted, opening
    st._opening_schema = schema
    st.opening_time, st.time, st.step, st.last_dt = opening_time, time, step, dt
    st._accepted_clock = (time, step, dt, opening_time)
    return st
end

function step!(st::ToroidalHybridPIC{T}, dt::Real) where {T}
    return _tg_operation(st) do metrics
        h = _tah_initial_scalar("toroidal hybrid dt", dt, T)
        iszero(h) && return st
        h > 0 || throw(ArgumentError("toroidal hybrid requires nonnegative dt"))
        _require_resolved_dt("toroidal hybrid", h, dt)
        time, step = _validated_step_clock(st.time, st.step, h)
        state = _tg_rk4(st.mesh, metrics, st.configuration, st.state, h)
        _tg_publish!(st, state, st.state, st.time, time, step, h)
    end
end

"""Volume-weighted particle and magnetic energy, charge, power, flux and divergence."""
function toroidal_hybrid_diagnostics(st::ToroidalHybridPIC)
    return _tg_operation(st) do metrics
        report = _tg_endpoint(st.mesh, metrics, st.configuration, st.state)
        (; st.time, st.step, st.last_dt, report...)
    end
end

"""Detached Cartesian ions and cell fields, with oriented potential and magnetic flux."""
function toroidal_hybrid_snapshot(st::ToroidalHybridPIC{T}) where {T}
    return _tg_operation(st) do metrics
        s, config = st.state, st.configuration
        fields = _tg_rhs(st.mesh, metrics, config, s)
        ions = ParticleSet{3,T}(
            ntuple(d -> [x[d] for x in s.x], 3),
            ntuple(d -> [v[d] for v in s.v], 3),
            copy(config.weight),
            copy(config.id),
            copy(config.tag),
            config.q,
            config.m,
        )
        (;
            ions,
            potential = map(copy, s.potential),
            fields.flux,
            fields.density,
            fields.ion_current,
            fields.magnetic,
            fields.electric,
            fields.current,
        )
    end
end
