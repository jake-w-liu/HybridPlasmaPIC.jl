# A synchronous, three-dimensional ideal Hall model on the solid ToroidalGrid.
# The edge potential carries the exact topology of all magnetic increments.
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
    time::T
    step::Int
    last_dt::T
    opening_time::T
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

function _tg_rhs(g::ToroidalGrid{T}, metrics, config, s) where {T}
    _tg_validate_state(g, config, s)
    shapes = [_tg_shape(g, x) for x in s.x]
    density, ion_current = _tg_moments(g, metrics, config, shapes, s.v)
    flux = _tg_flux(g, metrics, config, s.potential)
    magnetic = _tg_magnetic(g, metrics, flux)
    current = _tg_ampere(g, metrics, flux, config.permeability)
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
        e = _tg_gather(g, electric, shapes[p])
        b = _tg_gather(g, magnetic, shapes[p])
        acceleration[p] = (config.q / config.m) .* (e .+ _tg_cross(s.v[p], b))
        all(isfinite, acceleration[p]) ||
            throw(ArgumentError("toroidal ion acceleration is outside its range"))
    end
    potential = _tg_integrals(g, electric)
    for a in potential
        a .*= -1
    end
    _tg_validate_edges(g, potential)
    rate = (; potential, x = s.v, v = acceleration)
    return (; rate, flux, density, ion_current, magnetic, electric, current)
end

function _tg_budget(g::ToroidalGrid{T}, metrics, config, s, fields) where {T}
    fr, ft, fp = fields.flux
    hr, ht, hp = metrics.hodge
    n, m, l = gridsize(g)
    energy = charge = max_divergence = power = zero(T)
    for k = 1:l, j = 1:m, i = 1:n
        kp, jp = _tg_next(k, l), _tg_next(j, m)
        volume = metrics.volume[i, j]
        charge += fields.density[i, j, k] * volume
        power += _tg_dot(fields.ion_current[i, j, k], fields.electric[i, j, k]) * volume
        # Radial face 1 has no area. Each other face occurs once.
        energy +=
            (fr[i+1, j, k]^2 * hr[i+1, j] + ft[i, j, k]^2 * ht[i, j] + fp[i, j, k]^2 * hp[i, j]) /
            config.permeability / 2
        net =
            (fr[i+1, j, k] - fr[i, j, k]) +
            (ft[i, jp, k] - ft[i, j, k]) +
            (fp[i, j, kp] - fp[i, j, k])
        max_divergence = max(max_divergence, abs(net / volume))
    end
    kinetic = zero(T)
    for p in eachindex(s.v)
        kinetic += config.m * config.weight[p] * _tg_dot(s.v[p], s.v[p]) / 2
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

function _tg_endpoint(g, metrics, config, s)
    fields = _tg_rhs(g, metrics, config, s)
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
        zero(T),
        0,
        zero(T),
        zero(T),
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

@inline _tg_advance(y, h, k) = y .+ h .* k
@inline _tg_advance(y, h, a, b, c, d) = y .+ h .* ((a .+ d .+ 2 .* (b .+ c)) ./ 6)

function _tg_stage(s, h, rates...)
    potential = ntuple(3) do d
        map((v, ks...) -> _tg_advance(v, h, ks...), s.potential[d], map(k -> k.potential[d], rates)...)
    end
    x = map((v, ks...) -> _tg_advance(v, h, ks...), s.x, map(k -> k.x, rates)...)
    v = map((u, ks...) -> _tg_advance(u, h, ks...), s.v, map(k -> k.v, rates)...)
    return (; potential, x, v)
end

function _tg_rk4(g, metrics, config, old, h)
    rhs(s) = _tg_rhs(g, metrics, config, s).rate
    a = rhs(old)
    b = rhs(_tg_stage(old, h / 2, a))
    c = rhs(_tg_stage(old, h / 2, b))
    d = rhs(_tg_stage(old, h, c))
    # Distance from the magnetic axis is 1-Lipschitz in Cartesian space.
    # Require a ball containing all RK position increments to fit inside.
    for p in eachindex(old.x)
        speed = maximum(k -> hypot(k.x[p]...), (a, b, c, d))
        _tg_radius(g, old.x[p]) + h * speed < length(g.r) * g.dr ||
            throw(ArgumentError("toroidal ion flight cannot exclude a wall contact"))
    end
    result = _tg_stage(old, h, a, b, c, d)
    _tg_endpoint(g, metrics, config, result)
    return result
end

function _tg_publish!(st, state, opening, opening_time, time, step, dt)
    accepted = deepcopy(state)
    st.state, st._accepted, st.opening = state, accepted, opening
    st.opening_time, st.time, st.step, st.last_dt = opening_time, time, step, dt
    return st
end

function step!(st::ToroidalHybridPIC{T}, dt::Real) where {T}
    return _tg_operation(st) do metrics
        h = _tah_initial_scalar("toroidal hybrid dt", dt, T)
        iszero(h) && return st
        h > 0 || throw(ArgumentError("toroidal hybrid requires nonnegative dt"))
        _require_resolved_dt("toroidal hybrid", h)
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
