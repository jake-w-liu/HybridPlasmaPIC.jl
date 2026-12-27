include("../coupling/material_yee_current.jl")

const _MYVector = NTuple{3,_CompositeQ}
const _MYEvent{D} = NamedTuple{
    (
        :step,
        :elapsed,
        :population,
        :id,
        :tag,
        :kind,
        :point,
        :sides,
        :incoming,
        :outgoing,
        :charge,
        :momentum,
        :energy,
    ),
    Tuple{
        Int,
        _CompositeQ,
        Int,
        UInt64,
        UInt32,
        Symbol,
        NTuple{D,_CompositeQ},
        NTuple{D,Int8},
        _MYVector,
        _MYVector,
        _CompositeQ,
        _MYVector,
        _CompositeQ,
    },
}
const _MYBirth{D,T} = NamedTuple{
    (:step, :population, :axis, :side, :position, :velocity, :weight, :id, :tag),
    Tuple{Int,Int,Int,Int8,NTuple{D,T},NTuple{3,T},T,UInt64,UInt32},
}
const _MYTransfer = @NamedTuple{charge::_CompositeQ, momentum::_MYVector, energy::_CompositeQ}

struct _MYFrame{D,T}
    fields::YeeFields{D,T}
    species::Vector{_ElectrostaticHostParticle{D,T}}
    charge::Array{_CompositeQ,D}
    surface::Array{_CompositeQ,D}
    totals::NTuple{D,NTuple{2,_MYTransfer}}
    issued::Int
    time::T
    step::Int
end

const _MYWork = @NamedTuple{
    field_change::_CompositeQ,
    kinetic_change::_CompositeQ,
    current_work::_CompositeQ,
    material_gain::_CompositeQ,
    field_defect::_CompositeQ,
    particle_defect::_CompositeQ,
}

struct _MYReceipt{D,T}
    opening::_MYFrame{D,T}
    steps::Int
    dt::T
    events::Vector{_MYEvent{D}}
    current::NTuple{3,Array{_CompositeQ,D}}
    work::_MYWork
end

include("material_yee_collisions.jl")

"""
    MaterialYeePIC(grid, species; dt, c=1, fields=nothing, fixed_charge=nothing,
        wall_laws=nothing, wall_seed=nothing, births=(), relativistic=false,
        max_segments=4096, max_contacts=4096, collisions=nothing)

Synchronized D2/3 Cartesian PIC with three physical velocity components and
conducting walls. Per-face material laws act on exact ballistic contacts.
Finite, ordered birth rows enter at the opening of their numbered fine step.
Optional `collisions=(coulomb_log=..., u_floor=..., seed=..., [angle_law=...])` scatters
surviving nonrelativistic populations at each synchronized fine endpoint.
Each call to `step!(model; substeps=1)` publishes all fine steps atomically.
"""
mutable struct MaterialYeePIC{D,T,C} <: AbstractIntegrator
    const configuration::C
    frame::_MYFrame{D,T}
    receipt::Union{Nothing,_MYReceipt{D,T},_MYCollisionReceipt{D,T}}
    const busy::Threads.Atomic{Bool}
end

maxwell_cfl(model::MaterialYeePIC) = model.configuration.cfl

function _my_operation(f, model)
    Threads.atomic_cas!(model.busy, false, true) == false ||
        throw(ArgumentError("material Yee operation already in progress"))
    try
        _mixed_mode(eltype(model.configuration.g.L))
        return f()
    finally
        Threads.atomic_xchg!(model.busy, false)
    end
end

function _my_laws(g::YeeGrid{D}, laws, seed, relativistic) where {D}
    raw = laws === nothing ? ntuple(_ -> (:specular, :specular), D) : laws
    raw isa NTuple{D,Tuple{Any,Any}} ||
        throw(ArgumentError("one lower/upper material pair is required per axis"))
    periodic = ntuple(d -> d > D, 3)
    # Separate terminal laws from the returning laws. A blocked collector
    # reverses the blocked normal and never triggers a thermal draw.
    collectors = map(raw) do pair
        map(pair) do face
            face === :capture && return :capture
            if face isa NamedTuple && get(face, :law, nothing) === :sheath_capture
                !relativistic &&
                    length(face) == 2 &&
                    haskey(face, :wall_potential) &&
                    face.wall_potential isa _AycScalar &&
                    isfinite(face.wall_potential) || throw(
                    ArgumentError(
                        "sheath collection needs nonrelativistic motion and a finite potential",
                    ),
                )
                return _exact_rational(face.wall_potential)
            end
            nothing
        end
    end
    returning = ntuple(3) do d
        d > D && return (nothing, nothing)
        ntuple(i -> collectors[d][i] === nothing ? raw[d][i] : :specular, 2)
    end
    profile, key = _aep_mixed_wall_configuration(returning, seed, :mixed, periodic)
    if relativistic
        for d = 1:D, face in profile[d]
            face === :specular && continue
            face isa _AdaptiveYeeRestitutionFace && continue
            face isa _AdaptiveYeeThermalFace && allequal(face.temperature) && continue
            throw(
                ArgumentError(
                    "relativistic material walls require specular, capture, normal restitution or isotropic thermal data",
                ),
            )
        end
    end
    return (; wall_laws = profile, collectors, wall_seed = key, wall_velocity = nothing, periodic)
end

function _my_velocity(v, c, relativistic)
    all(isfinite, v) && (!relativistic || _subluminal_velocity_exact(v, c)) ||
        throw(ArgumentError("material Yee velocity is outside the kinematic domain"))
    return v
end

function _my_population(g::YeeGrid{D,T}, species, c, relativistic, storage = ()) where {D,T}
    species isa AbstractVector &&
        !isempty(species) &&
        all(ps -> ps isa _ElectrostaticHostParticle{D,T}, species) ||
        throw(ArgumentError("material Yee needs ordered host populations matching the grid"))
    Base.require_one_based_indexing(species)
    arrays = Any[storage...]
    for ps in species
        all(a -> length(a) == length(ps.weight), (ps.x..., ps.v..., ps.id, ps.tag)) &&
            isfinite(ps.q) &&
            isfinite(ps.m) &&
            ps.m > 0 &&
            allunique(ps.id) &&
            all(w -> isfinite(w) && w >= 0, ps.weight) ||
            throw(ArgumentError("material Yee population layout, factors, weight or IDs differ"))
        append!(arrays, (ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
        for i in eachindex(ps.weight)
            all(d -> 0 <= ps.x[d][i] <= g.L[d], 1:D) ||
                throw(ArgumentError("material Yee position outside the box"))
            _my_velocity(map(a -> a[i], ps.v), c, relativistic)
        end
    end
    # A birth grows even an empty population. Two empty components backed
    # by the very same vector would both grow on each push.
    _particle_arrays_overlap(arrays) &&
        throw(ArgumentError("material Yee particle and field arrays must not alias"))
    return nothing
end

function _my_births(g::YeeGrid{D,T}, species, rows, c, relativistic) where {D,T}
    rows isa Union{Tuple,AbstractVector} ||
        throw(ArgumentError("material Yee births must be an ordered collection"))
    result = _MYBirth{D,T}[]
    seen = [Set(ps.id) for ps in species]
    for b in rows
        b isa NamedTuple &&
            length(b) == 9 &&
            all(k -> haskey(b, k), fieldnames(_MYBirth{D,T})) &&
            b.step isa Int &&
            b.step > 0 &&
            (isempty(result) || last(result).step <= b.step) &&
            b.population isa Int &&
            1 <= b.population <= length(species) &&
            b.axis isa Int &&
            1 <= b.axis <= D &&
            b.side isa Integer &&
            b.side in (-1, 1) &&
            b.position isa NTuple{D,T} &&
            b.velocity isa NTuple{3,T} &&
            b.weight isa T &&
            isfinite(b.weight) &&
            b.weight > 0 &&
            b.id isa UInt64 &&
            b.tag isa UInt32 || throw(ArgumentError("invalid material Yee birth row or step order"))
        _my_velocity(b.velocity, c, relativistic)
        x = b.position
        wall = b.side < 0 ? zero(T) : g.L[b.axis]
        x[b.axis] == wall &&
            b.side * b.velocity[b.axis] < 0 &&
            all(d -> d == b.axis || 0 < x[d] < g.L[d], 1:D) ||
            throw(ArgumentError("an emitted particle must point inward on a single face"))
        b.id in seen[b.population] &&
            throw(ArgumentError("material Yee birth ID already issued in this population"))
        push!(seen[b.population], b.id)
        push!(
            result,
            _MYBirth{D,T}((
                b.step,
                b.population,
                b.axis,
                Int8(b.side),
                x,
                b.velocity,
                b.weight,
                b.id,
                b.tag,
            )),
        )
    end
    return result
end

function MaterialYeePIC(
    g::YeeGrid{D,T},
    species::AbstractVector;
    dt::Real,
    c::Real = 1,
    fields = nothing,
    fixed_charge = nothing,
    wall_laws = nothing,
    wall_seed = nothing,
    births = (),
    relativistic::Bool = false,
    max_segments::Integer = 4096,
    max_contacts::Integer = 4096,
    collisions = nothing,
) where {D,T}
    _mixed_mode(T)
    Q = _exact_rational
    D in (2, 3) && !any(g.periodic) && all(d -> g.n[d] * Q(g.dx[d]) == Q(g.L[d]), 1:D) || throw(
        ArgumentError("material Yee requires an exactly tiled two- or three-dimensional PEC box"),
    )
    0 < max_segments <= typemax(Int) && 0 <= max_contacts <= typemax(Int) ||
        throw(ArgumentError("invalid material Yee path or contact budget"))
    speed = _require_finite_positive_real("material Yee light speed", c, T)
    h = _require_finite_positive_real("material Yee interval", dt, T)
    cfl = _yee_cfl(g, speed)
    h < cfl || throw(ArgumentError("material Yee requires a strictly sub-CFL interval"))
    _my_population(g, species, speed, relativistic)
    ps = deepcopy(_ElectrostaticHostParticle{D,T}[p for p in species])
    stock = _my_births(g, ps, births, speed, relativistic)
    walls = _my_laws(g, wall_laws, wall_seed, relativistic)
    fixed = _my_charge_grid(g)
    if fixed_charge !== nothing
        fixed_charge isa Array{T,D} &&
            size(fixed_charge) == size(fixed) &&
            all(isfinite, fixed_charge) ||
            throw(ArgumentError("material Yee fixed charge must be a finite extensive nodal array"))
        map!(Q, fixed, fixed_charge)
    end
    dx = map(Q, g.dx)
    initial = [
        (q = p.q, m = p.m, id = copy(p.id), tag = copy(p.tag), weight = copy(p.weight)) for p in ps
    ]
    base = (;
        g,
        dx,
        lengths = map(Q, g.L),
        volume = prod(dx),
        c = speed,
        dt = h,
        cfl,
        fixed,
        initial,
        births = stock,
        relativistic,
        max_segments = Int(max_segments),
        max_contacts = Int(max_contacts),
        walls...,
        policy = relativistic ? :pec_whitney_boris_contacts_v4 : :pec_whitney_boris_contacts_v3,
    )
    cfg = _my_collision_config(base, collisions)
    charge = _my_charge(cfg, ps)
    surface = _my_charge_grid(g)
    fields === nothing ||
        fields isa YeeFields{D,T} ||
        throw(ArgumentError("material Yee fields differ from the grid type"))
    seed = fields === nothing ? _my_seed!(g, cfg, YeeFields(g), charge) : deepcopy(fields)
    _yee_validate_fields(seed, g)
    _yee_validate_pec(seed, g)
    _yee_check_independent_arrays((seed.E..., seed.B...))
    gauss = _my_gauss(cfg, seed, charge, surface)
    tolerance = 32 * Q(eps(T))
    gauss.residual <= tolerance * gauss.scale ||
        throw(ArgumentError("material Yee initial bulk Gauss law differs from the nodal charge"))
    bscale = sum(d -> Q(maximum(abs, seed.B[d])) / dx[d], 1:D)
    _my_magnetic_error(cfg, seed) <= tolerance * bscale ||
        throw(ArgumentError("material Yee initial magnetic divergence exceeds roundoff"))
    z = zero(_CompositeQ)
    balance = (charge = z, momentum = (z, z, z), energy = z)
    totals = ntuple(_ -> (balance, balance), D)
    frame = _MYFrame(seed, ps, charge, surface, totals, 0, zero(T), 0)
    return MaterialYeePIC{D,T,typeof(cfg)}(cfg, frame, nothing, Threads.Atomic{Bool}(false))
end

MaterialYeePIC(g::YeeGrid, ps::ParticleSet; kwargs...) = MaterialYeePIC(g, [ps]; kwargs...)

# The charge per mass of a species and half of a step.
function _my_kick_factors(cfg, ps)
    Q = _exact_rational
    factor = _PreparedRational(Q(ps.q) / Q(ps.m))
    return (; factor, half = _PreparedRational(Q(cfg.dt) / 2))
end

# Half of a kick by the fields at the stored place `x`.
function _my_kick(cfg, factors, fields, x, v)
    (; factor, half) = factors
    iszero(factor.exact) && return v
    if !cfg.relativistic && _boris_accuracy_mode()
        e, b = _my_point_fields(_BoundedNumber(), cfg.g, fields, x)
        kicked = _boris_certified_kick(v, e, b, factor.bounded, half.bounded)
        kicked === nothing || return kicked
    end
    e, b = _my_point_fields(_ExactNumber(), cfg.g, fields, x)
    if cfg.relativistic
        return _ye_relativistic_kick_fields(v, e, b, factor.exact, half.exact, cfg.c)
    end
    return _my_velocity(_yee_particle_half_kick(v, e, b, factor.exact, half.exact), cfg.c, false)
end

function _my_kinetics(cfg, ps, weight, v)
    Q = _exact_rational
    mass = Q(ps.m) * Q(weight)
    speed2 = sum(abs2, v)
    if !cfg.relativistic
        return map(u -> mass * u, v), mass * speed2 / 2
    end
    c2 = Q(cfg.c)^2
    speed2 < c2 || throw(ArgumentError("material Yee requires subluminal motion"))
    (iszero(mass) || iszero(speed2)) && return (zero(mass), zero(mass), zero(mass)), zero(mass)
    gamma2 = c2 / (c2 - speed2)
    gamma = _scaled_positive_rational_root(Float64, gamma2, RoundNearest)
    energy = if cfg.policy === :pec_whitney_boris_contacts_v4
        # K = m |v|² γ [γ/(1+γ)]. Both factors increase with speed.
        # The bracket is in [1/2, 1), so round it on a fixed binary grid.
        # Keep guard bits until the final 128-bit contact reduction. Its
        # input is dyadic, hence the rounding is monotone as well.
        g = _rational_sqrt(gamma2, 160)
        unit = BigInt(1) << 160
        ratio = round(BigInt, unit * g / (1 + g)) // unit
        mass * speed2 * g * ratio
    else
        # Replay old receipts with their original mixed precisions.
        mass * speed2 * gamma2 / (gamma + 1)
    end
    return map(u -> mass * gamma * u, v), _my_short(energy)
end

function _my_kinetic(cfg, species)
    total = zero(_CompositeQ)
    for ps in species, i in eachindex(ps.weight)
        v = map(a -> _exact_rational(a[i]), ps.v)
        total += last(_my_kinetics(cfg, ps, ps.weight[i], v))
    end
    return total
end

include("material_yee_contacts.jl")

function _my_drift!(cfg, step, species, fields, current, surface, events)
    for (s, ps) in enumerate(species)
        removed, factors = Int[], _my_kick_factors(cfg, ps)
        for i in eachindex(ps.weight)
            _my_flight!(cfg, step, s, ps, i, factors, fields, current, surface, events) ||
                push!(removed, i)
        end
        if !isempty(removed)
            for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
                deleteat!(a, removed)
            end
        end
    end
    return nothing
end

function _my_finish!(cfg, species, fields)
    for ps in species
        factors = _my_kick_factors(cfg, ps)
        for i in eachindex(ps.weight)
            v = _my_kick(cfg, factors, fields, map(a -> a[i], ps.x), map(a -> a[i], ps.v))
            foreach((a, u) -> a[i] = u, ps.v, v)
        end
    end
    return nothing
end

function _my_update_fields(cfg, before, current, charge, surface)
    _my_continuity(cfg, current, before.charge, charge, before.surface, surface)
    fields = YeeFields(cfg.g)
    impulse = _my_ampere(cfg.g, cfg, current)
    _yee_candidate_step!(fields, before.fields, cfg.g, cfg.dt, cfg.c, impulse)
    _yee_validate_fields(fields, cfg.g)
    _yee_validate_pec(fields, cfg.g)
    return fields, _my_current_work(current, before.fields, fields)
end

function _my_work(cfg, opening, frame, work, events, transfers)
    field = _my_field_energy(cfg, frame.fields) - _my_field_energy(cfg, opening.fields)
    kinetic = _my_kinetic(cfg, frame.species) - _my_kinetic(cfg, opening.species)
    return _my_work_balance(field, kinetic, work, events, transfers)
end

function _my_work_balance(field, kinetic, work, events, transfers)
    gain = sum(event -> event.energy, events; init = zero(_CompositeQ))
    scattering = transfers === nothing ? zero(gain) : sum(t -> t.energy, transfers)
    return _MYWork((field, kinetic, work, gain, field + work, kinetic - work + gain - scattering))
end

_my_current(fields) = map(a -> fill(zero(_CompositeQ), size(a)), fields.E)

function _my_advance(cfg, opening::_MYFrame{D,T}, steps) where {D,T}
    z = zero(_CompositeQ)
    work = z
    events = _MYEvent{D}[]
    integrated = _my_current(opening.fields)
    current = steps == 1 ? integrated : _my_current(opening.fields)
    before = opening
    workspace = _my_collision_workspace(cfg, opening.species)
    for _ = 1:steps
        time, step = _validated_step_clock(before.time, before.step, cfg.dt)
        ps = deepcopy(before.species)
        surface = copy(before.surface)
        first = length(events) + 1
        issued = _my_inject!(cfg, ps, events, surface, step, before.issued)
        _my_drift!(cfg, step, ps, before.fields, current, surface, events)
        charge = _my_charge(cfg, ps)
        fields, exchange = _my_update_fields(cfg, before, current, charge, surface)
        _my_finish!(cfg, ps, fields)
        _my_collide!(cfg, ps, step, workspace)
        work += exchange
        totals = _my_totals(before.totals, @view events[first:end])
        before = _MYFrame(fields, ps, charge, surface, totals, issued, time, step)
        if steps > 1
            for c = 1:3
                integrated[c] .+= current[c]
                fill!(current[c], z)
            end
        end
    end
    transfers = _my_transfers(workspace)
    ledger = _my_work(cfg, opening, before, work, events, transfers)
    return before, _my_receipt(opening, steps, cfg.dt, events, integrated, ledger, transfers)
end

function step!(model::MaterialYeePIC; substeps::Integer = 1)
    return _my_operation(model) do
        1 <= substeps <= typemax(Int) - model.frame.step ||
            throw(ArgumentError("material Yee needs a positive number of representable steps"))
        frame, receipt = _my_advance(model.configuration, model.frame, Int(substeps))
        model.frame, model.receipt = frame, receipt
        model
    end
end

function step!(model::MaterialYeePIC, dt::Real)
    dt == model.configuration.dt ||
        throw(ArgumentError("material Yee requires its configured fine interval"))
    return step!(model)
end

"""Return detached fields, particles, extensive charge and the latest unprojected current integral."""
function material_yee_snapshot(model::MaterialYeePIC)
    return _my_operation(model) do
        f, r = model.frame, model.receipt
        deepcopy((
            time = f.time,
            step = f.step,
            fields = f.fields,
            species = f.species,
            charge = f.charge,
            surface = f.surface,
            current = r === nothing ? nothing : r.current,
        ))
    end
end

"""Return wall transfers, ordered event data, field constraints and the latest coupled work."""
function material_yee_diagnostics(model::MaterialYeePIC{D}) where {D}
    return _my_operation(model) do
        f, cfg, r = model.frame, model.configuration, model.receipt
        gauss = _my_gauss(cfg, f.fields, f.charge, f.surface)
        return (
            time = f.time,
            step = f.step,
            issued = f.issued,
            pending = length(cfg.births) - f.issued,
            material = deepcopy(f.totals),
            induced_charge = gauss.induced,
            gauss_error = gauss.residual,
            magnetic_error = _my_magnetic_error(cfg, f.fields),
            field_energy = _my_field_energy(cfg, f.fields),
            kinetic_energy = _my_kinetic(cfg, f.species),
            work = r === nothing ? nothing : deepcopy(r.work),
            collisions = deepcopy(_my_transfers(r)),
            events = r === nothing ? _MYEvent{D}[] : deepcopy(r.events),
        )
    end
end
