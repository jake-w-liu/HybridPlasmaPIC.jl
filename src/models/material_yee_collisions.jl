# The velocity split is at the synchronized endpoint of each fine interval,
# after migration. A cell is therefore complete on exactly one rank.
const _MYCollisionTransfer = @NamedTuple{momentum::_MYVector, energy::_CompositeQ}

struct _MYCollisionReceipt{D,T}
    opening::_MYFrame{D,T}
    steps::Int
    dt::T
    events::Vector{_MYEvent{D}}
    current::NTuple{3,Array{_CompositeQ,D}}
    work::_MYWork
    collisions::Vector{_MYCollisionTransfer}

    function _MYCollisionReceipt(
        opening::_MYFrame{D,T},
        steps::Int,
        dt::T,
        events::Vector{_MYEvent{D}},
        current::NTuple{3,Array{_CompositeQ,D}},
        work::_MYWork,
        collisions::Vector{_MYCollisionTransfer},
    ) where {D,T}
        return new{D,T}(opening, steps, dt, events, current, work, collisions)
    end
end

function _my_collision_config(cfg, policy)
    policy === nothing && return cfg
    cfg.relativistic &&
        throw(ArgumentError("material Yee Coulomb scattering requires nonrelativistic velocities"))
    policy isa NamedTuple &&
        all(k -> haskey(policy, k), (:coulomb_log, :u_floor, :seed)) &&
        length(policy) == 3 + haskey(policy, :angle_law) &&
        policy.u_floor isa Real &&
        policy.seed isa Integer &&
        !(policy.seed isa Bool) || throw(
        ArgumentError("material Yee collisions require coulomb_log, u_floor and an integer seed"),
    )
    n = length(cfg.initial)
    n <= _COUNTER_CELL_MAX_SPECIES &&
        prod(BigInt, cfg.g.n) <= min(typemax(UInt32), typemax(Int) - 1) || throw(
        ArgumentError("material Yee collision channels or cell indices exceed counter capacity"),
    )
    T = typeof(cfg.dt)
    _validate_coulomb_logs(policy.coulomb_log, n, T)
    logarithm = policy.coulomb_log isa Real ? T(policy.coulomb_log) : Matrix{T}(policy.coulomb_log)
    floor =
        _require_finite_positive_real("material Yee collision velocity floor", policy.u_floor, T)
    seed = _nonnegative_uint64("material Yee collision seed", policy.seed)
    angle_law = _coulomb_angle_law(get(policy, :angle_law, :takizuka_abe))
    collisions = (
        coulomb_log = logarithm,
        u_floor = floor,
        seed = seed,
        angle_law = angle_law,
        split = :endpoint_global_cell_philox_v1,
    )
    return merge(cfg, (; collisions))
end

struct _MYCellStreams
    key::NTuple{2,UInt32}
    step::UInt32
end

function _coulomb_prepare_cell_order!(::_MYCellStreams, work, species)
    for (w, ps) in zip(work.populations, species)
        # Stable inventory order survives compaction, but IDs also give
        # permutation independence when constructing the initial load.
        for cell = 1:work.ncells
            first, stop = w.offset[cell], w.offset[cell+1] - 1
            first < stop || continue
            sort!(view(w.index, first:stop); by = i -> ps.id[i])
        end
    end
    return nothing
end

_coulomb_cell_rng(p::_MYCellStreams, ::Nothing, cell, a, b) =
    _CounterCellRNG(_counter_cell_stream(p.key, p.step, cell, a, b))

function _my_collision_workspace(cfg, species)
    haskey(cfg, :collisions) || return nothing
    z = zero(_CompositeQ)
    changes = fill(_MYCollisionTransfer(((z, z, z), z)), length(species))
    cells = LinearIndices(cfg.g.n)
    work = _coulomb_workspace(species, typeof(cfg.dt), length(cells))
    return (; changes, cells, work)
end

function _my_collision_moments(cfg, ps)
    z = zero(_CompositeQ)
    momentum, energy = (z, z, z), z
    for i in eachindex(ps.weight)
        iszero(ps.weight[i]) && continue
        velocity = map(a -> _exact_rational(a[i]), ps.v)
        p, k = _my_kinetics(cfg, ps, ps.weight[i], velocity)
        momentum = map(+, momentum, p)
        energy += k
    end
    return (; momentum, energy)
end

function _my_add_transfer(a, b)
    return (momentum = map(+, a.momentum, b.momentum), energy = a.energy + b.energy)
end

function _my_collide!(cfg, species, step, workspace)
    workspace === nothing && return nothing
    p = cfg.collisions
    # The family word is ASCII MYCOUL01. Upper step bits select the epoch.
    key = _counter_cell_key(p.seed, 0x4d59434f554c3031, UInt64(step) >> 32)
    streams = _MYCellStreams(key, step % UInt32)
    opening = map(ps -> _my_collision_moments(cfg, ps), species)
    function cell_index(ps, i)
        return workspace.cells[_my_stored_cell(cfg.g, map(a -> a[i], ps.x))...]
    end
    # q*w is the deposited charge in epsilon0=1 units. Each stored weight
    # already counts physical particles, with unit depth for a 2D box.
    unit = one(cfg.dt)
    _collide_coulomb_prepared!(
        species,
        cfg.g.dx,
        cfg.dt,
        unit,
        unit,
        p.u_floor,
        p.angle_law === :exact_mean,
        p.coulomb_log,
        nothing,
        workspace.work,
        cell_index,
        streams,
    )
    for (s, ps) in enumerate(species)
        before, after = opening[s], _my_collision_moments(cfg, ps)
        delta = (
            momentum = map(-, after.momentum, before.momentum),
            energy = after.energy - before.energy,
        )
        workspace.changes[s] = _my_add_transfer(workspace.changes[s], delta)
    end
    return nothing
end

_my_transfers(::Nothing) = nothing
_my_transfers(workspace::NamedTuple) = workspace.changes
_my_transfers(r::_MYCollisionReceipt) = r.collisions
_my_transfers(::_MYReceipt) = nothing
_my_schema(cfg) = haskey(cfg, :collisions) ? 2 : 1

function _my_receipt(opening, steps, dt, events, current, ledger, transfers)
    transfers === nothing && return _MYReceipt(opening, steps, dt, events, current, ledger)
    return _MYCollisionReceipt(opening, steps, dt, events, current, ledger, transfers)
end
