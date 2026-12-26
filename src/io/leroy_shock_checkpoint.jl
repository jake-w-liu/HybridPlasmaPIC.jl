# The 1D shock owns neither its bath nor a clock. Bind caller-supplied options
# to the trajectory, keeping the established PerpShock and LeroyBoundary layouts.
struct _LeroyCheckpoint{S,C}
    scratch::S
    config::C
end

const _LEROY_PHYSICAL = (:Bz, :n, :ux, :uy, :pe, :Ex, :Ey)

function _leroy_checkpoint_target(
    sh::PerpShock{T},
    ps::ParticleSet{1,T},
    bc::LeroyBoundary;
    dt = nothing,
    NB::Integer = 2,
    fixed_states::Symbol = :none,
    reinjection::Symbol = :fixed_offset,
) where {T}
    _validate_shock_push(sh, ps)
    _validate_shock_push(sh, sh.work.particles)
    _validate_collisional_rng(bc.rng)
    trial = sh.work.rng
    isnothing(trial) || _validate_collisional_rng_pair(bc.rng, trial, "Leroy checkpoint")
    arrays = Any[
        _shock_arrays(sh)...,
        _particle_arrays(ps)...,
        _particle_arrays(sh.work.particles)...,
        _collisional_rng_buffers(bc.rng)...,
    ]
    isnothing(trial) || append!(arrays, _collisional_rng_buffers(trial))
    _particle_arrays_overlap(arrays) && throw(
        ArgumentError("Leroy checkpoint requires independent fields, particles and RNG storage"),
    )

    grid = (; n = sh.s.n, Lx = sh.x[end])
    model = (; sh.Te, sh.γe, sh.η, sh.τ, sh.B0, sh.nfloor, sh.closure, sh.κe)
    fresh = PerpShock(grid.n, grid.Lx; model...)
    isequal(fresh.x, sh.x) && isequal(fresh.s.dx, sh.s.dx) && isequal(fresh.s.H, sh.s.H) ||
        throw(ArgumentError("Leroy checkpoint grid does not match the domain"))
    dtT, cycles, bath, _, _ =
        _leroy_step_inputs(sh, bc, something(dt, zero(T)), NB, fixed_states, reinjection)
    config = (;
        grid,
        model,
        bath,
        fixed_states,
        reinjection,
        placement_version = reinjection === :fixed_offset ? 1 : 2,
        dt = isnothing(dt) ? nothing : dtT,
        NB = cycles,
        rng_algorithm = typeof(bc.rng),
        runtime = _collisional_runtime(),
    )
    return _LeroyCheckpoint(fresh, config)
end

function _leroy_checkpoint_state(target, sh, ps, bc)
    # Save the physical fields, never the step's replaceable trial buffers.
    fields = NamedTuple{_LEROY_PHYSICAL}(map(copy, _shock_physical(sh)))
    particles = (;
        x = map(collect, ps.x),
        v = map(collect, ps.v),
        weight = collect(ps.weight),
        id = collect(ps.id),
        tag = collect(ps.tag),
        ps.q,
        ps.m,
    )
    return (;
        integrator = :leroy_shock,
        schema = 1,
        target.config,
        fields,
        particles,
        rng = deepcopy(bc.rng),
    )
end

function _validate_checkpoint_state(s, target::_LeroyCheckpoint)
    _validate_checkpoint_container(s, (:integrator, :schema, :config, :fields, :particles, :rng))
    s.integrator === :leroy_shock && s.schema === 1 ||
        throw(ArgumentError("unsupported Leroy checkpoint schema"))
    typeof(s.config) === typeof(target.config) && isequal(s.config, target.config) ||
        throw(ArgumentError("Leroy checkpoint configuration or runtime differs"))
    typeof(s.rng) === target.config.rng_algorithm ||
        throw(ArgumentError("Leroy checkpoint RNG algorithm differs"))
    _validate_collisional_rng(s.rng)
    sh = target.scratch
    T = eltype(sh.x)
    ps = _checkpoint_species(s.particles, Val(1), T)
    _validate_checkpoint_container(s.fields, _LEROY_PHYSICAL)
    fields = map(k -> getproperty(s.fields, k), _LEROY_PHYSICAL)
    all(a -> a isa Vector{T} && length(a) == length(sh.x), fields) ||
        throw(ArgumentError("wrong Leroy checkpoint field size or precision"))
    arrays = _particle_arrays(ps)
    all(a -> a isa Vector, arrays) ||
        throw(ArgumentError("Leroy checkpoint requires dense particle arrays"))
    _particle_arrays_overlap(Any[fields..., arrays..., _collisional_rng_buffers(s.rng)...]) &&
        throw(ArgumentError("Leroy checkpoint arrays must be independent"))
    _validate_checkpoint_finite((fields..., ps.v...), "Leroy checkpoint")
    all(w -> isfinite(w) && w >= 0, ps.weight) &&
        all(x -> 0 <= x <= sh.x[end], ps.x[1]) &&
        all(>=(0), s.fields.pe) ||
        throw(ArgumentError("invalid Leroy checkpoint weights, positions or pressure"))
    # Recompute the carried force independently of the saved moments. A
    # mismatched particle population or stale opening force changes the next kick.
    copyto!(sh.Bz, s.fields.Bz)
    copyto!(sh.pe, s.fields.pe)
    deposit_moments!(sh, ps)
    compute_E!(sh)
    isequal(fields, _shock_physical(sh)) ||
        throw(ArgumentError("Leroy checkpoint moments or electric force are inconsistent"))
    return nothing
end

"""
    save_checkpoint(path, sh::PerpShock, ps, bc::LeroyBoundary;
                    dt=nothing, NB=2, fixed_states=:none, reinjection=:fixed_offset)

Save an initialized 1D Leroy shock, including the carried force, particles and
the full Xoshiro or MersenneTwister bath stream. Supply the same step options
on save, restore and continuation. Specify `dt` to bind a fixed time step.
When omitted the caller supplies its own time-step sequence. The run driver
owns the elapsed time and sample index. The checkpoint requires the same
Julia runtime and platform.
"""
function save_checkpoint(
    path::AbstractString,
    sh::PerpShock,
    ps::ParticleSet{1},
    bc::LeroyBoundary;
    options...,
)
    target = _leroy_checkpoint_target(sh, ps, bc; options...)
    return _save_checkpoint(path, target, _leroy_checkpoint_state(target, sh, ps, bc))
end

"""
    archive_run(path, sh::PerpShock, ps, bc::LeroyBoundary; rng_seed, kwargs...)

Write the same state as [`save_checkpoint`](@ref) in a checksummed run
archive. `rng_seed` records provenance. Replay uses the saved bath stream.
"""
function archive_run(
    path::AbstractString,
    sh::PerpShock,
    ps::ParticleSet{1},
    bc::LeroyBoundary;
    dt = nothing,
    NB = 2,
    fixed_states = :none,
    reinjection = :fixed_offset,
    boundary_desc = "Leroy two-ended recycle",
    kwargs...,
)
    target = _leroy_checkpoint_target(sh, ps, bc; dt, NB, fixed_states, reinjection)
    state = _leroy_checkpoint_state(target, sh, ps, bc)
    return _archive_run(path, target, state; boundary_desc, kwargs...)
end

function _restore_leroy!(sh, ps, bc, s; options...)
    target = _leroy_checkpoint_target(sh, ps, bc; options...)
    _validate_checkpoint_state(s, target)
    _validate_checkpoint_destination(ps, length(s.particles.weight))
    _restore_checkpoint_particles!(ps, s.particles)
    for (name, array) in zip(_LEROY_PHYSICAL, _shock_physical(sh))
        copyto!(array, getproperty(s.fields, name))
    end
    copy!(bc.rng, s.rng)
    return sh
end

"""
    load_checkpoint!(sh::PerpShock, ps, bc::LeroyBoundary, path; kwargs...)

Restore a 1D Leroy shock with the step options supplied to [`save_checkpoint`](@ref).
Continue directly with [`step_leroy_shock!`](@ref) to preserve the carried force.
"""
function load_checkpoint!(
    sh::PerpShock,
    ps::ParticleSet{1},
    bc::LeroyBoundary,
    path::AbstractString;
    options...,
)
    return _restore_leroy!(sh, ps, bc, deserialize(path); options...)
end

"""
    load_archive!(sh::PerpShock, ps, bc::LeroyBoundary, path; kwargs...)

Verify the archive checksum and restore the 1D shock with the same step
options as [`archive_run`](@ref).
"""
function load_archive!(
    sh::PerpShock,
    ps::ParticleSet{1},
    bc::LeroyBoundary,
    path::AbstractString;
    options...,
)
    return _restore_leroy!(sh, ps, bc, load_run(path).state; options...)
end
