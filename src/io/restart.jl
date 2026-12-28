# Archives, which are checkpoints with a description of the run and a checksum, and copies of a
# sample of the particles.

"""
    archive_run(path, model, particles...; rng_seed, normalization = "Omega_ci", filter_desc = "",
                boundary_desc = "periodic", diagnostic_desc = "", rank_layout = "") -> path

Write the state that [`save_checkpoint`](@ref) saves, together with its checksum and a description
of the run. [`load_archive`](@ref) reads the file and [`load_archive!`](@ref) restores it into a
model.

The description is a [`RunMetadata`](@ref) with the commit, the versions, the compute backend of
the model and the host hardware. The keywords add the units, the filter, the boundaries, the
diagnostics and the layout of the MPI ranks. An empty `rank_layout` stands for a serial run.
Some models have other default units and boundaries. `rng_seed` only records how the run was
started. A model with random processes also saves the present state of its random numbers.
"""
function archive_run(path::AbstractString, st::_CheckpointStepper, ps::ParticleSet; kwargs...)
    return _archive_run(path, st, _checkpoint_state(st, ps); kwargs...)
end

function archive_run(path::AbstractString, st::HallMHDState; kwargs...)
    return _archive_run(path, st, _checkpoint_state(st); kwargs...)
end

function archive_run(
    path::AbstractString,
    st::Union{_HybridCheckpointStepper,ElectrostaticPIC,EMPIC,EMPIC1D},
    species::AbstractVector{<:ParticleSet};
    kwargs...,
)
    return _archive_run(path, st, _collection_checkpoint_source(st, species); kwargs...)
end

function archive_run(
    path::AbstractString,
    st::_ElectromagneticCheckpointStepper,
    electrons::ParticleSet,
    ions::Union{Nothing,ParticleSet};
    kwargs...,
)
    return _archive_run(path, st, _checkpoint_state(st, electrons, ions); kwargs...)
end

function archive_run(
    path::AbstractString,
    st::CollisionalHybridStepper,
    species::AbstractVector{<:ParticleSet};
    kwargs...,
)
    _acquire_collisional!(st)
    try
        return _archive_run(path, st, _checkpoint_state(st, species); kwargs...)
    finally
        st.busy[] = false
    end
end

function archive_run(
    path::AbstractString,
    st::CollisionalEMPICStepper,
    species::AbstractVector{<:ParticleSet};
    kwargs...,
)
    _acquire_collisional_empic!(st)
    try
        return _archive_run(path, st, _checkpoint_state(st, species); kwargs...)
    finally
        st.busy[] = false
    end
end

function archive_run(
    path::AbstractString,
    st::CollisionalElectrostaticPIC,
    species::AbstractVector{<:ParticleSet};
    kwargs...,
)
    _acquire_collisional_espic!(st)
    try
        return _archive_run(path, st, _checkpoint_state(st, species); kwargs...)
    finally
        st.busy[] = false
    end
end

function _archive_run(
    path::AbstractString,
    @nospecialize(st),
    @nospecialize(state);
    rng_seed::Integer,
    normalization::AbstractString = "Omega_ci",
    filter_desc::AbstractString = "",
    boundary_desc::AbstractString = "periodic",
    diagnostic_desc::AbstractString = "",
    rank_layout::AbstractString = "",
)
    meta = _capture_metadata(
        typeof(st);
        rng_seed = rng_seed,
        normalization = normalization,
        filter_desc = filter_desc,
        boundary_desc = boundary_desc,
        diagnostic_desc = diagnostic_desc,
        rank_layout = rank_layout,
    )
    return save_run(path, _checked_checkpoint_state(st, state), meta)
end

"""
    load_archive(path) -> (; meta, state)

Read a file of [`archive_run`](@ref): the [`RunMetadata`](@ref) `meta` and the record `state`.
Like [`load_run`](@ref), it refuses a file with another version or a wrong checksum.
"""
function load_archive(path::AbstractString)
    loaded = load_run(path)
    return (meta = loaded.meta, state = loaded.state)
end

"""
    sample_particles(ps::ParticleSet{D,T}, stride::Int)
        -> (; index, x::NTuple{D,Vector{T}}, v::NTuple{3,Vector{T}})

Copy the positions and velocities of the particles `index = 1:stride:N`, for example to save a
phase-space plot of a large population.
"""
function sample_particles(ps::ParticleSet{D,T}, stride::Int) where {D,T}
    stride >= 1 || throw(ArgumentError("stride must be ≥ 1, got $stride"))
    index = collect(1:stride:nparticles(ps))
    x = ntuple(d -> ps.x[d][index], D)
    v = ntuple(c -> ps.v[c][index], 3)
    return (; index, x, v)
end
