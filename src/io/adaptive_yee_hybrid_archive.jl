"""
    archive_run(path, model::AdaptiveYeeHybridPIC; rng_seed, kwargs...)

Write the replay-verified adaptive Yee hybrid checkpoint as a checksummed run
archive with provenance metadata.
"""
function archive_run(
    path::AbstractString,
    model::AdaptiveYeeHybridPIC;
    boundary_desc::AbstractString = "fully periodic adaptive Yee complex",
    normalization::AbstractString = "mu=1 (normalized)",
    kwargs...,
)
    _ayhym_acquire(model)
    try
        return _archive_run(
            path,
            model,
            _ayhym_checkpoint_snapshot(model);
            boundary_desc,
            normalization,
            kwargs...,
        )
    finally
        _ayhym_release(model)
    end
end

"""Verify a run archive and replay its checkpoint into a matching adaptive Yee hybrid model."""
function load_archive!(model::AdaptiveYeeHybridPIC, path::AbstractString)
    _ayhym_acquire(model)
    try
        return _ayhym_restore_locked!(model, load_run(path).state)
    finally
        _ayhym_release(model)
    end
end
