# metadata.jl — run provenance + checkpoint schema/checksum (purely additive).
#
# Captures the information needed to reproduce and audit a run (git commit,
# Julia version, environment hashes, RNG seed, normalization/filter/boundary/
# diagnostic descriptions, timestamp), and wraps Serialization-based save/load
# with a schema-version tag and an integrity digest over the stored state.
#
# Serialization is already imported by checkpoint.jl (module-wide); no new dep.

using Dates
using SHA

"""
    RunMetadata

Provenance record for a simulation run. All fields are `String` except `rng_seed`.

Fields:
- `git_commit`   — `git rev-parse HEAD`, or `"unknown"` if unavailable.
- `julia_version`— `string(VERSION)`.
- `project_hash` — SHA-256 digest of `Project.toml` contents, or `"absent"`.
- `manifest_hash`— SHA-256 digest of `Manifest.toml` contents, or `"absent"`.
- `rng_seed`     — the RNG seed used to make the run reproducible.
- `normalization`— units convention (default `"Omega_ci"`).
- `filter_desc`, `boundary_desc`, `diagnostic_desc` — free-form descriptions.
- `timestamp`    — ISO-ish timestamp string (caller-supplied or auto).
- `backend`      — compute backend of the model (`"CPU"`, `"CUDA"` or `"Metal"`).
- `hardware`     — hardware description: CPU model + logical thread count.
- `rank_layout`  — distributed-memory layout description; serial runs record
  `ranks=1`.
"""
struct RunMetadata
    git_commit::String
    julia_version::String
    project_hash::String
    manifest_hash::String
    rng_seed::Int
    normalization::String
    filter_desc::String
    boundary_desc::String
    diagnostic_desc::String
    timestamp::String
    backend::String
    hardware::String
    rank_layout::String
end

# Stable content digest of a file's bytes, or "absent" if the file does not exist.
function _file_content_hash(path::AbstractString)
    isfile(path) || return "absent"
    return bytes2hex(SHA.sha256(read(path)))
end

# Installed packages and extracted archives often have no checkout. Avoid
# starting a new git process for every archive in that case. A repository
# can start at any ancestor, including a worktree pointer or a bare repo.
function _may_have_git_repository(root)
    haskey(ENV, "GIT_DIR") && return true
    dir = realpath(root)
    while true
        (ispath(joinpath(dir, ".git")) || ispath(joinpath(dir, "HEAD"))) && return true
        parent = dirname(dir)
        parent == dir && return false
        dir = parent
    end
end

function _metadata_git_commit(root)
    missing = try
        !_may_have_git_repository(root)
    catch
        # Let git decide if an ancestor could not be inspected.
        false
    end
    missing && return "unknown"
    try
        return readchomp(pipeline(`git -C $root rev-parse HEAD`; stderr = devnull))
    catch
        return "unknown"
    end
end

const _SERIAL_RANK_LAYOUT = "serial;ranks=1;dims=(1);coords=(0);periodic=false"

function _validated_rng_seed(rng_seed::Integer)
    typemin(Int) <= rng_seed <= typemax(Int) ||
        throw(ArgumentError("rng_seed must fit in Int, got $rng_seed"))
    return Int(rng_seed)
end

# Device snapshots contain host arrays. Identify the backend from the model
# that produced the snapshot, independently of which extensions are loaded.
const _CUDAArchiveModel = Union{
    CUDAHybridStepper,
    CUDACAMCLStepper,
    CUDAAxialOpenHall,
    CUDAElectrostaticStepper,
    CUDAToroidalSolidElectrostatic,
    CUDAImplicitElectrostaticStepper,
    CUDAImplicitEMPICStepper,
    CUDAImplicitYeeEMPICStepper,
    CUDAYeeEMStepper,
    CUDASlabGyrokineticPIC,
    CUDAMPIElectrostaticStepper,
}
const _MetalArchiveModel =
    Union{MetalElectrostaticStepper,MetalMaxwellVacuum,MetalYeeEMStepper,MetalHybridStepper}

function _archive_backend(model::Type)
    model <: _CUDAArchiveModel && return "CUDA"
    model <: _MetalArchiveModel && return "Metal"
    return "CPU"
end

"""
    capture_metadata(; rng_seed, normalization="Omega_ci", filter_desc="",
                       boundary_desc="", diagnostic_desc="", timestamp="",
                       rank_layout="")

Build a [`RunMetadata`] for the current process with the default `"CPU"` backend.
[`archive_run`](@ref) records the backend of the model. `git_commit` is read from
`git rev-parse HEAD` (falls back to `"unknown"` outside a repo / no git).
`project_hash`/`manifest_hash` are SHA-256 digests of this package's
`Project.toml`/`Manifest.toml` if present (else `"absent"`). An empty
`timestamp` is auto-filled with the current UTC time as an ISO-ish string ending
in `Z`.

`rank_layout` records the MPI/distributed-memory topology used by the run. Leave
it empty for the serial default, which is recorded as `ranks=1` rather than
omitted.
"""
capture_metadata(; kwargs...) = _capture_metadata(Nothing; kwargs...)

function _capture_metadata(
    model::Type;
    rng_seed::Integer,
    normalization::AbstractString = "Omega_ci",
    filter_desc::AbstractString = "",
    boundary_desc::AbstractString = "",
    diagnostic_desc::AbstractString = "",
    timestamp::AbstractString = "",
    rank_layout::AbstractString = "",
)
    root = dirname(dirname(@__DIR__))
    git_commit = _metadata_git_commit(root)

    project_hash = _file_content_hash(joinpath(root, "Project.toml"))
    manifest_hash = _file_content_hash(joinpath(root, "Manifest.toml"))

    ts =
        isempty(timestamp) ?
        string(Dates.format(Dates.unix2datetime(time()), dateformat"yyyy-mm-ddTHH:MM:SS"), 'Z') :
        String(timestamp)

    cpu = try
        strip(first(Sys.cpu_info()).model)
    catch # The system does not describe its processors.
        "unknown CPU"
    end
    layout = isempty(rank_layout) ? _SERIAL_RANK_LAYOUT : String(rank_layout)

    return RunMetadata(
        git_commit,
        string(VERSION),
        project_hash,
        manifest_hash,
        _validated_rng_seed(rng_seed),
        String(normalization),
        String(filter_desc),
        String(boundary_desc),
        String(diagnostic_desc),
        ts,
        _archive_backend(model),
        "$cpu x$(Sys.CPU_THREADS)",
        layout,
    )
end

"Schema version of the checkpoint container written by [`save_run`](@ref)."
const CHECKPOINT_SCHEMA_VERSION = 4

"""
    save_run(path, state, meta::RunMetadata)

Serialize a tagged container to `path`: a `NamedTuple`
`(schema, meta, state, checksum)` where `schema == CHECKPOINT_SCHEMA_VERSION`,
the container's `state` holds the serialized bytes, and `checksum` is their
SHA-256 digest. The input `state` is any serializable value (typically a
`NamedTuple` of simulation arrays/scalars). [`load_run`](@ref) verifies the
bytes before deserializing them. Returns `path`.

Publish atomically after the complete container is written and closed, preserving
the previous file on pre-publication failure. File permissions, symlinks, hardlinks
and directory-access requirements follow [`save_checkpoint`](@ref).
"""
function save_run(path::AbstractString, @nospecialize(state), meta::RunMetadata)
    buffer = IOBuffer()
    serialize(buffer, state)
    payload = take!(buffer)
    container = (
        schema = CHECKPOINT_SCHEMA_VERSION,
        meta = meta,
        state = payload,
        checksum = bytes2hex(SHA.sha256(payload)),
    )
    _atomic_serialize(path, container)
    return path
end

"""
    load_run(path) -> (; schema, meta, state)

Deserialize a container written by [`save_run`](@ref). Verifies that
`schema == CHECKPOINT_SCHEMA_VERSION` and that the SHA-256 digest of the stored
state bytes matches `checksum`, then deserializes those bytes. Throws an
`ErrorException` on either mismatch (version skew or corruption). Older schemas
are rejected because reserializing decoded objects does not preserve the byte
order of every valid state, including dictionaries and sets.
"""
function load_run(path::AbstractString)
    container = deserialize(path)
    # Validate that the deserialized object has the expected shape.
    if !(container isa NamedTuple) ||
       !all(k -> hasproperty(container, k), (:schema, :meta, :state, :checksum))
        error("load_run: file $(path) is not a valid run container")
    end
    if container.schema != CHECKPOINT_SCHEMA_VERSION
        error(
            "load_run: schema version $(container.schema) ≠ expected " *
            "$(CHECKPOINT_SCHEMA_VERSION)",
        )
    end
    if !(container.meta isa RunMetadata)
        error("load_run: metadata in $(path) is not a RunMetadata record")
    end
    if !(container.checksum isa AbstractString)
        error("load_run: checksum in $(path) is not a SHA-256 digest string")
    end
    state_bytes = container.state
    if !(state_bytes isa Vector{UInt8})
        error("load_run: state in $(path) is not a serialized byte vector")
    end
    checksum = bytes2hex(SHA.sha256(state_bytes))
    if checksum != container.checksum
        error(
            "load_run: checksum mismatch — state is corrupted " *
            "(stored $(container.checksum), recomputed $(checksum))",
        )
    end
    state = deserialize(IOBuffer(state_bytes))
    return (schema = container.schema, meta = container.meta, state = state)
end
