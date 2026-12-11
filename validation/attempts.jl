using Dates

function _new_validation_attempt(root)
    mkpath(root)
    stamp = Dates.format(now(UTC), dateformat"yyyymmddTHHMMSS")
    return mktempdir(root; prefix = "run_$(stamp)_", cleanup = false)
end

# Publish the complete record with a unique staging name. Concurrent attempts
# have separate directories and may replace the pointer in completion order.
function _write_validation_evidence(write_record, path)
    temporary, io = mktemp(dirname(path))
    try
        write_record(io)
        close(io)
        Base.Filesystem.rename(temporary, path)
    finally
        isopen(io) && close(io)
        isfile(temporary) && rm(temporary)
    end
    return path
end

_validation_attempt_pointer(root, id) = joinpath(root, "$(id)_latest_run.txt")

function _publish_validation_attempt(root, id, attempt)
    path = _validation_attempt_pointer(root, id)
    return _write_validation_evidence(path) do io
        println(io, basename(attempt))
    end
end

function _latest_validation_attempt(root, id)
    path = _validation_attempt_pointer(root, id)
    isfile(path) || throw(ArgumentError("no completed $id run is recorded in $root"))
    name = strip(read(path, String))
    !isempty(name) && basename(name) == name && !(name in (".", "..")) ||
        throw(ArgumentError("validation run pointer must name an attempt subdirectory"))
    attempt = joinpath(root, name)
    isdir(attempt) || throw(ArgumentError("recorded validation attempt no longer exists"))
    return attempt
end
