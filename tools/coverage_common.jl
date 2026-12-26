# Use forward slashes for repository labels and user-supplied prefixes.
# Keep native filenames for realpath, relpath, includes and filesystem IO.
_coverage_label(path) = replace(path, '\\' => '/')
_coverage_source(path, root) = _coverage_label(relpath(path, root))

# A DA record can have an optional checksum after the visit count.
function _coverage_visit(entry)
    columns = split(SubString(entry, 4), ','; limit = 3)
    return parse(Int, columns[1]), parse(Int, columns[2])
end

function _with_coverage_snapshot(f)
    return mktempdir() do directory
        snapshot = joinpath(directory, "current.info")
        ccall(:jl_write_coverage_data, Cvoid, (Cstring,), snapshot)
        f(snapshot)
    end
end
