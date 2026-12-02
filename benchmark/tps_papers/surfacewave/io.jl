# Each independently runnable stage writes only new, complete output directories.
function publish(run, path)
    out = abspath(path)
    (ispath(out) || islink(out)) && error("output already exists: $out")
    isdir(dirname(out)) || error("missing parent: $(dirname(out))")
    mktempdir(dirname(out)) do stage
        run(stage)
        mv(stage, out)
    end
    println("wrote $out")
end

function table(path, rows)
    isempty(rows) && error("no rows for $path")
    open(path, "w") do io
        fields = keys(first(rows))
        println(io, join(fields, ','))
        for row in rows
            keys(row) == fields || error("inconsistent schema for $path")
            all(isfinite, row) || error("nonfinite row for $path: $row")
            println(io, join(values(row), ','))
        end
    end
end
