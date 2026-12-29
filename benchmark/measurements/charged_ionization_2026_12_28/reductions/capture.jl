# Observe E immediately before the two reductions in the unchanged study.
using SHA
const STUDY_PATH = normpath(joinpath(@__DIR__, "..", "wave.jl"))
const RESULT_DIR = only(ARGS)
mkpath(RESULT_DIR)
const FIELD_PATH = joinpath(RESULT_DIR, "fields.bin")
ispath(FIELD_PATH) && error("refusing to overwrite a field trace")
const SEEN_FIELDS = Vector{Vector{Float64}}()
function keep_field!(e)
    push!(SEEN_FIELDS, copy(e))
    return nothing
end
function trace_observer()
    source = read(STUDY_PATH, String)
    token = "    F = 2 * sum(j -> E[j]"
    @assert length(findall(token, source)) == 1
    instrumented = replace(source, token => "    keep_field!(E)\n" * token)
    return Base.include_string(Main, instrumented, STUDY_PATH)
end
trace_observer()
@assert length(SEEN_FIELDS) == 512
open(FIELD_PATH, "w") do out
    for e in SEEN_FIELDS
        write(out, Int64(length(e)), e)
    end
end
@show Base.JLOptions().opt_level length(SEEN_FIELDS)
for name in ("fields.bin", "wave.csv", "gates.csv")
    content = read(joinpath(RESULT_DIR, name))
    println(name, " ", length(content), " ", bytes2hex(sha256(content)))
end
