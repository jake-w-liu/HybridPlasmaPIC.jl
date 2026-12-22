# Temporary: evaluate definitions of the source after a change of their text.
const H = HybridPlasmaPIC
function redefine(file, head, changes...)
    text = read(joinpath(pkgdir(H), "src", file), String)
    start = first(findfirst(head, text))
    code = text[start:last(findnext("\nend\n", text, start))]
    for change in changes
        occursin(first(change), code) || error("$file has no $(first(change))")
        code = replace(code, change; count = 1)
    end
    Core.eval(H, Meta.parse(code))
    return nothing
end
const LOADER = "io/adaptive_composite_electrostatic_checkpoint.jl"
const MODEL = "models/adaptive_composite_electrostatic.jl"
const CHECKS = "io/checkpoint.jl"
# The number of refinements is no part of the type of a mesh.
function without_counts()
    file, vector = "meshes/cartesian_amr_hierarchy.jl", "specs::Vector{Tuple{Int,NTuple{D,Int}}},"
    redefine(
        file,
        "function _camr_hierarchy(",
        "specs::R," => vector,
        "where {D,T,R<:Tuple}" => "where {D,T}",
        "{D,T,R}(" => "{D,T,Tuple{Vararg{Tuple{Int,NTuple{D,Int}}}}}(",
        "\n        specs,\n" => "\n        Tuple(specs),\n",
    )
    redefine(file, "function _camr_specs(", "return Tuple(result)," => "return result,")
    redefine(
        file,
        "function _camr_layout(",
        "specs::R," => vector,
        "where {D,T,R<:Tuple}" => "where {D,T}",
    )
end
# One pass over all arrays finds shared storage without a comparison of each pair.
without_pairs() = redefine(
    MODEL,
    "function _ace_independent(",
    "for i in eachindex(arrays), j = 1:(i-1)" => "begin",
    "_particle_arrays_mightalias(arrays[i], arrays[j])" => "_particle_arrays_overlap(arrays)",
)
# The checks of a record are compiled once for all kinds of records.
function without_record_types()
    # Another author may have changed this function already.
    text = read(joinpath(pkgdir(H), "src", CHECKS), String)
    if occursin("_validate_checkpoint_container(s,", text)
        change = "container(s," => "container(@nospecialize(s),"
        redefine(CHECKS, "function _validate_checkpoint_container(", change)
    end
    redefine(LOADER, "function _ace_keys(", "(record," => "(@nospecialize(record),")
    redefine(
        LOADER,
        "function _ace_checkpoint_data(",
        "for array in incoming, live in live_arrays" => "begin",
        "_particle_arrays_mightalias(array, live)" =>
            "_particle_arrays_overlap([incoming; live_arrays])",
        "(Tuple(getproperty(saved, name) for name in phase_fields))" => "(saved)",
    )
    redefine(
        MODEL,
        "function _ace_phase_check(\n    st::AdaptiveCompositeElectrostaticPIC{D,T},",
        "    history,\n    phase;" => "    @nospecialize(history),\n    @nospecialize(phase);",
    )
    redefine(MODEL, "function _ace_prepared(", "history;\n" => "@nospecialize(history);\n")
    redefine(LOADER, "function _ace_payload_arrays(", "record,\n" => "@nospecialize(record),\n")
end
