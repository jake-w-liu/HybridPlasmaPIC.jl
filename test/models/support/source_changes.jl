# Temporary: evaluate definitions of the source after a change of their text.
const H = HybridPlasmaPIC
function redefine(file, head, changes...)
    text = read(joinpath(pkgdir(H), "src", file), String)
    start = first(findfirst(head, text))
    code = text[start:last(findnext("\nend\n", text, start))]
    for change in changes
        occursin(first(change), code) || error("$file has no $(first(change))")
        code = replace(code, change)
    end
    Core.eval(H, Meta.parse(code))
    return nothing
end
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
# The checks of a record are compiled once for all kinds of records.
function without_record_types()
    file = "io/adaptive_composite_electrostatic_checkpoint.jl"
    redefine(
        "io/checkpoint.jl",
        "function _validate_checkpoint_container(",
        "container(s," => "container(@nospecialize(s),",
    )
    redefine(file, "function _ace_keys(", "(record," => "(@nospecialize(record),")
    redefine(
        file,
        "function _ace_checkpoint_data(",
        "(Tuple(getproperty(saved, name) for name in phase_fields))" => "(saved)",
    )
end
