# Helpers shared by the physical-pencil model drivers
# (test_distributed_models_core.jl and test_distributed_models_extended.jl).

Base.@nospecializeinfer function _pencil_fill_mode!(field, @nospecialize(value))
    values = PencilArrays.global_view(field)
    for I in CartesianIndices(values)
        values[I] = value(Tuple(I) .- 1)
    end
    return field
end

Base.@nospecializeinfer function _pencil_boundary(
    @nospecialize(fields),
    @nospecialize(species),
    @nospecialize(phase),
    @nospecialize(caches),
)
    particles = map(species) do ps
        (map(copy, ps.x), map(copy, ps.v), copy(ps.weight), copy(ps.id), copy(ps.tag), ps.q, ps.m)
    end
    return (map(a -> copy(parent(a)), fields), particles, map(r -> r[], phase), map(copy, caches))
end
