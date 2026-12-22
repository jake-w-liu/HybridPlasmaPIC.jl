# A list of populations that notes whether its model is locked while it is read. The files that
# test models with such a lock include this fixture.
struct Watched{P,S} <: AbstractVector{P}
    species::Vector{P}
    model::S
    locked::Vector{Bool}
end
Base.size(list::Watched) = size(list.species)
function Base.getindex(list::Watched, i::Int)
    push!(list.locked, list.model.busy[])
    return list.species[i]
end
