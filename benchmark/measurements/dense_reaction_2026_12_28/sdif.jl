function scalar_difference(x, y)
    if x isa AbstractArray{<:Real}
        return maximum(abs, x .- y; init = 0.0)
    end
    return maximum(scalar_difference.(x, y))
end
function scalar_count(x, y)
    if x isa AbstractArray{<:Real}
        return count(.!isequal.(x, y))
    end
    return sum(scalar_count.(x, y))
end
