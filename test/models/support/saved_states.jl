# Damage saved states at one place to test each check of the loader.
struct Put
    new::Any
    path::Tuple
end
# Put another value at one place. A function is applied to the old value. Field names and vector
# indices lead to the place.
put(new, path...) = Put(new, path)
raise(x) = x + 1
lower(x) = x - 1

function (change::Put)(x, depth = 1)
    new, path = change.new, change.path
    depth > nfields(path) && return new isa Function ? new(x) : new
    key = getfield(path, depth)
    if x isa Vector
        y = copy(x)
        y[key] = change(x[key], depth + 1)
        return y
    end
    names, fields = fieldnames(typeof(x)), []
    for name in names
        old = getfield(x, name)
        push!(fields, name == key ? change(old, depth + 1) : old)
    end
    x isa Tuple && return Tuple(fields)
    return x isa NamedTuple ? NamedTuple{names}(Tuple(fields)) : typeof(x)(fields...)
end
