# Shared by the tests of the open Hall models: grids, integrators, the push and damaged states.
using HybridPlasmaPIC, LinearAlgebra, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of these tests runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# Compare two numbers, or all numbers in two collections of the same form.
function near(@nospecialize(a), @nospecialize(b))
    a isa Number && return abs(a - b) <= 1e-12
    length(a) == length(b) || return false
    for i = 1:length(a)
        near(a[i], b[i]) || return false
    end
    return true
end

# The compiler would treat ntuple and sum again for every function.
triple(@nospecialize(f)) = (f(1), f(2), f(3))
function total(@nospecialize(f), xs)
    sum = Q(0)
    for x in xs
        sum += f(x)
    end
    return sum
end

# The size of a cell, and the next cell along an axis, or nothing behind an x face.
volume(op, I) = prod(Q, op.dx[2:end]) * Q(op.sbp.H[I[1]])
function neighbor(op, I, axis, direction)
    j = I[axis] + direction
    axis == 1 && !(1 <= j <= op.n[1]) && return nothing
    return Base.setindex(I, mod1(j, op.n[axis]), axis)
end

# The derivative on nodes with the spacing dx is centered inside and one-sided at both ends.
function derivative(nodes, dx = 1)
    D = zeros(nodes, nodes)
    for i = 1:nodes
        low, high = max(1, i - 1), min(nodes, i + 1)
        D[i, low], D[i, high] = -1 / ((high - low) * dx), 1 / ((high - low) * dx)
    end
    return D
end

# A source that sends no ions.
const CLOSED = OpenHallReservoir(1.0, -1.0, 0.0)

function rk4(rate, y, h)
    a = rate(y)
    b = rate(y .+ h / 2 .* a)
    c = rate(y .+ h / 2 .* b)
    d = rate(y .+ h .* c)
    return y .+ h / 6 .* (a .+ 2 .* b .+ 2 .* c .+ d)
end

# Every segment takes two half steps. Its gated numbers may differ from those of one whole step
# by a fraction of the largest one. Return the last states of both paths, the segment that
# fails, or 0, and the largest difference with its limit.
function segments(advance, gated, y, h, level, rtol)
    largest(y) = maximum(a -> maximum(abs, a), gated(y))
    δ, worst = h / 2^level, (0.0, 0.0)
    for segment = 1:2^level
        coarse, fine = advance(y, δ), advance(advance(y, δ / 2), δ / 2)
        gap, limit = largest(coarse .- fine), rtol * max(largest(y), largest(fine))
        worst = max(worst, (gap, limit))
        gap > limit && return (; fine, coarse, failed = segment, worst)
        segment == 2^level && return (; fine, coarse, failed = 0, worst)
        y = fine
    end
end

cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

# The Boris rotation between two halves of the electric kick.
function boris(v, E, B, f)
    a, t = v .+ f / 2 .* E, f / 2 .* B
    return a .+ 2 / (1 + sum(abs2, t)) .* cross3(a .+ cross3(a, t), t) .+ f / 2 .* E
end

# Change the value at the end of a path of field names and indices.
function edit(@nospecialize(change), @nospecialize(x), @nospecialize(path...))
    isempty(path) && return change(x)
    name, rest = path[1], path[2:end]
    if x isa AbstractArray
        y = copy(x)
        y[name] = edit(change, x[name], rest...)
        return y
    end
    parts = Any[]
    for i = 1:nfields(x)
        push!(parts, getfield(x, i))
    end
    k = name isa Int ? name : Base.fieldindex(typeof(x), name)
    parts[k] = edit(change, parts[k], rest...)
    x isa Tuple && return Tuple(parts)
    return x isa NamedTuple ? NamedTuple{keys(x)}(Tuple(parts)) : typeof(x)(parts...)
end
# Damage a saved state. Its parts have no fixed types afterwards, so all damaged states share the
# compiled code of the loader.
function damage(change, path...)
    return state -> begin
        new = edit(change, state, path...)
        return NamedTuple{keys(new),NTuple{length(new),Any}}(Tuple(new))
    end
end
function in_order(@nospecialize(changes...))
    return state -> begin
        for change in changes
            state = change(state)
        end
        return state
    end
end
up(x) = x .+ 1
down(x) = x .- 1
negative(_) = -1 // 1
infinite(_) = big(1) // 0

# A step must be refused with this message and leave the model unchanged. Return the reason.
function obstacle(st, species, h, message = "field controller rejected level")
    check_rejected(() -> step!(st, species, h), message, st, species)
    try
        step!(st, species, h)
    catch err
        return err.detail
    end
end
