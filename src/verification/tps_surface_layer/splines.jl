# On one knot interval each of the four active cubic B-splines is a cubic
# polynomial in u=(x-left)/width. Build the local polynomials by Cox–de Boor
# recursion once, then reuse them for derivatives and all reflected orbits.
struct _Span
    left::Float64
    invwidth::Float64
    poly::NTuple{4,NTuple{4,Float64}}
end

struct _Splines
    edges::Vector{Float64}
    knots::Vector{Float64}
    spans::Vector{_Span}
    x::Vector{Float64}

    _Splines(
        edges::Vector{Float64},
        knots::Vector{Float64},
        spans::Vector{_Span},
        x::Vector{Float64},
    ) = new(edges, knots, spans, x)
end

function _splines(edges)
    b = Float64.(collect(edges))
    length(b) >= 2 && all(isfinite, b) && all(>(0), diff(b)) ||
        throw(ArgumentError("need strictly increasing finite breakpoints"))
    knots = [fill(first(b), 3); b; fill(last(b), 3)]
    x = [(knots[i+1] + knots[i+2] + knots[i+3]) / 3 for i = 1:(length(knots)-4)]
    x[1], x[end] = b[1], b[end]
    spans = _Span[]
    for s = 1:(length(b)-1)
        left, h = b[s], b[s+1] - b[s]
        c = zeros(4, 4)
        c[1, 4] = 1 # degree zero on the active interval
        for p = 1:3
            prev = c
            c = zeros(4, 4)
            for j = (4-p):4
                i = s + j - 1
                dl = knots[i+p] - knots[i]
                dr = knots[i+p+1] - knots[i+1]
                for q = 1:p
                    if dl > 0
                        c[q, j] += ((left - knots[i]) / dl) * prev[q, j]
                        c[q+1, j] += (h / dl) * prev[q, j]
                    end
                    if dr > 0 && j < 4
                        c[q, j] += ((knots[i+p+1] - left) / dr) * prev[q, j+1]
                        c[q+1, j] -= (h / dr) * prev[q, j+1]
                    end
                end
            end
        end
        push!(spans, _Span(left, inv(h), ntuple(j -> ntuple(i -> c[i, j], 4), 4)))
    end
    return _Splines(b, knots, spans, x)
end

@inline function _weights(s::_Span, x)
    u = (x - s.left) * s.invwidth
    return ntuple(j -> evalpoly(u, s.poly[j]), 4)
end

function _basis(b::_Splines, x, deriv = 0)
    first(b.edges) <= x <= last(b.edges) || throw(DomainError(x, "position outside spline grid"))
    deriv in 0:2 || throw(ArgumentError("expected derivative 0, 1 or 2"))
    i = min(searchsortedlast(b.edges, x), length(b.spans))
    s = b.spans[i]
    u = (x - s.left) * s.invwidth
    row = zeros(length(b.x))
    for (j, c) in enumerate(s.poly)
        row[i+j-1] = if deriv == 0
            evalpoly(u, c)
        elseif deriv == 1
            evalpoly(u, (c[2], 2c[3], 3c[4])) * s.invwidth
        else
            (2c[3] + 6c[4] * u) * s.invwidth^2
        end
    end
    return row
end
