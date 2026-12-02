# Dense Galerkin response for a Newton step with many prescribed field columns.
# Compress the spatial support *before* sweeping a particle orbit. Off-diagonal
# time-cell interactions are rank one in each causal leg, so there is no dense
# (segments × time_degree)^2 time matrix or repeated single-column evaluation.
function _sandwich!(D, o, z, blocks, localcols, phase, damping = nothing)
    fill!(D, 0)
    ee, lm, lp, dd = _phase(phase, z, o.width; damping)
    n = size(D, 1)
    b = zeros(ComplexF64, n)
    start = zero(b)
    decay = one(z)
    for j in eachindex(o.width)
        ix = localcols[j]
        e = ee[j]
        if isempty(ix) # unforced outside excursion
            b .*= e
            decay *= e
            continue
        end
        U = view(blocks, :, :, j)
        obs = transpose(U) * view(lm, :, j)
        src = transpose(U) * view(lp, :, j)
        localmom = transpose(U) * (view(dd, :, :, j) * U)
        for k in eachindex(b)
            bk = b[k]
            iszero(bk) && continue
            @inbounds for l in eachindex(ix)
                D[ix[l], k] += obs[l] * bk
            end
        end
        b .*= e
        for (k, col) in enumerate(ix)
            b[col] += src[k]
            start[col] += decay * obs[k]
            @inbounds for l in eachindex(ix)
                D[ix[l], col] += localmom[l, k]
            end
        end
        decay *= e
    end
    if o.periodic
        denom = -expm1(-z * sum(o.width) - (isnothing(damping) ? 0.0 : dot(damping, o.width)))
        iszero(denom) && error("singular closed-orbit resolvent")
        for k in eachindex(b)
            bk = b[k] / denom
            @inbounds @simd for l in eachindex(start)
                D[l, k] += start[l] * bk
            end
        end
    end
    return D
end

function _accumulate_matrix!(out, g, o, s, f, df; cell_damping = nothing)
    damping =
        isnothing(cell_damping) ? nothing : [iszero(c) ? 0.0 : cell_damping[c] for c in o.cell]
    iszero(f) && iszero(df) && return
    cells = sort!(unique(filter(!iszero, o.cell)))
    isempty(cells) && return
    d = g.ds
    m = g.n * d
    n = length(cells) * d
    cols = [(c - 1) * d + l for l = 1:d, c in cells][:]
    tolocal = Dict(c => i for (i, c) in enumerate(cells))
    sets = [vcat((k-1)*d+1:k*d, n+(k-1)*d+1:n+k*d) for k in eachindex(cells)]
    localcols = [iszero(c) ? Int[] : sets[tolocal[c]] for c in o.cell]
    blocks = cat(o.u0, o.ux; dims = 2)
    D = zeros(ComplexF64, 2n, 2n)
    for (k, β) in enumerate(g.beta)
        v = view(g.vertices, :, k)
        iszero(v) && continue
        _sandwich!(D, o, s + im * β, blocks, localcols, g.phase, damping)
        force = _force_vertices(v, f, df)
        for j = 1:5, i = 1:3
            value = o.weight * v[i] * force[j]
            iszero(value) && continue
            src = j in (1, 4, 5) ? n : 0
            obs = i == 1 ? n : 0
            # `cols` has a validated one-to-one mapping into the DG basis.
            @inbounds for c = 1:n
                col = (j - 1) * m + cols[c]
                for r = 1:n
                    out[(i-1)*m+cols[r], col] += value * D[obs+r, src+c]
                end
            end
        end
    end
end

"""Assemble the dense 3S×5S orbit susceptibility at λ from native phase moments.
Same population selectors as `orbit_action`; use for many-column boundary solves.
This is a new computation for every λ, not a stored or fitted frequency table.
"""
function orbit_matrix(g::OrbitModel, λ; population = :all)
    s = _causal(λ)
    m = g.n * g.ds
    out = zeros(ComplexF64, 3m, 5m)
    _each_orbit(g, population) do o, f, df
        _accumulate_matrix!(out, g, o, s, f, df)
    end
    all(isfinite, out) || error("nonfinite dense orbit susceptibility")
    return out
end
