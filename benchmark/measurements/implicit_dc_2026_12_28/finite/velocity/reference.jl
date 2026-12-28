# Exact 3-plane symmetry reduction. x_i = i-1, i ∈ 1:3. Following two whole
# turns, all three drifts are slightly negative. u + d denotes the mean v.
function reference(; power = 5)
    w = BigFloat[2^power, 1, 2^power]
    M = BigFloat(2)^(12 + power)
    u = BigFloat[1, 1, -1]
    prev(x) = circshift(x, 1)
    nxt(x) = circshift(x, -1)
    k = 2big(pi) / 3
    d = zeros(BigFloat, 3)
    for n = 1:70
        rho = 6(w .* d - nxt(w .* d))
        jbar = sum(w .* (u + d)) / 3
        E = (-6jbar) .- (nxt(rho) - prev(rho)) / (sqrt(big(3)) * k)
        V = u + 2d
        J = -E / 6
        Jraw = (1 .+ 3d) .* (w .* (u + d)) - 3nxt(d .* w .* (u + d))
        kick = (3 / (2M)) * ((1 .+ 3d) .* E - 3d .* prev(E))
        if maximum(abs, kick - d) < big"1e-65"
            @assert all(x -> -1 // 6 < x < 0, d)
            @assert maximum(abs, (nxt(E) - prev(E)) * k / sqrt(big(3)) - rho) < big"1e-60"
            @assert abs(sum(Jraw) - sum(J)) < big"1e-60"
            W = 27 * sum(J .* E)
            return (; rho, jbar, E, V, J, Jraw, W, d)
        end
        d = kick
    end
    error("independent root did not converge")
end
function exacttrial!(s, ps, ref, dim, shift)
    T = typeof(s.c)
    H._implicit_em_stage!(s, ps, T(6))
    w = s.work
    w.tolerance = T(128) * eps(T)
    for i = 1:27
        a = mod1(CartesianIndices((3, 3, 3))[i][dim] + shift, 3)
        w.z[(dim-1)*27+i] = T(ref.V[a])
        w.z[(dim+2)*27+i] = T(ref.E[a])
    end
    return H._implicit_em_residual!(w.residual, s, w.z, true)
end
