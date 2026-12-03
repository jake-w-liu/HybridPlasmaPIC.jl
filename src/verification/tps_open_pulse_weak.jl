# Independent zeroth-moment constraint checks. These continuous test functions
# vanish at the source faces, so no boundary charge/current closure is assumed.
function _weak(n, d, count)
    dx = 32 / n
    q = K.LegendreRule(max(48, d + 4))
    P = K._legendre(q.x, d) .* transpose(sqrt.((2 .* (0:d-1) .+ 1) ./ dx))
    W = (q.w .* dx / 2) .* P
    k = π .* (1:count) ./ 32
    proj = zeros(count, n * d)
    der = similar(proj)
    for c = 1:n
        x = dx .* (c - 0.5 .+ q.x ./ 2)
        proj[:, (c-1)*d+1:c*d] = sin.(k * x') * W / 4
        der[:, (c-1)*d+1:c*d] = (k .* cos.(k * x')) * W / 4
    end
    return (; proj, der)
end
function weak_constraints(m, report; count = 64)
    count >= 1 || throw(ArgumentError("at least one weak test required"))
    n = m.mesh.n
    inner = m.mesh.extra+1:m.mesh.extra+n
    pk = _weak(n, m.dk, count)
    pf = _weak(n, m.d, count)
    rho = pk.proj * vec(report.newrho[:, inner])
    rate = pk.proj * vec((report.newrho[:, inner] - report.oldrho[:, inner]) ./ m.dt)
    j = reshape(report.physical[:, inner, :], :, 3)
    f = reshape(m.field[m.inner], :, 6)
    divj = -pk.der * j[:, 1] + 0.35im * (pk.proj * j[:, 2])
    dive = -pf.der * f[:, 1] + 0.35im * (pf.proj * f[:, 2])
    bx = -pf.der * f[:, 4]
    by = 0.35im * (pf.proj * f[:, 5])
    rel(d, a, b) = norm(d) / max(norm(a) + norm(b), floatmin())
    return (;
        continuity_abs = norm(rate + divj),
        continuity_rel = rel(rate + divj, rate, divj),
        gauss_abs = norm(dive - rho),
        gauss_rel = rel(dive - rho, dive, rho),
        magnetic_abs = norm(bx + by),
        magnetic_rel = rel(bx + by, bx, by),
    )
end
