# Uniform Maxwellian half-spaces. The source's parallel grid integrates the
# Gaussian on each half-line separately (not full-range Gauss-Hermite).
function _half_gauss(nx, order)
    iseven(nx) && nx >= 4 && 2nx <= order <= 256 ||
        throw(ArgumentError("half-range rule requires even nx≥4 and 2nx≤order≤256"))
    r = LegendreRule(order)
    x = 16 .* (r.x .+ 1)
    μ = 16 .* r.w .* exp.(-x .^ 2 ./ 2) ./ sqrt(2π)
    # Discrete Stieltjes recurrence in weighted nodal coordinates.
    k = nx ÷ 2
    v = sqrt.(μ ./ sum(μ))
    basis = zeros(order, k)
    a = zeros(k)
    b = zeros(k - 1)
    for j = 1:k
        basis[:, j] = v
        v = x .* v
        j > 1 && (v .-= b[j-1] .* basis[:, j-1])
        a[j] = dot(basis[:, j], v)
        v .-= a[j] .* basis[:, j]
        q = view(basis, :, 1:j)
        for _ = 1:2
            v .-= q * (q' * v)
        end
        if j < k
            b[j] = norm(v)
            b[j] > 0 || error("degenerate half-Gaussian recurrence")
            v ./= b[j]
        end
    end
    eig = eigen(SymTridiagonal(a, b))
    nodes = eig.values
    weights = eig.vectors[1, :] .^ 2
    all(>(0), nodes) && all(>(0), weights) || error("nonpositive half-range quadrature")
    weights ./= 2sum(weights)
    return vcat(-reverse(nodes), nodes), vcat(reverse(weights), weights)
end

struct Exterior
    nodes::Vector{Float64}
    weights::Vector{Float64}
    vt::Float64
    ky::Float64
    electrostatic::Bool
    speeds::Vector{Float64}
    streaming::Matrix{ComplexF64}
    current::Matrix{Float64}
    drive::Matrix{Float64}
end

"""Uniform half-range Maxwellian exterior, including its particle and photon channels.
`electrostatic=true` instead uses the longitudinal Poisson control. The reference
N_ext=24 means twelve positive and twelve negative parallel velocities in total.
"""
function half_range_exterior(;
    nx::Int = 24,
    perpendicular_degree::Int = 2,
    omega_c = 1.5,
    ky = 0.35,
    density = TPSTrapped.NINF,
    thermal = TPSTrapped.VT,
    electrostatic = false,
    quadrature_order::Int = 192,
)
    all(isfinite, (ky, omega_c, density, thermal)) &&
        density > 0 &&
        thermal > 0 &&
        (!electrostatic || ky != 0) || throw(ArgumentError("invalid exterior parameters"))
    g = _gyro(perpendicular_degree, thermal, omega_c, ky)
    np = size(g.streaming, 1)
    v, w = _half_gauss(nx, quadrature_order)
    vt = thermal .* v
    C = zeros(np * nx, 3)
    for j = 1:nx, k = 1:3
        C[(j-1)*np+g.selectors[k], k] = sqrt(w[j]) * (k == 1 ? v[j] : 1.0)
    end
    streaming = g.streaming
    block = streaming isa Matrix ? streaming : [streaming[i, j] for i = 1:np, j = 1:np]
    return Exterior(
        vt,
        w,
        thermal,
        ky,
        electrostatic,
        repeat(vt; inner = np),
        kron(Matrix{Float64}(I, nx, nx), block),
        -sqrt(density) * thermal * C',
        -sqrt(density) / thermal * C,
    )
end

"""Exterior spatial generator Y'=AY with normal current eliminated analytically.
State: (Ey,Ez,By,Bz,h) or (φ,λEx+Jx,h) for the electrostatic control.
"""
function exterior_generator(e::Exterior, λ)
    s = _causal(λ)
    k = e.ky
    m = length(e.speeds)
    nf = e.electrostatic ? 2 : 4
    v = nf+1:nf+m
    A = zeros(ComplexF64, m + nf, m + nf)
    cx, cy, cz = eachrow(e.current)
    rx, ry, rz = eachcol(e.drive)
    for j = 1:m, i = 1:m
        streaming = e.streaming[i, j]
        base = i == j ? s + streaming : streaming
        A[nf+i, nf+j] = -(base + (rx[i] * cx[j]) / s) / e.speeds[i]
    end
    if e.electrostatic
        A[1, 2] = -1 / s
        A[1, v] = cx / s
        A[2, 1] = -s * k^2
        A[2, v] = -im * k * cy
        A[v, 1] = (-im * k) .* ry ./ e.speeds
        A[v, 2] = rx ./ (s .* e.speeds)
    else
        A[1, 4] = -(s + k^2 / s)
        A[1, v] = (-im * k / s) .* cx
        A[2, 3] = s
        A[3, 2] = s + k^2 / s
        A[3, v] = cz
        A[4, 1] = -s
        A[4, v] = -cy
        A[v, 1] = ry ./ e.speeds
        A[v, 2] = rz ./ e.speeds
        A[v, 4] = (im * k / s) .* rx ./ e.speeds
    end
    return A
end

function _characteristics(e, sign)
    nf = e.electrostatic ? 1 : 2
    m = length(e.speeds)
    C = zeros(nf + m ÷ 2, 2nf + m)
    C[1, 1] = inv(sqrt(2))
    C[1, 2nf] = sign / sqrt(2)
    if !e.electrostatic
        C[2, 2] = inv(sqrt(2))
        C[2, 3] = -sign / sqrt(2)
    end
    for (j, i) in enumerate(findall(x -> sign * x > 0, e.speeds))
        C[nf+j, 2nf+i] = 1
    end
    return C
end

"""Transparent `incoming = R*outgoing` relation for `:left` or `:right`.
Field channels first; then increasing signed parallel velocity and increasing
perpendicular basis order. Both characteristic maps here are *unscaled*.
"""
function scattering(e::Exterior, λ, face::Symbol)
    face in (:left, :right) || throw(ArgumentError("unknown matching face $face"))
    normal = face === :left ? -1 : 1
    A = exterior_generator(e, λ)
    S = schur(A)
    select = normal .* real.(S.values) .< 0
    h = length(select) ÷ 2
    count(select) == h || error("incorrect outgoing dimension: $(count(select)) not $h")
    ordschur!(S, select)
    stable = view(S.Z, :, 1:h)
    co = _characteristics(e, normal)
    ci = _characteristics(e, -normal)
    out = co * stable
    inc = ci * stable
    # The outgoing characteristic map and its adjoint are square. Solve
    # out' * R' = inc' on owned arrays, retaining diagonal and triangular cases.
    lhs = copy(adjoint(out))
    rhs = copy(adjoint(inc))
    if istril(lhs)
        if istriu(lhs)
            ldiv!(Diagonal(lhs), rhs)
        else
            ldiv!(LowerTriangular(lhs), rhs)
        end
    elseif istriu(lhs)
        ldiv!(UpperTriangular(lhs), rhs)
    else
        ldiv!(lu!(lhs), rhs)
    end
    R = copy(adjoint(rhs))
    rel = norm(R * out - inc) / max(norm(inc), eps())
    invres = norm(A * stable - stable * view(S.T, 1:h, 1:h)) / norm(A)
    isfinite(rel) && isfinite(invres) && max(rel, invres) < 1e-9 ||
        error("unresolved exterior scattering residuals: $rel, $invres")
    f = 1:(e.electrostatic ? 1 : 2)
    k = last(f)+1:h
    return (;
        reflection = R,
        ff = R[f, f],
        fk = R[f, k],
        kf = R[k, f],
        kk = R[k, k],
        co,
        ci,
        dimension = h,
        relation_residual = rel,
        invariance_residual = invres,
    )
end
