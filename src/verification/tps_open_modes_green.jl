# Auxiliary cold-medium Green lift. Physical warm particle and optical
# boundaries are imposed separately; this constant medium is not a termination.
using ..TPSOnset: LegendreRule

function _system(λ::Number, ky::Real, density::Real, Ω::Real, es::Bool)
    λ = λ isa Real ? Float64(λ)::Float64 : ComplexF64(λ)::ComplexF64
    ky, density, Ω = Float64(ky)::Float64, Float64(density)::Float64, Float64(Ω)::Float64
    isfinite(λ) && real(λ) > 0 && all(isfinite, (ky, density, Ω)) && density >= 0 ||
        throw(ArgumentError("invalid cold auxiliary medium"))
    d = density / (λ^2 + Ω^2)
    σ = [density/λ 0 0; 0 d*λ -d*Ω; 0 d*Ω d*λ]
    εx, εy = λ + σ[1, 1], λ + σ[2, 2]
    if es
        A = [0 -1/εx; -ky^2*εy 0]
        S = [1/εx 0 0; 0 -im*ky 0]
        W = zeros(ComplexF64, 5, 2)
        W[1, 2], W[2, 1] = 1 / εx, -im * ky
    else
        A = [0 0 0 -(λ + ky^2 / εx); 0 0 λ 0; d*Ω εy+ky^2/λ 0 0; -εy d*Ω 0 0]
        S = [-im*ky/εx 0 0; 0 0 0; 0 0 1; 0 -1 0]
        W = zeros(ComplexF64, 5, 4)
        W[2:5, :] = Matrix{Float64}(I, 4, 4)
        W[1, 4] = im * ky / εx
    end
    modes = eigen(A)
    count(<(0), real.(modes.values)) == size(A, 1) ÷ 2 && all(!iszero, real.(modes.values)) ||
        error("degenerate auxiliary spatial split at $λ")
    return (; σ, εx, A, S, W, a = modes.values, V = modes.vectors, U = inv(modes.vectors))
end

function _legendre(nodes, degree, dx)
    p = ones(Float64, length(nodes), degree + 1)
    degree >= 1 && (p[:, 2] = nodes)
    for k = 2:degree
        p[:, k+1] = ((2k - 1) .* nodes .* p[:, k] - (k - 1) .* p[:, k-1]) / k
    end
    return p .* transpose(sqrt.((2 .* (0:degree) .+ 1) ./ dx))
end

# Continuous retarded integral of each source basis function in *one* cell,
# from the appropriate upwind edge to x. Integrating the triangular diagonal
# separately avoids assigning a side to the discontinuous Green kernel at x=y.
function _cell_integrals(a, s, x, dx, degree, q)
    b = zeros(ComplexF64, length(x), degree + 1)
    for (i, point) in enumerate(x)
        Δ = point + s * dx / 2
        y = -s * dx / 2 .+ (Δ / 2) .* (q.x .+ 1)
        w = (Δ / 2) .* q.w .* exp.(a .* (point .- y))
        b[i, :] = transpose(_legendre(2 .* y ./ dx, degree, dx)) * w
    end
    return b
end

"""Particular and homogeneous current-to-field maps for the auxiliary EM/ES medium.

Component-major local orthonormal DG; homogeneous coordinates are the physical
field state at x=0. Built at the requested Laplace frequency, with causal
exponentials integrated over split Legendre cells (not interpolation of poles).
"""
function green_maps(
    λ,
    n::Int,
    degree::Int,
    length_x;
    es = false,
    ky = 0.35,
    density = 0.002,
    omega_c = 1.5,
    order = max(24, 2degree + 8),
)
    n > 0 && degree >= 0 && isfinite(length_x) && length_x > 0 && order > degree ||
        throw(ArgumentError("invalid Green projection grid"))
    sys = _system(λ, ky, density, omega_c, es)
    q = LegendreRule(order)
    dx, d = length_x / n, degree + 1
    m = n * d
    x = dx / 2 .* q.x
    w = dx / 2 .* q.w
    B = _legendre(q.x, degree, dx)
    mid = dx .* ((1:n) .- (n + 1) / 2)
    G = zeros(ComplexF64, 5m, 3m)
    H = zeros(ComplexF64, 5m, length(sys.a))
    gf = ntuple(_ -> zeros(ComplexF64, length(sys.a), 3m), 2)
    for (j, a) in enumerate(sys.a)
        side = real(a) < 0 ? 1 : -1
        dest = side == 1 ? 2 : 1
        plus, minus = (B' * (w .* exp.(sgn * a .* x)) for sgn in (1, -1))
        diagonal = B' * (w .* _cell_integrals(a, side, x, dx, degree, q))
        C = zeros(ComplexF64, m, m)
        for cell = 1:n, origin = 1:n
            side * (cell - origin) < 0 && continue
            rr = (cell-1)*d+1:cell*d
            cc = (origin-1)*d+1:origin*d
            C[rr, cc] =
                cell == origin ? diagonal :
                side * exp(a * (cell - origin) * dx) * plus * transpose(minus)
        end
        field = sys.W * sys.V[:, j]
        drive = transpose(sys.U[j, :]) * sys.S
        coeff = field * drive
        for obs = 1:5, src = 1:3
            G[(obs-1)*m+1:obs*m, (src-1)*m+1:src*m] .+= coeff[obs, src] .* C
        end
        obs_moment = kron(exp.(a .* mid), plus)
        H .+= kron(field, obs_moment) * transpose(sys.U[j, :])
        face_moment = kron(exp.(a .* (side * length_x / 2 .- mid)), minus)
        gf[dest] .+= side .* (sys.V[:, j] * kron(drive, transpose(face_moment)))
    end
    id = Matrix{Float64}(I, m, m)
    G[1:m, 1:m] .-= id / sys.εx
    contact = zeros(ComplexF64, 3m, 5m)
    contact[:, 1:3m] = kron(sys.σ, id)
    faces = ntuple(i -> (; g = gf[i], h = exp(sys.A * ((i == 1 ? -1 : 1) * length_x / 2))), 2)
    all(a -> all(isfinite, a), (G, H, contact, gf..., faces[1].h, faces[2].h)) ||
        error("unresolved auxiliary field lift at $λ")
    return (; G, H, contact, faces)
end

"""Direct EM work/energy from a solved excess current and its two tangential traces.

Sweep each spatial exponent in its decaying direction. This independent
pointwise reconstruction retains Bx and intra-cell fields lost on projection.
No modal-growth or loss estimate is used to obtain the electromagnetic flux.
"""
function electromagnetic_budget(
    λ,
    current,
    tangents,
    n::Int,
    degree::Int,
    length_x;
    ky = 0.35,
    density = 0.002,
    omega_c = 1.5,
    order = 36,
)
    n > 0 && degree >= 0 && isfinite(length_x) && length_x > 0 && order > degree ||
        throw(ArgumentError("invalid energy integration grid"))
    d, dx = degree + 1, length_x / n
    m = n * d
    length(current) == 3m && length(tangents) == 2 && all(t -> length(t) == 4, tangents) ||
        throw(DimensionMismatch("expected full current and both EM tangents"))
    all(a -> all(isfinite, a), (current, tangents...)) || throw(ArgumentError("nonfinite state"))
    q = LegendreRule(order)
    sys = _system(λ, ky, density, omega_c, false)
    x, w = q.x .* (dx / 2), q.w .* (dx / 2)
    B = _legendre(q.x, degree, dx)
    jc = reshape(current, d, n, 3)
    tangent = zeros(ComplexF64, order, n, 4)
    mismatch = 0.0
    for (j, a) in enumerate(sys.a)
        s = real(a) < 0 ? 1 : -1
        start, stop = s == 1 ? tangents : reverse(tangents)
        drive = vec(transpose(sys.U[j, :]) * sys.S)
        entry = transpose(sys.U[j, :]) * start
        moments = _cell_integrals(a, s, [x; s * dx / 2], dx, degree, q)
        for cell in (s == 1 ? (1:n) : (n:-1:1))
            forced = moments * (jc[:, cell, :] * drive)
            channel = exp.(a .* (x .+ s * dx / 2)) .* entry + forced[1:end-1]
            tangent[:, cell, :] .+= channel * transpose(sys.V[:, j])
            entry = exp(s * a * dx) * entry + forced[end]
        end
        mismatch = max(mismatch, abs(entry - transpose(sys.U[j, :]) * stop))
    end
    coeff = zeros(ComplexF64, d, n, 5)
    energy, work = 0.0, 0.0
    for cell = 1:n
        jj = B * jc[:, cell, :]
        f = hcat((im * ky .* tangent[:, cell, 4] - jj[:, 1]) ./ sys.εx, tangent[:, cell, :])
        bx = (-im * ky / λ) .* f[:, 3]
        coeff[:, cell, :] = B' * (w .* f)
        energy += dot(w, vec(sum(abs2, f; dims = 2)) + abs2.(bx)) / 4
        jp = jj + f[:, 1:3] * transpose(sys.σ)
        work += real(dot(w .* f[:, 1:3], jp)) / 2
    end
    flux = sum(
        ((side == 1 ? -0.5 : 0.5) * real(y[1] * conj(y[4]) - y[2] * conj(y[3]))) for
        (side, y) in enumerate(tangents)
    )
    return (;
        energy,
        represented_work = work,
        flux,
        coefficients = vec(coeff),
        mismatch,
        balance = 2real(λ) * energy + flux + work,
    )
end
