"""Joint optical/kinetic trace elimination and nonlinear poles of the finite P2 source."""
module TPSOpenModes

using LinearAlgebra

"""Lossless mirror followed, on the return path only, by a causal X delay.

`basis` is the *frozen* outgoing power basis of one face, columns (O,X).
Only its X line is retained. A network accepts joint (photon, particle) ports.
"""
struct XReturn
    x::NTuple{2,ComplexF64}
    reflection::Float64
    delay::Float64
    function XReturn(basis::AbstractMatrix, reflection::Real, delay::Real)
        size(basis) == (2, 2) && norm(basis' * basis - I) <= 1e-10 ||
            throw(ArgumentError("expected a unitary two-photon basis"))
        isfinite(reflection) && abs(reflection) <= 1 && isfinite(delay) && delay >= 0 ||
            throw(ArgumentError("expected passive real mirror and nonnegative delay"))
        x = normalize(ComplexF64.(basis[:, 2]))
        return new((first(x), last(x)), reflection, delay)
    end
end

function _factors(net::XReturn, λ, n)
    isfinite(λ) && real(λ) >= 0 || throw(ArgumentError("invalid Laplace frequency"))
    n >= 2 || throw(DimensionMismatch("missing photon ports"))
    p = zeros(ComplexF64, n, n)
    x = collect(net.x)
    p[1:2, 1:2] = x * x'
    r = net.reflection * p
    t = I + (sqrt(1 - net.reflection^2) - 1) * p
    delay = I + expm1(-λ * net.delay) * p
    return (; r, t, delay)
end

"""Map the joint outgoing state to the returning one. `R` is the *bare medium* map."""
function reflection(net::XReturn, R::AbstractMatrix, λ)
    n, m = size(R)
    n == m && all(isfinite, R) || throw(ArgumentError("invalid joint reflection matrix"))
    r, t, delay = _factors(net, λ, n)
    return delay * (r + t * R * ((I + r * R) \ t))
end

function _network_port_product(A::Matrix{T}, x::AbstractVector{S}) where {T,S}
    # Match promotion and real-strided input conversion from dense matvec.
    # The port output is always one-dimensional, including for view inputs.
    U = Base.promote_op(LinearAlgebra.matprod, T, S)
    input = x isa StridedVector{<:Real} && isconcretetype(U) ? convert(AbstractVector{U}, x) : x
    return mul!(Vector{U}(undef, size(A, 1)), A, input)
end

"""Trace both sides of the lossless network in power coordinates, not an escape rate."""
function network_power(net::XReturn, R::AbstractMatrix, λ, source_out::AbstractVector)
    n = length(source_out)
    n == size(R, 1) == size(R, 2) || throw(DimensionMismatch("incompatible ports"))
    all(isfinite, R) && all(isfinite, source_out) || throw(ArgumentError("nonfinite port"))
    r, t, delay = _factors(net, λ, n)
    medium_out = (I + r * R) \ _network_port_product(t, source_out)
    medium_in = R * medium_out
    mirror_in = _network_port_product(r, source_out) + t * medium_in
    source_in = delay * mirror_in
    γ = real(λ)
    transit = iszero(γ) ? net.delay : -expm1(-2γ * net.delay) / (2γ)
    stored = abs2(dot(collect(net.x), view(mirror_in, 1:2))) * transit
    # Measure incident power in at least the port precision. Squaring a narrow
    # or integer sample first can report a loss even for a transparent network.
    incident_power = sum(source_out) do a
        abs2(convert(promote_type(real(eltype(t)), typeof(a)), a))
    end
    source_flux = incident_power - sum(abs2, source_in)
    medium_flux = sum(abs2, medium_out) - sum(abs2, medium_in)
    defect = source_flux - medium_flux - 2γ * stored
    return (; source_in, medium_out, medium_in, source_flux, medium_flux, stored, defect)
end

"""Isometric expansion of a ± reflected current in an orthonormal Legendre DG basis."""
function current_projection(n::Integer, degree::Integer, parity::Integer)
    n > 0 && degree >= 0 && parity in (-1, 0, 1) || throw(ArgumentError("invalid grid/parity"))
    d = degree + 1
    m = n * d
    iszero(parity) && return Matrix{Float64}(I, 3m, 3m)
    iseven(n) || throw(ArgumentError("reduced grid requires even n"))
    p = zeros(3m, 3m ÷ 2)
    for (c, s) in enumerate((-1, 1, 1)), k = 0:(n÷2-1), l = 0:degree
        j = (c - 1) * (m ÷ 2) + k * d + l + 1
        p[(c-1)*m+k*d+l+1, j] = 1 / sqrt(2)
        p[(c-1)*m+(n-1-k)*d+l+1, j] = parity * s * (-1)^l / sqrt(2)
    end
    return p
end


"""Eliminate both face field and particle conditions in one solve at `λ`.

`G*P` maps reduced excess current to particular fields; `H` spans homogeneous
fields. Particles exit as `T*incoming + drive*field`. Each face supplies field
maps `g,h`, characteristics `ci,co` and its bare joint `medium` reflection.
Networks are per face (`nothing` for the unmodified physical exterior).
"""
function eliminate(λ, G, H, T, drive, faces, P, networks = (nothing, nothing))
    isfinite(λ) && real(λ) > 0 || throw(ArgumentError("retarded solve requires Re(λ)>0"))
    nk = size(T, 1)
    nh = size(H, 2)
    length(faces) == length(networks) == 2 && nh in (2, 4) && nk > 0 && iseven(nk) ||
        throw(DimensionMismatch("expected two matched joint faces"))
    nf = nh ÷ 2
    half = nk ÷ 2
    ng, nj = size(G)
    size(H, 1) == ng && size(P, 1) == nj && size(T) == (nk, nk) && size(drive) == (nk, ng) ||
        throw(DimensionMismatch("inconsistent volume/trace maps"))
    all(a -> all(isfinite, a), (G, H, P, T, drive)) || throw(ArgumentError("nonfinite volume map"))
    source = G * P
    pf = map(faces) do face
        size(face.g) == (nh, nj) &&
            size(face.h) == (nh, nh) &&
            size(face.ci) == size(face.co) == (nf, nh) &&
            size(face.medium) == (nf + half, nf + half) ||
            throw(DimensionMismatch("inconsistent face maps"))
        all(a -> all(isfinite, a), (face.g, face.h, face.ci, face.co, face.medium)) ||
            throw(ArgumentError("nonfinite face map"))
        return face.g * P
    end
    rhs = zeros(ComplexF64, nk + nh, size(P, 2))
    lhs = zeros(ComplexF64, nk + nh, nk + nh)
    for side = 1:2
        f = faces[side]
        net = networks[side]
        nf == 2 || isnothing(net) || throw(ArgumentError("photon mirror on Poisson port"))
        r = isnothing(net) ? f.medium : reflection(net, f.medium, λ)
        k = ((side-1)*half+1):(side*half)
        rows = ((side-1)*(nf+half)+1):(side*(nf+half))
        # Start with all incoming characteristics, subtract reflected outgoing
        # characteristics; no artificial outgoing-particle absorption.
        a = vcat(f.ci * pf[side], zeros(half, size(P, 2)))
        a -= r * vcat(f.co * pf[side], view(drive, k, :) * source)
        rhs[rows, :] = -a
        lhs[rows, 1:nh] =
            vcat(f.ci * f.h, zeros(half, nh)) - r * vcat(f.co * f.h, view(drive, k, :) * H)
        lhs[rows, nh+1:end] = -view(r, :, nf+1:nf+half) * view(T, k, :)
        for i = 1:half
            lhs[first(rows)+nf+i-1, nh+k[i]] += 1
        end
    end
    factors = lu(lhs)
    x = factors \ rhs
    relative = norm(lhs * x - rhs) / max(norm(rhs), eps(0.0))
    isfinite(relative) && relative <= 1e-9 || error("joint elimination residual $relative")
    homogeneous = x[1:nh, :]
    incoming = x[nh+1:end, :]
    field = source + H * homogeneous
    outgoing = T * incoming + drive * field
    fields = map((g, f) -> g + f.h * homogeneous, pf, faces)
    return (;
        field,
        incoming,
        outgoing,
        homogeneous,
        faces = fields,
        relative,
        logdet = logabsdet(factors),
    )
end

"""Projected current equation, with the auxiliary conductivity subtracted only once.

`kinetic` includes all interior populations driven by the field but *not* the
separately supplied incoming traces. Accepts one test current or many columns.
"""
function closure(current, field, incoming, kinetic, contact, Q)
    result = current - kinetic - Q * incoming + contact * field
    all(isfinite, result) || error("nonfinite current closure")
    return result
end

"""Bordered complex Broyden pole iteration on the *live* residual `action(λ,j)`.

`start_matrix` supplies a tangent approximation and (by default) a fresh SVD
gauge. It is never used to declare convergence. Every nonlinear trial,
including the displaced derivative probe, calls `action`. A fixed complex
gauge eliminates phase/scale. Failure to decrease or converge is an error.
"""
function solve_pole(
    action,
    λ0,
    start_matrix;
    current = nothing,
    tolerance = 2e-10,
    derivative_step = 2e-6,
    maxiter = 28,
    visit = _ -> nothing,
)
    n, m = size(start_matrix)
    n == m && n > 0 && all(isfinite, start_matrix) ||
        throw(ArgumentError("invalid starting matrix"))
    isfinite(λ0) &&
        real(λ0) > 0 &&
        isfinite(tolerance) &&
        tolerance > 0 &&
        isfinite(derivative_step) &&
        derivative_step > 0 &&
        maxiter >= 0 || throw(ArgumentError("invalid causal solver parameters"))
    x = isnothing(current) ? svd(start_matrix).V[:, end] : current
    x isa AbstractVector && length(x) == n || throw(ArgumentError("invalid gauge"))
    gauge = collect(eltype(x), x)
    0 < norm(gauge) < Inf || throw(ArgumentError("invalid gauge"))
    g = normalize(ComplexF64.(gauge))
    state = [g; complex(λ0)]
    function residual(v)
        applied = action(v[end], v[1:end-1])
        size(applied) == (n,) && all(isfinite, applied) || error("invalid live action")
        return [applied; dot(g, view(v, 1:n)) - 1]
    end
    y = residual(state)
    tangent = zeros(ComplexF64, n + 1, n + 1)
    tangent[1:n, 1:n] = start_matrix
    tangent[end, 1:n] = conj.(g)
    history = NamedTuple{
        (:iteration, :lambda, :relative, :damping),
        Tuple{Int,ComplexF64,Float64,Float64},
    }[]
    damping = 1.0
    for it = 0:maxiter
        ρ = norm(y) / norm(view(state, 1:n))
        push!(history, (; iteration = it, lambda = state[end], relative = ρ, damping))
        visit(last(history))
        if ρ <= tolerance
            return (; lambda = state[end], current = normalize(state[1:n]), history)
        end
        it == maxiter && break
        if it == 0
            shifted = copy(state)
            shifted[end] += derivative_step
            tangent[1:n, end] = ((residual(shifted)-y)/derivative_step)[1:n]
        end
        step = tangent \ -y
        accepted = false
        for k = 0:8
            damping = 2.0^-k
            Δ = damping * step
            trial = state + Δ
            real(trial[end]) > 0 || continue
            trial_y = residual(trial)
            norm(trial_y) < norm(y) || continue
            # Good Broyden secant update: exact along the accepted displacement.
            tangent += ((trial_y - y - tangent * Δ) / sum(abs2, Δ)) * Δ'
            state, y, accepted = trial, trial_y, true
            break
        end
        accepted ||
            error("no decreasing causal pole step at iteration $it (λ=$(state[end]), residual=$ρ)")
    end
    error("no certified pole after $maxiter iterations; residual=$(last(history).relative)")
end

include("tps_open_modes_green.jl")

end # module
