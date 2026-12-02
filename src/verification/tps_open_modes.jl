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
        return new(Tuple(normalize(ComplexF64.(basis[:, 2]))), reflection, delay)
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

"""Trace both sides of the lossless network in power coordinates, not an escape rate."""
function network_power(net::XReturn, R::AbstractMatrix, λ, source_out::AbstractVector)
    n = length(source_out)
    n == size(R, 1) == size(R, 2) || throw(DimensionMismatch("incompatible ports"))
    all(isfinite, R) && all(isfinite, source_out) || throw(ArgumentError("nonfinite port"))
    r, t, delay = _factors(net, λ, n)
    medium_out = (I + r * R) \ (t * source_out)
    medium_in = R * medium_out
    mirror_in = r * source_out + t * medium_in
    source_in = delay * mirror_in
    γ = real(λ)
    transit = iszero(γ) ? net.delay : -expm1(-2γ * net.delay) / (2γ)
    stored = abs2(dot(collect(net.x), view(mirror_in, 1:2))) * transit
    source_flux = sum(abs2, source_out) - sum(abs2, source_in)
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
    for (c, s) in enumerate((-1, 1, 1)), k in 0:(n÷2-1), l in 0:degree
        j = (c - 1) * (m ÷ 2) + k * d + l + 1
        p[(c-1)*m+k*d+l+1, j] = 1 / sqrt(2)
        p[(c-1)*m+(n-1-k)*d+l+1, j] = parity * s * (-1)^l / sqrt(2)
    end
    return p
end

end # module
