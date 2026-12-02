export maxwell_tensor, bulk_modes, maxwell_surface_pole, mobile_ion_surface_pole

# Fried-Conte response in the exp(-iωt) convention used *inside* the bulk EM
# solver. F=1+zZ, F' from the Gaussian Laplace integral, without subtracting
# nearly equal numbers at large phase speed. For the asymptotic sector use
# integrated Gaussian even moments (not coefficients estimated from roots).
function _fried_conte(z, r)
    if abs(z) >= 16 && (imag(z) >= 0 || real(z^2) > 100)
        term = -0.5 / z^2
        F = term
        Fp = -2term / z
        for j = 2:14
            term *= (2j - 1) / (2z^2)
            F += term
            Fp -= 2j * term / z
            abs(term) <= eps(Float64) * abs(F) / 32 && break
        end
        return F, Fp
    end
    # Rotate toward the exponentially decreasing side for either sign of Re z.
    # The quadratic envelope always decays; allow modest growth of the linear
    # term on the continued side, but never return an overflow/aliased integral.
    ray = real(z) == 0 ? 1 + 0im : cis(copysign(π / 6, real(z)))
    a = imag(z * ray)
    b = real(ray^2) / 4
    disc = hypot(a, sqrt(4b * ES._TAIL))
    len = a >= 0 ? 2ES._TAIL / (disc + a) : (disc - a) / (2b)
    L = ray * len
    lin = im * z * L
    quad = -L^2 / 4
    abs(lin) + abs(quad) <= 3length(r.x) ||
        throw(DomainError(z, "continued Gaussian under-resolved; increase nt"))
    F, Fp = 0.0im, 0.0im
    for (x, w) in zip(r.x, r.w)
        v = w * x * exp(x * (lin + x * quad))
        F += v
        Fp += x * v
    end
    return L^2 / 2 * F, im * L^3 / 2 * Fp
end

# Project first into orthonormal L=(a,b,0), T=(b,-a,0), Z. Conditioning
# a Gaussian on v_L leaves a transverse mean u_T+h(v_L-u_L) and variance G.
# Store K² ε_LL and K M_LT/ω: neither divides by ω at a static marginal.
function _geometry(f, a, b)
    sy2 = 1 - f.U^2
    return map(ES._populations(f)) do (w, u, sx)
        sx2 = sx^2
        var = a^2 * sx2 + b^2 * sy2
        width = sqrt(2var)
        return (;
            w,
            ul = b * u,
            ut = -a * u,
            width,
            h = a * b * (sx2 - sy2) / var,
            G = sx2 * sy2 / var,
            sx2,
        )
    end
end

function _blocks(g, K, omega, c, mu, tr, r)
    E, O, T, C = complex(K^2), 0.0im, 0.0im, 0.0im
    v = omega / K
    for p in g
        width = p.width
        z = (v - p.ul) / width
        F, Fp = _fried_conte(z, r)
        u, h = p.ut, p.h
        s = p.w / width^2
        E += 2s * F
        C += s * (2u * F - width * h * Fp)
        T += s * (2 * (p.G + u^2) * F - 2width * u * h * Fp - width^2 * h^2 * (F + z * Fp))
        O += 2s * p.sx2 * F
    end
    if !iszero(mu)
        Fi = first(_fried_conte(v / sqrt(2mu * tr), r))
        E += Fi / tr
        T += mu * Fi
        O += mu * Fi
    end
    vacuum = omega^2 - 1 - mu - (c * K)^2
    T += vacuum
    O += vacuum
    hybrid = E * T - C^2
    all(isfinite, (E, T, O, C, hybrid)) || error("nonfinite Maxwell tensor")
    return (; E, T, O, C, hybrid)
end

function _em_inputs(K, theta, c, mu, tr)
    all(isfinite, (K, theta, c, mu, tr)) && K > 0 && c > 0 && mu >= 0 && tr > 0 ||
        throw(ArgumentError("invalid Maxwell parameters"))
    floatmin(Float64) <= Float64(K)^2 <= floatmax(Float64) ||
        throw(ArgumentError("K² not representable in the scaled Maxwell tensor"))
end

"""
    maxwell_tensor(f,K,theta,omega; c=400,mu=1/73440,Ti_Te=1/3,nt=64)

Full normalized Maxwell–Vlasov wave matrix in (longitudinal, in-plane
transverse, out-of-plane) basis. θ is from the +y drift axis towards +x
(normal), in radians. Here exp(−iωt) means **positive Im ω is growth**.
Set mu=0 for immobile ions. σ_i²=mu*Ti_Te. This is not a scalar-ε model.
"""
function maxwell_tensor(
    f::MatchedFamily,
    K::Real,
    theta::Real,
    omega::Number;
    c::Real = 400.0,
    mu::Real = 1 / 73440.0,
    Ti_Te::Real = 1 / 3,
    nt::Int = 64,
)
    _em_inputs(K, theta, c, mu, Ti_Te)
    om = ES._frequency(omega)
    b = _blocks(_geometry(f, sincos(theta)...), K, om, c, mu, Ti_Te, ES._rule(nt))
    v = om / K
    matrix = [v^2*b.E v*b.C 0; v*b.C b.T 0; 0 0 b.O]
    all(isfinite, matrix) || error("unrepresentable Maxwell wave matrix at ω=$om, K=$K")
    return matrix
end

"""Ordinary eigenvalue and K² det(M_LT)/ω², analytically regular at ω=0. Bulk sign convention."""
function bulk_modes(
    f::MatchedFamily,
    K::Real,
    theta::Real,
    omega::Number;
    c::Real = 400.0,
    mu::Real = 1 / 73440.0,
    Ti_Te::Real = 1 / 3,
    nt::Int = 64,
)
    _em_inputs(K, theta, c, mu, Ti_Te)
    b = _blocks(_geometry(f, sincos(theta)...), K, ES._frequency(omega), c, mu, Ti_Te, ES._rule(nt))
    return (ordinary = b.O, hybrid = b.hybrid)
end

# For the nonrelativistic surface branch apply the specular boundary operator
# *after* inverting the full tensor. Public surface frequencies have +iωt.
function _em_denominator(f, k, c, mu, tr, nq, nt, retarded)
    normal = ES._normal_rule(k, nq)
    times = ES._rule(nt)
    if mu > 0 && inv(sqrt(mu * tr)) > max(1.0, abs(k))
        # The electron tail map resolves q~1, not q~1/σ_i where the cold ion
        # response turns kinetic. Split the tail at that *physical* scale.
        Q = max(1.0, abs(k))
        Qi = inv(sqrt(mu * tr))
        keep = normal.q .< Q
        qv, wv = normal.q[keep], normal.w[keep]
        rule = ES._rule(nq)
        npan = ceil(Int, log(Qi / Q) / log(16))
        width = log(Qi / Q) / npan
        for j = 1:npan, (x, w) in zip(rule.x, rule.w)
            q = Q * exp(width * (j - 1 + x))
            h = abs(k) / q
            push!(qv, q)
            push!(wv, 2 / π * w * width * h / (1 + h^2))
        end
        for (x, w) in zip(rule.x, rule.w)
            push!(qv, Qi / x)
            push!(wv, 2 / π * w * (abs(k) / Qi) / (1 + (k * x / Qi)^2))
        end
        normal = (q = qv, w = wv)
    end
    nodes = map(normal.q, normal.w) do q, w
        K = hypot(q, k)
        a = q / K
        b = k / K
        (; g = _geometry(f, a, b), K, a, b, w)
    end
    function denominator(surface_omega)
        om = conj(surface_omega)
        kvac = retarded ? sqrt(complex(k^2 - (om / c)^2)) : abs(k)
        real(kvac) > 0 || throw(DomainError(kvac, "non-evanescent vacuum field"))
        I = 0.0im
        for n in nodes
            B = _blocks(n.g, n.K, om, c, mu, tr, times)
            if retarded
                v = om / n.K
                # Projected inverse M_yy in (L,T). Bilinear projection, not
                # Hermitian conjugation of a Landau-continued complex matrix.
                projected =
                    (n.b^2 * B.T + 2n.a * n.b * v * B.C + n.a^2 * v^2 * B.E) / (v^2 * B.hybrid)
                I += n.w * n.K^2 * projected
            else
                I += n.w * n.K^2 / B.E
            end
        end
        result = retarded ? 1 + om^2 / (abs(k) * kvac) * I : 1 + I
        isfinite(result) || error("singular specular Maxwell integral")
        return conj(result)
    end
end

function _analytic_root(eq, z; tol = 2e-13)
    for i = 1:25
        y = eq(z)
        abs(y) < tol && return (omega = z, residual = abs(y))
        h = 2e-6 * (1 + abs(z))
        deriv = (eq(z + h) - eq(z - h)) / (2h)
        isfinite(deriv) && abs(deriv) > 0 || error("singular nonlinear eigenvalue derivative")
        z -= y / deriv
    end
    error("unresolved nonlinear eigenvalue $z, residual=$(abs(eq(z)))")
end

function _em_surface_pole(f, k, c, mu, tr, nq, nt, retarded)
    kv = ES._finite_k(k)
    _em_inputs(abs(kv), 0.0, c, mu, tr)
    seed = complex(inv(sqrt(2.0)))
    solve(n, m) = _analytic_root(_em_denominator(f, kv, c, mu, tr, n, m, retarded), seed)
    coarse, fine = solve(nq, nt), solve(2nq, 2nt)
    shift = abs(coarse.omega - fine.omega)
    shift < 1e-10 && real(fine.omega) > 0 && imag(fine.omega) > 0 ||
        error("unresolved damped surface branch at k=$k: Δ=$shift")
    return (; fine..., coarse, refinement = shift)
end

"""Specular TM pole including full electromagnetic retardation; **positive** Im ω is damping. Doubles both q and ballistic quadrature orders."""
function maxwell_surface_pole(
    f::MatchedFamily,
    k::Real;
    c::Real = 400.0,
    nq::Int = 32,
    nt::Int = 64,
)
    return _em_surface_pole(f, k, c, 0.0, 1 / 3, nq, nt, true)
end

"""Electrostatic surface pole with kinetic ions; use mu=0 for the fixed-background limit."""
function mobile_ion_surface_pole(
    f::MatchedFamily,
    k::Real;
    mu::Real = 1 / 73440.0,
    Ti_Te::Real = 1 / 3,
    nq::Int = 48,
    nt::Int = 64,
)
    return _em_surface_pole(f, k, 400.0, mu, Ti_Te, nq, nt, false)
end
