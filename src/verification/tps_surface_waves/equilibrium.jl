export velocity_distribution, tensor_moment, surface_coefficients

_gauss(v, u, s) = exp(-0.5 * ((v - u) / s)^2) / (sqrt(2π) * s)

"""
    velocity_distribution(f, vx, vy)

`joint[i,j]` is f_xy at (vx[i], vy[j]), integrated over v_z. The marginals are
probability densities. `current[i]` is ∫v_y f_xy dv_y, **not** the conditional
mean or the electric current. It is signed even when the net flux vanishes.
"""
function velocity_distribution(
    f::MatchedFamily,
    vx::AbstractVector{<:Real},
    vy::AbstractVector{<:Real},
)
    x, y = collect(Float64, vx), collect(Float64, vy)
    for grid in (x, y)
        !isempty(grid) && all(isfinite, grid) ||
            throw(ArgumentError("need finite nonempty velocity axes"))
    end
    joint = zeros(length(x), length(y))
    normal, parallel, current = zeros(length(x)), zeros(length(y)), zeros(length(x))
    sy = sqrt(1 - f.U^2)
    for (w, u, sx) in ES._populations(f)
        gx, gy = _gauss.(x, 0.0, sx), _gauss.(y, u, sy)
        normal .+= w .* gx
        parallel .+= w .* gy
        current .+= (w * u) .* gx
        joint .+= w .* gx .* transpose(gy)
    end
    return (; joint, normal, parallel, current)
end

# Gaussian raw moments by integration by parts, including non-central powers.
function _moment(n, u, variance)
    m, prev = 1.0, 0.0
    for j = 1:n
        m, prev = u * m + (j - 1) * variance * prev, m
    end
    return m
end

"""Full 3V raw moment ⟨v_x^a v_y^b v_z^c⟩ of the positive binomial equilibrium."""
function tensor_moment(f::MatchedFamily, a::Int, b::Int, c::Int)
    min(a, b, c) >= 0 || throw(ArgumentError("negative moment index"))
    (isodd(a) || isodd(c)) && return 0.0
    val = sum(ES._populations(f)) do (w, u, sx)
        w * _moment(a, 0.0, sx^2) * _moment(b, u, 1 - f.U^2) * _moment(c, 0.0, sx^2)
    end
    isfinite(val) || error("unrepresentable moment")
    return val
end

# For q→0, the separate cold inverse dielectric is O(1), but its difference from
# the warm one is O(q²). Subtract the cold kernel *inside* the time quadrature
# with expm1. The common rotated ray makes both cold and warm kernels decay.
function _subtracted_response(q, sx, omega, r)
    ray = ES._ROT
    L = ES._TAIL * ray / real(im * omega * ray)
    chi, slope = 0.0im, 0.0im
    for (x, w) in zip(r.x, r.w)
        t = L * x
        term = w * t * exp(-im * omega * t) * expm1(-(q * sx * t)^2 / 2)
        chi += term
        slope -= im * t * term
    end
    return chi * L, slope * L
end

function _coefficients(f, omega, nq, nt)
    normal, times = ES._rule(nq), ES._rule(nt)
    eb = 1 - inv(omega^2)
    pops = ES._populations(f)
    A0, A1 = 0.0im, 0.0im
    # q=x/(1-x) gives dq/q² = dx/x². No hand-specified tail cutoff.
    for (x, w) in zip(normal.x, normal.w)
        q = x / (1 - x)
        de, num = 0.0im, 0.0im
        for (weight, u, sx) in pops
            if q * sx < 0.05 * abs(omega)
                dchi, dslope = _subtracted_response(q, sx, omega, times)
            else
                chi, slope = ES._response(omega, q * sx, times)
                dchi, dslope = chi + inv(omega^2), slope - 2 / omega^3
            end
            de += weight * dchi
            num += weight * u * dslope # zero net drift cancels cold part
        end
        e = eb + de
        A0 -= w / x^2 * de / (eb * e)
        A1 += w / x^2 * num / e^2
    end
    return (A0 = 2 / π * A0, A1 = 2 / π * A1)
end

"""
    surface_coefficients(f; omega=1/sqrt(2), nq=96, nt=64)

Coefficients of the |k| and k|k| terms of the electrostatic surface denominator.
Integrates the zero-k susceptibility and its weighted frequency derivative, not a
fit to finite-k roots. Supports positive real frequency (except the cold bulk
zero) and the negative imaginary frequency axis. Returns two independent orders;
throws if doubling changes either integral by more than 2e-8.
"""
function surface_coefficients(
    f::MatchedFamily;
    omega::Number = inv(sqrt(2.0)),
    nq::Int = 96,
    nt::Int = 64,
)
    z = ES._frequency(omega)
    (isreal(z) && real(z) > 0 && real(z) != 1 || real(z) == 0 && imag(z) < 0) ||
        throw(ArgumentError("unsupported coefficient frequency"))
    coarse = _coefficients(f, z, nq, nt)
    fine = _coefficients(f, z, 2nq, 2nt)
    shift = max(abs(fine.A0 - coarse.A0), abs(fine.A1 - coarse.A1))
    shift < 2e-8 || error("coefficient quadrature unresolved: Δ=$shift, ω=$z")
    return (; fine..., coarse, refinement = shift)
end
