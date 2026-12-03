export reflection_spectrum, spectral_peak, longitudinal_pole

function _loss_function(f, k, nq, nt, eta)
    kv = ES._finite_k(k)
    isfinite(eta) && eta > 0 || throw(ArgumentError("eta must be positive"))
    pops, sy = ES._populations(f), kv * sqrt(1 - f.U^2)
    normal, time = ES._normal_rule(kv, nq), ES._rule(nt)
    function loss(omega)
        isfinite(omega) && omega > 0 || throw(ArgumentError("need a positive finite frequency"))
        d = first(ES._denominator(pops, sy, kv, complex(omega, -eta), normal, time))
        l = -imag(2 / d - 1)
        isfinite(l) || error("singular reflection coefficient")
        return l
    end
end

"""Retarded real-frequency loss −Im(2/D−1), sampled at ω−iη on the supplied axis."""
function reflection_spectrum(
    f::MatchedFamily,
    k::Real,
    omega::AbstractVector{<:Real};
    nq::Int = 48,
    nt::Int = 96,
    eta::Real = 1e-9,
)
    isempty(omega) && throw(ArgumentError("empty frequency axis"))
    return map(_loss_function(f, k, nq, nt, eta), omega)
end

# Checked interval refinements for one bracketed maximum / sign change. Used
# on computed response functions; never interpolate an output root from data.
function _maximum_at(f, left, right; xtol = 1e-13)
    g = (sqrt(5.0) - 1) / 2
    x1, x2 = right - g * (right - left), left + g * (right - left)
    y1, y2 = f(x1), f(x2)
    for i = 1:150
        isfinite(y1) && isfinite(y2) || error("nonfinite maximum objective")
        right - left <= xtol && return y1 > y2 ? x1 : x2
        if y1 < y2
            left, x1, y1 = x1, x2, y2
            x2 = left + g * (right - left)
            y2 = f(x2)
        else
            right, x2, y2 = x2, x1, y1
            x1 = right - g * (right - left)
            y1 = f(x1)
        end
    end
    error("maximum bracket did not converge")
end

function _zero_between(f, left, right; xtol = 1e-14)
    yl, yr = f(left), f(right)
    isfinite(yl) && isfinite(yr) && signbit(yl) != signbit(yr) || error("zero not bracketed")
    for i = 1:150
        mid = (left + right) / 2
        ym = f(mid)
        isfinite(ym) || error("nonfinite bracket residual")
        (right - left <= xtol || ym == 0) && return mid
        if signbit(ym) == signbit(yl)
            left, yl = mid, ym
        else
            right = mid
        end
    end
    error("zero bracket did not converge")
end

"""Main surface loss peak and solved half-height endpoints, in the paper's frequency band."""
function spectral_peak(f::MatchedFamily, k::Real; nq::Int = 48, nt::Int = 96, eta::Real = 1e-9)
    loss = _loss_function(f, k, nq, nt, eta)
    frequency = _maximum_at(loss, 0.65, 1.0)
    height = loss(frequency)
    height > max(loss(0.65), loss(1.0), 0) || error("no interior loss peak")
    h(w) = loss(w) - height / 2
    lo, hi = _zero_between(h, 0.5, frequency), _zero_between(h, frequency, 1.2)
    return (; frequency, height, lo, hi, fwhm = hi - lo)
end

"""
    longitudinal_pole(f, q, k; nt=64)

Solve the projected electrostatic dielectric for the root connected to ω=1,
at nonzero total K. `k` is signed and the propagation angle need not be axial.
Returns a complex root and a doubled-order check. Exponentially small bulk damping
is not distinguishable from roundoff by this quadrature.
"""
function longitudinal_pole(f::MatchedFamily, q::Real, k::Real; nt::Int = 64)
    qv, kv = ES._finite_k(q), ES._finite_k(k)
    K = hypot(qv, kv)
    K > 0 || throw(ArgumentError("use the cold limit at K=0"))
    pops, sy = ES._populations(f), kv * sqrt(1 - f.U^2)
    function solve(n)
        time = ES._rule(n)
        z = complex(sqrt(1 + 3K^2))
        for i = 1:25
            e, de = ES._dielectric(pops, sy, qv, kv, z, time)
            abs(e) < 4e-15 && real(z) > 0 && return (omega = z, residual = abs(e))
            iszero(de) && error("zero dielectric slope at $z")
            z -= e / de
        end
        error("bulk Langmuir pole unresolved at q=$q, k=$k")
    end
    coarse, fine = solve(nt), solve(2nt)
    shift = abs(fine.omega - coarse.omega)
    shift <= 1e-12 || error("bulk pole resolution: Δ=$shift")
    return (; fine..., coarse, refinement = shift)
end
