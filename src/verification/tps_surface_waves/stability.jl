export bulk_contour, detected_branch, perpendicular_cutoff, penrose_minima

# Argument principle on a closed polygon, simultaneously for the ordinary and
# coupled eigenmodes. Midpoint curvature catches near-tangencies not visible in
# net endpoint phase. Also integrate z d(log D) to seed an isolated zero from
# the dispersion operator alone, without reading a root catalog.
function _count_modes(eval, path; angle_tol = 0.11)
    first(path) == last(path) || throw(ArgumentError("open argument-principle contour"))
    winding = zeros(2)
    firstmoment = zeros(ComplexF64, 2)
    floors = fill(Inf, 2)
    maxstep = 0.0
    samples = 0
    function visit(x, y, vx, vy, depth)
        mid = (x + y) / 2
        vm = eval(mid)
        split = false
        for j = 1:2
            l, m, r = vx[j], vm[j], vy[j]
            lo, hi = angle(m / l), angle(r / m)
            all(isfinite, (lo, hi)) && min(abs(l), abs(m), abs(r)) > 0 ||
                error("zero or nonfinite value on bulk contour")
            if max(abs(lo), abs(hi)) > angle_tol || abs(m - (l + r) / 2) > 0.2abs(m)
                split = true
                break
            end
        end
        if split
            depth < 36 || error("unresolved near-zero bulk contour at $mid")
            visit(x, mid, vx, vm, depth + 1)
            visit(mid, y, vm, vy, depth + 1)
        else
            for j = 1:2
                l, m, r = vx[j], vm[j], vy[j]
                lo, hi = angle(m / l), angle(r / m)
                floors[j] = min(floors[j], abs(l), abs(m), abs(r))
                maxstep = max(maxstep, abs(lo), abs(hi))
                winding[j] += lo + hi
                firstmoment[j] +=
                    (x + mid) / 2 * complex(log(abs(m) / abs(l)), lo) +
                    (mid + y) / 2 * complex(log(abs(r) / abs(m)), hi)
            end
            samples += 2
        end
        return nothing
    end
    old = eval(first(path))
    for i = 2:length(path)
        val = eval(path[i])
        visit(path[i-1], path[i], old, val, 0)
        old = val
    end
    winding ./= 2π
    firstmoment ./= (2π * im)
    all(abs.(winding .- round.(winding)) .< 1e-8) && all(winding .> -0.1) ||
        error("unresolved argument count: $winding")
    return (;
        ordinary = winding[1],
        hybrid = winding[2],
        ordinary_moment = firstmoment[1],
        hybrid_moment = firstmoment[2],
        min_ordinary = floors[1],
        min_hybrid = floors[2],
        maxstep,
        samples,
    )
end

function _mode_evaluator(f, K, theta, c, mu, tr, nt)
    _em_inputs(K, theta, c, mu, tr)
    g = _geometry(f, sincos(theta)...)
    r = ES._rule(nt)
    return function (om)
        d = _blocks(g, K, om, c, mu, tr, r)
        return d.O, d.hybrid
    end
end

"""
    bulk_contour(f,K,theta; c=400,mu=1/73440,Ti_Te=1/3,eta=1e-6,dense=false,nt=64)

Count ordinary/hybrid zeros on a sampled upper half-disk with lower edge Im ω=η
and radius 4√(1+(cK)²). Dense adds base abscissae and tightens adaptive phase
resolution. A finite set of such counts is **not** a global stability bound.
"""
function bulk_contour(
    f::MatchedFamily,
    K::Real,
    theta::Real;
    c::Real = 400.0,
    mu::Real = 1 / 73440.0,
    Ti_Te::Real = 1 / 3,
    eta::Real = 1e-6,
    dense::Bool = false,
    nt::Int = 64,
)
    isfinite(eta) && eta > 0 || throw(ArgumentError("positive finite contour height required"))
    eq = _mode_evaluator(f, K, theta, c, mu, Ti_Te, nt)
    n = dense ? 2 : 1
    phot = hypot(1.0, c * K)
    R = 4phot
    x = sort!(
        unique!(
            vcat(
                [0.0, R],
                collect(logrange(1e-7, R; length = 128n)),
                collect(range(0, min(2.0, R); length = 181n)),
                collect(range(0, min(8K, R); length = 121n)),
                [center + h for center in (1.0, phot) for h in range(-0.22, 0.22; length = 61n)],
            ),
        ),
    )
    filter!(v -> 0 <= v <= R, x)
    path = complex.(vcat(-reverse(x[2:end]), x), eta)
    append!(path, [R * cispi(j / (200n)) + im * eta for j = 1:200n-1])
    push!(path, path[1])
    return (; R, _count_modes(eq, path; angle_tol = dense ? 0.065 : 0.11)...)
end

function _rectangle(left, right, bottom, top, n)
    verts = complex.([left, right, right, left, left], [bottom, bottom, top, top, bottom])
    path = ComplexF64[]
    for j = 1:4
        append!(path, range(verts[j], verts[j+1]; length = n + 1)[1:end-1])
    end
    push!(path, first(path))
    return path
end

"""
    detected_branch(f,K,theta; growth_floor=1e-8, ...)

Screen a fixed phase-velocity rectangle −2 < Re(ω/K) < 2, growth_floor/K <
Im(ω/K) < 1.5. Return both counts and all *isolated* growing roots. If a count
exceeds one, the present isolated-root screen fails explicitly rather than
claiming absence or selecting a root from an archive.
"""
function detected_branch(
    f::MatchedFamily,
    K::Real,
    theta::Real;
    c::Real = 400.0,
    mu::Real = 1 / 73440.0,
    Ti_Te::Real = 1 / 3,
    growth_floor::Real = 1e-8,
    nt::Int = 64,
)
    eq = _mode_evaluator(f, K, theta, c, mu, Ti_Te, nt)
    0 < growth_floor / K < 1.5 || throw(ArgumentError("empty growth domain"))
    phase(v) = eq(K * v)
    count = _count_modes(phase, _rectangle(-2.0, 2.0, growth_floor / K, 1.5, 45))
    roots = NamedTuple[]
    for (j, (val, seed)) in
        enumerate(((count.ordinary, count.ordinary_moment), (count.hybrid, count.hybrid_moment)))
        round(Int, val) == 0 && continue
        round(Int, val) == 1 || error("multiple zeros in bounded mode screen: K=$K θ=$theta")
        pole = _analytic_root(z -> phase(z)[j], seed; tol = 3e-13)
        abs(real(pole.omega)) < 2 && growth_floor / K < imag(pole.omega) < 1.5 ||
            error("mode outside counted domain")
        push!(roots, (; mode = j, omega = K * pole.omega, pole.residual))
    end
    return (; count, roots)
end

"""Independent real static perpendicular marginal for the current-neutral matched mixture and Maxwellian ions (mu>0)."""
function perpendicular_cutoff(f::MatchedFamily; c::Real = 400.0, Ti_Te::Real = 1 / 3)
    _em_inputs(1.0, 0.0, c, 1.0, Ti_Te)
    pops = ES._populations(f)
    A = sum(w / sx^2 for (w, u, sx) in pops)
    B = sum(w * u / sx^2 for (w, u, sx) in pops)
    static(K) = (K^2 + A + inv(Ti_Te)) * (A - 1 - (c * K)^2) - B^2
    static(0) > 0 || error("no positive perpendicular instability cutoff")
    K = _zero_between(static, 0.0, sqrt(A) / c; xtol = 2e-16)
    return (; K, A, B, residual = abs(static(K)))
end

"""
    penrose_minima(f,theta; mu=1/73440,Ti_Te=1/3,...)

Locate negative-to-positive crossings of the derivative of the projected
ω_ps²-weighted distribution and evaluate P=1−Re ε_L at each minimum (K=1).
Both slow ion and broad electron velocities are sampled. This directional
screen does not turn a finite angular grid into a proof for all directions.
"""
function penrose_minima(
    f::MatchedFamily,
    theta::Real;
    mu::Real = 1 / 73440.0,
    Ti_Te::Real = 1 / 3,
    nt::Int = 64,
    dense::Bool = false,
)
    _em_inputs(1.0, theta, 1.0, mu, Ti_Te)
    mu > 0 || throw(ArgumentError("kinetic ions required"))
    a, b = sincos(theta)
    g = _geometry(f, a, b)
    vti = sqrt(2mu * Ti_Te)
    thick = maximum(p.width for p in g)
    function deriv(v)
        s = -2mu * (v / vti) * exp(-(v / vti)^2) / vti^2
        for p in g
            z = (v - p.ul) / p.width
            s -= 2p.w * z * exp(-z^2) / p.width^2
        end
        return s / sqrt(π)
    end
    r = ES._rule(nt)
    span = max(10.0, f.U + 9thick)
    mult = dense ? 2 : 1
    grid = sort!(
        unique!(
            vcat(
                collect(range(-span, span; length = 3001mult)),
                collect(range(-0.05, 0.05; length = 1201mult)),
                collect(range(-8vti, 8vti; length = 801mult)),
            ),
        ),
    )
    rows = NamedTuple[]
    x = first(grid)
    y = deriv(x)
    for v in grid[2:end]
        d = deriv(v)
        # Skip exact zeros (including underflowed tails): a minimum needs
        # opposite nonzero derivative signs, not just a zero endpoint.
        iszero(d) && continue
        if y < 0 && d > 0
            vm = _zero_between(deriv, x, v; xtol = 2e-16)
            E = _blocks(g, 1.0, vm + 1e-12im, 1.0, mu, Ti_Te, r).E
            push!(rows, (; v = vm, P = 1 - real(E), epsilon_i = imag(E)))
        end
        x, y = v, d
    end
    return rows
end
