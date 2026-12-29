# Reference equations shared by the serial, GPU and MPI cold sheet experiments.
const L = 8.0
const A = 3 / 8
const U = 1 / 4
const K = 2π / L
const SHAPES = (CIC(), TSC(), PCS())
velocity(a) = U + A * sinpi(2a / L)
centers(p) = [L * (i - 0.5) / p for i = 1:p]
rms(x) = norm(x) / sqrt(length(x))
errors(x, y) = map((a, b) -> rms(a - b), x, y)
state(a) = (a.x, a.v, a.e, a.rho)

# Before the first sheet crossing the unit-density cold solution has
# x = a + v0(a) sin t, v = v0(a) cos t, E(x,t) = x - a. The coordinate
# map has derivative at least 1 - AK. Invert it at the actual grid nodes.
function continuum(n, a)
    s = sin(1.0)
    @assert A * K < 1
    grid = (0:n-1) * (L / n)
    label = collect(grid)
    for _ = 1:10
        for (j, x) in enumerate(label)
            label[j] -= (x + s * velocity(x) - grid[j]) / (1 + s * A * K * cospi(2x / L))
        end
    end
    e = s .* velocity.(label)
    @test maximum(abs, label + e - grid) < 8eps(L)
    rho = 1 .- inv.(1 .+ (s * A * K) .* cospi.(2 .* label ./ L))
    return a + s * velocity.(a), cos(1.0) * velocity.(a), e, rho
end

# Direct cardinal splines, independent of the particle stencil.
function kernel(order, y)
    t = abs(y)
    order == 1 && return max(0.0, 1 - t)
    order == 2 && return t < 0.5 ? 0.75 - t^2 : max(0.0, 1.5 - t)^2 / 2
    return t < 1 ? (4 - 6t^2 + 3t^3) / 6 : max(0.0, 2 - t)^3 / 6
end
function weights(n, order, x)
    [kernel(order, rem(z * n / L - j, n, RoundNearest)) for j = 0:n-1, z in x]
end

# Eliminate the nonzero modes of E using dense trigonometric differentiation.
# Ampere fixes the mean to the mean unwrapped displacement of the electrons.
function operators(n, order, a)
    @assert isodd(n) && n >= 5
    D = [i == j ? 0.0 : (π / L) * cospi(i - j) / sinpi((i - j) / n) for i = 1:n, j = 1:n]
    H = inv([D ones(n); ones(1, n) 0.0])[1:n, 1:n]
    W(x) = weights(n, order, x)
    p = length(a)
    factor = n / p
    uniform = factor .* vec(sum(W(a); dims = 2))
    rho(x) = uniform - factor .* vec(sum(W(x); dims = 2))
    field(x) = H * rho(x) .+ sum(x - a) / p
    force(x) = -(W(x)' * field(x))
    return (; D, W, rho, field, force, a, n, factor)
end

# Independent integration of the continuous-time PIC equations on the fixed
# grid with the same markers. Check the reference by doubling its resolution.
function reference(op, steps)
    h = 1 / steps
    x = copy(op.a)
    v = velocity.(op.a)
    for i = 1:steps
        k1 = op.force(x)
        v2 = v + (h / 2) * k1
        k2 = op.force(x + (h / 2) * v)
        v3 = v + (h / 2) * k2
        k3 = op.force(x + (h / 2) * v2)
        v4 = v + h * k3
        k4 = op.force(x + h * v3)
        x += (h / 6) * (v + 2v2 + 2v3 + v4)
        v += (h / 6) * (k1 + 2k2 + 2k3 + k4)
    end
    return x, v, op.field(x), op.rho(x)
end

# In one dimension a fixed-point iteration on the velocities suffices for
# a separate solution of the full nonlinear midpoint equations.
function discrete(op, x, u, h)
    e0 = op.field(x)
    v = copy(u)
    for k = 1:32
        mid = (u + v) / 2
        y = x + h * mid
        W = op.W((x + y) / 2)
        e = op.field(y)
        em = (e0 + e) / 2
        pred = u - h * (W' * em)
        if maximum(abs, pred - v) <= 8eps()
            raw = -op.factor * (W * mid)
            j = (e0 - e) / h
            dx = L / op.n
            w = L / length(u)
            work = (
                (w / 2) * dot(v - u, v + u),
                -h * w * dot(mid, W' * em),
                h * dx * dot(raw, em),
                h * dx * dot(j, em),
                (dx / 2) * dot(e - e0, e + e0),
            )
            return (; x = y, v, e, rho = op.rho(y), raw, j, work)
        end
        v = pred
    end
    error("independent midpoint solve failed")
end

function convergence(axis, order, levels, data)
    for i = 2:length(levels)
        power = log.(data[i-1] ./ data[i]) ./ log(levels[i] / levels[i-1])
        record((; axis, order, level = levels[i], error = data[i], power))
        @test all(p -> 1.85 < p < 2.15, power)
    end
end
function time_study(order)
    a = centers(36)
    op = operators(9, order, a)
    base = reference(op, 1024)
    target = reference(op, 2048)
    delta = errors(base, target)
    @test maximum(delta) < 1e-7
    levels = (4, 8, 16)
    data = map(levels) do steps
        result = run(9, order, a, steps; op)
        if steps == 4
            loose = run(9, order, a, steps; op, tol = 1e-9)
            proj(b) = b.work[3] - b.work[4]
            @test proj(result) < -1e-5
            @test abs(proj(result) - proj(loose)) < 1e-8
        end
        err = errors(state(result), target)
        @test err[4] < 0.02 / steps^2
        return err[1:3]
    end
    @test maximum(delta) < 0.01minimum(data[end])
    convergence(:time, order, levels, data)
end
