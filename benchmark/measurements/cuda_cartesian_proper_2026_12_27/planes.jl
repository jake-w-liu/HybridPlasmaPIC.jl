# A cold relativistic perturbation about a parallel or transverse stream.
# Only the projection along (1,...,1) feels the electric force. Each
# particle's remaining proper momentum is invariant, even at finite A.
const A = 1 / 16
function direction(R, D, parallel)
    if parallel
        return ntuple(d -> d <= D ? inv(2sqrt(R(D))) : zero(R), 3)
    end
    if D < 3
        return ntuple(d -> d == D + 1 ? R(1) / 2 : zero(R), 3)
    end
    a = inv(2sqrt(R(2)))
    return (a, -a, zero(R))
end

# State is displacement in each active direction plus the common
# increment of each active proper velocity over the initial stream.
function rhs(state, U, ::Val{D}, kernel) where {D}
    m = size(state, 2)
    R = eltype(state)
    out = similar(state)
    for j = 1:m
        u = ntuple(d -> d <= D ? U[d] + state[end, j] : U[d], 3)
        gamma = sqrt(1 + sum(abs2, u))
        for d = 1:D
            out[d, j] = u[d] / gamma
        end
    end
    if kernel === nothing
        # Integrate Gauss between neighboring sheets and choose the
        # integration constant to preserve total longitudinal momentum.
        shift = vec(sum(view(state, 1:D, :), dims = 1)) / D
        out[end, :] .= sum(shift) / m .- shift
        return out
    end
    # On eight cells in each direction, each cloud stays in its original
    # cell. Expand the D independent Bernoulli factors into plane weights.
    W = zeros(R, m, m)
    for j = 1:m
        w = zeros(R, D + 1)
        w[1] = one(R)
        for d = 1:D
            t = R(0.5) + state[d, j]
            0 < t < 1 || error("plane left its original cell")
            for i = d:-1:1
                w[i+1] += t * w[i]
                w[i] *= (1 - t)
            end
        end
        for i = 0:D
            W[mod1(j + i, m), j] = w[i+1]
        end
    end
    rho = ones(R, m) - vec(sum(W, dims = 2))
    E = kernel * rho
    out[end, :] .= -(transpose(W) * E)
    return out
end
function trajectory(R, D, parallel, discrete, steps, m)
    u0 = direction(R, D, parallel)
    a = zeros(R, D + 1, m)
    shift = discrete ? R(D) / 2 : zero(R)
    for j = 1:m
        a[end, j] = R(A) * cospi(2 * (j - 1 + shift) / m)
    end
    kernel = if discrete
        m == 8 || error("expected unit cell width")
        [
            2sum(sinpi(2R(k) * (i - j) / m) / (D * k * R(pi) / 4) for k = 1:3) / m for i = 1:m,
            j = 1:m
        ]
    end
    ode(z) = rhs(z, u0, Val(D), kernel)
    h = inv(R(steps))
    for _ = 1:steps
        k1 = ode(a)
        k2 = ode(a + h / 2 * k1)
        k3 = ode(a + h / 2 * k2)
        k4 = ode(a + h * k3)
        a += h / 6 * (k1 + 2k2 + 2k3 + k4)
    end
    return Float64.(a)
end
function physical(U, q, D)
    u = ntuple(d -> d <= D ? U[d] + q : U[d], 3)
    return u ./ sqrt(1 + sum(abs2, u))
end

# Collapse the TSC Fourier transform onto planes at the actual step.
# A particle starting in plane j visits the tensor product of the
# nearest three nodes along every axis. Sum visits on each diagonal.
function discrete_tsc(D, parallel, m, steps)
    h = 1 / steps
    U = direction(Float64, D, parallel)
    q = [A * cospi(2 * (j + D / 2) / m) for j = 0:m-1]
    x = zeros(D, m)
    G = [2sum(sinpi(2k * (i - j) / m) / (D * k * pi / 4) for k = 1:m÷2-1) / m for i = 1:m, j = 1:m]
    W = zeros(m, m)
    function force()
        fill!(W, 0)
        for j = 1:m
            weights = [1.0]
            start = j
            for d = 1:D
                t = 0.5 + x[d, j] * (m / 8)
                center = floor(Int, t + 0.5)
                start += center - 1
                r = t - center
                parts = ((0.5 - r)^2 / 2, 0.75 - r^2, (0.5 + r)^2 / 2)
                mixed = zeros(length(weights) + 2)
                for i in eachindex(weights), k = 1:3
                    mixed[i+k-1] += weights[i] * parts[k]
                end
                weights = mixed
            end
            for (i, w) in enumerate(weights)
                W[mod1(start + i - 1, m), j] += w
            end
        end
        return -transpose(W) * (G * (1 .- vec(sum(W, dims = 2))))
    end
    a = force()
    for _ = 1:steps
        q .+= (h / 2) .* a
        for j = 1:m
            v = physical(U, q[j], D)
            for d = 1:D
                x[d, j] += h * v[d]
            end
        end
        a = force()
        q .+= (h / 2) .* a
    end
    return [x; transpose(q)]
end
