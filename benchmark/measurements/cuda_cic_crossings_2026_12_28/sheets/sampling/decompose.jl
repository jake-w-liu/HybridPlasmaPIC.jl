include("line.jl")

# Integrate in Eulerian coordinates on each unit interval of a cloud.
function quadrature(p, degree)
    k = 1:degree-1
    J = SymTridiagonal(zeros(degree), k ./ sqrt.(4 .* k .^ 2 .- 1))
    r, U = eigen(J)
    return [
        let t = j - p / 2 + r[i] / 2
            (t, U[1, i]^2 * cloud(p, t))
        end for i in eachindex(r), j = 0:p
    ]
end
function inverse_map(theta, B)
    phi = theta
    for _ = 1:5
        s, c = sincos(phi)
        phi -= (phi + K * B * c - theta) / (1 - K * B * s)
    end
    return phi
end
function density!(rho, quad, B)
    m = length(rho)
    for i = 1:m
        z = 0.0
        for (t, w) in quad
            phi = inverse_map(2pi * (i - 1 + t) / m, B)
            z += w / (1 - K * B * sin(phi))
        end
        rho[i] = z
    end
end

function resolve(m, P, p, N)
    a, q = labels(m, P)
    r = length(a)
    G = (; weights = zeros(p + 1, r), starts = zeros(Int, r))
    X, V = zeros(r, 5), zeros(r, 5)
    phi = 2asin(1 / (2N))
    # First column is the oscillator's time error at t=1.
    X[:, 1] .= q .* (sin(N * phi) / (N * sin(phi)) - sin(1))
    V[:, 1] .= q .* (cos(N * phi) - cos(1))
    xi, interp, smooth, sampled = ntuple(_ -> zeros(r), 4)
    rho, fine, field = ntuple(_ -> zeros(m), 3)
    rule, refined = quadrature(p, 6), quadrature(p, 12)
    delta = 0.0
    bias = 0.0
    local_X, local_V, travel = zero(a), zero(a), zero(a)
    near = [abs(i - 3m ÷ 4) <= 8 for i = 0:m-1]
    local_rho, local_acc = zero(rho), zero(a)
    function observe(n, y, x, force, H)
        B = A * sin(n * phi) / (N * sin(phi))
        @. xi = q * (B / A)
        stencil!(G, y, xi, L / m, p)
        for i in eachindex(field)
            field[i] = -B * cos(inverse_map(2pi * (i - 1) / m, B))
        end
        gather!(interp, G, field)
        density!(rho, rule, B)
        if (4n) % N == 0
            density!(fine, refined, B)
            delta = max(delta, maximum(abs, rho - fine))
        end
        mul!(field, H, rho)
        gather!(smooth, G, field)
        copyto!(local_rho, rho)
        scatter!(rho, G, P)
        mul!(field, H, rho)
        gather!(sampled, G, field)
        if n == N
            # Central grid node at maximal compression.
            bias = rho[1+m÷4] - 1 / (1 - K * B)
        end
        # An extra acceleration at integer n acts through a full kick
        # except at N, where only its closing half contributes.
        wx = sin((N - n) * phi) / (N^2 * sin(phi))
        wv = n == N ? 0.5 / N : cos((N - n) * phi) / N
        @. travel = max(travel, abs(x) * m / L)
        if p == 2 && m == 256 && P == 1
            # Preserve only the sampling defect within eight nodes
            # of expansion. The DC mode is discarded in H as usual.
            @. local_rho = ifelse(near, rho - local_rho, 0.0)
            mul!(field, H, local_rho)
            gather!(local_acc, G, field)
            @. local_X += wx * local_acc
            @. local_V += wv * local_acc
        end
        for j = 1:r
            terms = (
                interp[j] + xi[j],
                smooth[j] - interp[j],
                sampled[j] - smooth[j],
                (force[j] - sampled[j]) + (x[j] - xi[j]),
            )
            for k = 1:4
                X[j, k+1] += wx * terms[k]
                V[j, k+1] += wv * terms[k]
            end
        end
    end
    z = line(m, P, p; N, on_step = observe)
    @test delta < 1e-12
    summary = map((:x, :v), (X, V), (z.x - q * sin(1), z.v - q * cos(1))) do metric, T, e
        defect = maximum(abs, vec(sum(T, dims = 2)) - e) / A
        @test defect < 1e-11
        j = argmax(abs.(e))
        if p == 2 && m == 256 && P == 1
            local_term = (metric == :x ? local_X[j] : local_V[j]) / A
            neighbors = abs.(a .* (m / L) .- 3m / 4) .<= 10
            path = maximum(travel[neighbors])
            @test path < 0.5
            @test abs(local_term - T[j, 4] / A) < abs(e[j] / A) / 10
            println((; metric, local_term, path, travel = travel[j]))
        end
        signed = Tuple(T[j, :] / A)
        maxima = Tuple(vec(maximum(abs, T, dims = 1)) / A)
        println((;
            shape = SHAPES[p],
            m,
            P,
            N,
            metric,
            index = j,
            travel = xi[j] * m / L,
            peak = e[j] / A,
            signed,
            maxima,
            defect,
            delta,
            bias,
        ))
        maxima
    end
    return summary
end

# At the compression node the nearest labels in units of h are ±1/2.
# For TSC two more at ±3/2 also contribute after compression.
function stationary(p, m, sign)
    a, q = labels(m, 1)
    alpha = K * A * sin(1)
    center = sign == 1 ? L / 4 : 3L / 4
    x = q .* sin(1)
    smoothed = zeros(m)
    density!(smoothed, quadrature(p, 8), A * sin(1))
    total = sum(cloud(p, (a[j] + x[j] - center) * m / L) for j = 1:m)
    linear = 1 + sign * alpha
    limit = p == 1 ? linear : linear + (sign == 1 ? 7 : 1) * alpha^2 / 4
    exact = 1 / (1 - sign * alpha)
    differences = (abs(total - limit), abs(smoothed[1+round(Int, center * m / L)] - exact))
    println((; shape = SHAPES[p], m, sign, total, limit, exact, differences))
    differences
end

@testset "Sampling and smooth deposition on the unbroken sheet" begin
    for p = 1:2, sign in (1, -1)
        diffs = map(m -> stationary(p, m, sign), (256, 512, 1024, 2048))
        @test all(x -> all(1.99 .< x .< 2.01), orders.(diffs[1:end-1], diffs[2:end]))
    end
    for (p, loads) in enumerate(((1, 8, 32), (1, 2, 4), (1,))), P in loads
        Ms = P == 1 && p <= 2 ? (64, 128, 256, 512, 1024) : (128, 256)
        for m in Ms
            resolve(m, P, p, 128)
            flush(stdout)
        end
    end
end
