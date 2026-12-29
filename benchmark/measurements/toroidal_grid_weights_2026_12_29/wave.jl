# An independent matrix exponential in face fluxes and physical velocities.
# Only the nonlinear comparison uses the production solver. See contract.md.
using HybridPlasmaPIC, LinearAlgebra, Test

const MAJOR, DR, DT, DP = 2.75, 1 / 3, π / 2, 2π / 5
const B0, Q, MASS, MU, BASE = 0.85, 1.2, 0.9, 1.3, 1.7
const POINTS = [(0.24, 0.2, 0.41), (1.18, 1.31, 1.25), (2.21, 2.7, 2.7), (2.74, 3.78, 4.6)]
const WEIGHTS = [0.7, 1.1, 0.85, 0.55]
const KICK = [sin(1.3d + 0.7p) for d = 1:3, p = 1:4]
const NC, NF = 60, 200
const CELL = LinearIndices((3, 4, 5))

function cart(r, t, p)
    R = MAJOR + r * cos(t)
    return [R * cos(p), R * sin(p), r * sin(t)]
end

# Integrate the shape against the coordinate measures separately on
# either side of an interval midpoint. Evaluate by a Gauss rule.
const GL = let
    d, v = eigen(SymTridiagonal(zeros(10), [k / sqrt(4k^2 - 1) for k = 1:9]))
    collect(zip((d .+ 1) ./ 4, v[1, :] .^ 2 ./ 2))
end
half(f, a) = sum(w * f(a + x) for (x, w) in GL)
integral(f) = half(f, 0.0) + half(f, 0.5)

function shape(x, y, z)
    theta, phi = floor(Int, y), floor(Int, z)
    t, u = y - theta, z - phi
    R(t) = MAJOR + DR * x * cos((theta + t) * DT)
    T =
        t +
        min(t, 1 - t) * (half(R, 0.5) - integral(q -> q * R(q))) /
        integral(q -> min(q, 1 - q) * R(q))
    total = zeros(NC)
    for (k, f) in ((phi + 1, 1 - u), (mod(phi + 1, 5) + 1, u))
        for j = 1:4
            angle = Rj -> MAJOR + DR * x * cos((j - 1.5 + Rj) * DT)
            ring = max(0.0, 1 - 2x)
            polar = j == theta + 1 ? 1 - T : j == mod(theta + 1, 4) + 1 ? T : 0.0
            a = f * (ring * integral(angle) / (4MAJOR) + (1 - ring) * polar)
            if x <= 0.5 || x >= 2.5
                total[CELL[x <= 0.5 ? 1 : 3, j, k]] += a
                continue
            end
            i = floor(Int, x + 0.5)
            frac = x - (i - 0.5)
            avg = integral(q -> cos((j - 1.5 + q) * DT))
            weight(q) = (i - 0.5 + q) * (MAJOR + (i - 0.5 + q) * DR * avg)
            norm = integral(q -> q * (1 - q) * weight(q))
            shift = (half(weight, 0.5) - integral(q -> q * weight(q))) / norm
            # Both radial intervals use offsets ±1 on this four-angle grid.
            inner(q) = (i - 0.5 + q) * (MAJOR - (i - 0.5 + q) * DR * sin(DT / 2) / (DT / 2))
            share = integral(q -> q * (1 - q) * inner(q)) / (4i * (i + 0.5) * norm)
            outer = frac + frac * (1 - frac) * shift
            split = frac * (1 - frac) * share
            total[CELL[i, j, k]] += a * (1 - outer)
            total[CELL[i+1, j, k]] += a * (outer - split)
            for s in (-1, 1)
                total[CELL[i+1, mod1(j + s, 4), k]] += a * split / 2
            end
        end
    end
    return total
end

# For three radial cells the two interior tangential transfers have
# the following small matrices. Explicit second differences in r²
# and r, projection from the two edges and the PEC ghost are independent
# of the implementation's traversal and compressed coefficients.
function radial()
    dt = [4/3 -2 2/3; 0 6/5 -162/55]
    dp = [1 -2 1; 0 1 -3]
    wt = Diagonal([1 - (16 / 25)^3, 1])
    pt = [7/8 5/16; -15/8 35/16]
    pp = [3/2 0; -15/8 35/16]
    t = [0.5 0.5 0; 0 0.5 0.5] + 0.5 * pt' * wt * dt / sum(dt[:, 3])
    p = [3/8 5/8 0; 0 7/16 9/16] + (7 / 16) * pp' * wt * dp / sum(dp[:, 3])
    return t, p
end

function geometry()
    K, C = zeros(220, 3NC), zeros(NF, 220)
    H, volume, B = zeros(NF), zeros(NC), zeros(3NC)
    R = reshape(1:60, 3, 4, 5)
    T = reshape(61:140, 4, 4, 5)
    P = reshape(141:220, 4, 4, 5)
    Fr = reshape(1:80, 4, 4, 5)
    Ft = reshape(81:140, 3, 4, 5)
    Fp = reshape(141:200, 3, 4, 5)
    tang, tor = radial()
    node(i, j, k) = cart((i - 1) * DR, (j - 1.5) * DT, (k - 1.5) * DP)
    xyz(c) = (3c-2):(3c)
    for k = 1:5, j = 1:4, i = 1:4
        jm, jp, km, kp = mod1(j - 1, 4), mod1(j + 1, 4), mod1(k - 1, 5), mod1(k + 1, 5)
        C[Fr[i, j, k], [T[i, j, kp], P[i, j, k], T[i, j, k], P[i, jp, k]]] .= (1, 1, -1, -1)
        b, theta, phi = (i - 1) * DR, (j - 1) * DT, (k - 1) * DP
        meanR(r) = integral(q -> MAJOR + r * cos(theta + DT * (q - 0.5)))
        if i > 1
            H[Fr[i, j, k]] = (i == 4 ? DR / 2 : DR) / (b * DT * DP * meanR(b))
        end
        i == 4 && continue
        C[Ft[i, j, k], [P[i+1, j, k], R[i, j, k], P[i, j, k], R[i, j, kp]]] .= (1, 1, -1, -1)
        C[Fp[i, j, k], [R[i, jp, k], T[i, j, k], R[i, j, k], T[i+1, j, k]]] .= (1, 1, -1, -1)
        c = CELL[i, j, k]
        r = b + DR / 2
        major = MAJOR + r * cos(theta)
        H[Ft[i, j, k]] = r * DT / (DR * DP * (MAJOR + r * cos(theta - DT / 2)))
        H[Fp[i, j, k]] = major * DP / (r * DR * DT)
        volume[c] = DR * DT * DP * integral(q -> (b + q * DR) * meanR(b + q * DR))
        B[xyz(c)] .= (B0 * MAJOR / major) .* [-sin(phi), cos(phi), 0.0]
        start = node(i, j, k)
        dr = node(i + 1, j, k) - start
        dt = node(i, j + 1, k) - start
        dp = node(i, j, k + 1) - start
        for t in (jm, j), p in (km, k)
            K[R[i, j, k], xyz(CELL[i, t, p])] .+= dr / 4
        end
        if i == 1
            for t = 1:4
                K[P[i, j, k], xyz(CELL[1, t, k])] .+= dp / 4
            end
        else
            for a = 1:3, p in (km, k)
                K[T[i, j, k], xyz(CELL[a, j, p])] .+= dt * tang[i-1, a] / 2
            end
            for a = 1:3, t in (jm, j)
                K[P[i, j, k], xyz(CELL[a, t, k])] .+= dp * tor[i-1, a] / 2
            end
        end
    end
    return C * K, H, volume, B
end

function cross_matrix(b)
    A = zeros(length(b), length(b))
    for c = 1:3:length(b)
        x, y, z = b[c:c+2]
        A[c:c+2, c:c+2] .= [0 z -y; -z 0 x; y -x 0]
    end
    return A
end

function linearized()
    L, h, volume, B = geometry()
    S = hcat((shape(point...) for point in POINTS)...)
    G = kron(S, Matrix{Float64}(I, 3, 3))
    V = Diagonal(repeat(volume, inner = 3))
    W = Diagonal(repeat(WEIGHTS, inner = 3))
    H = Diagonal(h / MU)
    rho = Diagonal(repeat(BASE .+ Q .* (S * WEIGHTS) ./ volume, inner = 3))
    E = rho \ (cross_matrix(B) * (V \ hcat(L' * H, -Q * G * W)))
    kick = hcat(zeros(12, NF), cross_matrix(G' * B))
    M = vcat(-L * E, (Q / MASS) * (G' * E + kick))
    energy = Diagonal(vcat(diag(H), MASS * diag(W)))
    skew = energy * M
    @test norm(skew + skew') / norm(skew) < 2e-14
    omega = maximum(abs, eigvals(M))
    A = zeros(NF + 24, NF + 24)
    A[1:NF+12, 1:NF+12] .= M
    A[NF+13:end, NF+1:NF+12] .= Matrix{Float64}(I, 12, 12)
    return A, omega, energy
end

function seed(amplitude)
    p = ParticleSet{3,Float64}(4; q = Q, m = MASS)
    p.weight .= WEIGHTS
    for a = 1:4
        x, y, z = POINTS[a]
        location = cart(x * DR, y * DT, z * DP)
        for d = 1:3
            p.x[d][a] = location[d]
            p.v[d][a] = amplitude * KICK[d, a]
        end
    end
    g = ToroidalGrid(MAJOR, 1, 3, 4, 5)
    return ToroidalHybridPIC(
        g,
        p;
        toroidal_field = B0,
        permeability = MU,
        background_charge_density = BASE,
    )
end

function readout(model)
    s = toroidal_hybrid_snapshot(model)
    return vcat(
        vec.(s.flux)...,
        vec(permutedims(hcat(s.ions.v...))),
        vec(permutedims(hcat(s.ions.x...))),
    )
end

function nonlinear(dt, count, amplitude)
    st = seed(amplitude)
    for _ = 1:count
        step!(st, dt)
    end
    return readout(st)
end

function wave()
    A, omega, H = linearized()
    time = 2 / omega
    initial = vcat(zeros(NF), vec(KICK), zeros(12))
    solution = exp(time * A) * initial
    parts = (1:NF, NF+1:NF+12, NF+13:NF+24)
    norms = [norm(solution[part]) for part in parts]
    @test minimum(norms) > 0
    println("highest angular frequency ", omega, " final time ", time, " reference norms ", norms)
    amplitude = 2.0^-14
    errors = map((2, 4, 8)) do n
        plus = nonlinear(time / n, n, amplitude)
        minus = nonlinear(time / n, n, -amplitude)
        delta = (plus - minus) / (2amplitude) - solution
        e = [norm(delta[part]) for part in parts] ./ norms
        println(n, " steps, relative flux, velocity and displacement errors ", e)
        e
    end
    for i = 1:2
        orders = log2.(errors[i] ./ errors[i+1])
        println("orders ", orders)
        @test minimum(orders) > 3
    end
    @test maximum(errors[end]) < 0.0003

    # The equilibrium field is orthogonal to admissible flux increments.
    # Evaluate perturbation energy directly without subtracting two totals.
    equilibrium = readout(seed(0.0))
    function energy(st)
        y = (readout(st)-equilibrium)[1:NF+12]
        return dot(y, H, y) / 2
    end
    st = seed(0.01)
    opening = energy(st)
    worst = 0.0
    for _ = 1:512
        step!(st, 2π / (64omega))
        worst = max(worst, abs(energy(st) / opening - 1))
    end
    println("max relative perturbation energy change over eight fastest periods ", worst)
    @test worst < 0.001
end

println("Julia ", VERSION, " CPU ", Sys.CPU_NAME, " threads ", Threads.nthreads())
@testset "Interacting cold ions and magnetic waves in the torus" begin
    wave()
end
