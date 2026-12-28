# Independent controls. No production code or planes.jl functions are used here.
using Test, LinearAlgebra, Printf
const logdir = mkpath(joinpath(pwd(), "logs"))
const amplitude = 1 / 16
const k0 = pi / 4
const gam = sqrt(5 / 4)
const measured = joinpath(@__DIR__, "..", "cuda_cartesian_proper_2026_12_27")

function stream(D, P)
    U = zeros(3)
    if P
        U[1:D] .= 1 / sqrt(4D)
    elseif D == 3
        U[1:2] .= [1, -1] ./ sqrt(8)
    else
        U[D+1] = 1 / 2
    end
    return U
end

# velocity along the active diagonal and inactive kinematics from q
function components(q, D, P)
    U = stream(D, P)
    vel = zeros(3, length(q))
    for i in eachindex(q)
        fac = inv(sqrt(1.25 + D * q[i]^2 + (P ? sqrt(D) * q[i] : 0)))
        for d = 1:3
            vel[d, i] = (U[d] + (d <= D ? q[i] : 0)) * fac
        end
    end
    return vel
end

# Solve the mean-subtracted scalar equation q'' = <P(q)> - P(q)
# together with independent passive displacement quadratures at each phase.
function continuum(D, P, n, steps)
    U = stream(D, P)
    s = zeros(D + 2, n)
    s[1, :] .= [amplitude * cospi(2i / n) for i = 0:n-1]
    function rate(a)
        out = similar(a)
        avg = 0.0
        for i = 1:n
            q = a[1, i]
            igam = inv(sqrt(1.25 + D * q^2 + (P ? sqrt(D) * q : 0)))
            v = ((P ? U[1] : 0.0) + q) * igam
            avg += v / n
            out[1, i] = a[2, i]
            out[2, i] = -v
            for d = 1:D
                out[2+d, i] = (U[d] + q) * igam
            end
        end
        for i = 1:n
            out[2, i] += avg
        end
        return out
    end
    dt = 1 / steps
    # Fourth-order 3/8 rule, distinct from the classical midpoint RK4 reference.
    for _ = 1:steps
        a = rate(s)
        b = rate(@. s + dt * a / 3)
        c = rate(@. s + dt * (b - a / 3))
        d = rate(@. s + dt * (a - b + c))
        @. s += dt / 8 * (a + 3b + 3c + d)
    end
    x, q = s[3:end, :], s[1, :]
    @test abs(sum(q) / n) < 1e-13
    @test maximum(abs.(s[2, :] .+ vec(sum(x, dims = 1)) ./ D .- sum(x) / (D * n))) < 1e-12
    return (; x, q, v = components(q, D, P))
end

function sample_reference(c, D, m)
    # Shift to each physical initial phase directly before sampling.
    i = [mod(round(Int, (j + D / 2) * length(c.q) / m), length(c.q)) + 1 for j = 0:m-1]
    return (; x = c.x[:, i], q = c.q[i], v = c.v[:, i])
end

# Exact diagonal Fourier transform of the one-axis TSC cloud and derivative.
function symbol(z, m, harm = 1)
    j = round(Int, z)
    r = z - j
    w = cispi(-2harm * j / m)
    c, s = cospi(2harm / m), sinpi(2harm / m)
    return w * complex(1 - (1 - c) * (1 / 4 + r^2), -r * s), w * complex(-2r * (1 - c), -s)
end

# Direct harmonic over all diagonal particles. Background and Nyquist are null.
function charge_force!(acc, x, D, m, storage)
    fill!(acc, 0.0)
    for k = 1:(m÷2-1)
        mass = 0.0im
        for j = 1:m
            W = cispi(-2k * (j - 1) / m)
            for d = 1:D
                W *= first(symbol(0.5 + (m / 8) * x[d, j], m, k))
            end
            storage[j] = W
            mass += W
        end
        mass /= m
        for j = 1:m
            acc[j] += 2imag(mass * conj(storage[j])) / (D * k0 * k)
        end
    end
    return acc
end

function modes(D, P, m, steps, A = amplitude)
    U = stream(D, P)
    q = [A * cospi((2j + D) / m) for j = 0:m-1]
    x = zeros(D, m)
    acc = zeros(m)
    storage = zeros(ComplexF64, m)
    dt = 1 / steps
    # Joined kicks, zero initial force for a rigidly centered loading.
    for n = 1:steps
        for j = 1:m
            g = sqrt(1.25 + D * q[j]^2 + (P ? sqrt(D) * q[j] : 0))
            for d = 1:D
                x[d, j] += dt * (U[d] + q[j]) / g
            end
        end
        charge_force!(acc, x, D, m, storage)
        @. q += (n == steps ? dt / 2 : dt) * acc
    end
    @test abs(sum(q) / m) < 1e-13
    return (; x, q, v = components(q, D, P))
end

# Factor of the linearized particle force about a translated uniform lattice.
function gain(D, P, m, t, wrong = :none)
    U = stream(D, P)
    B = 1.0 + 0.0im
    deriv = 0.0im
    z = D / 2
    for d = 1:D
        r = 0.5 + t * (m / 8) * U[d] / gam
        f, df = symbol(r, m)
        deriv = deriv * f + B * df
        B *= f
        z += r - 0.5
    end
    # The no-gather control replaces TSC interpolation by the exact plane wave.
    gather = wrong === :gather ? cispi(2z / m) : conj(B)
    return (wrong === :sign ? -im : im) * gather * deriv / (D * (2pi / m))
end

function tangent(D, P, m, steps, wrong = :none)
    lam = wrong === :mass ? 1.0 : P ? gam^-3 : gam^-1
    p = 1.0 + 0.0im
    dx = 0.0im
    dt = 1 / steps
    for j = 1:steps
        dx += lam * dt * p
        p -= gain(D, P, m, j * dt, wrong) * dx * (j == steps ? dt / 2 : dt)
    end
    if !P && D <= 2 && wrong === :none
        F = sinc(2 / m) * cospi(1 / m)^(2(D - 1))
        @test abs(gain(D, P, m, 0) - F) < 1e-12
        theta = 2asin(dt * sqrt(lam * F) / 2)
        @test abs(p - cos(steps * theta)) < 1e-11
        @test abs(dx - lam * dt * sin(steps * theta) / sin(theta)) < 1e-11
    end
    return [dx, lam * p, p]
end
function tangent_inf(D, P)
    lam = P ? gam^-3 : gam^-1
    return [sqrt(lam) * sin(sqrt(lam)), lam * cos(sqrt(lam)), cos(sqrt(lam))]
end
phases(D, m) = [cispi((2j + D) / m) for j = 0:m-1]
function first_variation(plus, minus, D, m, A)
    f = phases(D, m)
    return [
        sum((plus.x[1, :] .- minus.x[1, :]) .* conj.(f)),
        sum((plus.v[1, :] .- minus.v[1, :]) .* conj.(f)),
        sum((plus.q .- minus.q) .* conj.(f)),
    ] ./ (m * A)
end

function geterrors(solution, ref, D, m)
    phase = phases(D, m)
    X = (solution.x - ref.x) / amplitude
    V = (solution.v - ref.v) / amplitude
    Q = reshape((solution.q - ref.q) / amplitude, 1, m)
    f = [X, V, Q]
    maxerr = [maximum(abs, a) for a in f]
    jac = [2 / m * a * conj.(phase) for a in f]
    fund = [maximum(abs, b) for b in jac]
    residue = [maximum(abs, a - real.(b * transpose(phase))) for (a, b) in zip(f, jac)]
    return (; maxerr, fund, residue)
end

function original(path)
    table = Dict{Tuple{Int,Bool,Int},Vector{Float64}}()
    for line in eachline(path)
        mat = match(
            r"R = Float64, D = (\d), parallel = (true|false), discrete = false, m = (\d+), steps = 128, position = ([^,]+), velocity = ([^,]+), proper = ([^,]+),",
            line,
        )
        isnothing(mat) && continue
        table[(parse(Int, mat[1]), parse(Bool, mat[2]), parse(Int, mat[3]))] =
            parse.(Float64, mat.captures[4:6])
    end
    @test length(table) == 18
    return table
end

function controls()
    @test VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
    println(
        "CONTROLS ",
        (;
            version = VERSION,
            threads = Threads.nthreads(),
            blas = BLAS.get_num_threads(),
            noncrossing_bound = 1 - 3 * k0 * amplitude * sinh(1),
        ),
    )
    archived = original(joinpath(measured, "relx3wave6.txt"))
    precomputed = Dict{Tuple{Int,Bool,Int},NamedTuple}()
    open(joinpath(logdir, "analytic.csv"), "w") do io
        println(
            io,
            "D,parallel,m,variable,finite128,finite256,finite512,finiteFundamental128,finiteResidual128,linearSampled128,linearEnvelope128,log2ratio128,log2ratio256,log2ratio512,log2linearSampled,log2linearEnvelope",
        )
        for D = 1:3, P in (false, true)
            c1 = continuum(D, P, 128, 256)
            c2 = continuum(D, P, 256, 512)
            err = max(maximum(abs, c1.q - c2.q[1:2:end]), maximum(abs, c1.x - c2.x[:, 1:2:end]))
            @test err < 1e-12
            println("REFERENCE ", (; D, P, err))
            prev = nothing
            for m in (8, 16, 32, 64)
                ref = sample_reference(c2, D, m)
                r = [modes(D, P, m, n) for n in (128, 256, 512)]
                errors = [geterrors(a, ref, D, m) for a in r]
                precomputed[(D, P, m)] = r[1]
                if m < 64
                    e = maximum(abs, archived[(D, P, m)] - errors[1].maxerr)
                    @test e < 1e-9
                    println("ARCHIVE ", (; D, P, m, e))
                end
                tan = tangent(D, P, m, 128)
                if m <= 16
                    for a in (2.0^-14, 2.0^-15)
                        test = first_variation(
                            modes(D, P, m, 128, a),
                            modes(D, P, m, 128, -a),
                            D,
                            m,
                            a,
                        )
                        e = maximum(abs, test - tan)
                        @test e < 1e-4
                        println("LINEAR ", (; D, P, m, a, e))
                    end
                end
                correction = tan - tangent_inf(D, P)
                samp = vec(maximum(abs, real.(correction * transpose(phases(D, m))), dims = 2))
                y = hcat(
                    errors[1].maxerr,
                    errors[2].maxerr,
                    errors[3].maxerr,
                    samp,
                    abs.(correction),
                )
                ratios = isnothing(prev) ? fill(NaN, size(y)) : log2.(prev ./ y)
                for (i, key) in enumerate(("x", "v", "u"))
                    println(
                        io,
                        join(
                            (
                                D,
                                P,
                                m,
                                key,
                                y[i, 1:3]...,
                                errors[1].fund[i],
                                errors[1].residue[i],
                                y[i, 4:5]...,
                                ratios[i, :]...,
                            ),
                            ",",
                        ),
                    )
                end
                if m == 16
                    println(
                        "ORDERS ",
                        (;
                            D,
                            P,
                            nonlinear = ratios[:, 1],
                            dt512 = ratios[:, 3],
                            sampled = ratios[:, 4],
                            envelope = ratios[:, 5],
                        ),
                    )
                end
                prev = y
            end
            flush(io)
            flush(stdout)
        end
    end
    return precomputed
end
