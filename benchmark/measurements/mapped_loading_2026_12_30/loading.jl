# julia --startup-file=no --threads=1,0 --project=. loading.jl
module MappedLoading
using HybridPlasmaPIC, LinearAlgebra, Random

const MSET = (2, 8, 32)
const SAMPLES = 16
const H = 2.0^-17
const SPEED = 1 / 8
const P0 = 1 / 8
const BATHS = (1 / 4, 1 / 16)
const SHEAR = (3, 3, 5)
const SHELL = (3, 5, 3)
const SITES = (2, 5, 3)
const DR = 1 / 4

# Trigonometric interpolation on an odd mesh, sampled in an interval L.
function differentiate(a, axis, L = 1.0)
    n = size(a, axis)
    @assert isodd(n)
    out = zeros(size(a))
    for I in CartesianIndices(a), j = 1:n
        i = I[axis]
        i == j && continue
        J = CartesianIndex(Base.setindex(Tuple(I), j, axis))
        sign = isodd(i - j) ? -1.0 : 1.0
        out[I] += sign * π / (L * sinpi((i - j) / n)) * a[J]
    end
    return out
end

# The boundary faces, between the wall nodes and the exterior, have value zero.
function closed(a)
    out = zeros(size(a))
    out[1, :, :] = (a[1, :, :] + a[2, :, :]) / DR
    out[2, :, :] = (a[3, :, :] - a[1, :, :]) / (2DR)
    out[3, :, :] = -(a[2, :, :] + a[3, :, :]) / DR
    return out
end

function shear_problem()
    grid = FourierGrid(SHEAR, Float64.(SHEAR))
    mesh = PeriodicShearGrid(grid; amplitude = 0.31)
    A = zeros(prod(SHEAR), prod(SHEAR))
    for (i, I) in enumerate(CartesianIndices(SHEAR)), (j, J) in enumerate(CartesianIndices(SHEAR))
        A[i, j] = prod(1:3) do d
            delta = mod(I[d] - J[d], SHEAR[d])
            delta == 0 ? 6 / 8 : delta in (1, SHEAR[d] - 1) ? 1 / 8 : 0.0
        end
    end
    return (; mesh, A, volumes = ones(SHEAR), sites = SHEAR, key = 290000)
end

# Differentiate the embedding independently in r and in poloidal turns.
function section(r, j)
    k, a, b, d = 1.375, 0.125, -0.0625, 0.1875
    s, c = sincospi(2 * (j - 1) / SHELL[2])
    Rr, Ru = a + c + d * s^2, 2π * r * s * (2d * c - 1)
    Zr, Zu = b + k * s, 2π * r * k * c
    R = 4 + r * Rr
    return (; Rr, Ru, R, J = 2π * R * (Rr * Zu - Ru * Zr))
end

function shell_problem()
    mesh = ToroidalAnnulusGrid(
        SHELL;
        R0 = 4.0,
        r_inner = 1.0,
        r_outer = 1.5,
        elongation = 1.375,
        radial_shift = 0.125,
        vertical_shift = -0.0625,
        triangularity = 0.1875,
    )
    nodes = map(I -> section(1 + DR * (I[1] - 1), I[2]), CartesianIndices(SHELL))
    weights = map(CartesianIndices(SITES)) do I
        section(1 + DR * (I[1] - 1 / 2), I[2]).J * DR / (SITES[2] * SITES[3])
    end
    A = zeros(prod(SHELL), prod(SITES))
    volumes, density = zeros(SHELL), zeros(SHELL)
    for (i, I) in enumerate(CartesianIndices(SHELL))
        Hradial = I[1] == 2 ? DR : DR / 2
        volumes[I] = Hradial * nodes[I].J / (SITES[2] * SITES[3])
        for (j, J) in enumerate(CartesianIndices(SITES))
            if I[1] - J[1] in (0, 1) && I[2] == J[2] && I[3] == J[3]
                A[i, j] = weights[J] / 2
            end
        end
        charge = sum(A[i, :])
        density[I] = charge / volumes[I]
        A[i, :] .*= 4 / (nodes[I].R * charge)
    end
    return (; mesh, nodes, A, volumes, weights, density, sites = SITES, key = 390000)
end

function draw(problem, M, run)
    rng = Xoshiro(problem.key + 100M + run)
    p = ParticleSet{3,Float64}(prod(problem.sites) * M; q = 1, m = 1)
    means = zeros(problem.sites)
    shear = problem.sites == SHEAR
    for (i, I) in enumerate(CartesianIndices(problem.sites))
        coords =
            shear ? Tuple(I) .- 1 :
            (DR * (I[1] - 1 / 2), (I[2] - 1) / SITES[2], (I[3] - 1) / SITES[3])
        for k = 1:M
            index = M * (i - 1) + k
            v = rand(rng, Bool) ? SPEED : -SPEED
            for d = 1:3
                p.x[d][index] = coords[d]
                p.v[d][index] = d == (shear ? 1 : 3) ? v : 0.0
            end
            p.weight[index] = (shear ? 1.0 : problem.weights[I]) / M
            means[I] += v / M
        end
    end
    return p, problem.A * vec(means)
end

function shear_reference(problem, p, signals)
    st = ShearedPeriodicHybridPIC(problem.mesh, [p]; Te = 0)
    init!(st)
    y = reshape(signals, SHEAR)
    curl = (differentiate(y, 3, 5), zeros(SHEAR), -differentiate(y, 1, 3))
    return (; st, curl, E = (zeros(SHEAR), y, zeros(SHEAR)), density = ones(SHEAR))
end

function shell_reference(problem, p, signals)
    beta0 = toroidal_annulus_vacuum_flux(problem.mesh; strength = 4.0)
    st = ToroidalAnnulusHybridPIC(problem.mesh, [p]; beta0, pe0 = P0, pressure_reservoir = BATHS)
    init!(st)
    E = ntuple(_ -> zeros(SHELL), 3)
    Er, Eu, Ur, Uu, sat, J = ntuple(_ -> zeros(SHELL), 6)
    faces = zeros(2)
    for I in CartesianIndices(SHELL)
        g = problem.nodes[I]
        s, c = sincospi(2 * (I[3] - 1) / SHELL[3])
        y = signals[LinearIndices(SHELL)[I]]
        E[1][I], E[2][I] = y * c, y * s
        Er[I], Eu[I] = y * g.Rr, y * g.Ru
        J[I] = g.J
        uz = y * g.R / 4
        Ur[I], Uu[I] = -2π * g.R * g.Ru * uz, 2π * g.R * g.Rr * uz
        I[1] == 2 && continue
        side = I[1] == 1 ? 1 : 2
        incoming = max((side == 1 ? 1 : -1) * Ur[I], 0.0)
        sat[I] = incoming * (BATHS[side] - P0) / (g.J * DR / 2)
        faces[side] += problem.volumes[I] * sat[I] / (5 / 3 - 1)
    end
    curl = (-differentiate(Eu, 3), differentiate(Er, 3), closed(Eu) - differentiate(Er, 2))
    dp = sat - (5 / 3) * P0 * (closed(Ur) + differentiate(Uu, 2)) ./ J
    return (; st, curl, E, problem.density, faces, dp)
end

sum2(arrays) = sum(a -> sum(abs2, a), arrays)
power(v, arrays) = sum(a -> dot(v, abs2.(a)), arrays) / sum(v)
function experiment(problem, M, run, reference)
    p, signals = draw(problem, M, run)
    ref = reference(problem, p, signals)
    st = ref.st
    @assert maximum(abs, st.fields.n - ref.density) < 2e-12
    @assert maximum(c -> maximum(abs, st.fields.E[c] - ref.E[c]), 1:3) < 2e-12
    before = map(copy, st.beta)
    opening = power(problem.volumes, st.fields.E)
    if hasproperty(ref, :faces)
        @assert maximum(abs, collect(Float64.(st.last_endpoint.thermal_controller)) - ref.faces) <
                2e-12
    end
    step!(st, [p], H)
    @assert st.step == 1 && st.time == H
    endpoint = power(problem.volumes, st.fields.E)
    change = ntuple(c -> (st.beta[c] - before[c]) / H, 3)
    error = sqrt(sum2(map(-, change, ref.curl)) / sum2(ref.curl))
    @assert error <= 0.002 error
    induction = power(problem.volumes, change)
    if hasproperty(ref, :dp)
        dp = (st.fields.pe .- P0) ./ H
        dp_error = norm(dp - ref.dp) / norm(ref.dp)
        @assert dp_error <= 0.002 dp_error
        @assert minimum(st.fields.pe) > 0
        pressure = power(problem.volumes, (dp,))
        return (; values = (; opening, endpoint, induction, pressure), error, dp_error, ref.faces)
    end
    return (; values = (; opening, endpoint, induction), error)
end

function campaign(problem, reference)
    V = vec(problem.volumes) / sum(problem.volumes)
    Q = problem.A' * Diagonal(V) * problem.A
    fits = map(MSET) do M
        records = [experiment(problem, M, run, reference) for run = 1:SAMPLES]
        prediction = SPEED^2 * tr(Q) / M
        variance = 2 * SPEED^4 * (sum(abs2, Q) - sum(abs2, diag(Q)) / M) / M^2
        expected_se = sqrt(variance / SAMPLES)
        measured = sum(r -> r.values.opening, records) / SAMPLES
        z = (measured - prediction) / expected_se
        @assert abs(z) <= 5 z
        worst = maximum(r -> r.error, records)
        println((; sites = problem.sites, M, SAMPLES, measured, prediction, expected_se, z, worst))
        if hasproperty(first(records), :dp_error)
            faces = sum(r -> r.faces, records) / SAMPLES
            @assert faces[1] > 0 && faces[2] < 0
            println((; faces, worst_pressure = maximum(r -> r.dp_error, records)))
        end
        names = keys(first(records).values)
        vals = map(names) do key
            entries = [r.values[key] for r in records]
            mean = sum(entries) / SAMPLES
            se = sqrt(sum(x -> (x - mean)^2, entries) / (SAMPLES * (SAMPLES - 1)))
            rms = sqrt(mean)
            println((; key, M, rms, se = se / (2rms)))
            rms
        end
        NamedTuple{names}(vals)
    end
    for key in keys(first(fits))
        # Equally spaced log counts give the same slope as the two endpoints.
        exponent = log(first(fits)[key] / last(fits)[key]) / log(last(MSET) / first(MSET))
        println((; key, exponent))
        @assert abs(exponent - 0.5) <= 0.12 exponent
    end
end

@assert VERSION >= v"1.13.0" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
println((; julia = VERSION, threads = Threads.nthreads(), blas = BLAS.get_num_threads()))
campaign(shear_problem(), shear_reference)
campaign(shell_problem(), shell_reference)
println((; maxrss = Sys.maxrss()))
end
