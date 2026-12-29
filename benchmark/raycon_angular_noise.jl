# julia --startup-file=no --threads=1,0 --project=. benchmark/raycon_angular_noise.jl
using Random
include("raycon_feedback.jl")
include("raycon_absorption_reference.jl")

const REF = RayconReference
const SPREAD = 1 / 8
const DRAWS = 24
const STEP = 1 / 16384
const Q = Rational{BigInt}

# Reconstruct the flux quadrature in SI. For X = (R²-R0²)/2 and
# Y = R Z / κ, X² + Y² = (s R0 a)². The Jacobian at fixed flux is
# proportional to R ρ / (X X' + Y Y'), with prime denoting d/dρ.
function surface_row(nr, nu)
    result = zeros(nr, nu)
    for k = 0:63
        sn, cs = sincospi(2k / 64)
        point(rho) = (REF.R0 + rho * cs, -rho * sn)
        rho = REF.root(r -> REF.flux(point(r)...) - 0.4, 0.0, 0.22)
        R, Z = point(rho)
        X, Y = (R^2 - REF.R0^2) / 2, R * Z / REF.ELONGATION
        weight = R * rho / (X * R * cs + Y * (Z * cs - R * sn) / REF.ELONGATION)
        x, y = R - REF.R0, Z / REF.ELONGATION
        r = (nr - 1) * (hypot(x, y) - INNER) / (OUTER - INNER)
        u = nu * mod(atan(y, x) / (2pi), 1)
        i, j = floor(Int, r), floor(Int, u)
        for a = 0:1, b = 0:1
            result[1+i+a, mod1(1 + j + b, nu)] +=
                weight * (1 - abs(r - i - a)) * (1 - abs(u - j - b))
        end
    end
    return result / sum(result)
end

function density_coefficients(case, mesh, quiet; end_weights = true)
    nr, nu, nv = mesh.n
    alpha = surface_row(nr, nu)
    di = inertial_length(case.units)
    dr = (OUTER - INNER) / ((nr - 1) * di)
    for j = 1:nu, i = 1:nr
        r = INNER / di + (i - 1) * dr
        R = REF.R0 / di + r * cospi(2(j - 1) / nu)
        width = end_weights && i in (1, nr) ? dr / 2 : dr
        alpha[i, j] /= width * (2pi)^2 * R * r * REF.ELONGATION / nu
    end
    cells = CartesianIndices((nr - 1, nu, nv))
    coefficients = zeros(4, length(cells))
    for (p, I) in enumerate(cells)
        i, j, _ = Tuple(I)
        next = mod1(j + 1, nu)
        a, b, c, d = alpha[i, j], alpha[i, next], alpha[i+1, j], alpha[i+1, next]
        coefficients[:, p] .=
            quiet.weight[p] .* (
                (a + b + c + d) / 4,
                SPREAD * (c + d - a - b) / 2,
                SPREAD * (b + d - a - c) / 2,
                SPREAD^2 * (a + d - b - c),
            )
    end
    return coefficients
end

function predict(coefficients, offsets; sign = 1, cross = true)
    parts, cells = size(offsets)[2:3]
    result = 0.0
    for k = 1:cells, p = 1:parts
        x, y = offsets[1, p, k], sign * offsets[2, p, k]
        a, b, c, d = coefficients[:, k]
        result += a + b * x + c * y + cross * d * x * y
    end
    return result / parts
end

function evolve(case, mesh, source, quiet, offsets)
    parts, cells = size(offsets)[2:3]
    ions = ParticleSet{3,Float64}(parts * cells; q = 1, m = 1)
    for k = 1:cells, p = 1:parts
        i = (k - 1) * parts + p
        for d = 1:3
            ions.x[d][i] = quiet.x[d][k] + SPREAD * mesh.dx[d] * offsets[d, p, k]
            ions.v[d][i] = 0
        end
        ions.weight[i] = quiet.weight[k] / parts
    end
    @test sum(Q, ions.weight) == sum(Q, quiet.weight)
    pe0 = fill(case.temperature / case.kev, mesh.n)
    st = ToroidalAnnulusHybridPIC(mesh, [ions]; pe0, rf_heating = source)
    init!(st, st.owners)
    initial = copy(st.fields.pe)
    n = share = accumulated = 0.0
    for k = 1:4
        step!(st, st.owners, STEP)
        report = toroidal_annulus_diagnostics(st)
        @test iszero(report.accounting_defect)
        @test abs(report.deposited_charge_defect) <= 1e-12 * only(report.charge)
        @test report.energy.kinetic > 0 && report.fields.pe != initial
        receipt = report.rf_heating
        dose = receipt.cumulative_work + receipt.cumulative_outside_absorbed_energy
        @test 0 < receipt.cumulative_work <= dose
        @test dose + receipt.cumulative_unabsorbed_residual == k * POWER * STEP
        accumulated = Float64(dose / (k * POWER * STEP))
        if k == 1
            density, temperature = only(receipt.opening_density_and_temperature)
            @test density * temperature ≈ case.density * case.temperature rtol = 1e-12
            n = density / case.density
            share = accumulated
        end
    end
    return (; n, share, accumulated)
end

function estimate(draws)
    value = norm(draws) / sqrt(DRAWS)
    stderr = norm(draws .^ 2 .- value^2) / (2value * sqrt(DRAWS * (DRAWS - 1)))
    return (; value, stderr)
end

function check()
    println((;
        VERSION,
        cpu = Sys.CPU_NAME,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
    ))
    case = setup()
    mesh, heat = source(case, (3, 5, 3), Float64)
    quiet = ParticleSet{3,Float64}(30; q = 1, m = 1)
    load_toroidal_annulus_cold!(quiet, mesh; number_density = 1.0)
    cells = length(quiet.weight)
    coefficients = density_coefficients(case, mesh, quiet)
    no_end_weights = density_coefficients(case, mesh, quiet; end_weights = false)
    function si(n)
        gains = REF.gains(n * case.density, case.temperature / n)
        return REF.integrate(gains, 16384).electron
    end
    baseline = evolve(case, mesh, heat, quiet, zeros(3, 1, cells))
    centre = sum(coefficients[1, :])
    h = centre * 1e-5
    slope = (si(centre + h) - si(centre - h)) / (2h)
    @test baseline.n ≈ centre rtol = 1e-12
    @test abs(si(centre) - baseline.share) < 2e-7
    println((; centre, slope, baseline))
    levels = map((1, 4, 16)) do parts
        errors = map(_ -> Float64[], baseline)
        faults = zeros(Int, 3)
        for j = 1:DRAWS
            seed = 2430000 + 100parts + j
            u = 2 .* rand(Xoshiro(seed), 3, parts, cells) .- 1
            prediction = predict(coefficients, u)
            expected = si(prediction)
            sample = @timed evolve(case, mesh, heat, quiet, u)
            data = sample.value
            @test data.n ≈ prediction rtol = 1e-12
            @test abs(data.share - expected) < 2e-7
            alternatives = (
                predict(coefficients, u; sign = -1),
                predict(coefficients, u; cross = false),
                predict(no_end_weights, u),
            )
            faults .+= abs.(alternatives .- data.n) .> 1e-12 * data.n
            foreach((v, x, y) -> push!(v, x - y), errors, data, baseline)
            println((; parts, seed, prediction, expected, data, sample.time, sample.bytes))
        end
        @test all(>(0), faults)
        variance = sum(abs2, coefficients[2:3, :]) / 3 + sum(abs2, coefficients[4, :]) / 9
        sigma = sqrt(variance / parts)
        observed = map(estimate, errors)
        @test 0.5 <= observed.n.value / sigma <= 1.5
        @test 0.5 <= observed.share.value / (abs(slope) * sigma) <= 1.5
        println((; parts, sigma, predicted_share = abs(slope) * sigma, faults, observed))
        flush(stdout)
        return observed
    end
    for key in keys(baseline)
        values = map(level -> level[key].value, levels)
        order = log2(first(values) / last(values)) / 4
        println((; key, values, order))
        @test values[1] > values[2] > values[3] > 0
        @test 0.25 <= order <= 0.75
    end
    println((; peak_bytes = Sys.maxrss()))
end

@testset "Three-axis marker noise in four coupled Raycon intervals" check()
