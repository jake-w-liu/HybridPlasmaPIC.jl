# julia --startup-file=no --threads=1 --project=. benchmark/raycon_noise.jl
using Random
include("raycon_feedback.jl")
include("raycon_absorption_reference.jl")

const SPREAD = 1 / 8
const DRAWS = 24
const STEP = 1 / 16384

# The prescribed angular midpoints divide charge equally among four
# adjacent nodes. On each of the two rings, all sectors see the same
# surface projection. Compute the volume directly from cylindrical geometry.
function radial_response(case, mesh, heat, quiet)
    nr, nu, nv = mesh.n
    di = inertial_length(case.units)
    eq = case.problem.eq
    dr = (OUTER - INNER) / ((nr - 1) * di)
    coefficient = zeros(nr, nu)
    for (I, weight) in only(heat.projection)
        i, j = Tuple(I)
        r = INNER / di + (i - 1) * dr
        R = eq.r0 / di + r * cospi(2 * (j - 1) / nu)
        width = i in (1, nr) ? dr / 2 : dr
        volume = width * (2pi)^2 * R * r * eq.elong / (nu * nv)
        coefficient[I] += Float64(weight) / (volume * nv)
    end
    factor(i, j) = (coefficient[i, j] + coefficient[i, mod1(j + 1, nu)]) / 2
    cells = CartesianIndices((nr - 1, nu, nv))
    centre, response = 0.0, Float64[]
    for (p, cell) in enumerate(cells)
        i, j, _ = Tuple(cell)
        inner, outer = factor(i, j), factor(i + 1, j)
        centre += quiet.weight[p] * (inner + outer) / 2
        push!(response, SPREAD * quiet.weight[p] * (outer - inner))
    end
    return centre, response
end

function draw(case, mesh, heat, quiet, offsets)
    parts, cells = size(offsets)
    p = ParticleSet{3,Float64}(parts * cells; q = 1, m = 1)
    for cell = 1:cells, part = 1:parts
        i = (cell - 1) * parts + part
        for d = 1:3
            p.x[d][i] = quiet.x[d][cell]
            p.v[d][i] = 0
        end
        p.x[1][i] += offsets[part, cell] * SPREAD * mesh.dx[1]
        p.weight[i] = quiet.weight[cell] / parts
    end
    @test sum(Rational{BigInt}, p.weight) == sum(Rational{BigInt}, quiet.weight)
    pe0 = fill(case.temperature / case.kev, mesh.n)
    st = ToroidalAnnulusHybridPIC(mesh, [p]; pe0, rf_heating = heat)
    init!(st, st.owners)
    step!(st, st.owners, STEP)
    report = toroidal_annulus_diagnostics(st)
    @test iszero(report.accounting_defect)
    @test report.energy.kinetic > 0
    @test abs(report.deposited_charge_defect) <= 1e-12 * only(report.charge)
    receipt = report.rf_heating
    n, t = only(receipt.opening_density_and_temperature)
    @test n * t ≈ case.temperature * case.density rtol = 1e-12
    absorbed = receipt.last_work + receipt.last_outside_absorbed_energy
    @test 0 < receipt.last_work <= absorbed
    @test absorbed + receipt.last_unabsorbed_residual == STEP * POWER
    return n / case.density, Float64(absorbed / receipt.last_launch_energy)
end

function rms_error(errors, expected)
    squared = errors .^ 2
    level = norm(errors) / sqrt(DRAWS)
    stderr = norm(squared .- level^2) / (2level * sqrt(DRAWS * (DRAWS - 1)))
    @test 0.5 <= level / expected <= 1.5
    return (; level, stderr, expected)
end

function marker_noise()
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
    centre, response = radial_response(case, mesh, heat, quiet)
    function fraction(q)
        input = RayconReference.gains(q * case.density, case.temperature / q)
        return RayconReference.integrate(input, 16384).electron
    end
    h = 1e-5 * centre
    slope = (fraction(centre + h) - fraction(centre - h)) / (2h)
    density, share = draw(case, mesh, heat, quiet, zeros(1, cells))
    @test density ≈ centre rtol = 1e-12
    @test abs(share - fraction(centre)) < 2e-7
    println((; centre, density, share, slope))
    levels = map((1, 4, 16)) do parts
        densities, shares = Float64[], Float64[]
        for k = 1:DRAWS
            seed = 630000 + 100parts + k
            u = 2 .* rand(Xoshiro(seed), parts, cells) .- 1
            n, a = draw(case, mesh, heat, quiet, u)
            predicted = centre + dot(response, vec(sum(u; dims = 1))) / parts
            @test n ≈ predicted rtol = 1e-12
            push!(densities, n - density)
            push!(shares, a - share)
            println((; parts, seed, n, predicted, a))
        end
        sigma = norm(response) / sqrt(3parts)
        number = rms_error(densities, sigma)
        power = rms_error(shares, abs(slope) * sigma)
        println((; parts, number, power))
        flush(stdout)
        (; number, power)
    end
    for field in (:number, :power)
        errors = map(x -> getproperty(x, field).level, levels)
        order = log2(first(errors) / last(errors)) / 4
        println((; field, errors, order))
        @test errors[1] > errors[2] > errors[3] > 0
        @test 0.25 <= order <= 0.75
    end
    println((; peak_bytes = Sys.maxrss()))
end

@testset "CIC radial marker noise in opening Raycon feedback" begin
    marker_noise()
end
