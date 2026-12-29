# Supplementary finite-sample calculation after the coupled experiment.
# Draw the analytical CIC response directly, without another plasma solve.
include(joinpath(@__DIR__, "..", "..", "raycon_angular_noise.jl"))

function synthetic_rms(rng, coeff, parts)
    squares = 0.0
    for _ = 1:DRAWS
        error = 0.0
        for cell in axes(coeff, 2), _ = 1:parts
            x, y = 2rand(rng) - 1, 2rand(rng) - 1
            error += coeff[2, cell] * x + coeff[3, cell] * y + coeff[4, cell] * x * y
        end
        squares += (error / parts)^2
    end
    return sqrt(squares / DRAWS)
end

function sampling_spread()
    case = setup()
    mesh, _ = source(case, (3, 5, 3), Float64)
    quiet = ParticleSet{3,Float64}(30; q = 1, m = 1)
    load_toroidal_annulus_cold!(quiet, mesh; number_density = 1.0)
    coefficients = density_coefficients(case, mesh, quiet)
    rng = Xoshiro(24301000)
    rates = map(1:2048) do _
        a = synthetic_rms(rng, coefficients, 1)
        b = synthetic_rms(rng, coefficients, 16)
        log2(a / b) / 4
    end
    sort!(rates)
    println((;
        trials = length(rates),
        p025 = rates[52],
        median = (rates[1024] + rates[1025]) / 2,
        p975 = rates[1997],
        upper = count(>=(0.6689821980553028), rates),
    ))
end

sampling_spread()
