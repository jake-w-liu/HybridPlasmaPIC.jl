include("analytic.jl")

# Independent diagnostic after the predeclared fit. The rows below separate the
# contribution of the second harmonic from the sampled nonlinear maximum.
function breakdown(D, P, m)
    ref = sample_reference(continuum(D, P, 256, 512), D, m)
    sol = modes(D, P, m, 128)
    f = phases(D, m)
    nl = [
        (sol.x - ref.x) / amplitude,
        (sol.v - ref.v) / amplitude,
        reshape((sol.q - ref.q) / amplitude, 1, m),
    ]
    h1 = [2 / m * a * conj.(f) for a in nl]
    x1 = [real.(b * transpose(f)) for b in h1]
    x2 = [real.((2 / m * a * conj.(f .^ 2)) * transpose(f .^ 2)) for a in nl]
    dc = [sum(a, dims = 2) / m for a in nl]
    norms = map((nl, x1, x1 .+ x2, x2, dc)) do group
        [maximum(abs, a) for a in group]
    end
    return hcat(norms...)
end
@testset "Measured nonlinear harmonic content" begin
    open(joinpath(logdir, "harmonics.csv"), "w") do io
        println(
            io,
            "D,parallel,variable,all,fundamental,fundamental_and_second,m8second,m16second,m8mean,m16mean",
        )
        for D = 1:3, P in (false, true)
            a, b = map(m -> breakdown(D, P, m), (8, 16))
            ratios = log2.(a[:, 1:3] ./ b[:, 1:3])
            for (i, k) in enumerate(("x", "v", "u"))
                println(
                    io,
                    join((D, P, k, ratios[i, :]..., a[i, 4], b[i, 4], a[i, 5], b[i, 5]), ","),
                )
            end
        end
    end
end
flush(stdout)
