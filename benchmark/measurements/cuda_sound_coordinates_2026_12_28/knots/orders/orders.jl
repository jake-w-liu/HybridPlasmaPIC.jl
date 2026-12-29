using Test, LinearAlgebra
@show VERSION Threads.nthreads() BLAS.get_num_threads()
@assert VERSION >= v"1.13" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
const S = joinpath(@__DIR__, "..", "..", "..", "cuda_cic_crossings_2026_12_28", "sheets")
include(joinpath(S, "archive.jl"))
@testset "Original continuum-order decisions using unchanged meshes, 128 Verlet steps, exact Fourier inverse" begin
    for D = 1:2
        cases = map((128, 512, 2048)) do n
            E = map((128, 256)) do m
                z = particles(D, :classical, m, :TSC; N = n)
                err(z, exact(D, :classical, m))[1:2]
            end
            p = order(E...)
            println((; D, n, E, p, pass = within(p)))
            if n == 128
                for runtime in ("641", "6"), T in (Float32, Float64)
                    text = record(
                        joinpath(S, "r369tail" * runtime * ".txt"),
                        "(D = $D, T = $T, case = :classical, eta = 0.5, meshes = (128, 256)",
                    )
                    logged = map(
                        x -> parse(Float64, x),
                        match(r"p = \(([^,]+), ([^\)]+)\)", text).captures,
                    )
                    @test within(logged) == within(p)
                    T === Float64 && @test maximum(abs, logged .- collect(p)) < 1e-9
                end
            end
            p
        end
        @test within(cases[1]) == (D == 2)
    end
    z = -pi^2 / 64 - im * pi / 2
    R(z) = sum(z^j / factorial(j) for j = 0:4)
    e = map((1, 2, 4)) do m
        err = R(z / m)^m - exp(z)
        max(abs(real(err)), abs(imag(err))) / 4
    end
    p = log2.(e[1:2] ./ e[2:3])
    println((; z, e, p))
    @test p[1] < 3.7 < p[2]
end
