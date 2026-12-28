using HybridPlasmaPIC, FFTW, LinearAlgebra, Test
const H = HybridPlasmaPIC
BLAS.set_num_threads(1);
FFTW.set_num_threads(1);
function pure(T, n)
    g = FourierGrid(n, T.(n))
    A = T(2)^(precision(T) + 5)
    for d = 1:3
        a = ntuple(_ -> zeros(T, n), 3)
        for I in CartesianIndices(n)
            a[d][I] = I[d] == 1 ? A : I[d] == 2 ? one(T) : I[d] == 3 ? -A : zero(T)
        end
        H._implicit_em_project!(a, nothing, g)
        err = maximum(c -> maximum(abs, a[c] .- (c == d ? inv(T(n[d])) : zero(T))), 1:3)
        @test err <= 256eps(T)
        if err > 256eps(T)
            println("pure ", T, " ", n, " d=", d, " err=", err)
        end
    end
end
@testset "prime-axis longitudinal seeds" begin
    for T in (Float32, Float64),
        n in
        ((3, 7, 11), (11, 13, 7), (3, 17, 13), (3, 23, 19), (3, 31, 37), (5, 47, 5), (17, 31, 7))

        pure(T, n)
    end

end
