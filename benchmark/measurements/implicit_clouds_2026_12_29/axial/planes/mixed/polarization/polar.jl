module PolarizationControl
using HybridPlasmaPIC, Test, LinearAlgebra
const H = HybridPlasmaPIC
@assert VERSION >= v"1.13.0" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert realpath(pkgdir(H)) == realpath(pwd())
@show VERSION pathof(H)
function check(T, n, d)
    D, m = length(n), prod(n)
    t, r = mod1(d + 1, 3), mod1(d + 2, 3)
    grid = FourierGrid(n, T.(n))
    ps = ParticleSet{D,T}[]
    st = ImplicitEMPICStepper(
        grid,
        CIC(),
        ps;
        c = 2,
        nonlinear_rtol = 0,
        nonlinear_atol = T === Float32 ? 64eps(T) : 1e-12,
    )
    st.work.h = T(1 / 4)
    N = H._implicit_pic_right_preconditioner(st)
    weak = T(2)^-(T === Float32 ? 50 : 100)
    row(q) = (q-1)*m+1:q*m
    src = zeros(T, 6m)
    src[row(t + 3)] .= weak
    for (i, I) in enumerate(CartesianIndices(n))
        src[row(t)[i]] = T(sinpi(2I[d] / n[d]) + 0.5) / 2
    end
    y = mul!(similar(src), N, src)
    a = π / (2n[d])
    wanted = [(-a / 4) * cospi(2I[d] / n[d]) / (1 + a^2) for I in CartesianIndices(n)]
    @test maximum(abs, y[row(r + 3)] - vec(wanted)) < 64eps(T)
    inverse_B = maximum(abs, y[row(t + 3)] .- weak) / weak
    inverse_E = maximum(abs, y[row(r)]) / weak
    st.fields.E[t] .= reshape(src[row(t)], n)
    fill!(st.fields.B[t], weak)
    init!(st, ps)
    @test all(==(weak), st.fields.B[t]) && iszero(st.fields.E[r])
    try
        step!(st, ps, T(1 / 4))
        reported_B = maximum(abs, st.fields.B[t] .- weak) / weak
        reported_E = maximum(abs, st.fields.E[r]) / weak
        println((;
            T,
            n,
            d,
            inverse_B,
            inverse_E,
            reported_B,
            reported_E,
            raw = extrema(st.fields.B[t]),
            residual = st.last_report.magnetic_residual,
        ))
        if "assert" in ARGS
            @test iszero(inverse_B) && iszero(inverse_E)
            @test iszero(reported_B) && iszero(reported_E)
        end
    catch e
        println((; T, n, d, inverse_B, inverse_E, error = sprint(showerror, e)))
        rethrow()
    end
    flush(stdout)
end
@testset "Independent transverse polarizations" begin
    for (n, d) in (((9,), 1), ((33,), 1), ((9, 3), 1), ((3, 9, 5), 2)), T in (Float64, Float32)

        check(T, n, d)
    end
end
end
