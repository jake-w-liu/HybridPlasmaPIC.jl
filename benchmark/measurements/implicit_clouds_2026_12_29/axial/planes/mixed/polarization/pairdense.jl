module SeparatePolarizations
using HybridPlasmaPIC, Test, LinearAlgebra
const H = HybridPlasmaPIC
@assert VERSION >= v"1.13.0" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert realpath(pkgdir(H)) == realpath(pwd())

function dense(e, b, c, sense)
    n = length(e)
    return setprecision(192) do
        a = sense * big(pi) / n
        D = [
            i == j ? BigFloat(0) : (isodd(i - j) ? -a : a) / sinpi(BigFloat(i - j) / n) for
            i = 1:n, j = 1:n
        ]
        K = [
            Matrix{BigFloat}(I, n, n) BigFloat(c)^2*D/8
            D/8 Matrix{BigFloat}(I, n, n)
        ]
        eltype(e).(K \ [e; b])
    end
end
function experiment(n, d, T, c)
    D, m = length(n), prod(n)
    cells = CartesianIndices(n)
    st = ImplicitEMPICStepper(FourierGrid(n, T.(n)), CIC(), ParticleSet{D,T}[]; c)
    st.work.h = T(1 / 4)
    N = H._implicit_pic_right_preconditioner(st)
    t, r = mod1(d + 1, 3), mod1(d + 2, 3)
    weak = T(2)^-(T === Float32 ? 50 : 100)
    row(q) = 3+(q-1)*m+1:3+q*m
    for (a, b) in ((one(T), weak), (weak, one(T)), (one(T), one(T)))
        src = zeros(T, 3 + 6m)
        want = zeros(T, 3 + 6m)
        src[1:3] .= (1, 2, 3)
        for (i, I) in enumerate(cells)
            src[row(d)[i]] = T(sinpi(2I[d] / n[d]) + 0.5) / 2
            src[row(d + 3)[i]] = weak
        end
        scales = map(((t, r, 1, a), (r, t, -1, b))) do (u, v, s, amp)
            e = [amp * T(0.5sinpi(2j / n[d]) + 0.25cospi(4j / n[d]) + 0.125) for j = 1:n[d]]
            B = [amp * T(0.25cospi(2j / n[d]) - 0.375sinpi(4j / n[d]) + 0.0625) for j = 1:n[d]]
            y = dense(e, B, c, s)
            for (i, I) in enumerate(cells)
                src[row(u)[i]] = e[I[d]]
                src[row(v + 3)[i]] = B[I[d]]
                want[row(u)[i]] = y[I[d]]
                want[row(v + 3)[i]] = y[n[d]+I[d]]
            end
            max(amp, maximum(abs, y))
        end
        out = mul!(similar(src), N, src)
        @test out[1:3] == src[1:3] &&
              out[row(d)] == src[row(d)] &&
              out[row(d + 3)] == src[row(d + 3)]
        for (j, (u, v)) in enumerate(((t, r), (r, t)))
            noother = zeros(T, length(src))
            noother[row(u)] .= src[row(u)]
            noother[row(v + 3)] .= src[row(v + 3)]
            control = mul!(similar(src), N, noother)
            distance(x, y) =
                maximum(q -> maximum(abs, x[row(q)] - y[row(q)]), (u, v + 3)) / scales[j]
            discrepancy = distance(out, want)
            leak = distance(out, control)
            isolated = distance(control, want)
            @test isolated <= 64eps(T)
            if "assert" in ARGS
                @test discrepancy <= 64eps(T)
                @test iszero(leak)
            end
            println((; T, n, d, c, j, a, b, discrepancy, leak, isolated))
        end
    end
end
@testset "Mutually independent Maxwell polarizations" begin
    for (n, d) in (
            ((9,), 1),
            ((17,), 1),
            ((9, 3), 1),
            ((11, 9), 2),
            ((9, 3, 5), 1),
            ((9, 11, 13), 1),
            ((11, 9, 13), 2),
            ((11, 13, 9), 3),
        ),
        T in (Float32, Float64),
        c in (T(2), T(2)^(T === Float32 ? 28 : 57))

        experiment(n, d, T, c)
    end
end
end
