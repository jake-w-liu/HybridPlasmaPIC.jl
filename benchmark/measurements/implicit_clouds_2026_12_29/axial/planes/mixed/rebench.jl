module VacuumComparisons
using HybridPlasmaPIC, LinearAlgebra, Test
const H = HybridPlasmaPIC
@assert VERSION >= v"1.13.0" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert realpath(pkgdir(H)) == realpath(pwd())
@show VERSION pathof(H) Sys.CPU_NAME
function batch(f, y, N, x, k)
    for i = 1:k
        f(y, N, x)
    end
end
function bench(n, T, mode, c, factor = 1)
    D, m = length(n), prod(n)
    st = ImplicitEMPICStepper(FourierGrid(n, T.(n)), CIC(), ParticleSet{D,T}[]; c)
    st.work.h = T(1 / 4)
    N = H._implicit_pic_right_preconditioner(st)
    packed = N.magnetic === nothing
    @test packed == (c == 2)
    row(q) = 3+(q-1)*m+1:3+q*m
    rhs = zeros(T, 3 + 6m)
    rhs[1:3] .= (1, 2, 3)
    weak = T(2)^-(T === Float32 ? 50 : 100)
    amp = mode === :weak ? weak : one(T)
    for (i, I) in enumerate(CartesianIndices(n))
        rhs[row(1)[i]] = T(sinpi(2I[1] / n[1]) + 0.5) / 2
        rhs[row(4)[i]] = weak
        if mode in (:mixed, :weak)
            rhs[row(2)[i]] = amp * T(sinpi(2I[1] / n[1]))
        elseif mode === :oblique
            rhs[row(2)[i]] = T(sinpi(2I[1] / n[1] + 2I[2] / n[2]))
        end
    end
    y, z = similar(rhs), similar(rhs)
    k = factor * max(8, 12000 ÷ m)
    old = H._audit_old!
    batch(old, y, N, rhs, 2)
    batch(mul!, z, N, rhs, 2)
    @test y[1:3] == z[1:3] == rhs[1:3]
    bytes = ((@allocated batch(old, y, N, rhs, k)), (@allocated batch(mul!, z, N, rhs, k)))
    @test maximum(bytes) == 0
    # Compare the actual physical outputs against an independent solution
    # and to the same transverse forcing with both axial rows exactly zero.
    if mode === :longitudinal
        @test rhs == z
    elseif mode === :oblique
        @test isequal(y, z)
    else
        @test rhs[row(1)] == z[row(1)]
        @test rhs[row(4)] == z[row(4)]
        control = copy(rhs)
        control[row(1)] .= 0
        control[row(4)] .= 0
        base = mul!(similar(rhs), N, control)
        want = zeros(T, length(rhs))
        a = π * c / (4n[1])
        for (i, I) in enumerate(CartesianIndices(n))
            phase = 2I[1] / n[1]
            want[row(2)[i]] = amp * sinpi(phase) / (1 + a^2)
            want[row(6)[i]] = -amp * (a / c) * cospi(phase) / (1 + a^2)
        end
        cols = (2, 3, 5, 6)
        diff(p, q) = maximum(d -> maximum(abs, p[row(d)] - q[row(d)]), cols) / amp
        error = (diff(y, want), diff(z, want))
        drift = (diff(y, base), diff(z, base))
        matches = ntuple(i -> y[row(cols[i])] == z[row(cols[i])], 4)
        println((; T, n, mode, packed, error, drift, matches))
        @test all(q -> z[row(q)] == base[row(q)], cols)
        @test error[2] <= 64eps(T)
    end
    times = zeros(Float64, 2, 9)
    for j = 1:9
        for a in (isodd(j) ? (1, 2) : (2, 1))
            times[a, j] = if a == 1
                @elapsed batch(old, y, N, rhs, k)
            else
                @elapsed batch(mul!, z, N, rhs, k)
            end
        end
    end
    micro = sort(times; dims = 2)[:, 5] .* (1e6 / k)
    println((; T, n, mode, packed, k, micro, ratio = micro[2] / micro[1], bytes))
    flush(stdout)
    return micro[2] / micro[1]
end
@testset "Modal response and warmed allocation" begin
    for n in ((9,), (33,), (257,), (3, 9), (3, 9, 5), (9, 11, 13)),
        T in (Float32, Float64),
        mode in (
            length(n) == 1 ? (:mixed, :longitudinal, :weak) :
            (:mixed, :longitudinal, :weak, :oblique)
        ),
        c in (T(2), T(2)^(T === Float32 ? 28 : 57))

        bench(n, T, mode, c)
    end
end
end
