module AuditAllFive
using HybridPlasmaPIC, Test, LinearAlgebra
const H = HybridPlasmaPIC
@assert VERSION >= v"1.13.0" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert realpath(pkgdir(H)) == realpath(pwd())
@show VERSION pathof(H) Sys.CPU_NAME
Base.include(H, joinpath(@__DIR__, "controls.jl"))

# Independent real-space inverse by collocation on an odd, periodic line.
# The derivative on represented samples has d/dx entry (-1)^(i-j) pi /
# (L*sin(pi*(i-j)/n)) off the diagonal. Solve both real transverse rows
# simultaneously with 192-bit arithmetic. Computing from represented data
# also captures the tiny DC terms of the sampled sine for very large c.
function dense(v, c, b)
    n = length(v)
    return setprecision(192) do
        a = big(pi) / n
        D = [
            i == j ? BigFloat(0) : (isodd(i - j) ? -a : a) / sinpi(BigFloat(i - j) / n) for
            i = 1:n, j = 1:n
        ]
        K = [
            Matrix{BigFloat}(I, n, n) (b ? -BigFloat(1) : BigFloat(c)^2)*D/8
            (b ? -BigFloat(c)^2 : BigFloat(1))*D/8 Matrix{BigFloat}(I, n, n)
        ]
        eltype(v).(K \ [v; zeros(eltype(v), n)])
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
    cols = [q for q = 1:6 if mod1(q, 3) != d]
    methods = (H._audit_old!, H._audit_retain!, H._audit_drop!, H._audit_axial!)
    for b in (false, true), amplitude in (one(T), weak)
        v = [amplitude * T(sinpi(2i / n[d])) for i = 1:n[d]]
        force = t + 3b
        response = r + 3(!b)
        expected = zeros(T, 3 + 6m)
        sol = dense(v, c, b)
        raw = zeros(T, 3 + 6m)
        raw[1:3] .= (1, 2, 3)
        for (i, I) in enumerate(cells)
            raw[row(force)[i]] = v[I[d]]
            expected[row(force)[i]] = sol[I[d]]
            expected[row(response)[i]] = sol[n[d]+I[d]]
        end
        scale = max(amplitude, maximum(abs, sol))
        transverse_error(a, z) = maximum(q -> maximum(abs, a[row(q)] - z[row(q)]), cols) / scale
        same(a, z) = all(q -> a[row(q)] == z[row(q)], cols)
        only = map(f -> f(similar(raw), N, raw), methods)
        for j in eachindex(methods)
            @test transverse_error(only[j], expected) <= 64eps(T)
            @test same(only[1], only[j])
        end
        paired_only = mul!(similar(raw), N, raw)
        @test transverse_error(paired_only, expected) <= 64eps(T)
        for quiet in setdiff(cols, [force, response])
            @test iszero(paired_only[row(quiet)])
        end
        for strongB in (false, true)
            src = copy(raw)
            for (i, I) in enumerate(cells)
                src[row(d + 3strongB)[i]] = T(sinpi(2I[d] / n[d]) + 0.5) / 2
                src[row(d + 3(!strongB))[i]] = weak
            end
            out = map(f -> f(similar(src), N, src), methods)
            error = map(y -> transverse_error(y, expected), out)
            delta = map((y, z) -> transverse_error(y, z), out, only)
            bits = map((y, z) -> same(y, z), out, only)
            @test same(out[1], out[2])
            @test bits[3]
            @test error[3] <= 64eps(T)
            @test all(
                j -> out[j][row(d)] == src[row(d)] && out[j][row(d + 3)] == src[row(d + 3)],
                2:4,
            )
            @test bits[4]
            @test error[4] <= 64eps(T)
            paired = mul!(similar(src), N, src)
            @test paired[1:3] == src[1:3]
            @test paired[row(d)] == src[row(d)]
            @test paired[row(d + 3)] == src[row(d + 3)]
            @test same(paired_only, paired)
            paired_error = transverse_error(paired, expected)
            @test paired_error <= 64eps(T)
            println((; T, n, d, c, b, strongB, amplitude, error, delta, bits, paired_error))
            flush(stdout)
        end
    end
end
@testset "Real trigonometric solve and removal of axial components" begin
    for (n, d) in (
            ((9,), 1),
            ((9, 3), 1),
            ((9, 11), 1),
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
