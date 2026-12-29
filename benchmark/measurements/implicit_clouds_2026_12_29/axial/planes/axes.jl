module UncoupledRows
using HybridPlasmaPIC, LinearAlgebra
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
H.FFTW.set_num_threads(1)
@assert realpath(pkgdir(H)) == realpath(pwd()) && Threads.nthreads() == 1
const original = only(ARGS) == "original"
const shifted = Ref(0)
const mixed = Ref(0)
function probe(T, n, axis)
    D = length(n)
    L = ntuple(i -> i == axis ? T(8) : T(n[i] / 2), D)
    cells = CartesianIndices(n)
    p = 4prod(n)
    rows = [ParticleSet{D,T}(p; q, m = 1) for q in (-1, 1)]
    for (j, rs) in enumerate(rows), i in eachindex(rs.id)
        ci, layer = fldmod1(i, 4)
        cell = cells[ci]
        for d = 1:D
            rs.x[d][i] = (cell[d] - 1 + (d == axis ? (layer - 0.5) / 4 : 0.5)) * L[d] / n[d]
        end
        rs.weight[i] = prod(L) / p
        rs.id[i] = (j - 1) * p + i
    end
    rows[1].v[axis] .= 1 / 4 .+ (3 / 8) .* sinpi.(rows[1].x[axis] ./ 4)
    st = ImplicitEMPICStepper(
        FourierGrid(n, L),
        CIC(),
        rows;
        c = 2,
        mobile = [true, false],
        nonlinear_atol = T === Float64 ? 1e-12 : 64eps(T),
        nonlinear_rtol = 0,
    )
    st.work.h = T(1 / 4)
    N = H._implicit_pic_right_preconditioner(st)
    m = prod(n)
    for strong in (0, 3m)
        rhs = zeros(T, 6m)
        weak = T(2)^-(T === Float32 ? 50 : 100)
        for i = 1:m
            j = cells[i][axis]
            rhs[strong+(axis-1)*m+i] = T(sinpi(2j / n[axis]) + 0.5) / 2
            rhs[3m-strong+(axis-1)*m+i] = weak
        end
        out = mul!(similar(rhs), N, rhs)
        out != rhs && (mixed[] += 1)
        @assert mul!(copy(rhs), N, copy(rhs)) == out
        k = 3m - strong + (axis - 1) * m
        rel = maximum(abs, out[k+1:k+m] .- weak) / weak
        nonaxial =
            maximum(d -> maximum(abs, out[(d-1)*m+1:d*m]), filter(d -> mod1(d, 3) != axis, 1:6))
        println((; T, n, axis, strong, rel, nonaxial))
    end
    seed = T(2)^-(T === Float32 ? 100 : 200)
    fill!(st.fields.B[axis], seed)
    init!(st, rows)
    B0 = copy(st.fields.B[axis])
    @assert all(==(seed), B0)
    step!(st, rows, T(1 / 4))
    B = st.fields.B[axis]
    trans = maximum(d -> maximum(abs, st.fields.B[d]), filter(!=(axis), 1:3))
    println((;
        T,
        n,
        axis,
        seed,
        init = extrema(B0),
        B = extrema(B),
        rel = maximum(abs, B - B0) / seed,
        trans,
        residual = st.last_report.magnetic_residual,
    ))
    B != B0 && (shifted[] += 1)
    flush(stdout)
end
@show VERSION pathof(HybridPlasmaPIC)
for (n, d) in (((9, 3), 1), ((3, 9), 2), ((9, 3, 5), 1), ((3, 9, 5), 2), ((3, 5, 9), 3)),
    T in (Float64, Float32)

    probe(T, n, d)
end
@show original shifted[] mixed[] Sys.maxrss()
@assert original ? (shifted[] > 0 && mixed[] > 0) : shifted[] == mixed[] == 0
end
